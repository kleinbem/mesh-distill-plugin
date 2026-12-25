//! Integration tests for `v0.6.0` privacy/redaction, operator inspection, and thermal guardrails.

use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use distill_core::{JobSpec, JobStore};
use distill_export::promote_if_go;
use distill_verify::{Decision, GateCheckResults, GateStatus, GoNoGoVerdict};
use mesh_distill::supervisor::{PreemptPolicy, TrainerSupervisor};
use mesh_llm_plugin::{
    LocalStream, PROTOCOL_VERSION, bind_side_stream, host_capabilities, proto, read_envelope,
    write_envelope,
};
use serde_json::{Value, json};
use tempfile::tempdir;
use tokio::process::{Child, Command};
use tokio::time::{sleep, timeout};
use uuid::Uuid;

fn write_minimal_gguf_v3(path: &Path) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());
    bytes.extend_from_slice(&0_u64.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());
    bytes.extend_from_slice(b"w");
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    bytes.extend_from_slice(&0_u64.to_le_bytes());
    while !bytes.len().is_multiple_of(32) {
        bytes.push(0);
    }
    bytes.extend_from_slice(&1.0_f32.to_le_bytes());
    fs::write(path, bytes).expect("write minimal GGUF");
}

fn sample_go_verdict() -> GoNoGoVerdict {
    GoNoGoVerdict {
        decision: Decision::Go,
        eval_reasoning_delta: 15.0,
        eval_style_delta: 0.0,
        eval_strict_pass_pp_delta: 12.0,
        eval_grounding_violation_pp_delta: 0.0,
        eval_escalation_pp_delta: -10.0,
        control_strict_pass_pp_delta: 0.0,
        gates: GateCheckResults {
            reasoning_gain: GateStatus::Pass,
            strict_pass_gain: GateStatus::Pass,
            no_control_regression: GateStatus::Pass,
            no_grounding_regression: GateStatus::Pass,
            no_slice_regression: GateStatus::Pass,
        },
        slices: std::collections::BTreeMap::new(),
        slice_gate: None,
    }
}

fn spawn_plugin_binary(endpoint: &str, jobs_dir: &Path, state_home: &Path) -> Result<Child> {
    let bin = env!("CARGO_BIN_EXE_mesh-distill");
    let mut cmd = Command::new(bin);
    cmd.args([
        "--jobs-dir",
        &jobs_dir.display().to_string(),
        "--no-preempt",
        "plugin",
    ])
    .env("MESH_LLM_PLUGIN_ENDPOINT", endpoint)
    .env("MESH_LLM_PLUGIN_NAME", "mesh-distill")
    .env("XDG_STATE_HOME", state_home)
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .kill_on_drop(true);
    Ok(cmd.spawn()?)
}

async fn exchange_capturing_status(
    stream: &mut LocalStream,
    id: u64,
    payload: proto::envelope::Payload,
    published_statuses: &mut Vec<Value>,
) -> Result<proto::envelope::Payload> {
    write_envelope(
        stream,
        &proto::Envelope {
            protocol_version: PROTOCOL_VERSION,
            plugin_id: "mesh-distill".into(),
            request_id: id,
            payload: Some(payload),
        },
    )
    .await?;
    loop {
        let env = timeout(Duration::from_secs(10), read_envelope(stream)).await??;
        if let Some(proto::envelope::Payload::PublishPluginStatusRequest(req)) = &env.payload {
            if !req.data_json.is_empty() {
                published_statuses.push(serde_json::from_str(&req.data_json)?);
            }
            write_envelope(
                stream,
                &proto::Envelope {
                    protocol_version: PROTOCOL_VERSION,
                    plugin_id: "mesh-distill".into(),
                    request_id: env.request_id,
                    payload: Some(proto::envelope::Payload::PublishPluginStatusResponse(
                        proto::PublishPluginStatusResponse::default(),
                    )),
                },
            )
            .await?;
            continue;
        }
        assert_eq!(env.request_id, id);
        return env.payload.context("missing payload");
    }
}

async fn call_op(
    stream: &mut LocalStream,
    id: u64,
    op: &str,
    input: Value,
    published_statuses: &mut Vec<Value>,
) -> Result<Value> {
    let payload = exchange_capturing_status(
        stream,
        id,
        proto::envelope::Payload::InvokeServiceRequest(proto::InvokeServiceRequest {
            kind: proto::ServiceKind::Operation as i32,
            service_name: op.into(),
            input_json: input.to_string(),
            invocation_id: None,
        }),
        published_statuses,
    )
    .await?;
    let proto::envelope::Payload::InvokeServiceResponse(resp) = payload else {
        bail!("unexpected payload for {op}: {payload:?}");
    };
    if resp.is_error {
        bail!("operation {op} failed: {}", resp.output_json);
    }
    let parsed: Value = serde_json::from_str(&resp.output_json)?;
    Ok(parsed.get("structuredContent").cloned().unwrap_or(parsed))
}

#[test]
fn cli_capture_inspect_prune_slot_status_and_job_logs_work() -> Result<()> {
    let dir = tempdir()?;
    let bin = env!("CARGO_BIN_EXE_mesh-distill");
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let capture_path = dir.path().join("moa.jsonl");
    let leak_line = json!({
        "ts": now_s,
        "synthesized": true,
        "messages": [{"role": "user", "content": "Bearer sk-proj-1234567890abcdefghij"}],
        "drafts": [{"model": "a", "content": "ok"}, {"model": "b", "content": "ok"}],
        "final": {"content": "ok"}
    });
    let clean_line = json!({
        "ts": now_s,
        "synthesized": true,
        "messages": [{"role": "user", "content": "Summarize status"}],
        "drafts": [{"model": "a", "content": "clean"}, {"model": "b", "content": "clean"}],
        "final": {"content": "clean"}
    });
    fs::write(&capture_path, format!("{leak_line}\n{clean_line}\n"))?;

    let inspect = std::process::Command::new(bin)
        .args(["capture", "inspect"])
        .arg(&capture_path)
        .output()?;
    assert!(inspect.status.success(), "capture inspect failed");
    let inspect_json: Value = serde_json::from_slice(&inspect.stdout)?;
    assert_eq!(inspect_json["total_lines"], 2);
    assert_eq!(inspect_json["turns_with_secrets"], 1);

    let dry = std::process::Command::new(bin)
        .args(["capture", "prune"])
        .arg(&capture_path)
        .args(["--drop-secrets", "--dry-run"])
        .output()?;
    assert!(dry.status.success(), "capture prune --dry-run failed");
    let dry_json: Value = serde_json::from_slice(&dry.stdout)?;
    assert_eq!(dry_json["dry_run"], true);
    assert_eq!(dry_json["lines_removed_secrets"], 1);
    assert_eq!(dry_json["lines_kept"], 1);

    let pruned = std::process::Command::new(bin)
        .args(["capture", "prune"])
        .arg(&capture_path)
        .arg("--drop-secrets")
        .output()?;
    assert!(pruned.status.success(), "capture prune failed");
    let remaining = fs::read_to_string(&capture_path)?;
    assert_eq!(remaining.lines().count(), 1);
    assert!(!remaining.contains("sk-proj-"));

    // Promote a GGUF and verify `slot status`.
    let slot_dir = dir.path().join("slot");
    let gguf = dir.path().join("tuned.gguf");
    write_minimal_gguf_v3(&gguf);
    let go = sample_go_verdict();
    promote_if_go(&gguf, &go, &slot_dir)?;
    let slot_out = std::process::Command::new(bin)
        .args(["slot", "status", "--slot-dir"])
        .arg(&slot_dir)
        .output()?;
    assert!(slot_out.status.success(), "slot status failed");
    let slot_json: Value = serde_json::from_slice(&slot_out.stdout)?;
    assert_eq!(slot_json["has_active"], true);
    assert_eq!(slot_json["active_sha256_verified"], true);

    // Plan a job, write worker-<job_id>.log, and verify `job logs`.
    let jobs_dir = dir.path().join("jobs");
    let job_out = dir.path().join("job-out");
    let store = JobStore::open(&jobs_dir)?;
    let rec = store.plan(JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        job_out.clone(),
    ))?;
    fs::create_dir_all(&job_out)?;
    fs::write(
        job_out.join(format!("worker-{}.log", rec.id)),
        "l1\nl2\nl3\n",
    )?;

    let logs_out = std::process::Command::new(bin)
        .arg("--jobs-dir")
        .arg(&jobs_dir)
        .args(["job", "logs", rec.id.as_str(), "--lines", "2"])
        .output()?;
    assert!(logs_out.status.success(), "job logs failed");
    let logs_json: Value = serde_json::from_slice(&logs_out.stdout)?;
    assert_eq!(logs_json["worker_log_tail"], json!(["l2", "l3"]));

    Ok(())
}

#[tokio::test]
async fn supervisor_validates_max_temp_celsius_settings() -> Result<()> {
    let dir = tempdir()?;
    let store = JobStore::open(dir.path().join("jobs"))?;
    let sup = TrainerSupervisor::new(
        store,
        "python3".into(),
        "workers/cuda-qlora/worker.py".into(),
        PreemptPolicy::AllowConcurrent,
    );

    sup.apply_settings_json(r#"{"max_temp_celsius": 78}"#)
        .await
        .map_err(anyhow::Error::msg)?;
    assert_eq!(sup.status().await.max_temp_celsius, Some(78));

    sup.apply_settings_json(r#"{"max_temp_celsius": 0}"#)
        .await
        .map_err(anyhow::Error::msg)?;
    assert_eq!(sup.status().await.max_temp_celsius, None);

    assert!(
        sup.apply_settings_json(r#"{"max_temp_celsius": 30}"#)
            .await
            .is_err()
    );
    assert!(
        sup.apply_settings_json(r#"{"max_temp_celsius": 120}"#)
            .await
            .is_err()
    );
    Ok(())
}

fn write_secret_capture(path: &Path) -> Result<()> {
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let row = json!({
        "ts": now_s,
        "synthesized": true,
        "messages": [{"role": "user", "content": "ghp_1234567890abcdefghijklmnopqrstuvwxyz"}],
        "drafts": [{"model": "m", "content": "ok"}],
        "final": {"content": "ok"}
    });
    fs::write(path, format!("{row}\n"))?;
    Ok(())
}

#[tokio::test]
async fn ipc_exposes_capture_slot_job_logs_and_rich_plugin_status() -> Result<()> {
    let dir = tempdir()?;
    let jobs_dir = dir.path().join("jobs");
    let state_home = dir.path().join("state");
    let ipc_id = Uuid::new_v4().simple().to_string()[..8].to_string();
    let listener = bind_side_stream("v6", &ipc_id).await?;
    let mut child = spawn_plugin_binary(&listener.endpoint(), &jobs_dir, &state_home)?;
    let mut stream = timeout(Duration::from_secs(10), listener.accept()).await??;
    let mut statuses = Vec::new();

    let init = exchange_capturing_status(
        &mut stream,
        1,
        proto::envelope::Payload::InitializeRequest(proto::InitializeRequest {
            host_protocol_version: PROTOCOL_VERSION,
            host_version: "0.81.0".into(),
            settings_json: r#"{"max_temp_celsius": 82}"#.into(),
            host_capabilities: vec![host_capabilities::PLUGIN_STATUS.into()],
            ..Default::default()
        }),
        &mut statuses,
    )
    .await?;
    assert!(matches!(
        init,
        proto::envelope::Payload::InitializeResponse(_)
    ));

    let deadline = Instant::now() + Duration::from_secs(5);
    while statuses.is_empty() && Instant::now() < deadline {
        let _ = call_op(&mut stream, 2, "status", json!({}), &mut statuses).await?;
        if statuses.is_empty() {
            sleep(Duration::from_millis(50)).await;
        }
    }
    assert!(!statuses.is_empty(), "expected plugin_status.v1 snapshot");
    assert_eq!(statuses[0]["max_temp_celsius"], 82);
    assert!(statuses[0]["job_counts"].is_object());
    assert!(statuses[0].get("board_temp_celsius").is_some());

    let cap = dir.path().join("ipc-capture.jsonl");
    write_secret_capture(&cap)?;
    let insp = call_op(
        &mut stream,
        3,
        "capture_inspect",
        json!({ "path": cap.display().to_string() }),
        &mut statuses,
    )
    .await?;
    assert_eq!(insp["turns_with_secrets"], 1);

    let pruned = call_op(
        &mut stream,
        4,
        "capture_prune",
        json!({ "path": cap.display().to_string(), "drop_secrets": true, "dry_run": true }),
        &mut statuses,
    )
    .await?;
    assert_eq!(pruned["lines_removed_secrets"], 1);

    // Slot status over IPC on an empty dir.
    let slot_res = call_op(
        &mut stream,
        5,
        "slot_status",
        json!({ "slot_dir": dir.path().join("empty-slot").display().to_string() }),
        &mut statuses,
    )
    .await?;
    assert_eq!(slot_res["has_active"], false);

    // Plan a job, write worker-<job_id>.log, and fetch via `job_logs`.
    let job_out = dir.path().join("ipc-job-out");
    let planned = call_op(
        &mut stream,
        6,
        "plan_job",
        json!({
            "base_model": "Qwen/Qwen3-4B",
            "train_sft_path": dir.path().join("sft.jsonl").display().to_string(),
            "output_dir": job_out.display().to_string()
        }),
        &mut statuses,
    )
    .await?;
    let jid = planned["id"].as_str().expect("job id");
    fs::create_dir_all(&job_out)?;
    fs::write(
        job_out.join(format!("worker-{jid}.log")),
        "alpha\nbeta\ngamma\n",
    )?;

    let logs = call_op(
        &mut stream,
        7,
        "job_logs",
        json!({ "job_id": jid, "lines": 2 }),
        &mut statuses,
    )
    .await?;
    assert_eq!(logs["worker_log_tail"], json!(["beta", "gamma"]));

    assert_ipc_verify_bundle(&mut stream, dir.path(), &job_out, jid, &mut statuses).await?;

    drop(stream);
    let _ = timeout(Duration::from_secs(5), child.wait()).await;
    Ok(())
}

async fn assert_ipc_verify_bundle(
    stream: &mut LocalStream,
    root: &std::path::Path,
    job_out: &std::path::Path,
    jid: &str,
    statuses: &mut Vec<Value>,
) -> Result<()> {
    let adapter_dir = job_out.join("sft").join("adapter");
    fs::create_dir_all(&adapter_dir)?;
    fs::write(
        adapter_dir.join("adapter_model.safetensors"),
        b"ipc-adapter",
    )?;
    fs::write(adapter_dir.join("tokenizer_config.json"), b"{\"bos\":1}")?;
    let sft_file = root.join("sft.jsonl");
    fs::write(&sft_file, "{\"messages\":[]}\n")?;
    let spec =
        distill_core::JobSpec::new("Qwen/Qwen3-4B".to_string(), sft_file, job_out.to_path_buf());
    let parsed_id = distill_core::JobId::try_new(jid.to_string())?;
    distill_export::assemble_and_write_bundle_manifest(&distill_export::BundleAssemblyInput {
        job_id: &parsed_id,
        spec: &spec,
        adapter_dir: &adapter_dir,
        quant_gguf_path: None,
        quant_gguf_sha256: None,
        gate_decision: Some("GO"),
        promoted_slot_active: None,
        supervisor_elapsed_secs: Some(4.0),
        peak_temp_celsius: None,
        peak_power_mw: None,
    })?;
    let verified = call_op(
        stream,
        8,
        "verify_bundle",
        json!({ "path": job_out.display().to_string() }),
        statuses,
    )
    .await?;
    assert_eq!(verified["status"], "verified");

    // Exercise `distill` over IPC in dry_run mode against a 1-row plain-text suite.
    let tasks = root.join("ipc-tasks.jsonl");
    let cap = root.join("ipc-distill-cap.jsonl");
    fs::write(
        &tasks,
        "{\"id\":\"tr-ipc\",\"split\":\"train_replay\",\"prompt\":\"Say hi\",\"answer_any\":[\"hi\"],\"answer_forbidden\":[]}\n",
    )?;
    fs::write(
        &cap,
        "{\"ts\":1740000001,\"synthesized\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}],\"drafts\":[{\"model\":\"a\",\"content\":\"hi\"},{\"model\":\"b\",\"content\":\"hello\"}],\"final\":{\"content\":\"hi\"}}\n",
    )?;
    let distill_dry = call_op(
        stream,
        9,
        "distill",
        json!({
            "capture_paths": [cap.display().to_string()],
            "tasks_path": tasks.display().to_string(),
            "work_dir": root.join("ipc-distill-work").display().to_string(),
            "min_examples": 1,
            "dry_run": true
        }),
        statuses,
    )
    .await?;
    assert_eq!(distill_dry["status"], "dry_run_ready");
    Ok(())
}
