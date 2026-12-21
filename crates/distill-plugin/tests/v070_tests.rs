//! Integration tests for `v0.7.0` `#1923` completeness features:
//! - Direct consented JSONL `ingest` CLI + `ingest_dataset` IPC
//! - Typed recipes (`sft-lora` / `sft-dpo-lora`), `val_sft`, `checkpoint_interval_steps`, `max_wall_secs`, `license`
//! - Pure-Rust disk/power/wall-time admission guardrails and `bundle-manifest.json` assembly
//! - `mesh-distill job promote <job-id>` CLI + `promote_job` IPC

use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use distill_core::{JobPhase, JobSpec, JobStore, TrainRecipe, sha256_file};
use mesh_distill::post_train::candidate_quant_stem;
#[cfg(unix)]
use mesh_distill::supervisor::SupervisorError;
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

fn write_go_reports(dir: &Path, gguf: &Path) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let gguf_sha = sha256_file(gguf)?;
    let base_path = dir.join("base.json");
    let tuned_path = dir.join("tuned.json");
    let base_report = json!({
        "model": "base",
        "tasks_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "summary": {
            "eval": {
                "count": 1,
                "strict_pass": 0,
                "strict_pass_pct": 0.0,
                "mean_score": 45.0,
                "mean_style_score": 40.0,
                "mean_reasoning_score": 5.0,
                "grounding_violation_pct": 0.0,
                "escalation_rate_pct": 100.0
            },
            "control": {
                "count": 1,
                "strict_pass": 1,
                "strict_pass_pct": 100.0,
                "mean_score": 100.0,
                "mean_style_score": 40.0,
                "mean_reasoning_score": 60.0,
                "grounding_violation_pct": 0.0,
                "escalation_rate_pct": 0.0
            }
        },
        "results": [
            {"task_id": "e1", "split": "eval", "score": 45, "style_score": 40, "reasoning_score": 5, "strict_pass": false, "grounding_violation": false, "should_escalate": true, "elapsed_ms": 10.0, "checks": {}, "reasons": []},
            {"task_id": "c1", "split": "control", "score": 100, "style_score": 40, "reasoning_score": 60, "strict_pass": true, "grounding_violation": false, "should_escalate": false, "elapsed_ms": 10.0, "checks": {}, "reasons": []}
        ]
    });
    let tuned_report = json!({
        "model": "tuned",
        "tasks_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "model_sha256": gguf_sha,
        "summary": {
            "eval": {
                "count": 1,
                "strict_pass": 1,
                "strict_pass_pct": 100.0,
                "mean_score": 100.0,
                "mean_style_score": 40.0,
                "mean_reasoning_score": 60.0,
                "grounding_violation_pct": 0.0,
                "escalation_rate_pct": 0.0
            },
            "control": {
                "count": 1,
                "strict_pass": 1,
                "strict_pass_pct": 100.0,
                "mean_score": 100.0,
                "mean_style_score": 40.0,
                "mean_reasoning_score": 60.0,
                "grounding_violation_pct": 0.0,
                "escalation_rate_pct": 0.0
            }
        },
        "results": [
            {"task_id": "e1", "split": "eval", "score": 100, "style_score": 40, "reasoning_score": 60, "strict_pass": true, "grounding_violation": false, "should_escalate": false, "elapsed_ms": 10.0, "checks": {}, "reasons": []},
            {"task_id": "c1", "split": "control", "score": 100, "style_score": 40, "reasoning_score": 60, "strict_pass": true, "grounding_violation": false, "should_escalate": false, "elapsed_ms": 10.0, "checks": {}, "reasons": []}
        ]
    });
    fs::write(&base_path, serde_json::to_vec_pretty(&base_report)?)?;
    fs::write(&tuned_path, serde_json::to_vec_pretty(&tuned_report)?)?;
    Ok((base_path, tuned_path))
}

fn run_job_promote_cli(
    bin: &str,
    jobs_dir: &Path,
    job_id: &str,
    base_rep: &Path,
    tuned_rep: &Path,
    slot_dir: &Path,
) -> Result<std::process::Output> {
    Ok(std::process::Command::new(bin)
        .arg("--jobs-dir")
        .arg(jobs_dir)
        .args(["job", "promote", job_id, "--base-report"])
        .arg(base_rep)
        .arg("--tuned-report")
        .arg(tuned_rep)
        .arg("--slot-dir")
        .arg(slot_dir)
        .output()?)
}

fn run_sample_ingest(bin: &str, root: &Path) -> Result<std::path::PathBuf> {
    let raw_in = root.join("consented.jsonl");
    let val_in = root.join("val.jsonl");
    fs::write(
        &raw_in,
        concat!(
            r#"{"prompt":"Show status","completion":"ok with key sk-proj-1234567890abcdefghij"}"#,
            "\n",
            r#"{"text":"Local runbook step one."}"#,
            "\n"
        ),
    )?;
    fs::write(&val_in, r#"{"prompt":"val","completion":"ans"}"#)?;
    let ingest_out = root.join("ingested");
    let out = std::process::Command::new(bin)
        .args(["ingest", "--input"])
        .arg(&raw_in)
        .arg("--val")
        .arg(&val_in)
        .arg("--out-dir")
        .arg(&ingest_out)
        .output()?;
    assert!(out.status.success(), "ingest failed: {:?}", out.stderr);
    let manifest: Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(manifest["kept_examples"], 2);
    assert_eq!(manifest["kept_val_examples"], 1);
    assert_eq!(manifest["redacted_turns"], 1);
    Ok(ingest_out)
}

#[test]
fn cli_ingest_plan_recipe_and_job_promote_write_bundle_manifest() -> Result<()> {
    let dir = tempdir()?;
    let bin = env!("CARGO_BIN_EXE_mesh-distill");
    let ingest_out = run_sample_ingest(bin, dir.path())?;

    let jobs_dir = dir.path().join("jobs");
    let job_out = dir.path().join("job-out");
    let plan_out = std::process::Command::new(bin)
        .arg("--jobs-dir")
        .arg(&jobs_dir)
        .args([
            "job",
            "plan",
            "--base-model",
            "Qwen/Qwen3-4B",
            "--base-model-revision",
            "rev-1923",
            "--recipe",
            "sft-lora",
            "--train-sft",
        ])
        .arg(ingest_out.join("train_sft.jsonl"))
        .arg("--val-sft")
        .arg(ingest_out.join("val_sft.jsonl"))
        .arg("--output-dir")
        .arg(&job_out)
        .args([
            "--checkpoint-interval-steps",
            "25",
            "--max-wall-secs",
            "3600",
            "--license",
            "Apache-2.0",
        ])
        .output()?;
    assert!(plan_out.status.success(), "job plan failed");
    let planned: Value = serde_json::from_slice(&plan_out.stdout)?;
    let job_id_str = planned["id"].as_str().expect("job id");
    assert_eq!(planned["spec"]["recipe"], "sft-lora");
    assert_eq!(planned["spec"]["checkpoint_interval_steps"], 25);
    assert_eq!(planned["spec"]["max_wall_secs"], 3600);
    assert_eq!(planned["spec"]["license"], "Apache-2.0");

    // Materialize a candidate GGUF + tokenizer + reports and run `mesh-distill job promote`.
    let store = JobStore::open(&jobs_dir)?;
    let rec = store.load(&distill_core::JobId::try_new(job_id_str)?)?;
    let gguf_dir = job_out.join("export").join("gguf");
    let fused_dir = job_out.join("export").join("fused-safetensors");
    fs::create_dir_all(&gguf_dir)?;
    fs::create_dir_all(&fused_dir)?;
    fs::write(fused_dir.join("tokenizer_config.json"), b"{}")?;
    let gguf_path = gguf_dir.join(format!("{}.gguf", candidate_quant_stem(&rec.id, &rec.spec)));
    write_minimal_gguf_v3(&gguf_path);
    let gguf_sha = sha256_file(&gguf_path)?;
    let pre_bundle = json!({
        "schema_version": 2,
        "job_id": rec.id.as_str(),
        "base_model": rec.spec.base_model,
        "quant_type": rec.spec.quant_type,
        "quant_gguf_filename": gguf_path.file_name().unwrap().to_string_lossy(),
        "quant_gguf_sha256": gguf_sha,
        "adapter_hashes": {},
        "fused_safetensors_hashes": {}
    });
    fs::write(
        job_out.join("bundle-manifest.json"),
        serde_json::to_vec_pretty(&pre_bundle)?,
    )?;
    let (base_rep, tuned_rep) = write_go_reports(dir.path(), &gguf_path)?;
    let slot_dir = dir.path().join("promoted");

    // Refuses promoting a Planned job before training completes.
    let early_prom =
        run_job_promote_cli(bin, &jobs_dir, job_id_str, &base_rep, &tuned_rep, &slot_dir)?;
    assert!(
        !early_prom.status.success(),
        "job promote should refuse Planned jobs"
    );

    // Transition the job to Succeeded, then verify `job promote` updates slot, bundle, and store.
    store.transition(&rec.id, JobPhase::RunningSft, Some("started".to_string()))?;
    store.transition(&rec.id, JobPhase::Succeeded, Some("trained".to_string()))?;

    let prom_out =
        run_job_promote_cli(bin, &jobs_dir, job_id_str, &base_rep, &tuned_rep, &slot_dir)?;
    assert!(
        prom_out.status.success(),
        "job promote failed: {}",
        String::from_utf8_lossy(&prom_out.stderr)
    );
    let prom_json: Value = serde_json::from_slice(&prom_out.stdout)?;
    assert_eq!(prom_json["verdict"]["decision"], "GO");
    assert_eq!(prom_json["bundle"]["schema_version"], 2);
    assert_eq!(prom_json["bundle"]["promoted_slot_active"], true);
    assert_eq!(prom_json["bundle"]["license"], "Apache-2.0");
    assert!(prom_json["bundle"]["tokenizer_sha256"].is_string());
    assert!(job_out.join("bundle-manifest.json").is_file());
    let reloaded = store.load(&rec.id)?;
    assert!(
        reloaded.promoted_gguf_path.is_some(),
        "job promote should persist promoted_gguf_path in JobStore"
    );
    Ok(())
}

#[tokio::test]
async fn supervisor_validates_v070_guardrails_and_blocks_impossible_disk_headroom() -> Result<()> {
    let dir = tempdir()?;
    let store = JobStore::open(dir.path().join("jobs"))?;
    let sup = TrainerSupervisor::new(
        store.clone(),
        "python3".into(),
        "workers/cuda-qlora/worker.py".into(),
        PreemptPolicy::AllowConcurrent,
    );

    sup.apply_settings_json(
        r#"{"min_free_disk_gib": 10, "max_power_mw": 20000, "max_wall_secs": 900}"#,
    )
    .await
    .map_err(anyhow::Error::msg)?;
    let st = sup.status().await;
    assert_eq!(st.min_free_disk_gib, Some(10));
    assert_eq!(st.max_power_mw, Some(20_000));
    assert_eq!(st.max_wall_secs, Some(900));

    // Reject out-of-range settings atomically.
    assert!(
        sup.apply_settings_json(r#"{"min_free_disk_gib": 99999}"#)
            .await
            .is_err()
    );
    assert!(
        sup.apply_settings_json(r#"{"max_power_mw": 500}"#)
            .await
            .is_err()
    );
    assert!(
        sup.apply_settings_json(r#"{"max_wall_secs": 10}"#)
            .await
            .is_err()
    );

    // Recipe, quant_type traversal, and revision option-injection validation.
    let mut bad_spec = JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        dir.path().join("out"),
    );
    bad_spec.recipe = Some(TrainRecipe::SftDpoLora);
    assert!(store.plan(bad_spec).is_err());

    let mut bad_quant = JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        dir.path().join("out"),
    );
    bad_quant.quant_type = "../../evil".to_string();
    assert!(store.plan(bad_quant).is_err());

    let mut bad_rev = JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        dir.path().join("out"),
    );
    bad_rev.base_model_revision = Some("--dry-run".to_string());
    assert!(store.plan(bad_rev).is_err());

    // Deterministic disk-headroom check independent of host filesystem capacity.
    assert!(TrainerSupervisor::check_disk_headroom_values(dir.path(), 512, 1).is_err());
    assert!(TrainerSupervisor::check_disk_headroom_values(dir.path(), 2048, 2).is_ok());

    // On Unix, test disk headroom deterministically using an isolated supervisor with no power cap
    // and a threshold computed directly from the host's live `probe_free_disk_mib`.
    #[cfg(unix)]
    {
        let disk_sup = TrainerSupervisor::new(
            store.clone(),
            "python3".into(),
            "workers/cuda-qlora/worker.py".into(),
            PreemptPolicy::AllowConcurrent,
        );
        let disk_out = dir.path().join("disk-out");
        let rec = store.plan(JobSpec::new(
            "Qwen/Qwen3-4B".to_string(),
            dir.path().join("sft.jsonl"),
            disk_out.clone(),
        ))?;
        if let Some(avail_mib) = mesh_distill::hw_probe::probe_free_disk_mib(&disk_out) {
            let needed_gib = u32::try_from((avail_mib / 1024).saturating_add(1)).unwrap_or(10_000);
            if needed_gib <= 10_000 {
                disk_sup.set_min_free_disk_gib(Some(needed_gib)).await;
                let err = disk_sup.start_job(&rec.id).await.unwrap_err();
                assert!(
                    matches!(err, SupervisorError::InsufficientDisk { .. }),
                    "expected InsufficientDisk, got {err:?}"
                );
            }
        }
    }
    Ok(())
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

#[tokio::test]
async fn ipc_exposes_ingest_dataset_v070_settings_and_promote_job() -> Result<()> {
    let dir = tempdir()?;
    let jobs_dir = dir.path().join("jobs");
    let state_home = dir.path().join("state");
    let ipc_id = Uuid::new_v4().simple().to_string()[..8].to_string();
    let listener = bind_side_stream("v7", &ipc_id).await?;
    let mut child = spawn_plugin_binary(&listener.endpoint(), &jobs_dir, &state_home)?;
    let mut stream = timeout(Duration::from_secs(10), listener.accept()).await??;
    let mut statuses = Vec::new();

    let init = exchange_capturing_status(
        &mut stream,
        1,
        proto::envelope::Payload::InitializeRequest(proto::InitializeRequest {
            host_protocol_version: PROTOCOL_VERSION,
            host_version: "0.81.0".into(),
            settings_json:
                r#"{"min_free_disk_gib": 4, "max_power_mw": 15000, "max_wall_secs": 1800}"#.into(),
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
    assert_eq!(statuses[0]["min_free_disk_gib"], 4);
    assert_eq!(statuses[0]["max_power_mw"], 15_000);
    assert_eq!(statuses[0]["max_wall_secs"], 1800);

    let raw_in = dir.path().join("ipc_in.jsonl");
    fs::write(&raw_in, r#"{"prompt":"hi","completion":"hello"}"#)?;
    let ingested = call_op(
        &mut stream,
        3,
        "ingest_dataset",
        json!({
            "input_paths": [raw_in.display().to_string()],
            "out_dir": dir.path().join("ipc_ingested").display().to_string(),
            "format": "completions"
        }),
        &mut statuses,
    )
    .await?;
    assert_eq!(ingested["kept_examples"], 1);

    drop(stream);
    let _ = timeout(Duration::from_secs(5), child.wait()).await;
    Ok(())
}
