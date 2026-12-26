//! Integration tests for `v0.2.0` features:
//! 1. Idle-cooldown automatic resumption of `Preempted` jobs (with mid-cooldown reset).
//! 2. Automated post-training GGUF quantization, `#2575` Go/No-Go live evaluation, and atomic slot promotion / rejection.
//! 3. Open-traffic `#3298` JSON-Schema and tool-call dataset preparation via CLI and Mesh-LLM v3 plugin IPC.

use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use distill_core::{JobId, JobPhase, JobSpec, JobStore, Split, sha256_file};
use distill_export::PromotedSlot;
use mesh_distill::cli::{DEFAULT_WORKER_PYTHON, DEFAULT_WORKER_SCRIPT};
use mesh_distill::eval_client::{GradeEndpointOptions, evaluate_endpoint, write_eval_report};
use mesh_distill::mesh_adapter::build_manifest;
use mesh_distill::post_train::{PostTrainOptions, build_post_train_pipeline, candidate_quant_stem};
use mesh_distill::supervisor::{PreemptPolicy, TrainerSupervisor};
use mesh_llm_plugin::{
    LocalStream, PROTOCOL_VERSION, bind_side_stream, host_capabilities, proto, read_envelope,
    write_envelope,
};
use serde_json::{Value, json};
use tempfile::tempdir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::time::{sleep, timeout};
use uuid::Uuid;

fn probe_python3(candidate: &Path) -> bool {
    let Ok(mut child) = std::process::Command::new(candidate)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return false;
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(_) => return false,
        }
    };
    if !status.success() {
        return false;
    }
    let mut out = String::new();
    if let Some(mut stdout) = child.stdout.take() {
        use std::io::Read;
        let _ = stdout.read_to_string(&mut out);
    }
    if let Some(mut stderr) = child.stderr.take() {
        use std::io::Read;
        let _ = stderr.read_to_string(&mut out);
    }
    out.lines()
        .any(|line| line.trim_start().starts_with("Python 3."))
}

static PYTHON_BIN: LazyLock<PathBuf> = LazyLock::new(|| {
    let candidates: &[&str] = if cfg!(windows) {
        &["python", "python3"]
    } else {
        &["python3", "python"]
    };
    if let Some(path_os) = std::env::var_os("PATH") {
        let dirs: Vec<PathBuf> = std::env::split_paths(&path_os).collect();
        let exts: &[&str] = if cfg!(windows) { &[".exe", ""] } else { &[""] };
        for base in candidates {
            for dir in &dirs {
                // Windows Store App Execution Aliases under WindowsApps exit non-zero or launch the Store UI (python/cpython#85501).
                if cfg!(windows)
                    && dir
                        .to_string_lossy()
                        .to_ascii_lowercase()
                        .contains("windowsapps")
                {
                    continue;
                }
                for ext in exts {
                    let full = dir.join(format!("{base}{ext}"));
                    if full.is_file() && probe_python3(&full) {
                        return std::path::absolute(&full).unwrap_or(full);
                    }
                }
            }
        }
    }
    PathBuf::from(DEFAULT_WORKER_PYTHON)
});

fn obs_event(seq: u64, exec_id: u64, started: bool) -> proto::InferenceObservationEvent {
    let kind = if started {
        proto::inference_observation_event::Kind::Started(proto::InferenceExecutionStarted {
            model: "Qwen3-4B".to_string(),
            operation: proto::InferenceOperation::ChatCompletion as i32,
            streaming: true,
        })
    } else {
        proto::inference_observation_event::Kind::Ended(proto::InferenceExecutionEnded {
            outcome: proto::InferenceExecutionOutcome::Completed as i32,
        })
    };
    proto::InferenceObservationEvent {
        sequence: seq,
        at_unix_ns: seq * 1_000_000,
        execution_id: exec_id,
        kind: Some(kind),
    }
}

fn obs_batch(
    seq: u64,
    events: Vec<proto::InferenceObservationEvent>,
) -> proto::InferenceObservationBatch {
    proto::InferenceObservationBatch {
        host_generation: 1,
        watermark_unix_ns: seq * 1_000_000,
        loss: None,
        resync: None,
        events,
    }
}

fn write_mock_skippy_quantize(dir: &Path) -> PathBuf {
    let py_impl = dir.join("mock_quantize.py");
    fs::write(
        &py_impl,
        concat!(
            "import hashlib, pathlib, struct, sys\n",
            "out_path = pathlib.Path(sys.argv[-2] if sys.argv[1] == 'quantize' else sys.argv[-1])\n",
            "out_path.parent.mkdir(parents=True, exist_ok=True)\n",
            "seq_path = pathlib.Path(__file__).with_name('mock_quantize_seq.txt')\n",
            "seq = int(seq_path.read_text(encoding='utf-8')) + 1 if seq_path.exists() else 1\n",
            "seq_path.write_text(str(seq), encoding='utf-8')\n",
            "hdr = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)\n",
            "tensor = struct.pack('<Q', 1) + b'w' + struct.pack('<IQIQ', 1, 1, 0, 0)\n",
            "tag = hashlib.sha256(f'{seq}:{out_path.name}'.encode('utf-8')).digest()\n",
            "out_path.write_bytes(hdr + tensor + tag + (b'\\x00' * 32))\n",
        ),
    )
    .expect("write mock_quantize.py");

    if cfg!(windows) {
        let cmd_path = dir.join("mock-skippy-quantize.cmd");
        fs::write(
            &cmd_path,
            format!(
                "@echo off\r\n\"{}\" \"{}\" %*\r\n",
                PYTHON_BIN.display(),
                py_impl.display()
            ),
        )
        .expect("write mock-skippy-quantize.cmd");
        cmd_path
    } else {
        let sh_path = dir.join("mock-skippy-quantize.sh");
        fs::write(
            &sh_path,
            format!(
                "#!/usr/bin/env sh\nexec \"{}\" \"{}\" \"$@\"\n",
                PYTHON_BIN.display(),
                py_impl.display()
            ),
        )
        .expect("write mock-skippy-quantize.sh");
        #[cfg(unix)]
        {
            let mut perms = fs::metadata(&sh_path).expect("stat sh").permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&sh_path, perms).expect("chmod sh");
        }
        sh_path
    }
}

fn write_resumable_worker(dir: &Path, ready_port: u16) -> Result<PathBuf> {
    let worker_script = dir.join("resumable_worker.py");
    fs::write(
        &worker_script,
        format!(
            concat!(
                "import json, pathlib, socket, sys, time\n",
                "env = json.loads(sys.stdin.readline())\n",
                "out = pathlib.Path(env['spec']['output_dir'])\n",
                "out.mkdir(parents=True, exist_ok=True)\n",
                "attempt1 = out / 'attempt1.marker'\n",
                "if not attempt1.exists():\n",
                "    attempt1.write_text('started', encoding='utf-8')\n",
                "    s = socket.create_connection(('127.0.0.1', {port}))\n",
                "    s.sendall(b'1')\n",
                "    s.close()\n",
                "    time.sleep(30)\n",
                "else:\n",
                "    (out / 'resumed_ok.txt').write_text(env['job_id'], encoding='utf-8')\n",
                "    sys.exit(0)\n",
            ),
            port = ready_port,
        ),
    )?;
    Ok(worker_script)
}

fn write_export_worker_and_tasks(dir: &Path) -> Result<(PathBuf, PathBuf)> {
    let worker_script = dir.join("export_worker.py");
    fs::write(
        &worker_script,
        concat!(
            "import json, pathlib, sys\n",
            "env = json.loads(sys.stdin.readline())\n",
            "out = pathlib.Path(env['spec']['output_dir'])\n",
            "adapter = out / 'sft' / 'adapter'\n",
            "fused = out / 'export' / 'fused-safetensors'\n",
            "adapter.mkdir(parents=True, exist_ok=True)\n",
            "fused.mkdir(parents=True, exist_ok=True)\n",
            "(adapter / 'adapter_config.json').write_text('{\"r\":16}', encoding='utf-8')\n",
            "(fused / 'model.safetensors').write_bytes(b'SAFETENSORS')\n",
        ),
    )?;
    let tasks_path = dir.join("eval_tasks.jsonl");
    let rows = [
        json!({
            "id": "eval-1",
            "split": "eval",
            "task_type": "exec",
            "exec_kind": "sql",
            "prompt": "Query ok column from nodes table.",
            "public_cases": [{
                "setup_sql": "CREATE TABLE nodes(ok INTEGER); INSERT INTO nodes VALUES (1);",
                "expected": [[1]]
            }],
            "hidden_cases": [{
                "setup_sql": "CREATE TABLE nodes(ok INTEGER); INSERT INTO nodes VALUES (0);",
                "expected": [[0]]
            }]
        }),
        json!({
            "id": "ctrl-1",
            "split": "control",
            "task_type": "control",
            "prompt": "Explain Raft log replication in plain-text.",
            "answer_any": ["quorum", "log"]
        }),
    ];
    fs::write(
        &tasks_path,
        rows.iter()
            .map(|r| serde_json::to_string(r).expect("serialize eval task"))
            .collect::<Vec<_>>()
            .join("\n"),
    )?;
    Ok((worker_script, tasks_path))
}

async fn read_full_http_request(stream: &mut tokio::net::TcpStream) -> Option<String> {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0_u8; 2048];
    loop {
        let n = stream.read(&mut chunk).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(hdr_end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let body_start = hdr_end + 4;
            let hdr_str = String::from_utf8_lossy(&buf[..hdr_end]);
            let content_len = hdr_str
                .lines()
                .find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    k.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            if buf.len() >= body_start + content_len {
                break;
            }
        }
    }
    Some(String::from_utf8_lossy(&buf).into_owned())
}

async fn spawn_mock_eval_server(
    pass_eval: bool,
    served_model_id: String,
    digest_source_gguf: Option<PathBuf>,
) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind eval server");
    let addr = listener.local_addr().expect("eval server addr");
    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let Some(req_text) = read_full_http_request(&mut stream).await else {
                continue;
            };
            let live_sha = digest_source_gguf
                .as_deref()
                .and_then(|p| sha256_file(p).ok());
            let body = if req_text.starts_with("GET /v1/models ") {
                let mut entry = json!({ "id": served_model_id, "object": "model" });
                if let Some(sha) = &live_sha {
                    entry["model_sha256"] = Value::String(sha.clone());
                }
                serde_json::to_string(&json!({
                    "object": "list",
                    "data": [entry]
                }))
                .expect("serialize mock models list")
            } else {
                let is_control = req_text.contains("Raft log replication");
                let content = if is_control {
                    "Raft replicates an ordered log across a quorum of nodes."
                } else if pass_eval {
                    "{\"kind\":\"sql\",\"solution\":\"SELECT ok FROM nodes;\",\"why\":\"Select ok column from nodes.\"}"
                } else {
                    "{\"kind\":\"sql\",\"solution\":\"SELECT 99 AS ok;\",\"why\":\"Hardcoded wrong query.\"}"
                };
                let mut resp_json = json!({
                    "model": served_model_id,
                    "choices": [{
                        "message": { "role": "assistant", "content": content },
                        "finish_reason": "stop"
                    }]
                });
                if let Some(sha) = &live_sha {
                    resp_json["model_sha256"] = Value::String(sha.clone());
                }
                serde_json::to_string(&resp_json).expect("serialize mock completion")
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });
    (format!("http://{addr}/v1"), handle)
}

async fn write_baseline_eval_report(
    base_url: &str,
    tasks_path: &Path,
    out_path: &Path,
) -> Result<()> {
    let url_clone = base_url.to_string();
    let tasks_clone = tasks_path.to_path_buf();
    let base_out = out_path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let rep = evaluate_endpoint(&GradeEndpointOptions {
            base_url: &url_clone,
            model: "Qwen/Qwen3-4B",
            model_gguf: None,
            tasks_path: &tasks_clone,
            splits: &[Split::Eval, Split::Control],
            max_tokens: 256,
            timeout_secs: 10,
            api_key: None,
        })
        .expect("evaluate baseline");
        write_eval_report(&rep, &base_out).expect("write base report");
    })
    .await?;
    Ok(())
}

fn write_sample_open_turn_capture(dir: &Path) -> Result<PathBuf> {
    let capture_path = dir.join("open-turns.jsonl");
    let turn = json!({
        "synthesized": true,
        "tools": [{
            "type": "function",
            "function": {
                "name": "fetch_peer_health",
                "parameters": {
                    "type": "object",
                    "required": ["node_id"],
                    "additionalProperties": false,
                    "properties": {
                        "node_id": { "type": "string", "minLength": 2 }
                    }
                }
            }
        }],
        "tool_choice": "required",
        "messages": [{"role": "user", "content": "Check health of peer orin-nano"}],
        "drafts": [
            {"model": "d1", "text": "<tool_call>{\"name\":\"fetch_peer_health\",\"arguments\":{\"node_id\":\"orin-nano\"}}</tool_call>"},
            {"model": "d2", "text": "<tool_call>{\"name\":\"fetch_peer_health\",\"arguments\":{\"bad\":true}}</tool_call>"}
        ],
        "final": {
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "type": "function",
                "function": { "name": "fetch_peer_health", "arguments": "{\"node_id\":\"orin-nano\"}" }
            }]
        }
    });
    fs::write(
        &capture_path,
        format!("{}\n", serde_json::to_string(&turn)?),
    )?;
    Ok(capture_path)
}

fn spawn_plugin_binary(endpoint: &str, jobs_dir: &Path) -> Result<Child> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mesh-distill"));
    cmd.env("MESH_LLM_PLUGIN_ENDPOINT", endpoint)
        .env("MESH_LLM_PLUGIN_NAME", "mesh-distill")
        .env("RUST_LOG", "warn")
        .arg("--jobs-dir")
        .arg(jobs_dir)
        .arg("--worker-python")
        .arg(&*PYTHON_BIN)
        .arg("--auto-resume-idle-secs")
        .arg("90")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    Ok(cmd.spawn()?)
}

async fn exchange_ipc(
    stream: &mut LocalStream,
    id: u64,
    payload: proto::envelope::Payload,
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
        let response = timeout(Duration::from_secs(10), read_envelope(stream)).await??;
        if let Some(proto::envelope::Payload::PublishPluginStatusRequest(_)) = &response.payload {
            write_envelope(
                stream,
                &proto::Envelope {
                    protocol_version: PROTOCOL_VERSION,
                    plugin_id: "mesh-distill".into(),
                    request_id: response.request_id,
                    payload: Some(proto::envelope::Payload::PublishPluginStatusResponse(
                        proto::PublishPluginStatusResponse::default(),
                    )),
                },
            )
            .await?;
            continue;
        }
        assert_eq!(response.request_id, id);
        return response.payload.context("missing IPC response payload");
    }
}

async fn call_ipc_op(stream: &mut LocalStream, id: u64, op: &str, input: Value) -> Result<Value> {
    let payload = exchange_ipc(
        stream,
        id,
        proto::envelope::Payload::InvokeServiceRequest(proto::InvokeServiceRequest {
            kind: proto::ServiceKind::Operation as i32,
            service_name: op.into(),
            input_json: input.to_string(),
            invocation_id: None,
        }),
    )
    .await?;
    let proto::envelope::Payload::InvokeServiceResponse(resp) = payload else {
        bail!("expected InvokeServiceResponse for {op}, got {payload:?}");
    };
    if resp.is_error {
        bail!("operation {op} returned error: {}", resp.output_json);
    }
    let parsed: Value = serde_json::from_str(&resp.output_json)?;
    Ok(parsed.get("structuredContent").cloned().unwrap_or(parsed))
}

#[test]
fn manifest_declares_platform_default_worker_script_and_auto_resume_setting() {
    let manifest = build_manifest("mesh-distill");
    let schema = manifest.config_schema.expect("config_schema");
    let script_setting = schema
        .settings
        .iter()
        .find(|s| s.key == "worker_script")
        .expect("worker_script setting");
    assert_eq!(
        script_setting
            .default_json
            .as_deref()
            .map(|raw| serde_json::from_str::<Value>(raw).expect("parse default_json")),
        Some(json!(DEFAULT_WORKER_SCRIPT))
    );
    let resume_setting = schema
        .settings
        .iter()
        .find(|s| s.key == "auto_resume_idle_secs")
        .expect("auto_resume_idle_secs setting");
    assert_eq!(
        resume_setting
            .default_json
            .as_deref()
            .map(|raw| serde_json::from_str::<Value>(raw).expect("parse default_json")),
        Some(json!(0))
    );
}

#[tokio::test]
async fn idle_cooldown_resets_on_mid_cooldown_inference_and_auto_resumes_when_quiet() -> Result<()>
{
    let dir = tempdir()?;
    let store = JobStore::open(dir.path().join("jobs"))?;
    let ready_listener = TcpListener::bind("127.0.0.1:0").await?;
    let worker_script = write_resumable_worker(dir.path(), ready_listener.local_addr()?.port())?;

    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
        worker_script,
        PreemptPolicy::PreemptOnInference,
    );
    sup.apply_settings_json(r#"{"auto_resume_idle_secs":45}"#)
        .await
        .expect("apply auto_resume_idle_secs");
    assert_eq!(sup.status().await.auto_resume_idle_secs, 45);
    sup.set_auto_resume_cooldown(Some(Duration::from_millis(400)))
        .await;
    assert_eq!(sup.status().await.auto_resume_idle_secs, 1);

    sup.apply_observation_snapshot(&proto::InferenceObservationSnapshot {
        host_generation: 1,
        next_sequence: 1,
        taken_at_unix_ns: 1,
        ready_models: vec![],
        active: vec![],
    })
    .await;

    let out_dir = dir.path().join("job-out");
    let job = store.plan(JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        out_dir.clone(),
    ))?;
    sup.start_job(&job.id).await?;

    let (mut ready_conn, _) = timeout(Duration::from_secs(5), ready_listener.accept()).await??;
    let mut byte = [0_u8; 1];
    ready_conn.read_exact(&mut byte).await?;
    assert_eq!(&byte, b"1");

    sup.apply_observation_batch(obs_batch(2, vec![obs_event(2, 101, true)]))
        .await;
    assert_eq!(store.load(&job.id)?.phase, JobPhase::Preempted);

    sup.apply_observation_batch(obs_batch(3, vec![obs_event(3, 101, false)]))
        .await;
    sleep(Duration::from_millis(100)).await;

    sup.apply_observation_batch(obs_batch(4, vec![obs_event(4, 102, true)]))
        .await;
    sleep(Duration::from_millis(450)).await;
    assert_eq!(store.load(&job.id)?.phase, JobPhase::Preempted);
    assert!(!out_dir.join("resumed_ok.txt").exists());

    sup.apply_observation_batch(obs_batch(5, vec![obs_event(5, 102, false)]))
        .await;
    sleep(Duration::from_millis(200)).await;
    sup.apply_observation_batch(obs_batch(
        6,
        vec![obs_event(6, 103, true), obs_event(7, 103, false)],
    ))
    .await;
    // The batch-5 timer had ~200 ms left; the Started+Ended batch must renew the full 400 ms cooldown.
    sleep(Duration::from_millis(280)).await;
    assert_eq!(
        store.load(&job.id)?.phase,
        JobPhase::Preempted,
        "Started+Ended batch must renew the cooldown rather than resuming at the earlier deadline"
    );
    assert!(!out_dir.join("resumed_ok.txt").exists());

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let settled = sup.status().await;
        let rec = store.load(&job.id)?;
        if rec.phase == JobPhase::Succeeded && settled.idle_gpu {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for auto-resumed job (phase: {:?})",
            rec.phase
        );
        sleep(Duration::from_millis(40)).await;
    }

    assert_eq!(
        fs::read_to_string(out_dir.join("resumed_ok.txt"))?,
        job.id.as_str()
    );
    Ok(())
}

fn build_live_eval_spec(
    sft_path: PathBuf,
    output_dir: PathBuf,
    mock_quantize: &Path,
    base_report_path: &Path,
    eval_url: String,
    tasks_path: &Path,
    promote_slot: &Path,
) -> Result<JobSpec> {
    let mut spec = JobSpec::new("Qwen/Qwen3-4B".to_string(), sft_path, output_dir);
    spec.post_train = build_post_train_pipeline(PostTrainOptions {
        export_gguf: true,
        skippy_quantize_bin: Some(mock_quantize.to_path_buf()),
        promote_base_report: Some(base_report_path.to_path_buf()),
        promote_eval_url: Some(eval_url),
        promote_tasks: Some(tasks_path.to_path_buf()),
        promote_slot_dir: Some(promote_slot.to_path_buf()),
        ..PostTrainOptions::default()
    })?;
    Ok(spec)
}

#[tokio::test]
async fn post_train_quantizes_grades_live_endpoint_and_promotes_or_rejects() -> Result<()> {
    let dir = tempdir()?;
    let store = JobStore::open(dir.path().join("jobs"))?;
    let mock_quantize = write_mock_skippy_quantize(dir.path());
    let (worker_script, tasks_path) = write_export_worker_and_tasks(dir.path())?;

    let (base_url, base_srv) =
        spawn_mock_eval_server(false, "Qwen/Qwen3-4B".to_string(), None).await;
    let base_report_path = dir.path().join("base-report.json");
    write_baseline_eval_report(&base_url, &tasks_path, &base_report_path).await?;

    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
        worker_script,
        PreemptPolicy::AllowConcurrent,
    );

    // 1. Endpoint serving wrong/stale model ID must be rejected as Failed (not promoted!).
    let promote_slot = dir.path().join("slot-shared");
    let shared_out = dir.path().join("out-shared");
    let stale_spec = build_live_eval_spec(
        dir.path().join("sft.jsonl"),
        shared_out.clone(),
        &mock_quantize,
        &base_report_path,
        base_url,
        &tasks_path,
        &promote_slot,
    )?;
    let stale_job = store.plan(stale_spec)?;
    sup.start_job(&stale_job.id).await?;
    let settled_stale = sup.wait_until_settled(&stale_job.id).await?;
    base_srv.abort();
    assert_eq!(settled_stale.phase, JobPhase::Failed);
    assert!(!promote_slot.join("active.json").exists());

    // 2. Endpoint confirming candidate GGUF digest + passing GO -> Succeeded + active.json!
    let go_id = JobId::try_new("job-go-live")?;
    let template_spec = JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        shared_out.clone(),
    );
    let go_stem = candidate_quant_stem(&go_id, &template_spec);
    let go_gguf_path = shared_out
        .join("export")
        .join("gguf")
        .join(format!("{go_stem}.gguf"));
    let (url_go, srv_go) = spawn_mock_eval_server(true, go_stem, Some(go_gguf_path)).await;
    let spec_go = build_live_eval_spec(
        dir.path().join("sft.jsonl"),
        shared_out.clone(),
        &mock_quantize,
        &base_report_path,
        url_go,
        &tasks_path,
        &promote_slot,
    )?;
    let job_go = store.plan_with_id(go_id, spec_go)?;
    sup.start_job(&job_go.id).await?;

    // Quiet-host check: poll store.load directly without calling sup.status() or wait_until_settled!
    let deadline = Instant::now() + Duration::from_secs(10);
    let settled_go = loop {
        let rec = store.load(&job_go.id)?;
        if rec.phase.is_terminal() {
            break rec;
        }
        assert!(Instant::now() < deadline, "quiet-host post_train timed out");
        sleep(Duration::from_millis(50)).await;
    };
    srv_go.abort();
    assert_eq!(settled_go.phase, JobPhase::Succeeded);
    let settled_go = sup.wait_until_settled(&job_go.id).await?;
    let promoted_gguf = settled_go
        .promoted_gguf_path
        .expect("promoted_gguf_path recorded on Succeeded job");
    let approved_sha = sha256_file(&promoted_gguf)?;

    // 3. Second job in the SAME shared_out dir returning NO-GO must NOT overwrite job_go's GGUF!
    let reject_id = JobId::try_new("job-reject-live")?;
    let reject_stem = candidate_quant_stem(&reject_id, &job_go.spec);
    let reject_gguf_path = shared_out
        .join("export")
        .join("gguf")
        .join(format!("{reject_stem}.gguf"));
    assert_ne!(reject_gguf_path, promoted_gguf);
    let (fail_url, fail_srv) =
        spawn_mock_eval_server(false, reject_stem, Some(reject_gguf_path)).await;
    let reject_spec = build_live_eval_spec(
        dir.path().join("sft.jsonl"),
        shared_out,
        &mock_quantize,
        &base_report_path,
        fail_url,
        &tasks_path,
        &promote_slot,
    )?;
    let reject_job = store.plan_with_id(reject_id, reject_spec)?;
    sup.start_job(&reject_job.id).await?;
    let settled_reject = sup.wait_until_settled(&reject_job.id).await?;
    fail_srv.abort();

    assert_eq!(settled_reject.phase, JobPhase::RejectedByGate);
    assert!(settled_reject.promoted_gguf_path.is_none());
    let slot: PromotedSlot =
        serde_json::from_str(&fs::read_to_string(promote_slot.join("active.json"))?)?;
    assert_eq!(slot.active_gguf, promoted_gguf);
    assert_eq!(sha256_file(&slot.active_gguf)?, approved_sha);
    Ok(())
}

#[tokio::test]
async fn open_traffic_prepare_works_over_cli_and_mesh_plugin_ipc() -> Result<()> {
    let dir = tempdir()?;
    let capture_path = write_sample_open_turn_capture(dir.path())?;

    let cli_out = dir.path().join("cli-prepared");
    let status = std::process::Command::new(env!("CARGO_BIN_EXE_mesh-distill"))
        .args([
            "prepare",
            "--open-traffic",
            "--recover-verified-drafts",
            "--capture",
        ])
        .arg(&capture_path)
        .arg("--out-dir")
        .arg(&cli_out)
        .status()?;
    assert!(status.success(), "CLI prepare --open-traffic failed");
    assert!(cli_out.join("train_sft.jsonl").is_file());
    assert!(cli_out.join("train_dpo.jsonl").is_file());

    let bad_cli = std::process::Command::new(env!("CARGO_BIN_EXE_mesh-distill"))
        .args([
            "prepare",
            "--open-traffic",
            "--tasks",
            "ignored.jsonl",
            "--capture",
        ])
        .arg(&capture_path)
        .arg("--out-dir")
        .arg(dir.path().join("cli-rejected"))
        .output()?;
    assert!(
        !bad_cli.status.success(),
        "--open-traffic with --tasks must fail"
    );

    let ipc_id = Uuid::new_v4().simple().to_string()[..8].to_string();
    let ipc_listener = bind_side_stream("v2", &ipc_id).await?;
    let jobs_dir = dir.path().join("ipc-jobs");
    let mut child = spawn_plugin_binary(&ipc_listener.endpoint(), &jobs_dir)?;
    let mut stream = timeout(Duration::from_secs(10), ipc_listener.accept()).await??;

    let init = exchange_ipc(
        &mut stream,
        1,
        proto::envelope::Payload::InitializeRequest(proto::InitializeRequest {
            host_protocol_version: PROTOCOL_VERSION,
            host_version: "0.81.0".into(),
            settings_json: "{}".into(),
            host_capabilities: vec![host_capabilities::PLUGIN_STATUS.into()],
            ..Default::default()
        }),
    )
    .await?;
    assert!(matches!(
        init,
        proto::envelope::Payload::InitializeResponse(_)
    ));

    let st = call_ipc_op(&mut stream, 2, "status", json!({})).await?;
    assert_eq!(st["supervisor"]["auto_resume_idle_secs"], 90);

    let ipc_out = dir.path().join("ipc-prepared");
    let prep = call_ipc_op(
        &mut stream,
        3,
        "prepare",
        json!({
            "capture_paths": [capture_path.display().to_string()],
            "out_dir": ipc_out.display().to_string(),
            "open_traffic": true,
            "recover_verified_drafts": true
        }),
    )
    .await?;
    assert_eq!(prep["stats"]["kept_examples"], 1);
    assert_eq!(prep["stats"]["kept_dpo_pairs"], 1);

    let planned = call_ipc_op(
        &mut stream,
        4,
        "plan_job",
        json!({
            "base_model": "Qwen/Qwen3-4B",
            "train_sft_path": ipc_out.join("train_sft.jsonl").display().to_string(),
            "train_dpo_path": ipc_out.join("train_dpo.jsonl").display().to_string(),
            "output_dir": dir.path().join("ipc-job-out").display().to_string(),
            "export_gguf": true
        }),
    )
    .await?;
    assert!(planned["spec"]["post_train"]["quantize"].is_object());

    drop(stream);
    let _ = timeout(Duration::from_secs(5), child.wait()).await;
    Ok(())
}

#[tokio::test]
async fn cancel_active_worker_schedules_auto_resume_and_abandoned_gate_reconciles() -> Result<()> {
    let dir = tempdir()?;
    let store = JobStore::open(dir.path().join("jobs"))?;
    let ready_listener = TcpListener::bind("127.0.0.1:0").await?;
    let worker_script = write_resumable_worker(dir.path(), ready_listener.local_addr()?.port())?;

    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
        worker_script,
        PreemptPolicy::PreemptOnInference,
    );
    sup.apply_observation_snapshot(&proto::InferenceObservationSnapshot {
        host_generation: 1,
        next_sequence: 1,
        taken_at_unix_ns: 1,
        ready_models: vec![],
        active: vec![],
    })
    .await;

    // 1. Preempt job_a on inference, then start job_b while auto-resume is disabled; enable
    //    auto-resume while job_b is active, cancel job_b, and verify job_a auto-resumes!
    let out_a = dir.path().join("out-a");
    let job_a = store.plan(JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        out_a.clone(),
    ))?;
    sup.start_job(&job_a.id).await?;
    let (mut conn_a, _) = timeout(Duration::from_secs(5), ready_listener.accept()).await??;
    let mut byte = [0_u8; 1];
    conn_a.read_exact(&mut byte).await?;
    sup.apply_observation_batch(obs_batch(
        2,
        vec![obs_event(2, 201, true), obs_event(3, 201, false)],
    ))
    .await;
    assert_eq!(store.load(&job_a.id)?.phase, JobPhase::Preempted);

    let out_b = dir.path().join("out-b");
    let job_b = store.plan(JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        out_b,
    ))?;
    sup.start_job(&job_b.id).await?;
    let (mut conn_b, _) = timeout(Duration::from_secs(5), ready_listener.accept()).await??;
    conn_b.read_exact(&mut byte).await?;

    sup.set_auto_resume_cooldown(Some(Duration::from_millis(120)))
        .await;
    let cancelled_b = sup.cancel(&job_b.id).await?;
    assert_eq!(cancelled_b.phase, JobPhase::Cancelled);

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if store.load(&job_a.id)?.phase == JobPhase::Succeeded {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "job_a did not auto-resume after cancel"
        );
        sleep(Duration::from_millis(30)).await;
    }
    let settled_a = sup.wait_until_settled(&job_a.id).await?;
    assert_eq!(settled_a.phase, JobPhase::Succeeded);

    // 2. Abandoned EvaluatingGate job whose candidate GGUF is already in active.json reconciles
    //    directly to Succeeded without re-running the worker.
    let rec_id = JobId::try_new("job-reconcile-gate")?;
    let rec_out = dir.path().join("out-reconcile");
    let slot_dir = dir.path().join("slot-reconcile");
    fs::create_dir_all(&slot_dir)?;
    let mut rec_spec = JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        rec_out.clone(),
    );
    rec_spec.post_train = build_post_train_pipeline(PostTrainOptions {
        export_gguf: true,
        promote_base_report: Some(dir.path().join("base.json")),
        promote_tuned_report: Some(dir.path().join("tuned.json")),
        promote_slot_dir: Some(slot_dir.clone()),
        ..PostTrainOptions::default()
    })?;
    store.plan_with_id(rec_id.clone(), rec_spec.clone())?;
    let (claimed, _) = store.claim_for_run_with_liveness(&rec_id, None, |_pid, _marker| false)?;
    let tok = claimed.claim_token.expect("claim token");
    store.transition_for_claim(&rec_id, Some(&tok), JobPhase::EvaluatingGate, None)?;

    let gguf_dir = rec_out.join("export").join("gguf");
    fs::create_dir_all(&gguf_dir)?;
    let gguf_path = gguf_dir.join(format!("{}.gguf", candidate_quant_stem(&rec_id, &rec_spec)));
    fs::write(&gguf_path, b"GGUF-reconciled")?;
    let sha = sha256_file(&gguf_path)?;
    fs::write(
        slot_dir.join("active.json"),
        serde_json::to_string_pretty(&PromotedSlot {
            active_gguf: gguf_path.clone(),
            active_sha256: sha,
            previous_gguf: None,
            previous_sha256: None,
        })?,
    )?;

    let reconciled = sup.start_job(&rec_id).await?;
    assert_eq!(reconciled.phase, JobPhase::Succeeded);
    assert_eq!(reconciled.promoted_gguf_path.as_ref(), Some(&gguf_path));
    assert!(!rec_out.join("attempt1.marker").exists());
    Ok(())
}
