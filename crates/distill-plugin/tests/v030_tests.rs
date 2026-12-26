//! Integration tests for `v0.3.0` turnkey operability features:
//! 1. Captured per-job `worker.log` and actionable error-tail propagation into `JobRecord.last_detail`.
//! 2. `init-config`, `setup-worker --dry-run`, and rich `check --json` ML dependency preflight.
//! 3. Ephemeral `--promote-auto-serve` GGUF gating (GO promotion + clean server reap + live preemption).
//! 4. Complete IPC operation surface (`job_status`, `export_plan`, `promote`, `rollback`) + live `plugin_status.v1` pushes.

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
use mesh_distill::cli::DEFAULT_WORKER_PYTHON;
use mesh_distill::eval_client::{GradeEndpointOptions, evaluate_endpoint, write_eval_report};
use mesh_distill::post_train::{PostTrainOptions, build_post_train_pipeline};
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

fn probe_python3(candidate: &Path) -> bool {
    let Ok(out) = std::process::Command::new(candidate)
        .arg("--version")
        .stdin(Stdio::null())
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    combined
        .lines()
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
                // Windows Store App Execution Aliases in WindowsApps look like python.exe on PATH
                // but fail or open Microsoft Store instead of executing Python (upstream: python/cpython#85501).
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

fn write_wrapper_script(dir: &Path, name: &str, py_script: &Path) -> PathBuf {
    if cfg!(windows) {
        let cmd_path = dir.join(format!("{name}.cmd"));
        fs::write(
            &cmd_path,
            format!(
                "@echo off\r\n\"{}\" \"{}\" %*\r\n",
                PYTHON_BIN.display(),
                py_script.display()
            ),
        )
        .expect("write cmd wrapper");
        cmd_path
    } else {
        let sh_path = dir.join(format!("{name}.sh"));
        fs::write(
            &sh_path,
            format!(
                "#!/usr/bin/env sh\nexec \"{}\" \"{}\" \"$@\"\n",
                PYTHON_BIN.display(),
                py_script.display()
            ),
        )
        .expect("write sh wrapper");
        #[cfg(unix)]
        {
            let mut perms = fs::metadata(&sh_path).expect("stat sh").permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&sh_path, perms).expect("chmod sh");
        }
        sh_path
    }
}

fn write_mock_quantize(dir: &Path) -> PathBuf {
    let py = dir.join("mock_quantize_v3.py");
    fs::write(
        &py,
        concat!(
            "import pathlib, struct, sys\n",
            "out_path = pathlib.Path(sys.argv[-2] if sys.argv[1] == 'quantize' else sys.argv[-1])\n",
            "out_path.parent.mkdir(parents=True, exist_ok=True)\n",
            "hdr = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)\n",
            "tensor = struct.pack('<Q', 1) + b'w' + struct.pack('<IQIQ', 1, 1, 0, 0)\n",
            "out_path.write_bytes(hdr + tensor + (b'\\x00' * 64))\n",
        ),
    )
    .expect("write mock quantize");
    write_wrapper_script(dir, "mock-quantize", &py)
}

fn write_mock_mesh_llm_auto_server(
    dir: &Path,
    delay_secs: f64,
    post_marker: Option<&Path>,
) -> PathBuf {
    let py = dir.join("mock_mesh_llm_serve.py");
    let marker_stmt = post_marker.map_or_else(String::new, |p| {
        format!(
            "        pathlib.Path({:?}).write_text('in_post', encoding='utf-8')\n",
            p.to_string_lossy()
        )
    });
    fs::write(
        &py,
        format!(
            concat!(
                "import http.server, json, pathlib, socket, sys, time\n",
                "socket.getfqdn = lambda *a: '127.0.0.1'\n",
                "args = sys.argv[1:]\n",
                "gguf = pathlib.Path(args[args.index('--gguf') + 1])\n",
                "port = int(args[args.index('--port') + 1])\n",
                "ctx_size = int(args[args.index('--ctx-size') + 1])\n",
                "parallel = int(args[args.index('--parallel') + 1])\n",
                "assert 2048 <= ctx_size <= 4096 and parallel == 1, f'bad ctx/parallel: {{ctx_size}}/{{parallel}}'\n",
                "model_id = 'local-gguf/sha256-f93c236c6b2a9128'\n",
                "class H(http.server.BaseHTTPRequestHandler):\n",
                "    def log_message(self, *a): pass\n",
                "    def do_GET(self):\n",
                "        body = json.dumps({{'object':'list','data':[{{'id':model_id,'object':'model'}}]}}).encode()\n",
                "        self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)\n",
                "    def do_POST(self):\n",
                "        n = int(self.headers.get('Content-Length', '0'))\n",
                "        raw = self.rfile.read(n).decode('utf-8')\n",
                "{marker_stmt}",
                "        if {delay} > 0: time.sleep({delay})\n",
                "        ans = 'A deterministic plain-text answer.' if 'plain text' in raw else json.dumps({{'kind':'sql','solution':'SELECT 1;','why':'ok'}})\n",
                "        body = json.dumps({{'id':'cmpl','model':model_id,'choices':[{{'index':0,'finish_reason':'stop','message':{{'role':'assistant','content':ans}}}}]}}).encode()\n",
                "        self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)\n",
                "http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
            ),
            marker_stmt = marker_stmt,
            delay = delay_secs,
        ),
    )
    .expect("write mock mesh-llm serve");
    write_wrapper_script(dir, "mock-mesh-llm", &py)
}

fn write_export_worker_and_tasks(dir: &Path) -> Result<(PathBuf, PathBuf)> {
    let worker_script = dir.join("export_worker_v3.py");
    fs::write(
        &worker_script,
        concat!(
            "import json, pathlib, sys\n",
            "env = json.loads(sys.stdin.readline())\n",
            "out = pathlib.Path(env['spec']['output_dir'])\n",
            "fused = out / 'export' / 'fused-safetensors'\n",
            "fused.mkdir(parents=True, exist_ok=True)\n",
            "(fused / 'model.safetensors').write_bytes(b'weights-v3')\n",
        ),
    )?;
    let tasks_path = dir.join("gate_tasks_v3.jsonl");
    let tasks = [
        json!({
            "id": "v3-eval-1",
            "split": "eval",
            "task_type": "exec",
            "exec_kind": "sql",
            "schema_mode": "compact",
            "prompt": "Return SQL SELECT 1;",
            "public_cases": [{"setup_sql": "", "expected": [[1]]}],
            "hidden_cases": []
        }),
        json!({
            "id": "v3-ctrl-1",
            "split": "control",
            "task_type": "control",
            "prompt": "Reply in plain text.",
            "answer_any": ["plain-text"]
        }),
    ];
    fs::write(
        &tasks_path,
        tasks
            .iter()
            .map(|t| serde_json::to_string(t).expect("serialize task"))
            .collect::<Vec<_>>()
            .join("\n"),
    )?;
    Ok((worker_script, tasks_path))
}

#[tokio::test]
async fn failing_worker_persists_worker_log_and_surfaces_last_error_line() -> Result<()> {
    let dir = tempdir()?;
    let store = JobStore::open(dir.path().join("jobs"))?;
    let failing_worker = dir.path().join("failing_worker.py");
    fs::write(
        &failing_worker,
        concat!(
            "import sys\n",
            "sys.stdin.readline()\n",
            "print('starting setup...', file=sys.stderr)\n",
            "print(\"missing Python dependency 'bitsandbytes'; run 'mesh-distill setup-worker'\", file=sys.stderr)\n",
            "sys.exit(3)\n",
        ),
    )?;

    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
        failing_worker,
        PreemptPolicy::AllowConcurrent,
    );
    let out_dir = dir.path().join("fail-out");
    let job = store.plan(JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        out_dir.clone(),
    ))?;
    sup.start_job(&job.id).await?;
    let settled = sup.wait_until_settled(&job.id).await?;
    assert_eq!(settled.phase, JobPhase::Failed);
    let detail = settled.last_detail.expect("last_detail populated");
    assert!(
        detail.contains("missing Python dependency 'bitsandbytes'"),
        "unexpected detail: {detail}"
    );
    let expected_log = format!("worker-{}.log", job.id);
    assert!(detail.contains(&expected_log), "missing log path: {detail}");
    let log_text = fs::read_to_string(out_dir.join(&expected_log))?;
    assert!(log_text.contains("bitsandbytes"));
    Ok(())
}

#[test]
fn cli_init_config_setup_worker_dry_run_and_check_json_work() -> Result<()> {
    let dir = tempdir()?;
    let bin = env!("CARGO_BIN_EXE_mesh-distill");

    let init_out = std::process::Command::new(bin)
        .args(["init-config", "--auto-resume-idle-secs", "45"])
        .env("XDG_STATE_HOME", dir.path().join("state"))
        .env("XDG_DATA_HOME", dir.path().join("data"))
        .output()?;
    assert!(init_out.status.success(), "init-config failed");
    let init_toml = String::from_utf8(init_out.stdout)?;
    let parsed: toml::Value = toml::from_str(&init_toml)?;
    assert_eq!(
        parsed["plugin"][0]["allow_inference_observation"].as_bool(),
        Some(true)
    );
    assert_eq!(
        parsed["plugin"][0]["settings"]["auto_resume_idle_secs"].as_integer(),
        Some(45)
    );

    let setup_out = std::process::Command::new(bin)
        .args([
            "setup-worker",
            "--backend",
            "cuda",
            "--venv-dir",
            &dir.path().join("venv").display().to_string(),
            "--dry-run",
        ])
        .output()?;
    assert!(setup_out.status.success(), "setup-worker --dry-run failed");
    let plan: Value = serde_json::from_slice(&setup_out.stdout)?;
    assert_eq!(plan["backend"], "cuda");
    assert!(plan["commands"].as_array().is_some_and(|c| c.len() == 2));

    let check_out = std::process::Command::new(bin)
        .args(["check", "--json"])
        .output()?;
    assert!(check_out.status.success(), "check --json failed");
    let check_json: Value = serde_json::from_slice(&check_out.stdout)?;
    assert!(check_json["worker_deps"].is_object());
    assert!(check_json["worker_deps"]["ready_to_train"].is_boolean());
    assert!(check_json["resolved_mesh_llm_bin"].is_string());
    Ok(())
}

async fn write_failing_baseline_report(tasks_path: &Path, out_path: &Path) -> Result<()> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base_addr = listener.local_addr()?;
    let base_srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                use tokio::io::{AsyncReadExt, AsyncWriteExt};
                // Drain full HTTP headers + Content-Length body before responding and closing;
                // on Windows, closing a socket with unread request bytes triggers TCP RST (10053).
                let mut raw = Vec::with_capacity(4096);
                let mut tmp = [0_u8; 1024];
                let mut expected_total: Option<usize> = None;
                loop {
                    let n = sock.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if expected_total.is_none()
                        && let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let headers = String::from_utf8_lossy(&raw[..hdr_end]);
                        let content_len = headers
                            .lines()
                            .find_map(|line| {
                                let (k, v) = line.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        expected_total = Some(hdr_end + 4 + content_len);
                    }
                    if expected_total.is_some_and(|need| raw.len() >= need) {
                        break;
                    }
                }
                let req = String::from_utf8_lossy(&raw);
                let ans = if req.contains("plain text") {
                    "A deterministic plain-text answer."
                } else {
                    "{\"kind\":\"sql\",\"solution\":\"SELECT 999;\",\"why\":\"bad\"}"
                };
                let body = json!({
                    "id": "base",
                    "model": "Qwen/Qwen3-4B",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": ans}}]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    let base_url = format!("http://{base_addr}/v1");
    let tasks_clone = tasks_path.to_path_buf();
    let base_rep = tokio::task::spawn_blocking(move || {
        evaluate_endpoint(&GradeEndpointOptions {
            base_url: &base_url,
            model: "Qwen/Qwen3-4B",
            model_gguf: None,
            tasks_path: &tasks_clone,
            splits: &[Split::Eval, Split::Control],
            max_tokens: 128,
            timeout_secs: 10,
            api_key: None,
        })
    })
    .await??;
    base_srv.abort();
    write_eval_report(&base_rep, out_path)?;
    Ok(())
}

#[tokio::test]
async fn auto_serve_promotes_go_candidate() -> Result<()> {
    let dir = tempdir()?;
    let store = JobStore::open(dir.path().join("jobs"))?;
    let mock_quantize = write_mock_quantize(dir.path());
    let (worker_script, tasks_path) = write_export_worker_and_tasks(dir.path())?;
    let base_report_path = dir.path().join("base-report.json");
    write_failing_baseline_report(&tasks_path, &base_report_path).await?;
    let fast_srv = write_mock_mesh_llm_auto_server(dir.path(), 0.0, None);

    // 1. Hands-free auto_serve -> GO -> atomic active.json promotion!
    let slot_dir = dir.path().join("slot-auto");
    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
        worker_script,
        PreemptPolicy::PreemptOnInference,
    );
    sup.set_mesh_llm_bin(fast_srv.display().to_string());
    sup.apply_observation_snapshot(&proto::InferenceObservationSnapshot {
        host_generation: 1,
        next_sequence: 1,
        taken_at_unix_ns: 1,
        ready_models: vec![],
        active: vec![],
    })
    .await;

    let go_id = JobId::try_new("job-auto-serve-go")?;
    let mut go_spec = JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        dir.path().join("out-auto-go"),
    );
    go_spec.post_train = build_post_train_pipeline(PostTrainOptions {
        export_gguf: true,
        skippy_quantize_bin: Some(mock_quantize.clone()),
        promote_base_report: Some(base_report_path.clone()),
        promote_auto_serve: true,
        promote_mesh_llm_bin: Some(fast_srv),
        promote_tasks: Some(tasks_path.clone()),
        promote_slot_dir: Some(slot_dir.clone()),
        ..PostTrainOptions::default()
    })?;
    store.plan_with_id(go_id.clone(), go_spec)?;
    sup.start_job(&go_id).await?;
    let settled_go = sup.wait_until_settled(&go_id).await?;
    assert_eq!(settled_go.phase, JobPhase::Succeeded);
    let eval_prog = settled_go
        .progress
        .as_ref()
        .expect("eval_gate progress persisted");
    assert_eq!(eval_prog.stage, "eval_gate");
    assert_eq!(eval_prog.completed, Some(2));
    assert_eq!(eval_prog.total, Some(2));
    let gguf = settled_go.promoted_gguf_path.expect("promoted gguf");
    let slot: PromotedSlot =
        serde_json::from_str(&fs::read_to_string(slot_dir.join("active.json"))?)?;
    assert_eq!(slot.active_gguf, gguf);
    assert_eq!(slot.active_sha256, sha256_file(&gguf)?);
    assert!(
        dir.path()
            .join("out-auto-go")
            .join("export")
            .join(format!("eval-server-{go_id}.log"))
            .is_file()
    );
    Ok(())
}

#[tokio::test]
async fn auto_serve_yields_on_host_inference() -> Result<()> {
    let dir = tempdir()?;
    let store = JobStore::open(dir.path().join("jobs"))?;
    let mock_quantize = write_mock_quantize(dir.path());
    let (worker_script, tasks_path) = write_export_worker_and_tasks(dir.path())?;
    let base_report_path = dir.path().join("base-report.json");
    write_failing_baseline_report(&tasks_path, &base_report_path).await?;
    let post_marker = dir.path().join("in_post.marker");
    let slow_srv = write_mock_mesh_llm_auto_server(dir.path(), 4.0, Some(&post_marker));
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

    let preempt_id = JobId::try_new("job-auto-serve-preempt")?;
    let mut preempt_spec = JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("sft.jsonl"),
        dir.path().join("out-auto-preempt"),
    );
    preempt_spec.post_train = build_post_train_pipeline(PostTrainOptions {
        export_gguf: true,
        skippy_quantize_bin: Some(mock_quantize),
        promote_base_report: Some(base_report_path),
        promote_auto_serve: true,
        promote_mesh_llm_bin: Some(slow_srv),
        promote_tasks: Some(tasks_path),
        promote_slot_dir: Some(dir.path().join("slot-preempt")),
        ..PostTrainOptions::default()
    })?;
    store.plan_with_id(preempt_id.clone(), preempt_spec)?;
    sup.start_job(&preempt_id).await?;

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if store.load(&preempt_id)?.phase == JobPhase::EvaluatingGate {
            break;
        }
        assert!(Instant::now() < deadline, "did not enter EvaluatingGate");
        sleep(Duration::from_millis(30)).await;
    }

    // Wait deterministically until the evaluator has actually entered the 4s slow HTTP
    // /v1/chat/completions request before injecting inference preemption.
    let post_deadline = Instant::now() + Duration::from_secs(10);
    while !post_marker.is_file() {
        assert!(
            Instant::now() < post_deadline,
            "evaluator did not reach /v1/chat/completions before preemption"
        );
        sleep(Duration::from_millis(20)).await;
    }
    let preempt_start = Instant::now();
    sup.apply_observation_batch(proto::InferenceObservationBatch {
        host_generation: 1,
        watermark_unix_ns: 2_000_000,
        loss: None,
        resync: None,
        events: vec![proto::InferenceObservationEvent {
            sequence: 2,
            at_unix_ns: 2_000_000,
            execution_id: 901,
            kind: Some(proto::inference_observation_event::Kind::Started(
                proto::InferenceExecutionStarted {
                    model: "Qwen3-4B".to_string(),
                    operation: proto::InferenceOperation::ChatCompletion as i32,
                    streaming: true,
                },
            )),
        }],
    })
    .await;

    let settled_preempt = sup.wait_until_settled(&preempt_id).await?;
    let preempt_elapsed = preempt_start.elapsed();
    assert_eq!(settled_preempt.phase, JobPhase::Preempted);
    assert_eq!(sup.status().await.preemptions_total, 1);
    assert!(
        preempt_elapsed < Duration::from_secs(3),
        "auto_serve preemption waited for blocked HTTP call ({preempt_elapsed:?})"
    );
    Ok(())
}

fn spawn_plugin_binary(endpoint: &str, jobs_dir: &Path) -> Result<Child> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mesh-distill"));
    cmd.args(["--jobs-dir"])
        .arg(jobs_dir)
        .env("MESH_LLM_PLUGIN_ENDPOINT", endpoint)
        .env("MESH_LLM_PLUGIN_NAME", "mesh-distill")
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
async fn ipc_publishes_plugin_status_and_exposes_job_status_and_export_plan() -> Result<()> {
    let dir = tempdir()?;
    let ipc_id = Uuid::new_v4().simple().to_string()[..8].to_string();
    let listener = bind_side_stream("v3", &ipc_id).await?;
    let mut child = spawn_plugin_binary(&listener.endpoint(), &dir.path().join("jobs"))?;
    let mut stream = timeout(Duration::from_secs(10), listener.accept()).await??;
    let mut statuses = Vec::new();

    let init = exchange_capturing_status(
        &mut stream,
        1,
        proto::envelope::Payload::InitializeRequest(proto::InitializeRequest {
            host_protocol_version: PROTOCOL_VERSION,
            host_version: "0.81.0".into(),
            settings_json: "{}".into(),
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

    // Wait briefly for the initial plugin_status.v1 snapshot to be published.
    let deadline = Instant::now() + Duration::from_secs(5);
    while statuses.is_empty() && Instant::now() < deadline {
        let _ = call_op(&mut stream, 2, "status", json!({}), &mut statuses).await?;
        if statuses.is_empty() {
            sleep(Duration::from_millis(50)).await;
        }
    }
    assert!(
        !statuses.is_empty(),
        "expected plugin_status.v1 PublishPluginStatusRequest"
    );
    assert_eq!(statuses[0]["version"], env!("CARGO_PKG_VERSION"));

    let planned = call_op(
        &mut stream,
        3,
        "plan_job",
        json!({
            "base_model": "Qwen/Qwen3-4B",
            "train_sft_path": dir.path().join("sft.jsonl").display().to_string(),
            "output_dir": dir.path().join("job-out").display().to_string(),
            "export_gguf": true,
            "promote_base_report_path": dir.path().join("base.json").display().to_string(),
            "promote_auto_serve": true,
            "promote_eval_ctx_size": 1024,
            "promote_tasks_path": dir.path().join("tasks.jsonl").display().to_string()
        }),
        &mut statuses,
    )
    .await?;
    let jid = planned["id"].as_str().expect("job id");
    assert_eq!(planned["spec"]["post_train"]["promote"]["auto_serve"], true);
    assert_eq!(
        planned["spec"]["post_train"]["promote"]["eval_ctx_size"],
        1024
    );

    let single = call_op(
        &mut stream,
        4,
        "job_status",
        json!({ "job_id": jid }),
        &mut statuses,
    )
    .await?;
    assert_eq!(single["id"], jid);

    let plan = call_op(
        &mut stream,
        5,
        "export_plan",
        json!({
            "base_model": "Qwen/Qwen3-4B",
            "adapter_dir": dir.path().join("ad").display().to_string(),
            "work_dir": dir.path().join("work").display().to_string()
        }),
        &mut statuses,
    )
    .await?;
    assert_eq!(plan["quant_type"], "Q4_K_M");

    drop(stream);
    let _ = timeout(Duration::from_secs(5), child.wait()).await;
    Ok(())
}

#[tokio::test]
async fn worker_stdout_progress_surfaces_in_supervisor_status_and_job_record() -> Result<()> {
    let dir = tempdir()?;
    let store = JobStore::open(dir.path().join("jobs"))?;
    let script = dir.path().join("progress_worker.py");
    fs::write(
        &script,
        concat!(
            "import json, sys, time\n",
            "sys.stdin.readline()\n",
            "print('MESH_DISTILL_PROGRESS:' + json.dumps({'stage':'sft','completed':1,'total':4,'loss':0.85,'message':'step 1/4'}), flush=True)\n",
            "time.sleep(0.15)\n",
            "print('MESH_DISTILL_PROGRESS:' + json.dumps({'stage':'dpo','completed':2,'total':2,'loss':0.31,'message':'step 2/2'}), flush=True)\n",
            "time.sleep(0.35)\n",
        ),
    )?;
    let planned = store.plan(JobSpec::new(
        "Qwen/Qwen3-0.6B".to_string(),
        dir.path().join("sft.jsonl"),
        dir.path().join("out"),
    ))?;
    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
        script,
        PreemptPolicy::AllowConcurrent,
    );
    let _ = sup.start_job(&planned.id).await?;

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut saw_dpo = false;
    while Instant::now() < deadline {
        let st = sup.status().await;
        if st.active_job_phase == Some(JobPhase::RunningDpo)
            && st
                .active_job_progress
                .as_ref()
                .is_some_and(|p| p.stage == "dpo" && p.completed == Some(2))
        {
            saw_dpo = true;
            break;
        }
        sleep(Duration::from_millis(25)).await;
    }
    assert!(saw_dpo, "expected live DPO progress in SupervisorStatus");

    let final_rec = sup.wait_until_settled(&planned.id).await?;
    assert_eq!(final_rec.phase, JobPhase::Succeeded);
    let persisted = final_rec.progress.expect("progress persisted on JobRecord");
    assert_eq!(persisted.stage, "dpo");
    assert_eq!(persisted.completed, Some(2));
    assert_eq!(persisted.total, Some(2));
    assert!(sup.status().await.active_job_progress.is_none());
    Ok(())
}
