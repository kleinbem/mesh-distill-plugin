//! Integration tests for `mesh-distill` manifest, `TrainerSupervisor` preemption, and framed host IPC.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use distill_core::{JobPhase, JobSpec, JobStore};
use mesh_distill::cli::{DEFAULT_WORKER_PYTHON, PluginArgs};
use mesh_distill::eval_client::{
    EvalClientError, GradeEndpointOptions, evaluate_endpoint, write_eval_report,
};
use mesh_distill::mesh_adapter::{
    DEFAULT_PLUGIN_NAME, ObservationHandle, build_manifest, build_plugin,
};
use mesh_distill::supervisor::{
    PreemptPolicy, SupervisorError, TerminationOutcome, TrainerSupervisor,
    probe_worker_start_marker, resolve_worker_script_path_from, terminate_recorded_worker_group,
};
use mesh_llm_plugin::{
    LocalStream, PROTOCOL_VERSION, Plugin, STARTUP_DISABLED_ERROR_CODE, bind_side_stream,
    host_capabilities, proto, read_envelope, write_envelope,
};
use serde_json::{Value, json};
use tempfile::tempdir;
use tokio::io::AsyncReadExt;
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

#[test]
fn manifest_declares_model_trainer_observation_status_and_operations() {
    let store_dir = tempdir().unwrap();
    let store = JobStore::open(store_dir.path().join("jobs")).unwrap();
    let args = PluginArgs {
        jobs_dir: Some(store_dir.path().join("jobs")),
        worker_python: PYTHON_BIN.clone(),
        worker_script: "workers/cuda-qlora/worker.py".into(),
        mesh_llm: "mesh-llm".to_string(),
        no_preempt: false,
        auto_resume_idle_secs: 0,
        max_temp_celsius: None,
        min_free_disk_gib: None,
        max_power_mw: None,
        max_wall_secs: None,
    };
    let sup = TrainerSupervisor::new(
        store,
        args.worker_python.clone(),
        args.worker_script.clone(),
        PreemptPolicy::PreemptOnInference,
    );
    let obs_handle = ObservationHandle::default();
    let plugin = build_plugin(&args, sup, &obs_handle);
    let manifest = plugin.manifest().expect("manifest");

    assert!(
        manifest
            .capabilities
            .iter()
            .any(|c| c == "model-trainer.v1")
    );
    assert!(manifest.inference_observation.is_some());
    assert!(manifest.plugin_status.is_some());
    let schema = manifest.config_schema.as_ref().expect("config_schema");
    assert!(
        schema
            .settings
            .iter()
            .any(|s| s.key == "preempt_on_inference")
    );
    assert!(schema.settings.iter().any(|s| s.key == "max_temp_celsius"));
    let worker_py_setting = schema
        .settings
        .iter()
        .find(|s| s.key == "worker_python")
        .expect("worker_python setting");
    assert_eq!(
        worker_py_setting
            .default_json
            .as_deref()
            .map(|raw| serde_json::from_str::<Value>(raw).unwrap()),
        Some(json!(DEFAULT_WORKER_PYTHON))
    );
    for op in [
        "status",
        "check",
        "prepare",
        "ingest_dataset",
        "capture_inspect",
        "capture_prune",
        "plan_job",
        "job_status",
        "list_jobs",
        "run_job",
        "cancel_job",
        "job_logs",
        "promote_job",
        "compare",
        "grade",
        "export_plan",
        "promote",
        "rollback",
        "slot_status",
        "verify_bundle",
        "distill",
    ] {
        assert!(
            manifest.operations.iter().any(|o| o.name == op),
            "missing operation {op}"
        );
    }

    let standalone = build_manifest(DEFAULT_PLUGIN_NAME);
    assert!(
        standalone
            .capabilities
            .iter()
            .any(|c| c == "model-trainer.v1")
    );
}

#[test]
fn cli_bundle_verify_passes_valid_and_fails_tampered_bundle() {
    let dir = tempdir().expect("tempdir");
    let sft = dir.path().join("train_sft.jsonl");
    let out_dir = dir.path().join("bundle-out");
    let adapter_dir = out_dir.join("sft").join("adapter");
    fs::create_dir_all(&adapter_dir).unwrap();
    fs::write(&sft, "{\"messages\":[]}\n").unwrap();
    fs::write(adapter_dir.join("adapter_model.safetensors"), b"weights-ok").unwrap();
    fs::write(adapter_dir.join("tokenizer_config.json"), b"{\"bos\":1}").unwrap();

    let spec = JobSpec::new("Qwen/Qwen3-4B".to_string(), sft, out_dir.clone());
    let id = distill_core::JobId::try_new("job-cli-verify").unwrap();
    distill_export::assemble_and_write_bundle_manifest(&distill_export::BundleAssemblyInput {
        job_id: &id,
        spec: &spec,
        adapter_dir: &adapter_dir,
        quant_gguf_path: None,
        quant_gguf_sha256: None,
        gate_decision: Some("GO"),
        promoted_slot_active: None,
        supervisor_elapsed_secs: Some(5.0),
        peak_temp_celsius: None,
        peak_power_mw: None,
    })
    .unwrap();

    let ok_out = std::process::Command::new(env!("CARGO_BIN_EXE_mesh-distill"))
        .args(["bundle", "verify", &out_dir.display().to_string(), "--json"])
        .output()
        .expect("run mesh-distill bundle verify");
    assert!(
        ok_out.status.success(),
        "valid bundle failed: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&ok_out.stdout).expect("valid json");
    assert_eq!(parsed["status"], "verified");

    // Corrupt adapter bytes and confirm non-zero exit + tampered report.
    fs::write(adapter_dir.join("adapter_model.safetensors"), b"tampered!!").unwrap();
    let bad_out = std::process::Command::new(env!("CARGO_BIN_EXE_mesh-distill"))
        .args(["bundle", "verify", &out_dir.display().to_string(), "--json"])
        .output()
        .expect("run mesh-distill bundle verify tampered");
    assert!(!bad_out.status.success());
    let bad_parsed: Value = serde_json::from_slice(&bad_out.stdout).expect("tampered json");
    assert_eq!(bad_parsed["status"], "tampered");
}

fn setup_distill_fixture(dir: &Path) -> (PathBuf, PathBuf) {
    let tasks = dir.join("tasks.jsonl");
    let capture = dir.join("moa-turns.jsonl");
    fs::write(
        &tasks,
        concat!(
            "{\"id\":\"tr-1\",\"split\":\"train_replay\",\"prompt\":\"What is 2+2?\",\"answer_any\":[\"4\"],\"answer_forbidden\":[]}\n",
            "{\"id\":\"tr-2\",\"split\":\"train_replay\",\"prompt\":\"What is 3+3?\",\"answer_any\":[\"6\"],\"answer_forbidden\":[]}\n"
        ),
    )
    .expect("write tasks");
    fs::write(
        &capture,
        concat!(
            "{\"ts\":1740000001,\"synthesized\":true,\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2?\"}],\"drafts\":[{\"model\":\"a\",\"content\":\"4\"},{\"model\":\"b\",\"content\":\"four\"}],\"final\":{\"content\":\"4\"}}\n",
            "{\"ts\":1740000002,\"synthesized\":true,\"messages\":[{\"role\":\"user\",\"content\":\"What is 3+3?\"}],\"drafts\":[{\"model\":\"a\",\"content\":\"6\"},{\"model\":\"b\",\"content\":\"six\"}],\"final\":{\"content\":\"6\"}}\n"
        ),
    )
    .expect("write capture");
    (tasks, capture)
}

#[test]
fn cli_distill_dry_run_and_yield_gate_leave_work_dir_untouched() {
    let dir = tempdir().expect("tempdir");
    let (tasks, capture) = setup_distill_fixture(dir.path());
    let dry_work = dir.path().join("dry-work");
    let nested_jobs_dir = dry_work.join("nested-jobs");
    let bin = env!("CARGO_BIN_EXE_mesh-distill");

    let dry_ok = std::process::Command::new(bin)
        .args([
            "--jobs-dir",
            &nested_jobs_dir.display().to_string(),
            "distill",
            "--capture",
            &capture.display().to_string(),
            "--tasks",
            &tasks.display().to_string(),
            "--work-dir",
            &dry_work.display().to_string(),
            "--min-examples",
            "2",
            "--dry-run",
            "--json",
        ])
        .output()
        .expect("distill dry-run");
    assert!(
        dry_ok.status.success(),
        "dry-run failed: {}",
        String::from_utf8_lossy(&dry_ok.stderr)
    );
    let dry_json: Value = serde_json::from_slice(&dry_ok.stdout).expect("dry json");
    assert_eq!(dry_json["status"], "dry_run_ready");
    assert_eq!(dry_json["prepare_stats"]["kept_examples"], 2);
    assert!(
        !dry_work.exists(),
        "dry-run must not create work_dir or nested jobs_dir"
    );

    // Incompatible --open-traffic + --tasks must be rejected.
    let bad_combo = std::process::Command::new(bin)
        .args([
            "distill",
            "--capture",
            &capture.display().to_string(),
            "--open-traffic",
            "--tasks",
            &tasks.display().to_string(),
            "--work-dir",
            &dry_work.display().to_string(),
            "--dry-run",
        ])
        .output()
        .expect("distill bad combo");
    assert!(!bad_combo.status.success());

    let low_yield = std::process::Command::new(bin)
        .args([
            "--jobs-dir",
            &nested_jobs_dir.display().to_string(),
            "distill",
            "--capture",
            &capture.display().to_string(),
            "--tasks",
            &tasks.display().to_string(),
            "--work-dir",
            &dry_work.display().to_string(),
            "--min-examples",
            "5",
            "--dry-run",
            "--json",
        ])
        .output()
        .expect("distill low yield");
    assert!(!low_yield.status.success());
    let low_json: Value = serde_json::from_slice(&low_yield.stdout).expect("low json");
    assert_eq!(low_json["status"], "insufficient_yield");
}

#[test]
fn cli_distill_end_to_end_runs_worker_and_verifies_bundle_manifest() {
    let dir = tempdir().expect("tempdir");
    let (tasks, capture) = setup_distill_fixture(dir.path());
    let jobs_dir = dir.path().join("jobs");
    let live_work = dir.path().join("live-work");
    let bin = env!("CARGO_BIN_EXE_mesh-distill");

    let fake_worker = dir.path().join("fake_distill_worker.py");
    fs::write(
        &fake_worker,
        "import json, pathlib, sys\n\
         env = json.loads(sys.stdin.readline())\n\
         out = pathlib.Path(env['spec']['output_dir'])\n\
         ad = out / 'sft' / 'adapter'\n\
         ad.mkdir(parents=True, exist_ok=True)\n\
         (ad / 'adapter_model.safetensors').write_bytes(b'ok-weights')\n\
         (ad / 'tokenizer_config.json').write_text('{\"bos\":1}', encoding='utf-8')\n\
         (out / 'worker-metrics.json').write_text(json.dumps({'elapsed_secs':1.0,'tokens_per_sec':123.4}), encoding='utf-8')\n",
    )
    .unwrap();
    let run_once = || {
        let out = std::process::Command::new(bin)
            .args([
                "--jobs-dir",
                &jobs_dir.display().to_string(),
                "--worker-python",
                &PYTHON_BIN.display().to_string(),
                "--worker-script",
                &fake_worker.display().to_string(),
                "--no-preempt",
                "distill",
                "--capture",
                &capture.display().to_string(),
                "--tasks",
                &tasks.display().to_string(),
                "--work-dir",
                &live_work.display().to_string(),
                "--min-examples",
                "2",
                "--json",
            ])
            .output()
            .expect("distill live");
        assert!(
            out.status.success(),
            "live distill failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<Value>(&out.stdout).expect("live json")
    };
    let first = run_once();
    let second = run_once();
    assert_eq!(first["status"], "completed");
    assert_eq!(first["job"]["phase"], "succeeded");
    assert_eq!(first["bundle_verification"]["status"], "verified");
    assert_eq!(first["bundle_verification"]["job_id"], first["job"]["id"]);
    assert_ne!(
        first["artifacts_dir"], second["artifacts_dir"],
        "reusing work_dir must isolate per-run artifacts_dir"
    );
    assert_ne!(
        first["prepared_dir"], second["prepared_dir"],
        "reusing work_dir must isolate per-run prepared_dir"
    );
}

#[cfg(unix)]
async fn wait_for_pid_file(path: &Path) -> String {
    for _ in 0..100 {
        if let Ok(raw) = fs::read_to_string(path)
            && !raw.trim().is_empty()
        {
            return raw.trim().to_string();
        }
        sleep(Duration::from_millis(20)).await;
    }
    panic!("worker failed to spawn descendant and record PID");
}

#[cfg(unix)]
async fn assert_pid_terminated(pid: &str) {
    for _ in 0..50 {
        let alive = std::process::Command::new(&*PYTHON_BIN)
            .args([
                "-c",
                concat!(
                    "import os, pathlib, subprocess, sys\n",
                    "pid = int(sys.argv[1])\n",
                    "try:\n",
                    "    os.kill(pid, 0)\n",
                    "except ProcessLookupError:\n",
                    "    sys.exit(1)\n",
                    "stat_path = pathlib.Path(f'/proc/{pid}/stat')\n",
                    "if stat_path.exists():\n",
                    "    try:\n",
                    "        raw = stat_path.read_text(encoding='utf-8', errors='ignore')\n",
                    "        state = raw.rsplit(')', 1)[1].split()[0]\n",
                    "        sys.exit(1 if state == 'Z' else 0)\n",
                    "    except (OSError, IndexError):\n",
                    "        sys.exit(1)\n",
                    "proc = subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True)\n",
                    "stat = proc.stdout.strip()\n",
                    "sys.exit(1 if (proc.returncode != 0 or not stat or stat.startswith('Z')) else 0)\n",
                ),
                pid,
            ])
            .status()
            .expect("probe descendant pid")
            .success();
        if !alive {
            return;
        }
        sleep(Duration::from_millis(20)).await;
    }
    panic!("descendant PID {pid} survived process-group preemption");
}

fn write_sleep_worker(dir: &Path, port: u16, child_pid_path: &Path) -> PathBuf {
    let worker_path = dir.join("sleep_worker.py");
    fs::write(
        &worker_path,
        format!(
            "import pathlib, socket, subprocess, sys, time\n\
             sys.stdin.readline()\n\
             child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n\
             pathlib.Path({:?}).write_text(str(child.pid), encoding='utf-8')\n\
             sock = socket.create_connection(('127.0.0.1', {port}))\n\
             sock.sendall(b'R')\n\
             time.sleep(30)\n",
            child_pid_path.display().to_string(),
        ),
    )
    .expect("write sleep_worker.py");
    worker_path
}

fn make_obs_batch(seq: u64, exec_id: u64, started: bool) -> proto::InferenceObservationBatch {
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
    proto::InferenceObservationBatch {
        host_generation: 1,
        watermark_unix_ns: seq * 1_000_000,
        loss: None,
        resync: None,
        events: vec![proto::InferenceObservationEvent {
            sequence: seq,
            at_unix_ns: seq * 1_000_000,
            execution_id: exec_id,
            kind: Some(kind),
        }],
    }
}

#[tokio::test]
async fn supervisor_preempts_worker_on_inference_start_and_blocks_until_ended() {
    let dir = tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let child_pid_path = dir.path().join("descendant.pid");
    let dummy_worker = write_sleep_worker(dir.path(), port, &child_pid_path);

    let store = JobStore::open(dir.path().join("jobs")).unwrap();
    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
        dummy_worker,
        PreemptPolicy::PreemptOnInference,
    );

    let planned = store
        .plan(JobSpec::new(
            "Qwen/Qwen3-4B".to_string(),
            dir.path().join("sft.jsonl"),
            dir.path().join("out"),
        ))
        .unwrap();

    let started_rec = sup.start_job(&planned.id).await.unwrap();
    assert_eq!(started_rec.phase, JobPhase::RunningSft);
    assert_eq!(sup.status().await.active_job_id, Some(planned.id.clone()));

    let (mut worker_conn, _) = timeout(Duration::from_secs(10), listener.accept())
        .await
        .unwrap()
        .unwrap();
    let mut ready_byte = [0_u8; 1];
    timeout(
        Duration::from_secs(5),
        worker_conn.read_exact(&mut ready_byte),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(&ready_byte, b"R");

    #[cfg(unix)]
    let descendant_pid = wait_for_pid_file(&child_pid_path).await;

    sup.apply_observation_batch(make_obs_batch(1, 42, true))
        .await;

    let st_after = sup.status().await;
    assert!(st_after.active_job_id.is_none());
    assert_eq!(st_after.preemptions_total, 1);
    assert_eq!(st_after.active_inference_count, 1);
    assert!(!st_after.idle_gpu);

    let after_preempt = store.load(&planned.id).unwrap();
    assert_eq!(after_preempt.phase, JobPhase::Preempted);
    assert_eq!(after_preempt.preempt_count, 1);

    let mut eof_buf = [0_u8; 8];
    let closed_read = timeout(Duration::from_secs(5), worker_conn.read(&mut eof_buf))
        .await
        .expect("worker socket must close upon preemption");
    assert!(
        matches!(closed_read, Ok(0) | Err(_)),
        "expected EOF or connection reset after worker kill, got {closed_read:?}"
    );

    #[cfg(unix)]
    assert_pid_terminated(&descendant_pid).await;

    let denied = sup.start_job(&planned.id).await.unwrap_err();
    assert!(
        matches!(
            denied,
            SupervisorError::AdmissionDenied {
                active_inferences: 1
            }
        ),
        "unexpected error: {denied:?}"
    );

    sup.apply_observation_batch(make_obs_batch(2, 42, false))
        .await;
    assert!(sup.status().await.idle_gpu);
}

async fn wait_until_exited_unreaped(pid: u32) {
    #[cfg(target_os = "linux")]
    {
        let stat_path = format!("/proc/{pid}/stat");
        for _ in 0..250 {
            match fs::read_to_string(&stat_path) {
                Ok(raw) => {
                    if let Some((_, after_comm)) = raw.rsplit_once(") ")
                        && after_comm.starts_with('Z')
                    {
                        return;
                    }
                }
                Err(_) => return,
            }
            sleep(Duration::from_millis(10)).await;
        }
        panic!("worker pid {pid} never reached kernel zombie state");
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        for _ in 0..250 {
            let out = std::process::Command::new("ps")
                .args(["-o", "state=", "-p", &pid.to_string()])
                .output()
                .expect("ps state probe");
            let state = String::from_utf8_lossy(&out.stdout);
            let trimmed = state.trim();
            if trimmed.is_empty() || trimmed.starts_with('Z') {
                return;
            }
            sleep(Duration::from_millis(10)).await;
        }
        panic!("worker pid {pid} never reached macOS zombie state");
    }
    #[cfg(windows)]
    {
        const WAIT_SCRIPT: &str = concat!(
            "import ctypes, sys\n",
            "k = ctypes.windll.kernel32\n",
            "k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]\n",
            "k.OpenProcess.restype = ctypes.c_void_p\n",
            "k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]\n",
            "k.WaitForSingleObject.restype = ctypes.c_uint32\n",
            "k.CloseHandle.argtypes = [ctypes.c_void_p]\n",
            "h = k.OpenProcess(0x00100000, 0, int(sys.argv[1]))\n",
            "if h:\n",
            "    rc = k.WaitForSingleObject(h, 5000)\n",
            "    k.CloseHandle(h)\n",
            "    sys.exit(0 if rc == 0 else 1)\n",
        );
        let status = Command::new(&*PYTHON_BIN)
            .args(["-c", WAIT_SCRIPT, &pid.to_string()])
            .status()
            .await
            .expect("WaitForSingleObject probe");
        assert!(status.success(), "worker pid {pid} did not exit in time");
    }
}

#[tokio::test]
async fn finished_worker_is_marked_succeeded_not_preempted_when_inference_arrives() {
    let dir = tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fast_worker = dir.path().join("fast_worker.py");
    fs::write(
        &fast_worker,
        format!(
            "import os, socket, sys\n\
             sock = socket.create_connection(('127.0.0.1', {port}))\n\
             sys.stdin.readline()\n\
             sock.sendall(str(os.getpid()).encode('ascii'))\n\
             sock.close()\n\
             os._exit(0)\n"
        ),
    )
    .unwrap();

    let store = JobStore::open(dir.path().join("jobs")).unwrap();
    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
        fast_worker,
        PreemptPolicy::PreemptOnInference,
    );
    let planned = store
        .plan(JobSpec::new(
            "Qwen/Qwen3-4B".to_string(),
            dir.path().join("sft.jsonl"),
            dir.path().join("out"),
        ))
        .unwrap();
    sup.start_job(&planned.id).await.unwrap();

    let (mut conn, _) = timeout(Duration::from_secs(10), listener.accept())
        .await
        .unwrap()
        .unwrap();
    let mut pid_bytes = Vec::new();
    timeout(Duration::from_secs(10), conn.read_to_end(&mut pid_bytes))
        .await
        .unwrap()
        .unwrap();
    let worker_pid: u32 = String::from_utf8(pid_bytes)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    wait_until_exited_unreaped(worker_pid).await;

    sup.apply_observation_batch(make_obs_batch(1, 99, true))
        .await;

    let final_rec = timeout(Duration::from_secs(10), sup.wait_until_settled(&planned.id))
        .await
        .expect("wait_until_settled timed out")
        .unwrap();
    assert_eq!(final_rec.phase, JobPhase::Succeeded);
    assert_eq!(final_rec.preempt_count, 0);

    assert!(mesh_distill::eval_client::is_loopback_http(
        "http://localhost:9338/v1"
    ));
    assert!(mesh_distill::eval_client::is_loopback_http(
        "http://127.0.0.1:9338/v1"
    ));
    assert!(mesh_distill::eval_client::is_loopback_http(
        "http://[::1]:9338/v1"
    ));
    assert!(!mesh_distill::eval_client::is_loopback_http(
        "http://localhost.example.com/v1"
    ));
    assert!(!mesh_distill::eval_client::is_loopback_http(
        "http://127.0.0.1.example.com/v1"
    ));
}

fn spawn_plugin_binary(endpoint: &str, jobs_dir: &Path, worker_script: &Path) -> Result<Child> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mesh-distill"));
    cmd.env("MESH_LLM_PLUGIN_ENDPOINT", endpoint)
        .env("MESH_LLM_PLUGIN_NAME", "mesh-distill")
        .env("RUST_LOG", "warn")
        .arg("--jobs-dir")
        .arg(jobs_dir)
        .arg("--worker-python")
        .arg(&*PYTHON_BIN)
        .arg("--worker-script")
        .arg(worker_script)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    Ok(cmd.spawn()?)
}

async fn send_ipc(
    stream: &mut LocalStream,
    id: u64,
    payload: proto::envelope::Payload,
) -> Result<()> {
    write_envelope(
        stream,
        &proto::Envelope {
            protocol_version: PROTOCOL_VERSION,
            plugin_id: "mesh-distill".into(),
            request_id: id,
            payload: Some(payload),
        },
    )
    .await
}

async fn exchange_ipc(
    stream: &mut LocalStream,
    id: u64,
    payload: proto::envelope::Payload,
) -> Result<proto::envelope::Payload> {
    send_ipc(stream, id, payload).await?;
    loop {
        let response = timeout(Duration::from_secs(10), read_envelope(stream)).await??;
        if let Some(proto::envelope::Payload::PublishPluginStatusRequest(_)) = &response.payload {
            send_ipc(
                stream,
                response.request_id,
                proto::envelope::Payload::PublishPluginStatusResponse(
                    proto::PublishPluginStatusResponse::default(),
                ),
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

async fn handshake_and_subscribe(stream: &mut LocalStream, settings_jobs_dir: &Path) -> Result<()> {
    let init = exchange_ipc(
        stream,
        1,
        proto::envelope::Payload::InitializeRequest(proto::InitializeRequest {
            host_protocol_version: PROTOCOL_VERSION,
            host_version: "mesh-distill-ipc-test".into(),
            settings_json: json!({
                "jobs_dir": settings_jobs_dir.display().to_string(),
                "preempt_on_inference": true,
            })
            .to_string(),
            host_capabilities: vec![
                host_capabilities::LOCAL_INFERENCE_OBSERVATION.into(),
                host_capabilities::PLUGIN_STATUS.into(),
            ],
            ..Default::default()
        }),
    )
    .await?;
    let proto::envelope::Payload::InitializeResponse(init_resp) = init else {
        bail!("unexpected initialize response: {init:?}");
    };
    assert_eq!(init_resp.plugin_protocol_version, PROTOCOL_VERSION);
    let manifest = init_resp.manifest.context("missing manifest")?;
    assert!(
        manifest
            .capabilities
            .iter()
            .any(|c| c == "model-trainer.v1")
    );
    assert_eq!(manifest.operations.len(), 21);

    let sub_req = loop {
        let env = timeout(Duration::from_secs(10), read_envelope(stream)).await??;
        if let Some(proto::envelope::Payload::PublishPluginStatusRequest(_)) = &env.payload {
            send_ipc(
                stream,
                env.request_id,
                proto::envelope::Payload::PublishPluginStatusResponse(
                    proto::PublishPluginStatusResponse::default(),
                ),
            )
            .await?;
            continue;
        }
        break env;
    };
    assert!(matches!(
        sub_req.payload,
        Some(proto::envelope::Payload::SubscribeInferenceObservationRequest(_))
    ));
    send_ipc(
        stream,
        sub_req.request_id,
        proto::envelope::Payload::SubscribeInferenceObservationResponse(
            proto::SubscribeInferenceObservationResponse {
                snapshot: Some(proto::InferenceObservationSnapshot {
                    host_generation: 1,
                    next_sequence: 1,
                    taken_at_unix_ns: 500_000,
                    ready_models: vec!["Qwen3-4B".into()],
                    active: Vec::new(),
                }),
            },
        ),
    )
    .await?;

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = call_ipc_op(stream, 2, "status", json!({})).await?;
        if st["supervisor"]["observation_state"] == "subscribed" {
            assert_eq!(st["supervisor"]["idle_gpu"], true);
            assert_eq!(st["negotiated_capabilities"]["inference_observation"], true);
            return Ok(());
        }
        if Instant::now() >= deadline {
            bail!("timed out waiting for observation_state=subscribed: {st}");
        }
        sleep(Duration::from_millis(20)).await;
    }
}

fn short_ipc_id() -> String {
    format!("{:016x}", Uuid::new_v4().as_u128() & 0xffff_ffff_ffff_ffff)
}

async fn verify_ipc_health_check_and_bounds(stream: &mut LocalStream, dir: &Path) -> Result<()> {
    let health = exchange_ipc(
        stream,
        3,
        proto::envelope::Payload::HealthRequest(proto::HealthRequest {}),
    )
    .await?;
    let proto::envelope::Payload::HealthResponse(health_resp) = health else {
        bail!("expected HealthResponse, got {health:?}");
    };
    assert_eq!(
        health_resp.status,
        proto::health_response::Status::Ok as i32
    );

    let check = call_ipc_op(stream, 4, "check", json!({})).await?;
    assert_eq!(check["os"], std::env::consts::OS);
    assert!(check["worker_python_version"].as_str().is_some());

    let tasks_file = dir.path_buf_or("ipc_tasks.jsonl");
    fs::write(
        &tasks_file,
        r#"{"id":"c-1","split":"train_replay","prompt":"Say ok","answer_any":["ok"]}"#,
    )?;
    let cap_file = dir.join("ipc_cap.jsonl");
    fs::write(
        &cap_file,
        serde_json::to_string(&json!({
            "synthesized": true,
            "messages": [{"role": "user", "content": "Say ok"}],
            "drafts": [{"model": "a", "text": "ok"}, {"model": "b", "text": "ok"}],
            "final": {"role": "assistant", "content": "ok"}
        }))?,
    )?;
    let ok_score = call_ipc_op(
        stream,
        40,
        "prepare",
        json!({
            "capture_paths": [cap_file.display().to_string()],
            "tasks_path": tasks_file.display().to_string(),
            "out_dir": dir.join("ipc-prep-ok").display().to_string(),
            "min_score": 100,
        }),
    )
    .await?;
    assert_eq!(ok_score["stats"]["kept_examples"], 1);

    let bad_score = call_ipc_op(
        stream,
        41,
        "prepare",
        json!({
            "capture_paths": [cap_file.display().to_string()],
            "tasks_path": tasks_file.display().to_string(),
            "out_dir": dir.join("ipc-prep-bad").display().to_string(),
            "min_score": 101,
        }),
    )
    .await
    .expect_err("min_score > 100 must fail");
    assert!(
        bad_score
            .to_string()
            .contains("min_score must be in 0..=100"),
        "unexpected error: {bad_score:#}"
    );
    Ok(())
}

trait PathJoinExt {
    fn path_buf_or(&self, name: &str) -> PathBuf;
}
impl PathJoinExt for Path {
    fn path_buf_or(&self, name: &str) -> PathBuf {
        self.join(name)
    }
}
async fn wait_for_ipc_preemption(stream: &mut LocalStream) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = call_ipc_op(stream, 7, "status", json!({})).await?;
        if st["supervisor"]["preemptions_total"] == 1 {
            assert!(st["supervisor"]["active_job_id"].is_null());
            assert_eq!(st["supervisor"]["idle_gpu"], false);
            return Ok(());
        }
        if Instant::now() >= deadline {
            bail!("timed out waiting for IPC preemption: {st}");
        }
        sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn executable_ipc_handshake_operations_observation_preemption_and_zero_stdout() -> Result<()>
{
    let dir = tempdir()?;
    // Point the CLI fallback `--jobs-dir` under a regular file so eager directory creation before
    // `Initialize` would fail; `[plugin.settings] jobs_dir` must resolve first and succeed.
    let not_a_dir = dir.path().join("blocker-file");
    fs::write(&not_a_dir, b"file")?;
    let jobs_dir = not_a_dir.join("uncreatable-cli-default-jobs");
    let worker_listener = TcpListener::bind("127.0.0.1:0").await?;
    let worker_port = worker_listener.local_addr()?.port();
    let pid_file = dir.path().join("ipc_descendant.pid");
    let worker_script = write_sleep_worker(dir.path(), worker_port, &pid_file);

    let ipc_listener = bind_side_stream("md", &short_ipc_id()).await?;
    let endpoint = ipc_listener.endpoint();
    let mut child = spawn_plugin_binary(&endpoint, &jobs_dir, &worker_script)?;
    let mut child_stdout = child.stdout.take().context("piped stdout")?;
    let mut stream = timeout(Duration::from_secs(10), ipc_listener.accept()).await??;

    let settings_jobs_dir = dir.path().join("settings-jobs");
    handshake_and_subscribe(&mut stream, &settings_jobs_dir).await?;

    let status_init = call_ipc_op(&mut stream, 30, "status", json!({})).await?;
    assert_eq!(
        status_init["jobs_dir"],
        settings_jobs_dir.display().to_string()
    );

    verify_ipc_health_check_and_bounds(&mut stream, dir.path()).await?;

    let planned = call_ipc_op(
        &mut stream,
        5,
        "plan_job",
        json!({
            "base_model": "Qwen/Qwen3-4B",
            "train_sft_path": dir.path().join("sft.jsonl").display().to_string(),
            "output_dir": dir.path().join("out").display().to_string(),
        }),
    )
    .await?;
    let job_id = planned["id"].as_str().context("job id")?.to_string();
    assert_eq!(planned["phase"], "planned");
    assert!(settings_jobs_dir.join(format!("{job_id}.json")).is_file());
    let listed = call_ipc_op(&mut stream, 50, "list_jobs", json!({})).await?;
    assert_eq!(listed["jobs"].as_array().map(Vec::len), Some(1));
    assert_eq!(listed["jobs"][0]["id"], job_id);

    let running = call_ipc_op(&mut stream, 6, "run_job", json!({ "job_id": job_id })).await?;
    assert_eq!(running["phase"], "running_sft");

    let (mut worker_conn, _) = timeout(Duration::from_secs(10), worker_listener.accept()).await??;
    let mut ready = [0_u8; 1];
    timeout(Duration::from_secs(5), worker_conn.read_exact(&mut ready)).await??;
    assert_eq!(&ready, b"R");

    send_ipc(
        &mut stream,
        0,
        proto::envelope::Payload::InferenceObservationBatch(make_obs_batch(1, 77, true)),
    )
    .await?;
    wait_for_ipc_preemption(&mut stream).await?;

    send_ipc(
        &mut stream,
        0,
        proto::envelope::Payload::InferenceObservationBatch(make_obs_batch(2, 77, false)),
    )
    .await?;
    let cancelled = call_ipc_op(&mut stream, 8, "cancel_job", json!({ "job_id": job_id })).await?;
    assert_eq!(cancelled["phase"], "cancelled");
    assert_eq!(cancelled["preempt_count"], 1);

    let shutdown = exchange_ipc(
        &mut stream,
        9,
        proto::envelope::Payload::ShutdownRequest(proto::ShutdownRequest {
            reason: "ipc roundtrip complete".into(),
        }),
    )
    .await?;
    assert!(matches!(
        shutdown,
        proto::envelope::Payload::ShutdownResponse(_)
    ));
    drop(stream);

    let exit_status = timeout(Duration::from_secs(10), child.wait()).await??;
    assert!(exit_status.success(), "plugin exited with {exit_status}");
    let mut stdout_bytes = Vec::new();
    child_stdout.read_to_end(&mut stdout_bytes).await?;
    assert!(
        stdout_bytes.is_empty(),
        "plugin wrote {} stray bytes to stdout",
        stdout_bytes.len()
    );
    Ok(())
}

#[tokio::test]
async fn executable_ipc_incompatible_protocol_returns_startup_disabled() -> Result<()> {
    let dir = tempdir()?;
    // Point the CLI fallback `--jobs-dir` under a regular file so eager directory creation before
    // `Initialize` would fail; `[plugin.settings] jobs_dir` must resolve first and succeed.
    let not_a_dir = dir.path().join("blocker-file");
    fs::write(&not_a_dir, b"file")?;
    let jobs_dir = not_a_dir.join("uncreatable-cli-default-jobs");
    let dummy_script = dir.path().join("noop.py");
    fs::write(&dummy_script, "pass\n")?;

    let ipc_listener = bind_side_stream("md", &short_ipc_id()).await?;
    let endpoint = ipc_listener.endpoint();
    let mut child = spawn_plugin_binary(&endpoint, &jobs_dir, &dummy_script)?;
    let mut stream = timeout(Duration::from_secs(10), ipc_listener.accept()).await??;

    let resp = exchange_ipc(
        &mut stream,
        1,
        proto::envelope::Payload::InitializeRequest(proto::InitializeRequest {
            host_protocol_version: PROTOCOL_VERSION + 99,
            host_version: "incompatible-host".into(),
            host_capabilities: Vec::new(),
            ..Default::default()
        }),
    )
    .await?;
    let proto::envelope::Payload::ErrorResponse(err) = resp else {
        bail!("expected ErrorResponse for incompatible protocol, got {resp:?}");
    };
    assert_eq!(err.code, STARTUP_DISABLED_ERROR_CODE);
    drop(stream);
    let _ = timeout(Duration::from_secs(5), child.wait()).await;

    // Also verify invalid settings_json returns STARTUP_DISABLED_ERROR_CODE and unit-test
    // apply_settings_json edge cases (blank paths, unknown keys, preempt_on_inference toggle).
    let store = JobStore::open(dir.path().join("unit-jobs"))?;
    let sup = TrainerSupervisor::new(
        store,
        PYTHON_BIN.clone(),
        dummy_script.clone(),
        PreemptPolicy::PreemptOnInference,
    );
    assert!(sup.apply_settings_json("   ").await.is_ok());
    assert!(sup.apply_settings_json(r#"{"unknown":1}"#).await.is_err());
    assert!(
        sup.apply_settings_json(r#"{"jobs_dir":" "}"#)
            .await
            .is_err()
    );
    assert!(
        sup.apply_settings_json(r#"{"worker_python":""}"#)
            .await
            .is_err()
    );
    assert!(
        sup.apply_settings_json(r#"{"worker_script":"\t"}"#)
            .await
            .is_err()
    );
    sup.apply_settings_json(&format!(
        r#"{{"worker_python":{:?},"worker_script":{:?},"preempt_on_inference":false}}"#,
        PYTHON_BIN.display().to_string(),
        dummy_script.display().to_string()
    ))
    .await
    .expect("valid settings");
    assert_eq!(
        sup.status().await.preempt_policy,
        PreemptPolicy::AllowConcurrent
    );
    assert!(format!("{sup:?}").contains("TrainerSupervisor"));

    let blocked = dir.path().join("blocked-file");
    fs::write(&blocked, b"x")?;
    let deferred = TrainerSupervisor::new_deferred(
        blocked.join("cannot-create"),
        PYTHON_BIN.clone(),
        dummy_script,
        PreemptPolicy::PreemptOnInference,
    );
    assert!(deferred.apply_settings_json("{}").await.is_err());
    Ok(())
}

fn read_full_http_request(stream: &mut std::net::TcpStream) {
    use std::io::Read;
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set socket read timeout");
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 1024];
    let header_end = loop {
        let Ok(n) = stream.read(&mut chunk) else {
            return;
        };
        if n == 0 {
            return;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let headers = String::from_utf8_lossy(&buf[..header_end]);
    let content_len = headers
        .lines()
        .find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    while buf.len() < header_end + content_len {
        let Ok(n) = stream.read(&mut chunk) else {
            break;
        };
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
}

fn accept_with_deadline(
    listener: &std::net::TcpListener,
    deadline: Instant,
) -> Option<std::net::TcpStream> {
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream
                    .set_nonblocking(false)
                    .expect("set accepted socket blocking");
                return Some(stream);
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => return None,
        }
    }
}

#[test]
fn eval_client_grades_local_http_endpoint_and_blocks_cleartext_remote_api_keys() {
    let dir = tempdir().unwrap();
    let tasks_path = dir.path().join("tasks.jsonl");
    fs::write(
        &tasks_path,
        r#"{"id":"c-1","split":"control","prompt":"Say Dublin","answer_any":["Dublin"]}"#,
    )
    .unwrap();

    let insecure = evaluate_endpoint(&GradeEndpointOptions {
        base_url: "http://198.51.100.10:9338/v1",
        model: "Qwen3-4B",
        model_gguf: None,
        tasks_path: &tasks_path,
        splits: &[],
        max_tokens: 64,
        timeout_secs: 5,
        api_key: Some("secret-token"),
    });
    assert!(matches!(
        insecure,
        Err(EvalClientError::InsecureApiKeyUrl(_))
    ));

    let gguf_path = dir.path().join("cand.gguf");
    write_minimal_cli_gguf(&gguf_path);
    let gguf_for_mutate = gguf_path.clone();

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        use std::io::Write;
        let deadline = Instant::now() + Duration::from_secs(10);
        for req_idx in 0..2 {
            let Some(mut stream) = accept_with_deadline(&listener, deadline) else {
                return;
            };
            read_full_http_request(&mut stream);
            if req_idx == 1 {
                fs::write(&gguf_for_mutate, b"mutated-mid-eval").unwrap();
            }
            let body = r#"{"model":"Qwen3-4B-Mock","choices":[{"message":{"role":"assistant","content":"Dublin is the capital."}}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let base_url = format!("http://127.0.0.1:{port}/v1");
    let report = evaluate_endpoint(&GradeEndpointOptions {
        base_url: &base_url,
        model: "Qwen3-4B",
        model_gguf: Some(&gguf_path),
        tasks_path: &tasks_path,
        splits: &[],
        max_tokens: 64,
        timeout_secs: 5,
        api_key: Some("loopback-allowed"),
    })
    .unwrap();
    assert!(report.tasks_sha256.is_some());
    assert!(report.model_sha256.is_some());

    let mutated = evaluate_endpoint(&GradeEndpointOptions {
        base_url: &base_url,
        model: "Qwen3-4B",
        model_gguf: Some(&gguf_path),
        tasks_path: &tasks_path,
        splits: &[],
        max_tokens: 64,
        timeout_secs: 5,
        api_key: None,
    });
    server.join().unwrap();
    assert!(matches!(
        mutated,
        Err(EvalClientError::ModelChangedDuringEval { .. })
    ));

    assert_eq!(report.model, "Qwen3-4B-Mock");
    assert_eq!(report.summary["control"].strict_pass, 1);
    let out_report = dir.path().join("reports/eval.json");
    write_eval_report(&report, &out_report).unwrap();
    assert!(out_report.is_file());
}

fn run_cli(args: &[&str], envs: &[(&str, &str)]) -> std::process::Output {
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_mesh-distill"));
    cmd.args(args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("execute mesh-distill CLI")
}

fn write_minimal_cli_gguf(path: &Path) {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3_u32.to_le_bytes());
    b.extend_from_slice(&1_u64.to_le_bytes());
    b.extend_from_slice(&0_u64.to_le_bytes());
    b.extend_from_slice(&1_u64.to_le_bytes());
    b.extend_from_slice(b"w");
    b.extend_from_slice(&1_u32.to_le_bytes());
    b.extend_from_slice(&1_u64.to_le_bytes());
    b.extend_from_slice(&0_u32.to_le_bytes());
    b.extend_from_slice(&0_u64.to_le_bytes());
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    b.extend_from_slice(&1.0_f32.to_le_bytes());
    fs::write(path, b).expect("write minimal gguf");
}

#[test]
fn cli_print_package_manifest_check_verify_prepare_and_export_plan() {
    let dir = tempdir().unwrap();

    // 1. `--print-package-manifest` works alongside plugin args and honors MESH_LLM_PLUGIN_NAME
    //    (falling back to `mesh-distill` when blank).
    let custom_out = run_cli(
        &["--jobs-dir", "/tmp/jobs", "--print-package-manifest"],
        &[("MESH_LLM_PLUGIN_NAME", "custom-distiller")],
    );
    assert!(custom_out.status.success());
    let custom_manifest: Value = serde_json::from_slice(&custom_out.stdout).unwrap();
    assert_eq!(
        custom_manifest["config_schema"]["plugin_name"],
        "custom-distiller"
    );

    let blank_out = run_cli(&["manifest"], &[("MESH_LLM_PLUGIN_NAME", "   ")]);
    assert!(blank_out.status.success());
    let blank_manifest: Value = serde_json::from_slice(&blank_out.stdout).unwrap();
    assert_eq!(
        blank_manifest["config_schema"]["plugin_name"],
        "mesh-distill"
    );

    // 2. `check` (human-readable + `--json`).
    let chk_txt = run_cli(&["check"], &[]);
    assert!(chk_txt.status.success());
    assert!(String::from_utf8_lossy(&chk_txt.stdout).contains("mesh-distill check:"));
    let chk_json = run_cli(&["check", "--json"], &[]);
    assert!(chk_json.status.success());
    let chk_val: Value = serde_json::from_slice(&chk_json.stdout).unwrap();
    assert_eq!(chk_val["os"], std::env::consts::OS);

    // 3. `verify-suite`, `prepare`, and `export-plan`.
    let tasks_path = dir.path().join("tasks.jsonl");
    fs::write(
        &tasks_path,
        r#"{"id":"t-1","split":"train","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Select one","reference_solution":"SELECT 1","public_cases":[{"setup_sql":"SELECT 1;","expected":[[1]]}],"hidden_cases":[]}"#,
    )
    .unwrap();
    let ver_out = run_cli(
        &["verify-suite", "--tasks", tasks_path.to_str().unwrap()],
        &[],
    );
    assert!(ver_out.status.success());

    let cap_path = dir.path().join("moa.jsonl");
    let ans = r#"{"kind":"sql","plan":"p","solution":"SELECT 1"}"#;
    fs::write(
        &cap_path,
        serde_json::to_string(&json!({
            "synthesized": true,
            "messages": [{"role": "user", "content": "Select one"}],
            "drafts": [{"model": "a", "text": ans}, {"model": "b", "text": "bad"}],
            "final": {"role": "assistant", "content": ans}
        }))
        .unwrap(),
    )
    .unwrap();
    let prep_dir = dir.path().join("prepared");
    let prep_out = run_cli(
        &[
            "prepare",
            "--capture",
            cap_path.to_str().unwrap(),
            "--tasks",
            tasks_path.to_str().unwrap(),
            "--out-dir",
            prep_dir.to_str().unwrap(),
            "--recover-verified-drafts",
        ],
        &[],
    );
    assert!(prep_out.status.success());
    let prep_stats: Value = serde_json::from_slice(&prep_out.stdout).unwrap();
    assert_eq!(prep_stats["kept_examples"], 1);

    let plan_out = run_cli(
        &[
            "export-plan",
            "--base-model",
            "Qwen/Qwen3-4B",
            "--adapter-dir",
            "ad",
            "--work-dir",
            "wk",
        ],
        &[],
    );
    assert!(plan_out.status.success());
}

fn sample_eval_report_json(pass_count: usize, sha: Option<&str>) -> Value {
    let mut results = Vec::new();
    for i in 0..10_usize {
        let pass = i < pass_count;
        results.push(distill_verify::GradedTaskResult {
            task_id: format!("e-{i}"),
            split: "eval".to_string(),
            slice: None,
            score: if pass { 100 } else { 40 },
            style_score: 40,
            reasoning_score: if pass { 60 } else { 0 },
            strict_pass: pass,
            grounding_violation: false,
            should_escalate: !pass,
            elapsed_ms: 10.0,
            checks: std::collections::BTreeMap::new(),
            reasons: vec![],
        });
    }
    for i in 0..5_usize {
        results.push(distill_verify::GradedTaskResult {
            task_id: format!("c-{i}"),
            split: "control".to_string(),
            slice: None,
            score: 100,
            style_score: 40,
            reasoning_score: 60,
            strict_pass: true,
            grounding_violation: false,
            should_escalate: false,
            elapsed_ms: 10.0,
            checks: std::collections::BTreeMap::new(),
            reasons: vec![],
        });
    }
    let summary = distill_verify::summarize_results(&results);
    json!({
        "model": "Qwen3-4B",
        "tasks_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
        "model_sha256": sha,
        "summary": summary,
        "results": results,
    })
}

fn write_eval_file(dir: &Path, name: &str, pass_count: usize, sha: Option<&str>) -> String {
    let p = dir.join(name);
    fs::write(&p, sample_eval_report_json(pass_count, sha).to_string())
        .expect("write eval fixture");
    p.to_str().expect("utf8 fixture path").to_string()
}

#[test]
fn cli_compare_promote_and_rollback() {
    let dir = tempdir().unwrap();
    let g1 = dir.path().join("m1.gguf");
    let g2 = dir.path().join("m2.gguf");
    write_minimal_cli_gguf(&g1);
    write_minimal_cli_gguf(&g2);
    let g1_sha = distill_core::sha256_file(&g1).unwrap();
    let g2_sha = distill_core::sha256_file(&g2).unwrap();

    let base_s = write_eval_file(dir.path(), "base.json", 1, None);
    let unverified_s = write_eval_file(dir.path(), "tuned_no_sha.json", 5, None);
    let first_s = write_eval_file(dir.path(), "tuned_v1.json", 5, Some(&g1_sha));
    let second_s = write_eval_file(dir.path(), "tuned_v2.json", 6, Some(&g2_sha));
    let g1_s = g1.to_str().unwrap();
    let g2_s = g2.to_str().unwrap();
    let slot_dir = dir.path().join("slot");
    let slot_s = slot_dir.to_str().unwrap();

    assert!(
        run_cli(&["compare", &base_s, &first_s], &[])
            .status
            .success()
    );
    assert!(
        run_cli(
            &[
                "compare",
                &base_s,
                &first_s,
                "--teacher",
                &second_s,
                "--json"
            ],
            &[],
        )
        .status
        .success()
    );
    let promote = |gguf: &str, tuned: &str| {
        run_cli(
            &[
                "promote",
                "--candidate-gguf",
                gguf,
                "--base-report",
                &base_s,
                "--tuned-report",
                tuned,
                "--slot-dir",
                slot_s,
            ],
            &[],
        )
        .status
        .success()
    };
    assert!(!promote(g1_s, &unverified_s));
    let mut wrong_suite = sample_eval_report_json(5, Some(&g1_sha));
    wrong_suite["tasks_sha256"] =
        json!("2222222222222222222222222222222222222222222222222222222222222222");
    let wrong_suite_path = dir.path().join("wrong_suite.json");
    fs::write(&wrong_suite_path, wrong_suite.to_string()).unwrap();
    let wrong_suite_s = wrong_suite_path.to_str().unwrap();
    assert!(
        !run_cli(&["compare", &base_s, wrong_suite_s], &[])
            .status
            .success()
    );
    assert!(!promote(g1_s, wrong_suite_s));
    let mut tampered_summary = sample_eval_report_json(1, Some(&g1_sha));
    tampered_summary["summary"]["eval"]["mean_reasoning_score"] = json!(60.0);
    tampered_summary["summary"]["eval"]["strict_pass_pct"] = json!(100.0);
    let tampered_path = dir.path().join("tampered.json");
    fs::write(&tampered_path, tampered_summary.to_string()).unwrap();
    assert!(!promote(g1_s, tampered_path.to_str().unwrap()));
    assert!(promote(g1_s, &first_s));
    assert!(promote(g2_s, &second_s));
    assert!(
        run_cli(&["rollback", "--slot-dir", slot_s], &[])
            .status
            .success()
    );
}

#[test]
fn cli_job_lifecycle_and_stage_hf() {
    let dir = tempdir().unwrap();
    let base_rep = dir.path().join("base.json");
    let tuned_rep = dir.path().join("tuned.json");
    fs::write(&base_rep, sample_eval_report_json(1, None).to_string()).unwrap();
    fs::write(&tuned_rep, sample_eval_report_json(5, None).to_string()).unwrap();

    let jobs_dir = dir.path().join("jobs");
    let jobs_s = jobs_dir.to_str().unwrap();
    let planned: Value = serde_json::from_slice(
        &run_cli(
            &[
                "--jobs-dir",
                jobs_s,
                "job",
                "plan",
                "--train-sft",
                "sft.jsonl",
                "--output-dir",
                "out",
            ],
            &[],
        )
        .stdout,
    )
    .unwrap();
    let jid = planned["id"].as_str().unwrap();
    assert!(
        run_cli(&["--jobs-dir", jobs_s, "job", "list"], &[])
            .status
            .success()
    );
    assert!(
        run_cli(&["--jobs-dir", jobs_s, "job", "status", jid], &[])
            .status
            .success()
    );
    assert!(
        run_cli(&["--jobs-dir", jobs_s, "job", "cancel", jid], &[])
            .status
            .success()
    );
    assert!(
        run_cli(
            &[
                "stage-hf",
                "model",
                "--base-report",
                base_rep.to_str().unwrap(),
                "--tuned-report",
                tuned_rep.to_str().unwrap(),
                "--out-dir",
                dir.path().join("hf-m").to_str().unwrap(),
            ],
            &[]
        )
        .status
        .success()
    );
}

#[test]
fn cli_compare_min_slice_count_and_teacher_validation() {
    let dir = tempdir().unwrap();
    let base_rep = dir.path().join("base.json");
    let tuned_rep = dir.path().join("tuned.json");
    fs::write(&base_rep, sample_eval_report_json(1, None).to_string()).unwrap();
    fs::write(&tuned_rep, sample_eval_report_json(5, None).to_string()).unwrap();

    assert!(
        !run_cli(
            &[
                "compare",
                base_rep.to_str().unwrap(),
                tuned_rep.to_str().unwrap(),
                "--min-slice-count",
                "0",
            ],
            &[],
        )
        .status
        .success()
    );
    let cmp_ok = run_cli(
        &[
            "compare",
            base_rep.to_str().unwrap(),
            tuned_rep.to_str().unwrap(),
            "--min-slice-count",
            "4",
            "--json",
        ],
        &[],
    );
    assert!(cmp_ok.status.success());
    let cmp_json: Value = serde_json::from_slice(&cmp_ok.stdout).unwrap();
    assert_eq!(cmp_json["verdict"]["slice_gate"]["min_slice_count"], 4);

    let bad_teacher = dir.path().join("bad-teacher.json");
    let mut bad_t_json = sample_eval_report_json(5, None);
    bad_t_json["summary"]["eval"]["strict_pass_pct"] = json!(555.0);
    fs::write(&bad_teacher, bad_t_json.to_string()).unwrap();
    assert!(
        !run_cli(
            &[
                "compare",
                base_rep.to_str().unwrap(),
                tuned_rep.to_str().unwrap(),
                "--teacher",
                bad_teacher.to_str().unwrap(),
            ],
            &[],
        )
        .status
        .success()
    );
}

#[tokio::test]
async fn supervisor_observation_freshness_same_batch_preempt_and_script_resolution() -> Result<()> {
    let dir = tempdir()?;
    let fake_exe_dir = dir.path().join("bin-archive");
    let archived_worker = fake_exe_dir.join("workers/cuda-qlora/worker.py");
    fs::create_dir_all(archived_worker.parent().unwrap())?;
    fs::write(&archived_worker, "pass\n")?;
    assert_eq!(
        resolve_worker_script_path_from(
            Path::new("workers/cuda-qlora/worker.py"),
            Some(&fake_exe_dir),
        ),
        archived_worker
    );

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let dash_worker = dir.path().join("-dash-worker.py");
    fs::write(
        &dash_worker,
        format!(
            "import socket, sys, time\n\
             sys.stdin.readline()\n\
             s = socket.create_connection(('127.0.0.1', {port}))\n\
             s.sendall(b'R')\n\
             time.sleep(30)\n"
        ),
    )?;

    let store = JobStore::open(dir.path().join("jobs"))?;
    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
        dash_worker.clone(),
        PreemptPolicy::PreemptOnInference,
    );
    let spaced = dir.path().join(" trailing space ").display().to_string();
    sup.apply_settings_json(&json!({ "worker_script": spaced }).to_string())
        .await
        .expect("preserve non-blank path spaces");
    assert_eq!(sup.worker_script().to_string_lossy(), spaced);
    sup.apply_settings_json(
        &json!({ "worker_script": dash_worker.display().to_string() }).to_string(),
    )
    .await
    .expect("restore dash worker");

    let planned = store.plan(JobSpec::new(
        "Qwen/Qwen3-4B".into(),
        dir.path().join("sft.jsonl"),
        dir.path().join("out"),
    ))?;

    sup.require_live_observation().await;
    let unavail = sup.start_job(&planned.id).await.unwrap_err();
    assert!(matches!(
        unavail,
        SupervisorError::ObservationUnavailable { .. }
    ));

    sup.apply_observation_snapshot(&proto::InferenceObservationSnapshot {
        host_generation: 1,
        next_sequence: 1,
        taken_at_unix_ns: 1,
        ready_models: Vec::new(),
        active: Vec::new(),
    })
    .await;

    sup.start_job(&planned.id).await?;
    let (mut conn, _) = timeout(Duration::from_secs(10), listener.accept()).await??;
    let mut ready = [0_u8; 1];
    timeout(Duration::from_secs(5), conn.read_exact(&mut ready)).await??;
    assert_eq!(&ready, b"R");

    // Same-batch Started + Ended must still preempt the running worker while ending at count == 0.
    let same_batch = proto::InferenceObservationBatch {
        host_generation: 1,
        watermark_unix_ns: 2,
        loss: None,
        resync: None,
        events: vec![
            make_obs_batch(1, 501, true).events.remove(0),
            make_obs_batch(2, 501, false).events.remove(0),
        ],
    };
    sup.apply_observation_batch(same_batch).await;
    let st = sup.status().await;
    assert_eq!(st.active_inference_count, 0);
    assert_eq!(st.preemptions_total, 1);
    assert_eq!(store.load(&planned.id)?.phase, JobPhase::Preempted);

    sup.mark_observation_unavailable("closed").await;
    assert!(matches!(
        sup.start_job(&planned.id).await,
        Err(SupervisorError::ObservationUnavailable { .. })
    ));

    // PID-reuse guard: mismatched start marker treats our own live PID as already exited without signalling it.
    let self_pid = std::process::id();
    assert!(probe_worker_start_marker(self_pid).is_some());
    assert_eq!(
        terminate_recorded_worker_group(self_pid, Some("stale-reused-pid-marker"))?,
        TerminationOutcome::AlreadyExited
    );
    Ok(())
}

#[tokio::test]
async fn cancel_interrupts_blocked_worker_stdin_write_and_releases_admission() -> Result<()> {
    let dir = tempdir()?;
    let store = JobStore::open(dir.path().join("jobs"))?;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();

    let non_reading_worker = dir.path().join("non_reading_worker.py");
    fs::write(
        &non_reading_worker,
        format!(
            "import socket, time\n\
             sock = socket.create_connection(('127.0.0.1', {port}))\n\
             sock.sendall(b'B')\n\
             time.sleep(30)\n"
        ),
    )?;

    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
        non_reading_worker,
        PreemptPolicy::AllowConcurrent,
    );
    // 512 KiB exceeds typical OS pipe buffers so `stdin.write_all` blocks while the worker ignores stdin.
    let huge_model = "m".repeat(512 * 1024);
    let planned = store.plan(JobSpec::new(
        huge_model,
        dir.path().join("sft.jsonl"),
        dir.path().join("out"),
    ))?;

    let sup_start = sup.clone();
    let job_id = planned.id.clone();
    let start_task = tokio::spawn(async move { sup_start.start_job(&job_id).await });

    let (mut conn, _) = timeout(Duration::from_secs(5), listener.accept()).await??;
    let mut byte = [0_u8; 1];
    timeout(Duration::from_secs(5), conn.read_exact(&mut byte)).await??;
    assert_eq!(&byte, b"B");

    let cancelled = timeout(Duration::from_secs(3), sup.cancel(&planned.id)).await??;
    assert_eq!(cancelled.phase, JobPhase::Cancelled);

    let start_res = timeout(Duration::from_secs(3), start_task).await??;
    assert!(
        start_res.is_err(),
        "cancelled launch must fail rather than publish a live worker"
    );
    assert!(sup.status().await.idle_gpu);
    assert_eq!(store.load(&planned.id)?.phase, JobPhase::Cancelled);
    Ok(())
}

#[tokio::test]
async fn concurrent_cancel_and_start_on_planned_job_never_leaves_live_worker() -> Result<()> {
    let dir = tempdir()?;
    let store = JobStore::open(dir.path().join("jobs"))?;
    let sleep_worker = dir.path().join("idle_sleep_worker.py");
    fs::write(
        &sleep_worker,
        "import sys, time\nsys.stdin.readline()\ntime.sleep(30)\n",
    )?;
    let sup = TrainerSupervisor::new(
        store.clone(),
        PYTHON_BIN.clone(),
        sleep_worker,
        PreemptPolicy::AllowConcurrent,
    );

    for i in 0..8 {
        let planned = store.plan(JobSpec::new(
            "Qwen/Qwen3-4B".into(),
            dir.path().join("sft.jsonl"),
            dir.path().join(format!("out-{i}")),
        ))?;
        let (cancel_res, start_res) =
            tokio::join!(sup.cancel(&planned.id), sup.start_job(&planned.id));
        if let Ok(rec) = cancel_res {
            assert_eq!(rec.phase, JobPhase::Cancelled);
            assert!(
                start_res.is_err(),
                "start_job must not succeed alongside a successful cancel on iteration {i}"
            );
            assert!(
                sup.status().await.active_job_id.is_none(),
                "no live worker may remain after successful cancel on iteration {i}"
            );
            assert_eq!(store.load(&planned.id)?.phase, JobPhase::Cancelled);
        } else {
            // If start won first, clean up before next iteration.
            let _ = sup.cancel(&planned.id).await;
        }
    }
    Ok(())
}
