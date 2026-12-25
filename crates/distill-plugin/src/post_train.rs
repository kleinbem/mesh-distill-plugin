//! Post-training GGUF quantization, `#2575` Go/No-Go gate evaluation, and atomic slot promotion.

use std::fs;
use std::io::Read as _;
use std::net::TcpListener;
#[cfg(unix)]
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use distill_core::{
    BundleManifest, JobError, JobId, JobPhase, JobProgress, JobRecord, JobSpec, JobStore,
    PostTrainPipeline, PostTrainPromoteSpec, PostTrainQuantizeSpec, Split, sha256_file,
};
use distill_export::{
    ArtifactManifest, BundleAssemblyInput, ExportBackend, ExportError, ExportPlan, PromotedSlot,
    assemble_and_write_bundle_manifest, build_export_plan, execute_quantize_plan_cancellable,
    promote_verified_if_go,
};
use distill_verify::{
    EvalReport, GateThresholds, GoNoGoVerdict, SliceGateStatus, evaluate_reports_go_no_go,
    validate_matched_cohort, validate_report_summary,
};
use serde::Deserialize;

use crate::eval_client::{
    EvalClientError, GradeEndpointOptions, evaluate_ephemeral_candidate_endpoint_with_progress,
    evaluate_verified_candidate_endpoint_with_progress, write_eval_report,
};
use crate::hw_probe::check_auto_serve_memory_budget;
use crate::paths::{default_promoted_slot_dir, resolve_mesh_llm_bin};
use crate::worker_log::read_worker_error_tail;
use crate::worker_proc::probe_worker_start_marker;

const DEFAULT_EXPORT_STEP_TIMEOUT: Duration = Duration::from_mins(30);
const AUTO_SERVE_READY_TIMEOUT: Duration = Duration::from_mins(2);

/// CLI and IPC options configuring post-training GGUF export, Go/No-Go gate evaluation, and slot promotion.
#[derive(Debug, Clone, Default)]
pub struct PostTrainOptions {
    /// Whether GGUF conversion and quantization was explicitly requested.
    pub export_gguf: bool,
    /// Optional `skippy-quantize` executable path override (CLI only).
    pub skippy_quantize_bin: Option<PathBuf>,
    /// Optional baseline evaluation report JSON enabling post-export Go/No-Go comparison and slot promotion.
    pub promote_base_report: Option<PathBuf>,
    /// Optional pre-computed tuned evaluation report JSON.
    pub promote_tuned_report: Option<PathBuf>,
    /// Optional live loopback `OpenAI`-compatible `/v1` endpoint URL to grade during promotion.
    pub promote_eval_url: Option<String>,
    /// Spawn a temporary local `mesh-llm serve --local-model-only --gguf <candidate>` server for hands-free gating.
    pub promote_auto_serve: bool,
    /// Optional context window (`--ctx-size`) for `promote_auto_serve`.
    pub promote_eval_ctx_size: Option<u32>,
    /// Optional `mesh-llm` binary override for `promote_auto_serve` (CLI-only).
    pub promote_mesh_llm_bin: Option<PathBuf>,
    /// Optional benchmark `tasks.jsonl` path used with `promote_eval_url` or `promote_auto_serve`.
    pub promote_tasks: Option<PathBuf>,
    /// Optional promotion slot directory (`active.json`), defaulting to `$XDG_STATE_HOME/mesh-distill/promoted`.
    pub promote_slot_dir: Option<PathBuf>,
}

/// Construct an optional [`PostTrainPipeline`] from CLI or IPC job-planning arguments.
///
/// # Errors
///
/// Returns [`JobError::InvalidSpec`] if promotion sub-options are provided without `promote_base_report`.
pub fn build_post_train_pipeline(
    opts: PostTrainOptions,
) -> Result<Option<PostTrainPipeline>, JobError> {
    let has_secondary_promote = opts.promote_tuned_report.is_some()
        || opts
            .promote_eval_url
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        || opts.promote_auto_serve
        || opts.promote_eval_ctx_size.is_some()
        || opts.promote_mesh_llm_bin.is_some()
        || opts.promote_tasks.is_some()
        || opts.promote_slot_dir.is_some();
    if opts.promote_base_report.is_none() && has_secondary_promote {
        return Err(JobError::InvalidSpec(
            "post_train promotion options require promote_base_report".to_string(),
        ));
    }
    if !opts.export_gguf && opts.skippy_quantize_bin.is_none() && opts.promote_base_report.is_none()
    {
        return Ok(None);
    }
    let quantize = Some(PostTrainQuantizeSpec {
        skippy_quantize_bin: opts.skippy_quantize_bin,
        llama_cpp: None,
    });
    let promote = opts
        .promote_base_report
        .map(|base_report_path| PostTrainPromoteSpec {
            base_report_path,
            tuned_report_path: opts.promote_tuned_report,
            eval_base_url: opts.promote_eval_url,
            auto_serve: opts.promote_auto_serve,
            mesh_llm_bin: opts.promote_mesh_llm_bin,
            tasks_path: opts.promote_tasks,
            eval_model: None,
            eval_ctx_size: opts.promote_eval_ctx_size,
            slot_dir: opts
                .promote_slot_dir
                .unwrap_or_else(default_promoted_slot_dir),
        });
    Ok(Some(PostTrainPipeline { quantize, promote }))
}

/// Terminal disposition produced by [`execute_post_train`].
#[derive(Debug, Clone)]
pub(crate) enum PostTrainOutcome {
    /// Slot promotion and `JobPhase::Succeeded` were already committed atomically under the `JobStore` lock.
    AlreadyPersisted,
    /// Slot promotion succeeded on disk, but persisting `JobPhase::Succeeded` needs retry (`SyncAfterCommit` / I/O).
    PromotedPending {
        /// Canonical path of the promoted GGUF file.
        gguf_path: PathBuf,
        /// Human-readable transition summary.
        detail: String,
    },
    /// Quantization without promotion finished cleanly.
    Completed {
        /// Human-readable transition summary.
        detail: String,
    },
    /// Claim was cancelled or superseded by another run; leave existing store record untouched.
    Superseded,
    /// Ephemeral local evaluation server yielded VRAM to incoming host inference; transition to `Preempted`.
    Preempted {
        /// Human-readable preemption summary.
        detail: String,
    },
    /// Candidate GGUF was quantized and evaluated, but failed the `#2575` Go/No-Go gate.
    RejectedByGate {
        /// Gate rejection metrics summary.
        detail: String,
    },
    /// Quantization, endpoint identity check, report parsing, cohort check, or I/O failed.
    Failed {
        /// Diagnostic failure summary.
        detail: String,
    },
}

#[derive(Debug, Deserialize)]
struct SelectedAdapterRecord {
    job_id: String,
    adapter_dir: String,
}

/// Unique per-job model slug preventing later exports in the same `output_dir` from overwriting
/// an active or rollback GGUF file owned by an earlier job.
#[must_use]
pub fn candidate_model_slug(job_id: &JobId, base_model: &str) -> String {
    let base_slug = base_model.rsplit('/').next().unwrap_or("model");
    format!("{base_slug}-{job_id}")
}

/// Expected quantized GGUF filename stem for `(job_id, spec)`.
#[must_use]
pub fn candidate_quant_stem(job_id: &JobId, spec: &JobSpec) -> String {
    format!(
        "{}-MoA-Distill-{}",
        candidate_model_slug(job_id, &spec.base_model),
        spec.quant_type
    )
}

pub(crate) fn resolve_trained_adapter_dir_pub(job_id: &JobId, spec: &JobSpec) -> PathBuf {
    resolve_trained_adapter_dir(job_id, spec)
}

fn resolve_trained_adapter_dir(job_id: &JobId, spec: &JobSpec) -> PathBuf {
    let marker_path = spec.output_dir.join("export").join("selected_adapter.json");
    if let Ok(raw) = fs::read_to_string(&marker_path)
        && let Ok(parsed) = serde_json::from_str::<SelectedAdapterRecord>(&raw)
        && parsed.job_id == job_id.as_str()
        && !parsed.adapter_dir.trim().is_empty()
    {
        let recorded = PathBuf::from(parsed.adapter_dir);
        if recorded.is_dir() {
            return recorded;
        }
    }
    if spec
        .train_dpo_path
        .as_ref()
        .and_then(|p| fs::metadata(p).ok())
        .is_some_and(|m| m.len() > 0)
    {
        let dpo_adapter = spec.output_dir.join("dpo").join("adapter");
        if dpo_adapter.is_dir() {
            return dpo_adapter;
        }
    }
    spec.output_dir.join("sft").join("adapter")
}

fn build_quantize_backend(spec: &PostTrainQuantizeSpec) -> ExportBackend {
    if let Some(llama) = &spec.llama_cpp {
        ExportBackend::LlamaCpp {
            python_bin: llama.python_bin.clone(),
            convert_script: llama.convert_script.clone(),
            quantize_bin: llama.quantize_bin.clone(),
        }
    } else {
        ExportBackend::SkippyQuantize {
            bin: spec
                .skippy_quantize_bin
                .clone()
                .unwrap_or_else(|| PathBuf::from("skippy-quantize")),
        }
    }
}

fn build_job_export_plan(
    job_id: &JobId,
    spec: &JobSpec,
    quant_spec: &PostTrainQuantizeSpec,
) -> ExportPlan {
    let adapter_dir = resolve_trained_adapter_dir(job_id, spec);
    let work_dir = spec.output_dir.join("export");
    let backend = build_quantize_backend(quant_spec);
    let slug = candidate_model_slug(job_id, &spec.base_model);
    build_export_plan(
        &spec.base_model,
        spec.base_model_revision.clone(),
        &adapter_dir,
        &work_dir,
        &spec.quant_type,
        Some(&slug),
        &backend,
    )
}

/// Reconcile an abandoned `ExportingGguf` or `EvaluatingGate` job on startup/resume if its unique
/// candidate GGUF was already promoted into `slot_dir/active.json` before the previous process exited.
pub(crate) fn try_reconcile_abandoned_post_train(
    store: &JobStore,
    rec: &JobRecord,
) -> Result<Option<JobRecord>, JobError> {
    if !matches!(
        rec.phase,
        JobPhase::ExportingGguf | JobPhase::EvaluatingGate
    ) || rec.cancel_requested
    {
        return Ok(None);
    }
    let Some(post) = &rec.spec.post_train else {
        return Ok(None);
    };
    let (Some(quant_spec), Some(prom_spec)) = (&post.quantize, &post.promote) else {
        return Ok(None);
    };
    let active_json = prom_spec.slot_dir.join("active.json");
    let Ok(raw_slot) = fs::read_to_string(&active_json) else {
        return Ok(None);
    };
    let Ok(slot) = serde_json::from_str::<PromotedSlot>(&raw_slot) else {
        return Ok(None);
    };
    let plan = build_job_export_plan(&rec.id, &rec.spec, quant_spec);
    let Ok(expected_canon) = fs::canonicalize(&plan.quant_gguf) else {
        return Ok(None);
    };
    let Ok(active_canon) = fs::canonicalize(&slot.active_gguf) else {
        return Ok(None);
    };
    if active_canon != expected_canon {
        return Ok(None);
    }
    let Ok(actual_sha) = sha256_file(&active_canon) else {
        return Ok(None);
    };
    if !actual_sha.eq_ignore_ascii_case(&slot.active_sha256) {
        return Ok(None);
    }
    let reconciled = store.reconcile_promoted_for_abandoned_gate(
        &rec.id,
        slot.active_gguf.clone(),
        format!(
            "reconciled completed slot promotion into {} after restart",
            prom_spec.slot_dir.display()
        ),
    )?;
    if reconciled.is_some() {
        let adapter_dir = resolve_trained_adapter_dir(&rec.id, &rec.spec);
        if let Err(err) = assemble_and_write_bundle_manifest(&BundleAssemblyInput {
            job_id: &rec.id,
            spec: &rec.spec,
            adapter_dir: &adapter_dir,
            quant_gguf_path: Some(&slot.active_gguf),
            quant_gguf_sha256: Some(&slot.active_sha256),
            gate_decision: Some("GO"),
            promoted_slot_active: Some(true),
            supervisor_elapsed_secs: None,
            peak_temp_celsius: None,
            peak_power_mw: None,
        }) {
            tracing::warn!(
                "failed refreshing bundle-manifest.json during promotion recovery for {}: {err}",
                rec.id
            );
        }
    }
    Ok(reconciled)
}

const MAX_EVAL_REPORT_BYTES: u64 = 16 * 1024 * 1024;
const MAX_RECORDED_MANIFEST_BYTES: u64 = 2 * 1024 * 1024;

fn read_regular_json_bounded(path: &Path, limit: u64, label: &str) -> Result<String, String> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(format!("refusing symlinked {label} {}", path.display()));
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = opts
        .open(path)
        .map_err(|e| format!("failed opening {label} {}: {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("failed inspecting {label} {}: {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!("refusing non-regular {label} {}", path.display()));
    }
    let mut raw = String::new();
    file.take(limit.saturating_add(1))
        .read_to_string(&mut raw)
        .map_err(|e| format!("failed reading {label} {}: {e}", path.display()))?;
    if raw.len() as u64 > limit {
        return Err(format!(
            "{label} {} exceeds {limit} byte limit",
            path.display()
        ));
    }
    Ok(raw)
}

fn load_eval_report_json(path: &Path) -> Result<EvalReport, String> {
    let raw = read_regular_json_bounded(path, MAX_EVAL_REPORT_BYTES, "report")?;
    serde_json::from_str(&raw).map_err(|e| format!("failed parsing report {}: {e}", path.display()))
}

fn load_recorded_export_gguf_sha256(job_id: &JobId, spec: &JobSpec) -> Option<String> {
    let expected_fname = format!("{}.gguf", candidate_quant_stem(job_id, spec));
    let artifact_path = spec
        .output_dir
        .join("export")
        .join("artifact-manifest.json");
    if let Ok(raw) = read_regular_json_bounded(
        &artifact_path,
        MAX_RECORDED_MANIFEST_BYTES,
        "artifact manifest",
    ) && let Ok(am) = serde_json::from_str::<ArtifactManifest>(&raw)
        && am
            .plan
            .quant_gguf
            .file_name()
            .is_some_and(|n| n.to_string_lossy() == expected_fname)
        && let Some(sha) = am.quant_gguf_sha256.filter(|s| !s.trim().is_empty())
    {
        return Some(sha);
    }
    let bundle_path = spec.output_dir.join("bundle-manifest.json");
    if let Ok(raw) =
        read_regular_json_bounded(&bundle_path, MAX_RECORDED_MANIFEST_BYTES, "bundle manifest")
        && let Ok(bm) = serde_json::from_str::<BundleManifest>(&raw)
        && bm.job_id.as_deref() == Some(job_id.as_str())
        && bm.quant_gguf_filename == expected_fname
        && let Some(sha) = bm.quant_gguf_sha256.filter(|s| !s.trim().is_empty())
    {
        return Some(sha);
    }
    None
}

fn enter_claimed_phase<'a>(
    store: &JobStore,
    job_id: &JobId,
    claim_token: Option<&'a str>,
    phase: JobPhase,
    detail: &str,
    cancel_flag: &AtomicBool,
    preempt_flag: &AtomicBool,
) -> Result<&'a str, PostTrainOutcome> {
    let Some(tok) = claim_token else {
        return Err(PostTrainOutcome::Superseded);
    };
    if preempt_flag.load(Ordering::Relaxed) {
        return Err(PostTrainOutcome::Preempted {
            detail: "preempted post-training pipeline for incoming local inference".to_string(),
        });
    }
    if cancel_flag.load(Ordering::Relaxed) {
        let _ = store.transition_for_claim(
            job_id,
            Some(tok),
            JobPhase::Cancelled,
            Some("cancelled by operator".to_string()),
        );
        return Err(PostTrainOutcome::Superseded);
    }
    match store.transition_for_claim(job_id, Some(tok), phase, Some(detail.to_string())) {
        Ok(rec)
            if rec.phase == phase
                && rec.claim_token.as_deref() == Some(tok)
                && !rec.cancel_requested =>
        {
            // Keep a durable live owner PID on disk across ExportingGguf and EvaluatingGate so a
            // second supervisor never reclaims a running post-training pipeline.
            let owner_pid = std::process::id();
            match store.register_owner_for_claim(
                job_id,
                tok,
                Some(owner_pid),
                probe_worker_start_marker(owner_pid),
            ) {
                Ok(_) => Ok(tok),
                Err(JobError::NotStartable { .. }) => Err(PostTrainOutcome::Superseded),
                Err(err) => Err(PostTrainOutcome::Failed {
                    detail: format!("failed persisting owner lease for phase {phase}: {err}"),
                }),
            }
        }
        Ok(_) | Err(JobError::InvalidTransition { .. }) => Err(PostTrainOutcome::Superseded),
        Err(err) => Err(PostTrainOutcome::Failed {
            detail: format!("failed persisting phase {phase}: {err}"),
        }),
    }
}

fn run_quantize_stage(
    job_id: &JobId,
    spec: &JobSpec,
    quant_spec: &PostTrainQuantizeSpec,
    cancel_flag: &AtomicBool,
    preempt_flag: &AtomicBool,
) -> Result<(ExportPlan, ArtifactManifest), PostTrainOutcome> {
    let plan = build_job_export_plan(job_id, spec, quant_spec);
    match execute_quantize_plan_cancellable(&plan, DEFAULT_EXPORT_STEP_TIMEOUT, cancel_flag) {
        Ok(manifest) => Ok((plan, manifest)),
        Err(ExportError::Cancelled { .. }) if preempt_flag.load(Ordering::Relaxed) => {
            Err(PostTrainOutcome::Preempted {
                detail: "preempted GGUF export for incoming local inference".to_string(),
            })
        }
        Err(ExportError::Cancelled { .. }) => Err(PostTrainOutcome::Superseded),
        Err(err) => Err(PostTrainOutcome::Failed {
            detail: format!("GGUF quantization failed: {err}"),
        }),
    }
}

fn terminate_ephemeral_child(child_lock: &Mutex<Child>) {
    let mut child = child_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if child.try_wait().ok().flatten().is_some() {
        return;
    }
    let pid = child.id();
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    if let Ok(pgid) = libc::pid_t::try_from(pid)
        && pgid > 1
    {
        // SAFETY: child was spawned with `process_group(0)`, so `-pgid` signals its isolated group.
        unsafe {
            let _ = libc::kill(-pgid, libc::SIGTERM);
        }
        let grace_end = Instant::now() + Duration::from_secs(1);
        while Instant::now() < grace_end {
            if child.try_wait().ok().flatten().is_some() {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        // SAFETY: child was spawned with `process_group(0)`, so `-pgid` signals its isolated group.
        unsafe {
            let _ = libc::kill(-pgid, libc::SIGKILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

struct EphemeralEvalServerGuard {
    child: Arc<Mutex<Child>>,
    done: Arc<AtomicBool>,
    stopper: Option<std::thread::JoinHandle<()>>,
}

impl EphemeralEvalServerGuard {
    fn new(child: Child, stop_flag: &Arc<AtomicBool>, preempt_flag: &Arc<AtomicBool>) -> Self {
        let child = Arc::new(Mutex::new(child));
        let done = Arc::new(AtomicBool::new(false));
        let child_bg = Arc::clone(&child);
        let done_bg = Arc::clone(&done);
        let stop_bg = Arc::clone(stop_flag);
        let preempt_bg = Arc::clone(preempt_flag);
        // Stop the ephemeral server independently of any blocked HTTP call so preemption
        // frees VRAM immediately and aborts the in-flight request via socket close.
        let stopper = std::thread::Builder::new()
            .name("mesh-distill-eval-stopper".to_string())
            .spawn(move || {
                while !done_bg.load(Ordering::Relaxed) {
                    if preempt_bg.load(Ordering::Relaxed) || stop_bg.load(Ordering::Relaxed) {
                        terminate_ephemeral_child(&child_bg);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
            })
            .ok();
        Self {
            child,
            done,
            stopper,
        }
    }

    fn try_wait(&self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.child
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .try_wait()
    }
}

impl Drop for EphemeralEvalServerGuard {
    fn drop(&mut self) {
        self.done.store(true, Ordering::SeqCst);
        if let Some(handle) = self.stopper.take() {
            let _ = handle.join();
        }
        terminate_ephemeral_child(&self.child);
    }
}

fn open_ephemeral_server_log(log_path: &Path) -> Result<(fs::File, fs::File), PostTrainOutcome> {
    if let Some(parent) = log_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(meta) = fs::symlink_metadata(log_path)
        && meta.file_type().is_symlink()
    {
        return Err(PostTrainOutcome::Failed {
            detail: format!("refusing symlinked eval server log {}", log_path.display()),
        });
    }
    let mut log_opts = fs::OpenOptions::new();
    log_opts.create(true).truncate(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        log_opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let log_file = log_opts
        .open(log_path)
        .map_err(|err| PostTrainOutcome::Failed {
            detail: format!(
                "failed creating eval server log {}: {err}",
                log_path.display()
            ),
        })?;
    let stderr_file = log_file
        .try_clone()
        .map_err(|err| PostTrainOutcome::Failed {
            detail: format!("failed cloning eval server log handle: {err}"),
        })?;
    Ok((log_file, stderr_file))
}

#[expect(
    clippy::too_many_arguments,
    reason = "ephemeral server spawn binds store claim, host binary, candidate path, log path, and stop/preempt flags"
)]
fn spawn_ephemeral_eval_server(
    store: &JobStore,
    job_id: &JobId,
    active_tok: &str,
    mesh_llm_bin: &str,
    gguf_path: &Path,
    ctx_size: u32,
    log_path: &Path,
    stop_flag: &Arc<AtomicBool>,
    preempt_flag: &Arc<AtomicBool>,
) -> Result<(EphemeralEvalServerGuard, String, String), PostTrainOutcome> {
    if preempt_flag.load(Ordering::Relaxed) {
        return Err(PostTrainOutcome::Preempted {
            detail: "preempted ephemeral GGUF evaluation server for incoming local inference"
                .to_string(),
        });
    }
    if stop_flag.load(Ordering::Relaxed) {
        return Err(PostTrainOutcome::Superseded);
    }
    let canon_gguf = fs::canonicalize(gguf_path).map_err(|err| PostTrainOutcome::Failed {
        detail: format!(
            "failed canonicalizing candidate GGUF {}: {err}",
            gguf_path.display()
        ),
    })?;
    if let Err(detail) = check_auto_serve_memory_budget(&canon_gguf, ctx_size) {
        if preempt_flag.load(Ordering::Relaxed) {
            return Err(PostTrainOutcome::Preempted {
                detail: "preempted ephemeral GGUF evaluation server for incoming local inference"
                    .to_string(),
            });
        }
        if stop_flag.load(Ordering::Relaxed) {
            return Err(PostTrainOutcome::Superseded);
        }
        return Err(PostTrainOutcome::Failed { detail });
    }
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|err| PostTrainOutcome::Failed {
        detail: format!("failed binding ephemeral eval port: {err}"),
    })?;
    let port = listener
        .local_addr()
        .map_err(|err| PostTrainOutcome::Failed {
            detail: format!("failed inspecting ephemeral eval port: {err}"),
        })?
        .port();
    drop(listener);

    let (log_file, stderr_file) = open_ephemeral_server_log(log_path)?;

    let mut cmd = Command::new(mesh_llm_bin);
    // Bound KV cache (`--ctx-size` + `--parallel 1`) so 8 GiB unified-memory hosts like Jetson
    // Orin Nano do not OOM on default multi-slot context allocations.
    cmd.args(["serve", "--local-model-only", "--gguf"])
        .arg(&canon_gguf)
        .args([
            "--port",
            &port.to_string(),
            "--ctx-size",
            &ctx_size.to_string(),
            "--parallel",
            "1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(stderr_file));
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
    let child = cmd.spawn().map_err(|err| PostTrainOutcome::Failed {
        detail: format!("failed spawning ephemeral `{mesh_llm_bin} serve`: {err}"),
    })?;
    let pid = child.id();
    let guard = EphemeralEvalServerGuard::new(child, stop_flag, preempt_flag);
    match store.register_worker_for_claim(
        job_id,
        active_tok,
        Some(pid),
        probe_worker_start_marker(pid),
    ) {
        Ok(_) => {}
        Err(JobError::NotStartable { .. }) => {
            return Err(if preempt_flag.load(Ordering::Relaxed) {
                PostTrainOutcome::Preempted {
                    detail:
                        "preempted ephemeral GGUF evaluation server for incoming local inference"
                            .to_string(),
                }
            } else {
                PostTrainOutcome::Superseded
            });
        }
        Err(err) => {
            return Err(PostTrainOutcome::Failed {
                detail: format!("failed persisting ephemeral eval server PID {pid}: {err}"),
            });
        }
    }
    let base_url = format!("http://127.0.0.1:{port}/v1");
    let served_model_id = wait_for_ephemeral_eval_ready(
        &guard,
        mesh_llm_bin,
        &base_url,
        log_path,
        stop_flag,
        preempt_flag,
    )?;
    Ok((guard, base_url, served_model_id))
}

fn wait_for_ephemeral_eval_ready(
    guard: &EphemeralEvalServerGuard,
    mesh_llm_bin: &str,
    base_url: &str,
    log_path: &Path,
    stop_flag: &AtomicBool,
    preempt_flag: &AtomicBool,
) -> Result<String, PostTrainOutcome> {
    let models_url = format!("{base_url}/models");
    let agent = ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(2)))
            .max_redirects(0)
            .build(),
    );

    let deadline = Instant::now() + AUTO_SERVE_READY_TIMEOUT;
    loop {
        if preempt_flag.load(Ordering::Relaxed) {
            return Err(PostTrainOutcome::Preempted {
                detail: "preempted ephemeral GGUF evaluation server for incoming local inference"
                    .to_string(),
            });
        }
        if stop_flag.load(Ordering::Relaxed) {
            return Err(PostTrainOutcome::Superseded);
        }
        if let Ok(Some(status)) = guard.try_wait() {
            return Err(PostTrainOutcome::Failed {
                detail: format!(
                    "ephemeral `{mesh_llm_bin} serve` exited early with {status} (see {})",
                    log_path.display()
                ),
            });
        }
        if let Ok(mut resp) = agent.get(&models_url).call()
            && let Ok(body) = resp.body_mut().read_to_string()
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&body)
            && let Some(model_id) = val
                .get("data")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| arr.first())
                .and_then(|m| m.get("id"))
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            return Ok(model_id.to_string());
        }
        if Instant::now() >= deadline {
            return Err(PostTrainOutcome::Failed {
                detail: format!(
                    "timed out waiting for ephemeral `{mesh_llm_bin} serve` on {models_url} (see {})",
                    log_path.display()
                ),
            });
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}

fn map_live_eval_error(
    err: &EvalClientError,
    cancel_flag: &AtomicBool,
    preempt_flag: &AtomicBool,
    server_log: Option<&Path>,
) -> PostTrainOutcome {
    // Killing the ephemeral server on preemption/cancel aborts any in-flight HTTP call
    // with a transport error, so inspect the flags before matching EvalClientError.
    if preempt_flag.load(Ordering::Relaxed) {
        PostTrainOutcome::Preempted {
            detail: "preempted ephemeral GGUF evaluation for incoming local inference".to_string(),
        }
    } else if cancel_flag.load(Ordering::Relaxed) || matches!(err, EvalClientError::Cancelled) {
        PostTrainOutcome::Superseded
    } else {
        let log_hint = server_log
            .and_then(|p| read_worker_error_tail(p, 0).map(|tail| (p, tail)))
            .map_or_default(|(p, tail)| format!(" (server log {}: {tail})", p.display()));
        PostTrainOutcome::Failed {
            detail: format!("live endpoint evaluation failed: {err}{log_hint}"),
        }
    }
}

struct LiveEvalTarget {
    guard: Option<EphemeralEvalServerGuard>,
    url: String,
    ephemeral_model_id: Option<String>,
    ephemeral_log: Option<PathBuf>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "live eval target setup binds store claim, spec, promotion config, export plan, host binary, and stop/preempt flags"
)]
fn prepare_live_eval_target(
    store: &JobStore,
    job_id: &JobId,
    active_tok: &str,
    spec: &JobSpec,
    prom: &PostTrainPromoteSpec,
    plan: &ExportPlan,
    default_mesh_llm_bin: &str,
    cancel_flag: &Arc<AtomicBool>,
    preempt_flag: &Arc<AtomicBool>,
) -> Result<Option<LiveEvalTarget>, PostTrainOutcome> {
    if prom.auto_serve {
        let mesh_bin = prom.mesh_llm_bin.as_deref().map_or_else(
            || resolve_mesh_llm_bin(default_mesh_llm_bin),
            |p| p.display().to_string(),
        );
        let server_log = spec
            .output_dir
            .join("export")
            .join(format!("eval-server-{job_id}.log"));
        let eval_ctx_size = prom
            .eval_ctx_size
            .unwrap_or_else(|| spec.max_seq_len.clamp(2048, 4096));
        let (guard, url, served_model_id) = spawn_ephemeral_eval_server(
            store,
            job_id,
            active_tok,
            &mesh_bin,
            &plan.quant_gguf,
            eval_ctx_size,
            &server_log,
            cancel_flag,
            preempt_flag,
        )?;
        Ok(Some(LiveEvalTarget {
            guard: Some(guard),
            url,
            ephemeral_model_id: Some(served_model_id),
            ephemeral_log: Some(server_log),
        }))
    } else {
        Ok(prom
            .eval_base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|url| LiveEvalTarget {
                guard: None,
                url: url.to_string(),
                ephemeral_model_id: None,
                ephemeral_log: None,
            }))
    }
}

fn current_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[expect(
    clippy::too_many_arguments,
    reason = "evaluation stage coordinates job spec, promotion config, export plan, host binary, progress callback, and stop/preempt flags"
)]
fn obtain_tuned_eval_report(
    store: &JobStore,
    job_id: &JobId,
    active_tok: &str,
    spec: &JobSpec,
    prom: &PostTrainPromoteSpec,
    plan: &ExportPlan,
    manifest_sha: &str,
    default_mesh_llm_bin: &str,
    cancel_flag: &Arc<AtomicBool>,
    preempt_flag: &Arc<AtomicBool>,
    on_progress: &(dyn Fn(JobPhase, JobProgress) + Send + Sync),
) -> Result<EvalReport, PostTrainOutcome> {
    if let Some(target) = prepare_live_eval_target(
        store,
        job_id,
        active_tok,
        spec,
        prom,
        plan,
        default_mesh_llm_bin,
        cancel_flag,
        preempt_flag,
    )? {
        let Some(tasks_path) = prom.tasks_path.as_deref() else {
            return Err(PostTrainOutcome::Failed {
                detail: "post_train.promote.tasks_path is required for live evaluation".to_string(),
            });
        };
        let stem = candidate_quant_stem(job_id, spec);
        let model_name = prom
            .eval_model
            .as_deref()
            .or(target.ephemeral_model_id.as_deref())
            .unwrap_or(&stem);
        let grade_opts = GradeEndpointOptions {
            base_url: &target.url,
            model: model_name,
            model_gguf: Some(&plan.quant_gguf),
            tasks_path,
            splits: &[Split::Eval, Split::Control],
            max_tokens: 1024,
            timeout_secs: 180,
            api_key: None,
        };
        let mut last_persisted = Instant::now()
            .checked_sub(Duration::from_secs(2))
            .unwrap_or_else(Instant::now);
        let mut progress_cb = |done: usize, total: usize, task_id: &str| {
            let progress = JobProgress {
                stage: "eval_gate".to_string(),
                completed: Some(done as u64),
                total: Some(total as u64),
                loss: None,
                message: Some(format!("graded {done}/{total} ({task_id})")),
                updated_at_unix_secs: current_unix_secs(),
            };
            on_progress(JobPhase::EvaluatingGate, progress.clone());
            if done == 1 || done == total || last_persisted.elapsed() >= Duration::from_secs(1) {
                let _ = store.update_progress_for_claim(job_id, active_tok, progress);
                last_persisted = Instant::now();
            }
        };
        let eval_res = if let Some(served_id) = target.ephemeral_model_id.as_deref() {
            evaluate_ephemeral_candidate_endpoint_with_progress(
                &grade_opts,
                prom.eval_model.as_deref().unwrap_or(served_id),
                &plan.quant_gguf,
                manifest_sha,
                cancel_flag,
                Some(&mut progress_cb),
            )
        } else {
            evaluate_verified_candidate_endpoint_with_progress(
                &grade_opts,
                &stem,
                &plan.quant_gguf,
                manifest_sha,
                cancel_flag,
                Some(&mut progress_cb),
            )
        };
        let rep = eval_res.map_err(|err| {
            map_live_eval_error(
                &err,
                cancel_flag,
                preempt_flag,
                target.ephemeral_log.as_deref(),
            )
        })?;
        drop(target.guard);
        if prom.auto_serve {
            let _ = store.register_worker_for_claim(job_id, active_tok, None, None);
        }
        let report_out = spec
            .output_dir
            .join("export")
            .join(format!("eval-tuned-{job_id}.json"));
        write_eval_report(&rep, &report_out).map_err(|e| PostTrainOutcome::Failed {
            detail: format!("failed writing {}: {e}", report_out.display()),
        })?;
        Ok(rep)
    } else if let Some(tuned_path) = prom.tuned_report_path.as_deref() {
        load_eval_report_json(tuned_path).map_err(|detail| PostTrainOutcome::Failed { detail })
    } else {
        Err(PostTrainOutcome::Failed {
            detail: "post_train.promote missing tuned_report_path, eval_base_url, or auto_serve"
                .to_string(),
        })
    }
}

fn validate_promotion_reports<'a>(
    base_rep: &EvalReport,
    tuned_rep: &'a EvalReport,
    manifest_sha: &str,
) -> Result<&'a str, PostTrainOutcome> {
    if let Err(reason) = validate_report_summary(base_rep) {
        return Err(PostTrainOutcome::Failed {
            detail: format!("invalid baseline report summary: {reason}"),
        });
    }
    if let Err(reason) = validate_report_summary(tuned_rep) {
        return Err(PostTrainOutcome::Failed {
            detail: format!("invalid tuned report summary: {reason}"),
        });
    }
    if let Err(reason) = validate_matched_cohort(base_rep, tuned_rep) {
        return Err(PostTrainOutcome::Failed {
            detail: format!("evaluation cohort mismatch: {reason}"),
        });
    }
    if tuned_rep.tasks_sha256.is_none() {
        return Err(PostTrainOutcome::Failed {
            detail: "tuned evaluation report lacks tasks_sha256 benchmark fingerprint".to_string(),
        });
    }
    let Some(expected_sha) = tuned_rep.model_sha256.as_deref() else {
        return Err(PostTrainOutcome::Failed {
            detail: "tuned evaluation report lacks model_sha256 digest binding".to_string(),
        });
    };
    if !manifest_sha.eq_ignore_ascii_case(expected_sha) {
        return Err(PostTrainOutcome::Failed {
            detail: format!(
                "tuned report model_sha256 ({expected_sha}) does not match quantized GGUF ({manifest_sha})"
            ),
        });
    }
    Ok(expected_sha)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal post-train promotion stage binds claim, plan, manifest, host binary, and stop/preempt state"
)]
fn run_promote_stage(
    store: &JobStore,
    job_id: &JobId,
    active_tok: &str,
    spec: &JobSpec,
    prom: &PostTrainPromoteSpec,
    plan: &ExportPlan,
    manifest: &ArtifactManifest,
    default_mesh_llm_bin: &str,
    cancel_flag: &Arc<AtomicBool>,
    preempt_flag: &Arc<AtomicBool>,
    on_progress: &(dyn Fn(JobPhase, JobProgress) + Send + Sync),
) -> PostTrainOutcome {
    let Some(manifest_sha) = manifest.quant_gguf_sha256.as_deref() else {
        return PostTrainOutcome::Failed {
            detail: "quantized GGUF manifest missing quant_gguf_sha256".to_string(),
        };
    };
    let base_rep = match load_eval_report_json(&prom.base_report_path) {
        Ok(r) => r,
        Err(detail) => return PostTrainOutcome::Failed { detail },
    };
    let tuned_rep = match obtain_tuned_eval_report(
        store,
        job_id,
        active_tok,
        spec,
        prom,
        plan,
        manifest_sha,
        default_mesh_llm_bin,
        cancel_flag,
        preempt_flag,
        on_progress,
    ) {
        Ok(r) => r,
        Err(outcome) => return outcome,
    };

    let expected_sha = match validate_promotion_reports(&base_rep, &tuned_rep, manifest_sha) {
        Ok(sha) => sha,
        Err(outcome) => return outcome,
    };

    let verdict = evaluate_reports_go_no_go(&base_rep, &tuned_rep, GateThresholds::default());
    let ok_detail = format!(
        "passed Go/No-Go gate (reasoning {:+.1}, strict_pass {:+.1} pp) and promoted into {}",
        verdict.eval_reasoning_delta,
        verdict.eval_strict_pass_pp_delta,
        prom.slot_dir.display()
    );
    let mut committed_slot_path: Option<PathBuf> = None;
    let commit_res =
        store.commit_promotion_for_claim(job_id, active_tok, ok_detail.clone(), || {
            promote_verified_if_go(
                &plan.quant_gguf,
                &verdict,
                Some(expected_sha),
                &prom.slot_dir,
            )
            .map(|slot| {
                committed_slot_path = Some(slot.active_gguf.clone());
                slot.active_gguf
            })
        });
    let outcome = match commit_res {
        Ok(Ok(_record)) => PostTrainOutcome::AlreadyPersisted,
        Ok(Err(ExportError::GateRejected)) => {
            let failed_slices: Vec<&str> = verdict
                .slices
                .iter()
                .filter(|(_, s)| s.status == SliceGateStatus::Fail)
                .map(|(k, _)| k.as_str())
                .collect();
            let slice_note = if failed_slices.is_empty() {
                String::new()
            } else {
                format!(", regressed slices: {}", failed_slices.join(", "))
            };
            PostTrainOutcome::RejectedByGate {
                detail: format!(
                    "rejected by Go/No-Go gate (reasoning {:+.1}, strict_pass {:+.1} pp{slice_note})",
                    verdict.eval_reasoning_delta, verdict.eval_strict_pass_pp_delta
                ),
            }
        }
        Ok(Err(err)) => PostTrainOutcome::Failed {
            detail: format!("promotion verification failed: {err}"),
        },
        Err(JobError::InvalidTransition { .. }) => PostTrainOutcome::Superseded,
        Err(err) => {
            if err.is_committed() {
                PostTrainOutcome::AlreadyPersisted
            } else if let Some(gguf_path) = committed_slot_path {
                PostTrainOutcome::PromotedPending {
                    gguf_path,
                    detail: ok_detail,
                }
            } else {
                PostTrainOutcome::Failed {
                    detail: format!("failed committing slot promotion to job store: {err}"),
                }
            }
        }
    };
    if !matches!(outcome, PostTrainOutcome::Superseded) {
        record_promote_bundle_manifest(job_id, spec, plan, manifest, &verdict, &outcome);
    }
    outcome
}

fn record_promote_bundle_manifest(
    job_id: &JobId,
    spec: &JobSpec,
    plan: &ExportPlan,
    manifest: &ArtifactManifest,
    verdict: &GoNoGoVerdict,
    outcome: &PostTrainOutcome,
) {
    let promoted_ok = matches!(
        outcome,
        PostTrainOutcome::AlreadyPersisted | PostTrainOutcome::PromotedPending { .. }
    );
    let gate_label = match verdict.decision {
        distill_verify::Decision::Go => "GO",
        distill_verify::Decision::NoGo => "NO-GO",
    };
    let adapter_dir = resolve_trained_adapter_dir(job_id, spec);
    if let Err(err) = assemble_and_write_bundle_manifest(&BundleAssemblyInput {
        job_id,
        spec,
        adapter_dir: &adapter_dir,
        quant_gguf_path: Some(&plan.quant_gguf),
        quant_gguf_sha256: manifest.quant_gguf_sha256.as_deref(),
        gate_decision: Some(gate_label),
        promoted_slot_active: Some(promoted_ok),
        supervisor_elapsed_secs: None,
        peak_temp_celsius: None,
        peak_power_mw: None,
    }) {
        tracing::warn!("failed updating bundle-manifest.json after promotion for {job_id}: {err}");
    }
}

fn resolve_and_verify_promote_digest(
    job_id: &JobId,
    spec: &JobSpec,
    tuned: &EvalReport,
    allow_unverified_digest: bool,
) -> Result<Option<String>, String> {
    let recorded_export_sha = load_recorded_export_gguf_sha256(job_id, spec);
    if !allow_unverified_digest {
        if tuned.tasks_sha256.is_none() {
            return Err("refusing promotion: reports lack tasks_sha256".to_string());
        }
        let Some(tuned_sha) = tuned.model_sha256.as_deref() else {
            return Err("refusing promotion: tuned report lacks model_sha256".to_string());
        };
        let Some(export_sha) = recorded_export_sha.as_deref() else {
            return Err(format!(
                "refusing promotion: job {job_id} has no recorded export quant_gguf_sha256 in export/artifact-manifest.json or bundle-manifest.json (pass --allow-unverified-digest to override)"
            ));
        };
        if !export_sha.eq_ignore_ascii_case(tuned_sha) {
            return Err(format!(
                "refusing promotion: tuned report model_sha256 ({tuned_sha}) does not match job {job_id}'s recorded export digest ({export_sha})"
            ));
        }
        return Ok(Some(export_sha.to_string()));
    }
    Ok(tuned.model_sha256.clone())
}

/// Promote a completed job's exported quantized GGUF into `slot_dir` after validating `#2575`
/// Base vs. Tuned Go/No-Go gates, then update `<output_dir>/bundle-manifest.json`.
///
/// # Errors
///
/// Returns an actionable error string if the job, GGUF, or evaluation reports are missing,
/// invalid, mismatched, or fail Go/No-Go gating.
pub fn promote_job_artifact(
    store: &JobStore,
    job_id: &JobId,
    base_report_override: Option<&Path>,
    tuned_report_override: Option<&Path>,
    slot_dir_override: Option<&Path>,
    allow_unverified_digest: bool,
) -> Result<(PromotedSlot, GoNoGoVerdict, BundleManifest), String> {
    let rec = store.load(job_id).map_err(|e| e.to_string())?;
    if !matches!(rec.phase, JobPhase::Succeeded | JobPhase::RejectedByGate) {
        return Err(format!(
            "job {job_id} is in phase {} (only Succeeded or RejectedByGate jobs can be promoted)",
            rec.phase
        ));
    }
    let spec = &rec.spec;
    let quant_gguf = spec
        .output_dir
        .join("export")
        .join("gguf")
        .join(format!("{}.gguf", candidate_quant_stem(job_id, spec)));
    if !fs::symlink_metadata(&quant_gguf).is_ok_and(|m| m.file_type().is_file()) {
        return Err(format!(
            "job {job_id} has no regular exported GGUF at {} (run with --export-gguf first)",
            quant_gguf.display()
        ));
    }
    let prom_spec = spec.post_train.as_ref().and_then(|pt| pt.promote.as_ref());
    let base_report_path = base_report_override
        .map(Path::to_path_buf)
        .or_else(|| prom_spec.map(|p| p.base_report_path.clone()))
        .ok_or_else(|| {
            format!("job {job_id} has no configured base report; pass --base-report <PATH>")
        })?;
    let default_job_tuned = spec
        .output_dir
        .join("export")
        .join(format!("eval-tuned-{job_id}.json"));
    let default_tuned = spec.output_dir.join("export").join("eval-tuned.json");
    let tuned_report_path = tuned_report_override
        .map(Path::to_path_buf)
        .or_else(|| prom_spec.and_then(|p| p.tuned_report_path.clone()))
        .or_else(|| {
            fs::symlink_metadata(&default_job_tuned)
                .is_ok_and(|m| m.file_type().is_file())
                .then_some(default_job_tuned)
        })
        .or_else(|| {
            fs::symlink_metadata(&default_tuned)
                .is_ok_and(|m| m.file_type().is_file())
                .then_some(default_tuned)
        })
        .ok_or_else(|| {
            format!("job {job_id} has no tuned evaluation report; pass --tuned-report <PATH>")
        })?;
    let slot_dir = slot_dir_override
        .map(Path::to_path_buf)
        .or_else(|| prom_spec.map(|p| p.slot_dir.clone()))
        .unwrap_or_else(default_promoted_slot_dir);

    let base = load_eval_report_json(&base_report_path)?;
    let tuned = load_eval_report_json(&tuned_report_path)?;
    validate_report_summary(&base).map_err(|r| format!("invalid base report summary: {r}"))?;
    validate_report_summary(&tuned).map_err(|r| format!("invalid tuned report summary: {r}"))?;
    validate_matched_cohort(&base, &tuned).map_err(|r| format!("cohort mismatch: {r}"))?;
    let expected_sha =
        resolve_and_verify_promote_digest(job_id, spec, &tuned, allow_unverified_digest)?;
    let verdict = evaluate_reports_go_no_go(&base, &tuned, GateThresholds::default());
    let slot = promote_verified_if_go(&quant_gguf, &verdict, expected_sha.as_deref(), &slot_dir)
        .map_err(|e| e.to_string())?;
    let detail = format!(
        "passed Go/No-Go gate (reasoning {:+.1}, strict_pass {:+.1} pp) and promoted into {}",
        verdict.eval_reasoning_delta,
        verdict.eval_strict_pass_pp_delta,
        slot_dir.display()
    );
    store
        .record_promoted_gguf(job_id, slot.active_gguf.clone(), detail)
        .map_err(|e| {
            format!("failed recording promoted GGUF in job store; rerun promote to reconcile: {e}")
        })?;
    let adapter_dir = resolve_trained_adapter_dir(job_id, spec);
    let bundle = assemble_and_write_bundle_manifest(&BundleAssemblyInput {
        job_id,
        spec,
        adapter_dir: &adapter_dir,
        quant_gguf_path: Some(&quant_gguf),
        quant_gguf_sha256: Some(&slot.active_sha256),
        gate_decision: Some("GO"),
        promoted_slot_active: Some(true),
        supervisor_elapsed_secs: None,
        peak_temp_celsius: None,
        peak_power_mw: None,
    })
    .map_err(|e| e.to_string())?;
    Ok((slot, verdict, bundle))
}

fn record_quantize_bundle_manifest(
    job_id: &JobId,
    spec: &JobSpec,
    plan: &ExportPlan,
    manifest: &ArtifactManifest,
) {
    let adapter_dir = resolve_trained_adapter_dir(job_id, spec);
    if let Err(err) = assemble_and_write_bundle_manifest(&BundleAssemblyInput {
        job_id,
        spec,
        adapter_dir: &adapter_dir,
        quant_gguf_path: Some(&plan.quant_gguf),
        quant_gguf_sha256: manifest.quant_gguf_sha256.as_deref(),
        gate_decision: None,
        promoted_slot_active: Some(false),
        supervisor_elapsed_secs: None,
        peak_temp_celsius: None,
        peak_power_mw: None,
    }) {
        tracing::warn!(
            "failed updating bundle-manifest.json after GGUF export for {job_id}: {err}"
        );
    }
}

/// Run the configured [`PostTrainPipeline`] synchronously (intended for `spawn_blocking`).
#[expect(
    clippy::too_many_arguments,
    reason = "post-train executor binds job store, claim, spec, pipeline, host binary, and stop/preempt flags"
)]
pub(crate) fn execute_post_train<F, P>(
    store: &JobStore,
    job_id: &JobId,
    claim_token: Option<&str>,
    spec: &JobSpec,
    pipeline: &PostTrainPipeline,
    default_mesh_llm_bin: &str,
    cancel_flag: &Arc<AtomicBool>,
    preempt_flag: &Arc<AtomicBool>,
    on_phase_entered: F,
    on_progress: P,
) -> PostTrainOutcome
where
    F: FnOnce(),
    P: Fn(JobPhase, JobProgress) + Send + Sync,
{
    let Some(quant_spec) = &pipeline.quantize else {
        on_phase_entered();
        return PostTrainOutcome::Completed {
            detail: "isolated trainer worker completed".to_string(),
        };
    };

    let enter_res = enter_claimed_phase(
        store,
        job_id,
        claim_token,
        JobPhase::ExportingGguf,
        "converting and quantizing fused SafeTensors to GGUF",
        cancel_flag,
        preempt_flag,
    );
    on_phase_entered();
    let active_tok = match enter_res {
        Ok(tok) => tok,
        Err(outcome) => return outcome,
    };
    let quant_start = JobProgress {
        stage: "quantize".to_string(),
        completed: Some(0),
        total: Some(1),
        loss: None,
        message: Some("converting and quantizing GGUF".to_string()),
        updated_at_unix_secs: current_unix_secs(),
    };
    on_progress(JobPhase::ExportingGguf, quant_start.clone());
    let _ = store.update_progress_for_claim(job_id, active_tok, quant_start);

    let (plan, manifest) =
        match run_quantize_stage(job_id, spec, quant_spec, cancel_flag, preempt_flag) {
            Ok(pair) => pair,
            Err(outcome) => return outcome,
        };
    let quant_done = JobProgress {
        stage: "quantize".to_string(),
        completed: Some(1),
        total: Some(1),
        loss: None,
        message: Some("quantized GGUF verified".to_string()),
        updated_at_unix_secs: current_unix_secs(),
    };
    on_progress(JobPhase::ExportingGguf, quant_done.clone());
    let _ = store.update_progress_for_claim(job_id, active_tok, quant_done);
    record_quantize_bundle_manifest(job_id, spec, &plan, &manifest);

    let Some(prom_spec) = &pipeline.promote else {
        return PostTrainOutcome::Completed {
            detail: format!("exported verified GGUF to {}", plan.quant_gguf.display()),
        };
    };

    if let Err(outcome) = enter_claimed_phase(
        store,
        job_id,
        Some(active_tok),
        JobPhase::EvaluatingGate,
        "evaluating #2575 Go/No-Go gate on candidate GGUF",
        cancel_flag,
        preempt_flag,
    ) {
        return outcome;
    }
    let eval_start = JobProgress {
        stage: "eval_gate".to_string(),
        completed: Some(0),
        total: None,
        loss: None,
        message: Some("preparing evaluation endpoint".to_string()),
        updated_at_unix_secs: current_unix_secs(),
    };
    on_progress(JobPhase::EvaluatingGate, eval_start.clone());
    let _ = store.update_progress_for_claim(job_id, active_tok, eval_start);

    run_promote_stage(
        store,
        job_id,
        active_tok,
        spec,
        prom_spec,
        &plan,
        &manifest,
        default_mesh_llm_bin,
        cancel_flag,
        preempt_flag,
        &on_progress,
    )
}
