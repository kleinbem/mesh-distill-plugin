//! One-shot end-to-end `#2575`/`#1923` distillation orchestrator (`mesh-distill distill`).
//!
//! Composes `#3298` capture preparation (benchmark or `--open-traffic`), a minimum-yield gate,
//! immutable per-run dataset/artifact directories, durable `JobStore` planning, preemptible
//! `TrainerSupervisor` execution, and post-training cryptographic `bundle-manifest.json`
//! verification bound to the settled job ID.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use distill_core::{
    JobPhase, JobRecord, JobSpec, PrepareOptions, PrepareStats, TrainRecipe, VerificationMode,
    prepare_dataset, prepare_open_traffic_dataset,
};
use distill_export::{BundleVerificationReport, BundleVerifyStatus, verify_bundle_manifest};
use distill_verify::{grade_open_traffic_candidate, grade_verdict, infer_open_traffic_spec};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::post_train::{PostTrainOptions, build_post_train_pipeline};
use crate::supervisor::TrainerSupervisor;

const DEFAULT_BENCHMARK_TASKS: &str = "benchmarks/gate0/prompts/fleet_sql_tasks.jsonl";

/// High-level outcome of a `mesh-distill distill` invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistillStatus {
    /// `--dry-run` verified enough examples to train without mutating `work_dir` or `JobStore`.
    DryRunReady,
    /// Prepared SFT rows (or DPO pairs for `sft-dpo-lora`) fell below the configured yield threshold.
    InsufficientYield,
    /// Durable training job was planned and launched asynchronously (plugin IPC mode).
    Started,
    /// Training (and any configured post-train export/gate/promotion) completed and verified cleanly.
    Completed,
    /// Training was cleanly preempted by local inference, wall-time cap, or operator signal.
    Preempted,
    /// Training, post-train pipeline, or bundle verification failed.
    Failed,
}

/// Execution mode for [`run_distill_async`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistillExecMode {
    /// Plan, start, wait until settled (with graceful Ctrl-C preemption), and verify bundle.
    StartAndWait,
    /// Plan, start asynchronously on the supervisor, and return immediately (non-blocking IPC).
    StartDetached,
}

/// Capture verification source for [`DistillOptions`].
#[derive(Debug, Clone)]
pub enum DistillSource {
    /// Benchmark `tasks.jsonl` suite (defaults to `fleet_sql_tasks.jsonl` when `tasks` is `None`).
    Benchmark {
        /// Optional path to a benchmark `tasks.jsonl` suite.
        tasks: Option<PathBuf>,
    },
    /// Open-traffic JSON-Schema / `OpenAI` tool-call / draft-consensus verification.
    OpenTraffic {
        /// Optional held-out `tasks.jsonl` whose `eval`/`control` prompts must still be blocked.
        holdout_tasks: Option<PathBuf>,
    },
}

/// Validate and build a [`DistillSource`] while rejecting incompatible `tasks` / `holdout_tasks`
/// combinations.
///
/// # Errors
///
/// Returns an error if `tasks` is passed alongside `open_traffic`, or if `holdout_tasks` is
/// passed without `open_traffic`.
pub fn resolve_distill_source(
    open_traffic: bool,
    tasks: Option<PathBuf>,
    holdout_tasks: Option<PathBuf>,
) -> Result<DistillSource> {
    if open_traffic {
        if tasks.is_some() {
            bail!(
                "tasks cannot be combined with open_traffic (pass holdout_tasks to block held-out eval/control prompts)"
            );
        }
        Ok(DistillSource::OpenTraffic { holdout_tasks })
    } else {
        if holdout_tasks.is_some() {
            bail!("holdout_tasks is only valid when open_traffic is enabled");
        }
        Ok(DistillSource::Benchmark { tasks })
    }
}

/// Whether [`run_distill_async`] previews the pipeline without side effects or launches training.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistillRunMode {
    /// Preview preparation, yield gate, and job validation in a private `0700` scratch directory without mutating `work_dir` or `JobStore`.
    DryRun,
    /// Write an immutable per-run directory under `work_dir/runs/`, persist the durable job, and launch training.
    Execute,
}

/// Full configuration for one-shot `mesh-distill distill` orchestration.
#[derive(Debug, Clone)]
pub struct DistillOptions {
    /// One or more `#3298` `moa-turns.jsonl` capture files.
    pub captures: Vec<PathBuf>,
    /// Capture verification mode (benchmark suite vs. open-traffic).
    pub source: DistillSource,
    /// `#3298` preparation filtering, draft recovery, and secret-redaction policy.
    pub prepare: PrepareOptions,
    /// Root working directory receiving isolated per-run `runs/<run_id>/{prepared,artifacts}` directories.
    pub work_dir: PathBuf,
    /// Base Hugging Face model ID (e.g. `"Qwen/Qwen3-4B"`).
    pub base_model: String,
    /// Optional pinned Hugging Face revision/commit SHA for `base_model`.
    pub base_model_revision: Option<String>,
    /// Optional explicit recipe (`sft-lora` or `sft-dpo-lora`); auto-detected when `None`.
    pub recipe: Option<TrainRecipe>,
    /// Minimum prepared SFT rows required before launching a training job.
    pub min_examples: usize,
    /// Maximum sequence length in tokens.
    pub max_seq_len: u32,
    /// `LoRA` rank `r`.
    pub lora_r: u32,
    /// `LoRA` scaling factor `alpha`.
    pub lora_alpha: u32,
    /// Optional mid-epoch checkpoint cadence in optimizer steps.
    pub checkpoint_interval_steps: Option<u32>,
    /// Optional per-job wall-time ceiling in seconds.
    pub max_wall_secs: Option<u64>,
    /// Optional SPDX license or provenance declaration for `bundle-manifest.json`.
    pub license: Option<String>,
    /// Post-training GGUF export and Go/No-Go promotion options.
    pub post_train: PostTrainOptions,
    /// Whether to preview without mutating disk (`DryRun`) or execute training (`Execute`).
    pub run_mode: DistillRunMode,
}

/// Structured report emitted by `mesh-distill distill` and the `distill` plugin operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillReport {
    /// Final or launched pipeline status.
    pub status: DistillStatus,
    /// Immutable prepared dataset directory for this run (`None` on `--dry-run` or `insufficient_yield`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_dir: Option<PathBuf>,
    /// Immutable artifact output directory for this run (`<work_dir>/runs/<run_id>/artifacts`).
    pub artifacts_dir: PathBuf,
    /// Counters returned by `#3298` capture preparation.
    pub prepare_stats: PrepareStats,
    /// Configured minimum verified SFT rows threshold.
    pub min_examples: usize,
    /// Effective training recipe selected (`"sft-lora"` or `"sft-dpo-lora"`).
    pub recipe: String,
    /// Durable job record once planned/started (`None` on `--dry-run` or `insufficient_yield`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job: Option<JobRecord>,
    /// Cryptographic `bundle-manifest.json` verification report when training finished.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_verification: Option<BundleVerificationReport>,
    /// Concise human-readable status summary.
    pub detail: String,
}

struct ScratchDirGuard(PathBuf);

impl ScratchDirGuard {
    fn create() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("mesh-distill-dryrun-{}", Uuid::new_v4()));
        let mut builder = fs::DirBuilder::new();
        builder.recursive(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder
            .create(&dir)
            .with_context(|| format!("create private dry-run scratch dir {}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn ensure_not_symlink_dir(path: &Path, label: &str) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_dir() => Ok(()),
        Ok(_) => bail!(
            "refusing symlink or non-directory for {label}: {}",
            path.display()
        ),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err).with_context(|| format!("inspect {label} {}", path.display())),
    }
}

fn validate_distill_inputs(
    opts: &DistillOptions,
    run_root: &Path,
) -> Result<Option<distill_core::PostTrainPipeline>> {
    if opts.captures.is_empty() {
        bail!("at least one capture file is required");
    }
    if opts.min_examples == 0 {
        bail!("min_examples must be >= 1");
    }
    if let VerificationMode::RequireScore { min_score } = opts.prepare.verification
        && min_score > 100
    {
        bail!("min_score must be in 0..=100");
    }
    if opts.work_dir.as_os_str().is_empty() {
        bail!("work_dir must be non-empty");
    }
    if opts.run_mode == DistillRunMode::Execute {
        ensure_not_symlink_dir(&opts.work_dir, "work_dir")?;
        ensure_not_symlink_dir(&opts.work_dir.join("runs"), "runs dir")?;
    }
    let post_train = build_post_train_pipeline(opts.post_train.clone())?;
    let probe_spec = build_job_spec(
        opts,
        run_root.join("prepared").join("train_sft.jsonl"),
        opts.recipe
            .filter(|r| *r == TrainRecipe::SftDpoLora)
            .map(|_| run_root.join("prepared").join("train_dpo.jsonl")),
        run_root.join("artifacts"),
        post_train.clone(),
    );
    probe_spec
        .validate()
        .map_err(|e| anyhow::anyhow!("invalid distill job configuration: {e}"))?;
    Ok(post_train)
}

fn build_job_spec(
    opts: &DistillOptions,
    train_sft_path: PathBuf,
    train_dpo_path: Option<PathBuf>,
    output_dir: PathBuf,
    post_train: Option<distill_core::PostTrainPipeline>,
) -> JobSpec {
    let mut spec = JobSpec::new(
        opts.base_model.trim().to_string(),
        train_sft_path,
        output_dir,
    );
    spec.base_model_revision = opts
        .base_model_revision
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    spec.recipe = opts.recipe;
    spec.train_dpo_path = train_dpo_path;
    spec.max_seq_len = opts.max_seq_len;
    spec.lora_r = opts.lora_r;
    spec.lora_alpha = opts.lora_alpha;
    spec.checkpoint_interval_steps = opts.checkpoint_interval_steps;
    spec.max_wall_secs = opts.max_wall_secs;
    spec.license = opts
        .license
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    spec.post_train = post_train;
    spec
}

fn run_prepare_stage(opts: &DistillOptions, out_dir: &Path) -> Result<PrepareStats> {
    let manifest = match &opts.source {
        DistillSource::OpenTraffic { holdout_tasks } => prepare_open_traffic_dataset(
            &opts.captures,
            holdout_tasks.as_deref(),
            out_dir,
            &opts.prepare,
            |rec, raw| {
                let spec = infer_open_traffic_spec(rec);
                grade_open_traffic_candidate(&spec, raw)
            },
        )?,
        DistillSource::Benchmark { tasks } => {
            let resolved_tasks = tasks
                .as_deref()
                .unwrap_or_else(|| Path::new(DEFAULT_BENCHMARK_TASKS));
            prepare_dataset(
                &opts.captures,
                resolved_tasks,
                out_dir,
                &opts.prepare,
                grade_verdict,
            )?
        }
    };
    Ok(manifest.stats)
}

enum PreparedStage {
    EarlyReturn(Box<DistillReport>),
    Ready(Box<PreparedReady>),
}

struct PreparedReady {
    prepared_dir: PathBuf,
    stats: PrepareStats,
    spec: JobSpec,
}

fn reserve_immutable_run_dir(work_dir: &Path, run_id: &str) -> Result<PathBuf> {
    let runs_dir = work_dir.join("runs");
    fs::create_dir_all(&runs_dir)
        .with_context(|| format!("create runs dir {}", runs_dir.display()))?;
    let run_root = runs_dir.join(run_id);
    let mut builder = fs::DirBuilder::new();
    builder.recursive(false);
    builder
        .create(&run_root)
        .with_context(|| format!("reserve immutable run dir {}", run_root.display()))?;
    Ok(run_root)
}

fn execute_prepare_and_gate(opts: &DistillOptions) -> Result<PreparedStage> {
    let run_id = format!("distill-{}", &Uuid::new_v4().simple().to_string()[..12]);
    let planned_run_root = opts.work_dir.join("runs").join(&run_id);
    let post_train = validate_distill_inputs(opts, &planned_run_root)?;
    let artifacts_dir = planned_run_root.join("artifacts");
    let is_dry_run = opts.run_mode == DistillRunMode::DryRun;

    // Prepare in a private 0700 scratch dir first so dry-runs and insufficient-yield runs leave
    // work_dir untouched and never collide with an earlier running or preempted job's inputs.
    let scratch_guard = ScratchDirGuard::create()?;
    let stats = run_prepare_stage(opts, scratch_guard.path())?;
    let dpo_available = stats.kept_dpo_pairs > 0;
    let effective_recipe = match opts.recipe {
        Some(r) => r,
        None if dpo_available => TrainRecipe::SftDpoLora,
        None => TrainRecipe::SftLora,
    };

    if stats.kept_examples < opts.min_examples {
        return Ok(PreparedStage::EarlyReturn(Box::new(DistillReport {
            status: DistillStatus::InsufficientYield,
            prepared_dir: None,
            artifacts_dir,
            min_examples: opts.min_examples,
            recipe: effective_recipe.to_string(),
            job: None,
            bundle_verification: None,
            detail: format!(
                "prepared {} SFT example(s), below min_examples={}",
                stats.kept_examples, opts.min_examples
            ),
            prepare_stats: stats,
        })));
    }

    if effective_recipe == TrainRecipe::SftDpoLora && !dpo_available {
        return Ok(PreparedStage::EarlyReturn(Box::new(DistillReport {
            status: DistillStatus::InsufficientYield,
            prepared_dir: None,
            artifacts_dir,
            min_examples: opts.min_examples,
            recipe: effective_recipe.to_string(),
            job: None,
            bundle_verification: None,
            detail: "recipe sft-dpo-lora requested, but 0 DPO preference pairs were extracted"
                .to_string(),
            prepare_stats: stats,
        })));
    }

    if is_dry_run {
        return Ok(PreparedStage::EarlyReturn(Box::new(DistillReport {
            status: DistillStatus::DryRunReady,
            prepared_dir: None,
            artifacts_dir,
            min_examples: opts.min_examples,
            recipe: effective_recipe.to_string(),
            job: None,
            bundle_verification: None,
            detail: format!(
                "dry-run ready: {} SFT example(s), {} DPO pair(s) (recipe={})",
                stats.kept_examples, stats.kept_dpo_pairs, effective_recipe
            ),
            prepare_stats: stats,
        })));
    }

    let run_root = reserve_immutable_run_dir(&opts.work_dir, &run_id)?;
    let prepared_dir = run_root.join("prepared");
    fs::create_dir_all(&prepared_dir)
        .with_context(|| format!("create prepared dir {}", prepared_dir.display()))?;
    for entry in fs::read_dir(scratch_guard.path())
        .with_context(|| format!("list scratch dir {}", scratch_guard.path().display()))?
    {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let dest = prepared_dir.join(entry.file_name());
            fs::copy(entry.path(), &dest).with_context(|| {
                format!(
                    "copy prepared dataset file {} -> {}",
                    entry.path().display(),
                    dest.display()
                )
            })?;
        }
    }

    let train_sft_path = prepared_dir.join("train_sft.jsonl");
    let train_dpo_path = (effective_recipe == TrainRecipe::SftDpoLora && dpo_available)
        .then(|| prepared_dir.join("train_dpo.jsonl"));
    let spec = build_job_spec(
        opts,
        train_sft_path,
        train_dpo_path,
        run_root.join("artifacts"),
        post_train,
    );
    spec.validate()
        .map_err(|e| anyhow::anyhow!("invalid planned job spec: {e}"))?;

    Ok(PreparedStage::Ready(Box::new(PreparedReady {
        prepared_dir,
        stats,
        spec,
    })))
}

/// Preview a `--dry-run` distillation without opening `JobStore` or starting a `TrainerSupervisor`.
///
/// # Errors
///
/// Returns an error if options are invalid or capture preparation fails.
pub fn preview_distill_dry_run(opts: &DistillOptions) -> Result<DistillReport> {
    if opts.run_mode != DistillRunMode::DryRun {
        bail!("preview_distill_dry_run requires DistillRunMode::DryRun");
    }
    match execute_prepare_and_gate(opts)? {
        PreparedStage::EarlyReturn(report) => Ok(*report),
        PreparedStage::Ready(_) => bail!("dry-run unexpectedly reached Ready state"),
    }
}

fn verify_bundle_for_job(artifacts_dir: &Path, expected_job_id: &str) -> BundleVerificationReport {
    let manifest_path = artifacts_dir.join("bundle-manifest.json");
    match verify_bundle_manifest(artifacts_dir) {
        Ok(mut report) => {
            if report.job_id.as_deref() != Some(expected_job_id) {
                let msg = format!(
                    "bundle-manifest.json job_id {:?} does not match settled job {:?}",
                    report.job_id, expected_job_id
                );
                report.status = BundleVerifyStatus::Tampered;
                report.errors.push(msg);
            }
            report
        }
        Err(err) => BundleVerificationReport {
            status: BundleVerifyStatus::Incomplete,
            manifest_path,
            bundle_dir: artifacts_dir.to_path_buf(),
            schema_version: 0,
            job_id: None,
            base_model: String::new(),
            recipe: None,
            gate_decision: None,
            checks: Vec::new(),
            errors: vec![format!("bundle verification failed: {err}")],
        },
    }
}

fn summarize_settled_distill(
    final_rec: &JobRecord,
    bundle_verification: Option<&BundleVerificationReport>,
) -> (DistillStatus, String) {
    match final_rec.phase {
        JobPhase::Succeeded => match bundle_verification {
            Some(bv) if bv.status == BundleVerifyStatus::Verified => (
                DistillStatus::Completed,
                format!("job {} completed and bundle verified", final_rec.id),
            ),
            Some(bv) => (
                DistillStatus::Failed,
                format!(
                    "job {} finished ({:?}) but bundle verification returned {:?}: {}",
                    final_rec.id,
                    final_rec.phase,
                    bv.status,
                    bv.errors.join("; ")
                ),
            ),
            None => (
                DistillStatus::Failed,
                format!(
                    "job {} finished ({:?}) without a verified bundle-manifest.json",
                    final_rec.id, final_rec.phase
                ),
            ),
        },
        JobPhase::Preempted => (
            DistillStatus::Preempted,
            format!(
                "job {} preempted cleanly; resume with `mesh-distill job run {}`",
                final_rec.id, final_rec.id
            ),
        ),
        other => (
            DistillStatus::Failed,
            format!("job {} ended in phase {:?}", final_rec.id, other),
        ),
    }
}

/// Execute the one-shot `mesh-distill distill` workflow asynchronously.
///
/// # Errors
///
/// Returns an error if inputs are invalid, capture preparation fails, planning/starting the
/// durable job fails, or supervisor settlement fails.
pub async fn run_distill_async(
    opts: DistillOptions,
    supervisor: TrainerSupervisor,
    mode: DistillExecMode,
) -> Result<DistillReport> {
    let opts_for_prep = opts.clone();
    let stage = tokio::task::spawn_blocking(move || execute_prepare_and_gate(&opts_for_prep))
        .await
        .context("distill prepare task join failed")??;

    let (prepared_dir, prepare_stats, spec) = match stage {
        PreparedStage::EarlyReturn(report) => return Ok(*report),
        PreparedStage::Ready(ready) => (ready.prepared_dir, ready.stats, ready.spec),
    };

    let artifacts_dir = spec.output_dir.clone();
    let recipe = spec.effective_recipe().to_string();
    let sup_for_plan = supervisor.clone();
    let planned = tokio::task::spawn_blocking(move || sup_for_plan.open_store()?.plan(spec))
        .await
        .context("distill plan task join failed")??;

    if mode == DistillExecMode::StartDetached {
        let started = supervisor.start_job(&planned.id).await?;
        return Ok(DistillReport {
            status: DistillStatus::Started,
            prepared_dir: Some(prepared_dir),
            artifacts_dir,
            min_examples: opts.min_examples,
            recipe,
            detail: format!(
                "started job {} ({} SFT rows, {} DPO pairs)",
                started.id, prepare_stats.kept_examples, prepare_stats.kept_dpo_pairs
            ),
            prepare_stats,
            job: Some(started),
            bundle_verification: None,
        });
    }

    // Register Ctrl-C handling before start_job spawns the worker process group.
    let (sig_tx, mut sig_rx) = tokio::sync::oneshot::channel::<()>();
    let sig_task = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            let _ = sig_tx.send(());
        }
    });
    tokio::task::yield_now().await;

    let _ = supervisor.start_job(&planned.id).await?;
    let sup_for_settle = supervisor.clone();
    let id_for_settle = planned.id.clone();
    let mut settle_task =
        tokio::spawn(async move { sup_for_settle.wait_until_settled(&id_for_settle).await });
    let final_rec = tokio::select! {
        settled = &mut settle_task => {
            sig_task.abort();
            settled.context("join distill settlement task")??
        }
        _ = &mut sig_rx => {
            let _ = supervisor.preempt_active("interrupted by Ctrl-C").await;
            supervisor.shutdown().await;
            settle_task.await.context("join distill settlement after Ctrl-C")??
        }
    };

    let bundle_verification = if final_rec.phase == JobPhase::Succeeded {
        let art = artifacts_dir.clone();
        let expected_id = final_rec.id.as_str().to_string();
        Some(
            tokio::task::spawn_blocking(move || verify_bundle_for_job(&art, &expected_id))
                .await
                .context("distill bundle verify join failed")?,
        )
    } else {
        None
    };

    let (outcome, detail) = summarize_settled_distill(&final_rec, bundle_verification.as_ref());
    Ok(DistillReport {
        status: outcome,
        prepared_dir: Some(prepared_dir),
        artifacts_dir,
        prepare_stats,
        min_examples: opts.min_examples,
        recipe,
        job: Some(final_rec),
        bundle_verification,
        detail,
    })
}
