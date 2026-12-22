//! One-shot end-to-end `#2575`/`#1923` distillation orchestrator (`mesh-distill distill`).
//!
//! Composes `#3298` capture preparation (benchmark or `--open-traffic`), a minimum-yield gate,
//! durable `JobStore` planning, preemptible `TrainerSupervisor` execution, and post-training
//! cryptographic `bundle-manifest.json` verification.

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

/// Whether [`run_distill_async`] previews the pipeline without side effects or launches training.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistillRunMode {
    /// Preview preparation, yield gate, and job validation in a scratch directory without mutating `work_dir` or `JobStore`.
    DryRun,
    /// Write `work_dir/prepared`, persist the durable job, and launch training.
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
    /// Root working directory receiving `prepared/` and `artifacts/`.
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
    /// Prepared dataset directory (`None` on `--dry-run`, which uses an ephemeral scratch dir).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_dir: Option<PathBuf>,
    /// Artifact output directory (`<work_dir>/artifacts`).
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
    /// Cryptographic `bundle-manifest.json` verification report when training finished with a bundle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_verification: Option<BundleVerificationReport>,
    /// Concise human-readable status summary.
    pub detail: String,
}

struct ScratchDirGuard(PathBuf);

impl ScratchDirGuard {
    fn create() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("mesh-distill-dryrun-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir)
            .with_context(|| format!("create dry-run scratch dir {}", dir.display()))?;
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
        ensure_not_symlink_dir(&opts.work_dir.join("prepared"), "prepared dir")?;
        ensure_not_symlink_dir(&opts.work_dir.join("artifacts"), "artifacts dir")?;
    }
    let post_train = build_post_train_pipeline(opts.post_train.clone())?;
    let probe_spec = build_job_spec(
        opts,
        opts.work_dir.join("prepared").join("train_sft.jsonl"),
        opts.recipe
            .filter(|r| *r == TrainRecipe::SftDpoLora)
            .map(|_| opts.work_dir.join("prepared").join("train_dpo.jsonl")),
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
    post_train: Option<distill_core::PostTrainPipeline>,
) -> JobSpec {
    let mut spec = JobSpec::new(
        opts.base_model.trim().to_string(),
        train_sft_path,
        opts.work_dir.join("artifacts"),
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

fn execute_prepare_and_gate(opts: &DistillOptions) -> Result<PreparedStage> {
    let post_train = validate_distill_inputs(opts)?;
    let artifacts_dir = opts.work_dir.join("artifacts");
    let is_dry_run = opts.run_mode == DistillRunMode::DryRun;

    let scratch_guard = if is_dry_run {
        Some(ScratchDirGuard::create()?)
    } else {
        None
    };
    let target_prepared_dir = scratch_guard.as_ref().map_or_else(
        || opts.work_dir.join("prepared"),
        |g| g.path().to_path_buf(),
    );

    let stats = run_prepare_stage(opts, &target_prepared_dir)?;
    let dpo_available = stats.kept_dpo_pairs > 0;
    let effective_recipe = match opts.recipe {
        Some(r) => r,
        None if dpo_available => TrainRecipe::SftDpoLora,
        None => TrainRecipe::SftLora,
    };

    if stats.kept_examples < opts.min_examples {
        return Ok(PreparedStage::EarlyReturn(Box::new(DistillReport {
            status: DistillStatus::InsufficientYield,
            prepared_dir: (!is_dry_run).then_some(target_prepared_dir),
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
            prepared_dir: (!is_dry_run).then_some(target_prepared_dir),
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

    let train_sft_path = target_prepared_dir.join("train_sft.jsonl");
    let train_dpo_path = (effective_recipe == TrainRecipe::SftDpoLora && dpo_available)
        .then(|| target_prepared_dir.join("train_dpo.jsonl"));
    let spec = build_job_spec(opts, train_sft_path, train_dpo_path, post_train);
    spec.validate()
        .map_err(|e| anyhow::anyhow!("invalid planned job spec: {e}"))?;

    Ok(PreparedStage::Ready(Box::new(PreparedReady {
        prepared_dir: target_prepared_dir,
        stats,
        spec,
    })))
}

fn verify_bundle_if_present(artifacts_dir: &Path) -> Option<BundleVerificationReport> {
    let manifest_path = artifacts_dir.join("bundle-manifest.json");
    if fs::symlink_metadata(&manifest_path).is_err() {
        return None;
    }
    match verify_bundle_manifest(artifacts_dir) {
        Ok(report) => Some(report),
        Err(err) => Some(BundleVerificationReport {
            status: BundleVerifyStatus::Tampered,
            manifest_path,
            bundle_dir: artifacts_dir.to_path_buf(),
            schema_version: 0,
            job_id: None,
            base_model: String::new(),
            recipe: None,
            gate_decision: None,
            checks: Vec::new(),
            errors: vec![format!("bundle verification error: {err}")],
        }),
    }
}

fn summarize_settled_distill(
    final_rec: &JobRecord,
    bundle_verification: Option<&BundleVerificationReport>,
) -> (DistillStatus, String) {
    match final_rec.phase {
        JobPhase::Succeeded => {
            if let Some(bv) = bundle_verification
                && bv.status != BundleVerifyStatus::Verified
            {
                (
                    DistillStatus::Failed,
                    format!(
                        "job {} finished ({:?}) but bundle verification returned {:?}: {}",
                        final_rec.id,
                        final_rec.phase,
                        bv.status,
                        bv.errors.join("; ")
                    ),
                )
            } else {
                (
                    DistillStatus::Completed,
                    format!("job {} completed ({:?})", final_rec.id, final_rec.phase),
                )
            }
        }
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

    let started = supervisor.start_job(&planned.id).await?;
    if mode == DistillExecMode::StartDetached {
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

    let sup_for_settle = supervisor.clone();
    let id_for_settle = planned.id.clone();
    let mut settle_task =
        tokio::spawn(async move { sup_for_settle.wait_until_settled(&id_for_settle).await });
    let final_rec = tokio::select! {
        settled = &mut settle_task => settled.context("join distill settlement task")??,
        sig = tokio::signal::ctrl_c() => {
            sig.context("install Ctrl-C handler")?;
            let _ = supervisor.preempt_active("interrupted by Ctrl-C").await;
            supervisor.shutdown().await;
            settle_task.await.context("join distill settlement after Ctrl-C")??
        }
    };

    let bundle_verification = if final_rec.phase == JobPhase::Succeeded {
        let art = artifacts_dir.clone();
        tokio::task::spawn_blocking(move || verify_bundle_if_present(&art))
            .await
            .context("distill bundle verify join failed")?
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
