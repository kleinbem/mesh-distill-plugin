//! Durable, atomic (`temp + fsync + rename`) job state machine for `#1923` `model-trainer.v1`.

use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

/// Strongly-typed identifier for a distillation/training job.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct JobId(String);

impl JobId {
    /// Generate a fresh random job identifier (`job-<uuid>`).
    #[must_use]
    pub fn generate() -> Self {
        Self(format!("job-{}", Uuid::new_v4()))
    }

    /// Parse and validate a non-empty safe filename job identifier.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::InvalidId`] if the ID is empty or contains path separators.
    pub fn try_new(raw: impl Into<String>) -> Result<Self, JobError> {
        let s = raw.into();
        if s.trim().is_empty()
            || s.contains('/')
            || s.contains('\\')
            || s.contains("..")
            || !s
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(JobError::InvalidId(s));
        }
        Ok(Self(s))
    }

    /// Borrow the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consume the identifier and return the owned inner [`String`].
    #[must_use]
    pub fn into_inner(self) -> String {
        self.0
    }
}

impl AsRef<str> for JobId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<JobId> for String {
    fn from(id: JobId) -> Self {
        id.0
    }
}

impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for JobId {
    type Err = JobError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_new(s)
    }
}

impl TryFrom<String> for JobId {
    type Error = JobError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::try_new(value)
    }
}

impl TryFrom<&str> for JobId {
    type Error = JobError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::try_new(value)
    }
}

/// Errors produced by [`JobStore`] and job state transitions.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum JobError {
    /// Job identifier was empty or contained unsafe path characters.
    #[error("invalid job id {0:?}")]
    InvalidId(String),
    /// No job record existed on disk for the given [`JobId`].
    #[error("job {0} not found")]
    NotFound(JobId),
    /// Attempted to move a job out of a terminal [`JobPhase`].
    #[error("invalid state transition for {id}: {from} -> {to}")]
    InvalidTransition {
        /// Target job ID.
        id: JobId,
        /// Current persisted phase.
        from: JobPhase,
        /// Requested destination phase.
        to: JobPhase,
    },
    /// Attempted to claim a job for execution from a non-startable phase (e.g. already `RunningSft` or terminal).
    #[error("job {id} cannot be claimed for execution from phase {phase}")]
    NotStartable {
        /// Target job ID.
        id: JobId,
        /// Current persisted phase.
        phase: JobPhase,
    },
    /// Job specification contained invalid or non-finite hyperparameters.
    #[error("invalid job specification: {0}")]
    InvalidSpec(String),
    /// Persisted job record ID did not match its filename.
    #[error("job record ID mismatch in {path}: expected {expected}, found {found}")]
    MismatchedId {
        /// Path of the mismatched JSON record.
        path: String,
        /// Expected [`JobId`].
        expected: JobId,
        /// Deserialized [`JobId`] inside the file.
        found: JobId,
    },
    /// Filesystem read, write, sync, or rename error before the destination record changed.
    #[error("job store I/O failed on {path}: {source}")]
    Io {
        /// Path that failed I/O.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// Atomic rename committed the new record on disk, but syncing the containing directory failed.
    #[error("job record committed at {path}, but directory sync failed: {source}")]
    SyncAfterCommit {
        /// Directory path whose `sync_all` failed after rename.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// Malformed job JSON record at a known path.
    #[error("malformed job record {path}: {source}")]
    RecordJson {
        /// Path of the malformed JSON record.
        path: String,
        /// Underlying JSON parser error.
        #[source]
        source: serde_json::Error,
    },
    /// Unserializable job JSON payload.
    #[error("job JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

impl JobError {
    /// Whether the underlying `fs::rename` already made the updated record visible on disk.
    #[must_use]
    pub const fn is_committed(&self) -> bool {
        matches!(self, Self::SyncAfterCommit { .. })
    }
}

/// Lifecycle phases of a bounded local fine-tuning job (`#1923`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobPhase {
    /// Persisted and awaiting idle-GPU admission.
    Planned,
    /// Stage 1 `QLoRA` SFT worker subprocess is actively running.
    RunningSft,
    /// Stage 2 `#3298` worker-draft DPO subprocess is actively running.
    RunningDpo,
    /// Converting and quantizing fused `SafeTensors` into GGUF.
    ExportingGguf,
    /// Grading candidate GGUF against held-out `eval` and `control` splits.
    EvaluatingGate,
    /// Passed Go/No-Go gate (or training completed cleanly).
    Succeeded,
    /// Reaped mid-run to yield VRAM to incoming local inference; eligible to resume.
    Preempted,
    /// Explicitly cancelled by the operator.
    Cancelled,
    /// Completed training/export but failed the `#2575` Go/No-Go gate.
    RejectedByGate,
    /// Worker subprocess or export pipeline exited with an error.
    Failed,
}

impl JobPhase {
    /// Canonical `snake_case` phase name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Planned => "planned",
            Self::RunningSft => "running_sft",
            Self::RunningDpo => "running_dpo",
            Self::ExportingGguf => "exporting_gguf",
            Self::EvaluatingGate => "evaluating_gate",
            Self::Succeeded => "succeeded",
            Self::Preempted => "preempted",
            Self::Cancelled => "cancelled",
            Self::RejectedByGate => "rejected_by_gate",
            Self::Failed => "failed",
        }
    }

    /// Whether the job has reached a terminal state (unless resumed from `Preempted`).
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Cancelled | Self::RejectedByGate | Self::Failed
        )
    }

    /// Whether a GPU subprocess may actively hold VRAM in this phase.
    #[must_use]
    pub const fn is_running(self) -> bool {
        matches!(
            self,
            Self::RunningSft | Self::RunningDpo | Self::ExportingGguf | Self::EvaluatingGate
        )
    }
}

impl fmt::Display for JobPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `llama.cpp` converter and quantizer paths for [`PostTrainQuantizeSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaCppExportSpec {
    /// Python executable running `convert_hf_to_gguf.py`.
    pub python_bin: PathBuf,
    /// Path to `convert_hf_to_gguf.py`.
    pub convert_script: PathBuf,
    /// Path to `llama-quantize`.
    pub quantize_bin: PathBuf,
}

/// Post-training GGUF conversion and quantization settings (`JobPhase::ExportingGguf`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostTrainQuantizeSpec {
    /// Optional binary name or path for `skippy-quantize` (defaults to `"skippy-quantize"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skippy_quantize_bin: Option<PathBuf>,
    /// Optional `llama.cpp` backend override (`convert_hf_to_gguf.py` + `llama-quantize`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llama_cpp: Option<LlamaCppExportSpec>,
}

/// Post-export `#2575` Go/No-Go evaluation and atomic slot promotion settings (`JobPhase::EvaluatingGate`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostTrainPromoteSpec {
    /// Base model evaluation report JSON (`eval-base.json`).
    pub base_report_path: PathBuf,
    /// Pre-computed tuned evaluation report JSON (used when `eval_base_url` is omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tuned_report_path: Option<PathBuf>,
    /// Optional live `OpenAI`-compatible `/v1` endpoint URL serving the newly quantized GGUF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_base_url: Option<String>,
    /// Spawn a temporary local `mesh-llm serve --local-model-only --gguf <candidate>` server on an
    /// ephemeral loopback port for hands-free `#2575` gate evaluation (mutually exclusive with
    /// `eval_base_url` and `tuned_report_path`).
    #[serde(default)]
    pub auto_serve: bool,
    /// Optional `mesh-llm` binary override for `auto_serve` (CLI-only; ignored over plugin IPC).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_llm_bin: Option<PathBuf>,
    /// Benchmark `tasks.jsonl` path required when grading `eval_base_url` or `auto_serve`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tasks_path: Option<PathBuf>,
    /// Optional model identifier sent in live evaluation requests (defaults to `base_model`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_model: Option<String>,
    /// Optional context window size (`--ctx-size`) for `auto_serve` evaluation (default: `max_seq_len` clamped to `2048..=4096`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_ctx_size: Option<u32>,
    /// Destination promotion slot directory receiving `active.json`.
    pub slot_dir: PathBuf,
}

/// Optional automated post-training `ExportingGguf` -> `EvaluatingGate` -> `Promoted` pipeline.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostTrainPipeline {
    /// Convert and quantize `output_dir/export/fused-safetensors` into a verified GGUF file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantize: Option<PostTrainQuantizeSpec>,
    /// Evaluate or compare against `base_report_path` and promote into `slot_dir` on `GO`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promote: Option<PostTrainPromoteSpec>,
}

/// Typed training recipe declared in [`JobSpec`] (`#1923`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TrainRecipe {
    /// Supervised `LoRA`/`QLoRA` fine-tuning (`train_sft_path` only).
    #[default]
    SftLora,
    /// Two-stage `LoRA`/`QLoRA` SFT followed by `#3298` DPO preference refinement.
    SftDpoLora,
}

impl TrainRecipe {
    /// Canonical kebab-case recipe name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SftLora => "sft-lora",
            Self::SftDpoLora => "sft-dpo-lora",
        }
    }
}

impl fmt::Display for TrainRecipe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TrainRecipe {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sft-lora" | "sft_lora" => Ok(Self::SftLora),
            "sft-dpo-lora" | "sft_dpo_lora" => Ok(Self::SftDpoLora),
            other => Err(format!(
                "invalid recipe {other:?} (expected 'sft-lora' or 'sft-dpo-lora')"
            )),
        }
    }
}

/// Declarative specification for a bounded `QLoRA` SFT (+ optional `#3298` DPO) training job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobSpec {
    /// Upstream Hugging Face base model identifier (e.g., `"Qwen/Qwen3-4B"`).
    pub base_model: String,
    /// Optional pinned upstream Hugging Face revision/commit SHA for `base_model`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_revision: Option<String>,
    /// Typed training recipe (`"sft-lora"` or `"sft-dpo-lora"`). Omitted in pre-`v0.7.0` records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<TrainRecipe>,
    /// Path to `train_sft.jsonl`.
    pub train_sft_path: PathBuf,
    /// Optional held-out validation JSONL path (`val_sft.jsonl`) hashed into the bundle manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_sft_path: Option<PathBuf>,
    /// Optional path to `train_dpo.jsonl` for Stage 2 preference tuning.
    pub train_dpo_path: Option<PathBuf>,
    /// Output directory receiving adapter checkpoints and telemetry JSON.
    pub output_dir: PathBuf,
    /// Maximum token sequence length during training.
    pub max_seq_len: u32,
    /// `LoRA` rank `r`.
    pub lora_r: u32,
    /// `LoRA` scaling factor `alpha`.
    pub lora_alpha: u32,
    /// Stage 1 SFT peak learning rate.
    pub learning_rate: f64,
    /// Stage 1 SFT epoch count.
    pub sft_epochs: u32,
    /// Stage 2 DPO KL penalty `beta`.
    pub dpo_beta: f64,
    /// Stage 2 DPO peak learning rate.
    pub dpo_learning_rate: f64,
    /// Stage 2 DPO epoch count.
    pub dpo_epochs: u32,
    /// Target GGUF quantization type (e.g., `"Q4_K_M"`).
    pub quant_type: String,
    /// Optional mid-epoch checkpoint save cadence in optimizer steps (`1..=10_000`) for step-level resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_interval_steps: Option<u32>,
    /// Optional per-job wall-time ceiling in seconds (`60..=604_800`) before clean checkpoint preemption.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wall_secs: Option<u64>,
    /// Optional SPDX license or provenance declaration recorded in `bundle-manifest.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// Optional post-training GGUF export, Go/No-Go gate evaluation, and atomic slot promotion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_train: Option<PostTrainPipeline>,
}

fn is_loopback_eval_url(url: &str) -> bool {
    let trimmed = url.trim();
    let Some(rest) = trimmed.strip_prefix("http://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let host = if let Some(after_bracket) = authority.strip_prefix("[::1]") {
        if after_bracket.is_empty()
            || after_bracket
                .strip_prefix(':')
                .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        {
            "[::1]"
        } else {
            return false;
        }
    } else if let Some((h, port)) = authority.rsplit_once(':') {
        if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        h
    } else {
        authority
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "[::1]"
}

impl JobSpec {
    /// Validated Gate 0 v4.1 default sequence length (`2048` tokens).
    pub const DEFAULT_MAX_SEQ_LEN: u32 = 2048;
    /// Validated Gate 0 v4.1 default `LoRA` rank (`16`).
    pub const DEFAULT_LORA_R: u32 = 16;
    /// Validated Gate 0 v4.1 default `LoRA` alpha (`32`).
    pub const DEFAULT_LORA_ALPHA: u32 = 32;
    /// Validated Gate 0 v4.1 Stage 1 SFT learning rate (`7e-5`).
    pub const DEFAULT_LEARNING_RATE: f64 = 7e-5;
    /// Validated Gate 0 v4.1 Stage 1 SFT epoch count (`4`).
    pub const DEFAULT_SFT_EPOCHS: u32 = 4;
    /// Validated Gate 0 v4.1 Stage 2 DPO `beta` (`0.25`).
    pub const DEFAULT_DPO_BETA: f64 = 0.25;
    /// Validated Gate 0 v4.1 Stage 2 DPO learning rate (`5e-6`).
    pub const DEFAULT_DPO_LEARNING_RATE: f64 = 5e-6;
    /// Validated Gate 0 v4.1 Stage 2 DPO epoch count (`1`).
    pub const DEFAULT_DPO_EPOCHS: u32 = 1;
    /// Default GGUF quantization scheme (`"Q4_K_M"`).
    pub const DEFAULT_QUANT_TYPE: &'static str = "Q4_K_M";

    /// Construct a [`JobSpec`] pre-populated with the validated Gate 0 v4.1 hyperparameters.
    #[must_use]
    pub fn new(base_model: String, train_sft_path: PathBuf, output_dir: PathBuf) -> Self {
        Self {
            base_model,
            base_model_revision: None,
            recipe: None,
            train_sft_path,
            val_sft_path: None,
            train_dpo_path: None,
            output_dir,
            max_seq_len: Self::DEFAULT_MAX_SEQ_LEN,
            lora_r: Self::DEFAULT_LORA_R,
            lora_alpha: Self::DEFAULT_LORA_ALPHA,
            learning_rate: Self::DEFAULT_LEARNING_RATE,
            sft_epochs: Self::DEFAULT_SFT_EPOCHS,
            dpo_beta: Self::DEFAULT_DPO_BETA,
            dpo_learning_rate: Self::DEFAULT_DPO_LEARNING_RATE,
            dpo_epochs: Self::DEFAULT_DPO_EPOCHS,
            quant_type: Self::DEFAULT_QUANT_TYPE.to_string(),
            checkpoint_interval_steps: None,
            max_wall_secs: None,
            license: None,
            post_train: None,
        }
    }

    /// Return the effective [`TrainRecipe`], inferring `SftDpoLora` when `recipe` was omitted on
    /// historical specs that specify `train_dpo_path`.
    #[must_use]
    pub const fn effective_recipe(&self) -> TrainRecipe {
        if let Some(r) = self.recipe {
            r
        } else if self.train_dpo_path.is_some() {
            TrainRecipe::SftDpoLora
        } else {
            TrainRecipe::SftLora
        }
    }

    fn validate_paths_and_identifiers(&self) -> Result<(), JobError> {
        if self.base_model.trim().is_empty() {
            return Err(JobError::InvalidSpec(
                "base_model cannot be empty".to_string(),
            ));
        }
        let model_tail = self.base_model.rsplit('/').next().unwrap_or("");
        if model_tail.is_empty()
            || model_tail == "."
            || model_tail == ".."
            || model_tail.contains('\\')
            || model_tail.contains('\0')
        {
            return Err(JobError::InvalidSpec(format!(
                "base_model has invalid final path component: '{}'",
                self.base_model
            )));
        }
        if self.train_sft_path.as_os_str().is_empty() || self.output_dir.as_os_str().is_empty() {
            return Err(JobError::InvalidSpec(
                "train_sft_path and output_dir cannot be empty".to_string(),
            ));
        }
        if self
            .val_sft_path
            .as_ref()
            .is_some_and(|p| p.as_os_str().is_empty())
        {
            return Err(JobError::InvalidSpec(
                "val_sft_path cannot be empty when set".to_string(),
            ));
        }
        if self
            .train_dpo_path
            .as_ref()
            .is_some_and(|p| p.as_os_str().is_empty())
        {
            return Err(JobError::InvalidSpec(
                "train_dpo_path cannot be empty when set".to_string(),
            ));
        }
        if let Some(rev) = &self.base_model_revision {
            let valid_rev = !rev.is_empty()
                && rev.len() <= 128
                && !rev.starts_with('-')
                && !rev.contains("..")
                && rev
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'/' | b'-'));
            if !valid_rev {
                return Err(JobError::InvalidSpec(
                    "base_model_revision must be 1..=128 chars in [A-Za-z0-9._/-], without leading '-' or '..'".to_string(),
                ));
            }
        }
        if let Some(lic) = &self.license
            && (lic.trim().is_empty() || lic.len() > 128)
        {
            return Err(JobError::InvalidSpec(
                "license must be non-empty and <= 128 chars".to_string(),
            ));
        }
        let valid_quant = !self.quant_type.is_empty()
            && self.quant_type.len() <= 64
            && !self.quant_type.starts_with('.')
            && !self.quant_type.starts_with('-')
            && !self.quant_type.contains("..")
            && self
                .quant_type
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
        if !valid_quant {
            return Err(JobError::InvalidSpec(format!(
                "quant_type must be 1..=64 safe filename chars [A-Za-z0-9._-] without path separators (got '{}')",
                self.quant_type
            )));
        }
        Ok(())
    }

    /// Validate hyperparameters before persisting a job record.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::InvalidSpec`] if any numeric or string parameter is out of range.
    pub fn validate(&self) -> Result<(), JobError> {
        self.validate_paths_and_identifiers()?;
        if let Some(recipe) = self.recipe {
            match recipe {
                TrainRecipe::SftDpoLora if self.train_dpo_path.is_none() => {
                    return Err(JobError::InvalidSpec(
                        "recipe 'sft-dpo-lora' requires train_dpo_path".to_string(),
                    ));
                }
                TrainRecipe::SftLora if self.train_dpo_path.is_some() => {
                    return Err(JobError::InvalidSpec(
                        "recipe 'sft-lora' cannot be combined with train_dpo_path (use 'sft-dpo-lora')".to_string(),
                    ));
                }
                _ => {}
            }
        }
        if let Some(steps) = self.checkpoint_interval_steps
            && !(1..=10_000).contains(&steps)
        {
            return Err(JobError::InvalidSpec(format!(
                "checkpoint_interval_steps must be in 1..=10000 (got {steps})"
            )));
        }
        if let Some(secs) = self.max_wall_secs
            && !(60..=604_800).contains(&secs)
        {
            return Err(JobError::InvalidSpec(format!(
                "max_wall_secs must be in 60..=604800 (got {secs})"
            )));
        }
        if self.max_seq_len == 0 || self.lora_r == 0 || self.lora_alpha == 0 || self.sft_epochs == 0
        {
            return Err(JobError::InvalidSpec(
                "max_seq_len, lora_r, lora_alpha, and sft_epochs must be > 0".to_string(),
            ));
        }
        for (name, val) in [
            ("learning_rate", self.learning_rate),
            ("dpo_beta", self.dpo_beta),
            ("dpo_learning_rate", self.dpo_learning_rate),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(JobError::InvalidSpec(format!(
                    "{name} must be finite and > 0 (got {val})"
                )));
            }
        }
        if let Some(post) = &self.post_train {
            validate_post_train_pipeline(post)?;
        }
        Ok(())
    }
}

fn validate_post_train_pipeline(post: &PostTrainPipeline) -> Result<(), JobError> {
    let Some(prom) = &post.promote else {
        return Ok(());
    };
    if post.quantize.is_none() {
        return Err(JobError::InvalidSpec(
            "post_train.promote requires post_train.quantize to be enabled".to_string(),
        ));
    }
    if prom.base_report_path.as_os_str().is_empty() || prom.slot_dir.as_os_str().is_empty() {
        return Err(JobError::InvalidSpec(
            "post_train.promote requires non-empty base_report_path and slot_dir".to_string(),
        ));
    }
    let live_url = prom
        .eval_base_url
        .as_deref()
        .map(str::trim)
        .filter(|u| !u.is_empty());
    let has_tuned = prom
        .tuned_report_path
        .as_ref()
        .is_some_and(|p| !p.as_os_str().is_empty());
    let has_tasks = prom
        .tasks_path
        .as_ref()
        .is_some_and(|p| !p.as_os_str().is_empty());
    if let Some(ctx) = prom.eval_ctx_size {
        if !prom.auto_serve {
            return Err(JobError::InvalidSpec(
                "post_train.promote.eval_ctx_size requires post_train.promote.auto_serve"
                    .to_string(),
            ));
        }
        if !(512..=32_768).contains(&ctx) {
            return Err(JobError::InvalidSpec(format!(
                "post_train.promote.eval_ctx_size must be in 512..=32768 (got {ctx})"
            )));
        }
    }
    if prom.auto_serve {
        if live_url.is_some() || has_tuned {
            return Err(JobError::InvalidSpec(
                "post_train.promote.auto_serve cannot be combined with eval_base_url or tuned_report_path"
                    .to_string(),
            ));
        }
        if !has_tasks {
            return Err(JobError::InvalidSpec(
                "post_train.promote requires non-empty tasks_path when auto_serve is enabled"
                    .to_string(),
            ));
        }
    } else if let Some(url) = live_url {
        if !is_loopback_eval_url(url) {
            return Err(JobError::InvalidSpec(format!(
                "post_train.promote.eval_base_url must be a loopback http:// URL (got {url})"
            )));
        }
        if !has_tasks {
            return Err(JobError::InvalidSpec(
                "post_train.promote requires non-empty tasks_path when eval_base_url is set"
                    .to_string(),
            ));
        }
    } else if !has_tuned {
        return Err(JobError::InvalidSpec(
            "post_train.promote requires tuned_report_path, eval_base_url, or auto_serve"
                .to_string(),
        ));
    }
    Ok(())
}

/// Structured live execution progress for an active training or post-training job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobProgress {
    /// Current substage (`"sft"`, `"dpo"`, `"fuse"`, `"quantize"`, `"eval_gate"`).
    pub stage: String,
    /// Completed steps or evaluated tasks in the current substage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed: Option<u64>,
    /// Total expected steps or tasks in the current substage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    /// Latest training loss when reported by the worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss: Option<f64>,
    /// Short human-readable status note (e.g. `"task eval-12"` or `"epoch 2/4"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Unix timestamp (seconds) when this progress snapshot was recorded.
    pub updated_at_unix_secs: u64,
}

/// Durable job record persisted atomically by [`JobStore`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobRecord {
    /// Unique job identifier.
    pub id: JobId,
    /// Current lifecycle phase.
    pub phase: JobPhase,
    /// Creation timestamp (seconds since Unix epoch).
    pub created_at_unix_secs: u64,
    /// Last transition timestamp (seconds since Unix epoch).
    pub updated_at_unix_secs: u64,
    /// Number of times this job yielded the GPU due to incoming inference.
    pub preempt_count: u32,
    /// Human-readable note from the most recent phase transition.
    pub last_detail: Option<String>,
    /// Most recent structured substage progress snapshot while running (or final completed substage).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<JobProgress>,
    /// Path to promoted GGUF once `EvaluatingGate` succeeds.
    pub promoted_gguf_path: Option<PathBuf>,
    /// Active isolated worker process-group ID while `phase` is `RunningSft` or `RunningDpo`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_pgid: Option<u32>,
    /// OS process-start fingerprint paired with `worker_pgid` to detect PID reuse across crashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_start_marker: Option<String>,
    /// Supervisor process ID owning an active claim (including post-training export/evaluation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_pid: Option<u32>,
    /// OS process-start fingerprint paired with `owner_pid` to prevent PID-reuse false liveness.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_start_marker: Option<String>,
    /// Unique lease token minted per `claim_for_run` to isolate concurrent or restarted supervisors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim_token: Option<String>,
    /// Startable phase (`Planned` or `Preempted`) prior to the active claim, for crash recovery.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim_previous_phase: Option<JobPhase>,
    /// Durable cross-process cancellation intent recorded before signalling `worker_pgid`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cancel_requested: bool,
    /// Immutable training and export hyperparameters.
    pub spec: JobSpec,
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Atomic file-backed store for durable restart-safe job records.
#[derive(Debug, Clone)]
pub struct JobStore {
    root: PathBuf,
    write_lock: Arc<Mutex<()>>,
}

impl JobStore {
    /// Open or create a [`JobStore`] directory at `root`.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::Io`] if `root` cannot be created.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, JobError> {
        let root = root.into();
        create_dir_all_and_sync(&root)?;
        Ok(Self {
            root,
            write_lock: Arc::new(Mutex::new(())),
        })
    }

    /// Directory backing this store.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn record_path(&self, id: &JobId) -> PathBuf {
        self.root.join(format!("{}.json", id.as_str()))
    }

    fn acquire_locks(&self) -> Result<(std::sync::MutexGuard<'_, ()>, File), JobError> {
        let mem_guard = self
            .write_lock
            .lock()
            .expect("job store write lock poisoned");
        let lock_path = self.root.join(".store.lock");
        let lock_file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|source| JobError::Io {
                path: lock_path.display().to_string(),
                source,
            })?;
        lock_file.lock().map_err(|source| JobError::Io {
            path: lock_path.display().to_string(),
            source,
        })?;
        Ok((mem_guard, lock_file))
    }

    /// Create and persist a new job in [`JobPhase::Planned`].
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if persistence fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn plan(&self, spec: JobSpec) -> Result<JobRecord, JobError> {
        self.plan_with_id(JobId::generate(), spec)
    }

    /// Create or idempotently persist a planned job with an explicit [`JobId`].
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if validation or persistence fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn plan_with_id(&self, id: JobId, spec: JobSpec) -> Result<JobRecord, JobError> {
        spec.validate()?;
        let _locks = self.acquire_locks()?;
        match self.load(&id) {
            Ok(existing) => {
                if existing.spec == spec {
                    return Ok(existing);
                }
                return Err(JobError::InvalidSpec(format!(
                    "job {id} already exists with a different specification"
                )));
            }
            Err(JobError::NotFound(_)) => {}
            Err(other) => return Err(other),
        }
        let now = now_unix_secs();
        let record = JobRecord {
            id,
            phase: JobPhase::Planned,
            created_at_unix_secs: now,
            updated_at_unix_secs: now,
            preempt_count: 0,
            last_detail: None,
            progress: None,
            promoted_gguf_path: None,
            worker_pgid: None,
            worker_start_marker: None,
            owner_pid: None,
            owner_start_marker: None,
            claim_token: None,
            claim_previous_phase: None,
            cancel_requested: false,
            spec,
        };
        self.write_record_atomic(&record)?;
        Ok(record)
    }

    /// Read a job record by ID.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::NotFound`] if absent, or [`JobError`] on I/O or parse errors.
    pub fn load(&self, id: &JobId) -> Result<JobRecord, JobError> {
        let path = self.record_path(id);
        match fs::read_to_string(&path) {
            Ok(raw) => {
                let rec: JobRecord =
                    serde_json::from_str(&raw).map_err(|source| JobError::RecordJson {
                        path: path.display().to_string(),
                        source,
                    })?;
                if &rec.id != id {
                    return Err(JobError::MismatchedId {
                        path: path.display().to_string(),
                        expected: id.clone(),
                        found: rec.id,
                    });
                }
                Ok(rec)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                Err(JobError::NotFound(id.clone()))
            }
            Err(source) => Err(JobError::Io {
                path: path.display().to_string(),
                source,
            }),
        }
    }

    /// List all stored jobs sorted by `created_at_unix_secs` then `id`.
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if reading the directory or any job file fails.
    pub fn list(&self) -> Result<Vec<JobRecord>, JobError> {
        let mut records = Vec::new();
        for entry in fs::read_dir(&self.root).map_err(|source| JobError::Io {
            path: self.root.display().to_string(),
            source,
        })? {
            let entry = entry.map_err(|source| JobError::Io {
                path: self.root.display().to_string(),
                source,
            })?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            let expected_id = JobId::try_new(stem)?;
            let raw = fs::read_to_string(&path).map_err(|source| JobError::Io {
                path: path.display().to_string(),
                source,
            })?;
            let rec: JobRecord =
                serde_json::from_str(&raw).map_err(|source| JobError::RecordJson {
                    path: path.display().to_string(),
                    source,
                })?;
            if rec.id != expected_id {
                return Err(JobError::MismatchedId {
                    path: path.display().to_string(),
                    expected: expected_id,
                    found: rec.id,
                });
            }
            records.push(rec);
        }
        records.sort_by(|a, b| {
            a.created_at_unix_secs
                .cmp(&b.created_at_unix_secs)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(records)
    }

    /// Transition `id` to `next` phase with an optional detail note, persisting atomically.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::InvalidTransition`] if attempting to move out of a terminal state.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn transition(
        &self,
        id: &JobId,
        next: JobPhase,
        detail: Option<String>,
    ) -> Result<JobRecord, JobError> {
        self.transition_for_claim(id, None, next, detail)
    }

    /// Transition `id` to `next` conditionally on `claim_token` matching when provided.
    ///
    /// If `cancel_requested` was set by a cross-process CLI cancellation, non-terminal or `Failed`
    /// worker exit transitions coerce to [`JobPhase::Cancelled`] so operator intent wins.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::InvalidTransition`] if the record moved to a different claim or terminal state.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn transition_for_claim(
        &self,
        id: &JobId,
        claim_token: Option<&str>,
        next: JobPhase,
        detail: Option<String>,
    ) -> Result<JobRecord, JobError> {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        if let Some(expected_tok) = claim_token
            && record.claim_token.as_deref() != Some(expected_tok)
        {
            if record.phase.is_terminal() {
                return Ok(record);
            }
            return Err(JobError::InvalidTransition {
                id: id.clone(),
                from: record.phase,
                to: next,
            });
        }
        let (effective_next, effective_detail) =
            if record.cancel_requested && (next == JobPhase::Failed || !next.is_terminal()) {
                (JobPhase::Cancelled, Some("cancelled via CLI".to_string()))
            } else {
                (next, detail)
            };
        if record.phase.is_terminal() && record.phase != effective_next {
            return Err(JobError::InvalidTransition {
                id: id.clone(),
                from: record.phase,
                to: effective_next,
            });
        }
        if !effective_next.is_terminal() {
            record.spec.validate()?;
        }
        if effective_next == JobPhase::Preempted && record.phase != JobPhase::Preempted {
            record.preempt_count = record.preempt_count.saturating_add(1);
        }
        if !matches!(effective_next, JobPhase::RunningSft | JobPhase::RunningDpo) {
            record.worker_pgid = None;
            record.worker_start_marker = None;
        }
        if !effective_next.is_running() {
            record.owner_pid = None;
            record.owner_start_marker = None;
            record.claim_token = None;
            record.claim_previous_phase = None;
            record.cancel_requested = false;
        }
        record.phase = effective_next;
        record.updated_at_unix_secs = now_unix_secs();
        record.last_detail = effective_detail;
        self.write_record_atomic(&record)?;
        Ok(record)
    }

    /// Complete a job in [`JobPhase::Succeeded`] while recording its atomically promoted GGUF path.
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if `claim_token` was superseded, cancelled, or persistence fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn complete_with_promoted_gguf(
        &self,
        id: &JobId,
        claim_token: Option<&str>,
        promoted_gguf: PathBuf,
        detail: String,
    ) -> Result<JobRecord, JobError> {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        if let Some(expected_tok) = claim_token
            && record.claim_token.as_deref() != Some(expected_tok)
        {
            if record.phase == JobPhase::Succeeded
                && record.promoted_gguf_path.as_deref() == Some(promoted_gguf.as_path())
            {
                return Ok(record);
            }
            return Err(JobError::InvalidTransition {
                id: id.clone(),
                from: record.phase,
                to: JobPhase::Succeeded,
            });
        }
        if record.cancel_requested {
            if !record.phase.is_terminal() {
                record.worker_pgid = None;
                record.worker_start_marker = None;
                record.owner_pid = None;
                record.owner_start_marker = None;
                record.claim_token = None;
                record.claim_previous_phase = None;
                record.cancel_requested = false;
                record.phase = JobPhase::Cancelled;
                record.updated_at_unix_secs = now_unix_secs();
                record.last_detail = Some("cancelled before slot promotion".to_string());
                self.write_record_atomic(&record)?;
            }
            return Err(JobError::InvalidTransition {
                id: id.clone(),
                from: record.phase,
                to: JobPhase::Succeeded,
            });
        }
        if record.phase.is_terminal() && record.phase != JobPhase::Succeeded {
            return Err(JobError::InvalidTransition {
                id: id.clone(),
                from: record.phase,
                to: JobPhase::Succeeded,
            });
        }
        record.worker_pgid = None;
        record.worker_start_marker = None;
        record.owner_pid = None;
        record.owner_start_marker = None;
        record.claim_token = None;
        record.claim_previous_phase = None;
        record.cancel_requested = false;
        record.promoted_gguf_path = Some(promoted_gguf);
        record.phase = JobPhase::Succeeded;
        record.updated_at_unix_secs = now_unix_secs();
        record.last_detail = Some(detail);
        self.write_record_atomic(&record)?;
        Ok(record)
    }

    /// Execute `promote_fn` and persist [`JobPhase::Succeeded`] atomically under the [`JobStore`] lock
    /// so cross-process or IPC cancellation cannot interleave with `active.json` slot updates.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::InvalidTransition`] without invoking `promote_fn` if `claim_token` was
    /// revoked or `cancel_requested` was recorded first.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn commit_promotion_for_claim<F, E>(
        &self,
        id: &JobId,
        claim_token: &str,
        detail: String,
        promote_fn: F,
    ) -> Result<Result<JobRecord, E>, JobError>
    where
        F: FnOnce() -> Result<PathBuf, E>,
    {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        if record.cancel_requested {
            if !record.phase.is_terminal() {
                record.worker_pgid = None;
                record.worker_start_marker = None;
                record.owner_pid = None;
                record.owner_start_marker = None;
                record.claim_token = None;
                record.claim_previous_phase = None;
                record.cancel_requested = false;
                record.phase = JobPhase::Cancelled;
                record.updated_at_unix_secs = now_unix_secs();
                record.last_detail = Some("cancelled before slot promotion".to_string());
                self.write_record_atomic(&record)?;
            }
            return Err(JobError::InvalidTransition {
                id: id.clone(),
                from: record.phase,
                to: JobPhase::Succeeded,
            });
        }
        if record.claim_token.as_deref() != Some(claim_token)
            || record.phase != JobPhase::EvaluatingGate
        {
            return Err(JobError::InvalidTransition {
                id: id.clone(),
                from: record.phase,
                to: JobPhase::Succeeded,
            });
        }
        let promoted_gguf = match promote_fn() {
            Ok(path) => path,
            Err(err) => return Ok(Err(err)),
        };
        record.worker_pgid = None;
        record.worker_start_marker = None;
        record.owner_pid = None;
        record.owner_start_marker = None;
        record.claim_token = None;
        record.claim_previous_phase = None;
        record.cancel_requested = false;
        record.promoted_gguf_path = Some(promoted_gguf);
        record.phase = JobPhase::Succeeded;
        record.updated_at_unix_secs = now_unix_secs();
        record.last_detail = Some(detail);
        self.write_record_atomic(&record)?;
        Ok(Ok(record))
    }

    /// Reconcile an abandoned [`JobPhase::ExportingGguf`] or [`JobPhase::EvaluatingGate`] record to
    /// [`JobPhase::Succeeded`] after restart when `slot_dir/active.json` already proves that this job's
    /// candidate GGUF committed before the previous process exited.
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if loading or persisting fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn reconcile_promoted_for_abandoned_gate(
        &self,
        id: &JobId,
        promoted_gguf: PathBuf,
        detail: String,
    ) -> Result<Option<JobRecord>, JobError> {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        if !matches!(
            record.phase,
            JobPhase::ExportingGguf | JobPhase::EvaluatingGate
        ) || record.cancel_requested
        {
            return Ok(None);
        }
        record.worker_pgid = None;
        record.worker_start_marker = None;
        record.owner_pid = None;
        record.owner_start_marker = None;
        record.claim_token = None;
        record.claim_previous_phase = None;
        record.cancel_requested = false;
        record.promoted_gguf_path = Some(promoted_gguf);
        record.phase = JobPhase::Succeeded;
        record.updated_at_unix_secs = now_unix_secs();
        record.last_detail = Some(detail);
        self.write_record_atomic(&record)?;
        Ok(Some(record))
    }

    /// Finalize an abandoned running record whose cancellation was requested (`cancel_requested == true`)
    /// once both its recorded worker process group and owning supervisor process are dead.
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if loading or persisting fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn reconcile_abandoned_cancel_with_liveness<F>(
        &self,
        id: &JobId,
        detail: String,
        mut is_process_live: F,
    ) -> Result<Option<JobRecord>, JobError>
    where
        F: FnMut(Option<u32>, Option<&str>) -> bool,
    {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        if !record.phase.is_running()
            || !record.cancel_requested
            || is_process_live(record.worker_pgid, record.worker_start_marker.as_deref())
            || is_process_live(record.owner_pid, record.owner_start_marker.as_deref())
        {
            return Ok(None);
        }
        record.worker_pgid = None;
        record.worker_start_marker = None;
        record.owner_pid = None;
        record.owner_start_marker = None;
        record.claim_token = None;
        record.claim_previous_phase = None;
        record.cancel_requested = false;
        record.phase = JobPhase::Cancelled;
        record.updated_at_unix_secs = now_unix_secs();
        record.last_detail = Some(detail);
        self.write_record_atomic(&record)?;
        Ok(Some(record))
    }

    /// Exclusively claim a `Planned` or `Preempted` job across processes and persist `RunningSft`
    /// before launching its isolated worker. Returns `(updated_record, previous_phase)`.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::NotStartable`] if the job is already running or terminal.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn claim_for_run(
        &self,
        id: &JobId,
        detail: Option<String>,
    ) -> Result<(JobRecord, JobPhase), JobError> {
        self.claim_for_run_with_liveness(id, detail, |_, _| true)
    }

    /// Exclusively claim a startable job, or recover an abandoned `RunningSft` claim when
    /// `is_worker_live(worker_pgid, worker_start_marker)` reports no live worker process.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::NotStartable`] if an active worker still owns the job or it is terminal.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn claim_for_run_with_liveness<F>(
        &self,
        id: &JobId,
        detail: Option<String>,
        mut is_worker_live: F,
    ) -> Result<(JobRecord, JobPhase), JobError>
    where
        F: FnMut(Option<u32>, Option<&str>) -> bool,
    {
        let _locks = self.acquire_locks()?;
        let original = self.load(id)?;
        let prev = if matches!(original.phase, JobPhase::Planned | JobPhase::Preempted) {
            original.phase
        } else if original.phase.is_running()
            && !original.cancel_requested
            && !is_worker_live(
                original.worker_pgid,
                original.worker_start_marker.as_deref(),
            )
            && !is_worker_live(original.owner_pid, original.owner_start_marker.as_deref())
        {
            original.claim_previous_phase.unwrap_or(JobPhase::Planned)
        } else {
            return Err(JobError::NotStartable {
                id: id.clone(),
                phase: original.phase,
            });
        };
        original.spec.validate()?;
        let mut record = original.clone();
        record.phase = JobPhase::RunningSft;
        record.worker_pgid = None;
        record.worker_start_marker = None;
        record.owner_pid = None;
        record.owner_start_marker = None;
        record.claim_token = Some(Uuid::new_v4().to_string());
        record.claim_previous_phase = Some(prev);
        record.cancel_requested = false;
        record.progress = None;
        record.updated_at_unix_secs = now_unix_secs();
        record.last_detail = detail;
        if let Err(err) = self.write_record_atomic(&record) {
            if err.is_committed() {
                let _ = self.write_record_atomic(&original);
            }
            return Err(err);
        }
        Ok((record, prev))
    }

    /// Record the spawned worker process-group ID on an active `RunningSft` job.
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if loading or persisting fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn set_worker_pgid(&self, id: &JobId, pgid: Option<u32>) -> Result<JobRecord, JobError> {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        if matches!(record.phase, JobPhase::RunningSft | JobPhase::RunningDpo)
            && !record.cancel_requested
        {
            record.worker_pgid = pgid;
            record.updated_at_unix_secs = now_unix_secs();
            self.write_record_atomic(&record)?;
        }
        Ok(record)
    }

    /// Conditionally register a spawned worker `(pgid, start_marker)` only if `claim_token` is still
    /// authoritative and no cross-process cancellation has been requested.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::NotStartable`] if the claim was cancelled or superseded.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn register_worker_for_claim(
        &self,
        id: &JobId,
        claim_token: &str,
        pgid: Option<u32>,
        start_marker: Option<String>,
    ) -> Result<JobRecord, JobError> {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        if !matches!(
            record.phase,
            JobPhase::RunningSft | JobPhase::EvaluatingGate
        ) || record.cancel_requested
            || record.claim_token.as_deref() != Some(claim_token)
        {
            let effective_phase = if record.cancel_requested {
                JobPhase::Cancelled
            } else {
                record.phase
            };
            return Err(JobError::NotStartable {
                id: id.clone(),
                phase: effective_phase,
            });
        }
        record.worker_pgid = pgid;
        record.worker_start_marker = start_marker;
        record.updated_at_unix_secs = now_unix_secs();
        self.write_record_atomic(&record)?;
        Ok(record)
    }

    /// Conditionally register the owning supervisor process `(owner_pid, owner_start_marker)`
    /// across any active running/post-training phase while `claim_token` remains authoritative.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::NotStartable`] if the claim was cancelled, superseded, or left a running phase.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn register_owner_for_claim(
        &self,
        id: &JobId,
        claim_token: &str,
        owner_pid: Option<u32>,
        owner_start_marker: Option<String>,
    ) -> Result<JobRecord, JobError> {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        if !record.phase.is_running()
            || record.cancel_requested
            || record.claim_token.as_deref() != Some(claim_token)
        {
            let effective_phase = if record.cancel_requested {
                JobPhase::Cancelled
            } else {
                record.phase
            };
            return Err(JobError::NotStartable {
                id: id.clone(),
                phase: effective_phase,
            });
        }
        record.owner_pid = owner_pid;
        record.owner_start_marker = owner_start_marker;
        record.updated_at_unix_secs = now_unix_secs();
        self.write_record_atomic(&record)?;
        Ok(record)
    }

    /// Persist structured live substage progress for an active claim without overwriting terminal or
    /// cancelled state. Advances `RunningSft` to `RunningDpo` automatically when `progress.stage == "dpo"`.
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if loading or persisting fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn update_progress_for_claim(
        &self,
        id: &JobId,
        claim_token: &str,
        progress: JobProgress,
    ) -> Result<Option<JobRecord>, JobError> {
        self.update_progress_for_claim_in_phases(
            id,
            claim_token,
            &[
                JobPhase::RunningSft,
                JobPhase::RunningDpo,
                JobPhase::ExportingGguf,
                JobPhase::EvaluatingGate,
            ],
            progress,
        )
    }

    /// Persist structured live substage progress only when the job is currently in one of
    /// `allowed_phases` under `claim_token`, preventing late worker stdout progress from
    /// overwriting post-training (`ExportingGguf`/`EvaluatingGate`) progress.
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if loading or persisting fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn update_progress_for_claim_in_phases(
        &self,
        id: &JobId,
        claim_token: &str,
        allowed_phases: &[JobPhase],
        mut progress: JobProgress,
    ) -> Result<Option<JobRecord>, JobError> {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        if !record.phase.is_running()
            || !allowed_phases.contains(&record.phase)
            || record.cancel_requested
            || record.claim_token.as_deref() != Some(claim_token)
        {
            return Ok(None);
        }
        let now = now_unix_secs();
        if progress.updated_at_unix_secs == 0 {
            progress.updated_at_unix_secs = now;
        }
        if record.phase == JobPhase::RunningSft && progress.stage.eq_ignore_ascii_case("dpo") {
            record.phase = JobPhase::RunningDpo;
        }
        record.progress = Some(progress);
        record.updated_at_unix_secs = now;
        self.write_record_atomic(&record)?;
        Ok(Some(record))
    }

    /// Record an explicit post-completion slot promotion for a `Succeeded` or `RejectedByGate` job.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::InvalidTransition`] if the job is not in `Succeeded` or `RejectedByGate`,
    /// or [`JobError::Io`] if persisting fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn record_promoted_gguf(
        &self,
        id: &JobId,
        gguf_path: PathBuf,
        detail: impl Into<String>,
    ) -> Result<JobRecord, JobError> {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        if !matches!(record.phase, JobPhase::Succeeded | JobPhase::RejectedByGate) {
            return Err(JobError::InvalidTransition {
                id: id.clone(),
                from: record.phase,
                to: JobPhase::Succeeded,
            });
        }
        record.phase = JobPhase::Succeeded;
        record.promoted_gguf_path = Some(gguf_path);
        record.last_detail = Some(detail.into());
        record.updated_at_unix_secs = now_unix_secs();
        self.write_record_atomic(&record)?;
        Ok(record)
    }

    /// Record durable cross-process cancellation intent before signalling an active worker.
    ///
    /// If no worker PGID is registered yet (or the job is `Planned`/`Preempted`), transitions
    /// immediately to [`JobPhase::Cancelled`] and invalidates any in-flight `claim_token`.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::InvalidTransition`] if the job is already in another terminal phase.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn request_cancel(
        &self,
        id: &JobId,
        detail: Option<String>,
    ) -> Result<JobRecord, JobError> {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        if record.phase == JobPhase::Cancelled {
            return Ok(record);
        }
        if record.phase.is_terminal() {
            return Err(JobError::InvalidTransition {
                id: id.clone(),
                from: record.phase,
                to: JobPhase::Cancelled,
            });
        }
        record.updated_at_unix_secs = now_unix_secs();
        if !record.phase.is_running()
            || (record.worker_pgid.is_none() && record.owner_pid.is_none())
        {
            record.phase = JobPhase::Cancelled;
            record.worker_pgid = None;
            record.worker_start_marker = None;
            record.owner_pid = None;
            record.owner_start_marker = None;
            record.claim_token = None;
            record.claim_previous_phase = None;
            record.cancel_requested = false;
            record.last_detail = detail;
        } else {
            record.cancel_requested = true;
            if detail.is_some() {
                record.last_detail = detail;
            }
        }
        self.write_record_atomic(&record)?;
        Ok(record)
    }

    /// Roll back an unclaimed/failed spawn from `RunningSft` to `restore_phase` without bumping `preempt_count`.
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if loading or persisting fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn rollback_claim(
        &self,
        id: &JobId,
        restore_phase: JobPhase,
        detail: Option<String>,
    ) -> Result<JobRecord, JobError> {
        self.rollback_claim_for_token(id, None, restore_phase, detail)
    }

    /// Roll back a failed or aborted launch to `restore_phase` only if `claim_token` still owns it.
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if loading or persisting fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn rollback_claim_for_token(
        &self,
        id: &JobId,
        claim_token: Option<&str>,
        restore_phase: JobPhase,
        detail: Option<String>,
    ) -> Result<JobRecord, JobError> {
        let _locks = self.acquire_locks()?;
        let mut record = self.load(id)?;
        let token_matches =
            claim_token.is_none_or(|expected| record.claim_token.as_deref() == Some(expected));
        if !token_matches {
            return Ok(record);
        }
        if record.cancel_requested && !record.phase.is_terminal() {
            record.phase = JobPhase::Cancelled;
            record.worker_pgid = None;
            record.worker_start_marker = None;
            record.owner_pid = None;
            record.owner_start_marker = None;
            record.claim_token = None;
            record.claim_previous_phase = None;
            record.cancel_requested = false;
            record.updated_at_unix_secs = now_unix_secs();
            record.last_detail = Some("cancelled during worker launch".to_string());
            self.write_record_atomic(&record)?;
            return Ok(record);
        }
        if record.phase == JobPhase::RunningSft {
            record.phase = restore_phase;
            record.worker_pgid = None;
            record.worker_start_marker = None;
            record.owner_pid = None;
            record.owner_start_marker = None;
            record.claim_token = None;
            record.claim_previous_phase = None;
            record.updated_at_unix_secs = now_unix_secs();
            record.last_detail = detail;
            self.write_record_atomic(&record)?;
        }
        Ok(record)
    }

    /// Persist `record` atomically via temporary sibling file, `sync_all`, rename, and directory sync.
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if validation, serialization, sync, or rename fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal write mutex was poisoned by a panic in another thread.
    pub fn save_atomic(&self, record: &JobRecord) -> Result<(), JobError> {
        record.spec.validate()?;
        let _locks = self.acquire_locks()?;
        self.write_record_atomic(record)
    }

    fn write_record_atomic(&self, record: &JobRecord) -> Result<(), JobError> {
        let dest = self.record_path(&record.id);
        let tmp = self
            .root
            .join(format!(".{}.{}.tmp", record.id.as_str(), Uuid::new_v4()));
        let mut payload = serde_json::to_vec_pretty(record)?;
        payload.push(b'\n');

        #[cfg(unix)]
        let dir_handle = File::open(&self.root).map_err(|source| JobError::Io {
            path: self.root.display().to_string(),
            source,
        })?;

        let write_and_sync = || -> Result<(), std::io::Error> {
            let mut file = File::create(&tmp)?;
            file.write_all(&payload)?;
            file.sync_all()?;
            Ok(())
        };
        if let Err(source) = write_and_sync() {
            let _ = fs::remove_file(&tmp);
            return Err(JobError::Io {
                path: tmp.display().to_string(),
                source,
            });
        }

        fs::rename(&tmp, &dest).map_err(|source| {
            let _ = fs::remove_file(&tmp);
            JobError::Io {
                path: dest.display().to_string(),
                source,
            }
        })?;
        #[cfg(unix)]
        dir_handle
            .sync_all()
            .map_err(|source| JobError::SyncAfterCommit {
                path: self.root.display().to_string(),
                source,
            })?;
        Ok(())
    }
}

fn create_dir_all_and_sync(root: &Path) -> Result<(), JobError> {
    let mut missing = Vec::new();
    let mut cursor: Option<&Path> = Some(root);
    while let Some(p) = cursor {
        if p.as_os_str().is_empty() || p.exists() {
            break;
        }
        missing.push(p.to_path_buf());
        cursor = p.parent();
    }
    fs::create_dir_all(root).map_err(|source| JobError::Io {
        path: root.display().to_string(),
        source,
    })?;
    #[cfg(unix)]
    {
        let sync_dir = |dir_path: &Path| -> Result<(), JobError> {
            let dir = File::open(dir_path).map_err(|source| JobError::Io {
                path: dir_path.display().to_string(),
                source,
            })?;
            dir.sync_all().map_err(|source| JobError::Io {
                path: dir_path.display().to_string(),
                source,
            })
        };
        let parent_to_sync = missing
            .last()
            .and_then(|top| top.parent())
            .or_else(|| root.parent())
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        sync_dir(parent_to_sync)?;
        if missing.is_empty() {
            sync_dir(root)?;
        } else {
            for dir_path in missing.iter().rev() {
                sync_dir(dir_path)?;
            }
        }
    }
    Ok(())
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<JobId>();
    assert_send_sync::<JobStore>();
};
