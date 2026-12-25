//! Native Mesh-LLM v3 plugin (`model-trainer.v1`) wiring `local_inference_observation.v1`,
//! `plugin_status.v1`, config schema, and JSON-schema MCP/plugin operations.

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use distill_core::{
    DatasetFormat, DraftRecovery, IngestOptions, JobId, JobPhase, JobSpec, PrepareOptions,
    SecretPolicy, Split, TrainRecipe, VerificationMode, inspect_capture_file,
    normalize_consented_dataset, prepare_dataset, prepare_open_traffic_dataset, prune_capture_file,
};
use distill_export::{
    ExportBackend, build_export_plan, inspect_promoted_slot, promote_verified_if_go,
    rollback_promotion, verify_bundle_manifest,
};
use distill_verify::{
    EvalReport, GateThresholds, compute_win_loss_tie, evaluate_reports_go_no_go,
    grade_open_traffic_candidate, grade_verdict, infer_open_traffic_spec, validate_matched_cohort,
    validate_report_summary,
};
use mesh_llm_plugin::inference_observation::{InferenceObservationItem, inference_observation};
use mesh_llm_plugin::plugin_status::plugin_status;
use mesh_llm_plugin::{
    OperationRouter, PROTOCOL_VERSION, PluginContext, PluginError, PluginMetadata, PluginRuntime,
    PluginStartupPolicy, SimplePlugin, capability, config_boolean, config_integer, config_path,
    config_schema, config_setting, config_string, host_capabilities, json_schema_operation,
    operation, plugin_manifest, plugin_server_info_full, proto,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

use crate::cli::{DEFAULT_WORKER_PYTHON, DEFAULT_WORKER_SCRIPT, PluginArgs};
use crate::distill_flow::{
    DistillExecMode, DistillOptions, DistillRunMode, resolve_distill_source, run_distill_async,
};
use crate::eval_client::{GradeEndpointOptions, evaluate_endpoint, write_eval_report};
use crate::hw_probe::{probe_max_temp_celsius, run_preflight};
use crate::paths::default_promoted_slot_dir;
use crate::post_train::{PostTrainOptions, build_post_train_pipeline, promote_job_artifact};
use crate::supervisor::{PreemptPolicy, TrainerSupervisor};
use crate::worker_log::read_job_logs;

/// Crate version exposed in plugin server metadata.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Default plugin identifier registered with `mesh-llm`.
pub const DEFAULT_PLUGIN_NAME: &str = "mesh-distill";

struct ObservationTask {
    stop_tx: tokio::sync::watch::Sender<bool>,
    handles: Vec<JoinHandle<()>>,
}

impl Drop for ObservationTask {
    fn drop(&mut self) {
        let _ = self.stop_tx.send(true);
        for handle in self.handles.drain(..) {
            handle.abort();
        }
    }
}

/// Handle owning the background `local_inference_observation.v1` and `plugin_status.v1` tasks.
#[derive(Clone, Default)]
pub struct ObservationHandle(Arc<Mutex<Option<ObservationTask>>>);

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ObservationHandle>();
};

impl fmt::Debug for ObservationHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ObservationHandle").finish_non_exhaustive()
    }
}

impl ObservationHandle {
    /// Stop reading new observation items, wait for in-flight preemption and status withdrawal
    /// to finish, and clear all task handles.
    pub async fn shutdown(&self) {
        let task = self.0.lock().await.take();
        if let Some(mut obs) = task {
            let _ = obs.stop_tx.send(true);
            for mut handle in obs.handles.drain(..) {
                if tokio::time::timeout(Duration::from_secs(5), &mut handle)
                    .await
                    .is_err()
                {
                    handle.abort();
                }
            }
        }
    }

    /// Immediately abort and clear any active background observation/status tasks.
    pub async fn abort(&self) {
        let _ = self.0.lock().await.take();
    }

    async fn install(
        &self,
        stop_tx: tokio::sync::watch::Sender<bool>,
        handles: Vec<JoinHandle<()>>,
    ) {
        *self.0.lock().await = Some(ObservationTask { stop_tx, handles });
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct NegotiatedCaps {
    inference_observation: bool,
    plugin_status: bool,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
struct EmptyArgs {}

#[derive(Debug, Deserialize, JsonSchema)]
struct PrepareOpArgs {
    capture_paths: Vec<String>,
    #[serde(default)]
    tasks_path: Option<String>,
    out_dir: String,
    #[serde(default = "default_two")]
    min_drafts: usize,
    #[serde(default = "default_hundred")]
    min_score: u32,
    #[serde(default)]
    recover_verified_drafts: bool,
    #[serde(default)]
    open_traffic: bool,
    #[serde(default)]
    holdout_tasks_path: Option<String>,
    #[serde(default)]
    secret_policy: Option<String>,
    #[serde(default)]
    redact_emails: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct CaptureInspectOpArgs {
    path: String,
    #[serde(default)]
    check_emails: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct CapturePruneOpArgs {
    path: String,
    #[serde(default)]
    max_age_days: Option<u64>,
    #[serde(default)]
    drop_secrets: bool,
    #[serde(default)]
    check_emails: bool,
    #[serde(default)]
    dry_run: bool,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
struct SlotStatusOpArgs {
    #[serde(default)]
    slot_dir: Option<String>,
    #[serde(default)]
    no_verify_sha256: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct JobLogsOpArgs {
    job_id: String,
    #[serde(default = "default_log_lines")]
    lines: usize,
}

const fn default_log_lines() -> usize {
    100
}

const fn default_two() -> usize {
    2
}
const fn default_hundred() -> u32 {
    100
}

#[derive(Debug, Deserialize, JsonSchema)]
struct IngestDatasetOpArgs {
    input_paths: Vec<String>,
    out_dir: String,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    val_path: Option<String>,
    #[serde(default)]
    test_path: Option<String>,
    #[serde(default)]
    secret_policy: Option<String>,
    #[serde(default)]
    redact_emails: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct PromoteJobOpArgs {
    job_id: String,
    #[serde(default)]
    base_report_path: Option<String>,
    #[serde(default)]
    tuned_report_path: Option<String>,
    #[serde(default)]
    slot_dir: Option<String>,
    #[serde(default)]
    allow_unverified_digest: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct PlanJobOpArgs {
    base_model: String,
    #[serde(default)]
    base_model_revision: Option<String>,
    #[serde(default)]
    recipe: Option<String>,
    train_sft_path: String,
    #[serde(default)]
    val_sft_path: Option<String>,
    #[serde(default)]
    train_dpo_path: Option<String>,
    output_dir: String,
    #[serde(default = "default_seq_len")]
    max_seq_len: u32,
    #[serde(default = "default_lora_r")]
    lora_r: u32,
    #[serde(default = "default_lora_alpha")]
    lora_alpha: u32,
    #[serde(default)]
    checkpoint_interval_steps: Option<u32>,
    #[serde(default)]
    max_wall_secs: Option<u64>,
    #[serde(default)]
    license: Option<String>,
    #[serde(default)]
    export_gguf: bool,
    #[serde(default)]
    promote_base_report_path: Option<String>,
    #[serde(default)]
    promote_tuned_report_path: Option<String>,
    #[serde(default)]
    promote_eval_base_url: Option<String>,
    #[serde(default)]
    promote_auto_serve: bool,
    #[serde(default)]
    promote_eval_ctx_size: Option<u32>,
    #[serde(default)]
    promote_tasks_path: Option<String>,
    #[serde(default)]
    promote_slot_dir: Option<String>,
}

const fn default_seq_len() -> u32 {
    JobSpec::DEFAULT_MAX_SEQ_LEN
}
const fn default_lora_r() -> u32 {
    JobSpec::DEFAULT_LORA_R
}
const fn default_lora_alpha() -> u32 {
    JobSpec::DEFAULT_LORA_ALPHA
}

#[derive(Debug, Deserialize, JsonSchema)]
struct JobIdOpArgs {
    job_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct CompareOpArgs {
    base_report_path: String,
    tuned_report_path: String,
    #[serde(default)]
    min_slice_count: Option<std::num::NonZeroUsize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct ExportPlanOpArgs {
    base_model: String,
    adapter_dir: String,
    work_dir: String,
    #[serde(default = "default_quant_type")]
    quant_type: String,
}

fn default_quant_type() -> String {
    JobSpec::DEFAULT_QUANT_TYPE.to_string()
}

#[derive(Debug, Deserialize, JsonSchema)]
struct PromoteOpArgs {
    candidate_gguf: String,
    base_report_path: String,
    tuned_report_path: String,
    #[serde(default)]
    slot_dir: Option<String>,
    #[serde(default)]
    allow_unverified_digest: bool,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
struct RollbackOpArgs {
    #[serde(default)]
    slot_dir: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct VerifyBundleOpArgs {
    /// Bundle output directory or explicit `bundle-manifest.json` file path.
    path: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "JSON-schema op mirrors CLI distill flags"
)]
struct DistillOpArgs {
    capture_paths: Vec<String>,
    work_dir: String,
    #[serde(default)]
    tasks_path: Option<String>,
    #[serde(default)]
    open_traffic: bool,
    #[serde(default)]
    holdout_tasks_path: Option<String>,
    #[serde(default = "default_distill_base_model")]
    base_model: String,
    #[serde(default)]
    base_model_revision: Option<String>,
    #[serde(default)]
    recipe: Option<String>,
    #[serde(default = "default_distill_min_drafts")]
    min_drafts: usize,
    #[serde(default = "default_distill_min_score")]
    min_score: u32,
    #[serde(default)]
    no_grade_filter: bool,
    #[serde(default)]
    recover_verified_drafts: bool,
    #[serde(default = "default_distill_secret_policy")]
    secret_policy: String,
    #[serde(default)]
    redact_emails: bool,
    #[serde(default = "default_distill_min_examples")]
    min_examples: usize,
    #[serde(default = "default_seq_len")]
    max_seq_len: u32,
    #[serde(default = "default_lora_r")]
    lora_r: u32,
    #[serde(default = "default_lora_alpha")]
    lora_alpha: u32,
    #[serde(default)]
    checkpoint_interval_steps: Option<u32>,
    #[serde(default)]
    max_wall_secs: Option<u64>,
    #[serde(default)]
    license: Option<String>,
    #[serde(default)]
    export_gguf: bool,
    #[serde(default)]
    promote_base_report_path: Option<String>,
    #[serde(default)]
    promote_tuned_report_path: Option<String>,
    #[serde(default)]
    promote_eval_base_url: Option<String>,
    #[serde(default)]
    promote_auto_serve: bool,
    #[serde(default)]
    promote_eval_ctx_size: Option<u32>,
    #[serde(default)]
    promote_tasks_path: Option<String>,
    #[serde(default)]
    promote_slot_dir: Option<String>,
    #[serde(default)]
    dry_run: bool,
}

fn default_distill_base_model() -> String {
    "Qwen/Qwen3-4B".to_string()
}

const fn default_distill_min_examples() -> usize {
    10
}

const fn default_distill_min_drafts() -> usize {
    2
}

const fn default_distill_min_score() -> u32 {
    100
}

fn default_distill_secret_policy() -> String {
    "redact".to_string()
}

fn trim_non_blank(opt: Option<String>) -> Option<String> {
    opt.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

#[derive(Debug, Deserialize, JsonSchema)]
struct GradeOpArgs {
    base_url: String,
    model: String,
    tasks_path: String,
    out_path: String,
    #[serde(default)]
    model_gguf: Option<String>,
    #[serde(default = "default_grade_splits")]
    splits: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
    #[serde(default = "default_timeout_secs")]
    timeout_secs: u64,
}

fn default_grade_splits() -> String {
    "eval,control".to_string()
}
const fn default_max_tokens() -> u32 {
    1024
}
const fn default_timeout_secs() -> u64 {
    180
}

fn build_config_schema(plugin_name: &str) -> mesh_llm_plugin::PluginConfigSchemaBuilder {
    config_schema(plugin_name)
        .setting(
            config_setting("jobs_dir", config_path())
                .description(
                    "Directory storing durable atomic job state JSON records (defaults to $XDG_STATE_HOME/mesh-distill/jobs).",
                ),
        )
        .setting(
            config_setting("worker_python", config_string())
                .description(
                    "Python interpreter with peft/trl/bitsandbytes or mlx_lm (auto-detects managed setup-worker venv when default).",
                )
                .default_value(&json!(DEFAULT_WORKER_PYTHON)),
        )
        .setting(
            config_setting("worker_script", config_path())
                .description("Path to isolated GPU worker script (workers/cuda-qlora/worker.py or workers/mlx-lora/worker.py).")
                .default_value(&json!(DEFAULT_WORKER_SCRIPT)),
        )
        .setting(
            config_setting("preempt_on_inference", config_boolean())
                .description(
                    "Immediately reap active training workers when local host inference starts.",
                )
                .default_value(&json!(true)),
        )
        .setting(
            config_setting("auto_resume_idle_secs", config_integer())
                .description(
                    "Automatically resume Preempted training jobs once local inference stays idle for this many seconds (0 disables).",
                )
                .default_value(&json!(0)),
        )
        .setting(
            config_setting("max_temp_celsius", config_integer())
                .description(
                    "Optional GPU/SoC thermal ceiling in degrees Celsius (0 disables, or 40..=110) before deferring training admission.",
                )
                .default_value(&json!(0)),
        )
        .setting(
            config_setting("min_free_disk_gib", config_integer())
                .description(
                    "Optional minimum free disk headroom in GiB (0 disables, or 1..=10000) required on output_dir before admitting a job.",
                )
                .default_value(&json!(0)),
        )
        .setting(
            config_setting("max_power_mw", config_integer())
                .description(
                    "Optional maximum Jetson INA3221 board power in milliwatts (0 disables, or 1000..=1000000) before deferring training admission.",
                )
                .default_value(&json!(0)),
        )
        .setting(
            config_setting("max_wall_secs", config_integer())
                .description(
                    "Optional default per-job wall-time ceiling in seconds (0 disables, or 60..=604800) before clean checkpoint preemption.",
                )
                .default_value(&json!(0)),
        )
}

/// Build the Mesh-LLM v3 `PluginManifest` for `mesh-distill`.
#[must_use]
pub fn build_manifest(plugin_name: &str) -> proto::PluginManifest {
    let schema = build_config_schema(plugin_name);

    plugin_manifest()
        .item(capability("model-trainer.v1"))
        .item(capability("distiller:moa-v1"))
        .item(schema)
        .item(inference_observation().required(false))
        .item(plugin_status(1).required(false))
        .item(operation::<EmptyArgs>(
            "status",
            "Return mesh-distill supervisor status, active inference count, idle-GPU flag, and preemption counters.",
        ))
        .item(operation::<EmptyArgs>(
            "check",
            "Probe host RAM, swap, GPU/Jetson unified memory, INA3221 power rail, ML packages, and distillation toolchains.",
        ))
        .item(operation::<PrepareOpArgs>(
            "prepare",
            "Ingest #3298 MESH_MOA_CAPTURE_PATH JSONL logs into verified, secret-scrubbed, leak-free SFT and DPO datasets.",
        ))
        .item(operation::<IngestDatasetOpArgs>(
            "ingest_dataset",
            "Normalize explicit consented chat/tools/completions/text JSONL datasets into redacted train_sft.jsonl + split SHA-256 manifest.",
        ))
        .item(operation::<CaptureInspectOpArgs>(
            "capture_inspect",
            "Inspect turn counts, timestamps, and secret hits in a #3298 capture JSONL log.",
        ))
        .item(operation::<CapturePruneOpArgs>(
            "capture_prune",
            "Atomically prune old or secret-bearing turns from a #3298 capture JSONL log.",
        ))
        .item(operation::<PlanJobOpArgs>(
            "plan_job",
            "Create a durable restart-safe QLoRA SFT (+ optional #3298 DPO and post-train export/gate) job record.",
        ))
        .item(operation::<JobIdOpArgs>(
            "job_status",
            "Return a single durable distillation job record by job_id.",
        ))
        .item(operation::<EmptyArgs>(
            "list_jobs",
            "List all durable distillation jobs sorted by creation time with job_id tie-breaker.",
        ))
        .item(operation::<JobIdOpArgs>(
            "run_job",
            "Admit and launch an isolated GPU trainer subprocess if no local host inference is active.",
        ))
        .item(operation::<JobIdOpArgs>(
            "cancel_job",
            "Immediately reap any running GPU worker process group for job_id and mark it Cancelled.",
        ))
        .item(operation::<JobLogsOpArgs>(
            "job_logs",
            "Return bounded trailing lines of worker-<job_id>.log and eval-server-<job_id>.log for job_id.",
        ))
        .item(operation::<PromoteJobOpArgs>(
            "promote_job",
            "Promote a completed job's exported GGUF into the active slot after #2575 Go/No-Go verification and update bundle-manifest.json.",
        ))
        .item(operation::<CompareOpArgs>(
            "compare",
            "Evaluate Base vs. Tuned reports against pre-registered #2575 Go/No-Go gates.",
        ))
        .item(operation::<GradeOpArgs>(
            "grade",
            "Evaluate a live OpenAI-compatible inference endpoint on eval,control benchmark splits.",
        ))
        .item(operation::<ExportPlanOpArgs>(
            "export_plan",
            "Construct a deterministic SafeTensors -> BF16 GGUF -> quantized GGUF export plan.",
        ))
        .item(operation::<PromoteOpArgs>(
            "promote",
            "Atomically promote a candidate GGUF into slot_dir/active.json iff Base vs. Tuned passes #2575 Go/No-Go gates.",
        ))
        .item(operation::<RollbackOpArgs>(
            "rollback",
            "Atomically roll back slot_dir/active.json to the previous verified promoted GGUF.",
        ))
        .item(operation::<SlotStatusOpArgs>(
            "slot_status",
            "Inspect active promoted GGUF metadata, SHA-256 verification, and rollback availability.",
        ))
        .item(operation::<VerifyBundleOpArgs>(
            "verify_bundle",
            "Cryptographically verify a #1923 bundle-manifest.json against adapter, fused SafeTensors, tokenizer, and GGUF artifacts.",
        ))
        .item(operation::<DistillOpArgs>(
            "distill",
            "Run one-shot #2575/#1923 distillation (prepare -> min_examples yield gate -> plan -> start preemptible job, or side-effect-free dry_run).",
        ))
        .build()
}

async fn wait_for_latched_stop(stop_rx: &mut tokio::sync::watch::Receiver<bool>) {
    if *stop_rx.borrow() {
        return;
    }
    while stop_rx.changed().await.is_ok() {
        if *stop_rx.borrow() {
            return;
        }
    }
}

fn spawn_observation_preemptor(
    mut context: PluginContext<'static>,
    supervisor: TrainerSupervisor,
    mut stop_rx: tokio::sync::watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        if *stop_rx.borrow() {
            return;
        }
        let mut feed = match context.subscribe_inference_observation().await {
            Ok(feed) => {
                supervisor.apply_observation_snapshot(feed.snapshot()).await;
                feed
            }
            Err(err) => {
                tracing::info!("local inference observation not granted: {err}");
                supervisor
                    .mark_observation_unavailable(format!("not_granted: {err}"))
                    .await;
                return;
            }
        };

        loop {
            if *stop_rx.borrow() {
                return;
            }
            let item = tokio::select! {
                biased;
                () = wait_for_latched_stop(&mut stop_rx) => return,
                next_item = feed.next() => next_item,
            };
            match item {
                Some(InferenceObservationItem::Batch(batch)) => {
                    supervisor.apply_observation_batch(batch).await;
                }
                Some(InferenceObservationItem::Overflowed) => {
                    supervisor
                        .mark_observation_unavailable("overflowed; resubscribing")
                        .await;
                    match resubscribe_observation(&mut context, &supervisor, &mut stop_rx).await {
                        Some(next) => feed = next,
                        None => return,
                    }
                }
                None => {
                    supervisor.mark_observation_unavailable("closed").await;
                    return;
                }
            }
        }
    })
}

async fn resubscribe_observation(
    context: &mut PluginContext<'static>,
    supervisor: &TrainerSupervisor,
    stop_rx: &mut tokio::sync::watch::Receiver<bool>,
) -> Option<mesh_llm_plugin::inference_observation::InferenceObservationFeed> {
    if *stop_rx.borrow() {
        return None;
    }
    match context.subscribe_inference_observation().await {
        Ok(next) => {
            supervisor.apply_observation_snapshot(next.snapshot()).await;
            return Some(next);
        }
        Err(err) => {
            supervisor
                .mark_observation_unavailable(format!("closed: {err}"))
                .await;
        }
    }
    loop {
        if *stop_rx.borrow() {
            return None;
        }
        tokio::select! {
            biased;
            () = wait_for_latched_stop(stop_rx) => return None,
            () = tokio::time::sleep(Duration::from_millis(500)) => {}
        }
        if *stop_rx.borrow() {
            return None;
        }
        if let Ok(next) = context.subscribe_inference_observation().await {
            supervisor.apply_observation_snapshot(next.snapshot()).await;
            return Some(next);
        }
    }
}

const STATUS_FRESH_FOR: Duration = Duration::from_secs(60);
const STATUS_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(30);
const STATUS_MIN_PUBLISH_GAP: Duration = Duration::from_millis(1_200);
const TEMP_PROBE_TTL: Duration = Duration::from_secs(15);

fn collect_status_telemetry(
    supervisor: &TrainerSupervisor,
    probe_temp: bool,
) -> (Value, Option<Value>, Option<u32>) {
    let mut counts = json!({
        "planned": 0_usize,
        "running": 0_usize,
        "preempted": 0_usize,
        "succeeded": 0_usize,
        "rejected": 0_usize,
        "failed": 0_usize,
        "cancelled": 0_usize,
    });
    if let Ok(store) = supervisor.open_store()
        && let Ok(jobs) = store.list()
    {
        let (
            mut planned,
            mut running,
            mut preempted,
            mut succeeded,
            mut rejected,
            mut failed,
            mut cancelled,
        ) = (
            0_usize, 0_usize, 0_usize, 0_usize, 0_usize, 0_usize, 0_usize,
        );
        for j in jobs {
            match j.phase {
                JobPhase::Planned => planned += 1,
                JobPhase::RunningSft
                | JobPhase::RunningDpo
                | JobPhase::ExportingGguf
                | JobPhase::EvaluatingGate => running += 1,
                JobPhase::Preempted => preempted += 1,
                JobPhase::Succeeded => succeeded += 1,
                JobPhase::RejectedByGate => rejected += 1,
                JobPhase::Failed => failed += 1,
                JobPhase::Cancelled => cancelled += 1,
            }
        }
        counts = json!({
            "planned": planned,
            "running": running,
            "preempted": preempted,
            "succeeded": succeeded,
            "rejected": rejected,
            "failed": failed,
            "cancelled": cancelled,
        });
    }
    let slot_summary = inspect_promoted_slot(default_promoted_slot_dir(), false)
        .ok()
        .filter(|s| s.has_active)
        .map(|s| {
            json!({
                "active_gguf": s.active_gguf,
                "active_sha256": s.active_sha256,
                "active_file_exists": s.active_file_exists,
                "rollback_available": s.rollback_available,
            })
        });
    let temp_c = probe_temp.then(probe_max_temp_celsius).flatten();
    (counts, slot_summary, temp_c)
}

fn spawn_status_publisher(
    mut context: PluginContext<'static>,
    supervisor: TrainerSupervisor,
    mut stop_rx: tokio::sync::watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let notify = supervisor.status_notifier();
        let mut last_publish: Option<Instant> = None;
        let mut cached_temp: Option<(Instant, Option<u32>)> = None;
        loop {
            if *stop_rx.borrow() {
                let _ = context.withdraw_status().await;
                return;
            }
            if let Some(prev) = last_publish {
                let wait = STATUS_MIN_PUBLISH_GAP.saturating_sub(prev.elapsed());
                if !wait.is_zero() {
                    tokio::select! {
                        biased;
                        () = wait_for_latched_stop(&mut stop_rx) => {
                            let _ = context.withdraw_status().await;
                            return;
                        }
                        () = tokio::time::sleep(wait) => {}
                    }
                }
            }
            // Register the waiter before reading/publishing so transitions arriving mid-publish
            // wake the next select immediately instead of waiting for the heartbeat interval.
            let notified = notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let st = supervisor.status().await;
            let should_probe_temp =
                cached_temp.is_none_or(|(at, _)| at.elapsed() >= TEMP_PROBE_TTL);
            let sup_for_snap = supervisor.clone();
            let telemetry_fut = tokio::task::spawn_blocking(move || {
                collect_status_telemetry(&sup_for_snap, should_probe_temp)
            });
            let (job_counts, promoted_slot, probed_temp) = tokio::select! {
                biased;
                () = wait_for_latched_stop(&mut stop_rx) => {
                    let _ = context.withdraw_status().await;
                    return;
                }
                res = telemetry_fut => res.unwrap_or_else(|_| (json!({}), None, None)),
            };
            let board_temp_celsius = if should_probe_temp {
                cached_temp = Some((Instant::now(), probed_temp));
                probed_temp
            } else {
                cached_temp.and_then(|(_, t)| t)
            };
            let payload = json!({
                "version": VERSION,
                "observation_state": st.observation_state,
                "idle_gpu": st.idle_gpu,
                "active_inference_count": st.active_inference_count,
                "active_job_id": st.active_job_id,
                "active_job_phase": st.active_job_phase,
                "active_job_progress": st.active_job_progress,
                "active_worker_pid": st.active_worker_pid,
                "preemptions_total": st.preemptions_total,
                "auto_resume_idle_secs": st.auto_resume_idle_secs,
                "max_temp_celsius": st.max_temp_celsius,
                "min_free_disk_gib": st.min_free_disk_gib,
                "max_power_mw": st.max_power_mw,
                "max_wall_secs": st.max_wall_secs,
                "board_temp_celsius": board_temp_celsius,
                "job_counts": job_counts,
                "promoted_slot": promoted_slot,
            });
            if let Err(err) = context.publish_status(&payload, STATUS_FRESH_FOR).await {
                tracing::debug!("plugin_status.v1 publish skipped: {err}");
            }
            last_publish = Some(Instant::now());

            tokio::select! {
                biased;
                () = wait_for_latched_stop(&mut stop_rx) => {
                    let _ = context.withdraw_status().await;
                    return;
                }
                () = &mut notified => {}
                () = tokio::time::sleep(STATUS_HEARTBEAT_INTERVAL) => {}
            }
        }
    })
}

fn register_status_and_check_ops(
    router: &mut OperationRouter,
    plugin_name: &str,
    supervisor: &TrainerSupervisor,
    caps: &Arc<Mutex<NegotiatedCaps>>,
    mesh_llm_bin: String,
) {
    let sup = supervisor.clone();
    let plugin_name = plugin_name.to_string();
    let caps = caps.clone();
    router.add_json_default::<EmptyArgs, Value, _>(
        json_schema_operation::<EmptyArgs>(
            "status",
            "Return mesh-distill supervisor status, active inference count, idle-GPU flag, and preemption counters.",
        ),
        move |_args, _ctx| {
            let sup = sup.clone();
            let plugin_name = plugin_name.clone();
            let caps = caps.clone();
            Box::pin(async move {
                let st = sup.status().await;
                let jobs_dir = sup.jobs_dir().display().to_string();
                let negotiated = caps.lock().await.clone();
                Ok(json!({
                    "plugin_name": plugin_name,
                    "version": VERSION,
                    "jobs_dir": jobs_dir,
                    "supervisor": st,
                    "negotiated_capabilities": negotiated,
                }))
            })
        },
    );

    let check_sup = supervisor.clone();
    router.add_json_default::<EmptyArgs, Value, _>(
        json_schema_operation::<EmptyArgs>(
            "check",
            "Probe host RAM, swap, GPU/Jetson unified memory, INA3221 power rail, and distillation toolchains.",
        ),
        move |_args, _ctx| {
            let mesh_bin = mesh_llm_bin.clone();
            let py_bin = check_sup.worker_python().display().to_string();
            Box::pin(async move {
                let report = tokio::task::spawn_blocking(move || run_preflight(&mesh_bin, &py_bin))
                    .await
                    .map_err(|e| PluginError::internal(format!("preflight join failed: {e}")))?;
                serde_json::to_value(report).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );
}

fn register_prepare_op(router: &mut OperationRouter) {
    router.add_json::<PrepareOpArgs, Value, _>(
        json_schema_operation::<PrepareOpArgs>(
            "prepare",
            "Ingest #3298 MESH_MOA_CAPTURE_PATH JSONL logs into verified, leak-free SFT and DPO datasets.",
        ),
        move |args, _ctx| {
            Box::pin(async move {
                if args.min_score > 100 {
                    return Err(PluginError::invalid_params(format!(
                        "min_score must be in 0..=100 (got {})",
                        args.min_score
                    )));
                }
                let tasks_path = args
                    .tasks_path
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from);
                let holdout_path = match args.holdout_tasks_path.as_deref() {
                    Some(raw) if raw.trim().is_empty() => {
                        return Err(PluginError::invalid_params(
                            "holdout_tasks_path cannot be empty",
                        ));
                    }
                    Some(raw) => Some(PathBuf::from(raw)),
                    None => None,
                };
                if args.open_traffic {
                    if tasks_path.is_some() {
                        return Err(PluginError::invalid_params(
                            "tasks_path cannot be combined with open_traffic=true; pass holdout_tasks_path to block held-out evaluation prompts",
                        ));
                    }
                } else {
                    if holdout_path.is_some() {
                        return Err(PluginError::invalid_params(
                            "holdout_tasks_path requires open_traffic=true",
                        ));
                    }
                    if tasks_path.is_none() {
                        return Err(PluginError::invalid_params(
                            "tasks_path is required when open_traffic is false",
                        ));
                    }
                }

                let secret_policy = match args.secret_policy.as_deref() {
                    Some(raw) => SecretPolicy::from_str(raw).map_err(PluginError::invalid_params)?,
                    None => SecretPolicy::Redact,
                };
                let manifest = tokio::task::spawn_blocking(move || {
                    let opts = PrepareOptions {
                        min_drafts: args.min_drafts,
                        verification: VerificationMode::RequireScore {
                            min_score: args.min_score,
                        },
                        draft_recovery: if args.recover_verified_drafts {
                            DraftRecovery::RecoverVerified
                        } else {
                            DraftRecovery::Disabled
                        },
                        secret_policy,
                        redact_emails: args.redact_emails,
                    };
                    if args.open_traffic {
                        prepare_open_traffic_dataset(
                            &args.capture_paths,
                            holdout_path.as_deref(),
                            args.out_dir,
                            &opts,
                            |rec, raw| {
                                let spec = infer_open_traffic_spec(rec);
                                grade_open_traffic_candidate(&spec, raw)
                            },
                        )
                    } else {
                        let resolved_tasks =
                            tasks_path.expect("validated non-empty tasks_path above");
                        prepare_dataset(
                            &args.capture_paths,
                            resolved_tasks,
                            args.out_dir,
                            &opts,
                            grade_verdict,
                        )
                    }
                })
                .await
                .map_err(|e| PluginError::internal(format!("prepare join error: {e}")))?
                .map_err(|e| PluginError::invalid_params(e.to_string()))?;

                serde_json::to_value(manifest).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );
}

fn register_compare_op(router: &mut OperationRouter) {
    router.add_json::<CompareOpArgs, Value, _>(
        json_schema_operation::<CompareOpArgs>(
            "compare",
            "Evaluate Base vs. Tuned reports against pre-registered #2575 Go/No-Go gates.",
        ),
        move |args, _ctx| {
            Box::pin(async move {
                let base_raw = tokio::fs::read_to_string(&args.base_report_path)
                    .await
                    .map_err(|e| PluginError::invalid_params(format!("read base: {e}")))?;
                let tuned_raw = tokio::fs::read_to_string(&args.tuned_report_path)
                    .await
                    .map_err(|e| PluginError::invalid_params(format!("read tuned: {e}")))?;
                let base: EvalReport = serde_json::from_str(&base_raw)
                    .map_err(|e| PluginError::invalid_params(format!("parse base: {e}")))?;
                let tuned: EvalReport = serde_json::from_str(&tuned_raw)
                    .map_err(|e| PluginError::invalid_params(format!("parse tuned: {e}")))?;
                validate_report_summary(&base).map_err(|reason| {
                    PluginError::invalid_params(format!("invalid base report summary: {reason}"))
                })?;
                validate_report_summary(&tuned).map_err(|reason| {
                    PluginError::invalid_params(format!("invalid tuned report summary: {reason}"))
                })?;
                validate_matched_cohort(&base, &tuned).map_err(|reason| {
                    PluginError::invalid_params(format!("cohort mismatch: {reason}"))
                })?;
                let mut thresholds = GateThresholds::default();
                if let Some(n) = args.min_slice_count {
                    thresholds.min_slice_count = n.get();
                }
                let verdict = evaluate_reports_go_no_go(&base, &tuned, thresholds);
                let wlt = compute_win_loss_tie(&base, &tuned, "eval");
                Ok(json!({
                    "verdict": verdict,
                    "eval_win_loss_tie": wlt,
                }))
            })
        },
    );
}

fn register_job_ops(router: &mut OperationRouter, supervisor: TrainerSupervisor) {
    register_plan_job_op(router, supervisor.clone());
    register_query_job_ops(router, supervisor.clone());
    register_run_and_cancel_job_ops(router, supervisor);
}

fn register_plan_job_op(router: &mut OperationRouter, supervisor: TrainerSupervisor) {
    {
        let sup = supervisor;
        router.add_json::<PlanJobOpArgs, Value, _>(
            json_schema_operation::<PlanJobOpArgs>(
                "plan_job",
                "Create a durable restart-safe QLoRA SFT (+ optional #3298 DPO) job record.",
            ),
            move |args, _ctx| {
                let sup = sup.clone();
                Box::pin(async move {
                    let non_blank = |s: Option<String>| -> Option<String> {
                        s.map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
                    };
                    let mut spec = JobSpec::new(
                        args.base_model,
                        PathBuf::from(args.train_sft_path.trim()),
                        PathBuf::from(args.output_dir.trim()),
                    );
                    spec.base_model_revision = non_blank(args.base_model_revision);
                    spec.recipe = match non_blank(args.recipe).as_deref() {
                        Some(raw) => {
                            Some(TrainRecipe::from_str(raw).map_err(PluginError::invalid_params)?)
                        }
                        None => None,
                    };
                    spec.val_sft_path = non_blank(args.val_sft_path).map(PathBuf::from);
                    spec.train_dpo_path = non_blank(args.train_dpo_path).map(PathBuf::from);
                    spec.max_seq_len = args.max_seq_len;
                    spec.lora_r = args.lora_r;
                    spec.lora_alpha = args.lora_alpha;
                    spec.checkpoint_interval_steps = args.checkpoint_interval_steps;
                    spec.max_wall_secs = args.max_wall_secs;
                    spec.license = non_blank(args.license);
                    spec.post_train = build_post_train_pipeline(PostTrainOptions {
                        export_gguf: args.export_gguf,
                        skippy_quantize_bin: None,
                        promote_base_report: non_blank(args.promote_base_report_path)
                            .map(PathBuf::from),
                        promote_tuned_report: non_blank(args.promote_tuned_report_path)
                            .map(PathBuf::from),
                        promote_eval_url: non_blank(args.promote_eval_base_url),
                        promote_auto_serve: args.promote_auto_serve,
                        promote_eval_ctx_size: args.promote_eval_ctx_size,
                        promote_mesh_llm_bin: None,
                        promote_tasks: non_blank(args.promote_tasks_path).map(PathBuf::from),
                        promote_slot_dir: non_blank(args.promote_slot_dir).map(PathBuf::from),
                    })
                    .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                    let rec = tokio::task::spawn_blocking(move || sup.open_store()?.plan(spec))
                        .await
                        .map_err(|e| PluginError::internal(format!("plan_job join failed: {e}")))?
                        .map_err(|e| match e {
                            distill_core::JobError::InvalidSpec(msg) => {
                                PluginError::invalid_params(msg)
                            }
                            other => PluginError::internal(other.to_string()),
                        })?;
                    serde_json::to_value(rec).map_err(|e| PluginError::internal(e.to_string()))
                })
            },
        );
    }
}

fn register_query_job_ops(router: &mut OperationRouter, supervisor: TrainerSupervisor) {
    {
        let sup = supervisor.clone();
        router.add_json::<JobIdOpArgs, Value, _>(
            json_schema_operation::<JobIdOpArgs>(
                "job_status",
                "Return a single durable distillation job record by job_id.",
            ),
            move |args, _ctx| {
                let sup = sup.clone();
                Box::pin(async move {
                    let id = JobId::try_new(args.job_id)
                        .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                    let rec = tokio::task::spawn_blocking(move || sup.open_store()?.load(&id))
                        .await
                        .map_err(|e| PluginError::internal(format!("job_status join failed: {e}")))?
                        .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                    serde_json::to_value(rec).map_err(|e| PluginError::internal(e.to_string()))
                })
            },
        );
    }

    {
        let sup = supervisor;
        router.add_json_default::<EmptyArgs, Value, _>(
            json_schema_operation::<EmptyArgs>(
                "list_jobs",
                "List all durable distillation jobs sorted by creation time with job_id tie-breaker.",
            ),
            move |_args, _ctx| {
                let sup = sup.clone();
                Box::pin(async move {
                    let jobs = tokio::task::spawn_blocking(move || sup.open_store()?.list())
                        .await
                        .map_err(|e| PluginError::internal(format!("list_jobs join failed: {e}")))?
                        .map_err(|e| PluginError::internal(e.to_string()))?;
                    Ok(json!({ "jobs": jobs }))
                })
            },
        );
    }
}

fn register_run_and_cancel_job_ops(router: &mut OperationRouter, supervisor: TrainerSupervisor) {
    {
        let sup = supervisor.clone();
        router.add_json::<JobIdOpArgs, Value, _>(
            json_schema_operation::<JobIdOpArgs>(
                "run_job",
                "Admit and launch an isolated GPU trainer subprocess if no local host inference is active.",
            ),
            move |args, _ctx| {
                let sup = sup.clone();
                Box::pin(async move {
                    let id = JobId::try_new(args.job_id)
                        .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                    let rec = sup
                        .start_job(&id)
                        .await
                        .map_err(|e| PluginError::invalid_params(format!("{e:#}")))?;
                    serde_json::to_value(rec).map_err(|e| PluginError::internal(e.to_string()))
                })
            },
        );
    }

    router.add_json::<JobIdOpArgs, Value, _>(
        json_schema_operation::<JobIdOpArgs>(
            "cancel_job",
            "Immediately reap any running GPU worker process group for job_id and mark it Cancelled.",
        ),
        move |args, _ctx| {
            let sup = supervisor.clone();
            Box::pin(async move {
                let id = JobId::try_new(args.job_id)
                    .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                let rec = sup
                    .cancel(&id)
                    .await
                    .map_err(|e| PluginError::invalid_params(format!("{e:#}")))?;
                serde_json::to_value(rec).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );
}

fn register_job_logs_op(router: &mut OperationRouter, supervisor: TrainerSupervisor) {
    let logs_sup = supervisor.clone();
    router.add_json::<JobLogsOpArgs, Value, _>(
        json_schema_operation::<JobLogsOpArgs>(
            "job_logs",
            "Return bounded trailing lines of worker-<job_id>.log and eval-server-<job_id>.log for job_id.",
        ),
        move |args, _ctx| {
            let sup = logs_sup.clone();
            Box::pin(async move {
                let id = JobId::try_new(args.job_id)
                    .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                let lines = args.lines;
                let snapshot = tokio::task::spawn_blocking(move || {
                    let rec = sup.open_store()?.load(&id)?;
                    Ok::<_, distill_core::JobError>(read_job_logs(&rec.spec.output_dir, &id, lines))
                })
                .await
                .map_err(|e| PluginError::internal(format!("job_logs join failed: {e}")))?
                .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                serde_json::to_value(snapshot).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );

    router.add_json::<PromoteJobOpArgs, Value, _>(
        json_schema_operation::<PromoteJobOpArgs>(
            "promote_job",
            "Promote a completed job's exported GGUF into the active slot after #2575 Go/No-Go verification and update bundle-manifest.json.",
        ),
        move |args, _ctx| {
            let sup = supervisor.clone();
            Box::pin(async move {
                let id = JobId::try_new(args.job_id)
                    .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
                    let store = sup.open_store().map_err(|e| e.to_string())?;
                    let base = args
                        .base_report_path
                        .filter(|s| !s.trim().is_empty())
                        .map(PathBuf::from);
                    let tuned = args
                        .tuned_report_path
                        .filter(|s| !s.trim().is_empty())
                        .map(PathBuf::from);
                    let slot_dir = args
                        .slot_dir
                        .filter(|s| !s.trim().is_empty())
                        .map(PathBuf::from);
                    let (slot, verdict, bundle) = promote_job_artifact(
                        &store,
                        &id,
                        base.as_deref(),
                        tuned.as_deref(),
                        slot_dir.as_deref(),
                        args.allow_unverified_digest,
                    )?;
                    Ok(json!({ "slot": slot, "verdict": verdict, "bundle": bundle }))
                })
                .await
                .map_err(|e| PluginError::internal(format!("promote_job join failed: {e}")))?
                .map_err(PluginError::invalid_params)?;
                Ok(res)
            })
        },
    );

    register_ingest_dataset_op(router);
}

fn register_ingest_dataset_op(router: &mut OperationRouter) {
    router.add_json::<IngestDatasetOpArgs, Value, _>(
        json_schema_operation::<IngestDatasetOpArgs>(
            "ingest_dataset",
            "Normalize explicit consented chat/tools/completions/text JSONL datasets into redacted train_sft.jsonl + split SHA-256 manifest.",
        ),
        move |args, _ctx| {
            Box::pin(async move {
                let format = match args.format.as_deref() {
                    Some(raw) => DatasetFormat::from_str(raw).map_err(PluginError::invalid_params)?,
                    None => DatasetFormat::Auto,
                };
                let secret_policy = match args.secret_policy.as_deref() {
                    Some(raw) => SecretPolicy::from_str(raw).map_err(PluginError::invalid_params)?,
                    None => SecretPolicy::Redact,
                };
                let out_dir = args.out_dir.trim().to_string();
                if out_dir.is_empty() {
                    return Err(PluginError::invalid_params("out_dir cannot be empty"));
                }
                if args.input_paths.is_empty()
                    || args.input_paths.iter().any(|p| p.trim().is_empty())
                {
                    return Err(PluginError::invalid_params(
                        "input_paths must be non-empty and contain no blank entries",
                    ));
                }
                let val_path = args
                    .val_path
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from);
                let test_path = args
                    .test_path
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from);
                let manifest = tokio::task::spawn_blocking(move || {
                    normalize_consented_dataset(
                        &args.input_paths,
                        out_dir,
                        &IngestOptions {
                            format,
                            secret_policy,
                            redact_emails: args.redact_emails,
                            val_path,
                            test_path,
                        },
                    )
                })
                .await
                .map_err(|e| PluginError::internal(format!("ingest_dataset join failed: {e}")))?
                .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                serde_json::to_value(manifest).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );
}

fn register_export_and_eval_ops(router: &mut OperationRouter) {
    register_export_and_grade_ops(router);
    register_promote_and_rollback_ops(router);
    register_capture_and_slot_ops(router);
}

fn register_export_and_grade_ops(router: &mut OperationRouter) {
    router.add_json::<ExportPlanOpArgs, Value, _>(
        json_schema_operation::<ExportPlanOpArgs>(
            "export_plan",
            "Construct a deterministic SafeTensors -> BF16 GGUF -> quantized GGUF export plan.",
        ),
        move |args, _ctx| {
            Box::pin(async move {
                let plan = build_export_plan(
                    &args.base_model,
                    None,
                    &PathBuf::from(args.adapter_dir),
                    &PathBuf::from(args.work_dir),
                    &args.quant_type,
                    None,
                    &ExportBackend::SkippyQuantize {
                        bin: PathBuf::from("skippy-quantize"),
                    },
                );
                serde_json::to_value(plan).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );

    router.add_json::<GradeOpArgs, Value, _>(
        json_schema_operation::<GradeOpArgs>(
            "grade",
            "Evaluate a live OpenAI-compatible inference endpoint on eval,control benchmark splits.",
        ),
        move |args, _ctx| {
            Box::pin(async move {
                if args.timeout_secs == 0 {
                    return Err(PluginError::invalid_params("timeout_secs must be >= 1"));
                }
                let parsed_splits: Vec<Split> = args
                    .splits
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(Split::from_str)
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                if parsed_splits.is_empty() {
                    return Err(PluginError::invalid_params(
                        "splits must name at least one split",
                    ));
                }
                let summary = tokio::task::spawn_blocking(move || -> Result<Value, String> {
                    let model_gguf = args.model_gguf.map(PathBuf::from);
                    let tasks_path = PathBuf::from(args.tasks_path);
                    let report = evaluate_endpoint(&GradeEndpointOptions {
                        base_url: &args.base_url,
                        model: &args.model,
                        model_gguf: model_gguf.as_deref(),
                        tasks_path: &tasks_path,
                        splits: &parsed_splits,
                        max_tokens: args.max_tokens,
                        timeout_secs: args.timeout_secs,
                        api_key: None,
                    })
                    .map_err(|e| e.to_string())?;
                    write_eval_report(&report, PathBuf::from(&args.out_path))
                        .map_err(|e| e.to_string())?;
                    serde_json::to_value(&report.summary).map_err(|e| e.to_string())
                })
                .await
                .map_err(|e| PluginError::internal(format!("grade join failed: {e}")))?
                .map_err(PluginError::invalid_params)?;
                Ok(summary)
            })
        },
    );
}

fn register_promote_and_rollback_ops(router: &mut OperationRouter) {
    router.add_json::<PromoteOpArgs, Value, _>(
        json_schema_operation::<PromoteOpArgs>(
            "promote",
            "Atomically promote a candidate GGUF into slot_dir/active.json iff Base vs. Tuned passes #2575 Go/No-Go gates.",
        ),
        move |args, _ctx| {
            Box::pin(async move {
                let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
                    let base_raw = std::fs::read_to_string(&args.base_report_path)
                        .map_err(|e| format!("read base report: {e}"))?;
                    let tuned_raw = std::fs::read_to_string(&args.tuned_report_path)
                        .map_err(|e| format!("read tuned report: {e}"))?;
                    let base: EvalReport = serde_json::from_str(&base_raw)
                        .map_err(|e| format!("parse base report: {e}"))?;
                    let tuned: EvalReport = serde_json::from_str(&tuned_raw)
                        .map_err(|e| format!("parse tuned report: {e}"))?;
                    validate_report_summary(&base)
                        .map_err(|r| format!("invalid base report summary: {r}"))?;
                    validate_report_summary(&tuned)
                        .map_err(|r| format!("invalid tuned report summary: {r}"))?;
                    validate_matched_cohort(&base, &tuned)
                        .map_err(|r| format!("cohort mismatch: {r}"))?;
                    if !args.allow_unverified_digest {
                        if tuned.tasks_sha256.is_none() {
                            return Err("refusing promotion: reports lack tasks_sha256".to_string());
                        }
                        if tuned.model_sha256.is_none() {
                            return Err("refusing promotion: tuned report lacks model_sha256".to_string());
                        }
                    }
                    let verdict =
                        evaluate_reports_go_no_go(&base, &tuned, GateThresholds::default());
                    let slot_dir = args
                        .slot_dir
                        .filter(|s| !s.trim().is_empty())
                        .map_or_else(default_promoted_slot_dir, PathBuf::from);
                    let slot = promote_verified_if_go(
                        args.candidate_gguf,
                        &verdict,
                        tuned.model_sha256.as_deref(),
                        slot_dir,
                    )
                    .map_err(|e| e.to_string())?;
                    Ok(json!({ "slot": slot, "verdict": verdict }))
                })
                .await
                .map_err(|e| PluginError::internal(format!("promote join failed: {e}")))?
                .map_err(PluginError::invalid_params)?;
                Ok(res)
            })
        },
    );

    router.add_json_default::<RollbackOpArgs, Value, _>(
        json_schema_operation::<RollbackOpArgs>(
            "rollback",
            "Atomically roll back slot_dir/active.json to the previous verified promoted GGUF.",
        ),
        move |args, _ctx| {
            Box::pin(async move {
                let slot = tokio::task::spawn_blocking(move || {
                    let slot_dir = args
                        .slot_dir
                        .filter(|s| !s.trim().is_empty())
                        .map_or_else(default_promoted_slot_dir, PathBuf::from);
                    rollback_promotion(slot_dir)
                })
                .await
                .map_err(|e| PluginError::internal(format!("rollback join failed: {e}")))?
                .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                serde_json::to_value(slot).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );
}

fn register_capture_and_slot_ops(router: &mut OperationRouter) {
    router.add_json_default::<SlotStatusOpArgs, Value, _>(
        json_schema_operation::<SlotStatusOpArgs>(
            "slot_status",
            "Inspect active promoted GGUF metadata, SHA-256 verification, and rollback availability.",
        ),
        move |args, _ctx| {
            Box::pin(async move {
                let status = tokio::task::spawn_blocking(move || {
                    let slot_dir = args
                        .slot_dir
                        .filter(|s| !s.trim().is_empty())
                        .map_or_else(default_promoted_slot_dir, PathBuf::from);
                    inspect_promoted_slot(slot_dir, !args.no_verify_sha256)
                })
                .await
                .map_err(|e| PluginError::internal(format!("slot_status join failed: {e}")))?
                .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                serde_json::to_value(status).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );

    router.add_json::<CaptureInspectOpArgs, Value, _>(
        json_schema_operation::<CaptureInspectOpArgs>(
            "capture_inspect",
            "Inspect turn counts, timestamps, and secret hits in a #3298 capture JSONL log.",
        ),
        move |args, _ctx| {
            Box::pin(async move {
                let summary = tokio::task::spawn_blocking(move || {
                    inspect_capture_file(PathBuf::from(args.path), args.check_emails)
                })
                .await
                .map_err(|e| PluginError::internal(format!("capture_inspect join failed: {e}")))?
                .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                serde_json::to_value(summary).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );

    router.add_json::<CapturePruneOpArgs, Value, _>(
        json_schema_operation::<CapturePruneOpArgs>(
            "capture_prune",
            "Atomically prune old or secret-bearing turns from a #3298 capture JSONL log.",
        ),
        move |args, _ctx| {
            Box::pin(async move {
                if args.max_age_days.is_none() && !args.drop_secrets {
                    return Err(PluginError::invalid_params(
                        "specify at least one of max_age_days or drop_secrets",
                    ));
                }
                let summary = tokio::task::spawn_blocking(move || {
                    prune_capture_file(
                        PathBuf::from(args.path),
                        args.max_age_days,
                        args.drop_secrets,
                        args.check_emails,
                        args.dry_run,
                    )
                })
                .await
                .map_err(|e| PluginError::internal(format!("capture_prune join failed: {e}")))?
                .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                serde_json::to_value(summary).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );

    router.add_json::<VerifyBundleOpArgs, Value, _>(
        json_schema_operation::<VerifyBundleOpArgs>(
            "verify_bundle",
            "Cryptographically verify a #1923 bundle-manifest.json against adapter, fused SafeTensors, tokenizer, and GGUF artifacts.",
        ),
        move |args, _ctx| {
            Box::pin(async move {
                let raw_path = args.path.trim().to_string();
                if raw_path.is_empty() {
                    return Err(PluginError::invalid_params("path must be non-empty"));
                }
                let report = tokio::task::spawn_blocking(move || {
                    verify_bundle_manifest(&PathBuf::from(raw_path))
                })
                .await
                .map_err(|e| PluginError::internal(format!("verify_bundle join failed: {e}")))?
                .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                serde_json::to_value(report).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );
}

fn register_distill_op(router: &mut OperationRouter, supervisor: TrainerSupervisor) {
    router.add_json::<DistillOpArgs, Value, _>(
        json_schema_operation::<DistillOpArgs>(
            "distill",
            "Run one-shot #2575/#1923 distillation (prepare -> min_examples yield gate -> plan -> start preemptible job, or side-effect-free dry_run).",
        ),
        move |args, _ctx| {
            let sup = supervisor.clone();
            Box::pin(async move {
                let captures: Vec<PathBuf> = args
                    .capture_paths
                    .into_iter()
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .map(PathBuf::from)
                    .collect();
                if captures.is_empty() {
                    return Err(PluginError::invalid_params(
                        "capture_paths must contain at least one path",
                    ));
                }
                let work_dir = args.work_dir.trim();
                if work_dir.is_empty() {
                    return Err(PluginError::invalid_params("work_dir must be non-empty"));
                }
                let recipe = match trim_non_blank(args.recipe).as_deref() {
                    Some(raw) => {
                        Some(TrainRecipe::from_str(raw).map_err(PluginError::invalid_params)?)
                    }
                    None => None,
                };
                let secret_policy = SecretPolicy::from_str(args.secret_policy.trim())
                    .map_err(PluginError::invalid_params)?;
                let source = resolve_distill_source(
                    args.open_traffic,
                    trim_non_blank(args.tasks_path).map(PathBuf::from),
                    trim_non_blank(args.holdout_tasks_path).map(PathBuf::from),
                )
                .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                let opts = DistillOptions {
                    captures,
                    source,
                    prepare: PrepareOptions {
                        min_drafts: args.min_drafts,
                        verification: if args.no_grade_filter {
                            VerificationMode::Unfiltered
                        } else {
                            VerificationMode::RequireScore {
                                min_score: args.min_score,
                            }
                        },
                        draft_recovery: if args.recover_verified_drafts {
                            DraftRecovery::RecoverVerified
                        } else {
                            DraftRecovery::Disabled
                        },
                        secret_policy,
                        redact_emails: args.redact_emails,
                    },
                    work_dir: PathBuf::from(work_dir),
                    base_model: args.base_model,
                    base_model_revision: trim_non_blank(args.base_model_revision),
                    recipe,
                    min_examples: args.min_examples,
                    max_seq_len: args.max_seq_len,
                    lora_r: args.lora_r,
                    lora_alpha: args.lora_alpha,
                    checkpoint_interval_steps: args.checkpoint_interval_steps,
                    max_wall_secs: args.max_wall_secs,
                    license: trim_non_blank(args.license),
                    post_train: PostTrainOptions {
                        export_gguf: args.export_gguf,
                        skippy_quantize_bin: None,
                        promote_base_report: trim_non_blank(args.promote_base_report_path)
                            .map(PathBuf::from),
                        promote_tuned_report: trim_non_blank(args.promote_tuned_report_path)
                            .map(PathBuf::from),
                        promote_eval_url: trim_non_blank(args.promote_eval_base_url),
                        promote_auto_serve: args.promote_auto_serve,
                        promote_eval_ctx_size: args.promote_eval_ctx_size,
                        promote_mesh_llm_bin: None,
                        promote_tasks: trim_non_blank(args.promote_tasks_path).map(PathBuf::from),
                        promote_slot_dir: trim_non_blank(args.promote_slot_dir).map(PathBuf::from),
                    },
                    run_mode: if args.dry_run {
                        DistillRunMode::DryRun
                    } else {
                        DistillRunMode::Execute
                    },
                };
                let report = run_distill_async(opts, sup, DistillExecMode::StartDetached)
                    .await
                    .map_err(|e| PluginError::invalid_params(e.to_string()))?;
                serde_json::to_value(report).map_err(|e| PluginError::internal(e.to_string()))
            })
        },
    );
}

/// Resolve the active plugin name from `MESH_LLM_PLUGIN_NAME`, treating empty or whitespace-only values as unset.
#[must_use]
pub fn resolved_plugin_name_from_env() -> String {
    std::env::var("MESH_LLM_PLUGIN_NAME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_PLUGIN_NAME.to_string())
}

/// Build the `SimplePlugin` instance for `mesh-distill`.
#[must_use]
pub fn build_plugin(
    args: &PluginArgs,
    supervisor: TrainerSupervisor,
    obs_handle: &ObservationHandle,
) -> SimplePlugin {
    let plugin_name = resolved_plugin_name_from_env();
    let manifest = build_manifest(&plugin_name);
    let capabilities = manifest.capabilities.clone();
    let metadata = PluginMetadata::new(
        plugin_name.clone(),
        VERSION,
        plugin_server_info_full(
            plugin_name.clone(),
            VERSION,
            "Mesh-LLM MoA Distillation & Idle-GPU Trainer Plugin",
            "Ingests #3298 MoA captures, verifies outputs deterministically, runs bounded QLoRA/DPO in an isolated preemptible worker (0 MB idle VRAM), and gates promotion on #2575 Go/No-Go metrics.",
            Some(
                "Configure [[plugin]] name = \"mesh-distill\" with allow_inference_observation = true so active training workers immediately yield the GPU on incoming local inference.",
            ),
        ),
    )
    .with_startup_policy(PluginStartupPolicy::Any)
    .with_capabilities(capabilities)
    .with_manifest(manifest);

    let caps = Arc::new(Mutex::new(NegotiatedCaps::default()));
    let mut router = OperationRouter::new();
    register_status_and_check_ops(
        &mut router,
        &plugin_name,
        &supervisor,
        &caps,
        args.mesh_llm.clone(),
    );
    register_prepare_op(&mut router);
    register_compare_op(&mut router);
    register_job_ops(&mut router, supervisor.clone());
    register_job_logs_op(&mut router, supervisor.clone());
    register_export_and_eval_ops(&mut router);
    register_distill_op(&mut router, supervisor.clone());

    let init_caps = caps;
    let init_settings_sup = supervisor.clone();
    let on_init_sup = supervisor;
    let on_init_obs = obs_handle.clone();

    SimplePlugin::new(metadata)
        .with_operation_router(router)
        .on_initialize(move |request, _| {
            let init_caps = init_caps.clone();
            let init_settings_sup = init_settings_sup.clone();
            Box::pin(async move {
                if request.host_protocol_version != PROTOCOL_VERSION {
                    return Err(PluginError::startup_disabled(format!(
                        "incompatible Mesh plugin protocol: host={}, plugin={PROTOCOL_VERSION}",
                        request.host_protocol_version
                    )));
                }
                init_settings_sup
                    .apply_settings_json(&request.settings_json)
                    .await
                    .map_err(PluginError::startup_disabled)?;
                let has = |c: &str| request.host_capabilities.iter().any(|hc| hc == c);
                let supports_obs = has(host_capabilities::LOCAL_INFERENCE_OBSERVATION);
                if supports_obs {
                    init_settings_sup.require_live_observation().await;
                }
                let mut guard = init_caps.lock().await;
                guard.inference_observation = supports_obs;
                guard.plugin_status = has(host_capabilities::PLUGIN_STATUS);
                Ok(())
            })
        })
        .on_initialized(move |context| {
            let sup = on_init_sup.clone();
            let obs = on_init_obs.clone();
            let owned = context.owned();
            Box::pin(async move {
                let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
                let mut handles = Vec::new();
                if owned.host_supports(host_capabilities::PLUGIN_STATUS) {
                    handles.push(spawn_status_publisher(
                        owned.clone(),
                        sup.clone(),
                        stop_rx.clone(),
                    ));
                }
                if owned.host_supports(host_capabilities::LOCAL_INFERENCE_OBSERVATION) {
                    handles.push(spawn_observation_preemptor(owned, sup, stop_rx));
                } else {
                    sup.set_observation_state("host_unsupported").await;
                }
                if !handles.is_empty() {
                    obs.install(stop_tx, handles).await;
                }
                Ok(())
            })
        })
}

/// Run `mesh-distill` in native Mesh-LLM v3 plugin mode until EOF or termination signal.
///
/// # Errors
///
/// Returns an error if opening the `JobStore` or running the plugin runtime fails.
pub async fn run_mesh_plugin(args: PluginArgs) -> Result<()> {
    let policy = if args.no_preempt {
        PreemptPolicy::AllowConcurrent
    } else {
        PreemptPolicy::PreemptOnInference
    };
    let supervisor = TrainerSupervisor::new_deferred(
        args.resolved_jobs_dir(),
        args.worker_python.clone(),
        args.worker_script.clone(),
        policy,
    );
    supervisor.set_mesh_llm_bin(args.mesh_llm.clone());
    if args.max_temp_celsius.is_some() {
        supervisor.set_max_temp_celsius(args.max_temp_celsius).await;
    }
    if args.min_free_disk_gib.is_some() {
        supervisor
            .set_min_free_disk_gib(args.min_free_disk_gib)
            .await;
    }
    if args.max_power_mw.is_some() {
        supervisor.set_max_power_mw(args.max_power_mw).await;
    }
    if args.max_wall_secs.is_some() {
        supervisor.set_max_wall_secs(args.max_wall_secs).await;
    }
    if args.auto_resume_idle_secs > 0 {
        supervisor
            .set_auto_resume_cooldown(Some(Duration::from_secs(args.auto_resume_idle_secs)))
            .await;
    }
    let obs_handle = ObservationHandle::default();
    let plugin = build_plugin(&args, supervisor.clone(), &obs_handle);

    let res = tokio::select! {
        r = PluginRuntime::run(plugin) => r,
        sig = tokio::signal::ctrl_c() => sig.context("listen for Ctrl-C during plugin runtime"),
    };

    obs_handle.shutdown().await;
    supervisor.shutdown().await;
    res
}
