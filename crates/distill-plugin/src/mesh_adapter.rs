//! Native Mesh-LLM v3 plugin (`model-trainer.v1`) wiring `local_inference_observation.v1`,
//! `plugin_status.v1`, config schema, and JSON-schema MCP/plugin operations.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use distill_core::{
    DraftRecovery, JobId, JobSpec, PrepareOptions, VerificationMode, prepare_dataset,
    prepare_open_traffic_dataset,
};
use distill_verify::{
    EvalReport, GateThresholds, compute_win_loss_tie, evaluate_go_no_go,
    grade_open_traffic_candidate, grade_verdict, infer_open_traffic_spec, validate_matched_cohort,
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
use crate::hw_probe::run_preflight;
use crate::post_train::{PostTrainOptions, build_post_train_pipeline};
use crate::supervisor::{PreemptPolicy, TrainerSupervisor};

/// Crate version exposed in plugin server metadata.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Default plugin identifier registered with `mesh-llm`.
pub const DEFAULT_PLUGIN_NAME: &str = "mesh-distill";

struct ObservationTask {
    stop_tx: tokio::sync::watch::Sender<bool>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for ObservationTask {
    fn drop(&mut self) {
        let _ = self.stop_tx.send(true);
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

/// Handle owning the background `local_inference_observation.v1` subscription task.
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
    /// Stop reading new observation items, wait for any in-flight preemption to finish persisting,
    /// and clear the task handle.
    pub async fn shutdown(&self) {
        let task = self.0.lock().await.take();
        if let Some(mut obs) = task {
            let _ = obs.stop_tx.send(true);
            if let Some(mut handle) = obs.handle.take()
                && tokio::time::timeout(Duration::from_secs(5), &mut handle)
                    .await
                    .is_err()
            {
                handle.abort();
            }
        }
    }

    /// Immediately abort and clear any active background observation task.
    pub async fn abort(&self) {
        let _ = self.0.lock().await.take();
    }

    async fn install(&self, stop_tx: tokio::sync::watch::Sender<bool>, handle: JoinHandle<()>) {
        *self.0.lock().await = Some(ObservationTask {
            stop_tx,
            handle: Some(handle),
        });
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
}

const fn default_two() -> usize {
    2
}
const fn default_hundred() -> u32 {
    100
}

#[derive(Debug, Deserialize, JsonSchema)]
struct PlanJobOpArgs {
    base_model: String,
    train_sft_path: String,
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
    export_gguf: bool,
    #[serde(default)]
    skippy_quantize_bin: Option<String>,
    #[serde(default)]
    promote_base_report_path: Option<String>,
    #[serde(default)]
    promote_tuned_report_path: Option<String>,
    #[serde(default)]
    promote_eval_base_url: Option<String>,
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
}

/// Build the Mesh-LLM v3 `PluginManifest` for `mesh-distill`.
#[must_use]
pub fn build_manifest(plugin_name: &str) -> proto::PluginManifest {
    let schema = config_schema(plugin_name)
        .setting(
            config_setting("jobs_dir", config_path())
                .description("Directory storing durable atomic job state JSON records.")
                .default_value(&json!(".mesh-distill/jobs")),
        )
        .setting(
            config_setting("worker_python", config_string())
                .description(
                    "Python interpreter with peft/trl/bitsandbytes for isolated worker runs.",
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
        );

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
            "Probe host RAM, swap, GPU/Jetson unified memory, INA3221 power rail, and distillation toolchains.",
        ))
        .item(operation::<PrepareOpArgs>(
            "prepare",
            "Ingest #3298 MESH_MOA_CAPTURE_PATH JSONL logs into verified, leak-free SFT and DPO datasets.",
        ))
        .item(operation::<PlanJobOpArgs>(
            "plan_job",
            "Create a durable restart-safe QLoRA SFT (+ optional #3298 DPO) job record.",
        ))
        .item(operation::<EmptyArgs>(
            "list_jobs",
            "List all durable distillation jobs sorted by job ID.",
        ))
        .item(operation::<JobIdOpArgs>(
            "run_job",
            "Admit and launch an isolated GPU trainer subprocess if no local host inference is active.",
        ))
        .item(operation::<JobIdOpArgs>(
            "cancel_job",
            "Immediately reap any running GPU worker process group for job_id and mark it Cancelled.",
        ))
        .item(operation::<CompareOpArgs>(
            "compare",
            "Evaluate Base vs. Tuned reports against pre-registered #2575 Go/No-Go gates.",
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
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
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
                validate_matched_cohort(&base, &tuned).map_err(|reason| {
                    PluginError::invalid_params(format!("cohort mismatch: {reason}"))
                })?;
                let verdict =
                    evaluate_go_no_go(&base.summary, &tuned.summary, GateThresholds::default());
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
    {
        let sup = supervisor.clone();
        router.add_json::<PlanJobOpArgs, Value, _>(
            json_schema_operation::<PlanJobOpArgs>(
                "plan_job",
                "Create a durable restart-safe QLoRA SFT (+ optional #3298 DPO) job record.",
            ),
            move |args, _ctx| {
                let sup = sup.clone();
                Box::pin(async move {
                    let mut spec = JobSpec::new(
                        args.base_model,
                        PathBuf::from(args.train_sft_path),
                        PathBuf::from(args.output_dir),
                    );
                    spec.train_dpo_path = args.train_dpo_path.map(PathBuf::from);
                    spec.max_seq_len = args.max_seq_len;
                    spec.lora_r = args.lora_r;
                    spec.lora_alpha = args.lora_alpha;
                    spec.post_train = build_post_train_pipeline(PostTrainOptions {
                        export_gguf: args.export_gguf,
                        skippy_quantize_bin: args.skippy_quantize_bin.map(PathBuf::from),
                        promote_base_report: args.promote_base_report_path.map(PathBuf::from),
                        promote_tuned_report: args.promote_tuned_report_path.map(PathBuf::from),
                        promote_eval_url: args.promote_eval_base_url,
                        promote_tasks: args.promote_tasks_path.map(PathBuf::from),
                        promote_slot_dir: args.promote_slot_dir.map(PathBuf::from),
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

    {
        let sup = supervisor.clone();
        router.add_json_default::<EmptyArgs, Value, _>(
            json_schema_operation::<EmptyArgs>(
                "list_jobs",
                "List all durable distillation jobs sorted by job ID.",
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

    register_run_and_cancel_job_ops(router, supervisor);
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
                if owned.host_supports(host_capabilities::LOCAL_INFERENCE_OBSERVATION) {
                    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
                    let handle = spawn_observation_preemptor(owned, sup, stop_rx);
                    obs.install(stop_tx, handle).await;
                } else {
                    sup.set_observation_state("host_unsupported").await;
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
        args.jobs_dir.clone(),
        args.worker_python.clone(),
        args.worker_script.clone(),
        policy,
    );
    if args.auto_resume_idle_secs > 0 {
        supervisor
            .set_auto_resume_cooldown(Some(Duration::from_secs(args.auto_resume_idle_secs)))
            .await;
    }
    let obs_handle = ObservationHandle::default();
    let plugin = build_plugin(&args, supervisor.clone(), &obs_handle);

    let res = tokio::select! {
        r = PluginRuntime::run(plugin) => r,
        _ = tokio::signal::ctrl_c() => Ok(()),
    };

    obs_handle.shutdown().await;
    supervisor.shutdown().await;
    res
}
