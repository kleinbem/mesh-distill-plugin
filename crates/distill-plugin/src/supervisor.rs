//! Process-isolated GPU trainer coordinator (`WorkerCoordinator` pattern) with
//! instant `local_inference_observation.v1` process-group preemption (`0 MB` idle VRAM).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use distill_core::{JobError, JobId, JobPhase, JobRecord, JobSpec, JobStore};
use mesh_llm_plugin::proto;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

use crate::paths::{resolve_effective_worker_python, resolve_mesh_llm_bin};
use crate::worker_log::{open_worker_log, read_worker_error_tail};
use crate::worker_proc::reap_process_group;
pub use crate::worker_proc::{
    TerminationOutcome, is_recorded_worker_live, probe_worker_start_marker,
    resolve_worker_script_path, resolve_worker_script_path_from, terminate_recorded_worker_group,
};

const INITIAL_SNAPSHOT_WAIT: Duration = Duration::from_secs(2);

/// Errors returned by [`TrainerSupervisor`] job admission and cancellation operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SupervisorError {
    /// Underlying durable [`JobStore`] error.
    #[error(transparent)]
    Job(#[from] JobError),
    /// GPU admission was refused because one or more local inferences are currently running.
    #[error("admission denied: {active_inferences} local inference execution(s) currently active")]
    AdmissionDenied {
        /// Number of in-flight local host inference executions.
        active_inferences: usize,
    },
    /// GPU admission was refused because `PreemptOnInference` is active and no live observation snapshot is available.
    #[error("admission denied: local inference observation feed is not live ({state})")]
    ObservationUnavailable {
        /// Current observation stream status string.
        state: String,
    },
    /// Another training worker is already active or mid-spawn.
    #[error("another training job is already active: {detail}")]
    Busy {
        /// Identifier or state of the competing job.
        detail: String,
    },
    /// Requested job is not in a startable phase (`Planned` or `Preempted`).
    #[error("job {id} cannot be started from phase {phase}")]
    InvalidStartPhase {
        /// Target job ID.
        id: JobId,
        /// Current non-startable phase.
        phase: JobPhase,
    },
    /// Spawning or feeding the isolated GPU worker subprocess failed.
    #[error("failed to launch isolated trainer worker `{command}`: {source}")]
    WorkerSpawn {
        /// Worker command summary.
        command: String,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },
    /// Serializing the worker job envelope failed.
    #[error("worker JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Preemption policy when local host inference starts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreemptPolicy {
    /// Immediately kill the worker process group and transition job to `Preempted`.
    #[default]
    PreemptOnInference,
    /// Allow a running job to continue alongside inference (testing only).
    AllowConcurrent,
}

/// Snapshot of [`TrainerSupervisor`] state exposed via `status` and `plugin_status.v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisorStatus {
    /// Current `local_inference_observation.v1` stream state.
    pub observation_state: String,
    /// Number of in-flight local inference executions reported by the host.
    pub active_inference_count: usize,
    /// `true` iff zero local inferences AND zero training workers are active.
    pub idle_gpu: bool,
    /// Currently running training job ID, if any.
    pub active_job_id: Option<JobId>,
    /// OS PID of the isolated GPU worker process group leader, if running.
    pub active_worker_pid: Option<u32>,
    /// Cumulative number of worker preemptions triggered since startup.
    pub preemptions_total: u64,
    /// Configured preemption policy.
    pub preempt_policy: PreemptPolicy,
    /// Configured idle-GPU auto-resume cooldown in seconds (`0` when disabled).
    #[serde(default)]
    pub auto_resume_idle_secs: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct WorkerJobEnvelope {
    job_id: String,
    spec: JobSpec,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct HostPluginSettings {
    jobs_dir: Option<String>,
    worker_python: Option<String>,
    worker_script: Option<String>,
    preempt_on_inference: Option<bool>,
    auto_resume_idle_secs: Option<u64>,
}

#[derive(Debug, Clone)]
struct RuntimeConfig {
    jobs_dir: PathBuf,
    store: Option<JobStore>,
    worker_python: PathBuf,
    worker_script: PathBuf,
    mesh_llm_bin: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObservationFreshness {
    NotRequired,
    AwaitingSnapshot,
    Live,
}

#[derive(Clone)]
struct PostTrainControl {
    cancel_flag: Arc<AtomicBool>,
    preempt_flag: Arc<AtomicBool>,
    auto_serve: bool,
}

struct RunningWorker {
    job_id: JobId,
    claim_token: Option<String>,
    spec: JobSpec,
    pid: Option<u32>,
    child: Child,
    worker_log: Option<(PathBuf, u64)>,
}

struct ExitedWorker {
    job_id: JobId,
    claim_token: Option<String>,
    spec: JobSpec,
    exit_status: std::process::ExitStatus,
    worker_log: Option<(PathBuf, u64)>,
    post_train_ctrl: Option<PostTrainControl>,
}

#[derive(Debug, Clone)]
struct PendingTransition {
    claim_token: Option<String>,
    phase: JobPhase,
    detail: String,
    promoted_gguf: Option<PathBuf>,
    is_rollback: bool,
}

struct SupervisorInner {
    observation_state: String,
    freshness: ObservationFreshness,
    active_inferences: BTreeSet<u64>,
    saw_started_during_admit: bool,
    running: Option<RunningWorker>,
    admitting: Option<JobId>,
    finalizing: BTreeSet<JobId>,
    post_train_cancels: BTreeMap<JobId, PostTrainControl>,
    pending_completions: BTreeMap<JobId, PendingTransition>,
    auto_resume_deferred: BTreeMap<JobId, u64>,
    cancel_admitting: bool,
    shutting_down: bool,
    preemptions_total: u64,
    preempt_policy: PreemptPolicy,
    auto_resume_cooldown: Option<Duration>,
    auto_resume_generation: u64,
}

/// Coordinates isolated GPU training subprocesses against live Mesh-LLM inference activity.
#[derive(Clone)]
pub struct TrainerSupervisor {
    config: Arc<RwLock<RuntimeConfig>>,
    inner: Arc<Mutex<SupervisorInner>>,
    finalizing_notify: Arc<tokio::sync::Notify>,
    snapshot_notify: Arc<tokio::sync::Notify>,
    status_notify: Arc<tokio::sync::Notify>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<TrainerSupervisor>();
};

impl fmt::Debug for TrainerSupervisor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("TrainerSupervisor");
        if let Ok(cfg) = self.config.try_read() {
            s.field("jobs_dir", &cfg.jobs_dir)
                .field("store", &cfg.store)
                .field("worker_python", &cfg.worker_python)
                .field("worker_script", &cfg.worker_script);
        }
        s.finish_non_exhaustive()
    }
}

impl TrainerSupervisor {
    /// Create a new [`TrainerSupervisor`] with an already-opened [`JobStore`].
    #[must_use]
    pub fn new(
        store: JobStore,
        worker_python: PathBuf,
        worker_script: PathBuf,
        preempt_policy: PreemptPolicy,
    ) -> Self {
        let jobs_dir = store.root().to_path_buf();
        Self::with_config(
            RuntimeConfig {
                jobs_dir,
                store: Some(store),
                worker_python,
                worker_script,
                mesh_llm_bin: "mesh-llm".to_string(),
            },
            preempt_policy,
        )
    }

    /// Create a [`TrainerSupervisor`] that defers opening `jobs_dir` until host
    /// `[plugin.settings]` are resolved during `Initialize`.
    #[must_use]
    pub fn new_deferred(
        jobs_dir: PathBuf,
        worker_python: PathBuf,
        worker_script: PathBuf,
        preempt_policy: PreemptPolicy,
    ) -> Self {
        Self::with_config(
            RuntimeConfig {
                jobs_dir,
                store: None,
                worker_python,
                worker_script,
                mesh_llm_bin: "mesh-llm".to_string(),
            },
            preempt_policy,
        )
    }

    fn with_config(cfg: RuntimeConfig, preempt_policy: PreemptPolicy) -> Self {
        Self {
            config: Arc::new(RwLock::new(cfg)),
            inner: Arc::new(Mutex::new(SupervisorInner {
                observation_state: "unsubscribed".to_string(),
                freshness: ObservationFreshness::NotRequired,
                active_inferences: BTreeSet::new(),
                saw_started_during_admit: false,
                running: None,
                admitting: None,
                finalizing: BTreeSet::new(),
                post_train_cancels: BTreeMap::new(),
                pending_completions: BTreeMap::new(),
                auto_resume_deferred: BTreeMap::new(),
                cancel_admitting: false,
                shutting_down: false,
                preemptions_total: 0,
                preempt_policy,
                auto_resume_cooldown: None,
                auto_resume_generation: 0,
            })),
            finalizing_notify: Arc::new(tokio::sync::Notify::new()),
            snapshot_notify: Arc::new(tokio::sync::Notify::new()),
            status_notify: Arc::new(tokio::sync::Notify::new()),
        }
    }

    /// Return a handle notified whenever supervisor status changes (used by `plugin_status.v1`).
    #[must_use]
    pub fn status_notifier(&self) -> Arc<tokio::sync::Notify> {
        self.status_notify.clone()
    }

    /// Override the default `mesh-llm` executable path used for ephemeral `auto_serve` gating.
    ///
    /// # Panics
    ///
    /// Panics if the internal configuration lock was poisoned.
    pub fn set_mesh_llm_bin(&self, bin: impl Into<String>) {
        self.config
            .write()
            .expect("supervisor config lock poisoned")
            .mesh_llm_bin = resolve_mesh_llm_bin(&bin.into());
    }

    /// Return the configured jobs directory path without touching the filesystem.
    ///
    /// # Panics
    ///
    /// Panics if the internal configuration lock was poisoned.
    #[must_use]
    pub fn jobs_dir(&self) -> PathBuf {
        self.config
            .read()
            .expect("supervisor config lock poisoned")
            .jobs_dir
            .clone()
    }

    /// Return the active [`JobStore`], opening the configured `jobs_dir` on demand if deferred.
    ///
    /// # Errors
    ///
    /// Returns [`JobError`] if `jobs_dir` has not been opened yet and creating it fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal configuration lock was poisoned.
    pub fn open_store(&self) -> Result<JobStore, JobError> {
        let jobs_dir = {
            let cfg = self.config.read().expect("supervisor config lock poisoned");
            if let Some(st) = &cfg.store {
                return Ok(st.clone());
            }
            cfg.jobs_dir.clone()
        };
        let opened = JobStore::open(&jobs_dir)?;
        let mut cfg = self
            .config
            .write()
            .expect("supervisor config lock poisoned");
        if let Some(st) = &cfg.store {
            return Ok(st.clone());
        }
        cfg.jobs_dir = opened.root().to_path_buf();
        cfg.store = Some(opened.clone());
        Ok(opened)
    }

    /// Return the configured isolated worker Python executable path.
    ///
    /// # Panics
    ///
    /// Panics if the internal configuration lock was poisoned.
    #[must_use]
    pub fn worker_python(&self) -> PathBuf {
        self.config
            .read()
            .expect("supervisor config lock poisoned")
            .worker_python
            .clone()
    }

    /// Return the configured isolated worker script path.
    ///
    /// # Panics
    ///
    /// Panics if the internal configuration lock was poisoned.
    #[must_use]
    pub fn worker_script(&self) -> PathBuf {
        self.config
            .read()
            .expect("supervisor config lock poisoned")
            .worker_script
            .clone()
    }

    /// Apply `[plugin.settings]` JSON delivered by `mesh-llm` during `Initialize`, opening the
    /// effective `jobs_dir` once host settings are known.
    ///
    /// # Errors
    ///
    /// Returns a human-readable reason suitable for `PluginError::startup_disabled` if
    /// `settings_json` contains unknown fields, blank paths, or an unopenable `jobs_dir`.
    ///
    /// # Panics
    ///
    /// Panics if the internal configuration lock was poisoned.
    pub async fn apply_settings_json(&self, settings_json: &str) -> Result<(), String> {
        let trimmed = settings_json.trim();
        let parsed = if trimmed.is_empty() {
            HostPluginSettings::default()
        } else {
            serde_json::from_str::<HostPluginSettings>(trimmed)
                .map_err(|e| format!("invalid plugin settings JSON: {e}"))?
        };

        let dir_to_open = if let Some(raw_dir) = parsed.jobs_dir {
            if raw_dir.trim().is_empty() {
                return Err("plugin setting `jobs_dir` cannot be empty".to_string());
            }
            Some(PathBuf::from(raw_dir))
        } else {
            let cfg = self.config.read().expect("supervisor config lock poisoned");
            if cfg.store.is_none() {
                Some(cfg.jobs_dir.clone())
            } else {
                None
            }
        };

        let new_store = if let Some(dir) = dir_to_open {
            let opened = tokio::task::spawn_blocking(move || JobStore::open(&dir))
                .await
                .map_err(|e| format!("open jobs_dir join failed: {e}"))?
                .map_err(|e| format!("failed opening plugin `jobs_dir`: {e}"))?;
            Some(opened)
        } else {
            None
        };

        let new_python = parse_nonempty_path(parsed.worker_python, "worker_python")?;
        let new_script = parse_nonempty_path(parsed.worker_script, "worker_script")?;

        {
            let mut cfg = self
                .config
                .write()
                .expect("supervisor config lock poisoned");
            if let Some(st) = new_store {
                cfg.jobs_dir = st.root().to_path_buf();
                cfg.store = Some(st);
            }
            if let Some(py) = new_python {
                cfg.worker_python = py;
            }
            if let Some(sc) = new_script {
                cfg.worker_script = sc;
            }
        }
        if let Some(preempt) = parsed.preempt_on_inference {
            let mut guard = self.inner.lock().await;
            guard.preempt_policy = if preempt {
                PreemptPolicy::PreemptOnInference
            } else {
                PreemptPolicy::AllowConcurrent
            };
        }
        if let Some(secs) = parsed.auto_resume_idle_secs {
            self.set_auto_resume_cooldown((secs > 0).then(|| Duration::from_secs(secs)))
                .await;
        }
        Ok(())
    }

    /// Configure automatic idle-GPU resumption of `Preempted` jobs (`None` or zero disables).
    pub async fn set_auto_resume_cooldown(&self, cooldown: Option<Duration>) {
        let effective = cooldown.filter(|d| !d.is_zero());
        {
            let mut guard = self.inner.lock().await;
            guard.auto_resume_cooldown = effective;
            guard.auto_resume_generation = guard.auto_resume_generation.wrapping_add(1);
        }
        if effective.is_some() {
            self.schedule_auto_resume_if_idle().await;
        }
    }

    async fn schedule_auto_resume_if_idle(&self) {
        let scheduled = {
            let mut guard = self.inner.lock().await;
            let observation_ready = guard.freshness != ObservationFreshness::AwaitingSnapshot
                || guard.preempt_policy == PreemptPolicy::AllowConcurrent;
            match guard.auto_resume_cooldown {
                Some(delay)
                    if !guard.shutting_down
                        && observation_ready
                        && guard.active_inferences.is_empty()
                        && guard.running.is_none()
                        && guard.admitting.is_none()
                        && guard.finalizing.is_empty() =>
                {
                    let next_gen = guard.auto_resume_generation.wrapping_add(1);
                    guard.auto_resume_generation = next_gen;
                    Some((delay, next_gen))
                }
                _ => None,
            }
        };
        if let Some((delay, expected_gen)) = scheduled {
            Self::spawn_auto_resume_timer(self.clone(), delay, expected_gen);
        }
    }

    fn spawn_auto_resume_timer(sup: Self, delay: Duration, expected_gen: u64) {
        tokio::spawn(async move {
            tokio::time::sleep(delay).await;
            sup.try_auto_resume_generation(expected_gen).await;
        });
    }

    fn spawn_worker_exit_watcher(sup: Self, job_id: JobId) {
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(75)).await;
                sup.reap_finished_if_any().await;
                let still_running = {
                    let guard = sup.inner.lock().await;
                    !guard.shutting_down
                        && guard.running.as_ref().is_some_and(|w| w.job_id == job_id)
                };
                if !still_running {
                    return;
                }
            }
        });
    }

    async fn try_auto_resume_generation(&self, expected_gen: u64) {
        let deferred_snapshot = {
            let guard = self.inner.lock().await;
            let observation_ready = guard.freshness != ObservationFreshness::AwaitingSnapshot
                || guard.preempt_policy == PreemptPolicy::AllowConcurrent;
            let eligible = !guard.shutting_down
                && guard.auto_resume_generation == expected_gen
                && guard.auto_resume_cooldown.is_some()
                && observation_ready
                && guard.active_inferences.is_empty()
                && guard.running.is_none()
                && guard.admitting.is_none()
                && guard.finalizing.is_empty();
            if !eligible {
                return;
            }
            guard.auto_resume_deferred.clone()
        };
        let Ok(store) = self.open_store() else {
            return;
        };
        let store_for_list = store.clone();
        let Ok(Ok(mut records)) = tokio::task::spawn_blocking(move || store_for_list.list()).await
        else {
            return;
        };
        Self::reconcile_abandoned_cancels(&store, &records).await;
        records.retain(|r| {
            if deferred_snapshot.get(&r.id) == Some(&r.updated_at_unix_secs) {
                return false;
            }
            r.phase == JobPhase::Preempted
                || (matches!(r.phase, JobPhase::ExportingGguf | JobPhase::EvaluatingGate)
                    && !r.cancel_requested
                    && !is_recorded_worker_live(r.worker_pgid, r.worker_start_marker.as_deref())
                    && !is_recorded_worker_live(r.owner_pid, r.owner_start_marker.as_deref()))
        });
        records.sort_by(|a, b| {
            a.created_at_unix_secs
                .cmp(&b.created_at_unix_secs)
                .then_with(|| a.id.cmp(&b.id))
        });
        let mut active_gen = expected_gen;
        for rec in records {
            match self.start_job_internal(&rec.id, Some(active_gen)).await {
                Ok(_) => return,
                Err(
                    SupervisorError::InvalidStartPhase { .. }
                    | SupervisorError::Job(JobError::NotFound(_)),
                ) => {}
                Err(
                    SupervisorError::WorkerSpawn { .. }
                    | SupervisorError::Json(_)
                    | SupervisorError::Job(
                        JobError::InvalidSpec(_)
                        | JobError::MismatchedId { .. }
                        | JobError::RecordJson { .. },
                    ),
                ) => {
                    tracing::warn!("deferring failed auto-resume candidate {}", rec.id);
                    let id_reload = rec.id.clone();
                    let st_reload = store.clone();
                    let stamp = tokio::task::spawn_blocking(move || {
                        st_reload.load(&id_reload).map(|r| r.updated_at_unix_secs)
                    })
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .unwrap_or(rec.updated_at_unix_secs);
                    let next_gen_opt = {
                        let mut guard = self.inner.lock().await;
                        guard.auto_resume_deferred.insert(rec.id.clone(), stamp);
                        let obs_ok = guard.freshness != ObservationFreshness::AwaitingSnapshot
                            || guard.preempt_policy == PreemptPolicy::AllowConcurrent;
                        (!guard.shutting_down
                            && guard.auto_resume_cooldown.is_some()
                            && obs_ok
                            && guard.active_inferences.is_empty()
                            && guard.running.is_none()
                            && guard.admitting.is_none()
                            && guard.finalizing.is_empty())
                        .then_some(guard.auto_resume_generation)
                    };
                    let Some(next_gen) = next_gen_opt else {
                        return;
                    };
                    active_gen = next_gen;
                }
                Err(err) => {
                    tracing::debug!("auto-resume stopped on {}: {err}", rec.id);
                    return;
                }
            }
        }
    }

    /// Mark that the host supports `local_inference_observation.v1`, gating `PreemptOnInference`
    /// admission until the first snapshot arrives.
    pub async fn require_live_observation(&self) {
        let mut guard = self.inner.lock().await;
        if guard.freshness == ObservationFreshness::NotRequired {
            guard.freshness = ObservationFreshness::AwaitingSnapshot;
            guard.observation_state = "subscribing".to_string();
        }
    }

    /// Update the human-readable observation subscription state.
    pub async fn set_observation_state(&self, state: impl Into<String>) {
        let mut guard = self.inner.lock().await;
        guard.observation_state = state.into();
    }

    /// Invalidate stale inference IDs when the observation feed closes or fails resubscription,
    /// requiring a fresh snapshot before `PreemptOnInference` treats the GPU as idle again.
    pub async fn mark_observation_unavailable(&self, reason: impl Into<String>) {
        let should_preempt = {
            let mut guard = self.inner.lock().await;
            guard.observation_state = reason.into();
            guard.freshness = ObservationFreshness::AwaitingSnapshot;
            guard.active_inferences.clear();
            guard.saw_started_during_admit = true;
            guard.auto_resume_generation = guard.auto_resume_generation.wrapping_add(1);
            let has_auto_serve = guard.post_train_cancels.values().any(|c| c.auto_serve);
            guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && (guard.running.is_some() || has_auto_serve)
        };
        self.snapshot_notify.notify_waiters();
        self.status_notify.notify_waiters();
        if should_preempt {
            let _ = self
                .preempt_active("observation stream closed; yielding GPU until fresh snapshot")
                .await;
        }
    }

    async fn try_persist_pending(
        &self,
        id: JobId,
        pending: PendingTransition,
    ) -> Result<JobRecord, JobError> {
        let store = self.open_store()?;
        let id_for_err = id.to_string();
        let PendingTransition {
            claim_token,
            phase,
            detail,
            promoted_gguf,
            is_rollback,
        } = pending;
        tokio::task::spawn_blocking(move || {
            if is_rollback {
                store.rollback_claim_for_token(&id, claim_token.as_deref(), phase, Some(detail))
            } else if let Some(gguf_path) = promoted_gguf {
                store.complete_with_promoted_gguf(&id, claim_token.as_deref(), gguf_path, detail)
            } else {
                store.transition_for_claim(&id, claim_token.as_deref(), phase, Some(detail))
            }
        })
        .await
        .map_err(|err| JobError::Io {
            path: id_for_err,
            source: std::io::Error::other(err.to_string()),
        })?
    }

    async fn persist_pending(&self, id: JobId, pending: PendingTransition) {
        match self.try_persist_pending(id.clone(), pending.clone()).await {
            Ok(_) | Err(JobError::InvalidTransition { .. } | JobError::NotFound(_)) => {
                let mut guard = self.inner.lock().await;
                guard.pending_completions.remove(&id);
            }
            Err(err) => {
                tracing::error!(
                    "failed persisting job transition to {}: {err}",
                    pending.phase
                );
                let mut guard = self.inner.lock().await;
                guard.pending_completions.insert(id, pending);
            }
        }
    }

    async fn run_detached_finalization(
        &self,
        job_id: JobId,
        claim_token: Option<String>,
        phase: JobPhase,
        detail: String,
    ) {
        let sup = self.clone();
        let handle = tokio::spawn(async move {
            sup.persist_pending(
                job_id.clone(),
                PendingTransition {
                    claim_token,
                    phase,
                    detail,
                    promoted_gguf: None,
                    is_rollback: false,
                },
            )
            .await;
            sup.clear_finalizing(&job_id).await;
        });
        let _ = handle.await;
    }

    fn take_finished_locked(guard: &mut SupervisorInner) -> Option<ExitedWorker> {
        let finished_status = guard
            .running
            .as_mut()
            .and_then(|w| w.child.try_wait().ok().flatten())?;
        let done = guard.running.take()?;
        guard.finalizing.insert(done.job_id.clone());
        let post_train_ctrl = if finished_status.success() && done.spec.post_train.is_some() {
            let auto_serve = done
                .spec
                .post_train
                .as_ref()
                .and_then(|pt| pt.promote.as_ref())
                .is_some_and(|p| p.auto_serve);
            let ctrl = PostTrainControl {
                cancel_flag: Arc::new(AtomicBool::new(guard.shutting_down)),
                preempt_flag: Arc::new(AtomicBool::new(false)),
                auto_serve,
            };
            guard
                .post_train_cancels
                .insert(done.job_id.clone(), ctrl.clone());
            Some(ctrl)
        } else {
            None
        };
        Some(ExitedWorker {
            job_id: done.job_id,
            claim_token: done.claim_token,
            spec: done.spec,
            exit_status: finished_status,
            worker_log: done.worker_log,
            post_train_ctrl,
        })
    }

    async fn finalize_exited_worker(&self, exited: ExitedWorker) {
        let ExitedWorker {
            job_id,
            claim_token,
            spec,
            exit_status,
            worker_log,
            post_train_ctrl,
        } = exited;
        if exit_status.success()
            && let Some(pipeline) = spec.post_train.clone()
        {
            match self.open_store() {
                Ok(store) => {
                    let ctrl = post_train_ctrl.unwrap_or_else(|| PostTrainControl {
                        cancel_flag: Arc::new(AtomicBool::new(false)),
                        preempt_flag: Arc::new(AtomicBool::new(false)),
                        auto_serve: pipeline.promote.as_ref().is_some_and(|p| p.auto_serve),
                    });
                    self.spawn_post_train_finalization(
                        store,
                        job_id,
                        claim_token,
                        spec,
                        pipeline,
                        ctrl,
                    )
                    .await;
                    return;
                }
                Err(err) => {
                    self.run_detached_finalization(
                        job_id,
                        claim_token,
                        JobPhase::Failed,
                        format!("failed opening job store for post-train pipeline: {err}"),
                    )
                    .await;
                    return;
                }
            }
        }
        let (phase, detail) = if exit_status.success() {
            (
                JobPhase::Succeeded,
                "isolated trainer worker completed".to_string(),
            )
        } else {
            let tail = worker_log
                .as_ref()
                .and_then(|(path, offset)| read_worker_error_tail(path, *offset));
            let detail = match (tail, worker_log.as_ref()) {
                (Some(msg), Some((path, _))) => {
                    format!(
                        "trainer worker exited with {exit_status}: {msg} (log: {})",
                        path.display()
                    )
                }
                (None, Some((path, _))) => {
                    format!(
                        "trainer worker exited with {exit_status} (log: {})",
                        path.display()
                    )
                }
                _ => format!("trainer worker exited with {exit_status}"),
            };
            (JobPhase::Failed, detail)
        };
        self.run_detached_finalization(job_id, claim_token, phase, detail)
            .await;
    }

    async fn spawn_post_train_finalization(
        &self,
        store: JobStore,
        job_id: JobId,
        claim_token: Option<String>,
        spec: JobSpec,
        pipeline: distill_core::PostTrainPipeline,
        ctrl: PostTrainControl,
    ) {
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let mesh_llm_bin = self
            .config
            .read()
            .expect("supervisor config lock poisoned")
            .mesh_llm_bin
            .clone();
        let sup = self.clone();
        tokio::spawn(async move {
            let id_for_block = job_id.clone();
            let tok_for_block = claim_token.clone();
            let mut tx_opt = Some(entered_tx);
            let outcome = tokio::task::spawn_blocking(move || {
                crate::post_train::execute_post_train(
                    &store,
                    &id_for_block,
                    tok_for_block.as_deref(),
                    &spec,
                    &pipeline,
                    &mesh_llm_bin,
                    &ctrl.cancel_flag,
                    &ctrl.preempt_flag,
                    move || {
                        if let Some(tx) = tx_opt.take() {
                            let _ = tx.send(());
                        }
                    },
                )
            })
            .await;
            let pending_opt = match outcome {
                Ok(
                    crate::post_train::PostTrainOutcome::AlreadyPersisted
                    | crate::post_train::PostTrainOutcome::Superseded,
                ) => None,
                Ok(crate::post_train::PostTrainOutcome::Preempted { detail }) => {
                    Some(PendingTransition {
                        claim_token,
                        phase: JobPhase::Preempted,
                        detail,
                        promoted_gguf: None,
                        is_rollback: false,
                    })
                }
                Ok(crate::post_train::PostTrainOutcome::PromotedPending { gguf_path, detail }) => {
                    Some(PendingTransition {
                        claim_token,
                        phase: JobPhase::Succeeded,
                        detail,
                        promoted_gguf: Some(gguf_path),
                        is_rollback: false,
                    })
                }
                Ok(crate::post_train::PostTrainOutcome::Completed { detail }) => {
                    Some(PendingTransition {
                        claim_token,
                        phase: JobPhase::Succeeded,
                        detail,
                        promoted_gguf: None,
                        is_rollback: false,
                    })
                }
                Ok(crate::post_train::PostTrainOutcome::RejectedByGate { detail }) => {
                    Some(PendingTransition {
                        claim_token,
                        phase: JobPhase::RejectedByGate,
                        detail,
                        promoted_gguf: None,
                        is_rollback: false,
                    })
                }
                Ok(crate::post_train::PostTrainOutcome::Failed { detail }) => {
                    Some(PendingTransition {
                        claim_token,
                        phase: JobPhase::Failed,
                        detail,
                        promoted_gguf: None,
                        is_rollback: false,
                    })
                }
                Err(join_err) => Some(PendingTransition {
                    claim_token,
                    phase: JobPhase::Failed,
                    detail: format!("post-train task panicked: {join_err}"),
                    promoted_gguf: None,
                    is_rollback: false,
                }),
            };
            if let Some(pending) = pending_opt {
                sup.persist_pending(job_id.clone(), pending).await;
            }
            sup.clear_finalizing(&job_id).await;
        });
        let _ = entered_rx.await;
        self.status_notify.notify_waiters();
    }

    async fn wait_for_admitting_clear(&self, id: &JobId) {
        loop {
            let notified = self.finalizing_notify.notified();
            {
                let guard = self.inner.lock().await;
                if guard.admitting.as_ref() != Some(id) {
                    return;
                }
            }
            notified.await;
        }
    }

    async fn wait_for_finalizing(&self, id: &JobId) {
        loop {
            let notified = self.finalizing_notify.notified();
            let (waiting_on_self, other_ids): (bool, Vec<JobId>) = {
                let guard = self.inner.lock().await;
                if guard.finalizing.is_empty() {
                    return;
                }
                if guard.finalizing.contains(id) {
                    (true, Vec::new())
                } else {
                    (false, guard.finalizing.iter().cloned().collect())
                }
            };
            if waiting_on_self {
                notified.await;
                continue;
            }
            let Ok(store) = self.open_store() else {
                return;
            };
            let all_settled_on_disk = tokio::task::spawn_blocking(move || {
                other_ids.into_iter().all(|fid| {
                    store.load(&fid).is_ok_and(|rec| {
                        rec.phase.is_terminal() || rec.phase == JobPhase::Preempted
                    })
                })
            })
            .await
            .unwrap_or(false);
            if !all_settled_on_disk {
                return;
            }
            notified.await;
        }
    }

    async fn clear_finalizing(&self, id: &JobId) {
        {
            let mut guard = self.inner.lock().await;
            guard.finalizing.remove(id);
            guard.post_train_cancels.remove(id);
        }
        self.finalizing_notify.notify_waiters();
        self.status_notify.notify_waiters();
        self.schedule_auto_resume_if_idle().await;
    }

    async fn clear_admitting(&self) {
        {
            let mut guard = self.inner.lock().await;
            guard.admitting = None;
            guard.cancel_admitting = false;
            guard.saw_started_during_admit = false;
        }
        self.finalizing_notify.notify_waiters();
        self.status_notify.notify_waiters();
        self.schedule_auto_resume_if_idle().await;
    }

    async fn reap_finished_if_any(&self) {
        let finished = {
            let mut guard = self.inner.lock().await;
            Self::take_finished_locked(&mut guard)
        };
        if let Some(exited) = finished {
            self.finalize_exited_worker(exited).await;
        }
    }

    /// Apply initial `InferenceObservationSnapshot` and preempt if host is already busy.
    pub async fn apply_observation_snapshot(&self, snap: &proto::InferenceObservationSnapshot) {
        self.reap_finished_if_any().await;
        let (should_preempt, became_idle) = {
            let mut guard = self.inner.lock().await;
            guard.observation_state = "subscribed".to_string();
            guard.freshness = ObservationFreshness::Live;
            guard.active_inferences = snap.active.iter().map(|a| a.execution_id).collect();
            guard.auto_resume_generation = guard.auto_resume_generation.wrapping_add(1);
            if !guard.active_inferences.is_empty() {
                guard.saw_started_during_admit = true;
            }
            let has_auto_serve = guard.post_train_cancels.values().any(|c| c.auto_serve);
            let preempt = !guard.active_inferences.is_empty()
                && guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && (guard.running.is_some() || has_auto_serve);
            (preempt, guard.active_inferences.is_empty())
        };
        self.snapshot_notify.notify_waiters();
        self.status_notify.notify_waiters();
        if should_preempt {
            let _ = self
                .preempt_active("host snapshot reported active local inference")
                .await;
        } else if became_idle {
            self.schedule_auto_resume_if_idle().await;
        }
    }

    /// Apply an incremental `InferenceObservationBatch` and preempt immediately on `Started`.
    pub async fn apply_observation_batch(&self, batch: proto::InferenceObservationBatch) {
        self.reap_finished_if_any().await;
        let has_resync = batch.resync.is_some();
        let (should_preempt, check_idle_resume) = {
            let mut guard = self.inner.lock().await;
            let was_busy = !guard.active_inferences.is_empty();
            guard.freshness = ObservationFreshness::Live;
            if let Some(resync) = &batch.resync {
                guard.active_inferences = resync.active.iter().map(|a| a.execution_id).collect();
            }
            let mut saw_started = false;
            for ev in batch.events {
                use proto::inference_observation_event::Kind;
                match ev.kind {
                    Some(Kind::Started(_)) => {
                        saw_started = true;
                        guard.active_inferences.insert(ev.execution_id);
                    }
                    Some(Kind::Ended(_)) => {
                        guard.active_inferences.remove(&ev.execution_id);
                    }
                    _ => {}
                }
            }
            if saw_started || !guard.active_inferences.is_empty() {
                guard.saw_started_during_admit = true;
                guard.auto_resume_generation = guard.auto_resume_generation.wrapping_add(1);
            }
            let has_auto_serve = guard.post_train_cancels.values().any(|c| c.auto_serve);
            let preempt = (saw_started || !guard.active_inferences.is_empty())
                && guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && (guard.running.is_some() || has_auto_serve);
            let may_resume =
                (was_busy || saw_started || has_resync) && guard.active_inferences.is_empty();
            (preempt, may_resume)
        };
        self.status_notify.notify_waiters();
        if should_preempt {
            let _ = self
                .preempt_active("preempted immediately for incoming local inference")
                .await;
        }
        if check_idle_resume {
            self.schedule_auto_resume_if_idle().await;
        }
    }

    /// Inspect current idle-GPU and active-worker status, reaping exited workers cleanly.
    pub async fn status(&self) -> SupervisorStatus {
        self.reap_finished_if_any().await;
        let guard = self.inner.lock().await;
        let observation_ready = guard.freshness != ObservationFreshness::AwaitingSnapshot
            || guard.preempt_policy == PreemptPolicy::AllowConcurrent;
        SupervisorStatus {
            observation_state: guard.observation_state.clone(),
            active_inference_count: guard.active_inferences.len(),
            idle_gpu: observation_ready
                && guard.active_inferences.is_empty()
                && guard.running.is_none()
                && guard.admitting.is_none()
                && guard.finalizing.is_empty(),
            active_job_id: guard.running.as_ref().map(|w| w.job_id.clone()),
            active_worker_pid: guard.running.as_ref().and_then(|w| w.pid),
            preemptions_total: guard.preemptions_total,
            preempt_policy: guard.preempt_policy,
            auto_resume_idle_secs: guard
                .auto_resume_cooldown
                .map_or(0, |d| d.as_secs().max(u64::from(!d.is_zero()))),
        }
    }

    /// Wait until an active job exits and its final [`JobRecord`] transition is durably persisted.
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError`] if persisting or loading the completed job record fails.
    pub async fn wait_until_settled(&self, id: &JobId) -> Result<JobRecord, SupervisorError> {
        loop {
            self.reap_finished_if_any().await;
            self.wait_for_finalizing(id).await;
            let pending = {
                let guard = self.inner.lock().await;
                let still_active = guard.running.as_ref().is_some_and(|w| &w.job_id == id)
                    || guard.admitting.as_ref() == Some(id)
                    || guard.finalizing.contains(id);
                if still_active {
                    None
                } else {
                    Some(guard.pending_completions.get(id).cloned())
                }
            };
            match pending {
                None => tokio::time::sleep(Duration::from_millis(100)).await,
                Some(Some(pending_tx)) => {
                    match self.try_persist_pending(id.clone(), pending_tx).await {
                        Ok(rec) => {
                            let mut guard = self.inner.lock().await;
                            guard.pending_completions.remove(id);
                            return Ok(rec);
                        }
                        Err(JobError::InvalidTransition { .. }) => {
                            let mut guard = self.inner.lock().await;
                            guard.pending_completions.remove(id);
                            drop(guard);
                            let store = self.open_store()?;
                            return Ok(store.load(id)?);
                        }
                        Err(err) => return Err(SupervisorError::Job(err)),
                    }
                }
                Some(None) => {
                    let store = self.open_store()?;
                    return Ok(store.load(id)?);
                }
            }
        }
    }

    /// Preempt any running GPU trainer worker (or ephemeral `auto_serve` GGUF evaluator),
    /// reclaiming 100% of VRAM and CUDA context.
    pub async fn preempt_active(&self, reason: &str) -> Option<JobId> {
        self.reap_finished_if_any().await;
        let (worker_opt, auto_serve_preempted) = loop {
            let mut guard = self.inner.lock().await;
            if let Some(exited) = Self::take_finished_locked(&mut guard) {
                drop(guard);
                self.finalize_exited_worker(exited).await;
                // Re-check immediately so a newly-started `auto_serve` post-train pipeline is
                // also preempted instead of holding VRAM during incoming host inference.
                continue;
            }
            if let Some(w) = guard.running.take() {
                guard.preemptions_total += 1;
                guard.auto_resume_deferred.remove(&w.job_id);
                guard.finalizing.insert(w.job_id.clone());
                break (Some(w), None);
            } else if let Some((jid, ctrl)) = guard
                .post_train_cancels
                .iter()
                .find(|(_, c)| c.auto_serve && !c.preempt_flag.load(Ordering::Relaxed))
                .map(|(k, v)| (k.clone(), v.clone()))
            {
                guard.preemptions_total += 1;
                guard.auto_resume_deferred.remove(&jid);
                ctrl.preempt_flag.store(true, Ordering::SeqCst);
                ctrl.cancel_flag.store(true, Ordering::SeqCst);
                break (None, Some(jid));
            }
            break (None, None);
        };
        if let Some(jid) = auto_serve_preempted {
            self.wait_for_finalizing(&jid).await;
            self.status_notify.notify_waiters();
            return Some(jid);
        }
        let worker = worker_opt?;
        let job_id = worker.job_id;
        let claim_token = worker.claim_token;
        let pid = worker.pid;
        let child = worker.child;
        let reason_owned = reason.to_string();
        let sup = self.clone();
        let handle = tokio::spawn(async move {
            reap_process_group(pid, child).await;
            sup.persist_pending(
                job_id.clone(),
                PendingTransition {
                    claim_token,
                    phase: JobPhase::Preempted,
                    detail: reason_owned,
                    promoted_gguf: None,
                    is_rollback: false,
                },
            )
            .await;
            sup.clear_finalizing(&job_id).await;
            job_id
        });
        handle.await.ok()
    }

    /// Cancel a planned or actively running job (`tasks/cancel` / `mesh-distill job cancel`).
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError`] if the job does not exist or is already terminal.
    pub async fn cancel(&self, id: &JobId) -> Result<JobRecord, SupervisorError> {
        self.reap_finished_if_any().await;
        let post_cancel_ctrl = {
            let mut guard = self.inner.lock().await;
            guard.auto_resume_deferred.remove(id);
            guard.post_train_cancels.get(id).cloned()
        };
        if let Some(ctrl) = post_cancel_ctrl {
            ctrl.cancel_flag.store(true, Ordering::SeqCst);
            if let Ok(store) = self.open_store() {
                let id_req = id.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    store.request_cancel(
                        &id_req,
                        Some("cancellation requested by operator".to_string()),
                    )
                })
                .await;
            }
        }
        self.wait_for_finalizing(id).await;
        let (active_match, was_admitting) = {
            let mut guard = self.inner.lock().await;
            if let Some(exited) = Self::take_finished_locked(&mut guard) {
                if exited.job_id == *id
                    && let Some(ctrl) = &exited.post_train_ctrl
                {
                    ctrl.cancel_flag.store(true, Ordering::SeqCst);
                }
                let matched_id = exited.job_id == *id;
                drop(guard);
                if matched_id && let Ok(store) = self.open_store() {
                    let id_req = id.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        store.request_cancel(
                            &id_req,
                            Some("cancellation requested by operator".to_string()),
                        )
                    })
                    .await;
                }
                self.finalize_exited_worker(exited).await;
                self.wait_for_finalizing(id).await;
                (None, false)
            } else {
                let admitting_self = guard.admitting.as_ref() == Some(id);
                if admitting_self {
                    guard.cancel_admitting = true;
                }
                let active = if guard.running.as_ref().is_some_and(|w| &w.job_id == id) {
                    guard.finalizing.insert(id.clone());
                    guard.running.take()
                } else {
                    None
                };
                (active, admitting_self)
            }
        };
        if was_admitting {
            self.wait_for_admitting_clear(id).await;
        }
        let had_active = active_match.is_some();
        if let Some(worker) = active_match {
            reap_process_group(worker.pid, worker.child).await;
        }
        let store_res = self.open_store();
        let store = match store_res {
            Ok(st) => st,
            Err(err) => {
                if had_active {
                    self.clear_finalizing(id).await;
                }
                return Err(SupervisorError::Job(err));
            }
        };
        let id_cloned = id.clone();
        let transition_res = tokio::task::spawn_blocking(move || {
            store.transition(
                &id_cloned,
                JobPhase::Cancelled,
                Some("cancelled by operator".to_string()),
            )
        })
        .await;
        if had_active {
            self.clear_finalizing(id).await;
        }
        let rec = transition_res.map_err(|err| {
            SupervisorError::Job(JobError::Io {
                path: id.to_string(),
                source: std::io::Error::other(err.to_string()),
            })
        })??;
        Ok(rec)
    }

    /// Reap any active worker and wait for all in-flight admissions and finalizations to settle.
    pub async fn shutdown(&self) {
        {
            let mut guard = self.inner.lock().await;
            guard.shutting_down = true;
            guard.auto_resume_generation = guard.auto_resume_generation.wrapping_add(1);
            for ctrl in guard.post_train_cancels.values() {
                ctrl.cancel_flag.store(true, Ordering::SeqCst);
            }
        }
        let _ = self.preempt_active("plugin shutting down").await;
        loop {
            let notified = self.finalizing_notify.notified();
            {
                let guard = self.inner.lock().await;
                if guard.finalizing.is_empty()
                    && guard.running.is_none()
                    && guard.admitting.is_none()
                {
                    return;
                }
            }
            notified.await;
        }
    }

    async fn wait_for_initial_snapshot_if_needed(&self) -> Result<(), SupervisorError> {
        let deadline = Instant::now() + INITIAL_SNAPSHOT_WAIT;
        loop {
            let notified = self.snapshot_notify.notified();
            {
                let guard = self.inner.lock().await;
                if guard.preempt_policy != PreemptPolicy::PreemptOnInference
                    || guard.freshness != ObservationFreshness::AwaitingSnapshot
                {
                    return Ok(());
                }
                if guard.observation_state != "subscribing" || Instant::now() >= deadline {
                    return Err(SupervisorError::ObservationUnavailable {
                        state: guard.observation_state.clone(),
                    });
                }
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || tokio::time::timeout(remaining, notified).await.is_err() {
                let guard = self.inner.lock().await;
                if guard.preempt_policy == PreemptPolicy::PreemptOnInference
                    && guard.freshness == ObservationFreshness::AwaitingSnapshot
                {
                    return Err(SupervisorError::ObservationUnavailable {
                        state: guard.observation_state.clone(),
                    });
                }
                return Ok(());
            }
        }
    }

    async fn spawn_isolated_worker(
        &self,
        record: &JobRecord,
    ) -> Result<(Option<u32>, Child, Option<(PathBuf, u64)>), SupervisorError> {
        let (configured_python, configured_script) = {
            let cfg = self.config.read().expect("supervisor config lock poisoned");
            (cfg.worker_python.clone(), cfg.worker_script.clone())
        };
        let worker_python = resolve_effective_worker_python(&configured_python);
        let worker_script = resolve_worker_script_path(&configured_script);
        let command_summary = format!(
            "{} -I -- {}",
            worker_python.display(),
            worker_script.display()
        );
        let (stderr_cfg, worker_log) = match open_worker_log(&record.spec.output_dir, &record.id) {
            Ok((file, path, offset)) => (Stdio::from(file), Some((path, offset))),
            Err(err) => {
                tracing::warn!(
                    "failed opening worker log under {}: {err}; inheriting stderr",
                    record.spec.output_dir.display()
                );
                (Stdio::inherit(), None)
            }
        };
        let mut cmd = Command::new(&worker_python);
        cmd.arg("-I")
            .arg("--")
            .arg(&worker_script)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(stderr_cfg)
            .kill_on_drop(true);

        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        let mut child = cmd.spawn().map_err(|source| SupervisorError::WorkerSpawn {
            command: command_summary.clone(),
            source,
        })?;
        let pid = child.id();

        if let Some(mut stdin) = child.stdin.take() {
            let env = WorkerJobEnvelope {
                job_id: record.id.as_str().to_string(),
                spec: record.spec.clone(),
            };
            let mut line = serde_json::to_vec(&env)?;
            line.push(b'\n');
            if let Err(source) = stdin.write_all(&line).await {
                reap_process_group(pid, child).await;
                return Err(SupervisorError::WorkerSpawn {
                    command: command_summary,
                    source,
                });
            }
            if let Err(source) = stdin.flush().await {
                reap_process_group(pid, child).await;
                return Err(SupervisorError::WorkerSpawn {
                    command: command_summary,
                    source,
                });
            }
        }
        Ok((pid, child, worker_log))
    }

    async fn cleanup_failed_launch(
        &self,
        job_id: JobId,
        claim_token: Option<String>,
        prev_phase: JobPhase,
        child_opt: Option<(Option<u32>, Child)>,
        detail: String,
    ) {
        let sup = self.clone();
        let handle = tokio::spawn(async move {
            if let Some((pid, child)) = child_opt {
                reap_process_group(pid, child).await;
            }
            sup.persist_pending(
                job_id,
                PendingTransition {
                    claim_token,
                    phase: prev_phase,
                    detail,
                    promoted_gguf: None,
                    is_rollback: true,
                },
            )
            .await;
            sup.clear_admitting().await;
        });
        let _ = handle.await;
    }

    /// Admit and spawn an isolated GPU worker subprocess for `id` if the local GPU is idle.
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError`] if local inference is active, another job is running, or worker spawn fails.
    pub async fn start_job(&self, id: &JobId) -> Result<JobRecord, SupervisorError> {
        self.start_job_internal(id, None).await
    }

    async fn start_job_internal(
        &self,
        id: &JobId,
        expected_auto_gen: Option<u64>,
    ) -> Result<JobRecord, SupervisorError> {
        self.reap_finished_if_any().await;
        self.wait_for_finalizing(id).await;
        self.wait_for_initial_snapshot_if_needed().await?;
        self.reserve_admission_slot(id, expected_auto_gen).await?;

        let store = match self.open_store() {
            Ok(st) => st,
            Err(err) => {
                self.clear_admitting().await;
                return Err(SupervisorError::Job(err));
            }
        };
        if let Some(reconciled) = Self::reconcile_before_start(&store, id).await {
            self.clear_admitting().await;
            if reconciled.phase == JobPhase::Cancelled {
                return Err(SupervisorError::InvalidStartPhase {
                    id: reconciled.id,
                    phase: reconciled.phase,
                });
            }
            return Ok(reconciled);
        }

        let (claimed, prev_phase) = self.claim_startable_job(&store, id).await?;
        let claim_token = claimed.claim_token.clone();
        self.register_owner_or_rollback(&store, &claimed.id, claim_token.as_deref(), prev_phase)
            .await?;

        let (pid, child, worker_log) = match self.spawn_isolated_worker(&claimed).await {
            Ok(pair) => pair,
            Err(err) => {
                let detail = format!("worker spawn failed: {err}");
                self.cleanup_failed_launch(claimed.id, claim_token, prev_phase, None, detail)
                    .await;
                return Err(err);
            }
        };

        let start_marker = pid.and_then(probe_worker_start_marker);
        let rec_id = claimed.id.clone();
        let tok_for_reg = claim_token.clone().unwrap_or_default();
        let updated_res = tokio::task::spawn_blocking(move || {
            store.register_worker_for_claim(&rec_id, &tok_for_reg, pid, start_marker)
        })
        .await;
        let updated = match updated_res {
            Ok(Ok(u)) => u,
            Ok(Err(JobError::NotStartable { id: jid, phase })) => {
                self.cleanup_failed_launch(
                    claimed.id,
                    claim_token,
                    prev_phase,
                    Some((pid, child)),
                    format!("worker launch superseded by {phase}"),
                )
                .await;
                return Err(SupervisorError::InvalidStartPhase { id: jid, phase });
            }
            Ok(Err(err)) => {
                self.cleanup_failed_launch(
                    claimed.id,
                    claim_token,
                    prev_phase,
                    Some((pid, child)),
                    format!("worker registration failed: {err}"),
                )
                .await;
                return Err(SupervisorError::Job(err));
            }
            Err(join_err) => {
                let err = JobError::Io {
                    path: claimed.id.to_string(),
                    source: std::io::Error::other(join_err.to_string()),
                };
                self.cleanup_failed_launch(
                    claimed.id,
                    claim_token,
                    prev_phase,
                    Some((pid, child)),
                    format!("worker registration join failed: {err}"),
                )
                .await;
                return Err(SupervisorError::Job(err));
            }
        };

        self.publish_or_abort_admitted(
            claimed.id,
            claim_token,
            prev_phase,
            pid,
            child,
            worker_log,
            updated,
        )
        .await
    }

    async fn reconcile_abandoned_cancels(store: &JobStore, records: &[JobRecord]) {
        let abandoned_cancels: Vec<JobId> = records
            .iter()
            .filter(|r| {
                r.phase.is_running()
                    && r.cancel_requested
                    && !is_recorded_worker_live(r.worker_pgid, r.worker_start_marker.as_deref())
                    && !is_recorded_worker_live(r.owner_pid, r.owner_start_marker.as_deref())
            })
            .map(|r| r.id.clone())
            .collect();
        if abandoned_cancels.is_empty() {
            return;
        }
        let store_for_cancel = store.clone();
        let _ = tokio::task::spawn_blocking(move || {
            for jid in abandoned_cancels {
                let _ = store_for_cancel.reconcile_abandoned_cancel_with_liveness(
                    &jid,
                    "reconciled interrupted cancellation after owner/worker exit".to_string(),
                    is_recorded_worker_live,
                );
            }
        })
        .await;
    }

    async fn reconcile_before_start(store: &JobStore, id: &JobId) -> Option<JobRecord> {
        let id_for_reconcile = id.clone();
        let store_for_reconcile = store.clone();
        tokio::task::spawn_blocking(move || {
            if let Some(cancelled) = store_for_reconcile.reconcile_abandoned_cancel_with_liveness(
                &id_for_reconcile,
                "reconciled interrupted cancellation after owner/worker exit".to_string(),
                is_recorded_worker_live,
            )? {
                return Ok::<Option<JobRecord>, JobError>(Some(cancelled));
            }
            let existing = store_for_reconcile.load(&id_for_reconcile)?;
            crate::post_train::try_reconcile_abandoned_post_train(&store_for_reconcile, &existing)
        })
        .await
        .ok()
        .and_then(Result::ok)
        .flatten()
    }

    async fn register_owner_or_rollback(
        &self,
        store: &JobStore,
        id: &JobId,
        claim_token: Option<&str>,
        prev_phase: JobPhase,
    ) -> Result<(), SupervisorError> {
        let Some(tok) = claim_token.map(str::to_string) else {
            return Ok(());
        };
        let claim_token_owned = Some(tok.clone());
        let store_for_owner = store.clone();
        let id_for_owner = id.clone();
        let owner_res = tokio::task::spawn_blocking(move || {
            let owner_pid = std::process::id();
            store_for_owner.register_owner_for_claim(
                &id_for_owner,
                &tok,
                Some(owner_pid),
                probe_worker_start_marker(owner_pid),
            )
        })
        .await;
        match owner_res {
            Ok(Ok(_)) => Ok(()),
            Ok(Err(JobError::NotStartable { id: jid, phase })) => {
                self.cleanup_failed_launch(
                    id.clone(),
                    claim_token_owned,
                    prev_phase,
                    None,
                    format!("owner registration superseded by {phase}"),
                )
                .await;
                Err(SupervisorError::InvalidStartPhase { id: jid, phase })
            }
            Ok(Err(err)) => {
                self.cleanup_failed_launch(
                    id.clone(),
                    claim_token_owned,
                    prev_phase,
                    None,
                    format!("owner registration failed: {err}"),
                )
                .await;
                Err(SupervisorError::Job(err))
            }
            Err(join_err) => {
                let err = JobError::Io {
                    path: id.to_string(),
                    source: std::io::Error::other(join_err.to_string()),
                };
                self.cleanup_failed_launch(
                    id.clone(),
                    claim_token_owned,
                    prev_phase,
                    None,
                    format!("owner registration join failed: {err}"),
                )
                .await;
                Err(SupervisorError::Job(err))
            }
        }
    }

    async fn claim_startable_job(
        &self,
        store: &JobStore,
        id: &JobId,
    ) -> Result<(JobRecord, JobPhase), SupervisorError> {
        let id_for_claim = id.clone();
        let store_for_claim = store.clone();
        let claim_res = tokio::task::spawn_blocking(move || {
            store_for_claim.claim_for_run_with_liveness(
                &id_for_claim,
                Some("claiming job for isolated worker launch".to_string()),
                is_recorded_worker_live,
            )
        })
        .await;
        match claim_res {
            Ok(Ok(pair)) => Ok(pair),
            Ok(Err(JobError::NotStartable { id: jid, phase })) => {
                self.clear_admitting().await;
                Err(SupervisorError::InvalidStartPhase { id: jid, phase })
            }
            Ok(Err(err)) => {
                self.clear_admitting().await;
                Err(SupervisorError::Job(err))
            }
            Err(join_err) => {
                self.clear_admitting().await;
                Err(SupervisorError::Job(JobError::Io {
                    path: id.to_string(),
                    source: std::io::Error::other(join_err.to_string()),
                }))
            }
        }
    }

    async fn reserve_admission_slot(
        &self,
        id: &JobId,
        expected_auto_gen: Option<u64>,
    ) -> Result<(), SupervisorError> {
        let mut guard = self.inner.lock().await;
        if guard.shutting_down {
            return Err(SupervisorError::Busy {
                detail: "supervisor shutting down".to_string(),
            });
        }
        if let Some(exp_gen) = expected_auto_gen {
            if guard.auto_resume_cooldown.is_none() || guard.auto_resume_generation != exp_gen {
                return Err(SupervisorError::Busy {
                    detail: "superseded auto-resume generation".to_string(),
                });
            }
        } else {
            guard.auto_resume_deferred.remove(id);
        }
        if guard.preempt_policy == PreemptPolicy::PreemptOnInference {
            if guard.freshness == ObservationFreshness::AwaitingSnapshot {
                return Err(SupervisorError::ObservationUnavailable {
                    state: guard.observation_state.clone(),
                });
            }
            if !guard.active_inferences.is_empty() {
                return Err(SupervisorError::AdmissionDenied {
                    active_inferences: guard.active_inferences.len(),
                });
            }
        }
        if let Some(existing) = &guard.running {
            return Err(SupervisorError::Busy {
                detail: existing.job_id.to_string(),
            });
        }
        if let Some(admitting_id) = &guard.admitting {
            return Err(SupervisorError::Busy {
                detail: format!("{admitting_id} (spawning)"),
            });
        }
        if let Some(reaping_id) = guard.finalizing.iter().next() {
            return Err(SupervisorError::Busy {
                detail: format!("{reaping_id} (reaping)"),
            });
        }
        guard.admitting = Some(id.clone());
        guard.cancel_admitting = false;
        guard.saw_started_during_admit = false;
        guard.auto_resume_generation = guard.auto_resume_generation.wrapping_add(1);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal admission completion transfers ownership of spawned worker, log cursor, and claim metadata"
    )]
    async fn publish_or_abort_admitted(
        &self,
        job_id: JobId,
        claim_token: Option<String>,
        prev_phase: JobPhase,
        pid: Option<u32>,
        child: Child,
        worker_log: Option<(PathBuf, u64)>,
        updated: JobRecord,
    ) -> Result<JobRecord, SupervisorError> {
        let outcome = {
            let mut guard = self.inner.lock().await;
            let was_cancelled = guard.cancel_admitting;
            let is_shutting_down = guard.shutting_down;
            let saw_started = guard.saw_started_during_admit;
            if was_cancelled {
                AdmitOutcome::Cancelled(child)
            } else if is_shutting_down {
                AdmitOutcome::ShuttingDown(child)
            } else if guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && (saw_started
                    || !guard.active_inferences.is_empty()
                    || guard.freshness == ObservationFreshness::AwaitingSnapshot)
            {
                guard.admitting = None;
                guard.cancel_admitting = false;
                guard.saw_started_during_admit = false;
                guard.preemptions_total += 1;
                guard.finalizing.insert(job_id.clone());
                AdmitOutcome::Preempted(guard.active_inferences.len().max(1), child)
            } else {
                guard.admitting = None;
                guard.cancel_admitting = false;
                guard.saw_started_during_admit = false;
                guard.running = Some(RunningWorker {
                    job_id: job_id.clone(),
                    claim_token: claim_token.clone(),
                    spec: updated.spec.clone(),
                    pid,
                    child,
                    worker_log,
                });
                AdmitOutcome::Published
            }
        };

        match outcome {
            AdmitOutcome::Published => {
                self.finalizing_notify.notify_waiters();
                self.status_notify.notify_waiters();
                Self::spawn_worker_exit_watcher(self.clone(), job_id);
                Ok(updated)
            }
            AdmitOutcome::Cancelled(raced_child) => {
                reap_process_group(pid, raced_child).await;
                self.clear_admitting().await;
                Err(SupervisorError::Job(JobError::InvalidTransition {
                    id: job_id,
                    from: JobPhase::Cancelled,
                    to: JobPhase::RunningSft,
                }))
            }
            AdmitOutcome::ShuttingDown(raced_child) => {
                self.cleanup_failed_launch(
                    job_id,
                    claim_token,
                    prev_phase,
                    Some((pid, raced_child)),
                    "worker launch aborted during supervisor shutdown".to_string(),
                )
                .await;
                Err(SupervisorError::Busy {
                    detail: "supervisor shutting down".to_string(),
                })
            }
            AdmitOutcome::Preempted(active_inferences, raced_child) => {
                let sup = self.clone();
                let handle = tokio::spawn(async move {
                    reap_process_group(pid, raced_child).await;
                    sup.persist_pending(
                        job_id.clone(),
                        PendingTransition {
                            claim_token,
                            phase: JobPhase::Preempted,
                            detail: "preempted immediately for concurrent local inference"
                                .to_string(),
                            promoted_gguf: None,
                            is_rollback: false,
                        },
                    )
                    .await;
                    sup.clear_finalizing(&job_id).await;
                });
                let _ = handle.await;
                Err(SupervisorError::AdmissionDenied { active_inferences })
            }
        }
    }
}

enum AdmitOutcome {
    Published,
    Cancelled(Child),
    ShuttingDown(Child),
    Preempted(usize, Child),
}

fn parse_nonempty_path(raw: Option<String>, key: &str) -> Result<Option<PathBuf>, String> {
    match raw {
        Some(val) => {
            if val.trim().is_empty() {
                return Err(format!("plugin setting `{key}` cannot be empty"));
            }
            Ok(Some(PathBuf::from(val)))
        }
        None => Ok(None),
    }
}
