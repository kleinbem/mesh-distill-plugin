//! Process-isolated GPU trainer coordinator (`WorkerCoordinator` pattern) with
//! instant `local_inference_observation.v1` process-group preemption (`0 MB` idle VRAM).

use std::collections::BTreeSet;
use std::fmt;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use distill_core::{JobError, JobId, JobPhase, JobRecord, JobSpec, JobStore};
use mesh_llm_plugin::proto;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

const REAP_TIMEOUT: Duration = Duration::from_secs(3);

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
}

#[derive(Debug, Clone)]
struct RuntimeConfig {
    jobs_dir: PathBuf,
    store: Option<JobStore>,
    worker_python: PathBuf,
    worker_script: PathBuf,
}

struct RunningWorker {
    job_id: JobId,
    pid: Option<u32>,
    child: Child,
}

struct SupervisorInner {
    observation_state: String,
    active_inferences: BTreeSet<u64>,
    running: Option<RunningWorker>,
    admitting: Option<JobId>,
    finalizing: BTreeSet<JobId>,
    cancel_admitting: bool,
    preemptions_total: u64,
    preempt_policy: PreemptPolicy,
}

/// Coordinates isolated GPU training subprocesses against live Mesh-LLM inference activity.
#[derive(Clone)]
pub struct TrainerSupervisor {
    config: Arc<RwLock<RuntimeConfig>>,
    inner: Arc<Mutex<SupervisorInner>>,
    finalizing_notify: Arc<tokio::sync::Notify>,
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
            },
            preempt_policy,
        )
    }

    fn with_config(cfg: RuntimeConfig, preempt_policy: PreemptPolicy) -> Self {
        Self {
            config: Arc::new(RwLock::new(cfg)),
            inner: Arc::new(Mutex::new(SupervisorInner {
                observation_state: "unsubscribed".to_string(),
                active_inferences: BTreeSet::new(),
                running: None,
                admitting: None,
                finalizing: BTreeSet::new(),
                cancel_admitting: false,
                preemptions_total: 0,
                preempt_policy,
            })),
            finalizing_notify: Arc::new(tokio::sync::Notify::new()),
        }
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
            let dir = raw_dir.trim();
            if dir.is_empty() {
                return Err("plugin setting `jobs_dir` cannot be empty".to_string());
            }
            Some(PathBuf::from(dir))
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
        Ok(())
    }

    /// Update the human-readable observation subscription state.
    pub async fn set_observation_state(&self, state: impl Into<String>) {
        let mut guard = self.inner.lock().await;
        guard.observation_state = state.into();
    }

    async fn persist_transition(&self, id: JobId, phase: JobPhase, detail: String) {
        let store = match self.open_store() {
            Ok(st) => st,
            Err(err) => {
                tracing::error!("failed opening job store for transition to {phase}: {err}");
                return;
            }
        };
        match tokio::task::spawn_blocking(move || store.transition(&id, phase, Some(detail))).await
        {
            Ok(Ok(_)) => {}
            Ok(Err(err)) => {
                tracing::error!("failed persisting job transition to {phase}: {err}");
            }
            Err(err) => {
                tracing::error!("job transition task panicked: {err}");
            }
        }
    }

    fn take_finished_locked(
        guard: &mut SupervisorInner,
    ) -> Option<(JobId, std::process::ExitStatus)> {
        let finished_status = guard
            .running
            .as_mut()
            .and_then(|w| w.child.try_wait().ok().flatten())?;
        let done = guard.running.take()?;
        guard.finalizing.insert(done.job_id.clone());
        Some((done.job_id, finished_status))
    }

    async fn finalize_exited_worker(&self, job_id: JobId, exit_status: std::process::ExitStatus) {
        let (phase, detail) = if exit_status.success() {
            (
                JobPhase::Succeeded,
                "isolated trainer worker completed".to_string(),
            )
        } else {
            (
                JobPhase::Failed,
                format!("trainer worker exited with {exit_status}"),
            )
        };
        self.persist_transition(job_id.clone(), phase, detail).await;
        self.clear_finalizing(&job_id).await;
    }

    async fn wait_for_finalizing(&self, id: &JobId) {
        loop {
            let notified = self.finalizing_notify.notified();
            {
                let guard = self.inner.lock().await;
                if !guard.finalizing.contains(id) {
                    return;
                }
            }
            notified.await;
        }
    }

    async fn clear_finalizing(&self, id: &JobId) {
        {
            let mut guard = self.inner.lock().await;
            guard.finalizing.remove(id);
        }
        self.finalizing_notify.notify_waiters();
    }

    async fn reap_finished_if_any(&self) {
        let finished = {
            let mut guard = self.inner.lock().await;
            Self::take_finished_locked(&mut guard)
        };
        if let Some((job_id, exit_status)) = finished {
            self.finalize_exited_worker(job_id, exit_status).await;
        }
    }

    /// Apply initial `InferenceObservationSnapshot` and preempt if host is already busy.
    pub async fn apply_observation_snapshot(&self, snap: &proto::InferenceObservationSnapshot) {
        self.reap_finished_if_any().await;
        let should_preempt = {
            let mut guard = self.inner.lock().await;
            guard.observation_state = "subscribed".to_string();
            guard.active_inferences = snap.active.iter().map(|a| a.execution_id).collect();
            !guard.active_inferences.is_empty()
                && guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && guard.running.is_some()
        };
        if should_preempt {
            let _ = self
                .preempt_active("host snapshot reported active local inference")
                .await;
        }
    }

    /// Apply an incremental `InferenceObservationBatch` and preempt immediately on `Started`.
    pub async fn apply_observation_batch(&self, batch: proto::InferenceObservationBatch) {
        self.reap_finished_if_any().await;
        let should_preempt = {
            let mut guard = self.inner.lock().await;
            if let Some(resync) = &batch.resync {
                guard.active_inferences = resync.active.iter().map(|a| a.execution_id).collect();
            }
            for ev in batch.events {
                use proto::inference_observation_event::Kind;
                match ev.kind {
                    Some(Kind::Started(_)) => {
                        guard.active_inferences.insert(ev.execution_id);
                    }
                    Some(Kind::Ended(_)) => {
                        guard.active_inferences.remove(&ev.execution_id);
                    }
                    _ => {}
                }
            }
            !guard.active_inferences.is_empty()
                && guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && guard.running.is_some()
        };
        if should_preempt {
            let _ = self
                .preempt_active("preempted immediately for incoming local inference")
                .await;
        }
    }

    /// Inspect current idle-GPU and active-worker status, reaping exited workers cleanly.
    pub async fn status(&self) -> SupervisorStatus {
        self.reap_finished_if_any().await;
        let guard = self.inner.lock().await;
        SupervisorStatus {
            observation_state: guard.observation_state.clone(),
            active_inference_count: guard.active_inferences.len(),
            idle_gpu: guard.active_inferences.is_empty()
                && guard.running.is_none()
                && guard.admitting.is_none()
                && guard.finalizing.is_empty(),
            active_job_id: guard.running.as_ref().map(|w| w.job_id.clone()),
            active_worker_pid: guard.running.as_ref().and_then(|w| w.pid),
            preemptions_total: guard.preemptions_total,
            preempt_policy: guard.preempt_policy,
        }
    }

    /// Preempt any running GPU trainer worker, reclaiming 100% of VRAM and CUDA context.
    pub async fn preempt_active(&self, reason: &str) -> Option<JobId> {
        self.reap_finished_if_any().await;
        let worker = {
            let mut guard = self.inner.lock().await;
            if let Some((job_id, exit_status)) = Self::take_finished_locked(&mut guard) {
                drop(guard);
                self.finalize_exited_worker(job_id, exit_status).await;
                return None;
            }
            let w = guard.running.take()?;
            guard.preemptions_total += 1;
            guard.finalizing.insert(w.job_id.clone());
            w
        };
        reap_process_group(worker.pid, worker.child).await;
        self.persist_transition(
            worker.job_id.clone(),
            JobPhase::Preempted,
            reason.to_string(),
        )
        .await;
        self.clear_finalizing(&worker.job_id).await;
        Some(worker.job_id)
    }

    /// Cancel a planned or actively running job (`tasks/cancel` / `mesh-distill job cancel`).
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError`] if the job does not exist or is already terminal.
    pub async fn cancel(&self, id: &JobId) -> Result<JobRecord, SupervisorError> {
        self.reap_finished_if_any().await;
        self.wait_for_finalizing(id).await;
        let active_match = {
            let mut guard = self.inner.lock().await;
            if let Some((fin_id, exit_status)) = Self::take_finished_locked(&mut guard) {
                drop(guard);
                self.finalize_exited_worker(fin_id, exit_status).await;
                self.wait_for_finalizing(id).await;
                None
            } else {
                if guard.admitting.as_ref() == Some(id) {
                    guard.cancel_admitting = true;
                }
                if guard.running.as_ref().is_some_and(|w| &w.job_id == id) {
                    guard.running.take()
                } else {
                    None
                }
            }
        };
        if let Some(worker) = active_match {
            reap_process_group(worker.pid, worker.child).await;
        }
        let store = self.open_store()?;
        let id_cloned = id.clone();
        let rec = tokio::task::spawn_blocking(move || {
            store.transition(
                &id_cloned,
                JobPhase::Cancelled,
                Some("cancelled by operator".to_string()),
            )
        })
        .await
        .map_err(|err| {
            SupervisorError::Job(JobError::Io {
                path: id.to_string(),
                source: std::io::Error::other(err.to_string()),
            })
        })??;
        Ok(rec)
    }

    /// Reap any active worker during plugin/CLI shutdown.
    pub async fn shutdown(&self) {
        let _ = self.preempt_active("plugin shutting down").await;
    }

    async fn spawn_isolated_worker(
        &self,
        record: &JobRecord,
    ) -> Result<(Option<u32>, Child), SupervisorError> {
        let (worker_python, worker_script) = {
            let cfg = self.config.read().expect("supervisor config lock poisoned");
            (cfg.worker_python.clone(), cfg.worker_script.clone())
        };
        let command_summary = format!("{} {}", worker_python.display(), worker_script.display());
        let mut cmd = Command::new(&worker_python);
        cmd.arg("-I")
            .arg(&worker_script)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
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
        Ok((pid, child))
    }

    /// Admit and spawn an isolated GPU worker subprocess for `id` if the local GPU is idle.
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError`] if local inference is active, another job is running, or worker spawn fails.
    pub async fn start_job(&self, id: &JobId) -> Result<JobRecord, SupervisorError> {
        self.reap_finished_if_any().await;
        self.wait_for_finalizing(id).await;
        {
            let mut guard = self.inner.lock().await;
            if guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && !guard.active_inferences.is_empty()
            {
                return Err(SupervisorError::AdmissionDenied {
                    active_inferences: guard.active_inferences.len(),
                });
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
        }

        let clear_admitting = || async {
            let mut g = self.inner.lock().await;
            g.admitting = None;
            g.cancel_admitting = false;
        };

        let store = match self.open_store() {
            Ok(st) => st,
            Err(err) => {
                clear_admitting().await;
                return Err(SupervisorError::Job(err));
            }
        };
        let record = match store.load(id) {
            Ok(rec) => rec,
            Err(err) => {
                clear_admitting().await;
                return Err(SupervisorError::Job(err));
            }
        };
        if !matches!(record.phase, JobPhase::Planned | JobPhase::Preempted) {
            clear_admitting().await;
            return Err(SupervisorError::InvalidStartPhase {
                id: record.id,
                phase: record.phase,
            });
        }

        let (pid, child) = match self.spawn_isolated_worker(&record).await {
            Ok(pair) => pair,
            Err(err) => {
                clear_admitting().await;
                return Err(err);
            }
        };

        // Transition durable state while `admitting` still serializes competing starts.
        let rec_id = record.id.clone();
        let updated_res = tokio::task::spawn_blocking(move || {
            store.transition(
                &rec_id,
                JobPhase::RunningSft,
                Some(format!("spawned isolated worker pid={pid:?}")),
            )
        })
        .await;

        let updated = match updated_res {
            Ok(Ok(u)) => u,
            Ok(Err(err)) => {
                reap_process_group(pid, child).await;
                clear_admitting().await;
                return Err(SupervisorError::Job(err));
            }
            Err(join_err) => {
                reap_process_group(pid, child).await;
                clear_admitting().await;
                return Err(SupervisorError::Job(JobError::Io {
                    path: record.id.to_string(),
                    source: std::io::Error::other(join_err.to_string()),
                }));
            }
        };

        self.publish_or_abort_admitted(record.id, pid, child, updated)
            .await
    }

    async fn publish_or_abort_admitted(
        &self,
        job_id: JobId,
        pid: Option<u32>,
        child: Child,
        updated: JobRecord,
    ) -> Result<JobRecord, SupervisorError> {
        let outcome = {
            let mut guard = self.inner.lock().await;
            let was_cancelled = guard.cancel_admitting;
            guard.admitting = None;
            guard.cancel_admitting = false;
            if was_cancelled {
                AdmitOutcome::Cancelled(child)
            } else if guard.preempt_policy == PreemptPolicy::PreemptOnInference
                && !guard.active_inferences.is_empty()
            {
                guard.preemptions_total += 1;
                guard.finalizing.insert(job_id.clone());
                AdmitOutcome::Preempted(guard.active_inferences.len(), child)
            } else {
                guard.running = Some(RunningWorker {
                    job_id: job_id.clone(),
                    pid,
                    child,
                });
                AdmitOutcome::Published
            }
        };

        match outcome {
            AdmitOutcome::Published => Ok(updated),
            AdmitOutcome::Cancelled(raced_child) => {
                reap_process_group(pid, raced_child).await;
                Err(SupervisorError::Job(JobError::InvalidTransition {
                    id: job_id,
                    from: JobPhase::Cancelled,
                    to: JobPhase::RunningSft,
                }))
            }
            AdmitOutcome::Preempted(active_inferences, raced_child) => {
                reap_process_group(pid, raced_child).await;
                self.persist_transition(
                    job_id.clone(),
                    JobPhase::Preempted,
                    "preempted immediately for concurrent local inference".to_string(),
                )
                .await;
                self.clear_finalizing(&job_id).await;
                Err(SupervisorError::AdmissionDenied { active_inferences })
            }
        }
    }
}

enum AdmitOutcome {
    Published,
    Cancelled(Child),
    Preempted(usize, Child),
}

fn parse_nonempty_path(raw: Option<String>, key: &str) -> Result<Option<PathBuf>, String> {
    match raw {
        Some(val) => {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(format!("plugin setting `{key}` cannot be empty"));
            }
            Ok(Some(PathBuf::from(trimmed)))
        }
        None => Ok(None),
    }
}

async fn reap_process_group(pid: Option<u32>, mut child: Child) {
    #[cfg(not(unix))]
    let _ = pid;
    #[cfg(unix)]
    if let Some(raw_pid) = pid
        && let Ok(pgid) = i32::try_from(raw_pid)
        && pgid > 1
    {
        // SAFETY: `child` was spawned with `process_group(0)`, so `pgid == raw_pid` names the
        // isolated worker's dedicated process group; sending SIGKILL to `-pgid` terminates both
        // the Python coordinator and any CUDA child workers without signalling our own group.
        unsafe {
            let _ = libc::kill(-pgid, libc::SIGKILL);
        }
    }
    let _ = child.start_kill();
    let _ = tokio::time::timeout(REAP_TIMEOUT, child.wait()).await;
}
