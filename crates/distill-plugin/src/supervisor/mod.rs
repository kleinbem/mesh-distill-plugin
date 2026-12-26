//! Process-isolated GPU trainer coordinator (`WorkerCoordinator` pattern) with
//! instant `local_inference_observation.v1` process-group preemption (`0 MB` idle VRAM).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use distill_core::{JobError, JobId, JobPhase, JobProgress, JobRecord, JobSpec, JobStore};
use mesh_llm_plugin::proto;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::{Child, ChildStdout};
use tokio::sync::Mutex;

use crate::paths::resolve_mesh_llm_bin;
use crate::worker_log::{parse_worker_progress_line, read_worker_error_tail};
pub use crate::worker_proc::{
    TerminationOutcome, is_recorded_worker_live, probe_worker_start_marker,
    resolve_worker_script_path, resolve_worker_script_path_from, terminate_recorded_worker_group,
};
use crate::worker_proc::{reap_process_group, reap_process_group_graceful};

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
    /// GPU admission was refused because the host temperature exceeded the configured thermal limit.
    #[error(
        "admission denied: host temperature {current_celsius}C meets or exceeds thermal limit {max_celsius}C"
    )]
    ThermalThrottled {
        /// Maximum live sensor temperature in degrees Celsius.
        current_celsius: u32,
        /// Configured thermal ceiling in degrees Celsius.
        max_celsius: u32,
    },
    /// Admission was refused because free disk space on the job output filesystem is below the configured headroom.
    #[error(
        "admission denied: free disk space on {path} is {available_mib} MiB (< required {min_required_mib} MiB)"
    )]
    InsufficientDisk {
        /// Target job output path probed.
        path: String,
        /// Observed free disk space in MiB.
        available_mib: u64,
        /// Minimum required free disk headroom in MiB.
        min_required_mib: u64,
    },
    /// Admission was refused because instantaneous board power exceeded the configured power ceiling.
    #[error(
        "admission denied: board power {current_mw} mW meets or exceeds power limit {max_mw} mW"
    )]
    PowerBudgetExceeded {
        /// Observed board power in milliwatts.
        current_mw: u64,
        /// Configured power ceiling in milliwatts.
        max_mw: u64,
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupervisorStatus {
    /// Current `local_inference_observation.v1` stream state.
    pub observation_state: String,
    /// Number of in-flight local inference executions reported by the host.
    pub active_inference_count: usize,
    /// `true` iff zero local inferences AND zero training workers are active.
    pub idle_gpu: bool,
    /// Currently running training or post-training job ID, if any.
    pub active_job_id: Option<JobId>,
    /// Current lifecycle phase of `active_job_id`, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_job_phase: Option<JobPhase>,
    /// Most recent structured substage progress for `active_job_id`, if reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_job_progress: Option<JobProgress>,
    /// OS PID of the isolated GPU worker process group leader, if running.
    pub active_worker_pid: Option<u32>,
    /// Cumulative number of worker preemptions triggered since startup.
    pub preemptions_total: u64,
    /// Configured preemption policy.
    pub preempt_policy: PreemptPolicy,
    /// Configured idle-GPU auto-resume cooldown in seconds (`0` when disabled).
    #[serde(default)]
    pub auto_resume_idle_secs: u64,
    /// Configured maximum host temperature in degrees Celsius before deferring training (`None` when disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temp_celsius: Option<u32>,
    /// Configured minimum free disk headroom in GiB required on `output_dir` (`None` when disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_free_disk_gib: Option<u32>,
    /// Configured maximum Jetson INA3221 board power in milliwatts before deferring training (`None` when disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_power_mw: Option<u64>,
    /// Configured default per-job wall-time ceiling in seconds (`None` when disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wall_secs: Option<u64>,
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
    max_temp_celsius: Option<u32>,
    min_free_disk_gib: Option<u32>,
    max_power_mw: Option<u64>,
    max_wall_secs: Option<u64>,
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

pub(super) struct WatchdogGuard(pub(super) Option<tokio::sync::watch::Sender<bool>>);

impl Drop for WatchdogGuard {
    fn drop(&mut self) {
        if let Some(stop_tx) = self.0.take() {
            let _ = stop_tx.send(true);
        }
    }
}

struct RunningWorker {
    job_id: JobId,
    claim_token: Option<String>,
    spec: JobSpec,
    pid: Option<u32>,
    start_marker: Option<String>,
    child: Child,
    worker_log: Option<(PathBuf, u64)>,
    telemetry: Arc<std::sync::Mutex<LiveRunTelemetry>>,
    watchdog: WatchdogGuard,
}

#[derive(Debug, Clone)]
pub(super) struct UnreapedWorker {
    pub(super) job_id: JobId,
    pub(super) pid: Option<u32>,
    pub(super) start_marker: Option<String>,
}

struct ExitedWorker {
    job_id: JobId,
    claim_token: Option<String>,
    spec: JobSpec,
    exit_status: std::process::ExitStatus,
    worker_log: Option<(PathBuf, u64)>,
    telemetry: Arc<std::sync::Mutex<LiveRunTelemetry>>,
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
    unreaped_worker: Option<UnreapedWorker>,
    admitting: Option<JobId>,
    cancelling: BTreeMap<JobId, usize>,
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
    max_temp_celsius: Option<u32>,
    min_free_disk_gib: Option<u32>,
    max_power_mw: Option<u64>,
    max_wall_secs: Option<u64>,
}

#[derive(Debug, Clone)]
struct ActiveProgressState {
    job_id: JobId,
    phase: JobPhase,
    progress: Option<JobProgress>,
}

/// Coordinates isolated GPU training subprocesses against live Mesh-LLM inference activity.
#[derive(Clone)]
pub struct TrainerSupervisor {
    config: Arc<RwLock<RuntimeConfig>>,
    inner: Arc<Mutex<SupervisorInner>>,
    active_progress: Arc<RwLock<Option<ActiveProgressState>>>,
    finalizing_notify: Arc<tokio::sync::Notify>,
    admit_interrupt_notify: Arc<tokio::sync::Notify>,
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
                unreaped_worker: None,
                admitting: None,
                cancelling: BTreeMap::new(),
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
                max_temp_celsius: None,
                min_free_disk_gib: None,
                max_power_mw: None,
                max_wall_secs: None,
            })),
            active_progress: Arc::new(RwLock::new(None)),
            finalizing_notify: Arc::new(tokio::sync::Notify::new()),
            admit_interrupt_notify: Arc::new(tokio::sync::Notify::new()),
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

        let new_max_temp =
            validate_bounded_u32_setting(parsed.max_temp_celsius, "max_temp_celsius", 40, 110)?;
        let new_min_disk =
            validate_bounded_u32_setting(parsed.min_free_disk_gib, "min_free_disk_gib", 1, 10_000)?;
        let new_max_power =
            validate_bounded_u64_setting(parsed.max_power_mw, "max_power_mw", 1_000, 1_000_000)?;
        let new_max_wall =
            validate_bounded_u64_setting(parsed.max_wall_secs, "max_wall_secs", 60, 604_800)?;
        let new_python = parse_nonempty_path(parsed.worker_python, "worker_python")?;
        let new_script = parse_nonempty_path(parsed.worker_script, "worker_script")?;

        let new_store = if let Some(dir) = dir_to_open {
            let opened = tokio::task::spawn_blocking(move || JobStore::open(&dir))
                .await
                .map_err(|e| format!("open jobs_dir join failed: {e}"))?
                .map_err(|e| format!("failed opening plugin `jobs_dir`: {e}"))?;
            Some(opened)
        } else {
            None
        };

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
        {
            let mut guard = self.inner.lock().await;
            if let Some(preempt) = parsed.preempt_on_inference {
                guard.preempt_policy = if preempt {
                    PreemptPolicy::PreemptOnInference
                } else {
                    PreemptPolicy::AllowConcurrent
                };
            }
            new_max_temp.apply(&mut guard.max_temp_celsius);
            new_min_disk.apply(&mut guard.min_free_disk_gib);
            new_max_power.apply(&mut guard.max_power_mw);
            new_max_wall.apply(&mut guard.max_wall_secs);
        }
        if let Some(secs) = parsed.auto_resume_idle_secs {
            self.set_auto_resume_cooldown((secs > 0).then(|| Duration::from_secs(secs)))
                .await;
        }
        self.status_notify.notify_waiters();
        Ok(())
    }

    /// Configure maximum host temperature (in degrees Celsius) allowed before deferring job admission.
    pub async fn set_max_temp_celsius(&self, max_celsius: Option<u32>) {
        let mut guard = self.inner.lock().await;
        guard.max_temp_celsius = max_celsius;
    }

    /// Configure minimum free disk space (in GiB) required on `output_dir` before admitting a job.
    pub async fn set_min_free_disk_gib(&self, min_gib: Option<u32>) {
        let mut guard = self.inner.lock().await;
        guard.min_free_disk_gib = min_gib;
    }

    /// Configure maximum Jetson INA3221 board power (in milliwatts) before deferring job admission.
    pub async fn set_max_power_mw(&self, max_mw: Option<u64>) {
        let mut guard = self.inner.lock().await;
        guard.max_power_mw = max_mw;
    }

    /// Configure default per-job wall-time ceiling (in seconds) before clean checkpoint preemption.
    pub async fn set_max_wall_secs(&self, max_secs: Option<u64>) {
        let mut guard = self.inner.lock().await;
        guard.max_wall_secs = max_secs;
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

    fn set_active_progress(&self, job_id: &JobId, phase: JobPhase, progress: Option<JobProgress>) {
        if let Ok(mut slot) = self.active_progress.write() {
            *slot = Some(ActiveProgressState {
                job_id: job_id.clone(),
                phase,
                progress,
            });
        }
        self.status_notify.notify_waiters();
    }

    fn clear_active_progress(&self, job_id: &JobId) {
        if let Ok(mut slot) = self.active_progress.write()
            && slot.as_ref().is_some_and(|s| &s.job_id == job_id)
        {
            *slot = None;
        }
    }

    fn spawn_worker_progress_reader(
        sup: Self,
        job_id: JobId,
        claim_token: Option<String>,
        stdout: ChildStdout,
    ) {
        tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            let mut buf = Vec::with_capacity(512);
            let mut last_stage = String::new();
            let mut last_persisted = Instant::now()
                .checked_sub(Duration::from_secs(2))
                .unwrap_or_else(Instant::now);
            loop {
                buf.clear();
                let read_res = (&mut reader).take(8192).read_until(b'\n', &mut buf).await;
                let Ok(n) = read_res else {
                    break;
                };
                if n == 0 {
                    break;
                }
                // If a line exceeded 8 KiB without newline, drain in constant memory until newline or EOF.
                if !buf.ends_with(b"\n") {
                    loop {
                        let Ok(chunk) = reader.fill_buf().await else {
                            return;
                        };
                        if chunk.is_empty() {
                            return;
                        }
                        if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
                            reader.consume(pos + 1);
                            break;
                        }
                        let len = chunk.len();
                        reader.consume(len);
                    }
                }
                let line = String::from_utf8_lossy(&buf);
                let Some(progress) = parse_worker_progress_line(&line) else {
                    continue;
                };
                let was_dpo = sup.active_progress.read().ok().and_then(|slot| {
                    slot.as_ref()
                        .filter(|s| s.job_id == job_id)
                        .map(|s| s.phase)
                }) == Some(JobPhase::RunningDpo);
                let phase = if was_dpo || progress.stage.eq_ignore_ascii_case("dpo") {
                    JobPhase::RunningDpo
                } else {
                    JobPhase::RunningSft
                };
                let still_running = {
                    let guard = sup.inner.lock().await;
                    guard.running.as_ref().is_some_and(|w| w.job_id == job_id)
                };
                if still_running {
                    sup.set_active_progress(&job_id, phase, Some(progress.clone()));
                }
                let stage_changed = progress.stage != last_stage;
                if stage_changed || last_persisted.elapsed() >= Duration::from_secs(1) {
                    last_stage.clone_from(&progress.stage);
                    last_persisted = Instant::now();
                    if let (Some(tok), Ok(store)) = (claim_token.clone(), sup.open_store()) {
                        let id_copy = job_id.clone();
                        let prog_copy = progress;
                        let _ = tokio::task::spawn_blocking(move || {
                            store.update_progress_for_claim_in_phases(
                                &id_copy,
                                &tok,
                                &[JobPhase::RunningSft, JobPhase::RunningDpo],
                                prog_copy,
                            )
                        })
                        .await;
                    }
                }
            }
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
                    SupervisorError::ThermalThrottled { .. }
                    | SupervisorError::PowerBudgetExceeded { .. },
                ) => {
                    tracing::info!(
                        "deferring auto-resume of {} due to host-wide resource guardrail",
                        rec.id
                    );
                    // `enforce_resource_guardrails` already released admission and rescheduled auto-resume.
                    return;
                }
                Err(SupervisorError::InsufficientDisk { .. }) => {
                    tracing::info!(
                        "skipping auto-resume of {} due to insufficient free disk; trying remaining candidates",
                        rec.id
                    );
                    let Some(next_gen) = self.current_auto_resume_gen().await else {
                        return;
                    };
                    active_gen = next_gen;
                }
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
                    let Some(next_gen) = self.defer_auto_resume_candidate(&store, &rec).await
                    else {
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

    async fn defer_auto_resume_candidate(&self, store: &JobStore, rec: &JobRecord) -> Option<u64> {
        let id_reload = rec.id.clone();
        let st_reload = store.clone();
        let stamp = tokio::task::spawn_blocking(move || {
            st_reload.load(&id_reload).map(|r| r.updated_at_unix_secs)
        })
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or(rec.updated_at_unix_secs);
        let mut guard = self.inner.lock().await;
        guard.auto_resume_deferred.insert(rec.id.clone(), stamp);
        drop(guard);
        self.current_auto_resume_gen().await
    }

    async fn current_auto_resume_gen(&self) -> Option<u64> {
        let guard = self.inner.lock().await;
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
        drop(done.watchdog);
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
            telemetry: done.telemetry,
            post_train_ctrl,
        })
    }

    async fn write_post_worker_bundle_manifest(
        job_id: JobId,
        spec: distill_core::JobSpec,
        elapsed_secs: f64,
        peak_temp_celsius: Option<u32>,
        peak_power_mw: Option<u64>,
    ) {
        let _ = tokio::task::spawn_blocking(move || {
            let adapter_dir = crate::post_train::resolve_trained_adapter_dir_pub(&job_id, &spec);
            if let Err(err) = distill_export::assemble_and_write_bundle_manifest(
                &distill_export::BundleAssemblyInput {
                    job_id: &job_id,
                    spec: &spec,
                    adapter_dir: &adapter_dir,
                    quant_gguf_path: None,
                    quant_gguf_sha256: None,
                    gate_decision: None,
                    promoted_slot_active: None,
                    supervisor_elapsed_secs: Some(elapsed_secs),
                    peak_temp_celsius,
                    peak_power_mw,
                },
            ) {
                tracing::warn!("failed writing bundle-manifest.json for {job_id}: {err}");
            }
        })
        .await;
    }

    async fn persist_claim_telemetry(
        output_dir: PathBuf,
        job_id: JobId,
        telemetry: &std::sync::Mutex<LiveRunTelemetry>,
    ) -> PersistedRunTelemetry {
        let (claim_elapsed, claim_peak_temp, claim_peak_power) =
            telemetry.lock().map_or((0.0, None, None), |t| t.snapshot());
        let jid_fallback = job_id.to_string();
        tokio::task::spawn_blocking(move || {
            merge_and_save_cumulative_telemetry(
                &output_dir,
                &job_id,
                claim_elapsed,
                claim_peak_temp,
                claim_peak_power,
            )
        })
        .await
        .unwrap_or(PersistedRunTelemetry {
            job_id: jid_fallback,
            elapsed_secs: claim_elapsed,
            peak_temp_celsius: claim_peak_temp,
            peak_power_mw: claim_peak_power,
        })
    }

    async fn finalize_exited_worker(&self, exited: ExitedWorker) {
        let ExitedWorker {
            job_id,
            claim_token,
            spec,
            exit_status,
            worker_log,
            telemetry,
            post_train_ctrl,
        } = exited;
        let cumulative =
            Self::persist_claim_telemetry(spec.output_dir.clone(), job_id.clone(), &telemetry)
                .await;
        if exit_status.success() {
            Self::write_post_worker_bundle_manifest(
                job_id.clone(),
                spec.clone(),
                cumulative.elapsed_secs,
                cumulative.peak_temp_celsius,
                cumulative.peak_power_mw,
            )
            .await;
        }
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
            let id_for_progress = job_id.clone();
            let sup_for_progress = sup.clone();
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
                    move |phase, progress| {
                        sup_for_progress.set_active_progress(
                            &id_for_progress,
                            phase,
                            Some(progress),
                        );
                    },
                )
            })
            .await;
            let pending_opt = Self::post_train_outcome_to_pending(claim_token, outcome);
            if let Some(pending) = pending_opt {
                sup.persist_pending(job_id.clone(), pending).await;
            }
            sup.clear_finalizing(&job_id).await;
        });
        let _ = entered_rx.await;
        self.status_notify.notify_waiters();
    }

    fn post_train_outcome_to_pending(
        claim_token: Option<String>,
        outcome: Result<crate::post_train::PostTrainOutcome, tokio::task::JoinError>,
    ) -> Option<PendingTransition> {
        match outcome {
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
            Ok(crate::post_train::PostTrainOutcome::Failed { detail }) => Some(PendingTransition {
                claim_token,
                phase: JobPhase::Failed,
                detail,
                promoted_gguf: None,
                is_rollback: false,
            }),
            Err(join_err) => Some(PendingTransition {
                claim_token,
                phase: JobPhase::Failed,
                detail: format!("post-train task panicked: {join_err}"),
                promoted_gguf: None,
                is_rollback: false,
            }),
        }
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
        self.clear_active_progress(id);
        self.finalizing_notify.notify_waiters();
        self.status_notify.notify_waiters();
        self.schedule_auto_resume_if_idle().await;
    }

    pub(super) async fn clear_admitting(&self) {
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
        let mut guard = self.inner.lock().await;
        Self::refresh_unreaped_slot_locked(&mut guard);
        let observation_ready = guard.freshness != ObservationFreshness::AwaitingSnapshot
            || guard.preempt_policy == PreemptPolicy::AllowConcurrent;
        let active_job_id = guard
            .running
            .as_ref()
            .map(|w| w.job_id.clone())
            .or_else(|| guard.unreaped_worker.as_ref().map(|u| u.job_id.clone()))
            .or_else(|| guard.post_train_cancels.keys().next().cloned());
        let (active_job_phase, active_job_progress) = active_job_id
            .as_ref()
            .and_then(|jid| {
                self.active_progress
                    .read()
                    .ok()
                    .and_then(|slot| slot.clone())
                    .filter(|s| &s.job_id == jid)
                    .map(|s| (Some(s.phase), s.progress))
            })
            .unwrap_or_else(|| {
                let fallback_phase = guard.running.as_ref().map(|_| JobPhase::RunningSft);
                (fallback_phase, None)
            });
        SupervisorStatus {
            observation_state: guard.observation_state.clone(),
            active_inference_count: guard.active_inferences.len(),
            idle_gpu: observation_ready
                && guard.active_inferences.is_empty()
                && guard.running.is_none()
                && guard.unreaped_worker.is_none()
                && guard.admitting.is_none()
                && guard.finalizing.is_empty(),
            active_job_id,
            active_job_phase,
            active_job_progress,
            active_worker_pid: guard
                .running
                .as_ref()
                .and_then(|w| w.pid)
                .or_else(|| guard.unreaped_worker.as_ref().and_then(|u| u.pid)),
            preemptions_total: guard.preemptions_total,
            preempt_policy: guard.preempt_policy,
            auto_resume_idle_secs: guard
                .auto_resume_cooldown
                .map_or(0, |d| d.as_secs().max(u64::from(!d.is_zero()))),
            max_temp_celsius: guard.max_temp_celsius,
            min_free_disk_gib: guard.min_free_disk_gib,
            max_power_mw: guard.max_power_mw,
            max_wall_secs: guard.max_wall_secs,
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
        self.preempt_active_filtered(None, reason, None).await
    }

    pub(super) async fn preempt_active_filtered(
        &self,
        expected_claim: Option<(&JobId, Option<&str>)>,
        reason: &str,
        wall_limit_secs: Option<u64>,
    ) -> Option<JobId> {
        self.reap_finished_if_any().await;
        let (worker_opt, auto_serve_preempted) = loop {
            let mut guard = self.inner.lock().await;
            if let Some(exited) = Self::take_finished_locked(&mut guard) {
                drop(guard);
                self.finalize_exited_worker(exited).await;
                if expected_claim.is_some() {
                    // The watched claim already exited; do not disturb post-train or another job.
                    return None;
                }
                // Re-check immediately so a newly-started `auto_serve` post-train pipeline is
                // also preempted instead of holding VRAM during incoming host inference.
                continue;
            }
            let running_matches = match (&guard.running, expected_claim) {
                (Some(w), Some((jid, tok))) => &w.job_id == jid && w.claim_token.as_deref() == tok,
                (Some(_), None) => true,
                (None, _) => false,
            };
            if running_matches && let Some(w) = guard.running.take() {
                guard.preemptions_total += 1;
                guard.auto_resume_deferred.remove(&w.job_id);
                guard.finalizing.insert(w.job_id.clone());
                break (Some(w), None);
            } else if expected_claim.is_none()
                && let Some((jid, ctrl)) = guard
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
        drop(worker.watchdog);
        let job_id = worker.job_id;
        let claim_token = worker.claim_token;
        let pid = worker.pid;
        let start_marker = worker.start_marker;
        let child = worker.child;
        let output_dir = worker.spec.output_dir;
        let (claim_elapsed, claim_peak_temp, claim_peak_power) = worker
            .telemetry
            .lock()
            .map_or((0.0, None, None), |t| t.snapshot());
        let reason_owned = reason.to_string();
        let sup = self.clone();
        let handle = tokio::spawn(async move {
            Self::reap_and_record_preempt(
                sup,
                job_id,
                claim_token,
                pid,
                start_marker,
                child,
                output_dir,
                (claim_elapsed, claim_peak_temp, claim_peak_power),
                reason_owned,
                wall_limit_secs,
            )
            .await
        });
        handle.await.ok()
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal preemption finalizer owns worker process, telemetry snapshot, claim token, and wall-time context"
    )]
    async fn reap_and_record_preempt(
        sup: Self,
        job_id: JobId,
        claim_token: Option<String>,
        pid: Option<u32>,
        start_marker: Option<String>,
        child: Child,
        output_dir: PathBuf,
        telemetry: (f64, Option<u32>, Option<u64>),
        reason_owned: String,
        wall_limit_secs: Option<u64>,
    ) -> JobId {
        let reaped = if wall_limit_secs.is_some() {
            reap_process_group_graceful(pid, child, Duration::from_secs(5)).await
        } else {
            reap_process_group(pid, child).await
        };
        if !reaped {
            tracing::error!(
                "worker process group for {} (pid={pid:?}) did not confirm exit during preemption; holding GPU slot",
                job_id
            );
            sup.record_unreaped_worker(job_id.clone(), pid, start_marker)
                .await;
            sup.clear_finalizing(&job_id).await;
            return job_id;
        }
        let jid_tel = job_id.clone();
        let (claim_elapsed, claim_peak_temp, claim_peak_power) = telemetry;
        let has_ckpt = tokio::task::spawn_blocking(move || {
            merge_and_save_cumulative_telemetry(
                &output_dir,
                &jid_tel,
                claim_elapsed,
                claim_peak_temp,
                claim_peak_power,
            );
            has_resumable_checkpoint(&output_dir)
        })
        .await
        .unwrap_or(false);
        let final_detail = if let Some(limit) = wall_limit_secs {
            if has_ckpt {
                format!("wall-time budget ({limit}s) reached; checkpoint available for resume")
            } else {
                format!(
                    "wall-time budget ({limit}s) reached (no checkpoint saved yet; next run will restart current stage)"
                )
            }
        } else {
            reason_owned
        };
        sup.persist_pending(
            job_id.clone(),
            PendingTransition {
                claim_token,
                phase: JobPhase::Preempted,
                detail: final_detail,
                promoted_gguf: None,
                is_rollback: false,
            },
        )
        .await;
        sup.clear_finalizing(&job_id).await;
        job_id
    }

    async fn reap_worker_for_cancel(
        &self,
        id: &JobId,
        worker: RunningWorker,
    ) -> Result<(), SupervisorError> {
        drop(worker.watchdog);
        if reap_process_group(worker.pid, worker.child).await {
            return Ok(());
        }
        self.record_unreaped_worker(worker.job_id, worker.pid, worker.start_marker)
            .await;
        Err(SupervisorError::Busy {
            detail: format!("{id} (worker termination unconfirmed; GPU slot held)"),
        })
    }

    async fn release_cancelling(&self, id: &JobId) {
        {
            let mut guard = self.inner.lock().await;
            if let Some(count) = guard.cancelling.get_mut(id) {
                if *count <= 1 {
                    guard.cancelling.remove(id);
                } else {
                    *count -= 1;
                }
            }
        }
        self.finalizing_notify.notify_waiters();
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
        let (active_match, was_admitting) = loop {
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
                continue;
            }
            *guard.cancelling.entry(id.clone()).or_insert(0) += 1;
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
            drop(guard);
            if admitting_self {
                self.admit_interrupt_notify.notify_waiters();
            }
            break (active, admitting_self);
        };
        let had_active = active_match.is_some();
        let res = async {
            if was_admitting {
                self.wait_for_admitting_clear(id).await;
            }
            if let Some(worker) = active_match {
                self.reap_worker_for_cancel(id, worker).await?;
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
        .await;
        if had_active {
            self.clear_finalizing(id).await;
        }
        self.release_cancelling(id).await;
        res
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
        self.admit_interrupt_notify.notify_waiters();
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
}

mod launch;
mod telemetry;

use telemetry::{
    LiveRunTelemetry, PersistedRunTelemetry, has_resumable_checkpoint, load_cumulative_telemetry,
    merge_and_save_cumulative_telemetry,
};

enum SettingUpdate<T> {
    Unchanged,
    Disable,
    Set(T),
}

impl<T> SettingUpdate<T> {
    fn apply(self, slot: &mut Option<T>) {
        match self {
            Self::Unchanged => {}
            Self::Disable => *slot = None,
            Self::Set(v) => *slot = Some(v),
        }
    }
}

fn validate_bounded_u32_setting(
    raw: Option<u32>,
    key: &str,
    min: u32,
    max: u32,
) -> Result<SettingUpdate<u32>, String> {
    match raw {
        Some(0) => Ok(SettingUpdate::Disable),
        Some(v) if (min..=max).contains(&v) => Ok(SettingUpdate::Set(v)),
        Some(bad) => Err(format!(
            "plugin setting `{key}` must be 0 (disabled) or in {min}..={max} (got {bad})"
        )),
        None => Ok(SettingUpdate::Unchanged),
    }
}

fn validate_bounded_u64_setting(
    raw: Option<u64>,
    key: &str,
    min: u64,
    max: u64,
) -> Result<SettingUpdate<u64>, String> {
    match raw {
        Some(0) => Ok(SettingUpdate::Disable),
        Some(v) if (min..=max).contains(&v) => Ok(SettingUpdate::Set(v)),
        Some(bad) => Err(format!(
            "plugin setting `{key}` must be 0 (disabled) or in {min}..={max} (got {bad})"
        )),
        None => Ok(SettingUpdate::Unchanged),
    }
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
