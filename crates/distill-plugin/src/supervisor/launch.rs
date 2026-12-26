//! Job admission, isolated worker launch, owner registration, and crash reconciliation.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use distill_core::{JobError, JobId, JobPhase, JobRecord, JobStore};
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, ChildStdin, Command};

use crate::hw_probe::{probe_board_power_mw, probe_free_disk_mib, probe_max_temp_celsius};
use crate::paths::resolve_effective_worker_python;
use crate::worker_log::open_worker_log;
use crate::worker_proc::{
    is_recorded_worker_live, probe_worker_start_marker, reap_process_group,
    resolve_worker_script_path,
};

use super::{
    INITIAL_SNAPSHOT_WAIT, LiveRunTelemetry, ObservationFreshness, PendingTransition,
    PreemptPolicy, RunningWorker, SupervisorError, SupervisorInner, TrainerSupervisor,
    UnreapedWorker, WatchdogGuard, WorkerJobEnvelope,
};

/// Upper bound for writing the JSON job envelope to a newly spawned worker's stdin pipe.
/// Prevents a non-reading worker from wedging admission indefinitely.
const WORKER_STDIN_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

struct SpawnedWorker {
    pid: Option<u32>,
    child: Child,
    stdin: Option<ChildStdin>,
    worker_log: Option<(PathBuf, u64)>,
    command_summary: String,
}

impl TrainerSupervisor {
    pub(super) fn refresh_unreaped_slot_locked(guard: &mut SupervisorInner) -> bool {
        let Some(ref unreaped) = guard.unreaped_worker else {
            return false;
        };
        if unreaped.pid.is_some()
            && !is_recorded_worker_live(unreaped.pid, unreaped.start_marker.as_deref())
        {
            guard.unreaped_worker = None;
            return false;
        }
        true
    }

    pub(super) async fn record_unreaped_worker(
        &self,
        job_id: JobId,
        pid: Option<u32>,
        start_marker: Option<String>,
    ) {
        {
            let mut guard = self.inner.lock().await;
            guard.unreaped_worker = Some(UnreapedWorker {
                job_id,
                pid,
                start_marker,
            });
        }
        self.status_notify.notify_waiters();
    }
    /// Evaluate disk headroom against an explicit available-MiB reading.
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError::InsufficientDisk`] when `available_mib < min_disk_gib * 1024`.
    pub fn check_disk_headroom_values(
        path: &std::path::Path,
        available_mib: u64,
        min_disk_gib: u32,
    ) -> Result<(), SupervisorError> {
        let min_mib = u64::from(min_disk_gib).saturating_mul(1024);
        if available_mib < min_mib {
            return Err(SupervisorError::InsufficientDisk {
                path: path.display().to_string(),
                available_mib,
                min_required_mib: min_mib,
            });
        }
        Ok(())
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

    fn spawn_isolated_worker(&self, record: &JobRecord) -> Result<SpawnedWorker, SupervisorError> {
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
            .stdout(Stdio::piped())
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
        let stdin = child.stdin.take();
        Ok(SpawnedWorker {
            pid,
            child,
            stdin,
            worker_log,
            command_summary,
        })
    }

    async fn deliver_worker_envelope(
        stdin: Option<ChildStdin>,
        record: &JobRecord,
        watchdog_stop_rx: &mut tokio::sync::watch::Receiver<bool>,
    ) -> Result<(), Result<std::io::Error, ()>> {
        let Some(mut stdin) = stdin else {
            return Ok(());
        };
        let env = WorkerJobEnvelope {
            job_id: record.id.as_str().to_string(),
            spec: record.spec.clone(),
        };
        let mut line = serde_json::to_vec(&env)
            .map_err(|err| Ok(std::io::Error::new(std::io::ErrorKind::InvalidData, err)))?;
        line.push(b'\n');
        let outcome = tokio::select! {
            biased;
            _ = watchdog_stop_rx.changed() => Err(Err(())),
            res = async {
                stdin.write_all(&line).await?;
                stdin.flush().await
            } => match res {
                Ok(()) => Ok(()),
                Err(source) => Err(Ok(source)),
            },
            () = tokio::time::sleep(WORKER_STDIN_WRITE_TIMEOUT) => Err(Ok(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!(
                    "timed out writing job envelope to worker stdin after {WORKER_STDIN_WRITE_TIMEOUT:?}"
                ),
            ))),
        };
        drop(stdin);
        outcome
    }

    async fn cleanup_failed_launch(
        &self,
        job_id: JobId,
        claim_token: Option<String>,
        prev_phase: JobPhase,
        child_opt: Option<(Option<u32>, Option<String>, Child)>,
        detail: String,
    ) {
        let sup = self.clone();
        let handle = tokio::spawn(async move {
            let mut confirmed_exit = true;
            if let Some((pid, start_marker, child)) = child_opt {
                confirmed_exit = reap_process_group(pid, child).await;
                if !confirmed_exit {
                    sup.record_unreaped_worker(job_id.clone(), pid, start_marker)
                        .await;
                }
            }
            if confirmed_exit {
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
            }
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

    async fn enforce_resource_guardrails(
        &self,
        store: &JobStore,
        id: &JobId,
    ) -> Result<(), SupervisorError> {
        let (max_temp_c, min_disk_gib, max_power_mw) = {
            let g = self.inner.lock().await;
            (g.max_temp_celsius, g.min_free_disk_gib, g.max_power_mw)
        };
        if let Some(max_c) = max_temp_c
            && let Some(cur_c) = tokio::task::spawn_blocking(probe_max_temp_celsius)
                .await
                .ok()
                .flatten()
            && cur_c >= max_c
        {
            self.clear_admitting().await;
            return Err(SupervisorError::ThermalThrottled {
                current_celsius: cur_c,
                max_celsius: max_c,
            });
        }
        if let Some(max_mw) = max_power_mw
            && let Some(cur_mw) = tokio::task::spawn_blocking(probe_board_power_mw)
                .await
                .ok()
                .flatten()
            && cur_mw >= max_mw
        {
            self.clear_admitting().await;
            return Err(SupervisorError::PowerBudgetExceeded {
                current_mw: cur_mw,
                max_mw,
            });
        }
        if let Some(min_gib) = min_disk_gib {
            let store_clone = store.clone();
            let id_clone = id.clone();
            if let Ok(Ok(rec)) =
                tokio::task::spawn_blocking(move || store_clone.load(&id_clone)).await
            {
                let out_dir = rec.spec.output_dir.clone();
                let out_for_probe = out_dir.clone();
                if let Some(avail_mib) =
                    tokio::task::spawn_blocking(move || probe_free_disk_mib(&out_for_probe))
                        .await
                        .ok()
                        .flatten()
                    && let Err(err) = Self::check_disk_headroom_values(&out_dir, avail_mib, min_gib)
                {
                    self.clear_admitting().await;
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    pub(super) async fn start_job_internal(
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
        self.enforce_resource_guardrails(&store, id).await?;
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

        let spawned = match self.spawn_isolated_worker(&claimed) {
            Ok(s) => s,
            Err(err) => {
                let detail = format!("worker spawn failed: {err}");
                self.cleanup_failed_launch(claimed.id, claim_token, prev_phase, None, detail)
                    .await;
                return Err(err);
            }
        };
        let pid = spawned.pid;
        let start_marker = pid.and_then(probe_worker_start_marker);
        let rec_id = claimed.id.clone();
        let tok_for_reg = claim_token.clone().unwrap_or_default();
        let marker_for_reg = start_marker.clone();
        let updated_res = tokio::task::spawn_blocking(move || {
            store.register_worker_for_claim(&rec_id, &tok_for_reg, pid, marker_for_reg)
        })
        .await;
        let updated = match updated_res {
            Ok(Ok(u)) => u,
            Ok(Err(JobError::NotStartable { id: jid, phase })) => {
                drop(spawned.stdin);
                self.cleanup_failed_launch(
                    claimed.id,
                    claim_token,
                    prev_phase,
                    Some((pid, start_marker, spawned.child)),
                    format!("worker launch superseded by {phase}"),
                )
                .await;
                return Err(SupervisorError::InvalidStartPhase { id: jid, phase });
            }
            Ok(Err(err)) => {
                drop(spawned.stdin);
                self.cleanup_failed_launch(
                    claimed.id,
                    claim_token,
                    prev_phase,
                    Some((pid, start_marker, spawned.child)),
                    format!("worker registration failed: {err}"),
                )
                .await;
                return Err(SupervisorError::Job(err));
            }
            Err(join_err) => {
                drop(spawned.stdin);
                let err = JobError::Io {
                    path: claimed.id.to_string(),
                    source: std::io::Error::other(join_err.to_string()),
                };
                self.cleanup_failed_launch(
                    claimed.id,
                    claim_token,
                    prev_phase,
                    Some((pid, start_marker, spawned.child)),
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
            start_marker,
            spawned,
            updated,
        )
        .await
    }

    pub(super) async fn reconcile_abandoned_cancels(store: &JobStore, records: &[JobRecord]) {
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
        if Self::refresh_unreaped_slot_locked(&mut guard)
            && let Some(ref unreaped) = guard.unreaped_worker
        {
            return Err(SupervisorError::Busy {
                detail: format!(
                    "{} (unconfirmed worker termination; GPU slot held)",
                    unreaped.job_id
                ),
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
        if guard.cancelling.contains_key(id) {
            return Err(SupervisorError::Busy {
                detail: format!("{id} (cancelling)"),
            });
        }
        guard.admitting = Some(id.clone());
        guard.cancel_admitting = false;
        guard.saw_started_during_admit = false;
        guard.auto_resume_generation = guard.auto_resume_generation.wrapping_add(1);
        Ok(())
    }

    fn spawn_telemetry_and_wall_watchdog(
        sup: Self,
        job_id: JobId,
        claim_token: Option<String>,
        telemetry: Arc<std::sync::Mutex<LiveRunTelemetry>>,
        wall_budget: Option<(u64, Duration)>,
        mut stop_rx: tokio::sync::watch::Receiver<bool>,
    ) {
        tokio::spawn(async move {
            let started = Instant::now();
            let sample_interval = Duration::from_secs(15);
            loop {
                if *stop_rx.borrow() {
                    return;
                }
                let sample = tokio::task::spawn_blocking(|| {
                    (probe_max_temp_celsius(), probe_board_power_mw())
                })
                .await
                .ok();
                if let Some((temp_c, power_mw)) = sample
                    && let Ok(mut guard) = telemetry.lock()
                {
                    guard.record_sample(temp_c, power_mw);
                }
                if let Some((total_limit_secs, remaining_budget)) = wall_budget {
                    if started.elapsed() >= remaining_budget {
                        sup.preempt_wall_time_claim(
                            &job_id,
                            claim_token.as_deref(),
                            total_limit_secs,
                        )
                        .await;
                        return;
                    }
                    let remaining = remaining_budget.saturating_sub(started.elapsed());
                    let wait = remaining.min(sample_interval);
                    tokio::select! {
                        biased;
                        res = stop_rx.changed() => {
                            if res.is_err() || *stop_rx.borrow() {
                                return;
                            }
                        }
                        () = tokio::time::sleep(wait) => {}
                    }
                } else {
                    tokio::select! {
                        biased;
                        res = stop_rx.changed() => {
                            if res.is_err() || *stop_rx.borrow() {
                                return;
                            }
                        }
                        () = tokio::time::sleep(sample_interval) => {}
                    }
                }
            }
        });
    }

    async fn preempt_wall_time_claim(
        &self,
        job_id: &JobId,
        claim_token: Option<&str>,
        total_limit_secs: u64,
    ) {
        let _ = self
            .preempt_active_filtered(Some((job_id, claim_token)), "", Some(total_limit_secs))
            .await;
    }

    async fn handle_failed_envelope_delivery(
        &self,
        job_id: JobId,
        claim_token: Option<String>,
        prev_phase: JobPhase,
        command_summary: String,
        err_kind: Result<std::io::Error, ()>,
    ) -> SupervisorError {
        let taken_worker = {
            let mut guard = self.inner.lock().await;
            let matches_claim = guard
                .running
                .as_ref()
                .is_some_and(|w| w.job_id == job_id && w.claim_token == claim_token);
            if matches_claim {
                guard.finalizing.insert(job_id.clone());
                guard.running.take()
            } else {
                None
            }
        };
        if let Some(worker) = taken_worker {
            drop(worker.watchdog);
            if reap_process_group(worker.pid, worker.child).await {
                let detail = match &err_kind {
                    Ok(source) => format!("worker stdin delivery failed: {source}"),
                    Err(()) => "worker launch interrupted during envelope delivery".to_string(),
                };
                self.persist_pending(
                    job_id.clone(),
                    PendingTransition {
                        claim_token,
                        phase: prev_phase,
                        detail,
                        promoted_gguf: None,
                        is_rollback: true,
                    },
                )
                .await;
            } else {
                self.record_unreaped_worker(worker.job_id, worker.pid, worker.start_marker)
                    .await;
            }
            self.clear_finalizing(&job_id).await;
            return match err_kind {
                Ok(source) => SupervisorError::WorkerSpawn {
                    command: command_summary,
                    source,
                },
                Err(()) => SupervisorError::Busy {
                    detail: "worker launch interrupted".to_string(),
                },
            };
        }
        let (is_shutting_down, is_cancelling) = {
            let guard = self.inner.lock().await;
            (guard.shutting_down, guard.cancelling.contains_key(&job_id))
        };
        if is_shutting_down {
            return SupervisorError::Busy {
                detail: "supervisor shutting down".to_string(),
            };
        }
        if is_cancelling {
            return SupervisorError::Job(JobError::InvalidTransition {
                id: job_id,
                from: JobPhase::Cancelled,
                to: JobPhase::RunningSft,
            });
        }
        SupervisorError::AdmissionDenied {
            active_inferences: 1,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper finishes published worker envelope delivery and starts monitors"
    )]
    async fn finish_published_launch(
        &self,
        job_id: JobId,
        claim_token: Option<String>,
        prev_phase: JobPhase,
        command_summary: String,
        stdin: Option<ChildStdin>,
        child_stdout: Option<tokio::process::ChildStdout>,
        telemetry: Arc<std::sync::Mutex<LiveRunTelemetry>>,
        effective_wall_secs: Option<u64>,
        mut watchdog_stop_rx: tokio::sync::watch::Receiver<bool>,
        updated: JobRecord,
    ) -> Result<JobRecord, SupervisorError> {
        // Only send the JSON job envelope after durable registration and in-memory
        // admission have committed so rejected/raced workers never touch output_dir.
        if let Err(err_kind) =
            Self::deliver_worker_envelope(stdin, &updated, &mut watchdog_stop_rx).await
        {
            return Err(self
                .handle_failed_envelope_delivery(
                    job_id,
                    claim_token,
                    prev_phase,
                    command_summary,
                    err_kind,
                )
                .await);
        }
        let still_running = {
            let guard = self.inner.lock().await;
            guard
                .running
                .as_ref()
                .is_some_and(|w| w.job_id == job_id && w.claim_token == claim_token)
        };
        if !still_running {
            return Err(SupervisorError::Job(JobError::InvalidTransition {
                id: job_id,
                from: JobPhase::Cancelled,
                to: JobPhase::RunningSft,
            }));
        }
        let prior_elapsed = super::load_cumulative_telemetry(&updated.spec.output_dir, &job_id)
            .map_or(0.0, |t| t.elapsed_secs);
        let wall_budget = effective_wall_secs.map(|limit| {
            let used = if prior_elapsed.is_finite() && prior_elapsed > 0.0 {
                Duration::from_secs_f64(prior_elapsed)
            } else {
                Duration::ZERO
            };
            (limit, Duration::from_secs(limit).saturating_sub(used))
        });
        self.start_published_monitors(
            &job_id,
            claim_token,
            child_stdout,
            telemetry,
            wall_budget,
            watchdog_stop_rx,
        );
        Ok(updated)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper commits or rejects an admitted worker while holding SupervisorInner"
    )]
    fn commit_or_reject_admitted_locked(
        guard: &mut SupervisorInner,
        job_id: &JobId,
        claim_token: Option<String>,
        start_marker: Option<String>,
        pid: Option<u32>,
        child: Child,
        worker_log: Option<(PathBuf, u64)>,
        telemetry: Arc<std::sync::Mutex<LiveRunTelemetry>>,
        watchdog_stop_tx: tokio::sync::watch::Sender<bool>,
        updated: &JobRecord,
    ) -> (AdmitOutcome, Option<u64>) {
        let wall_secs = updated.spec.max_wall_secs.or(guard.max_wall_secs);
        let out = if guard.cancel_admitting {
            AdmitOutcome::Cancelled(child)
        } else if guard.shutting_down {
            AdmitOutcome::ShuttingDown(child)
        } else if guard.preempt_policy == PreemptPolicy::PreemptOnInference
            && (guard.saw_started_during_admit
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
                claim_token,
                spec: updated.spec.clone(),
                pid,
                start_marker,
                child,
                worker_log,
                telemetry,
                watchdog: WatchdogGuard(Some(watchdog_stop_tx)),
            });
            AdmitOutcome::Published
        };
        (out, wall_secs)
    }

    async fn publish_or_abort_admitted(
        &self,
        job_id: JobId,
        claim_token: Option<String>,
        prev_phase: JobPhase,
        start_marker: Option<String>,
        spawned: SpawnedWorker,
        updated: JobRecord,
    ) -> Result<JobRecord, SupervisorError> {
        let SpawnedWorker {
            pid,
            mut child,
            stdin,
            worker_log,
            command_summary,
        } = spawned;
        let child_stdout = child.stdout.take();
        let telemetry = Arc::new(std::sync::Mutex::new(LiveRunTelemetry::new()));
        let (watchdog_stop_tx, watchdog_stop_rx) = tokio::sync::watch::channel(false);
        let (outcome, effective_wall_secs) = {
            let mut guard = self.inner.lock().await;
            Self::commit_or_reject_admitted_locked(
                &mut guard,
                &job_id,
                claim_token.clone(),
                start_marker.clone(),
                pid,
                child,
                worker_log,
                telemetry.clone(),
                watchdog_stop_tx,
                &updated,
            )
        };

        match outcome {
            AdmitOutcome::Published => {
                self.finish_published_launch(
                    job_id,
                    claim_token,
                    prev_phase,
                    command_summary,
                    stdin,
                    child_stdout,
                    telemetry,
                    effective_wall_secs,
                    watchdog_stop_rx,
                    updated,
                )
                .await
            }
            AdmitOutcome::Cancelled(raced_child) => {
                drop(stdin);
                if !reap_process_group(pid, raced_child).await {
                    self.record_unreaped_worker(job_id.clone(), pid, start_marker)
                        .await;
                }
                self.clear_admitting().await;
                Err(SupervisorError::Job(JobError::InvalidTransition {
                    id: job_id,
                    from: JobPhase::Cancelled,
                    to: JobPhase::RunningSft,
                }))
            }
            AdmitOutcome::ShuttingDown(raced_child) => {
                drop(stdin);
                self.cleanup_failed_launch(
                    job_id,
                    claim_token,
                    prev_phase,
                    Some((pid, start_marker, raced_child)),
                    "worker launch aborted during supervisor shutdown".to_string(),
                )
                .await;
                Err(SupervisorError::Busy {
                    detail: "supervisor shutting down".to_string(),
                })
            }
            AdmitOutcome::Preempted(active_inferences, raced_child) => {
                drop(stdin);
                self.reap_and_persist_raced_preemption(
                    job_id,
                    claim_token,
                    pid,
                    start_marker,
                    raced_child,
                )
                .await;
                Err(SupervisorError::AdmissionDenied { active_inferences })
            }
        }
    }

    async fn reap_and_persist_raced_preemption(
        &self,
        job_id: JobId,
        claim_token: Option<String>,
        pid: Option<u32>,
        start_marker: Option<String>,
        raced_child: Child,
    ) {
        let sup = self.clone();
        let handle = tokio::spawn(async move {
            let reaped = reap_process_group(pid, raced_child).await;
            if reaped {
                sup.persist_pending(
                    job_id.clone(),
                    PendingTransition {
                        claim_token,
                        phase: JobPhase::Preempted,
                        detail: "preempted immediately for concurrent local inference".to_string(),
                        promoted_gguf: None,
                        is_rollback: false,
                    },
                )
                .await;
            } else {
                sup.record_unreaped_worker(job_id.clone(), pid, start_marker)
                    .await;
            }
            sup.clear_finalizing(&job_id).await;
        });
        let _ = handle.await;
    }
    fn start_published_monitors(
        &self,
        job_id: &JobId,
        claim_token: Option<String>,
        child_stdout: Option<tokio::process::ChildStdout>,
        telemetry: Arc<std::sync::Mutex<LiveRunTelemetry>>,
        wall_budget: Option<(u64, Duration)>,
        watchdog_stop_rx: tokio::sync::watch::Receiver<bool>,
    ) {
        self.set_active_progress(job_id, JobPhase::RunningSft, None);
        self.finalizing_notify.notify_waiters();
        if let Some(stdout) = child_stdout {
            Self::spawn_worker_progress_reader(
                self.clone(),
                job_id.clone(),
                claim_token.clone(),
                stdout,
            );
        }
        Self::spawn_telemetry_and_wall_watchdog(
            self.clone(),
            job_id.clone(),
            claim_token,
            telemetry,
            wall_budget,
            watchdog_stop_rx,
        );
        Self::spawn_worker_exit_watcher(self.clone(), job_id.clone());
    }
}

enum AdmitOutcome {
    Published,
    Cancelled(Child),
    ShuttingDown(Child),
    Preempted(usize, Child),
}
