//! Job admission, isolated worker launch, owner registration, and crash reconciliation.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Instant;

use distill_core::{JobError, JobId, JobPhase, JobRecord, JobStore};
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, Command};

use crate::hw_probe::probe_max_temp_celsius;
use crate::paths::resolve_effective_worker_python;
use crate::worker_log::open_worker_log;
use crate::worker_proc::{
    is_recorded_worker_live, probe_worker_start_marker, reap_process_group,
    resolve_worker_script_path,
};

use super::{
    INITIAL_SNAPSHOT_WAIT, ObservationFreshness, PendingTransition, PreemptPolicy, RunningWorker,
    SupervisorError, TrainerSupervisor, WorkerJobEnvelope,
};

impl TrainerSupervisor {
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

    async fn enforce_thermal_ceiling(&self) -> Result<(), SupervisorError> {
        let max_temp_c = { self.inner.lock().await.max_temp_celsius };
        if let Some(max_c) = max_temp_c
            && let Some(cur_c) = tokio::task::spawn_blocking(probe_max_temp_celsius)
                .await
                .ok()
                .flatten()
            && cur_c >= max_c
        {
            self.clear_admitting_quiet().await;
            return Err(SupervisorError::ThermalThrottled {
                current_celsius: cur_c,
                max_celsius: max_c,
            });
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
        self.enforce_thermal_ceiling().await?;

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
        let mut child = child;
        let child_stdout = child.stdout.take();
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
                self.set_active_progress(&job_id, JobPhase::RunningSft, None);
                self.finalizing_notify.notify_waiters();
                if let Some(stdout) = child_stdout {
                    Self::spawn_worker_progress_reader(
                        self.clone(),
                        job_id.clone(),
                        claim_token,
                        stdout,
                    );
                }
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
