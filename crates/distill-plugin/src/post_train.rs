//! Post-training GGUF quantization, `#2575` Go/No-Go gate evaluation, and atomic slot promotion.

use std::fs;
use std::path::{Path, PathBuf};

use distill_core::{
    JobError, JobId, JobPhase, JobRecord, JobSpec, JobStore, PostTrainPipeline,
    PostTrainPromoteSpec, PostTrainQuantizeSpec, Split,
};
use distill_export::{
    ArtifactManifest, ExportBackend, ExportError, ExportPlan, build_export_plan,
    execute_quantize_plan, promote_verified_if_go,
};
use distill_verify::{EvalReport, GateThresholds, evaluate_go_no_go, validate_matched_cohort};

use crate::eval_client::{GradeEndpointOptions, evaluate_endpoint, write_eval_report};

/// CLI and IPC options configuring post-training GGUF export, Go/No-Go gate evaluation, and slot promotion.
#[derive(Debug, Clone, Default)]
pub struct PostTrainOptions {
    /// Whether GGUF conversion and quantization was explicitly requested.
    pub export_gguf: bool,
    /// Optional `skippy-quantize` executable path override.
    pub skippy_quantize_bin: Option<PathBuf>,
    /// Optional baseline evaluation report JSON enabling post-export Go/No-Go comparison and slot promotion.
    pub promote_base_report: Option<PathBuf>,
    /// Optional pre-computed tuned evaluation report JSON.
    pub promote_tuned_report: Option<PathBuf>,
    /// Optional live `OpenAI`-compatible `/v1` endpoint URL to grade during promotion.
    pub promote_eval_url: Option<String>,
    /// Optional benchmark `tasks.jsonl` path used with `promote_eval_url`.
    pub promote_tasks: Option<PathBuf>,
    /// Optional promotion slot directory (`active.json`), defaulting to `.mesh-distill/promoted`.
    pub promote_slot_dir: Option<PathBuf>,
}

/// Construct an optional [`PostTrainPipeline`] from CLI or IPC job-planning arguments.
///
/// # Errors
///
/// Returns [`JobError::InvalidSpec`] if promotion sub-options are provided without `promote_base_report`.
pub fn build_post_train_pipeline(
    opts: PostTrainOptions,
) -> Result<Option<PostTrainPipeline>, JobError> {
    let has_secondary_promote = opts.promote_tuned_report.is_some()
        || opts
            .promote_eval_url
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        || opts.promote_tasks.is_some()
        || opts.promote_slot_dir.is_some();
    if opts.promote_base_report.is_none() && has_secondary_promote {
        return Err(JobError::InvalidSpec(
            "post_train promotion options require promote_base_report".to_string(),
        ));
    }
    if !opts.export_gguf && opts.skippy_quantize_bin.is_none() && opts.promote_base_report.is_none()
    {
        return Ok(None);
    }
    let quantize = Some(PostTrainQuantizeSpec {
        skippy_quantize_bin: opts.skippy_quantize_bin,
        llama_cpp: None,
    });
    let promote = opts
        .promote_base_report
        .map(|base_report_path| PostTrainPromoteSpec {
            base_report_path,
            tuned_report_path: opts.promote_tuned_report,
            eval_base_url: opts.promote_eval_url,
            tasks_path: opts.promote_tasks,
            eval_model: None,
            slot_dir: opts
                .promote_slot_dir
                .unwrap_or_else(|| PathBuf::from(".mesh-distill/promoted")),
        });
    Ok(Some(PostTrainPipeline { quantize, promote }))
}

/// Terminal disposition produced by [`execute_post_train`].
#[derive(Debug, Clone)]
pub(crate) enum PostTrainOutcome {
    /// GGUF exported, passed Go/No-Go gate, and promoted into `slot_dir/active.json`.
    Promoted {
        /// Canonical path of the promoted GGUF file.
        gguf_path: PathBuf,
        /// Human-readable transition summary.
        detail: String,
    },
    /// Training (and optional quantization without promotion) finished cleanly.
    Completed {
        /// Human-readable transition summary.
        detail: String,
    },
    /// Candidate GGUF was quantized and evaluated, but failed the `#2575` Go/No-Go gate.
    RejectedByGate {
        /// Gate rejection metrics summary.
        detail: String,
    },
    /// Quantization, report parsing, cohort check, or I/O failed.
    Failed {
        /// Diagnostic failure summary.
        detail: String,
    },
}

fn resolve_trained_adapter_dir(spec: &JobSpec) -> PathBuf {
    if spec.train_dpo_path.is_some() {
        let dpo_adapter = spec.output_dir.join("dpo").join("adapter");
        if dpo_adapter.is_dir() {
            return dpo_adapter;
        }
    }
    spec.output_dir.join("sft").join("adapter")
}

fn build_quantize_backend(spec: &PostTrainQuantizeSpec) -> ExportBackend {
    if let Some(llama) = &spec.llama_cpp {
        ExportBackend::LlamaCpp {
            python_bin: llama.python_bin.clone(),
            convert_script: llama.convert_script.clone(),
            quantize_bin: llama.quantize_bin.clone(),
        }
    } else {
        ExportBackend::SkippyQuantize {
            bin: spec
                .skippy_quantize_bin
                .clone()
                .unwrap_or_else(|| PathBuf::from("skippy-quantize")),
        }
    }
}

fn load_eval_report_json(path: &Path) -> Result<EvalReport, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed reading report {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("failed parsing report {}: {e}", path.display()))
}

fn check_claim_still_active(
    store: &JobStore,
    job_id: &JobId,
    claim_token: Option<&str>,
    phase: JobPhase,
    detail: &str,
) -> Result<Option<JobRecord>, String> {
    match store.transition_for_claim(job_id, claim_token, phase, Some(detail.to_string())) {
        Ok(rec) => {
            if rec.phase == JobPhase::Cancelled {
                Ok(Some(rec))
            } else {
                Ok(None)
            }
        }
        Err(JobError::InvalidTransition { .. }) => Ok(store.load(job_id).ok()),
        Err(err) => Err(format!("failed persisting phase {phase}: {err}")),
    }
}

fn run_quantize_stage(
    spec: &JobSpec,
    quant_spec: &PostTrainQuantizeSpec,
) -> Result<(ExportPlan, ArtifactManifest), String> {
    let adapter_dir = resolve_trained_adapter_dir(spec);
    let work_dir = spec.output_dir.join("export");
    let backend = build_quantize_backend(quant_spec);
    let plan = build_export_plan(
        &spec.base_model,
        None,
        &adapter_dir,
        &work_dir,
        &spec.quant_type,
        None,
        &backend,
    );
    let manifest =
        execute_quantize_plan(&plan).map_err(|e| format!("GGUF quantization failed: {e}"))?;
    Ok((plan, manifest))
}

fn obtain_tuned_eval_report(
    spec: &JobSpec,
    prom: &PostTrainPromoteSpec,
    plan: &ExportPlan,
) -> Result<EvalReport, String> {
    if let Some(url) = prom
        .eval_base_url
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        let Some(tasks_path) = prom.tasks_path.as_deref() else {
            return Err("post_train.promote.tasks_path is required with eval_base_url".to_string());
        };
        let model_name = prom.eval_model.as_deref().unwrap_or(&spec.base_model);
        let rep = evaluate_endpoint(&GradeEndpointOptions {
            base_url: url,
            model: model_name,
            model_gguf: Some(&plan.quant_gguf),
            tasks_path,
            splits: &[Split::Eval, Split::Control],
            max_tokens: 1024,
            timeout_secs: 180,
            api_key: None,
        })
        .map_err(|e| format!("live endpoint evaluation failed: {e}"))?;
        let report_out = spec.output_dir.join("export").join("eval-tuned.json");
        write_eval_report(&rep, &report_out)
            .map_err(|e| format!("failed writing eval-tuned.json: {e}"))?;
        Ok(rep)
    } else if let Some(tuned_path) = prom.tuned_report_path.as_deref() {
        load_eval_report_json(tuned_path)
    } else {
        Err("post_train.promote missing tuned_report_path or eval_base_url".to_string())
    }
}

fn run_promote_stage(
    store: &JobStore,
    job_id: &JobId,
    claim_token: Option<&str>,
    spec: &JobSpec,
    prom: &PostTrainPromoteSpec,
    plan: &ExportPlan,
    manifest: &ArtifactManifest,
) -> PostTrainOutcome {
    let base_rep = match load_eval_report_json(&prom.base_report_path) {
        Ok(r) => r,
        Err(detail) => return PostTrainOutcome::Failed { detail },
    };
    let tuned_rep = match obtain_tuned_eval_report(spec, prom, plan) {
        Ok(r) => r,
        Err(detail) => return PostTrainOutcome::Failed { detail },
    };

    if let Err(reason) = validate_matched_cohort(&base_rep, &tuned_rep) {
        return PostTrainOutcome::Failed {
            detail: format!("evaluation cohort mismatch: {reason}"),
        };
    }
    if tuned_rep.tasks_sha256.is_none() {
        return PostTrainOutcome::Failed {
            detail: "tuned evaluation report lacks tasks_sha256 benchmark fingerprint".to_string(),
        };
    }
    let Some(expected_sha) = tuned_rep.model_sha256.as_deref() else {
        return PostTrainOutcome::Failed {
            detail: "tuned evaluation report lacks model_sha256 digest binding".to_string(),
        };
    };
    if let Some(manifest_sha) = manifest.quant_gguf_sha256.as_deref()
        && manifest_sha != expected_sha
    {
        return PostTrainOutcome::Failed {
            detail: format!(
                "tuned report model_sha256 ({expected_sha}) does not match quantized GGUF ({manifest_sha})"
            ),
        };
    }

    if let Ok(latest) = store.load(job_id)
        && (latest.phase == JobPhase::Cancelled || latest.cancel_requested)
    {
        let _ = store.transition_for_claim(
            job_id,
            claim_token,
            JobPhase::Cancelled,
            Some("cancelled before slot promotion".to_string()),
        );
        return PostTrainOutcome::Completed {
            detail: "cancelled before slot promotion".to_string(),
        };
    }

    let verdict = evaluate_go_no_go(
        &base_rep.summary,
        &tuned_rep.summary,
        GateThresholds::default(),
    );
    match promote_verified_if_go(
        &plan.quant_gguf,
        &verdict,
        Some(expected_sha),
        &prom.slot_dir,
    ) {
        Ok(slot) => PostTrainOutcome::Promoted {
            gguf_path: slot.active_gguf,
            detail: format!(
                "passed Go/No-Go gate (reasoning {:+.1}, strict_pass {:+.1} pp) and promoted into {}",
                verdict.eval_reasoning_delta,
                verdict.eval_strict_pass_pp_delta,
                prom.slot_dir.display()
            ),
        },
        Err(ExportError::GateRejected) => PostTrainOutcome::RejectedByGate {
            detail: format!(
                "rejected by Go/No-Go gate (reasoning {:+.1}, strict_pass {:+.1} pp)",
                verdict.eval_reasoning_delta, verdict.eval_strict_pass_pp_delta
            ),
        },
        Err(err) => PostTrainOutcome::Failed {
            detail: format!("promotion verification failed: {err}"),
        },
    }
}

/// Run the configured [`PostTrainPipeline`] synchronously (intended for `spawn_blocking`).
pub(crate) fn execute_post_train<F>(
    store: &JobStore,
    job_id: &JobId,
    claim_token: Option<&str>,
    spec: &JobSpec,
    pipeline: &PostTrainPipeline,
    on_phase_entered: F,
) -> PostTrainOutcome
where
    F: FnOnce(),
{
    let Some(quant_spec) = &pipeline.quantize else {
        on_phase_entered();
        return PostTrainOutcome::Completed {
            detail: "isolated trainer worker completed".to_string(),
        };
    };

    let enter_res = check_claim_still_active(
        store,
        job_id,
        claim_token,
        JobPhase::ExportingGguf,
        "converting and quantizing fused SafeTensors to GGUF",
    );
    on_phase_entered();
    match enter_res {
        Ok(Some(_superseded)) => {
            return PostTrainOutcome::Completed {
                detail: "superseded during GGUF export".to_string(),
            };
        }
        Ok(None) => {}
        Err(detail) => return PostTrainOutcome::Failed { detail },
    }

    let (plan, manifest) = match run_quantize_stage(spec, quant_spec) {
        Ok(pair) => pair,
        Err(detail) => return PostTrainOutcome::Failed { detail },
    };

    let Some(prom_spec) = &pipeline.promote else {
        return PostTrainOutcome::Completed {
            detail: format!("exported verified GGUF to {}", plan.quant_gguf.display()),
        };
    };

    match check_claim_still_active(
        store,
        job_id,
        claim_token,
        JobPhase::EvaluatingGate,
        "evaluating #2575 Go/No-Go gate on candidate GGUF",
    ) {
        Ok(Some(_superseded)) => {
            return PostTrainOutcome::Completed {
                detail: "superseded during gate evaluation".to_string(),
            };
        }
        Ok(None) => {}
        Err(detail) => return PostTrainOutcome::Failed { detail },
    }

    run_promote_stage(
        store,
        job_id,
        claim_token,
        spec,
        prom_spec,
        &plan,
        &manifest,
    )
}
