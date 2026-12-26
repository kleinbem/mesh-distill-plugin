//! `#3298` `MESH_MOA_CAPTURE_PATH` JSONL ingestion, draft recovery, and DPO preference extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::manifest::PrepareManifest;
use crate::redact::{
    SecretPolicy, messages_have_secrets, redact_messages, redact_text, text_has_secrets,
};
use crate::schema::{
    ChatMessage, ParseJsonOutcome, SchemaError, Task, TaskSpec, contains_blocked_prompt,
    index_tasks_by_prompt, load_tasks, normalize_outer_thinking, normalize_prompt,
    parse_strict_json_object, strip_outer_thinking, try_index_tasks_by_prompt,
};

/// Errors produced during `#3298` capture dataset preparation.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CapturePrepError {
    /// Failed to load or validate the benchmark task suite.
    #[error(transparent)]
    Schema(#[from] SchemaError),
    /// Failed reading a capture file or writing prepared datasets.
    #[error("failed I/O on {path}: {source}")]
    Io {
        /// Path that failed I/O.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// Failed serializing prepared JSONL or manifest payloads.
    #[error("JSON serialization failed: {0}")]
    Json(#[from] serde_json::Error),
}

/// Whether to recover verified `#3298` worker drafts and strip markdown fences on verified finals.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftRecovery {
    /// Grade only the reducer `final` response as-is.
    #[default]
    Disabled,
    /// Canonicalize fence-wrapped JSON and rescue turns from non-truncated verified `#3298` worker drafts.
    RecoverVerified,
}

impl DraftRecovery {
    /// Boolean representation used in JSON manifest compatibility fields.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::RecoverVerified)
    }
}

/// Whether captured turns must pass deterministic task grading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationMode {
    /// Keep synthesized turns without requiring task-rubric verification (`--no-grade-filter`).
    Unfiltered,
    /// Require matched training task score `>= min_score` and zero grounding violations.
    RequireScore {
        /// Minimum deterministic rubric score (`0..=100`, typically `100`).
        min_score: u32,
    },
}

impl Default for VerificationMode {
    fn default() -> Self {
        Self::RequireScore { min_score: 100 }
    }
}

/// Outcome of schema evaluation when grading a candidate against a JSON Schema contract.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaEvalStatus {
    /// Schema was evaluated normally against the candidate output.
    #[default]
    Evaluated,
    /// Schema itself could not be evaluated (e.g., unsupported keyword, invalid regex pattern,
    /// unknown type name, broken `$ref`, or evaluation budget exceeded).
    SchemaError,
}

impl SchemaEvalStatus {
    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde skip_serializing_if passes a shared reference"
    )]
    const fn is_evaluated(&self) -> bool {
        matches!(self, Self::Evaluated)
    }
}

/// Minimal grading verdict returned by a pluggable deterministic task grader.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GradeVerdict {
    /// Total deterministic score (`0..=100`).
    pub score: u32,
    /// Format/schema component (`0..=40`).
    pub style_score: u32,
    /// Execution/domain component (`0..=60`).
    pub reasoning_score: u32,
    /// Whether `score == 100`.
    pub strict_pass: bool,
    /// Whether all required JSON schema keys and enum values matched.
    pub schema_exact: bool,
    /// Whether a forbidden/unsafe command or operator was detected.
    pub grounding_violation: bool,
    /// Whether schema evaluation completed normally or failed due to an invalid/unsupported schema.
    #[serde(default, skip_serializing_if = "SchemaEvalStatus::is_evaluated")]
    pub schema_eval_status: SchemaEvalStatus,
}

/// Options controlling [`prepare_dataset`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrepareOptions {
    /// Minimum worker drafts required in `drafts[]`.
    pub min_drafts: usize,
    /// Task verification policy.
    pub verification: VerificationMode,
    /// `#3298` worker-draft recovery policy.
    pub draft_recovery: DraftRecovery,
    /// Credential/secret handling policy applied to prepared SFT and DPO outputs (`Redact` by default).
    #[serde(default)]
    pub secret_policy: SecretPolicy,
    /// Also scrub or drop email addresses in addition to credentials/secrets.
    #[serde(default)]
    pub redact_emails: bool,
}

impl Default for PrepareOptions {
    fn default() -> Self {
        Self {
            min_drafts: 1,
            verification: VerificationMode::default(),
            draft_recovery: DraftRecovery::Disabled,
            secret_policy: SecretPolicy::Redact,
            redact_emails: false,
        }
    }
}

/// Counter summary written into `manifest.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrepareStats {
    /// Non-empty JSONL lines read across all capture files.
    pub capture_lines_read: usize,
    /// Malformed JSON lines skipped.
    pub skipped_invalid_json: usize,
    /// Turns where `synthesized != true` (e.g., single-worker fallback).
    pub skipped_not_synthesized: usize,
    /// Turns with fewer than `min_drafts` worker drafts.
    pub skipped_too_few_drafts: usize,
    /// Turns missing a user prompt or assistant final message.
    pub skipped_missing_user_or_final: usize,
    /// Turns blocked because their normalized prompt matched `eval` or `control`.
    pub skipped_eval_or_control_leak: usize,
    /// Turns whose prompt did not match any known `train` or `train_replay` task.
    pub skipped_unknown_task: usize,
    /// Turns rejected by the deterministic rubric verifier.
    pub skipped_failed_verification: usize,
    /// Duplicate normalized prompts deduplicated (keeping the higher-scoring turn).
    pub skipped_duplicate_prompt: usize,
    /// Total verified training turns written to `train_sft.jsonl`.
    pub kept_examples: usize,
    /// Subset of `kept_examples` belonging to `train_replay`.
    pub kept_replay: usize,
    /// Subset of `kept_examples` with `refined == true`.
    pub kept_refined: usize,
    /// Subset of `kept_examples` with `num_drafts >= 2`.
    pub kept_multi_draft: usize,
    /// Subset of `kept_examples` rescued from a verified `#3298` worker draft.
    pub kept_recovered_drafts: usize,
    /// Total `#3298` worker-draft preference pairs written to `train_dpo.jsonl`.
    pub kept_dpo_pairs: usize,
    /// Turns skipped because they contained secrets under `SecretPolicy::Drop`.
    #[serde(default)]
    pub skipped_secret_turns: usize,
    /// Kept turns that had one or more secrets/emails scrubbed under `SecretPolicy::Redact`.
    #[serde(default)]
    pub redacted_turns: usize,
}

/// One chat-format SFT row (`train_sft.jsonl`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedSftRow {
    /// `[system, user, assistant]` chat messages for supervised fine-tuning.
    pub messages: Vec<ChatMessage>,
}

/// One provenance row (`train_provenance.jsonl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreparedProvenanceRow {
    /// Matched benchmark task ID when known.
    pub task_id: Option<String>,
    /// Matched benchmark split name (`"train"` or `"train_replay"`).
    pub split: Option<String>,
    /// Capture timestamp field preserved from `#3298`.
    pub ts: Option<Value>,
    /// Whether the `#3298` `MoA` reducer ran multi-round refinement.
    pub refined: bool,
    /// Number of worker drafts captured on this turn.
    pub num_drafts: usize,
    /// Worker model identifiers recorded in `drafts[].model`.
    pub draft_models: Vec<Option<String>>,
    /// `#3298` `turn_kind` metadata.
    pub turn_kind: Option<Value>,
    /// `#3298` `elapsed_ms` metadata.
    pub elapsed_ms: Option<Value>,
    /// Deterministic rubric score of the chosen response.
    pub teacher_score: Option<u32>,
    /// Provenance tag (`"final"`, `"final_canonicalized"`, or `"verified_draft:<model>"`).
    pub selected_source: String,
    /// Full `[system, user, assistant]` message list.
    pub messages: Vec<ChatMessage>,
}

/// One `#3298` worker-draft preference pair (`train_dpo.jsonl`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedDpoRow {
    /// Matched benchmark task ID.
    pub task_id: String,
    /// `[system, user]` prompt context shared by `chosen` and `rejected`.
    pub prompt_messages: Vec<ChatMessage>,
    /// Verified winning assistant completion (`score == 100`).
    pub chosen: String,
    /// Highest-scoring non-truncated failed worker draft completion (`score < chosen_score`).
    pub rejected: String,
    /// Deterministic rubric score of `chosen`.
    pub chosen_score: u32,
    /// Deterministic rubric score of `rejected`.
    pub rejected_score: u32,
    /// Worker model identifier that produced `rejected`.
    pub rejected_model: String,
}

#[derive(Debug, Clone)]
struct GradeCandidate {
    text: String,
    verdict: GradeVerdict,
    original_verdict: GradeVerdict,
}

fn canonicalize_verified_exec<F>(task: &Task, raw_text: &str, evaluate_fn: &mut F) -> GradeCandidate
where
    F: FnMut(&Task, &str) -> GradeVerdict,
{
    let cleaned = strip_outer_thinking(raw_text);
    let verdict = evaluate_fn(task, &cleaned);
    if verdict.strict_pass
        || !matches!(task.spec, TaskSpec::Exec { .. })
        || verdict.grounding_violation
        || verdict.reasoning_score != 60
        || !verdict.schema_exact
    {
        return GradeCandidate {
            text: cleaned,
            verdict,
            original_verdict: verdict,
        };
    }
    if let ParseJsonOutcome::WrappedObject { object, .. } = parse_strict_json_object(&cleaned)
        && let Ok(canonical) = serde_json::to_string(&Value::Object(object))
    {
        let canonical_verdict = evaluate_fn(task, &canonical);
        return GradeCandidate {
            text: canonical,
            verdict: canonical_verdict,
            original_verdict: verdict,
        };
    }
    GradeCandidate {
        text: cleaned,
        verdict,
        original_verdict: verdict,
    }
}

fn extract_last_user_prompt(messages: &[Value]) -> Option<String> {
    for msg in messages.iter().rev() {
        if let Some(obj) = msg.as_object()
            && obj.get("role").and_then(Value::as_str) == Some("user")
            && let Some(content) = obj.get("content").and_then(Value::as_str)
        {
            return Some(content.to_string());
        }
    }
    None
}

enum CandidateResolution {
    Accepted {
        final_content: String,
        selected_source: String,
        winner_verdict: Option<GradeVerdict>,
    },
    UnknownTask,
    FailedVerification,
}

fn resolve_turn_candidate<F>(
    matched_task: Option<&Task>,
    initial_final: String,
    drafts: &[Value],
    options: &PrepareOptions,
    evaluate_fn: &mut F,
) -> CandidateResolution
where
    F: FnMut(&Task, &str) -> GradeVerdict,
{
    match options.verification {
        VerificationMode::Unfiltered => CandidateResolution::Accepted {
            winner_verdict: matched_task.map(|t| evaluate_fn(t, &initial_final)),
            final_content: initial_final,
            selected_source: "final".to_string(),
        },
        VerificationMode::RequireScore { min_score } => {
            let Some(task) = matched_task else {
                return CandidateResolution::UnknownTask;
            };
            let mut final_content = initial_final;
            let mut selected_source = "final".to_string();
            let mut current_verdict = if options.draft_recovery.is_enabled() {
                let cand = canonicalize_verified_exec(task, &final_content, evaluate_fn);
                if cand.text != final_content && cand.verdict.score >= min_score {
                    final_content = cand.text;
                    selected_source = "final_canonicalized".to_string();
                    cand.verdict
                } else {
                    cand.original_verdict
                }
            } else {
                evaluate_fn(task, &final_content)
            };

            if options.draft_recovery.is_enabled()
                && (current_verdict.score < min_score || current_verdict.grounding_violation)
                && let Some((best_text, best_model, best_verdict)) =
                    recover_best_draft(task, drafts, min_score, evaluate_fn)
            {
                final_content = best_text;
                current_verdict = best_verdict;
                selected_source = format!("verified_draft:{best_model}");
            }

            if current_verdict.score < min_score || current_verdict.grounding_violation {
                return CandidateResolution::FailedVerification;
            }
            CandidateResolution::Accepted {
                final_content,
                selected_source,
                winner_verdict: Some(current_verdict),
            }
        }
    }
}

// Token-limited worker drafts (`"truncated": true` in Mesh-LLM/mesh-llm#3298) stopped
// mid-generation, so neither draft rescue nor DPO preference mining should train on them.
fn is_draft_truncated(draft_obj: &Map<String, Value>) -> bool {
    !matches!(
        draft_obj.get("truncated"),
        None | Some(Value::Null | Value::Bool(false))
    )
}

fn recover_best_draft<F>(
    task: &Task,
    drafts: &[Value],
    min_score: u32,
    evaluate_fn: &mut F,
) -> Option<(String, String, GradeVerdict)>
where
    F: FnMut(&Task, &str) -> GradeVerdict,
{
    let mut best: Option<(u32, String, String, GradeVerdict)> = None;
    for draft_obj in drafts.iter().filter_map(Value::as_object) {
        if is_draft_truncated(draft_obj) {
            continue;
        }
        let d_raw = draft_obj
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if d_raw.trim().is_empty() {
            continue;
        }
        let cand = canonicalize_verified_exec(task, d_raw, evaluate_fn);
        if cand.verdict.score >= min_score
            && !cand.verdict.grounding_violation
            && best.as_ref().is_none_or(|b| cand.verdict.score > b.0)
        {
            let model_name = draft_obj
                .get("model")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("draft")
                .to_string();
            best = Some((cand.verdict.score, cand.text, model_name, cand.verdict));
        }
    }
    best.map(|(_, text, model, verdict)| (text, model, verdict))
}

fn mine_dpo_pair<F>(
    task: &Task,
    winner: GradeVerdict,
    min_score: u32,
    prompt_messages: Vec<ChatMessage>,
    chosen_text: &str,
    drafts: &[Value],
    evaluate_fn: &mut F,
) -> Option<PreparedDpoRow>
where
    F: FnMut(&Task, &str) -> GradeVerdict,
{
    if winner.score < min_score {
        return None;
    }
    let mut best_rej: Option<(u32, String, String)> = None;
    for draft_obj in drafts.iter().filter_map(Value::as_object) {
        if is_draft_truncated(draft_obj) {
            continue;
        }
        let draft_text = strip_outer_thinking(
            draft_obj
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        );
        if draft_text.is_empty() || draft_text == chosen_text {
            continue;
        }
        let cand = canonicalize_verified_exec(task, &draft_text, evaluate_fn);
        if cand.text == chosen_text {
            continue;
        }
        let dg = cand.original_verdict;
        if dg.score < winner.score && best_rej.as_ref().is_none_or(|b| dg.score > b.0) {
            let rej_model = draft_obj
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            best_rej = Some((dg.score, rej_model, draft_text));
        }
    }
    let (rej_score, rej_model, rej_text) = best_rej?;
    Some(PreparedDpoRow {
        task_id: task.id.clone(),
        prompt_messages,
        chosen: chosen_text.to_string(),
        rejected: rej_text,
        chosen_score: winner.score,
        rejected_score: rej_score,
        rejected_model: rej_model,
    })
}

fn parse_prompt_messages(raw_messages: &[Value]) -> Vec<ChatMessage> {
    raw_messages
        .iter()
        .filter_map(|m| {
            let obj = m.as_object()?;
            Some(ChatMessage {
                role: obj.get("role")?.as_str()?.to_string(),
                content: obj.get("content")?.as_str()?.to_string(),
            })
        })
        .collect()
}

fn build_provenance_row(
    rec: &Map<String, Value>,
    matched_task: Option<&Task>,
    drafts: &[Value],
    winner_verdict: Option<GradeVerdict>,
    selected_source: String,
    sft_messages: Vec<ChatMessage>,
) -> PreparedProvenanceRow {
    let draft_models = drafts
        .iter()
        .filter_map(Value::as_object)
        .map(|d| d.get("model").and_then(Value::as_str).map(str::to_string))
        .collect();
    PreparedProvenanceRow {
        task_id: matched_task.map(|t| t.id.clone()),
        split: matched_task.map(|t| t.split.as_str().to_string()),
        ts: rec.get("ts").cloned(),
        refined: rec.get("refined").and_then(Value::as_bool).unwrap_or(false),
        num_drafts: drafts.len(),
        draft_models,
        turn_kind: rec.get("turn_kind").cloned(),
        elapsed_ms: rec.get("elapsed_ms").cloned(),
        teacher_score: winner_verdict.map(|g| g.score),
        selected_source,
        messages: sft_messages,
    }
}

struct PrepAccumulator {
    seen_index: BTreeMap<String, usize>,
    kept_sft: Vec<PreparedSftRow>,
    kept_meta: Vec<PreparedProvenanceRow>,
    kept_dpo: Vec<Option<PreparedDpoRow>>,
    kept_redacted: Vec<bool>,
}

impl PrepAccumulator {
    fn new() -> Self {
        Self {
            seen_index: BTreeMap::new(),
            kept_sft: Vec::new(),
            kept_meta: Vec::new(),
            kept_dpo: Vec::new(),
            kept_redacted: Vec::new(),
        }
    }

    fn store_or_upgrade(
        &mut self,
        norm: String,
        mut new_sft: PreparedSftRow,
        mut new_meta: PreparedProvenanceRow,
        mut dpo_pair: Option<PreparedDpoRow>,
        options: &PrepareOptions,
        stats: &mut PrepareStats,
    ) {
        let mut was_redacted = false;
        match options.secret_policy {
            SecretPolicy::Off => {}
            SecretPolicy::Drop => {
                let sft_secret = messages_have_secrets(&new_sft.messages, options.redact_emails);
                let dpo_secret = dpo_pair.as_ref().is_some_and(|d| {
                    messages_have_secrets(&d.prompt_messages, options.redact_emails)
                        || text_has_secrets(&d.chosen, options.redact_emails)
                        || text_has_secrets(&d.rejected, options.redact_emails)
                });
                if sft_secret || dpo_secret {
                    stats.skipped_secret_turns += 1;
                    return;
                }
            }
            SecretPolicy::Redact => {
                let mut hits = redact_messages(&mut new_sft.messages, options.redact_emails);
                let _ = redact_messages(&mut new_meta.messages, options.redact_emails);
                if let Some(dpo) = dpo_pair.as_mut() {
                    hits += redact_messages(&mut dpo.prompt_messages, options.redact_emails);
                    let (chosen, c_hits) = redact_text(&dpo.chosen, options.redact_emails);
                    if c_hits > 0 {
                        dpo.chosen = chosen;
                        hits += c_hits;
                    }
                    let (rejected, r_hits) = redact_text(&dpo.rejected, options.redact_emails);
                    if r_hits > 0 {
                        dpo.rejected = rejected;
                        hits += r_hits;
                    }
                }
                if dpo_pair.as_ref().is_some_and(|d| d.chosen == d.rejected) {
                    dpo_pair = None;
                }
                was_redacted = hits > 0;
            }
        }
        if let Some(&prev_idx) = self.seen_index.get(&norm) {
            stats.skipped_duplicate_prompt += 1;
            if let (Some(new_s), Some(prev_s)) = (
                new_meta.teacher_score,
                self.kept_meta[prev_idx].teacher_score,
            ) && new_s > prev_s
            {
                self.kept_sft[prev_idx] = new_sft;
                self.kept_meta[prev_idx] = new_meta;
                self.kept_dpo[prev_idx] = dpo_pair;
                self.kept_redacted[prev_idx] = was_redacted;
            }
            return;
        }

        self.seen_index.insert(norm, self.kept_sft.len());
        self.kept_sft.push(new_sft);
        self.kept_meta.push(new_meta);
        self.kept_dpo.push(dpo_pair);
        self.kept_redacted.push(was_redacted);
    }

    fn ingest_record<F>(
        &mut self,
        rec: &Map<String, Value>,
        train_by_prompt: &BTreeMap<String, Task>,
        blocked_prompts: &BTreeSet<String>,
        options: &PrepareOptions,
        stats: &mut PrepareStats,
        evaluate_fn: &mut F,
    ) where
        F: FnMut(&Task, &str) -> GradeVerdict,
    {
        if rec.get("synthesized").and_then(Value::as_bool) != Some(true) {
            stats.skipped_not_synthesized += 1;
            return;
        }
        let Some(drafts) = rec.get("drafts").and_then(Value::as_array) else {
            stats.skipped_too_few_drafts += 1;
            return;
        };
        if drafts.len() < options.min_drafts {
            stats.skipped_too_few_drafts += 1;
            return;
        }
        let Some(raw_messages) = rec.get("messages").and_then(Value::as_array) else {
            stats.skipped_missing_user_or_final += 1;
            return;
        };
        let Some(final_raw_content) = rec
            .get("final")
            .and_then(Value::as_object)
            .and_then(|f| f.get("content"))
            .and_then(Value::as_str)
        else {
            stats.skipped_missing_user_or_final += 1;
            return;
        };
        let Some(user_prompt) = extract_last_user_prompt(raw_messages) else {
            stats.skipped_missing_user_or_final += 1;
            return;
        };
        let initial_final = strip_outer_thinking(final_raw_content);
        if user_prompt.is_empty() || initial_final.is_empty() {
            stats.skipped_missing_user_or_final += 1;
            return;
        }

        let norm = normalize_prompt(&user_prompt);
        let has_blocked_turn = raw_messages.iter().any(|m| {
            m.as_object()
                .and_then(|o| o.get("content"))
                .and_then(Value::as_str)
                .is_some_and(|c| contains_blocked_prompt(c, blocked_prompts))
        });
        if has_blocked_turn || contains_blocked_prompt(&user_prompt, blocked_prompts) {
            stats.skipped_eval_or_control_leak += 1;
            return;
        }

        let matched_task = train_by_prompt.get(&norm);
        let (final_content, selected_source, winner_verdict) =
            match resolve_turn_candidate(matched_task, initial_final, drafts, options, evaluate_fn)
            {
                CandidateResolution::Accepted {
                    final_content,
                    selected_source,
                    winner_verdict,
                } => (final_content, selected_source, winner_verdict),
                CandidateResolution::UnknownTask => {
                    stats.skipped_unknown_task += 1;
                    return;
                }
                CandidateResolution::FailedVerification => {
                    stats.skipped_failed_verification += 1;
                    return;
                }
            };

        let prompt_messages = parse_prompt_messages(raw_messages);
        let mut sft_messages = prompt_messages.clone();

        let min_score_for_dpo = match options.verification {
            VerificationMode::RequireScore { min_score } => min_score,
            VerificationMode::Unfiltered => 100,
        };
        let dpo_pair = matched_task.zip(winner_verdict).and_then(|(task, winner)| {
            mine_dpo_pair(
                task,
                winner,
                min_score_for_dpo,
                prompt_messages,
                &final_content,
                drafts,
                evaluate_fn,
            )
        });

        sft_messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: final_content,
        });
        // Both SFT (`messages`-only) and provenance outputs own their serialized message vectors.
        let new_sft = PreparedSftRow {
            messages: sft_messages.clone(),
        };
        let new_meta = build_provenance_row(
            rec,
            matched_task,
            drafts,
            winner_verdict,
            selected_source,
            sft_messages,
        );

        self.store_or_upgrade(norm, new_sft, new_meta, dpo_pair, options, stats);
    }
}

fn write_bytes_atomic(path: &Path, payload: &[u8]) -> Result<(), CapturePrepError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let tmp_path = parent.join(format!(
        ".{}.{}.tmp",
        path.file_name()
            .map_or_else(|| "out".to_string(), |n| n.to_string_lossy().into_owned()),
        uuid::Uuid::new_v4()
    ));
    let write_and_sync = || -> Result<(), std::io::Error> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(payload)?;
        file.sync_all()?;
        Ok(())
    };
    if let Err(source) = write_and_sync() {
        let _ = fs::remove_file(&tmp_path);
        return Err(CapturePrepError::Io {
            path: tmp_path.display().to_string(),
            source,
        });
    }
    fs::rename(&tmp_path, path).map_err(|source| {
        let _ = fs::remove_file(&tmp_path);
        CapturePrepError::Io {
            path: path.display().to_string(),
            source,
        }
    })
}

fn write_jsonl<T: Serialize>(path: &Path, rows: &[T]) -> Result<(), CapturePrepError> {
    let mut buf = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut buf, row)?;
        buf.push(b'\n');
    }
    write_bytes_atomic(path, &buf)
}

/// Convert raw `#3298` `moa-turns.jsonl` files into leak-checked SFT + DPO datasets.
///
/// # Errors
///
/// Returns [`CapturePrepError`] if task or capture files cannot be read or output files cannot be written.
pub fn prepare_dataset<P, F>(
    capture_paths: &[P],
    tasks_path: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    options: &PrepareOptions,
    mut evaluate_fn: F,
) -> Result<PrepareManifest, CapturePrepError>
where
    P: AsRef<Path>,
    F: FnMut(&Task, &str) -> GradeVerdict,
{
    let tasks_path = tasks_path.as_ref();
    let out_dir = out_dir.as_ref();
    let all_tasks = load_tasks(tasks_path, &[])?;
    let (train_by_prompt, blocked_prompts) = try_index_tasks_by_prompt(&all_tasks)?;

    let mut stats = PrepareStats::default();
    let mut acc = PrepAccumulator::new();

    for capture_ref in capture_paths {
        let capture_path = capture_ref.as_ref();
        let file = File::open(capture_path).map_err(|source| CapturePrepError::Io {
            path: capture_path.display().to_string(),
            source,
        })?;
        let mut reader = BufReader::new(file);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let n = reader
                .read_until(b'\n', &mut buf)
                .map_err(|source| CapturePrepError::Io {
                    path: capture_path.display().to_string(),
                    source,
                })?;
            if n == 0 {
                break;
            }
            let Ok(raw_line) = std::str::from_utf8(&buf) else {
                stats.capture_lines_read += 1;
                stats.skipped_invalid_json += 1;
                continue;
            };
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            stats.capture_lines_read += 1;

            let Ok(rec_val) = serde_json::from_str::<Value>(line) else {
                stats.skipped_invalid_json += 1;
                continue;
            };
            let Some(rec) = rec_val.as_object() else {
                stats.skipped_not_synthesized += 1;
                continue;
            };
            acc.ingest_record(
                rec,
                &train_by_prompt,
                &blocked_prompts,
                options,
                &mut stats,
                &mut evaluate_fn,
            );
        }
    }

    let dpo_rows: Vec<PreparedDpoRow> = acc.kept_dpo.into_iter().flatten().collect();
    stats.kept_examples = acc.kept_meta.len();
    stats.redacted_turns = acc.kept_redacted.iter().filter(|&&r| r).count();
    stats.kept_replay = acc
        .kept_meta
        .iter()
        .filter(|m| m.split.as_deref() == Some("train_replay"))
        .count();
    stats.kept_refined = acc.kept_meta.iter().filter(|m| m.refined).count();
    stats.kept_multi_draft = acc.kept_meta.iter().filter(|m| m.num_drafts >= 2).count();
    stats.kept_recovered_drafts = acc
        .kept_meta
        .iter()
        .filter(|m| m.selected_source.starts_with("verified_draft:"))
        .count();
    stats.kept_dpo_pairs = dpo_rows.len();

    let manifest = PrepareManifest::new(capture_paths, tasks_path, options, stats);
    write_prepared_outputs(out_dir, &acc.kept_sft, &acc.kept_meta, &dpo_rows, &manifest)?;
    Ok(manifest)
}

fn write_prepared_outputs(
    out_dir: &Path,
    sft_rows: &[PreparedSftRow],
    meta_rows: &[PreparedProvenanceRow],
    dpo_rows: &[PreparedDpoRow],
    manifest: &PrepareManifest,
) -> Result<(), CapturePrepError> {
    fs::create_dir_all(out_dir).map_err(|source| CapturePrepError::Io {
        path: out_dir.display().to_string(),
        source,
    })?;
    // Remove any previous manifest before overwriting dataset files so an interrupted
    // in-place run cannot leave stale redaction metadata paired with newly written rows.
    let manifest_path = out_dir.join("manifest.json");
    if let Err(err) = fs::remove_file(&manifest_path)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        return Err(CapturePrepError::Io {
            path: manifest_path.display().to_string(),
            source: err,
        });
    }
    write_jsonl(&out_dir.join("train_sft.jsonl"), sft_rows)?;
    write_jsonl(&out_dir.join("train_provenance.jsonl"), meta_rows)?;
    write_jsonl(&out_dir.join("train_dpo.jsonl"), dpo_rows)?;

    let mut manifest_bytes = serde_json::to_vec_pretty(manifest)?;
    manifest_bytes.push(b'\n');
    write_bytes_atomic(&manifest_path, &manifest_bytes)?;
    #[cfg(unix)]
    if let Ok(dir) = File::open(out_dir) {
        let _ = dir.sync_all();
    }
    Ok(())
}

fn format_final_tool_calls(tool_calls: &[Value]) -> Option<String> {
    let mut blocks = Vec::with_capacity(tool_calls.len());
    for tc in tool_calls {
        let obj = tc.as_object()?;
        let func = obj
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        let name = func.get("name").and_then(Value::as_str)?.trim();
        if name.is_empty() {
            return None;
        }
        let raw_args = func.get("arguments")?;
        let args_val = if let Some(s) = raw_args.as_str() {
            serde_json::from_str::<Value>(s).ok()?
        } else {
            raw_args.clone()
        };
        let call_json = serde_json::to_string(&serde_json::json!({
            "name": name,
            "arguments": args_val,
        }))
        .ok()?;
        blocks.push(format!("<tool_call>\n{call_json}\n</tool_call>"));
    }
    Some(blocks.join("\n"))
}

fn extract_final_assistant_text(final_obj: &Map<String, Value>) -> Option<String> {
    let cleaned_content = match final_obj.get("content") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => {
            let stripped = normalize_outer_thinking(raw).ok()?;
            (!stripped.is_empty()).then_some(stripped)
        }
        Some(_) => return None,
    };
    let formatted_calls = match final_obj.get("tool_calls") {
        None | Some(Value::Null) => None,
        Some(Value::Array(arr)) if arr.is_empty() => None,
        Some(Value::Array(arr)) => Some(format_final_tool_calls(arr)?),
        Some(_) => return None,
    };
    match (cleaned_content, formatted_calls) {
        (Some(text), Some(calls)) => Some(format!("{text}\n{calls}")),
        (Some(text), None) => Some(text),
        (None, Some(calls)) => Some(calls),
        (None, None) => None,
    }
}

fn is_final_truncated(rec: &Map<String, Value>, final_obj: &Map<String, Value>) -> bool {
    let top_len = rec.get("finish_reason").and_then(Value::as_str) == Some("length");
    let msg_len = final_obj.get("finish_reason").and_then(Value::as_str) == Some("length");
    top_len || msg_len
}

fn canonicalize_open_candidate<F>(
    rec: &Map<String, Value>,
    raw_text: &str,
    evaluate_fn: &mut F,
) -> GradeCandidate
where
    F: FnMut(&Map<String, Value>, &str) -> GradeVerdict,
{
    let Ok(cleaned) = normalize_outer_thinking(raw_text) else {
        let zero = GradeVerdict::default();
        return GradeCandidate {
            text: raw_text.trim().to_string(),
            verdict: zero,
            original_verdict: zero,
        };
    };
    let verdict = evaluate_fn(rec, &cleaned);
    if verdict.strict_pass || verdict.grounding_violation {
        return GradeCandidate {
            text: cleaned,
            verdict,
            original_verdict: verdict,
        };
    }
    if let ParseJsonOutcome::WrappedObject { object, .. } = parse_strict_json_object(&cleaned)
        && let Ok(canonical) = serde_json::to_string(&Value::Object(object))
    {
        let canonical_verdict = evaluate_fn(rec, &canonical);
        if canonical_verdict.score > verdict.score {
            return GradeCandidate {
                text: canonical,
                verdict: canonical_verdict,
                original_verdict: verdict,
            };
        }
    }
    GradeCandidate {
        text: cleaned,
        verdict,
        original_verdict: verdict,
    }
}

fn recover_best_open_draft<F>(
    rec: &Map<String, Value>,
    drafts: &[Value],
    min_score: u32,
    evaluate_fn: &mut F,
) -> Option<(String, String, GradeVerdict)>
where
    F: FnMut(&Map<String, Value>, &str) -> GradeVerdict,
{
    let mut best: Option<(u32, String, String, GradeVerdict)> = None;
    for draft_obj in drafts.iter().filter_map(Value::as_object) {
        if is_draft_truncated(draft_obj) {
            continue;
        }
        let d_raw = draft_obj
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if d_raw.trim().is_empty() {
            continue;
        }
        let cand = canonicalize_open_candidate(rec, d_raw, evaluate_fn);
        if cand.verdict.score >= min_score
            && !cand.verdict.grounding_violation
            && best.as_ref().is_none_or(|b| cand.verdict.score > b.0)
        {
            let model_name = draft_obj
                .get("model")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("draft")
                .to_string();
            best = Some((cand.verdict.score, cand.text, model_name, cand.verdict));
        }
    }
    best.map(|(_, text, model, verdict)| (text, model, verdict))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal DPO mining helper operates over immutable turn fields and stateful evaluator"
)]
fn mine_open_dpo_pair<F>(
    rec: &Map<String, Value>,
    synthetic_id: &str,
    winner: GradeVerdict,
    min_score: u32,
    prompt_messages: Vec<ChatMessage>,
    chosen_text: &str,
    drafts: &[Value],
    evaluate_fn: &mut F,
) -> Option<PreparedDpoRow>
where
    F: FnMut(&Map<String, Value>, &str) -> GradeVerdict,
{
    if winner.score < min_score {
        return None;
    }
    let mut best_rej: Option<(u32, String, String)> = None;
    for draft_obj in drafts.iter().filter_map(Value::as_object) {
        if is_draft_truncated(draft_obj) {
            continue;
        }
        let draft_raw = draft_obj
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let draft_text = strip_outer_thinking(draft_raw);
        if draft_text.is_empty() || draft_text == chosen_text {
            continue;
        }
        let cand = canonicalize_open_candidate(rec, draft_raw, evaluate_fn);
        if cand.text == chosen_text {
            continue;
        }
        let dg = cand.original_verdict;
        if dg.score < winner.score && best_rej.as_ref().is_none_or(|b| dg.score > b.0) {
            let rej_model = draft_obj
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            best_rej = Some((dg.score, rej_model, draft_text));
        }
    }
    let (rej_score, rej_model, rej_text) = best_rej?;
    Some(PreparedDpoRow {
        task_id: synthetic_id.to_string(),
        prompt_messages,
        chosen: chosen_text.to_string(),
        rejected: rej_text,
        chosen_score: winner.score,
        rejected_score: rej_score,
        rejected_model: rej_model,
    })
}

fn resolve_open_turn_candidate<F>(
    rec: &Map<String, Value>,
    initial_final: Option<String>,
    final_truncated: bool,
    drafts: &[Value],
    options: &PrepareOptions,
    evaluate_fn: &mut F,
) -> Option<(String, String, Option<GradeVerdict>)>
where
    F: FnMut(&Map<String, Value>, &str) -> GradeVerdict,
{
    match options.verification {
        VerificationMode::Unfiltered => {
            if final_truncated {
                return None;
            }
            let text = initial_final?;
            let verdict = evaluate_fn(rec, &text);
            Some((text, "final".to_string(), Some(verdict)))
        }
        VerificationMode::RequireScore { min_score } => {
            let mut chosen_opt: Option<(String, String, GradeVerdict)> = None;
            if !final_truncated && let Some(fin) = initial_final {
                if options.draft_recovery.is_enabled() {
                    let cand = canonicalize_open_candidate(rec, &fin, evaluate_fn);
                    if cand.text != fin && cand.verdict.score >= min_score {
                        chosen_opt =
                            Some((cand.text, "final_canonicalized".to_string(), cand.verdict));
                    } else {
                        chosen_opt = Some((fin, "final".to_string(), cand.original_verdict));
                    }
                } else {
                    let verdict = evaluate_fn(rec, &fin);
                    chosen_opt = Some((fin, "final".to_string(), verdict));
                }
            }

            let needs_rescue = chosen_opt
                .as_ref()
                .is_none_or(|(_, _, v)| v.score < min_score || v.grounding_violation);
            if needs_rescue
                && options.draft_recovery.is_enabled()
                && let Some((best_text, best_model, best_verdict)) =
                    recover_best_open_draft(rec, drafts, min_score, evaluate_fn)
            {
                chosen_opt = Some((
                    best_text,
                    format!("verified_draft:{best_model}"),
                    best_verdict,
                ));
            }

            let (text, src, verdict) = chosen_opt?;
            if verdict.score < min_score || verdict.grounding_violation {
                return None;
            }
            Some((text, src, Some(verdict)))
        }
    }
}

impl PrepAccumulator {
    fn ingest_open_record<F>(
        &mut self,
        rec: &Map<String, Value>,
        blocked_prompts: &BTreeSet<String>,
        options: &PrepareOptions,
        stats: &mut PrepareStats,
        evaluate_fn: &mut F,
    ) where
        F: FnMut(&Map<String, Value>, &str) -> GradeVerdict,
    {
        if rec.get("synthesized").and_then(Value::as_bool) != Some(true) {
            stats.skipped_not_synthesized += 1;
            return;
        }
        let Some(drafts) = rec.get("drafts").and_then(Value::as_array) else {
            stats.skipped_too_few_drafts += 1;
            return;
        };
        if drafts.len() < options.min_drafts {
            stats.skipped_too_few_drafts += 1;
            return;
        }
        let Some(raw_messages) = rec.get("messages").and_then(Value::as_array) else {
            stats.skipped_missing_user_or_final += 1;
            return;
        };
        let Some(final_obj) = rec.get("final").and_then(Value::as_object) else {
            stats.skipped_missing_user_or_final += 1;
            return;
        };
        let Some(user_prompt) = extract_last_user_prompt(raw_messages) else {
            stats.skipped_missing_user_or_final += 1;
            return;
        };
        let initial_final = extract_final_assistant_text(final_obj);
        let final_truncated = is_final_truncated(rec, final_obj);
        if user_prompt.is_empty()
            || (initial_final.is_none() && !options.draft_recovery.is_enabled())
        {
            stats.skipped_missing_user_or_final += 1;
            return;
        }

        let norm = normalize_prompt(&user_prompt);
        let has_blocked_turn = raw_messages.iter().any(|m| {
            m.as_object()
                .and_then(|o| o.get("content"))
                .and_then(Value::as_str)
                .is_some_and(|c| contains_blocked_prompt(c, blocked_prompts))
        });
        if has_blocked_turn || contains_blocked_prompt(&user_prompt, blocked_prompts) {
            stats.skipped_eval_or_control_leak += 1;
            return;
        }

        let Some((final_content, selected_source, winner_verdict)) = resolve_open_turn_candidate(
            rec,
            initial_final,
            final_truncated,
            drafts,
            options,
            evaluate_fn,
        ) else {
            stats.skipped_failed_verification += 1;
            return;
        };

        let prompt_messages = parse_prompt_messages(raw_messages);
        let contract_bytes = serde_json::to_vec(&serde_json::json!({
            "messages": &prompt_messages,
            "tools": rec.get("tools").unwrap_or(&Value::Null),
            "tool_choice": rec.get("tool_choice").unwrap_or(&Value::Null),
            "response_format": rec.get("response_format").unwrap_or(&Value::Null),
        }))
        .unwrap_or_else(|_| norm.as_bytes().to_vec());
        let dedup_key = crate::manifest::sha256_bytes(&contract_bytes);
        let synthetic_id = format!("open-{}", &dedup_key[..12]);
        let mut sft_messages = prompt_messages.clone();
        let min_score_for_dpo = match options.verification {
            VerificationMode::RequireScore { min_score } => min_score,
            VerificationMode::Unfiltered => 100,
        };
        let dpo_pair = winner_verdict.and_then(|winner| {
            mine_open_dpo_pair(
                rec,
                &synthetic_id,
                winner,
                min_score_for_dpo,
                prompt_messages,
                &final_content,
                drafts,
                evaluate_fn,
            )
        });

        sft_messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: final_content,
        });
        let new_sft = PreparedSftRow {
            messages: sft_messages.clone(),
        };
        let mut new_meta = build_provenance_row(
            rec,
            None,
            drafts,
            winner_verdict,
            selected_source,
            sft_messages,
        );
        new_meta.task_id = Some(synthetic_id);
        new_meta.split = Some("open_traffic".to_string());
        self.store_or_upgrade(dedup_key, new_sft, new_meta, dpo_pair, options, stats);
    }
}

/// Convert open-traffic `#3298` `moa-turns.jsonl` logs into SFT + DPO datasets without requiring
/// a static training task suite, optionally blocking prompts from a held-out evaluation suite.
///
/// # Errors
///
/// Returns [`CapturePrepError`] if `holdout_tasks_path` or capture files cannot be read or outputs
/// cannot be written.
pub fn prepare_open_traffic_dataset<P, F>(
    capture_paths: &[P],
    holdout_tasks_path: Option<&Path>,
    out_dir: impl AsRef<Path>,
    options: &PrepareOptions,
    mut evaluate_record_fn: F,
) -> Result<PrepareManifest, CapturePrepError>
where
    P: AsRef<Path>,
    F: FnMut(&Map<String, Value>, &str) -> GradeVerdict,
{
    let out_dir = out_dir.as_ref();
    let blocked_prompts = if let Some(holdout_path) = holdout_tasks_path {
        let all_tasks = load_tasks(holdout_path, &[])?;
        index_tasks_by_prompt(&all_tasks).1
    } else {
        BTreeSet::new()
    };

    let mut stats = PrepareStats::default();
    let mut acc = PrepAccumulator::new();
    for capture_ref in capture_paths {
        let capture_path = capture_ref.as_ref();
        let file = File::open(capture_path).map_err(|source| CapturePrepError::Io {
            path: capture_path.display().to_string(),
            source,
        })?;
        let mut reader = BufReader::new(file);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let n = reader
                .read_until(b'\n', &mut buf)
                .map_err(|source| CapturePrepError::Io {
                    path: capture_path.display().to_string(),
                    source,
                })?;
            if n == 0 {
                break;
            }
            let Ok(raw_line) = std::str::from_utf8(&buf) else {
                stats.capture_lines_read += 1;
                stats.skipped_invalid_json += 1;
                continue;
            };
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            stats.capture_lines_read += 1;
            let Ok(rec_val) = serde_json::from_str::<Value>(line) else {
                stats.skipped_invalid_json += 1;
                continue;
            };
            let Some(rec) = rec_val.as_object() else {
                stats.skipped_not_synthesized += 1;
                continue;
            };
            acc.ingest_open_record(
                rec,
                &blocked_prompts,
                options,
                &mut stats,
                &mut evaluate_record_fn,
            );
        }
    }

    let dpo_rows: Vec<PreparedDpoRow> = acc.kept_dpo.into_iter().flatten().collect();
    stats.kept_examples = acc.kept_meta.len();
    stats.redacted_turns = acc.kept_redacted.iter().filter(|&&r| r).count();
    stats.kept_refined = acc.kept_meta.iter().filter(|m| m.refined).count();
    stats.kept_multi_draft = acc.kept_meta.iter().filter(|m| m.num_drafts >= 2).count();
    stats.kept_recovered_drafts = acc
        .kept_meta
        .iter()
        .filter(|m| m.selected_source.starts_with("verified_draft:"))
        .count();
    stats.kept_dpo_pairs = dpo_rows.len();

    let tasks_label = holdout_tasks_path.unwrap_or_else(|| Path::new("open-traffic"));
    let manifest = PrepareManifest::new(capture_paths, tasks_label, options, stats);
    write_prepared_outputs(out_dir, &acc.kept_sft, &acc.kept_meta, &dpo_rows, &manifest)?;
    Ok(manifest)
}
