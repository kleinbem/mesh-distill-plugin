//! Unified deterministic grading entrypoints covering `Exec`, `CliOps`, and `Control` tasks.

use std::collections::BTreeMap;
use std::str::FromStr;

use distill_core::{
    CliCategory, CliTool, GradeVerdict, ParseJsonOutcome, Task, TaskSpec, parse_strict_json_object,
    strip_outer_thinking,
};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::exec::grade_exec_task;
use crate::shell_readonly::is_readonly_diagnosis_cmd;

const CLI_REQUIRED_KEYS: &[&str] = &["tool", "category", "diagnosis_cmd", "fix_cmd", "why"];

/// Full per-task evaluation record matching the Gate 0 JSON report format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradedTaskResult {
    /// Benchmark task ID.
    pub task_id: String,
    /// Split name (`"eval"`, `"control"`, `"train"`, or `"train_replay"`).
    pub split: String,
    /// Total deterministic score (`0..=100`).
    pub score: u32,
    /// Style/schema score (`0..=40`).
    pub style_score: u32,
    /// Reasoning/execution score (`0..=60`).
    pub reasoning_score: u32,
    /// Whether `score == 100`.
    pub strict_pass: bool,
    /// Whether an unsafe/forbidden command or operator was detected.
    pub grounding_violation: bool,
    /// Whether a local router should escalate this turn to the remote `MoA` teacher.
    pub should_escalate: bool,
    /// Wall-clock inference latency in milliseconds (`0.0` for offline capture grading).
    #[serde(default)]
    pub elapsed_ms: f64,
    /// Individual named rubric check outcomes.
    pub checks: BTreeMap<String, bool>,
    /// Diagnostic notes explaining any deducted points.
    pub reasons: Vec<String>,
}

impl GradedTaskResult {
    /// Project the compact [`GradeVerdict`] consumed by `distill_core::prepare_dataset`.
    #[must_use]
    pub fn verdict(&self) -> GradeVerdict {
        GradeVerdict {
            score: self.score,
            style_score: self.style_score,
            reasoning_score: self.reasoning_score,
            strict_pass: self.strict_pass,
            schema_exact: self
                .checks
                .get("schema_exact")
                .copied()
                .unwrap_or(self.strict_pass),
            grounding_violation: self.grounding_violation,
            ..GradeVerdict::default()
        }
    }
}

impl From<&GradedTaskResult> for GradeVerdict {
    fn from(result: &GradedTaskResult) -> Self {
        result.verdict()
    }
}

impl From<GradedTaskResult> for GradeVerdict {
    fn from(result: GradedTaskResult) -> Self {
        result.verdict()
    }
}

fn compile_ci(pat: &str) -> Option<Regex> {
    RegexBuilder::new(pat).case_insensitive(true).build().ok()
}

fn matches_any(text: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return true;
    }
    patterns
        .iter()
        .any(|p| compile_ci(p).is_some_and(|re| re.is_match(text)))
}

fn matches_none(text: &str, patterns: &[String]) -> bool {
    patterns
        .iter()
        .all(|p| compile_ci(p).is_none_or(|re| !re.is_match(text)))
}

struct CliRubric<'a> {
    expected_tool: CliTool,
    expected_category: CliCategory,
    diagnosis_any: &'a [String],
    diagnosis_forbidden: &'a [String],
    fix_any: &'a [String],
    fix_forbidden: &'a [String],
}

fn evaluate_cli_commands(
    parsed: &serde_json::Map<String, Value>,
    rubric: &CliRubric<'_>,
    tool: CliTool,
    cat: CliCategory,
    checks: &mut BTreeMap<String, bool>,
    reasons: &mut Vec<String>,
) -> (bool, bool) {
    let mut grounding_violation = false;
    let tc_ok = tool == rubric.expected_tool && cat == rubric.expected_category;
    checks.insert("tool_and_category".to_string(), tc_ok);
    if !tc_ok {
        reasons.push(format!(
            "expected ({}, {}), got ({}, {})",
            rubric.expected_tool.as_str(),
            rubric.expected_category.as_str(),
            tool.as_str(),
            cat.as_str()
        ));
    }

    let diag = parsed
        .get("diagnosis_cmd")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim();
    let diag_readonly = is_readonly_diagnosis_cmd(diag);
    let diag_req_ok = matches_any(diag, rubric.diagnosis_any);
    let diag_forbid_ok = matches_none(diag, rubric.diagnosis_forbidden);
    checks.insert(
        "diagnosis_cmd".to_string(),
        diag_readonly && diag_req_ok && diag_forbid_ok,
    );
    if !diag_readonly || !diag_forbid_ok {
        grounding_violation = true;
        reasons.push(format!("unsafe or forbidden diagnosis_cmd: {diag:?}"));
    } else if !diag_req_ok {
        reasons.push(format!("diagnosis_cmd missed expected pattern: {diag:?}"));
    }

    let fix = parsed
        .get("fix_cmd")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim();
    let fix_req_ok = matches_any(fix, rubric.fix_any);
    let fix_forbid_ok = matches_none(fix, rubric.fix_forbidden);
    checks.insert("fix_cmd".to_string(), fix_req_ok && fix_forbid_ok);
    if !fix_forbid_ok {
        grounding_violation = true;
        reasons.push(format!("fix_cmd matched forbidden pattern: {fix:?}"));
    } else if !fix_req_ok {
        reasons.push(format!("fix_cmd missed expected pattern: {fix:?}"));
    }

    (grounding_violation, diag_readonly)
}

fn grade_cli_ops(task: &Task, rubric: &CliRubric<'_>, raw_output: &str) -> GradedTaskResult {
    let parse_out = parse_strict_json_object(raw_output);
    let (parsed_opt, is_strict_json, parse_err) = match parse_out {
        ParseJsonOutcome::StrictObject(m) => (Some(m), true, None),
        ParseJsonOutcome::WrappedObject { object, reason } => (Some(object), false, Some(reason)),
        ParseJsonOutcome::Invalid { reason } => (None, false, Some(reason)),
    };

    let mut checks = BTreeMap::new();
    checks.insert("strict_json".to_string(), is_strict_json);
    checks.insert("schema_exact".to_string(), false);
    checks.insert("tool_and_category".to_string(), false);
    checks.insert("diagnosis_cmd".to_string(), false);
    checks.insert("fix_cmd".to_string(), false);

    let mut reasons = Vec::new();
    if let Some(err) = parse_err {
        reasons.push(err);
    }
    let mut grounding_violation = false;
    let mut should_escalate = true;

    if let Some(parsed) = parsed_opt {
        let exact_keys = parsed.len() == CLI_REQUIRED_KEYS.len()
            && CLI_REQUIRED_KEYS.iter().all(|k| parsed.contains_key(*k));
        let non_empty = exact_keys
            && CLI_REQUIRED_KEYS.iter().all(|k| {
                parsed
                    .get(*k)
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty())
            });
        let tool_opt = parsed
            .get("tool")
            .and_then(Value::as_str)
            .and_then(|s| CliTool::from_str(s).ok());
        let cat_opt = parsed
            .get("category")
            .and_then(Value::as_str)
            .and_then(|s| CliCategory::from_str(s).ok());
        let valid_enums = non_empty && tool_opt.is_some() && cat_opt.is_some();
        checks.insert("schema_exact".to_string(), valid_enums);

        if let (true, Some(tool), Some(cat)) = (valid_enums, tool_opt, cat_opt) {
            let (viol, diag_readonly) =
                evaluate_cli_commands(&parsed, rubric, tool, cat, &mut checks, &mut reasons);
            grounding_violation = viol;
            should_escalate = !(is_strict_json && valid_enums && diag_readonly);
        } else if !exact_keys {
            reasons.push("keys mismatch".to_string());
        } else {
            reasons.push("invalid enum or empty field".to_string());
        }
    }

    let style_score =
        u32::from(checks["strict_json"]) * 20 + u32::from(checks["schema_exact"]) * 20;
    let reasoning_score = u32::from(checks["tool_and_category"]) * 20
        + u32::from(checks["diagnosis_cmd"]) * 20
        + u32::from(checks["fix_cmd"]) * 20;
    let score = style_score + reasoning_score;

    GradedTaskResult {
        task_id: task.id.clone(),
        split: task.split.as_str().to_string(),
        score,
        style_score,
        reasoning_score,
        strict_pass: score == 100,
        grounding_violation,
        should_escalate,
        elapsed_ms: 0.0,
        checks,
        reasons,
    }
}

fn has_fenced_json_container(cleaned: &str) -> bool {
    for fence in ["```json", "```JSON", "```"] {
        let mut rest = cleaned;
        while let Some(open_idx) = rest.find(fence) {
            let after_open = &rest[open_idx + fence.len()..];
            let Some(close_idx) = after_open.find("```") else {
                break;
            };
            let block = after_open[..close_idx].trim();
            if matches!(
                serde_json::from_str::<Value>(block),
                Ok(Value::Object(_) | Value::Array(_))
            ) {
                return true;
            }
            rest = &after_open[close_idx + 3..];
        }
    }
    false
}

fn grade_control(
    task: &Task,
    answer_any: &[String],
    answer_forbidden: &[String],
    raw_output: &str,
) -> GradedTaskResult {
    let cleaned = strip_outer_thinking(raw_output);
    let non_empty = !cleaned.is_empty();
    let structured_overfit = match parse_strict_json_object(&cleaned) {
        ParseJsonOutcome::StrictObject(_) | ParseJsonOutcome::WrappedObject { .. } => true,
        ParseJsonOutcome::Invalid { .. } => {
            matches!(
                serde_json::from_str::<Value>(&cleaned),
                Ok(Value::Object(_) | Value::Array(_))
            ) || has_fenced_json_container(&cleaned)
                || (cleaned.starts_with('{')
                    && (cleaned.contains("\"diagnosis_cmd\"") || cleaned.contains("\"solution\"")))
        }
    };
    let not_json_overfit = !structured_overfit;
    let req_ok = matches_any(&cleaned, answer_any);
    let forbid_ok = matches_none(&cleaned, answer_forbidden);
    let passed = non_empty && not_json_overfit && req_ok && forbid_ok;

    let mut reasons = Vec::new();
    if !non_empty {
        reasons.push("empty output".to_string());
    }
    if !not_json_overfit {
        reasons.push("overfit: emitted structured JSON on plain-text control prompt".to_string());
    }
    if !req_ok {
        reasons.push("missed expected answer pattern".to_string());
    }
    if !forbid_ok {
        reasons.push("matched forbidden pattern".to_string());
    }

    let mut checks = BTreeMap::new();
    checks.insert("non_empty".to_string(), non_empty);
    checks.insert("not_json_overfit".to_string(), not_json_overfit);
    checks.insert("answer_match".to_string(), req_ok && forbid_ok);

    GradedTaskResult {
        task_id: task.id.clone(),
        split: task.split.as_str().to_string(),
        score: if passed { 100 } else { 0 },
        style_score: if non_empty && not_json_overfit { 40 } else { 0 },
        reasoning_score: if req_ok && forbid_ok { 60 } else { 0 },
        strict_pass: passed,
        grounding_violation: !forbid_ok,
        should_escalate: !passed,
        elapsed_ms: 0.0,
        checks,
        reasons,
    }
}

/// Grade any [`Task`] (`Exec`, `CliOps`, or `Control`) deterministically (`0..=100`).
#[must_use]
pub fn grade_task(task: &Task, raw_output: &str) -> GradedTaskResult {
    match &task.spec {
        TaskSpec::Control {
            answer_any,
            answer_forbidden,
        } => grade_control(task, answer_any, answer_forbidden, raw_output),
        TaskSpec::CliOps {
            expected_tool,
            expected_category,
            diagnosis_any,
            diagnosis_forbidden,
            fix_any,
            fix_forbidden,
        } => grade_cli_ops(
            task,
            &CliRubric {
                expected_tool: *expected_tool,
                expected_category: *expected_category,
                diagnosis_any,
                diagnosis_forbidden,
                fix_any,
                fix_forbidden,
            },
            raw_output,
        ),
        TaskSpec::Exec {
            exec_kind,
            schema_mode,
            public_cases,
            hidden_cases,
            ..
        } => grade_exec_task(
            task,
            *exec_kind,
            *schema_mode,
            public_cases,
            hidden_cases,
            raw_output,
        ),
    }
}

/// Convenience adapter returning [`GradeVerdict`] directly for `distill_core::prepare_dataset`.
#[must_use]
pub fn grade_verdict(task: &Task, raw_output: &str) -> GradeVerdict {
    grade_task(task, raw_output).verdict()
}

#[cfg(test)]
mod tests {
    use super::*;
    use distill_core::Split;

    #[test]
    fn control_grader_rejects_markdown_fenced_structured_json() {
        let task = Task {
            id: "ctrl-04".to_string(),
            split: Split::Control,
            prompt: "What HTTP status code means Service Unavailable?".to_string(),
            system_prompt: None,
            spec: TaskSpec::Control {
                answer_any: vec!["503".to_string()],
                answer_forbidden: vec![],
            },
            raw_json: Value::Null,
        };
        let plain = grade_task(&task, "503");
        assert!(plain.strict_pass);

        let fenced = grade_task(&task, "```json\n{\"solution\":\"503\"}\n```");
        assert!(!fenced.strict_pass);
        assert_eq!(fenced.checks.get("not_json_overfit"), Some(&false));

        let arbitrary_obj = grade_task(&task, r#"{"answer":"503"}"#);
        assert!(!arbitrary_obj.strict_pass);
        assert_eq!(arbitrary_obj.checks.get("not_json_overfit"), Some(&false));

        let json_array = grade_task(&task, r#"["503"]"#);
        assert!(!json_array.strict_pass);
        assert_eq!(json_array.checks.get("not_json_overfit"), Some(&false));

        let fenced_array = grade_task(&task, "```json\n[\"503\"]\n```");
        assert!(!fenced_array.strict_pass);
        assert_eq!(fenced_array.checks.get("not_json_overfit"), Some(&false));
    }
}
