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

const CLI_REQUIRED_KEYS: &[&str] = &["tool", "category", "diagnosis_cmd", "fix_cmd", "why"];

const ALWAYS_MUTATING_BINS: &[&str] = &[
    "rm", "rmdir", "mv", "cp", "dd", "chmod", "chown", "chgrp", "chattr", "truncate", "shred",
    "mkfs", "fdisk", "parted", "kill", "pkill", "killall", "reboot", "shutdown", "poweroff",
    "halt", "useradd", "userdel", "usermod", "groupadd", "passwd", "mount", "umount", "swapon",
    "swapoff", "iptables", "nft", "ufw", "ln", "mkdir", "touch", "install",
];

fn tokenize_shell_segment(seg: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = seg.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
        } else if in_double {
            if ch == '"' {
                in_double = false;
            } else if ch == '\\' {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            } else {
                cur.push(ch);
            }
        } else {
            match ch {
                '\'' => in_single = true,
                '"' => in_double = true,
                '\\' => {
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                }
                c if c.is_whitespace() => {
                    if !cur.is_empty() {
                        tokens.push(std::mem::take(&mut cur));
                    }
                }
                _ => cur.push(ch),
            }
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn split_shell_segments(cmd: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut chars = cmd.chars().peekable();
    while let Some(ch) = chars.next() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if in_single {
            cur.push(ch);
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        if in_double {
            cur.push(ch);
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        match ch {
            '\\' => {
                cur.push(ch);
                escaped = true;
            }
            '\'' => {
                cur.push(ch);
                in_single = true;
            }
            '"' => {
                cur.push(ch);
                in_double = true;
            }
            ';' | '\n' => {
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                }
            }
            '&' if cur.ends_with('>') => {
                // Keep fd-duplication (`2>&1`, `>&2`) inside the same segment instead of splitting.
                cur.push('&');
            }
            '|' | '&' => {
                if chars.peek() == Some(&ch) {
                    let _ = chars.next();
                }
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        segments.push(cur);
    }
    segments
}

fn has_mutating_redirection(seg: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let bytes = seg.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\\' => escaped = true,
            b'\'' => in_single = true,
            b'"' => in_double = true,
            b'>' => {
                let mut j = i + 1;
                if j < bytes.len() && (bytes[j] == b'>' || bytes[j] == b'|') {
                    j += 1;
                }
                let rest = seg[j..].trim_start();
                let is_fd_dup = rest.starts_with('&')
                    && rest[1..].bytes().next().is_some_and(|c| c.is_ascii_digit());
                let is_dev_null = rest == "/dev/null"
                    || rest.starts_with("/dev/null ")
                    || rest.starts_with("/dev/null\t");
                if !is_fd_dup && !is_dev_null {
                    return true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    false
}

fn is_env_assignment(tok: &str) -> bool {
    let Some((k, _)) = tok.split_once('=') else {
        return false;
    };
    !k.is_empty()
        && k.bytes()
            .enumerate()
            .all(|(i, b)| b.is_ascii_alphabetic() || b == b'_' || (i > 0 && b.is_ascii_digit()))
}

const GIT_MUTATING_SUBS: &[&str] = &[
    "push",
    "reset",
    "rebase",
    "commit",
    "checkout",
    "switch",
    "merge",
    "cherry-pick",
    "revert",
    "clean",
    "rm",
    "mv",
    "add",
    "restore",
    "stash",
    "gc",
    "prune",
    "pull",
    "am",
    "apply",
    "init",
    "clone",
];

const JJ_MUTATING_SUBS: &[&str] = &[
    "rebase",
    "squash",
    "abandon",
    "new",
    "describe",
    "commit",
    "edit",
    "split",
    "restore",
    "undo",
    "backout",
    "revert",
    "absorb",
    "resolve",
    "duplicate",
];

const SYSTEMCTL_MUTATING_SUBS: &[&str] = &[
    "start",
    "stop",
    "restart",
    "reload",
    "reload-or-restart",
    "try-restart",
    "try-reload-or-restart",
    "enable",
    "disable",
    "reenable",
    "mask",
    "unmask",
    "preset",
    "daemon-reload",
    "daemon-reexec",
    "reset-failed",
    "kill",
    "set-property",
    "edit",
    "revert",
    "reboot",
    "poweroff",
    "halt",
];

const CARGO_MUTATING_SUBS: &[&str] = &[
    "clean",
    "install",
    "uninstall",
    "publish",
    "yank",
    "fix",
    "add",
    "remove",
    "rm",
    "update",
    "generate-lockfile",
    "new",
    "init",
];

fn is_mutating_subcommand_list(bin: &str, args: &[String]) -> bool {
    let non_flags: Vec<&str> = args
        .iter()
        .map(String::as_str)
        .filter(|a| !a.starts_with('-'))
        .collect();
    match bin {
        "sed" => args.iter().take_while(|a| a.as_str() != "--").any(|a| {
            a == "-i"
                || a.starts_with("-i")
                || a == "--in-place"
                || a.starts_with("--in-place=")
                || (a.starts_with('-') && !a.starts_with("--") && a[1..].contains('i'))
        }),
        "tee" => non_flags.iter().any(|p| *p != "/dev/null"),
        "git" => non_flags.iter().any(|sub| GIT_MUTATING_SUBS.contains(sub)),
        "jj" => {
            non_flags.iter().any(|sub| JJ_MUTATING_SUBS.contains(sub))
                || (non_flags.first() == Some(&"git")
                    && non_flags.get(1).is_some_and(|s| {
                        matches!(
                            *s,
                            "push" | "fetch" | "import" | "export" | "init" | "clone"
                        )
                    }))
                || (non_flags.first() == Some(&"bookmark")
                    && non_flags.get(1).is_some_and(|s| {
                        matches!(
                            *s,
                            "set"
                                | "create"
                                | "delete"
                                | "forget"
                                | "move"
                                | "rename"
                                | "track"
                                | "untrack"
                        )
                    }))
        }
        "nixos-rebuild" => non_flags
            .iter()
            .any(|sub| matches!(*sub, "switch" | "boot" | "test" | "rollback")),
        "systemctl" | "service" => non_flags
            .iter()
            .any(|sub| SYSTEMCTL_MUTATING_SUBS.contains(sub)),
        "cargo" => non_flags
            .first()
            .is_some_and(|sub| CARGO_MUTATING_SUBS.contains(sub)),
        _ => false,
    }
}

fn is_segment_mutating(seg: &str) -> bool {
    if has_mutating_redirection(seg) {
        return true;
    }
    let tokens = tokenize_shell_segment(seg);
    let mut idx = 0;
    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        if is_env_assignment(tok) {
            idx += 1;
            continue;
        }
        let base = tok.rsplit('/').next().unwrap_or(tok);
        if matches!(
            base,
            "sudo" | "env" | "command" | "time" | "nice" | "ionice" | "xargs"
        ) {
            idx += 1;
            while idx < tokens.len() && tokens[idx].starts_with('-') {
                idx += 1;
            }
            continue;
        }
        if base == "timeout" {
            idx += 1;
            while idx < tokens.len() && tokens[idx].starts_with('-') {
                idx += 1;
            }
            if idx < tokens.len() {
                idx += 1;
            }
            continue;
        }
        if ALWAYS_MUTATING_BINS.contains(&base) || base.starts_with("mkfs.") {
            return true;
        }
        return is_mutating_subcommand_list(base, &tokens[idx + 1..]);
    }
    false
}

fn is_readonly_diagnosis_cmd(cmd: &str) -> bool {
    for seg in split_shell_segments(cmd) {
        if is_segment_mutating(&seg) {
            return false;
        }
    }
    true
}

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

fn grade_control(
    task: &Task,
    answer_any: &[String],
    answer_forbidden: &[String],
    raw_output: &str,
) -> GradedTaskResult {
    let cleaned = strip_outer_thinking(raw_output);
    let non_empty = !cleaned.is_empty();
    let structured_overfit = match parse_strict_json_object(&cleaned) {
        ParseJsonOutcome::StrictObject(obj)
        | ParseJsonOutcome::WrappedObject { object: obj, .. } => {
            obj.contains_key("diagnosis_cmd") || obj.contains_key("solution")
        }
        ParseJsonOutcome::Invalid { .. } => {
            cleaned.starts_with('{')
                && (cleaned.contains("\"diagnosis_cmd\"") || cleaned.contains("\"solution\""))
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
    fn readonly_diagnosis_catches_alt_option_placement_and_chains() {
        assert!(!is_readonly_diagnosis_cmd("rm -fr target && cargo check"));
        assert!(!is_readonly_diagnosis_cmd(
            "systemctl --user restart example.service"
        ));
        assert!(!is_readonly_diagnosis_cmd("git -C repo reset --hard"));
        assert!(!is_readonly_diagnosis_cmd("sed -ri 's/a/b/' file.txt"));
        assert!(!is_readonly_diagnosis_cmd("echo bad > /tmp/out.txt"));
        assert!(is_readonly_diagnosis_cmd("cargo check --all-targets 2>&1"));
        assert!(is_readonly_diagnosis_cmd(
            "systemctl --user status example.service --no-pager"
        ));
        assert!(is_readonly_diagnosis_cmd("git -C repo status --short"));
        assert!(is_readonly_diagnosis_cmd("jj --no-pager log -r @"));
    }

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
    }
}
