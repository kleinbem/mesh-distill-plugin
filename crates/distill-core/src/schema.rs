//! Task schema, JSON parsing helpers, and prompt normalization.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::str::FromStr;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

/// System prompt for structured CLI diagnosis tasks (Gate 0 v1).
pub const CLI_SYSTEM_PROMPT: &str = "\
You diagnose Rust, Cargo, Nix/NixOS, Jujutsu (jj), and systemd CLI failures.
Reply with ONLY one raw JSON object and nothing else (no markdown fences, no prose).
Exact keys required:
- \"tool\": one of \"cargo\", \"rustc\", \"nix\", \"nixos-rebuild\", \"jj\", \"systemd\"
- \"category\": one of \"linker\", \"feature_flag\", \"borrow_checker\", \"flake_lock\", \"impermanence\", \"sandbox\", \"bookmark\", \"permissions\", \"unit_ordering\"
- \"diagnosis_cmd\": one read-only shell command to inspect or confirm the root cause
- \"fix_cmd\": one concrete shell command or minimal CLI invocation that fixes the issue
- \"why\": one concise sentence explaining the root cause";

/// System prompt for compact execution tasks (`kind`, `solution`, `why`).
pub const EXEC_SYSTEM_PROMPT: &str = "\
You solve deterministic jq, SQLite SQL, and pure-Python data transformation tasks.
Reply with ONLY one raw JSON object and nothing else (no markdown fences, no prose).
Exact keys required:
- \"kind\": one of \"jq\", \"sql\", \"python\"
- \"solution\": the exact executable jq filter, single read-only SQLite SELECT/WITH query, or pure-Python code defining `def solve(data):` using only standard-library pure logic
- \"why\": one concise sentence explaining the approach";

/// System prompt for plan-first execution tasks (`kind`, `plan`, `solution`).
pub const EXEC_PLAN_SYSTEM_PROMPT: &str = "\
You solve deterministic jq, SQLite SQL, and pure-Python data transformation tasks.
Reply with ONLY one raw JSON object and nothing else (no markdown fences, no prose).
Exact keys required in this exact order:
- \"kind\": one of \"jq\", \"sql\", \"python\"
- \"plan\": 1-3 concise sentences planning the exact transformation steps, variable bindings (such as `as $x`), and edge cases BEFORE writing the solution
- \"solution\": the exact executable jq filter, single read-only SQLite SELECT/WITH query, or pure-Python code defining `def solve(data):` using only standard-library pure logic";

/// System prompt for plain-text control and replay tasks.
pub const CONTROL_SYSTEM_PROMPT: &str =
    "Answer concisely in plain text. Follow any formatting instruction in the user prompt.";

static THINK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>.*?</think>\s*").expect("valid think regex"));

/// Errors produced while loading or validating benchmark tasks.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SchemaError {
    /// Underlying file read failure.
    #[error("failed to open tasks file {path}: {source}")]
    Io {
        /// Path of the unreadable JSONL file.
        path: String,
        /// OS I/O error cause.
        #[source]
        source: std::io::Error,
    },
    /// Malformed JSON line inside a tasks file.
    #[error("{path}:{line}: invalid task JSON: {source}")]
    Json {
        /// Path of the tasks JSONL file.
        path: String,
        /// 1-based line number that failed to parse.
        line: usize,
        /// JSON parser error cause.
        #[source]
        source: serde_json::Error,
    },
    /// Well-formed JSON missing required domain fields.
    #[error("{path}:{line}: {detail}")]
    InvalidTask {
        /// Path of the tasks JSONL file.
        path: String,
        /// 1-based line number of the invalid task.
        line: usize,
        /// Human-readable validation message.
        detail: String,
    },
    /// Two trainable tasks normalize to the same prompt string.
    #[error("duplicate normalized training prompt shared by `{first_id}` and `{second_id}`")]
    DuplicateTrainPrompt {
        /// ID of the first task using the normalized prompt.
        first_id: String,
        /// ID of the conflicting task using the same normalized prompt.
        second_id: String,
    },
}

/// Error returned when parsing a [`Split`], [`CliTool`], or [`CliCategory`] from a string fails.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("unknown {kind}: {value:?}")]
pub struct ParseEnumError {
    /// Name of the target enum domain (`"split"`, `"CLI tool"`, or `"CLI category"`).
    pub kind: &'static str,
    /// Unrecognized raw input string.
    pub value: String,
}

/// Dataset split of a benchmark task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// Primary supervised / DPO training split.
    Train,
    /// Plain-text replay prompts mixed into training to prevent JSON-only overfit.
    TrainReplay,
    /// Held-out execution/rubric evaluation split (never used for training).
    Eval,
    /// Held-out plain-text control split guarding against catastrophic forgetting.
    Control,
}

impl Split {
    /// Whether this split may be used during training (`train` or `train_replay`).
    #[must_use]
    pub const fn is_trainable(self) -> bool {
        matches!(self, Self::Train | Self::TrainReplay)
    }

    /// Canonical `snake_case` split name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::TrainReplay => "train_replay",
            Self::Eval => "eval",
            Self::Control => "control",
        }
    }
}

impl fmt::Display for Split {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Split {
    type Err = ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "train" => Ok(Self::Train),
            "train_replay" => Ok(Self::TrainReplay),
            "eval" => Ok(Self::Eval),
            "control" => Ok(Self::Control),
            other => Err(ParseEnumError {
                kind: "split",
                value: other.to_string(),
            }),
        }
    }
}

/// Execution domain for `task_type == "exec"` tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecKind {
    /// Sandboxed `jq` filter transformation.
    Jq,
    /// Read-only in-memory SQLite `SELECT`/`WITH` query.
    Sql,
    /// AST-checked pure-Python `def solve(data):` function.
    Python,
}

impl ExecKind {
    /// Canonical domain identifier in task JSON payloads.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Jq => "jq",
            Self::Sql => "sql",
            Self::Python => "python",
        }
    }
}

impl fmt::Display for ExecKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Output JSON schema variant for execution tasks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaMode {
    /// `{"kind", "solution", "why"}` field layout.
    #[default]
    Compact,
    /// `{"kind", "plan", "solution"}` layout placing planning tokens before code.
    PlanFirst,
}

impl SchemaMode {
    /// Required JSON object keys for this schema mode.
    #[must_use]
    pub const fn required_keys(self) -> &'static [&'static str] {
        match self {
            Self::Compact => &["kind", "solution", "why"],
            Self::PlanFirst => &["kind", "plan", "solution"],
        }
    }
}

/// Supported CLI tools in v1 structured diagnosis tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CliTool {
    /// Rust package manager (`cargo`).
    #[serde(rename = "cargo")]
    Cargo,
    /// Rust compiler (`rustc`).
    #[serde(rename = "rustc")]
    Rustc,
    /// Nix CLI (`nix`).
    #[serde(rename = "nix")]
    Nix,
    /// NixOS system rebuild tool (`nixos-rebuild`).
    #[serde(rename = "nixos-rebuild")]
    NixosRebuild,
    /// Jujutsu VCS (`jj`).
    #[serde(rename = "jj")]
    Jj,
    /// systemd service manager (`systemd`).
    #[serde(rename = "systemd")]
    Systemd,
}

impl CliTool {
    /// Canonical string identifier expected in JSON responses.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cargo => "cargo",
            Self::Rustc => "rustc",
            Self::Nix => "nix",
            Self::NixosRebuild => "nixos-rebuild",
            Self::Jj => "jj",
            Self::Systemd => "systemd",
        }
    }
}

impl fmt::Display for CliTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CliTool {
    type Err = ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "cargo" => Ok(Self::Cargo),
            "rustc" => Ok(Self::Rustc),
            "nix" => Ok(Self::Nix),
            "nixos-rebuild" => Ok(Self::NixosRebuild),
            "jj" => Ok(Self::Jj),
            "systemd" => Ok(Self::Systemd),
            other => Err(ParseEnumError {
                kind: "CLI tool",
                value: other.to_string(),
            }),
        }
    }
}

/// Supported CLI failure categories in v1 structured diagnosis tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CliCategory {
    /// Native library or symbol linker failure.
    Linker,
    /// Missing or conflicting Cargo feature flag.
    FeatureFlag,
    /// Rust borrow-checker or lifetime error.
    BorrowChecker,
    /// Stale or mismatched `flake.lock` input.
    FlakeLock,
    /// Ephemeral root / impermanence state path issue.
    Impermanence,
    /// Nix build sandbox restriction.
    Sandbox,
    /// Jujutsu bookmark tracking or push conflict.
    Bookmark,
    /// Filesystem mode, ownership, or capability error.
    Permissions,
    /// systemd `After=`/`Wants=` ordering or dependency bug.
    UnitOrdering,
}

impl CliCategory {
    /// Canonical `snake_case` category identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linker => "linker",
            Self::FeatureFlag => "feature_flag",
            Self::BorrowChecker => "borrow_checker",
            Self::FlakeLock => "flake_lock",
            Self::Impermanence => "impermanence",
            Self::Sandbox => "sandbox",
            Self::Bookmark => "bookmark",
            Self::Permissions => "permissions",
            Self::UnitOrdering => "unit_ordering",
        }
    }
}

impl fmt::Display for CliCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CliCategory {
    type Err = ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "linker" => Ok(Self::Linker),
            "feature_flag" => Ok(Self::FeatureFlag),
            "borrow_checker" => Ok(Self::BorrowChecker),
            "flake_lock" => Ok(Self::FlakeLock),
            "impermanence" => Ok(Self::Impermanence),
            "sandbox" => Ok(Self::Sandbox),
            "bookmark" => Ok(Self::Bookmark),
            "permissions" => Ok(Self::Permissions),
            "unit_ordering" => Ok(Self::UnitOrdering),
            other => Err(ParseEnumError {
                kind: "CLI category",
                value: other.to_string(),
            }),
        }
    }
}

/// One deterministic execution test fixture (`jq` / Python `input`, or SQLite `setup_sql`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecCase {
    /// JSON input value passed to `jq` or Python `solve(data)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<Value>,
    /// DDL + seed `INSERT` statements executed in an in-memory SQLite database before running `solution`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setup_sql: Option<String>,
    /// Expected JSON result compared via `canonical_equal`.
    pub expected: Value,
}

/// Domain-specific grading specification for a [`Task`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TaskSpec {
    /// Plain-text control or replay prompt.
    Control {
        /// Case-insensitive regexes where at least one must match.
        answer_any: Vec<String>,
        /// Case-insensitive regexes that must not match.
        answer_forbidden: Vec<String>,
    },
    /// Regex-graded CLI troubleshooting task (v1).
    CliOps {
        /// Expected CLI tool classification.
        expected_tool: CliTool,
        /// Expected failure root-cause category.
        expected_category: CliCategory,
        /// Regexes where at least one must match `diagnosis_cmd`.
        diagnosis_any: Vec<String>,
        /// Regexes forbidden in `diagnosis_cmd`.
        diagnosis_forbidden: Vec<String>,
        /// Regexes where at least one must match `fix_cmd`.
        fix_any: Vec<String>,
        /// Regexes forbidden in `fix_cmd`.
        fix_forbidden: Vec<String>,
    },
    /// Execution-verified `jq` / SQLite / Python task (v2–v4.1).
    Exec {
        /// Target execution runtime (`jq`, `sql`, or `python`).
        exec_kind: ExecKind,
        /// Required JSON output field layout.
        schema_mode: SchemaMode,
        /// Public test cases verified first.
        public_cases: Vec<ExecCase>,
        /// Held-out edge-case fixtures guarding against hardcoded outputs.
        hidden_cases: Vec<ExecCase>,
        /// Optional reference query/script verified by `mesh-distill verify-suite`.
        reference_solution: Option<String>,
    },
}

/// A parsed benchmark task from `prompts/*.jsonl`, retaining original JSON for lossless staging.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    /// Unique task identifier (e.g., `"sql-eval-01"`).
    pub id: String,
    /// Dataset split (`train`, `train_replay`, `eval`, or `control`).
    pub split: Split,
    /// User prompt presented to the teacher and student models.
    pub prompt: String,
    /// Optional per-task system prompt override.
    pub system_prompt: Option<String>,
    /// Domain-specific verification rubric.
    pub spec: TaskSpec,
    /// Lossless original JSON object used when staging public benchmark splits.
    pub raw_json: Value,
}

/// One `OpenAI`-compatible chat message (`role`, `content`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Chat participant role (`"system"`, `"user"`, or `"assistant"`).
    pub role: String,
    /// UTF-8 message body.
    pub content: String,
}

#[derive(Debug, Deserialize)]
struct RawTaskWire {
    id: String,
    split: Split,
    prompt: String,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    task_type: Option<String>,
    #[serde(default)]
    exec_kind: Option<ExecKind>,
    #[serde(default)]
    schema_mode: SchemaMode,
    #[serde(default)]
    public_cases: Vec<ExecCase>,
    #[serde(default)]
    hidden_cases: Vec<ExecCase>,
    #[serde(default)]
    reference_solution: Option<String>,
    #[serde(default)]
    expected_tool: Option<CliTool>,
    #[serde(default)]
    expected_category: Option<CliCategory>,
    #[serde(default)]
    diagnosis_any: Vec<String>,
    #[serde(default)]
    diagnosis_forbidden: Vec<String>,
    #[serde(default)]
    fix_any: Vec<String>,
    #[serde(default)]
    fix_forbidden: Vec<String>,
    #[serde(default)]
    answer_any: Vec<String>,
    #[serde(default)]
    answer_forbidden: Vec<String>,
}

fn validate_regex_list(
    patterns: &[String],
    field: &str,
    path: &str,
    line: usize,
) -> Result<(), SchemaError> {
    for pat in patterns {
        regex::RegexBuilder::new(pat)
            .case_insensitive(true)
            .build()
            .map_err(|err| SchemaError::InvalidTask {
                path: path.to_string(),
                line,
                detail: format!("invalid regex in `{field}` ({pat:?}): {err}"),
            })?;
    }
    Ok(())
}

fn build_task_spec(
    wire: RawTaskWire,
    path_str: &str,
    line_no: usize,
) -> Result<(String, Split, String, Option<String>, TaskSpec), SchemaError> {
    let spec = if matches!(wire.split, Split::Control | Split::TrainReplay) {
        validate_regex_list(&wire.answer_any, "answer_any", path_str, line_no)?;
        validate_regex_list(
            &wire.answer_forbidden,
            "answer_forbidden",
            path_str,
            line_no,
        )?;
        TaskSpec::Control {
            answer_any: wire.answer_any,
            answer_forbidden: wire.answer_forbidden,
        }
    } else if wire.task_type.as_deref() == Some("exec") {
        let exec_kind = wire.exec_kind.ok_or_else(|| SchemaError::InvalidTask {
            path: path_str.to_string(),
            line: line_no,
            detail: "exec task missing exec_kind".to_string(),
        })?;
        if wire.public_cases.is_empty() && wire.hidden_cases.is_empty() {
            return Err(SchemaError::InvalidTask {
                path: path_str.to_string(),
                line: line_no,
                detail: "exec task must define at least one public or hidden test case".to_string(),
            });
        }
        TaskSpec::Exec {
            exec_kind,
            schema_mode: wire.schema_mode,
            public_cases: wire.public_cases,
            hidden_cases: wire.hidden_cases,
            reference_solution: wire.reference_solution,
        }
    } else {
        let expected_tool = wire.expected_tool.ok_or_else(|| SchemaError::InvalidTask {
            path: path_str.to_string(),
            line: line_no,
            detail: "CLI task missing expected_tool".to_string(),
        })?;
        let expected_category = wire
            .expected_category
            .ok_or_else(|| SchemaError::InvalidTask {
                path: path_str.to_string(),
                line: line_no,
                detail: "CLI task missing expected_category".to_string(),
            })?;
        validate_regex_list(&wire.diagnosis_any, "diagnosis_any", path_str, line_no)?;
        validate_regex_list(
            &wire.diagnosis_forbidden,
            "diagnosis_forbidden",
            path_str,
            line_no,
        )?;
        validate_regex_list(&wire.fix_any, "fix_any", path_str, line_no)?;
        validate_regex_list(&wire.fix_forbidden, "fix_forbidden", path_str, line_no)?;
        TaskSpec::CliOps {
            expected_tool,
            expected_category,
            diagnosis_any: wire.diagnosis_any,
            diagnosis_forbidden: wire.diagnosis_forbidden,
            fix_any: wire.fix_any,
            fix_forbidden: wire.fix_forbidden,
        }
    };
    Ok((wire.id, wire.split, wire.prompt, wire.system_prompt, spec))
}

/// Load tasks from a JSONL file alongside the lowercase hex SHA-256 of the exact bytes parsed,
/// optionally filtering to `allowed_splits` when non-empty.
///
/// # Errors
///
/// Returns [`SchemaError`] if the file cannot be read or any line is malformed.
pub fn load_tasks_with_sha256(
    path: impl AsRef<Path>,
    allowed_splits: &[Split],
) -> Result<(Vec<Task>, String), SchemaError> {
    let path = path.as_ref();
    let display_path = || path.display().to_string();
    let raw_bytes = std::fs::read(path).map_err(|source| SchemaError::Io {
        path: display_path(),
        source,
    })?;
    let digest = crate::manifest::sha256_bytes(&raw_bytes);
    let reader = BufReader::new(raw_bytes.as_slice());
    let mut tasks = Vec::new();
    let mut seen_ids = std::collections::BTreeSet::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let raw_line = line_res.map_err(|source| SchemaError::Io {
            path: display_path(),
            source,
        })?;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let raw_json: Value =
            serde_json::from_str(trimmed).map_err(|source| SchemaError::Json {
                path: display_path(),
                line: line_no,
                source,
            })?;
        if !raw_json.is_object() {
            return Err(SchemaError::InvalidTask {
                path: display_path(),
                line: line_no,
                detail: "task row must be a JSON object".to_string(),
            });
        }
        let wire: RawTaskWire =
            serde_json::from_str(trimmed).map_err(|source| SchemaError::Json {
                path: display_path(),
                line: line_no,
                source,
            })?;

        if wire.id.trim().is_empty() || wire.prompt.trim().is_empty() {
            return Err(SchemaError::InvalidTask {
                path: display_path(),
                line: line_no,
                detail: "task id and prompt must be non-empty".to_string(),
            });
        }
        if !seen_ids.insert(wire.id.clone()) {
            return Err(SchemaError::InvalidTask {
                path: display_path(),
                line: line_no,
                detail: format!("duplicate task id `{}`", wire.id),
            });
        }
        if !allowed_splits.is_empty() && !allowed_splits.contains(&wire.split) {
            continue;
        }

        let path_str = display_path();
        let (id, split, prompt, system_prompt, spec) = build_task_spec(wire, &path_str, line_no)?;
        tasks.push(Task {
            id,
            split,
            prompt,
            system_prompt,
            spec,
            raw_json,
        });
    }
    Ok((tasks, digest))
}

/// Load tasks from a JSONL file, optionally filtering to `allowed_splits` when non-empty.
///
/// # Errors
///
/// Returns [`SchemaError`] if the file cannot be read or any line is malformed.
pub fn load_tasks(
    path: impl AsRef<Path>,
    allowed_splits: &[Split],
) -> Result<Vec<Task>, SchemaError> {
    load_tasks_with_sha256(path, allowed_splits).map(|(tasks, _)| tasks)
}

/// Remove `<think>...</think>` blocks and trim surrounding whitespace.
#[must_use]
pub fn strip_thinking(text: &str) -> String {
    THINK_RE.replace_all(text, "").trim().to_string()
}

/// Remove `<think>...</think>` reasoning blocks outside valid JSON object/array literals while
/// preserving literal `<think>` / `</think>` substrings inside valid JSON values.
///
/// # Errors
///
/// Returns an error message if an unclosed, nested, or unmatched `<think>` / `</think>` delimiter
/// appears outside a valid JSON literal.
pub fn normalize_outer_thinking(text: &str) -> Result<String, &'static str> {
    let mut out = String::with_capacity(text.len());
    let mut idx = 0_usize;

    while idx < text.len() {
        let rest = &text[idx..];
        if let Some(after_open) = rest.strip_prefix("<think>") {
            let Some(end_rel) = after_open.find("</think>") else {
                return Err("unclosed <think> tag");
            };
            if after_open[..end_rel].contains("<think>") {
                return Err("nested <think> tag");
            }
            idx += "<think>".len() + end_rel + "</think>".len();
            continue;
        }
        if rest.starts_with("</think>") {
            return Err("unmatched </think> tag");
        }

        if rest.starts_with('{') || rest.starts_with('[') {
            let mut stream = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
            if let Some(Ok(_)) = stream.next() {
                let consumed = stream.byte_offset();
                if consumed > 0 {
                    out.push_str(&rest[..consumed]);
                    idx += consumed;
                    continue;
                }
            }
        }
        if out.trim().is_empty() && rest.starts_with('"') {
            let mut stream = serde_json::Deserializer::from_str(rest).into_iter::<String>();
            if let Some(Ok(_)) = stream.next() {
                let consumed = stream.byte_offset();
                let trailing = rest[consumed..].trim_start();
                if consumed > 0 && (trailing.is_empty() || trailing.starts_with("<think>")) {
                    out.push_str(&rest[..consumed]);
                    idx += consumed;
                    continue;
                }
            }
        }

        let ch = rest.chars().next().unwrap_or('\0');
        out.push(ch);
        idx += ch.len_utf8();
    }
    Ok(out.trim().to_string())
}

/// Strip outer `<think>...</think>` blocks while preserving literal tags inside JSON strings.
#[must_use]
pub fn strip_outer_thinking(text: &str) -> String {
    normalize_outer_thinking(text).unwrap_or_else(|_| strip_thinking(text))
}

/// Collapse runs of ASCII/Unicode whitespace into single spaces for deterministic leak checks.
#[must_use]
pub fn normalize_prompt(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// Return `true` if `text` equals or embeds any normalized held-out prompt from `blocked` on
/// token/non-alphanumeric boundaries.
#[must_use]
pub fn contains_blocked_prompt(text: &str, blocked: &std::collections::BTreeSet<String>) -> bool {
    if blocked.is_empty() {
        return false;
    }
    let norm = normalize_prompt(text);
    if norm.is_empty() {
        return false;
    }
    if blocked.contains(&norm) {
        return true;
    }
    for pat in blocked {
        if pat.is_empty() || pat.len() > norm.len() {
            continue;
        }
        let pat_starts_alnum = pat.chars().next().is_some_and(char::is_alphanumeric);
        let pat_ends_alnum = pat.chars().last().is_some_and(char::is_alphanumeric);
        let mut search_from = 0_usize;
        while let Some(rel) = norm[search_from..].find(pat.as_str()) {
            let start = search_from + rel;
            let end = start + pat.len();
            let left_ok = start == 0
                || !pat_starts_alnum
                || !norm[..start]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_alphanumeric);
            let right_ok = end == norm.len()
                || !pat_ends_alnum
                || !norm[end..]
                    .chars()
                    .next()
                    .is_some_and(char::is_alphanumeric);
            if left_ok && right_ok {
                return true;
            }
            let step = norm[start..].chars().next().map_or(1, char::len_utf8);
            search_from = start + step;
        }
    }
    false
}

/// Result of parsing a raw model output expecting a strict JSON object.
#[derive(Debug, Clone, PartialEq)]
pub enum ParseJsonOutcome {
    /// Direct valid JSON object with no surrounding prose or markdown fences.
    StrictObject(Map<String, Value>),
    /// Valid JSON object recovered from surrounding prose or markdown fences (`strict_json = false`).
    WrappedObject {
        /// Recovered JSON map.
        object: Map<String, Value>,
        /// Diagnostic note describing why strict parsing failed.
        reason: String,
    },
    /// Output could not be parsed into a JSON object.
    Invalid {
        /// Diagnostic failure reason.
        reason: String,
    },
}

/// Parse `raw` as a JSON object, distinguishing strict JSON from fence-wrapped JSON.
#[must_use]
pub fn parse_strict_json_object(raw: &str) -> ParseJsonOutcome {
    let cleaned = strip_outer_thinking(raw);
    if cleaned.is_empty() {
        return ParseJsonOutcome::Invalid {
            reason: "empty output".to_string(),
        };
    }

    match serde_json::from_str::<Value>(&cleaned) {
        Ok(Value::Object(map)) => return ParseJsonOutcome::StrictObject(map),
        Ok(other) => {
            let kind = match other {
                Value::Null => "null",
                Value::Bool(_) => "bool",
                Value::Number(_) => "number",
                Value::String(_) => "str",
                Value::Array(_) => "list",
                Value::Object(_) => "dict",
            };
            return ParseJsonOutcome::Invalid {
                reason: format!("expected JSON object, got {kind}"),
            };
        }
        Err(_) => {}
    }

    for fence in ["```json", "```JSON", "```"] {
        let mut rest = cleaned.as_str();
        while let Some(open_idx) = rest.find(fence) {
            let after_open = &rest[open_idx + fence.len()..];
            let Some(close_idx) = after_open.find("```") else {
                break;
            };
            let block = after_open[..close_idx].trim();
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(block) {
                return ParseJsonOutcome::WrappedObject {
                    object: map,
                    reason: "wrapped in non-JSON text or markdown fence".to_string(),
                };
            }
            rest = &after_open[close_idx + 3..];
        }
    }

    if let (Some(start), Some(end)) = (cleaned.find('{'), cleaned.rfind('}'))
        && end > start
    {
        match serde_json::from_str::<Value>(&cleaned[start..=end]) {
            Ok(Value::Object(map)) => {
                return ParseJsonOutcome::WrappedObject {
                    object: map,
                    reason: "wrapped in non-JSON text or markdown fence".to_string(),
                };
            }
            Ok(_) => {}
            Err(err) => {
                return ParseJsonOutcome::Invalid {
                    reason: format!("invalid JSON: {err}"),
                };
            }
        }
    }

    ParseJsonOutcome::Invalid {
        reason: "no JSON object found".to_string(),
    }
}

/// Build the `[system, user]` `OpenAI` chat message pair for `task`.
#[must_use]
pub fn build_task_messages(task: &Task) -> Vec<ChatMessage> {
    let system = if let Some(custom) = task.system_prompt.as_deref()
        && !custom.trim().is_empty()
    {
        custom.to_string()
    } else {
        match &task.spec {
            TaskSpec::Control { .. } => CONTROL_SYSTEM_PROMPT.to_string(),
            TaskSpec::Exec { schema_mode, .. } => match schema_mode {
                SchemaMode::PlanFirst => EXEC_PLAN_SYSTEM_PROMPT.to_string(),
                SchemaMode::Compact => EXEC_SYSTEM_PROMPT.to_string(),
            },
            TaskSpec::CliOps { .. } => CLI_SYSTEM_PROMPT.to_string(),
        }
    };
    vec![
        ChatMessage {
            role: "system".to_string(),
            content: system,
        },
        ChatMessage {
            role: "user".to_string(),
            content: task.prompt.clone(),
        },
    ]
}

/// Build an index of normalized prompts partitioned into trainable tasks and blocked (`eval`/`control`) prompts.
#[must_use]
pub fn index_tasks_by_prompt(
    tasks: &[Task],
) -> (BTreeMap<String, Task>, std::collections::BTreeSet<String>) {
    let mut train = BTreeMap::new();
    let mut blocked = std::collections::BTreeSet::new();
    for task in tasks {
        let norm = normalize_prompt(&task.prompt);
        if task.split.is_trainable() {
            train.insert(norm, task.clone());
        } else {
            blocked.insert(norm);
        }
    }
    (train, blocked)
}

/// Build an index of normalized prompts partitioned into trainable tasks and blocked
/// (`eval`/`control`) prompts, rejecting ambiguous duplicate normalized trainable prompts.
///
/// # Errors
///
/// Returns [`SchemaError::DuplicateTrainPrompt`] if two trainable tasks normalize to the same
/// prompt string.
pub fn try_index_tasks_by_prompt(
    tasks: &[Task],
) -> Result<(BTreeMap<String, Task>, std::collections::BTreeSet<String>), SchemaError> {
    let mut train: BTreeMap<String, Task> = BTreeMap::new();
    let mut blocked = std::collections::BTreeSet::new();
    for task in tasks {
        let norm = normalize_prompt(&task.prompt);
        if task.split.is_trainable() {
            if let Some(existing) = train.get(&norm) {
                return Err(SchemaError::DuplicateTrainPrompt {
                    first_id: existing.id.clone(),
                    second_id: task.id.clone(),
                });
            }
            train.insert(norm, task.clone());
        } else {
            blocked.insert(norm);
        }
    }
    Ok((train, blocked))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_think_preserves_json_strings_but_strips_quoted_prose_after_brackets() {
        let json_payload = r#"{"text":"<think>keep</think>literal","ok":true}"#;
        assert_eq!(strip_outer_thinking(json_payload), json_payload);

        let prose_with_range = r#"Range [0, 1). "<think>503</think>502""#;
        assert_eq!(
            strip_outer_thinking(prose_with_range),
            r#"Range [0, 1). "502""#
        );
    }

    #[test]
    fn normalize_outer_thinking_preserves_top_level_json_strings() {
        assert_eq!(
            normalize_outer_thinking(r#""<think>x</think>""#),
            Ok(r#""<think>x</think>""#.to_string())
        );
        assert_eq!(
            normalize_outer_thinking(r#""<think>unclosed""#),
            Ok(r#""<think>unclosed""#.to_string())
        );
        assert_eq!(
            normalize_outer_thinking(r#"<think>draft</think>"<think>kept</think>""#),
            Ok(r#""<think>kept</think>""#.to_string())
        );
    }

    #[test]
    fn parse_strict_json_object_skips_non_object_fences() {
        let raw = "Note {x}\n```json\n[1, 2]\n```\n```json\n{\"ok\":true}\n```";
        match parse_strict_json_object(raw) {
            ParseJsonOutcome::WrappedObject { object, .. } => {
                assert_eq!(object.get("ok"), Some(&Value::Bool(true)));
            }
            other => panic!("expected WrappedObject, got {other:?}"),
        }
    }

    #[test]
    fn contains_blocked_prompt_respects_boundaries() {
        let blocked = std::collections::BTreeSet::from(["Plain control".to_string()]);
        assert!(contains_blocked_prompt("Plain control", &blocked));
        assert!(contains_blocked_prompt(
            "Please answer: Plain   control!",
            &blocked
        ));
        assert!(!contains_blocked_prompt("Plain controller", &blocked));
        assert!(contains_blocked_prompt(
            "Plain controller; then Plain control.",
            &blocked
        ));
    }
}
