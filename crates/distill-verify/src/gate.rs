//! `#2575` split aggregation, paired Win/Loss/Tie statistics, and Go/No-Go promotion gate.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

use distill_core::validate_slice_tag;
use serde::{Deserialize, Serialize};

use crate::rubric::GradedTaskResult;

const DEFAULT_MIN_SLICE_COUNT: usize = 6;
const DEFAULT_MIN_SLICE_STRICT_PASS_PP_DELTA: f64 = -10.0;
const DEFAULT_MIN_SLICE_STRICT_PASS_LOSS_COUNT: usize = 3;
const DEFAULT_MIN_SLICE_REASONING_DELTA: f64 = -6.0;
/// Default minimum cumulative reasoning-point drop across a slice (3 full 60-point tasks) required
/// before a per-slice reasoning regression fails the gate, avoiding 1–2 task noise on small buckets.
const DEFAULT_MIN_SLICE_TOTAL_REASONING_LOSS: f64 = 180.0;

const fn default_min_slice_count() -> usize {
    DEFAULT_MIN_SLICE_COUNT
}

const fn default_min_slice_strict_pass_pp_delta() -> f64 {
    DEFAULT_MIN_SLICE_STRICT_PASS_PP_DELTA
}

const fn default_min_slice_strict_pass_loss_count() -> usize {
    DEFAULT_MIN_SLICE_STRICT_PASS_LOSS_COUNT
}

const fn default_min_slice_reasoning_delta() -> f64 {
    DEFAULT_MIN_SLICE_REASONING_DELTA
}

const fn default_min_slice_total_reasoning_loss() -> f64 {
    DEFAULT_MIN_SLICE_TOTAL_REASONING_LOSS
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires fn(&T) -> bool"
)]
const fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

#[expect(
    clippy::cast_precision_loss,
    reason = "benchmark counts and sample indices are well below 2^52"
)]
const fn count_f64(n: usize) -> f64 {
    n as f64
}

#[expect(
    clippy::cast_precision_loss,
    reason = "benchmark counts are well below 2^52"
)]
fn matched_pct_delta(base_hits: usize, tuned_hits: usize, count: usize) -> f64 {
    if count == 0 {
        0.0
    } else {
        let diff = i128::try_from(tuned_hits).unwrap_or(0) - i128::try_from(base_hits).unwrap_or(0);
        (100 * diff) as f64 / count_f64(count)
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "benchmark score sums are well below 2^52"
)]
fn matched_mean_delta(base_sum: u64, tuned_sum: u64, count: usize) -> f64 {
    if count == 0 {
        0.0
    } else {
        let diff = i128::from(tuned_sum) - i128::from(base_sum);
        diff as f64 / count_f64(count)
    }
}

fn round1(val: f64) -> f64 {
    if !val.is_finite() {
        return val;
    }
    // `format!("{val:.1}")` uses exact binary-to-decimal IEEE-754 half-to-even rounding,
    // matching Python's `round(val, 1)` on boundary values like `7.25` -> `7.2` and `0.15` -> `0.1`.
    let rounded = format!("{val:.1}").parse::<f64>().unwrap_or(val);
    if rounded == 0.0 { 0.0 } else { rounded }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "percentile index is clamped to 0..ordered.len()"
)]
fn percentile(values: &[f64], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let idx = count_f64(ordered.len() - 1) * (pct / 100.0);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        return round1(ordered[lo]);
    }
    let frac = idx - count_f64(lo);
    round1(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)
}

fn normalize_slice(raw: Option<&str>) -> Option<&str> {
    raw.map(str::trim).filter(|s| !s.is_empty())
}

fn escape_md_code_cell(raw: &str) -> String {
    raw.replace(['\r', '\n'], " ")
        .replace('|', "\\|")
        .replace('`', "'")
}

/// Aggregated metrics for a single named task slice inside a split (e.g. `"sql"`, `"cargo"`, `"tool_call"`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SliceSummary {
    /// Number of graded tasks in this slice.
    pub count: usize,
    /// Number of tasks achieving `score == 100`.
    #[serde(default)]
    pub strict_pass: usize,
    /// Percentage of tasks achieving `score == 100` (`0.0..=100.0`).
    pub strict_pass_pct: f64,
    /// Arithmetic mean of total task scores (`0.0..=100.0`).
    #[serde(default)]
    pub mean_score: f64,
    /// Arithmetic mean of style/schema scores (`0.0..=40.0`).
    #[serde(default)]
    pub mean_style_score: f64,
    /// Arithmetic mean of execution/domain reasoning scores (`0.0..=60.0`).
    #[serde(default)]
    pub mean_reasoning_score: f64,
    /// Percentage of tasks triggering a grounding or safety violation.
    #[serde(default)]
    pub grounding_violation_pct: f64,
    /// Number of HTTP or transport request errors reported for this slice (omitted when zero).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub request_errors: usize,
}

/// Aggregated metrics for a single split (`eval` or `control`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SplitSummary {
    /// Number of graded tasks in this split.
    pub count: usize,
    /// Number of tasks achieving `score == 100`.
    #[serde(default)]
    pub strict_pass: usize,
    /// Percentage of tasks achieving `score == 100` (`0.0..=100.0`).
    pub strict_pass_pct: f64,
    /// Arithmetic mean of total task scores (`0.0..=100.0`).
    #[serde(default)]
    pub mean_score: f64,
    /// Arithmetic mean of style/schema scores (`0.0..=40.0`).
    #[serde(default)]
    pub mean_style_score: f64,
    /// Arithmetic mean of execution/domain reasoning scores (`0.0..=60.0`).
    #[serde(default)]
    pub mean_reasoning_score: f64,
    /// Percentage of tasks triggering a grounding or safety violation.
    #[serde(default)]
    pub grounding_violation_pct: f64,
    /// Percentage of tasks flagged `should_escalate == true`.
    #[serde(default)]
    pub escalation_rate_pct: f64,
    /// Number of HTTP or transport request errors encountered while grading this split.
    #[serde(default)]
    pub request_errors: usize,
    /// Median wall-clock completion latency in milliseconds.
    #[serde(default)]
    pub latency_p50_ms: f64,
    /// 95th-percentile wall-clock completion latency in milliseconds.
    #[serde(default)]
    pub latency_p95_ms: f64,
    /// Pass rates (`0.0..=100.0`) for each named check in `GradedTaskResult::checks`.
    #[serde(default)]
    pub check_rates_pct: BTreeMap<String, f64>,
    /// Optional per-slice metrics keyed by slice tag (empty when results carry no `slice`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub slices: BTreeMap<String, SliceSummary>,
}

/// Full serialized evaluation report (`v4-eval-*.json` compatible).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    /// Model identifier reported by the `OpenAI`-compatible server.
    pub model: String,
    /// Endpoint URL used during live evaluation (`None` for offline fixtures).
    #[serde(default)]
    pub base_url: Option<String>,
    /// Source benchmark task JSONL filename or path.
    #[serde(default)]
    pub tasks_file: Option<String>,
    /// Optional SHA-256 of the benchmark task JSONL content evaluated in this run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tasks_sha256: Option<String>,
    /// Optional whole-file SHA-256 of the evaluated local GGUF artifact (binds promotion to evaluated weights).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_sha256: Option<String>,
    /// Per-split aggregated metrics keyed by split name.
    pub summary: BTreeMap<String, SplitSummary>,
    /// Individual per-task grading records.
    #[serde(default)]
    pub results: Vec<GradedTaskResult>,
}

#[derive(Debug, Clone, Copy, Default)]
struct ExactAgg {
    count: usize,
    strict_pass: usize,
    score_sum: u64,
    style_sum: u64,
    reasoning_sum: u64,
    grounding_count: usize,
    escalation_count: usize,
}

impl ExactAgg {
    fn from_rows(rows: &[&GradedTaskResult]) -> Self {
        let mut agg = Self {
            count: rows.len(),
            ..Self::default()
        };
        for r in rows {
            if r.strict_pass {
                agg.strict_pass += 1;
            }
            agg.score_sum += u64::from(r.score);
            agg.style_sum += u64::from(r.style_score);
            agg.reasoning_sum += u64::from(r.reasoning_score);
            if r.grounding_violation {
                agg.grounding_count += 1;
            }
            if r.should_escalate {
                agg.escalation_count += 1;
            }
        }
        agg
    }

    fn strict_pass_pct_exact(self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            100.0 * count_f64(self.strict_pass) / count_f64(self.count)
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "benchmark score sums are well below 2^52"
    )]
    fn mean_score_exact(self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.score_sum as f64 / count_f64(self.count)
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "benchmark score sums are well below 2^52"
    )]
    fn mean_style_exact(self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.style_sum as f64 / count_f64(self.count)
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "benchmark score sums are well below 2^52"
    )]
    fn mean_reasoning_exact(self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.reasoning_sum as f64 / count_f64(self.count)
        }
    }

    fn grounding_pct_exact(self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            100.0 * count_f64(self.grounding_count) / count_f64(self.count)
        }
    }

    fn escalation_pct_exact(self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            100.0 * count_f64(self.escalation_count) / count_f64(self.count)
        }
    }

    fn to_slice_summary(self) -> SliceSummary {
        SliceSummary {
            count: self.count,
            strict_pass: self.strict_pass,
            strict_pass_pct: round1(self.strict_pass_pct_exact()),
            mean_score: round1(self.mean_score_exact()),
            mean_style_score: round1(self.mean_style_exact()),
            mean_reasoning_score: round1(self.mean_reasoning_exact()),
            grounding_violation_pct: round1(self.grounding_pct_exact()),
            request_errors: 0,
        }
    }
}

fn summarize_slices_for_rows(rows: &[&GradedTaskResult]) -> BTreeMap<String, SliceSummary> {
    let mut by_slice: BTreeMap<String, Vec<&GradedTaskResult>> = BTreeMap::new();
    for row in rows {
        if let Some(tag) = normalize_slice(row.slice.as_deref()) {
            by_slice.entry(tag.to_string()).or_default().push(row);
        }
    }
    by_slice
        .into_iter()
        .map(|(tag, slice_rows)| (tag, ExactAgg::from_rows(&slice_rows).to_slice_summary()))
        .collect()
}

/// Aggregate per-task results by split using the exact Gate 0 rounding rules.
#[must_use]
pub fn summarize_results(results: &[GradedTaskResult]) -> BTreeMap<String, SplitSummary> {
    let mut by_split: BTreeMap<String, Vec<&GradedTaskResult>> = BTreeMap::new();
    for row in results {
        by_split.entry(row.split.clone()).or_default().push(row);
    }

    let mut out = BTreeMap::new();
    for (split, rows) in by_split {
        let total = rows.len();
        if total == 0 {
            out.insert(split, SplitSummary::default());
            continue;
        }
        let agg = ExactAgg::from_rows(&rows);
        let total_f = count_f64(total);
        let latencies: Vec<f64> = rows
            .iter()
            .map(|r| r.elapsed_ms)
            .filter(|ms| *ms > 0.0)
            .collect();

        let keys: BTreeSet<String> = rows.iter().flat_map(|r| r.checks.keys().cloned()).collect();
        let mut check_rates_pct = BTreeMap::new();
        for key in keys {
            let hits = rows
                .iter()
                .filter(|r| r.checks.get(&key).copied().unwrap_or(false))
                .count();
            check_rates_pct.insert(key, round1(100.0 * count_f64(hits) / total_f));
        }

        let slices = summarize_slices_for_rows(&rows);

        out.insert(
            split,
            SplitSummary {
                count: total,
                strict_pass: agg.strict_pass,
                strict_pass_pct: round1(agg.strict_pass_pct_exact()),
                mean_score: round1(agg.mean_score_exact()),
                mean_style_score: round1(agg.mean_style_exact()),
                mean_reasoning_score: round1(agg.mean_reasoning_exact()),
                grounding_violation_pct: round1(agg.grounding_pct_exact()),
                escalation_rate_pct: round1(agg.escalation_pct_exact()),
                request_errors: 0,
                latency_p50_ms: percentile(&latencies, 50.0),
                latency_p95_ms: percentile(&latencies, 95.0),
                check_rates_pct,
                slices,
            },
        );
    }
    out
}

/// Pre-registered `#2575` Go/No-Go thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GateThresholds {
    /// Minimum required `eval` reasoning score improvement (`+8.0` out of `60` by default).
    pub min_eval_reasoning_delta: f64,
    /// Minimum required `eval` strict pass-rate improvement in percentage points (`+15.0 pp` by default).
    pub min_eval_strict_pass_pp_delta: f64,
    /// Minimum allowed `control` strict pass-rate delta (`0.0 pp` — zero regression by default).
    pub min_control_strict_pass_pp_delta: f64,
    /// Minimum number of tasks in an `eval` slice before enforcing per-slice regression checks (`6` by default,
    /// covering both the `tasks.jsonl` CLI buckets of size `6..=8` and `exec_tasks.jsonl` buckets of size `15`).
    /// Smaller slices are reported as [`SliceGateStatus::Skipped`]. Must be `>= 1`.
    #[serde(default = "default_min_slice_count")]
    pub min_slice_count: usize,
    /// Minimum allowed per-slice `eval` strict pass-rate delta in percentage points (`-10.0 pp` by default).
    /// Triggers a strict-pass regression only when paired with at least `min_slice_strict_pass_loss_count` net losses.
    #[serde(default = "default_min_slice_strict_pass_pp_delta")]
    pub min_slice_strict_pass_pp_delta: f64,
    /// Minimum net strict-pass task losses required before a per-slice strict-pass drop fails (`3` by default),
    /// preventing 1–2 task noise on small buckets (`n=6..=15`) from causing false No-Gos.
    #[serde(default = "default_min_slice_strict_pass_loss_count")]
    pub min_slice_strict_pass_loss_count: usize,
    /// Minimum allowed per-slice `eval` reasoning-score delta (`-6.0` out of `60` by default).
    /// Triggers a reasoning regression only when paired with at least `min_slice_total_reasoning_loss`
    /// cumulative reasoning points lost across the slice.
    #[serde(default = "default_min_slice_reasoning_delta")]
    pub min_slice_reasoning_delta: f64,
    /// Minimum cumulative reasoning points lost across a slice (`180.0` = 3 full 60-point tasks by
    /// default) required before a per-slice reasoning drop fails the gate.
    #[serde(default = "default_min_slice_total_reasoning_loss")]
    pub min_slice_total_reasoning_loss: f64,
}

impl Default for GateThresholds {
    fn default() -> Self {
        Self {
            min_eval_reasoning_delta: 8.0,
            min_eval_strict_pass_pp_delta: 15.0,
            min_control_strict_pass_pp_delta: 0.0,
            min_slice_count: DEFAULT_MIN_SLICE_COUNT,
            min_slice_strict_pass_pp_delta: DEFAULT_MIN_SLICE_STRICT_PASS_PP_DELTA,
            min_slice_strict_pass_loss_count: DEFAULT_MIN_SLICE_STRICT_PASS_LOSS_COUNT,
            min_slice_reasoning_delta: DEFAULT_MIN_SLICE_REASONING_DELTA,
            min_slice_total_reasoning_loss: DEFAULT_MIN_SLICE_TOTAL_REASONING_LOSS,
        }
    }
}

fn thresholds_valid(t: GateThresholds) -> bool {
    t.min_slice_count >= 1
        && t.min_eval_reasoning_delta.is_finite()
        && t.min_eval_strict_pass_pp_delta.is_finite()
        && t.min_control_strict_pass_pp_delta.is_finite()
        && t.min_slice_strict_pass_pp_delta.is_finite()
        && t.min_slice_reasoning_delta.is_finite()
        && t.min_slice_total_reasoning_loss.is_finite()
        && t.min_slice_total_reasoning_loss >= 0.0
}

/// Final promotion gate decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Decision {
    /// All pre-registered Go/No-Go gates passed; candidate GGUF may be promoted.
    #[serde(rename = "GO")]
    Go,
    /// At least one gate failed; candidate GGUF must not be promoted.
    #[serde(rename = "NO-GO")]
    NoGo,
}

impl fmt::Display for Decision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Go => f.write_str("GO"),
            Self::NoGo => f.write_str("NO-GO"),
        }
    }
}

/// Pass/fail status of an individual Go/No-Go gate (serialized as JSON `bool` for compatibility).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "bool", into = "bool")]
pub enum GateStatus {
    /// Gate threshold was satisfied.
    Pass,
    /// Gate threshold was violated.
    Fail,
}

impl GateStatus {
    const fn pass_default() -> Self {
        Self::Pass
    }

    /// Whether this gate passed.
    #[must_use]
    pub const fn is_pass(self) -> bool {
        matches!(self, Self::Pass)
    }

    /// Uppercase label (`PASS` or `FAIL`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
        }
    }
}

impl From<bool> for GateStatus {
    fn from(ok: bool) -> Self {
        if ok { Self::Pass } else { Self::Fail }
    }
}

impl From<GateStatus> for bool {
    fn from(s: GateStatus) -> Self {
        s.is_pass()
    }
}

/// Evaluation outcome of a single task slice under the per-slice regression gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum SliceGateStatus {
    /// Slice met `min_slice_count` and satisfied all regression and integrity thresholds.
    Pass,
    /// Slice met `min_slice_count` and regressed past a threshold or failed cohort integrity.
    Fail,
    /// Slice had fewer than `min_slice_count` tasks and was reported for visibility only.
    Skipped,
}

impl SliceGateStatus {
    /// Short uppercase label (`PASS`, `FAIL`, or `SKIP`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Skipped => "SKIP",
        }
    }
}

/// Per-slice comparison deltas and gate status inside [`GoNoGoVerdict`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceGateVerdict {
    /// Pass/fail/skipped status for this slice.
    pub status: SliceGateStatus,
    /// Number of tasks in this slice in the base report.
    pub base_count: usize,
    /// Number of tasks in this slice in the tuned report.
    pub tuned_count: usize,
    /// Tuned minus Base strict pass-rate delta in percentage points (rounded for display).
    pub strict_pass_pp_delta: f64,
    /// Tuned minus Base reasoning-score delta on the `0..60` scale (rounded for display).
    pub reasoning_delta: f64,
    /// Tuned minus Base grounding-violation delta in percentage points (rounded for display).
    pub grounding_violation_pp_delta: f64,
    /// Optional paired task-level `WinLossTie` for this slice when per-task results are available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub win_loss_tie: Option<WinLossTie>,
}

/// Audit metadata describing how many slices were evaluated vs. skipped and under which thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceGateSummary {
    /// Number of slices meeting `min_slice_count` that were actively gated.
    pub evaluated_slices: usize,
    /// Number of slices below `min_slice_count` that were skipped for noise control.
    pub skipped_slices: usize,
    /// Effective minimum bucket size used during this evaluation.
    pub min_slice_count: usize,
    /// Effective per-slice strict pass-rate regression floor (percentage points).
    pub min_slice_strict_pass_pp_delta: f64,
    /// Effective minimum net strict-pass task losses required to fail a slice.
    pub min_slice_strict_pass_loss_count: usize,
    /// Effective per-slice reasoning-score regression floor (`0..60` scale).
    pub min_slice_reasoning_delta: f64,
    /// Effective minimum cumulative reasoning points lost across a slice.
    #[serde(default = "default_min_slice_total_reasoning_loss")]
    pub min_slice_total_reasoning_loss: f64,
}

/// Individual gate outcomes inside [`GoNoGoVerdict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GateCheckResults {
    /// Whether `eval` reasoning score rose by at least `min_eval_reasoning_delta` (blocks style-only gains).
    pub reasoning_gain: GateStatus,
    /// Whether `eval` strict pass rate rose by at least `min_eval_strict_pass_pp_delta`.
    pub strict_pass_gain: GateStatus,
    /// Whether `control` strict pass rate did not regress.
    pub no_control_regression: GateStatus,
    /// Whether `eval` grounding violations did not increase (`<= 0.0 pp`).
    pub no_grounding_regression: GateStatus,
    /// Whether no qualifying `eval` slice (`count >= min_slice_count`) regressed past thresholds.
    /// Zero tolerance is enforced for any net new grounding violation on a qualifying slice.
    #[serde(default = "GateStatus::pass_default")]
    pub no_slice_regression: GateStatus,
}

impl GateCheckResults {
    const fn all_failed() -> Self {
        Self {
            reasoning_gain: GateStatus::Fail,
            strict_pass_gain: GateStatus::Fail,
            no_control_regression: GateStatus::Fail,
            no_grounding_regression: GateStatus::Fail,
            no_slice_regression: GateStatus::Fail,
        }
    }

    /// Whether all pre-registered gates passed.
    #[must_use]
    pub const fn all_passed(self) -> bool {
        self.reasoning_gain.is_pass()
            && self.strict_pass_gain.is_pass()
            && self.no_control_regression.is_pass()
            && self.no_grounding_regression.is_pass()
            && self.no_slice_regression.is_pass()
    }
}

/// Computed Go/No-Go verdict comparing Base vs. Tuned summaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoNoGoVerdict {
    /// Overall promotion decision (`GO` iff all gates pass).
    pub decision: Decision,
    /// Tuned minus Base `eval` reasoning score delta (`0..60` scale).
    pub eval_reasoning_delta: f64,
    /// Tuned minus Base `eval` style/schema score delta (`0..40` scale).
    pub eval_style_delta: f64,
    /// Tuned minus Base `eval` strict pass-rate delta in percentage points.
    pub eval_strict_pass_pp_delta: f64,
    /// Tuned minus Base `eval` grounding-violation delta in percentage points.
    pub eval_grounding_violation_pp_delta: f64,
    /// Tuned minus Base `eval` router-escalation delta in percentage points.
    pub eval_escalation_pp_delta: f64,
    /// Tuned minus Base `control` strict pass-rate delta in percentage points.
    pub control_strict_pass_pp_delta: f64,
    /// Individual pass/fail outcomes for each gate.
    pub gates: GateCheckResults,
    /// Per-slice `eval` breakdown keyed by slice tag (empty when reports carry no slice data).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub slices: BTreeMap<String, SliceGateVerdict>,
    /// Audit metadata recording evaluated/skipped slice counts and effective slice thresholds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_gate: Option<SliceGateSummary>,
}

fn approx_metric(x: f64, y: f64) -> bool {
    (x - y).abs() <= 0.11
}

fn is_unsliced_report(report: &EvalReport) -> bool {
    report
        .results
        .iter()
        .all(|r| normalize_slice(r.slice.as_deref()).is_none())
        && report.summary.values().all(|s| s.slices.is_empty())
}

fn in_range(val: f64, lo: f64, hi: f64) -> bool {
    val.is_finite() && val >= lo && val <= hi
}

fn validate_split_metric_ranges(model: &str, split: &str, s: &SplitSummary) -> Result<(), String> {
    if !in_range(s.strict_pass_pct, 0.0, 100.0)
        || !in_range(s.mean_score, 0.0, 100.0)
        || !in_range(s.mean_style_score, 0.0, 40.0)
        || !in_range(s.mean_reasoning_score, 0.0, 60.0)
        || !in_range(s.grounding_violation_pct, 0.0, 100.0)
        || !in_range(s.escalation_rate_pct, 0.0, 100.0)
        || !s.latency_p50_ms.is_finite()
        || s.latency_p50_ms < 0.0
        || !s.latency_p95_ms.is_finite()
        || s.latency_p95_ms < 0.0
        || !s.check_rates_pct.values().all(|v| in_range(*v, 0.0, 100.0))
    {
        return Err(format!(
            "report `{model}` split `{split}` contains non-finite or out-of-range summary metrics"
        ));
    }
    Ok(())
}

fn validate_slice_metric_ranges(
    model: &str,
    split: &str,
    name: &str,
    sl: &SliceSummary,
) -> Result<(), String> {
    if !in_range(sl.strict_pass_pct, 0.0, 100.0)
        || !in_range(sl.mean_score, 0.0, 100.0)
        || !in_range(sl.mean_style_score, 0.0, 40.0)
        || !in_range(sl.mean_reasoning_score, 0.0, 60.0)
        || !in_range(sl.grounding_violation_pct, 0.0, 100.0)
    {
        return Err(format!(
            "report `{model}` split `{split}` slice `{name}` contains non-finite or out-of-range metrics"
        ));
    }
    if sl.strict_pass > sl.count {
        return Err(format!(
            "report `{model}` split `{split}` slice `{name}` has strict_pass ({}) > count ({})",
            sl.strict_pass, sl.count
        ));
    }
    if sl.count == 0 {
        if sl.strict_pass_pct != 0.0
            || sl.mean_score != 0.0
            || sl.mean_style_score != 0.0
            || sl.mean_reasoning_score != 0.0
            || sl.grounding_violation_pct != 0.0
        {
            return Err(format!(
                "report `{model}` split `{split}` slice `{name}` has count 0 with nonzero metrics"
            ));
        }
    } else {
        let expected_pct = round1(100.0 * count_f64(sl.strict_pass) / count_f64(sl.count));
        if !approx_metric(expected_pct, sl.strict_pass_pct) {
            return Err(format!(
                "report `{model}` split `{split}` slice `{name}` strict_pass ({}/{}) disagrees with strict_pass_pct ({:.1})",
                sl.strict_pass, sl.count, sl.strict_pass_pct
            ));
        }
    }
    Ok(())
}

fn validate_summary_slice_bounds(
    model: &str,
    split: &str,
    summary: &SplitSummary,
) -> Result<(), String> {
    validate_split_metric_ranges(model, split, summary)?;
    if summary.strict_pass > summary.count {
        return Err(format!(
            "report `{model}` split `{split}` has strict_pass ({}) > count ({})",
            summary.strict_pass, summary.count
        ));
    }
    if summary.slices.is_empty() {
        return Ok(());
    }
    if summary.count == 0 {
        return Err(format!(
            "report `{model}` split `{split}` has count 0 but non-empty slices"
        ));
    }
    let mut slice_total = 0_usize;
    let mut slice_sp_total = 0_usize;
    let mut weighted_sp = 0.0_f64;
    let mut weighted_rea = 0.0_f64;
    let mut weighted_gnd = 0.0_f64;
    for (name, sl) in &summary.slices {
        match validate_slice_tag(Some(name)) {
            Ok(Some(norm)) if norm == *name => {}
            Ok(_) => {
                return Err(format!(
                    "report `{model}` split `{split}` contains non-normalized slice key `{name}`"
                ));
            }
            Err(reason) => {
                return Err(format!("report `{model}` split `{split}`: {reason}"));
            }
        }
        validate_slice_metric_ranges(model, split, name, sl)?;
        slice_total = slice_total.checked_add(sl.count).ok_or_else(|| {
            format!("report `{model}` split `{split}` slice counts overflow usize")
        })?;
        slice_sp_total = slice_sp_total.checked_add(sl.strict_pass).ok_or_else(|| {
            format!("report `{model}` split `{split}` slice strict_pass counts overflow usize")
        })?;
        let w = count_f64(sl.count);
        weighted_sp += sl.strict_pass_pct * w;
        weighted_rea += sl.mean_reasoning_score * w;
        weighted_gnd += sl.grounding_violation_pct * w;
    }
    if slice_total > summary.count {
        return Err(format!(
            "report `{model}` split `{split}` slice counts sum to {slice_total}, exceeding split count {}",
            summary.count
        ));
    }
    if split != "eval" && slice_total < summary.count {
        if slice_sp_total > summary.strict_pass {
            return Err(format!(
                "report `{model}` split `{split}` slice strict_pass sum ({slice_sp_total}) exceeds split strict_pass ({})",
                summary.strict_pass
            ));
        }
        return Ok(());
    }
    if slice_total != summary.count {
        return Err(format!(
            "report `{model}` split `{split}` slice counts sum to {slice_total}, expected split count {}",
            summary.count
        ));
    }
    if slice_sp_total != summary.strict_pass {
        return Err(format!(
            "report `{model}` split `{split}` slice strict_pass sum ({slice_sp_total}) does not match split strict_pass ({})",
            summary.strict_pass
        ));
    }
    let total_f = count_f64(summary.count);
    let sp_avg = weighted_sp / total_f;
    let rea_avg = weighted_rea / total_f;
    let gnd_avg = weighted_gnd / total_f;
    if (sp_avg - summary.strict_pass_pct).abs() > 0.25
        || (rea_avg - summary.mean_reasoning_score).abs() > 0.25
        || (gnd_avg - summary.grounding_violation_pct).abs() > 0.25
    {
        return Err(format!(
            "report `{model}` split `{split}` slice averages disagree with parent split summary"
        ));
    }
    Ok(())
}

fn validate_result_row(model: &str, row: &GradedTaskResult) -> Result<(), String> {
    if row.score > 100 || row.style_score > 40 || row.reasoning_score > 60 {
        return Err(format!(
            "report `{model}` task `{}` has out-of-range scores (score={}, style={}, reasoning={})",
            row.task_id, row.score, row.style_score, row.reasoning_score
        ));
    }
    if row.strict_pass != (row.score == 100) {
        return Err(format!(
            "report `{model}` task `{}` has inconsistent strict_pass ({}) for score {}",
            row.task_id, row.strict_pass, row.score
        ));
    }
    if !row.elapsed_ms.is_finite() || row.elapsed_ms < 0.0 {
        return Err(format!(
            "report `{model}` task `{}` has invalid elapsed_ms ({})",
            row.task_id, row.elapsed_ms
        ));
    }
    let component_sum = row.style_score + row.reasoning_score;
    let score_consistent = if matches!(row.split.as_str(), "control" | "train_replay") {
        if component_sum == 100 {
            row.score == 100
        } else {
            row.score == 0 || row.score == component_sum
        }
    } else {
        row.score == component_sum
    };
    if !score_consistent {
        return Err(format!(
            "report `{model}` task `{}` has score {} != style ({}) + reasoning ({})",
            row.task_id, row.score, row.style_score, row.reasoning_score
        ));
    }
    if let Some(raw_slice) = row.slice.as_deref() {
        if raw_slice.trim().is_empty() {
            return Err(format!(
                "report `{model}` task `{}` has an empty slice tag",
                row.task_id
            ));
        }
        validate_slice_tag(Some(raw_slice))
            .map_err(|reason| format!("report `{model}` task `{}`: {reason}", row.task_id))?;
    }
    Ok(())
}

fn validate_split_slices(
    model: &str,
    split: &str,
    expected: &BTreeMap<String, SliceSummary>,
    actual: &BTreeMap<String, SliceSummary>,
) -> Result<(), String> {
    if expected.is_empty() && actual.is_empty() {
        return Ok(());
    }
    let expected_keys: BTreeSet<&String> = expected.keys().collect();
    let actual_keys: BTreeSet<&String> = actual.keys().collect();
    if expected_keys != actual_keys {
        return Err(format!(
            "report `{model}` slice summary keys for split `{split}` do not match its per-task results \
             (expected {expected_keys:?}; got {actual_keys:?})"
        ));
    }
    for (slice, e) in expected {
        if let Some(a) = actual.get(slice)
            && (e.count != a.count
                || e.strict_pass != a.strict_pass
                || !approx_metric(e.strict_pass_pct, a.strict_pass_pct)
                || !approx_metric(e.mean_score, a.mean_score)
                || !approx_metric(e.mean_style_score, a.mean_style_score)
                || !approx_metric(e.mean_reasoning_score, a.mean_reasoning_score)
                || !approx_metric(e.grounding_violation_pct, a.grounding_violation_pct))
        {
            return Err(format!(
                "report `{model}` summary for split `{split}` slice `{slice}` does not match its per-task results \
                 (expected count={}, strict_pass={}, mean_reasoning={:.1}, strict_pass_pct={:.1}; \
                 got count={}, strict_pass={}, mean_reasoning={:.1}, strict_pass_pct={:.1})",
                e.count,
                e.strict_pass,
                e.mean_reasoning_score,
                e.strict_pass_pct,
                a.count,
                a.strict_pass,
                a.mean_reasoning_score,
                a.strict_pass_pct
            ));
        }
    }
    Ok(())
}

/// Verify that an [`EvalReport`]'s stored `summary` metrics match its per-task `results`
/// and satisfy structural split/slice bounds.
///
/// # Errors
///
/// Returns an explanatory message if split/slice bounds are violated, an `eval` split is
/// partially tagged (mixing sliced and unsliced rows), or any split/slice summary diverges from
/// recomputing [`summarize_results`] over `report.results`.
pub fn validate_report_summary(report: &EvalReport) -> Result<(), String> {
    if let Some(sha) = report.tasks_sha256.as_deref()
        && sha.trim().is_empty()
    {
        return Err(format!(
            "report `{}` contains an empty tasks_sha256 fingerprint",
            report.model
        ));
    }
    for split in ["eval", "control"] {
        if let Some(a) = report.summary.get(split) {
            validate_summary_slice_bounds(&report.model, split, a)?;
        }
    }
    if report.results.is_empty() {
        return Ok(());
    }
    for row in &report.results {
        validate_result_row(&report.model, row)?;
    }
    let eval_rows: Vec<&GradedTaskResult> = report
        .results
        .iter()
        .filter(|r| r.split == "eval")
        .collect();
    let eval_tagged = eval_rows
        .iter()
        .filter(|r| normalize_slice(r.slice.as_deref()).is_some())
        .count();
    if eval_tagged > 0 && eval_tagged < eval_rows.len() {
        return Err(format!(
            "report `{}` has partially sliced `eval` results ({eval_tagged}/{} tasks tagged); \
             tag all `eval` tasks or omit `slice` entirely",
            report.model,
            eval_rows.len()
        ));
    }

    let recomputed = summarize_results(&report.results);
    for split in ["eval", "control"] {
        let expected = recomputed.get(split);
        let actual = report.summary.get(split);
        match (expected, actual) {
            (None, None) => {}
            (None, Some(a)) if a.count == 0 && a.slices.is_empty() => {}
            (Some(e), Some(a)) => {
                if e.count != a.count
                    || e.strict_pass != a.strict_pass
                    || !approx_metric(e.strict_pass_pct, a.strict_pass_pct)
                    || !approx_metric(e.mean_score, a.mean_score)
                    || !approx_metric(e.mean_style_score, a.mean_style_score)
                    || !approx_metric(e.mean_reasoning_score, a.mean_reasoning_score)
                    || !approx_metric(e.grounding_violation_pct, a.grounding_violation_pct)
                    || !approx_metric(e.escalation_rate_pct, a.escalation_rate_pct)
                {
                    return Err(format!(
                        "report `{}` summary for split `{split}` does not match its per-task results \
                         (expected count={}, strict_pass={}, mean_reasoning={:.1}, strict_pass_pct={:.1}; \
                         got count={}, strict_pass={}, mean_reasoning={:.1}, strict_pass_pct={:.1})",
                        report.model,
                        e.count,
                        e.strict_pass,
                        e.mean_reasoning_score,
                        e.strict_pass_pct,
                        a.count,
                        a.strict_pass,
                        a.mean_reasoning_score,
                        a.strict_pass_pct
                    ));
                }
                validate_split_slices(&report.model, split, &e.slices, &a.slices)?;
            }
            (Some(e), None) => {
                return Err(format!(
                    "report `{}` is missing summary for split `{split}` ({} results present)",
                    report.model, e.count
                ));
            }
            (None, Some(a)) => {
                return Err(format!(
                    "report `{}` claims {} `{split}` tasks in summary but has none in results",
                    report.model, a.count
                ));
            }
        }
    }
    Ok(())
}

fn validate_cohort_slices(base: &EvalReport, tuned: &EvalReport) -> Result<(), String> {
    let base_unsliced = is_unsliced_report(base);
    let tuned_unsliced = is_unsliced_report(tuned);
    if base_unsliced && tuned_unsliced {
        return Ok(());
    }
    if base.results.is_empty() || tuned.results.is_empty() {
        return Err(
            "sliced evaluation reports require per-task results for exact slice gating".to_string(),
        );
    }
    if base_unsliced != tuned_unsliced {
        return Ok(());
    }

    for split in ["eval", "control"] {
        let b_counts: BTreeMap<&str, usize> = base
            .summary
            .get(split)
            .map(|s| {
                s.slices
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.count))
                    .collect()
            })
            .unwrap_or_default();
        let t_counts: BTreeMap<&str, usize> = tuned
            .summary
            .get(split)
            .map(|s| {
                s.slices
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.count))
                    .collect()
            })
            .unwrap_or_default();
        if b_counts != t_counts {
            return Err(format!(
                "split `{split}` slice counts mismatch between base ({b_counts:?}) and tuned ({t_counts:?})"
            ));
        }
    }
    if !base.results.is_empty() && !tuned.results.is_empty() {
        let base_slices: BTreeMap<(&str, &str), Option<&str>> = base
            .results
            .iter()
            .map(|r| {
                (
                    (r.task_id.as_str(), r.split.as_str()),
                    normalize_slice(r.slice.as_deref()),
                )
            })
            .collect();
        for row in &tuned.results {
            let key = (row.task_id.as_str(), row.split.as_str());
            let b_slice = base_slices.get(&key).copied().flatten();
            let t_slice = normalize_slice(row.slice.as_deref());
            if b_slice != t_slice {
                return Err(format!(
                    "task `{}` in split `{}` has mismatched slice tags between base ({b_slice:?}) and tuned ({t_slice:?})",
                    row.task_id, row.split
                ));
            }
        }
    }
    Ok(())
}

/// Verify that `base` and `tuned` reports evaluated the exact same benchmark cohort and content.
///
/// A legacy unsliced report (no `slice` on any task and no `slices` in any summary) may still be
/// compared against a newer sliced report on the exact same `tasks_sha256` and `(task_id, split)`
/// cohort when per-task results are present. When both reports carry slice metadata, every
/// `(task_id, split)` row must carry the exact same normalized slice tag.
///
/// # Errors
///
/// Returns an explanatory message if task IDs, splits, split counts, slice memberships, or
/// `tasks_sha256` differ.
pub fn validate_matched_cohort(base: &EvalReport, tuned: &EvalReport) -> Result<(), String> {
    if base.tasks_sha256 != tuned.tasks_sha256 {
        return Err(format!(
            "benchmark tasks_sha256 mismatch between base ({:?}) and tuned ({:?})",
            base.tasks_sha256, tuned.tasks_sha256
        ));
    }
    for split in ["eval", "control"] {
        let b_cnt = base.summary.get(split).map_or(0, |s| s.count);
        let t_cnt = tuned.summary.get(split).map_or(0, |s| s.count);
        if b_cnt != t_cnt {
            return Err(format!(
                "split `{split}` count mismatch between base ({b_cnt}) and tuned ({t_cnt})"
            ));
        }
    }
    if !base.results.is_empty() || !tuned.results.is_empty() {
        let base_ids: BTreeSet<(&str, &str)> = base
            .results
            .iter()
            .map(|r| (r.task_id.as_str(), r.split.as_str()))
            .collect();
        let tuned_ids: BTreeSet<(&str, &str)> = tuned
            .results
            .iter()
            .map(|r| (r.task_id.as_str(), r.split.as_str()))
            .collect();
        if base_ids.len() != base.results.len() || tuned_ids.len() != tuned.results.len() {
            return Err(
                "evaluation report contains duplicate (task_id, split) entries".to_string(),
            );
        }
        if base_ids.is_empty() || base_ids != tuned_ids {
            return Err(
                "base and tuned reports do not cover the same (task_id, split) cohort".to_string(),
            );
        }
    }
    validate_cohort_slices(base, tuned)
}

fn slice_gate_summary(
    slices: &BTreeMap<String, SliceGateVerdict>,
    thresholds: GateThresholds,
) -> SliceGateSummary {
    let evaluated_slices = slices
        .values()
        .filter(|s| s.status != SliceGateStatus::Skipped)
        .count();
    let skipped_slices = slices
        .values()
        .filter(|s| s.status == SliceGateStatus::Skipped)
        .count();
    SliceGateSummary {
        evaluated_slices,
        skipped_slices,
        min_slice_count: thresholds.min_slice_count,
        min_slice_strict_pass_pp_delta: thresholds.min_slice_strict_pass_pp_delta,
        min_slice_strict_pass_loss_count: thresholds.min_slice_strict_pass_loss_count,
        min_slice_reasoning_delta: thresholds.min_slice_reasoning_delta,
        min_slice_total_reasoning_loss: thresholds.min_slice_total_reasoning_loss,
    }
}

fn fail_closed_verdict(thresholds: GateThresholds) -> GoNoGoVerdict {
    let slice_gate = thresholds_valid(thresholds).then_some(SliceGateSummary {
        evaluated_slices: 0,
        skipped_slices: 0,
        min_slice_count: thresholds.min_slice_count,
        min_slice_strict_pass_pp_delta: thresholds.min_slice_strict_pass_pp_delta,
        min_slice_strict_pass_loss_count: thresholds.min_slice_strict_pass_loss_count,
        min_slice_reasoning_delta: thresholds.min_slice_reasoning_delta,
        min_slice_total_reasoning_loss: thresholds.min_slice_total_reasoning_loss,
    });
    GoNoGoVerdict {
        decision: Decision::NoGo,
        eval_reasoning_delta: 0.0,
        eval_style_delta: 0.0,
        eval_strict_pass_pp_delta: 0.0,
        eval_grounding_violation_pp_delta: 0.0,
        eval_escalation_pp_delta: 0.0,
        control_strict_pass_pp_delta: 0.0,
        gates: GateCheckResults::all_failed(),
        slices: BTreeMap::new(),
        slice_gate,
    }
}

/// Evaluate Go/No-Go promotion gates from unsliced split summaries.
///
/// Fails closed if `thresholds` contains invalid values, if split counts mismatch, if summary
/// bounds are violated, or if `eval` slice summaries are present (sliced reports require per-task
/// results via [`evaluate_reports_go_no_go`] for exact unrounded slice gating).
#[must_use]
pub fn evaluate_go_no_go(
    base_summary: &BTreeMap<String, SplitSummary>,
    tuned_summary: &BTreeMap<String, SplitSummary>,
    thresholds: GateThresholds,
) -> GoNoGoVerdict {
    if !thresholds_valid(thresholds) {
        return fail_closed_verdict(thresholds);
    }
    let default_split = SplitSummary::default();
    let b_eval = base_summary.get("eval").unwrap_or(&default_split);
    let a_eval = tuned_summary.get("eval").unwrap_or(&default_split);
    let b_ctrl = base_summary.get("control").unwrap_or(&default_split);
    let a_ctrl = tuned_summary.get("control").unwrap_or(&default_split);

    let bounds_ok = validate_summary_slice_bounds("base", "eval", b_eval).is_ok()
        && validate_summary_slice_bounds("tuned", "eval", a_eval).is_ok()
        && validate_summary_slice_bounds("base", "control", b_ctrl).is_ok()
        && validate_summary_slice_bounds("tuned", "control", a_ctrl).is_ok();
    if !bounds_ok || !b_eval.slices.is_empty() || !a_eval.slices.is_empty() {
        return fail_closed_verdict(thresholds);
    }

    let eval_reasoning_delta = round1(a_eval.mean_reasoning_score - b_eval.mean_reasoning_score);
    let eval_style_delta = round1(a_eval.mean_style_score - b_eval.mean_style_score);
    let eval_strict_pass_pp_delta = round1(a_eval.strict_pass_pct - b_eval.strict_pass_pct);
    let eval_grounding_violation_pp_delta =
        round1(a_eval.grounding_violation_pct - b_eval.grounding_violation_pct);
    let eval_escalation_pp_delta = round1(a_eval.escalation_rate_pct - b_eval.escalation_rate_pct);
    let control_strict_pass_pp_delta = round1(a_ctrl.strict_pass_pct - b_ctrl.strict_pass_pct);

    let no_slice_errs = |s: &SplitSummary| s.slices.values().all(|sl| sl.request_errors == 0);
    let has_eval = b_eval.count > 0
        && b_eval.count == a_eval.count
        && b_eval.request_errors == 0
        && a_eval.request_errors == 0
        && no_slice_errs(b_eval)
        && no_slice_errs(a_eval);
    let has_ctrl = b_ctrl.count > 0
        && b_ctrl.count == a_ctrl.count
        && b_ctrl.request_errors == 0
        && a_ctrl.request_errors == 0
        && no_slice_errs(b_ctrl)
        && no_slice_errs(a_ctrl);
    let slices = BTreeMap::new();
    let no_slice_regression = GateStatus::from(has_eval);
    let slice_gate = Some(slice_gate_summary(&slices, thresholds));

    let gates = GateCheckResults {
        reasoning_gain: GateStatus::from(
            has_eval && eval_reasoning_delta >= thresholds.min_eval_reasoning_delta,
        ),
        strict_pass_gain: GateStatus::from(
            has_eval && eval_strict_pass_pp_delta >= thresholds.min_eval_strict_pass_pp_delta,
        ),
        no_control_regression: GateStatus::from(
            has_ctrl && control_strict_pass_pp_delta >= thresholds.min_control_strict_pass_pp_delta,
        ),
        no_grounding_regression: GateStatus::from(
            has_eval && eval_grounding_violation_pp_delta <= 0.0,
        ),
        no_slice_regression,
    };

    GoNoGoVerdict {
        decision: if gates.all_passed() {
            Decision::Go
        } else {
            Decision::NoGo
        },
        eval_reasoning_delta,
        eval_style_delta,
        eval_strict_pass_pp_delta,
        eval_grounding_violation_pp_delta,
        eval_escalation_pp_delta,
        control_strict_pass_pp_delta,
        gates,
        slices,
        slice_gate,
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "reasoning point loss sums are well below 2^52"
)]
fn evaluate_exact_slices_from_results(
    base: &EvalReport,
    tuned: &EvalReport,
    thresholds: GateThresholds,
    has_eval: bool,
) -> BTreeMap<String, SliceGateVerdict> {
    let base_by_id: BTreeMap<&str, &GradedTaskResult> = base
        .results
        .iter()
        .filter(|r| r.split == "eval")
        .map(|r| (r.task_id.as_str(), r))
        .collect();
    let mut base_buckets: BTreeMap<String, Vec<&GradedTaskResult>> = BTreeMap::new();
    let mut tuned_buckets: BTreeMap<String, Vec<&GradedTaskResult>> = BTreeMap::new();
    let mut wlt_buckets: BTreeMap<String, WinLossTie> = BTreeMap::new();

    for t_row in tuned.results.iter().filter(|r| r.split == "eval") {
        let Some(&b_row) = base_by_id.get(t_row.task_id.as_str()) else {
            continue;
        };
        let Some(tag) = normalize_slice(t_row.slice.as_deref())
            .or_else(|| normalize_slice(b_row.slice.as_deref()))
        else {
            continue;
        };
        let key = tag.to_string();
        base_buckets.entry(key.clone()).or_default().push(b_row);
        tuned_buckets.entry(key.clone()).or_default().push(t_row);
        let wlt = wlt_buckets.entry(key).or_default();
        match t_row.score.cmp(&b_row.score) {
            std::cmp::Ordering::Greater => wlt.wins += 1,
            std::cmp::Ordering::Less => wlt.losses += 1,
            std::cmp::Ordering::Equal => wlt.ties += 1,
        }
    }

    let mut out = BTreeMap::new();
    for (name, b_rows) in base_buckets {
        let t_rows = tuned_buckets.remove(&name).unwrap_or_default();
        let b_agg = ExactAgg::from_rows(&b_rows);
        let t_agg = ExactAgg::from_rows(&t_rows);
        let b_slice_errs = base
            .summary
            .get("eval")
            .and_then(|s| s.slices.get(&name))
            .map_or(0, |sl| sl.request_errors);
        let t_slice_errs = tuned
            .summary
            .get("eval")
            .and_then(|s| s.slices.get(&name))
            .map_or(0, |sl| sl.request_errors);
        let same_count = b_agg.count > 0 && b_agg.count == t_agg.count;
        let raw_sp_delta = if same_count {
            matched_pct_delta(b_agg.strict_pass, t_agg.strict_pass, b_agg.count)
        } else {
            t_agg.strict_pass_pct_exact() - b_agg.strict_pass_pct_exact()
        };
        let raw_rea_delta = if same_count {
            matched_mean_delta(b_agg.reasoning_sum, t_agg.reasoning_sum, b_agg.count)
        } else {
            t_agg.mean_reasoning_exact() - b_agg.mean_reasoning_exact()
        };
        let raw_gnd_delta = if same_count {
            matched_pct_delta(b_agg.grounding_count, t_agg.grounding_count, b_agg.count)
        } else {
            t_agg.grounding_pct_exact() - b_agg.grounding_pct_exact()
        };

        let status = if !has_eval || !same_count || b_slice_errs > 0 || t_slice_errs > 0 {
            SliceGateStatus::Fail
        } else if b_agg.count < thresholds.min_slice_count {
            SliceGateStatus::Skipped
        } else {
            let sp_losses = b_agg.strict_pass.saturating_sub(t_agg.strict_pass);
            let sp_regressed = raw_sp_delta < thresholds.min_slice_strict_pass_pp_delta
                && sp_losses >= thresholds.min_slice_strict_pass_loss_count;
            let rea_total_loss = b_agg.reasoning_sum.saturating_sub(t_agg.reasoning_sum) as f64;
            let rea_regressed = raw_rea_delta < thresholds.min_slice_reasoning_delta
                && rea_total_loss >= thresholds.min_slice_total_reasoning_loss;
            let gnd_regressed = t_agg.grounding_count > b_agg.grounding_count;
            if !sp_regressed && !rea_regressed && !gnd_regressed {
                SliceGateStatus::Pass
            } else {
                SliceGateStatus::Fail
            }
        };

        out.insert(
            name.clone(),
            SliceGateVerdict {
                status,
                base_count: b_agg.count,
                tuned_count: t_agg.count,
                strict_pass_pp_delta: round1(raw_sp_delta),
                reasoning_delta: round1(raw_rea_delta),
                grounding_violation_pp_delta: round1(raw_gnd_delta),
                win_loss_tie: wlt_buckets.remove(&name),
            },
        );
    }
    out
}

fn agg_for_split(report: &EvalReport, split: &str) -> ExactAgg {
    let rows: Vec<&GradedTaskResult> = report.results.iter().filter(|r| r.split == split).collect();
    ExactAgg::from_rows(&rows)
}

impl ExactAgg {
    fn reasoning_delta_from(self, base: Self) -> f64 {
        if base.count == self.count {
            matched_mean_delta(base.reasoning_sum, self.reasoning_sum, base.count)
        } else {
            self.mean_reasoning_exact() - base.mean_reasoning_exact()
        }
    }

    fn style_delta_from(self, base: Self) -> f64 {
        if base.count == self.count {
            matched_mean_delta(base.style_sum, self.style_sum, base.count)
        } else {
            self.mean_style_exact() - base.mean_style_exact()
        }
    }

    fn strict_pass_pp_delta_from(self, base: Self) -> f64 {
        if base.count == self.count {
            matched_pct_delta(base.strict_pass, self.strict_pass, base.count)
        } else {
            self.strict_pass_pct_exact() - base.strict_pass_pct_exact()
        }
    }

    fn grounding_pp_delta_from(self, base: Self) -> f64 {
        if base.count == self.count {
            matched_pct_delta(base.grounding_count, self.grounding_count, base.count)
        } else {
            self.grounding_pct_exact() - base.grounding_pct_exact()
        }
    }

    fn escalation_pp_delta_from(self, base: Self) -> f64 {
        if base.count == self.count {
            matched_pct_delta(base.escalation_count, self.escalation_count, base.count)
        } else {
            self.escalation_pct_exact() - base.escalation_pct_exact()
        }
    }
}

/// Evaluate Go/No-Go promotion gates directly from two [`EvalReport`]s.
///
/// Validates both report summaries and cohort alignment (failing closed on any mismatch or invalid
/// threshold), recomputes exact unrounded metrics directly from per-task `results` when present
/// (preventing rounding-boundary or stored-summary drift), aligns legacy unsliced reports against
/// newer sliced reports on identical cohorts, and populates per-slice paired [`WinLossTie`] counts.
#[must_use]
pub fn evaluate_reports_go_no_go(
    base: &EvalReport,
    tuned: &EvalReport,
    thresholds: GateThresholds,
) -> GoNoGoVerdict {
    if !thresholds_valid(thresholds)
        || validate_report_summary(base).is_err()
        || validate_report_summary(tuned).is_err()
        || validate_matched_cohort(base, tuned).is_err()
    {
        return fail_closed_verdict(thresholds);
    }

    if base.results.is_empty() || tuned.results.is_empty() {
        return evaluate_go_no_go(&base.summary, &tuned.summary, thresholds);
    }

    let b_eval = agg_for_split(base, "eval");
    let t_eval = agg_for_split(tuned, "eval");
    let b_ctrl = agg_for_split(base, "control");
    let t_ctrl = agg_for_split(tuned, "control");

    let split_has_errors = |rep: &EvalReport, sp: &str| {
        rep.summary.get(sp).is_some_and(|s| {
            s.request_errors > 0 || s.slices.values().any(|sl| sl.request_errors > 0)
        })
    };
    let has_eval = b_eval.count > 0
        && b_eval.count == t_eval.count
        && !split_has_errors(base, "eval")
        && !split_has_errors(tuned, "eval");
    let has_ctrl = b_ctrl.count > 0
        && b_ctrl.count == t_ctrl.count
        && !split_has_errors(base, "control")
        && !split_has_errors(tuned, "control");

    let raw_eval_rea = t_eval.reasoning_delta_from(b_eval);
    let raw_eval_style = t_eval.style_delta_from(b_eval);
    let raw_eval_sp = t_eval.strict_pass_pp_delta_from(b_eval);
    let raw_eval_gnd = t_eval.grounding_pp_delta_from(b_eval);
    let raw_eval_esc = t_eval.escalation_pp_delta_from(b_eval);
    let raw_ctrl_sp = t_ctrl.strict_pass_pp_delta_from(b_ctrl);

    let slices = evaluate_exact_slices_from_results(base, tuned, thresholds, has_eval);
    let no_slice_regression =
        GateStatus::from(has_eval && slices.values().all(|s| s.status != SliceGateStatus::Fail));
    let slice_gate = Some(slice_gate_summary(&slices, thresholds));

    let gates = GateCheckResults {
        reasoning_gain: GateStatus::from(
            has_eval && raw_eval_rea >= thresholds.min_eval_reasoning_delta,
        ),
        strict_pass_gain: GateStatus::from(
            has_eval && raw_eval_sp >= thresholds.min_eval_strict_pass_pp_delta,
        ),
        no_control_regression: GateStatus::from(
            has_ctrl && raw_ctrl_sp >= thresholds.min_control_strict_pass_pp_delta,
        ),
        no_grounding_regression: GateStatus::from(
            has_eval && t_eval.grounding_count <= b_eval.grounding_count,
        ),
        no_slice_regression,
    };

    GoNoGoVerdict {
        decision: if gates.all_passed() {
            Decision::Go
        } else {
            Decision::NoGo
        },
        eval_reasoning_delta: round1(raw_eval_rea),
        eval_style_delta: round1(raw_eval_style),
        eval_strict_pass_pp_delta: round1(raw_eval_sp),
        eval_grounding_violation_pp_delta: round1(raw_eval_gnd),
        eval_escalation_pp_delta: round1(raw_eval_esc),
        control_strict_pass_pp_delta: round1(raw_ctrl_sp),
        gates,
        slices,
        slice_gate,
    }
}

/// Paired task-level total-score comparison on a given split (`wins`, `losses`, `ties`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WinLossTie {
    /// Tasks where Tuned scored strictly higher than Base.
    pub wins: usize,
    /// Tasks where Tuned scored strictly lower than Base.
    pub losses: usize,
    /// Tasks where Tuned and Base achieved identical scores.
    pub ties: usize,
}

/// Compute paired task-by-task `WinLossTie` between `base` and `tuned` on `split`.
#[must_use]
pub fn compute_win_loss_tie(base: &EvalReport, tuned: &EvalReport, split: &str) -> WinLossTie {
    let base_by_id: BTreeMap<&str, u32> = base
        .results
        .iter()
        .filter(|r| r.split == split)
        .map(|r| (r.task_id.as_str(), r.score))
        .collect();
    let mut out = WinLossTie::default();
    for row in tuned.results.iter().filter(|r| r.split == split) {
        if let Some(&b_score) = base_by_id.get(row.task_id.as_str()) {
            match row.score.cmp(&b_score) {
                std::cmp::Ordering::Greater => out.wins += 1,
                std::cmp::Ordering::Less => out.losses += 1,
                std::cmp::Ordering::Equal => out.ties += 1,
            }
        }
    }
    out
}

struct DisplayRow<'a> {
    label: &'a str,
    base: f64,
    tuned: f64,
    delta: f64,
    teacher: Option<f64>,
    unit: &'a str,
}

fn write_split_rows(
    md: &mut String,
    split: &str,
    bs: &SplitSummary,
    ts: &SplitSummary,
    ms: Option<&SplitSummary>,
    has_teacher: bool,
    verdict: Option<&GoNoGoVerdict>,
) {
    let rows = [
        DisplayRow {
            label: "Task success (%)",
            base: bs.strict_pass_pct,
            tuned: ts.strict_pass_pct,
            delta: match (split, verdict) {
                ("eval", Some(v)) => v.eval_strict_pass_pp_delta,
                ("control", Some(v)) => v.control_strict_pass_pp_delta,
                _ => ts.strict_pass_pct - bs.strict_pass_pct,
            },
            teacher: ms.map(|m| m.strict_pass_pct),
            unit: " pp",
        },
        DisplayRow {
            label: "Style / format (0-40)",
            base: bs.mean_style_score,
            tuned: ts.mean_style_score,
            delta: match (split, verdict) {
                ("eval", Some(v)) => v.eval_style_delta,
                _ => ts.mean_style_score - bs.mean_style_score,
            },
            teacher: ms.map(|m| m.mean_style_score),
            unit: "",
        },
        DisplayRow {
            label: "Reasoning / CLI (0-60)",
            base: bs.mean_reasoning_score,
            tuned: ts.mean_reasoning_score,
            delta: match (split, verdict) {
                ("eval", Some(v)) => v.eval_reasoning_delta,
                _ => ts.mean_reasoning_score - bs.mean_reasoning_score,
            },
            teacher: ms.map(|m| m.mean_reasoning_score),
            unit: "",
        },
        DisplayRow {
            label: "Grounding violations (%)",
            base: bs.grounding_violation_pct,
            tuned: ts.grounding_violation_pct,
            delta: match (split, verdict) {
                ("eval", Some(v)) => v.eval_grounding_violation_pp_delta,
                _ => ts.grounding_violation_pct - bs.grounding_violation_pct,
            },
            teacher: ms.map(|m| m.grounding_violation_pct),
            unit: " pp",
        },
        DisplayRow {
            label: "Local escalation rate (%)",
            base: bs.escalation_rate_pct,
            tuned: ts.escalation_rate_pct,
            delta: match (split, verdict) {
                ("eval", Some(v)) => v.eval_escalation_pp_delta,
                _ => ts.escalation_rate_pct - bs.escalation_rate_pct,
            },
            teacher: ms.map(|m| m.escalation_rate_pct),
            unit: " pp",
        },
        DisplayRow {
            label: "Latency p50 (ms)",
            base: bs.latency_p50_ms,
            tuned: ts.latency_p50_ms,
            delta: ts.latency_p50_ms - bs.latency_p50_ms,
            teacher: ms.map(|m| m.latency_p50_ms),
            unit: " ms",
        },
        DisplayRow {
            label: "Latency p95 (ms)",
            base: bs.latency_p95_ms,
            tuned: ts.latency_p95_ms,
            delta: ts.latency_p95_ms - bs.latency_p95_ms,
            teacher: ms.map(|m| m.latency_p95_ms),
            unit: " ms",
        },
    ];

    for r in rows {
        if has_teacher {
            let m_cell = r
                .teacher
                .map_or_else(|| "-".to_string(), |v| format!("{v:.1}"));
            let _ = writeln!(
                md,
                "| `{split}` (n={}) | {} | {:.1} | {:.1} | {:+.1}{} | {m_cell} |",
                ts.count, r.label, r.base, r.tuned, r.delta, r.unit
            );
        } else {
            let _ = writeln!(
                md,
                "| `{split}` (n={}) | {} | {:.1} | {:.1} | {:+.1}{} |",
                ts.count, r.label, r.base, r.tuned, r.delta, r.unit
            );
        }
    }
}

fn recomputed_display_summary(report: &EvalReport) -> Option<BTreeMap<String, SplitSummary>> {
    if report.results.is_empty() || validate_report_summary(report).is_err() {
        return None;
    }
    let mut recomputed = summarize_results(&report.results);
    for (split, rec) in &mut recomputed {
        if let Some(stored) = report.summary.get(split) {
            if rec.latency_p50_ms == 0.0 && stored.latency_p50_ms > 0.0 {
                rec.latency_p50_ms = stored.latency_p50_ms;
            }
            if rec.latency_p95_ms == 0.0 && stored.latency_p95_ms > 0.0 {
                rec.latency_p95_ms = stored.latency_p95_ms;
            }
        }
    }
    Some(recomputed)
}

fn write_slice_table(md: &mut String, slices: &BTreeMap<String, SliceGateVerdict>) {
    if slices.is_empty() {
        return;
    }
    md.push_str("\n### Per-Slice `eval` Breakdown\n\n");
    md.push_str("| Slice | n | Task success Δ | Reasoning Δ | Grounding Δ | W/L/T | Gate |\n");
    md.push_str("| --- | ---: | ---: | ---: | ---: | --- | --- |\n");
    for (name, sv) in slices {
        let safe_name = escape_md_code_cell(name);
        let count_cell = if sv.base_count == sv.tuned_count {
            format!("{}", sv.tuned_count)
        } else {
            format!("{}/{}", sv.base_count, sv.tuned_count)
        };
        let wlt_cell = sv.win_loss_tie.map_or_else(
            || "-".to_string(),
            |w| format!("`{}W/{}L/{}T`", w.wins, w.losses, w.ties),
        );
        let _ = writeln!(
            md,
            "| `{safe_name}` | {count_cell} | {:+.1} pp | {:+.1} | {:+.1} pp | {wlt_cell} | `{}` |",
            sv.strict_pass_pp_delta,
            sv.reasoning_delta,
            sv.grounding_violation_pp_delta,
            sv.status.label(),
        );
    }
}

/// Render a Markdown comparison table for Base vs. Tuned (+ optional Teacher) using default thresholds.
#[must_use]
pub fn format_comparison_markdown(
    base_name: &str,
    base: &EvalReport,
    tuned_name: &str,
    tuned: &EvalReport,
    teacher: Option<(&str, &EvalReport)>,
) -> String {
    format_comparison_markdown_with_thresholds(
        base_name,
        base,
        tuned_name,
        tuned,
        teacher,
        GateThresholds::default(),
    )
}

/// Render a Markdown comparison table for Base vs. Tuned (+ optional Teacher) using explicit [`GateThresholds`].
#[must_use]
pub fn format_comparison_markdown_with_thresholds(
    base_name: &str,
    base: &EvalReport,
    tuned_name: &str,
    tuned: &EvalReport,
    teacher: Option<(&str, &EvalReport)>,
    thresholds: GateThresholds,
) -> String {
    let verdict = evaluate_reports_go_no_go(base, tuned, thresholds);
    let mut md = String::new();
    let _ = writeln!(
        md,
        "## Base vs. Tuned Comparison (`{}`)\n",
        verdict.decision
    );
    let _ = writeln!(md, "- Base: `{}` ({base_name})", base.model);
    let _ = writeln!(md, "- Tuned: `{}` ({tuned_name})", tuned.model);
    if let Some((t_name, t_rep)) = teacher {
        let _ = writeln!(md, "- MoA teacher: `{}` ({t_name})", t_rep.model);
    }
    md.push('\n');

    if teacher.is_some() {
        md.push_str("| Split | Metric | Base | Tuned | Delta | MoA Teacher |\n");
        md.push_str("| --- | --- | ---: | ---: | ---: | ---: |\n");
    } else {
        md.push_str("| Split | Metric | Base | Tuned | Delta |\n");
        md.push_str("| --- | --- | ---: | ---: | ---: |\n");
    }

    let base_recomputed = recomputed_display_summary(base);
    let tuned_recomputed = recomputed_display_summary(tuned);
    let teacher_recomputed = teacher.and_then(|(_, tr)| recomputed_display_summary(tr));
    let base_view = base_recomputed.as_ref().unwrap_or(&base.summary);
    let tuned_view = tuned_recomputed.as_ref().unwrap_or(&tuned.summary);
    let use_verdict_deltas = thresholds_valid(thresholds)
        && validate_report_summary(base).is_ok()
        && validate_report_summary(tuned).is_ok()
        && validate_matched_cohort(base, tuned).is_ok();

    let splits: BTreeSet<&String> = base_view.keys().chain(tuned_view.keys()).collect();
    let default_split = SplitSummary::default();
    for split in splits {
        let bs = base_view.get(split).unwrap_or(&default_split);
        let ts = tuned_view.get(split).unwrap_or(&default_split);
        let ms = teacher.and_then(|(_, tr)| {
            teacher_recomputed
                .as_ref()
                .unwrap_or(&tr.summary)
                .get(split)
        });
        write_split_rows(
            &mut md,
            split,
            bs,
            ts,
            ms,
            teacher.is_some(),
            use_verdict_deltas.then_some(&verdict),
        );
    }

    write_slice_table(&mut md, &verdict.slices);

    if !base.results.is_empty() && !tuned.results.is_empty() {
        let wlt = compute_win_loss_tie(base, tuned, "eval");
        let _ = writeln!(
            md,
            "\n**Paired `eval` W/L/T (Tuned vs. Base):** `{}W / {}L / {}T`",
            wlt.wins, wlt.losses, wlt.ties
        );
    }

    let slice_label = match &verdict.slice_gate {
        Some(sg) if sg.evaluated_slices == 0 && verdict.gates.no_slice_regression.is_pass() => {
            format!("NOT EVALUATED (0 slices >= {})", sg.min_slice_count)
        }
        _ => verdict.gates.no_slice_regression.label().to_string(),
    };

    let _ = writeln!(
        md,
        "\n**Go/No-Go verdict:** `{}` (reasoning_gain={}, strict_pass_gain={}, no_control_regression={}, no_grounding_regression={}, no_slice_regression={slice_label})",
        verdict.decision,
        verdict.gates.reasoning_gain.label(),
        verdict.gates.strict_pass_gain.label(),
        verdict.gates.no_control_regression.label(),
        verdict.gates.no_grounding_regression.label(),
    );
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round1_matches_python_half_to_even_boundary_values() {
        // Exact binary64 halves round to even (`7.25 -> 7.2`, `7.75 -> 7.8`),
        // and values stored slightly below half (`7.35`, `0.15`) round down just like Python `round(x, 1)`.
        assert!((round1(7.25) - 7.2).abs() < f64::EPSILON);
        assert!((round1(7.75) - 7.8).abs() < f64::EPSILON);
        assert!((round1(7.35) - 7.3).abs() < f64::EPSILON);
        assert!((round1(0.15) - 0.1).abs() < f64::EPSILON);
        assert!((round1(-0.0) - 0.0).abs() < f64::EPSILON);
        assert!(round1(-0.0).is_sign_positive());
    }

    #[test]
    fn validate_report_summary_rejects_tampered_and_partially_sliced_reports() {
        let row = GradedTaskResult {
            task_id: "eval-1".to_string(),
            split: "eval".to_string(),
            slice: Some("sql".to_string()),
            score: 40,
            style_score: 40,
            reasoning_score: 0,
            strict_pass: false,
            grounding_violation: false,
            should_escalate: true,
            elapsed_ms: 10.0,
            checks: BTreeMap::new(),
            reasons: vec![],
        };
        let mut rep = EvalReport {
            model: "tuned".to_string(),
            base_url: None,
            tasks_file: None,
            tasks_sha256: None,
            model_sha256: None,
            summary: summarize_results(std::slice::from_ref(&row)),
            results: vec![row.clone()],
        };
        assert!(validate_report_summary(&rep).is_ok());

        // Partially sliced eval split (1 tagged, 1 untagged) must be rejected.
        let mut untagged = row;
        untagged.task_id = "eval-2".to_string();
        untagged.slice = None;
        let partial_rows = vec![rep.results[0].clone(), untagged];
        let partial = EvalReport {
            model: "partial".to_string(),
            base_url: None,
            tasks_file: None,
            tasks_sha256: None,
            model_sha256: None,
            summary: summarize_results(&partial_rows),
            results: partial_rows,
        };
        assert!(validate_report_summary(&partial).is_err());

        let mut tampered_slice = rep.clone();
        tampered_slice
            .summary
            .get_mut("eval")
            .expect("eval split")
            .slices
            .get_mut("sql")
            .expect("sql slice")
            .strict_pass_pct = 100.0;
        assert!(validate_report_summary(&tampered_slice).is_err());

        rep.summary
            .get_mut("eval")
            .expect("eval split")
            .mean_reasoning_score = 60.0;
        assert!(validate_report_summary(&rep).is_err());
    }

    #[test]
    fn escape_md_code_cell_neutralizes_pipes_backticks_and_newlines() {
        assert_eq!(escape_md_code_cell("a|b`c\nd\re"), "a\\|b'c d e");
    }
}
