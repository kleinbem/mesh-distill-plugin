//! `#2575` split aggregation, paired Win/Loss/Tie statistics, and Go/No-Go promotion gate.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

use serde::{Deserialize, Serialize};

use crate::rubric::GradedTaskResult;

#[expect(
    clippy::cast_precision_loss,
    reason = "benchmark counts and sample indices are well below 2^52"
)]
const fn count_f64(n: usize) -> f64 {
    n as f64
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
        let total_f = count_f64(total);
        let strict_passes = rows.iter().filter(|r| r.strict_pass).count();
        let mean_score: f64 = rows.iter().map(|r| f64::from(r.score)).sum::<f64>() / total_f;
        let mean_style: f64 = rows.iter().map(|r| f64::from(r.style_score)).sum::<f64>() / total_f;
        let mean_reasoning: f64 = rows
            .iter()
            .map(|r| f64::from(r.reasoning_score))
            .sum::<f64>()
            / total_f;
        let grounding = rows.iter().filter(|r| r.grounding_violation).count();
        let escalations = rows.iter().filter(|r| r.should_escalate).count();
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

        out.insert(
            split,
            SplitSummary {
                count: total,
                strict_pass: strict_passes,
                strict_pass_pct: round1(100.0 * count_f64(strict_passes) / total_f),
                mean_score: round1(mean_score),
                mean_style_score: round1(mean_style),
                mean_reasoning_score: round1(mean_reasoning),
                grounding_violation_pct: round1(100.0 * count_f64(grounding) / total_f),
                escalation_rate_pct: round1(100.0 * count_f64(escalations) / total_f),
                request_errors: 0,
                latency_p50_ms: percentile(&latencies, 50.0),
                latency_p95_ms: percentile(&latencies, 95.0),
                check_rates_pct,
            },
        );
    }
    out
}

/// Pre-registered `#2575` Gate 0 Go/No-Go thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GateThresholds {
    /// Minimum required `eval` reasoning score improvement (`+8.0` out of `60` by default).
    pub min_eval_reasoning_delta: f64,
    /// Minimum required `eval` strict pass-rate improvement in percentage points (`+15.0 pp` by default).
    pub min_eval_strict_pass_pp_delta: f64,
    /// Minimum allowed `control` strict pass-rate delta (`0.0 pp` — zero regression by default).
    pub min_control_strict_pass_pp_delta: f64,
}

impl Default for GateThresholds {
    fn default() -> Self {
        Self {
            min_eval_reasoning_delta: 8.0,
            min_eval_strict_pass_pp_delta: 15.0,
            min_control_strict_pass_pp_delta: 0.0,
        }
    }
}

/// Final promotion gate decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Decision {
    /// All four pre-registered Go/No-Go gates passed; candidate GGUF may be promoted.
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
}

impl GateCheckResults {
    /// Whether all four pre-registered gates passed.
    #[must_use]
    pub const fn all_passed(self) -> bool {
        self.reasoning_gain.is_pass()
            && self.strict_pass_gain.is_pass()
            && self.no_control_regression.is_pass()
            && self.no_grounding_regression.is_pass()
    }
}

/// Computed Go/No-Go verdict comparing Base vs. Tuned summaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoNoGoVerdict {
    /// Overall promotion decision (`GO` iff all four gates pass).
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
    /// Individual pass/fail outcomes for each of the four gates.
    pub gates: GateCheckResults,
}

/// Verify that an [`EvalReport`]'s stored `summary` metrics match its per-task `results`.
///
/// # Errors
///
/// Returns an explanatory message if `results` is non-empty and any split summary diverges from
/// recomputing [`summarize_results`] over `report.results`.
pub fn validate_report_summary(report: &EvalReport) -> Result<(), String> {
    if report.results.is_empty() {
        return Ok(());
    }
    let recomputed = summarize_results(&report.results);
    for split in ["eval", "control"] {
        let expected = recomputed.get(split);
        let actual = report.summary.get(split);
        match (expected, actual) {
            (None, None) => {}
            (None, Some(a)) if a.count == 0 => {}
            (Some(e), Some(a)) => {
                let approx = |x: f64, y: f64| (x - y).abs() <= 0.11;
                if e.count != a.count
                    || e.strict_pass != a.strict_pass
                    || !approx(e.strict_pass_pct, a.strict_pass_pct)
                    || !approx(e.mean_score, a.mean_score)
                    || !approx(e.mean_style_score, a.mean_style_score)
                    || !approx(e.mean_reasoning_score, a.mean_reasoning_score)
                    || !approx(e.grounding_violation_pct, a.grounding_violation_pct)
                    || !approx(e.escalation_rate_pct, a.escalation_rate_pct)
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

/// Verify that `base` and `tuned` reports evaluated the exact same benchmark cohort and content.
///
/// # Errors
///
/// Returns an explanatory message if task IDs, splits, split counts, or `tasks_sha256` differ.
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
    Ok(())
}

/// Evaluate pre-registered `#2575` Go/No-Go promotion gates.
#[must_use]
pub fn evaluate_go_no_go(
    base_summary: &BTreeMap<String, SplitSummary>,
    tuned_summary: &BTreeMap<String, SplitSummary>,
    thresholds: GateThresholds,
) -> GoNoGoVerdict {
    let default_split = SplitSummary::default();
    let b_eval = base_summary.get("eval").unwrap_or(&default_split);
    let a_eval = tuned_summary.get("eval").unwrap_or(&default_split);
    let b_ctrl = base_summary.get("control").unwrap_or(&default_split);
    let a_ctrl = tuned_summary.get("control").unwrap_or(&default_split);

    let eval_reasoning_delta = round1(a_eval.mean_reasoning_score - b_eval.mean_reasoning_score);
    let eval_style_delta = round1(a_eval.mean_style_score - b_eval.mean_style_score);
    let eval_strict_pass_pp_delta = round1(a_eval.strict_pass_pct - b_eval.strict_pass_pct);
    let eval_grounding_violation_pp_delta =
        round1(a_eval.grounding_violation_pct - b_eval.grounding_violation_pct);
    let eval_escalation_pp_delta = round1(a_eval.escalation_rate_pct - b_eval.escalation_rate_pct);
    let control_strict_pass_pp_delta = round1(a_ctrl.strict_pass_pct - b_ctrl.strict_pass_pct);

    let has_eval = b_eval.count > 0
        && a_eval.count > 0
        && b_eval.request_errors == 0
        && a_eval.request_errors == 0;
    let has_ctrl = b_ctrl.count > 0
        && a_ctrl.count > 0
        && b_ctrl.request_errors == 0
        && a_ctrl.request_errors == 0;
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

fn write_split_rows(
    md: &mut String,
    split: &str,
    bs: &SplitSummary,
    ts: &SplitSummary,
    ms: Option<&SplitSummary>,
    has_teacher: bool,
) {
    let rows: [(&str, f64, f64, Option<f64>, &str); 7] = [
        (
            "Task success (%)",
            bs.strict_pass_pct,
            ts.strict_pass_pct,
            ms.map(|m| m.strict_pass_pct),
            " pp",
        ),
        (
            "Style / format (0-40)",
            bs.mean_style_score,
            ts.mean_style_score,
            ms.map(|m| m.mean_style_score),
            "",
        ),
        (
            "Reasoning / CLI (0-60)",
            bs.mean_reasoning_score,
            ts.mean_reasoning_score,
            ms.map(|m| m.mean_reasoning_score),
            "",
        ),
        (
            "Grounding violations (%)",
            bs.grounding_violation_pct,
            ts.grounding_violation_pct,
            ms.map(|m| m.grounding_violation_pct),
            " pp",
        ),
        (
            "Local escalation rate (%)",
            bs.escalation_rate_pct,
            ts.escalation_rate_pct,
            ms.map(|m| m.escalation_rate_pct),
            " pp",
        ),
        (
            "Latency p50 (ms)",
            bs.latency_p50_ms,
            ts.latency_p50_ms,
            ms.map(|m| m.latency_p50_ms),
            " ms",
        ),
        (
            "Latency p95 (ms)",
            bs.latency_p95_ms,
            ts.latency_p95_ms,
            ms.map(|m| m.latency_p95_ms),
            " ms",
        ),
    ];

    for (label, b_val, t_val, m_val, unit) in rows {
        let delta = t_val - b_val;
        if has_teacher {
            let m_cell = m_val.map_or_else(|| "-".to_string(), |v| format!("{v:.1}"));
            let _ = writeln!(
                md,
                "| `{split}` (n={}) | {label} | {b_val:.1} | {t_val:.1} | {delta:+.1}{unit} | {m_cell} |",
                ts.count
            );
        } else {
            let _ = writeln!(
                md,
                "| `{split}` (n={}) | {label} | {b_val:.1} | {t_val:.1} | {delta:+.1}{unit} |",
                ts.count
            );
        }
    }
}

/// Render a Markdown comparison table for Base vs. Tuned (+ optional Teacher).
#[must_use]
pub fn format_comparison_markdown(
    base_name: &str,
    base: &EvalReport,
    tuned_name: &str,
    tuned: &EvalReport,
    teacher: Option<(&str, &EvalReport)>,
) -> String {
    let verdict = evaluate_go_no_go(&base.summary, &tuned.summary, GateThresholds::default());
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

    let splits: BTreeSet<&String> = base.summary.keys().chain(tuned.summary.keys()).collect();
    let default_split = SplitSummary::default();
    for split in splits {
        let bs = base.summary.get(split).unwrap_or(&default_split);
        let ts = tuned.summary.get(split).unwrap_or(&default_split);
        let ms = teacher.and_then(|(_, tr)| tr.summary.get(split));
        write_split_rows(&mut md, split, bs, ts, ms, teacher.is_some());
    }

    if !base.results.is_empty() && !tuned.results.is_empty() {
        let wlt = compute_win_loss_tie(base, tuned, "eval");
        let _ = writeln!(
            md,
            "\n**Paired `eval` W/L/T (Tuned vs. Base):** `{}W / {}L / {}T`",
            wlt.wins, wlt.losses, wlt.ties
        );
    }

    let _ = writeln!(
        md,
        "\n**Go/No-Go verdict:** `{}` (reasoning_gain={}, strict_pass_gain={}, no_control_regression={}, no_grounding_regression={})",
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
    fn validate_report_summary_rejects_tampered_summary() {
        let row = GradedTaskResult {
            task_id: "eval-1".to_string(),
            split: "eval".to_string(),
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
            results: vec![row],
        };
        assert!(validate_report_summary(&rep).is_ok());

        rep.summary
            .get_mut("eval")
            .expect("eval split")
            .mean_reasoning_score = 60.0;
        assert!(validate_report_summary(&rep).is_err());
    }
}
