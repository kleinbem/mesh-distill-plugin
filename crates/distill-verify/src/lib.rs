//! Deterministic execution graders (`rusqlite`, `jq`, CLI regex, plain-text controls) and `#2575` Go/No-Go gate.

mod exec;
mod gate;
mod rubric;

pub use exec::{canonical_equal, grade_exec_task};
pub use gate::{
    Decision, EvalReport, GateCheckResults, GateStatus, GateThresholds, GoNoGoVerdict,
    SplitSummary, WinLossTie, compute_win_loss_tie, evaluate_go_no_go, format_comparison_markdown,
    summarize_results, validate_matched_cohort,
};
pub use rubric::{GradedTaskResult, grade_task, grade_verdict};
