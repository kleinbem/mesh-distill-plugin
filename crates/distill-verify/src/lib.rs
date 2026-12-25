//! Deterministic execution graders (`rusqlite`, `jq`, CLI regex, plain-text controls) and `#2575` Go/No-Go gate.

mod exec;
mod gate;
mod open_traffic;
mod rubric;
mod shell_readonly;

pub use exec::{canonical_equal, grade_exec_task};
pub use gate::{
    Decision, EvalReport, GateCheckResults, GateStatus, GateThresholds, GoNoGoVerdict,
    SliceGateStatus, SliceGateSummary, SliceGateVerdict, SliceSummary, SplitSummary, WinLossTie,
    compute_win_loss_tie, evaluate_go_no_go, evaluate_reports_go_no_go, format_comparison_markdown,
    format_comparison_markdown_with_thresholds, summarize_results, validate_matched_cohort,
    validate_report_summary,
};
pub use open_traffic::{
    OpenTrafficTurnSpec, ToolChoicePolicy, extract_tool_calls_from_text, format_openai_tool_calls,
    grade_open_traffic_candidate, infer_open_traffic_spec, validate_json_schema,
};
pub use rubric::{GradedTaskResult, grade_task, grade_verdict};
