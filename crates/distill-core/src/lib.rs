//! Core types, `#3298` `MoA` capture ingestion, DPO preference mining, manifests, and durable job state.

mod capture;
mod dataset;
mod job;
mod manifest;
mod redact;
mod schema;

pub use capture::{
    CapturePrepError, DraftRecovery, GradeVerdict, PrepareOptions, PrepareStats, PreparedDpoRow,
    PreparedProvenanceRow, PreparedSftRow, SchemaEvalStatus, VerificationMode, prepare_dataset,
    prepare_open_traffic_dataset,
};
pub use dataset::{DatasetFormat, IngestManifest, IngestOptions, normalize_consented_dataset};
pub use job::{
    JobError, JobId, JobPhase, JobProgress, JobRecord, JobSpec, JobStore, LlamaCppExportSpec,
    PostTrainPipeline, PostTrainPromoteSpec, PostTrainQuantizeSpec, TrainRecipe,
};
pub use manifest::{
    BundleManifest, BundleRunTelemetry, PrepareFilters, PrepareManifest, PrepareOutputs,
    hash_directory, sha256_bytes, sha256_file, sha256_reader,
};
pub use redact::{
    CaptureInspection, CapturePruneSummary, SecretPolicy, inspect_capture_file,
    messages_have_secrets, prune_capture_file, redact_messages, redact_text, text_has_secrets,
};
pub use schema::{
    CLI_SYSTEM_PROMPT, CONTROL_SYSTEM_PROMPT, ChatMessage, CliCategory, CliTool,
    EXEC_PLAN_SYSTEM_PROMPT, EXEC_SYSTEM_PROMPT, ExecCase, ExecKind, ParseEnumError,
    ParseJsonOutcome, SchemaError, SchemaMode, Split, Task, TaskSpec, build_task_messages,
    contains_blocked_prompt, index_tasks_by_prompt, load_tasks, load_tasks_with_sha256,
    normalize_outer_thinking, normalize_prompt, parse_strict_json_object, strip_outer_thinking,
    strip_thinking, try_index_tasks_by_prompt,
};
