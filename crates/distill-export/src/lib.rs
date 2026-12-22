//! GGUF quantization/export plans, gate-enforced atomic promotion, and Hugging Face staging.

mod bundle;
mod bundle_verify;
mod gguf;
mod hf;

pub use bundle::{
    BundleAssemblyInput, assemble_and_write_bundle_manifest, compute_tokenizer_sha256,
};
pub use bundle_verify::{
    BundleCheckEntry, BundleVerificationReport, BundleVerifyStatus, verify_bundle_manifest,
};
pub use gguf::{
    ArtifactManifest, ExportBackend, ExportError, ExportPlan, GgufHeaderSummary, PromotedSlot,
    PromotedSlotStatus, build_export_plan, execute_quantize_plan,
    execute_quantize_plan_cancellable, inspect_promoted_slot, promote_if_go,
    promote_verified_if_go, rollback_promotion, verify_gguf_header,
};
pub use hf::{DatasetStageSpec, ModelStageSpec, stage_dataset_repo, stage_model_repo};
