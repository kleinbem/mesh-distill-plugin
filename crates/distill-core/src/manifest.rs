//! Sanitized dataset manifests and immutable SHA-256 bundle manifests (`#1923`).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::capture::{PrepareOptions, PrepareStats, VerificationMode};
use crate::redact::SecretPolicy;

/// Compute lowercase hex SHA-256 of an in-memory byte slice.
#[must_use]
pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Compute lowercase hex SHA-256 by streaming from an arbitrary reader.
///
/// # Errors
///
/// Returns [`std::io::Error`] if reading from `reader` fails.
pub fn sha256_reader<R: Read>(reader: &mut R) -> Result<String, std::io::Error> {
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 16 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Compute lowercase hex SHA-256 of a file on disk without loading it entirely into RAM.
///
/// # Errors
///
/// Returns [`std::io::Error`] if the file cannot be opened or read.
pub fn sha256_file(path: impl AsRef<Path>) -> Result<String, std::io::Error> {
    let mut file = File::open(path.as_ref())?;
    sha256_reader(&mut file)
}

/// Compute relative path -> SHA-256 map for every regular file under `root`.
///
/// # Errors
///
/// Returns [`std::io::Error`] if directory traversal or file hashing fails.
pub fn hash_directory(root: impl AsRef<Path>) -> Result<BTreeMap<String, String>, std::io::Error> {
    let root = root.as_ref();
    let mut out = BTreeMap::new();
    match fs::symlink_metadata(root) {
        Ok(meta) if meta.file_type().is_dir() => {}
        Ok(_) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("refusing non-directory or symlink root: {}", root.display()),
            ));
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(err) => return Err(err),
    }
    walk_hash(root, root, &mut out)?;
    Ok(out)
}

fn sha256_regular_nofollow(path: &Path) -> Result<String, std::io::Error> {
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let mut file = opts.open(path)?;
    if !file.metadata()?.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("refusing non-regular file: {}", path.display()),
        ));
    }
    sha256_reader(&mut file)
}

fn walk_hash(
    root: &Path,
    dir: &Path,
    out: &mut BTreeMap<String, String>,
) -> Result<(), std::io::Error> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let ft = entry.file_type()?;
        let path = entry.path();
        if ft.is_dir() {
            walk_hash(root, &path, out)?;
        } else if ft.is_file() {
            let rel_path = path.strip_prefix(root).unwrap_or(&path);
            let mut parts = Vec::new();
            for comp in rel_path.components() {
                let s = comp.as_os_str().to_str().ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("non-UTF-8 path in manifest directory: {}", path.display()),
                    )
                })?;
                if s.contains('\\') || s.contains('/') {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!(
                            "ambiguous path separator inside filename: {}",
                            path.display()
                        ),
                    ));
                }
                parts.push(s);
            }
            let rel = parts.join("/");
            if out
                .insert(rel.clone(), sha256_regular_nofollow(&path)?)
                .is_some()
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("duplicate normalized manifest path: {rel}"),
                ));
            }
        }
    }
    Ok(())
}

fn basename_str(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

const fn default_historical_secret_policy() -> SecretPolicy {
    SecretPolicy::Off
}

/// Filter summary stored inside [`PrepareManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrepareFilters {
    /// Minimum worker drafts required to accept a captured turn.
    pub min_drafts: usize,
    /// Whether deterministic rubric verification was enforced.
    pub require_grade_pass: bool,
    /// Minimum rubric score required when `require_grade_pass` is true.
    pub min_score: u32,
    /// Whether verified `#3298` worker drafts were eligible to rescue unverified reducer finals.
    pub recover_verified_drafts: bool,
    /// Credential/secret handling policy applied during preparation.
    #[serde(default = "default_historical_secret_policy")]
    pub secret_policy: SecretPolicy,
    /// Whether email addresses were additionally scrubbed/checked during preparation.
    #[serde(default)]
    pub redact_emails: bool,
}

/// Sanitized output filenames inside [`PrepareManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrepareOutputs {
    /// Basename of the chat-format SFT dataset (`train_sft.jsonl`).
    pub train_sft: String,
    /// Basename of the full provenance dataset (`train_provenance.jsonl`).
    pub train_provenance: String,
    /// Basename of the `#3298` worker-draft preference dataset (`train_dpo.jsonl`).
    pub train_dpo: String,
}

/// Sanitized dataset preparation manifest (`manifest.json`), storing basenames only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrepareManifest {
    /// Basenames of ingested `MESH_MOA_CAPTURE_PATH` JSONL files.
    pub capture_files: Vec<String>,
    /// Basename of the benchmark task JSONL file.
    pub tasks_file: String,
    /// Applied filtering and recovery settings.
    pub filters: PrepareFilters,
    /// Resulting line, filter, recovery, and leak-guard counters.
    pub stats: PrepareStats,
    /// Basenames of written output JSONL files.
    pub outputs: PrepareOutputs,
}

impl PrepareManifest {
    /// Construct a host-path-free manifest from preparation inputs and counters.
    #[must_use]
    pub fn new<P: AsRef<Path>>(
        capture_paths: &[P],
        tasks_path: impl AsRef<Path>,
        options: &PrepareOptions,
        stats: PrepareStats,
    ) -> Self {
        let (require_grade_pass, min_score) = match options.verification {
            VerificationMode::RequireScore { min_score } => (true, min_score),
            VerificationMode::Unfiltered => (false, 0),
        };
        Self {
            capture_files: capture_paths
                .iter()
                .map(|p| basename_str(p.as_ref()))
                .collect(),
            tasks_file: basename_str(tasks_path.as_ref()),
            filters: PrepareFilters {
                min_drafts: options.min_drafts,
                require_grade_pass,
                min_score,
                recover_verified_drafts: options.draft_recovery.is_enabled(),
                secret_policy: options.secret_policy,
                redact_emails: options.redact_emails,
            },
            stats,
            outputs: PrepareOutputs {
                train_sft: "train_sft.jsonl".to_string(),
                train_provenance: "train_provenance.jsonl".to_string(),
                train_dpo: "train_dpo.jsonl".to_string(),
            },
        }
    }
}

/// Observed training/export runtime telemetry recorded inside [`BundleManifest`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BundleRunTelemetry {
    /// Total wall-clock seconds spent in the training run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_secs: Option<f64>,
    /// Peak resident/GPU memory observed during training (MiB).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_mem_mib: Option<u64>,
    /// Mean trained tokens per second when reported by the backend worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_sec: Option<f64>,
    /// Peak GPU/SoC temperature sampled during training (degrees Celsius).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_temp_celsius: Option<u32>,
    /// Peak Jetson INA3221 board power sampled during training (milliwatts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_power_mw: Option<u64>,
}

/// Immutable training/export bundle manifest (`#1923` `bundle-manifest.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleManifest {
    /// Schema revision number (`2`).
    pub schema_version: u32,
    /// Optional owning job identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// Typed recipe executed (`"sft-lora"` or `"sft-dpo-lora"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// Base Hugging Face model ID (e.g., `"Qwen/Qwen3-4B"`).
    pub base_model: String,
    /// Optional upstream commit hash of `base_model`.
    pub model_revision: Option<String>,
    /// Deterministic SHA-256 fingerprint of the tokenizer files used for training/fusion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    /// SHA-256 of `train_sft.jsonl`.
    pub train_sft_sha256: Option<String>,
    /// SHA-256 of optional held-out validation `val_sft.jsonl`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_sft_sha256: Option<String>,
    /// SHA-256 of `train_dpo.jsonl` when Stage 2 DPO was run.
    pub train_dpo_sha256: Option<String>,
    /// Deterministic PRNG seed used during training.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Recorded training hyperparameters snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hyperparameters: Option<serde_json::Value>,
    /// Pinned trainer/backend package versions (e.g., `torch`, `peft`, `trl`, `mlx_lm`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub trainer_versions: BTreeMap<String, String>,
    /// Observed wall time, memory, throughput, thermal, and power telemetry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_telemetry: Option<BundleRunTelemetry>,
    /// Quantization scheme (e.g., `"Q4_K_M"`).
    pub quant_type: String,
    /// Basename of the exported GGUF artifact.
    pub quant_gguf_filename: String,
    /// Full-file SHA-256 of the exported GGUF artifact.
    pub quant_gguf_sha256: Option<String>,
    /// Byte length of the exported GGUF artifact.
    pub quant_gguf_bytes: Option<u64>,
    /// Relative bundle directory of the selected adapter hashed in `adapter_hashes` (e.g. `"sft/adapter"` or `"dpo/adapter"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_rel_dir: Option<String>,
    /// Relative filename -> SHA-256 map for `SafeTensors` adapter files.
    pub adapter_hashes: BTreeMap<String, String>,
    /// Relative filename -> SHA-256 map for fused `SafeTensors` checkpoint files.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fused_safetensors_hashes: BTreeMap<String, String>,
    /// `#2575` Go/No-Go verdict label (`"GO"` or `"NO-GO"`).
    pub gate_decision: Option<String>,
    /// Whether this artifact was promoted into the active slot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promoted_slot_active: Option<bool>,
    /// Optional SPDX license or provenance declaration for the trained artifact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
}
