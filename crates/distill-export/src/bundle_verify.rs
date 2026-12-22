//! Pure-Rust cryptographic verifier for `#1923` `bundle-manifest.json` artifacts.
//!
//! Validates manifest schema, SHA-256 hex well-formedness, symlink safety, adapter and fused
//! `SafeTensors` directory trees, composite tokenizer fingerprint, and quantized GGUF byte size,
//! whole-file SHA-256, and GGUF binary header integrity.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use distill_core::{BundleManifest, hash_directory, sha256_reader};
use serde::{Deserialize, Serialize};

use crate::bundle::compute_tokenizer_sha256;
use crate::gguf::{ExportError, open_regular_readonly_nofollow, verify_gguf_header_on_file};

const MAX_BUNDLE_MANIFEST_BYTES: u64 = 1024 * 1024;

/// High-level integrity verdict returned by [`verify_bundle_manifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleVerifyStatus {
    /// Every recorded artifact exists on disk and matches its SHA-256 and structural checks.
    Verified,
    /// One or more artifacts failed SHA-256, byte-size, path-safety, or GGUF header verification.
    Tampered,
    /// No cryptographic mismatch was found, but recorded artifacts are missing or empty.
    Incomplete,
}

/// Result of a single named check inside [`BundleVerificationReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleCheckEntry {
    /// Stable check identifier (e.g., `"manifest_schema"`, `"adapter_files"`, `"quant_gguf"`).
    pub name: String,
    /// Whether this check passed.
    pub passed: bool,
    /// Human-readable summary or mismatch diagnostic.
    pub detail: String,
}

/// Structured integrity report produced by [`verify_bundle_manifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleVerificationReport {
    /// Overall integrity verdict (`verified`, `tampered`, or `incomplete`).
    pub status: BundleVerifyStatus,
    /// Path of the verified `bundle-manifest.json` file.
    pub manifest_path: PathBuf,
    /// Root bundle directory containing `sft/`, `dpo/`, and `export/`.
    pub bundle_dir: PathBuf,
    /// Manifest schema version read from `bundle-manifest.json`.
    pub schema_version: u32,
    /// Optional owning job identifier from the manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// Base Hugging Face model ID declared in the manifest.
    pub base_model: String,
    /// Optional recipe declared in the manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// Optional `#2575` Go/No-Go gate decision recorded in the manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_decision: Option<String>,
    /// Individual integrity checks executed against the bundle.
    pub checks: Vec<BundleCheckEntry>,
    /// Detailed error messages for every failed check.
    pub errors: Vec<String>,
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_safe_single_filename(name: &str) -> bool {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains('\0') {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn is_safe_relative_manifest_path(rel: &str) -> bool {
    if rel.is_empty() || rel.contains('\\') || rel.contains('\0') || rel.starts_with('/') {
        return false;
    }
    let mut has_component = false;
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(_) => has_component = true,
            _ => return false,
        }
    }
    has_component
}

fn resolve_manifest_and_bundle_dir(path: &Path) -> Result<(PathBuf, PathBuf), ExportError> {
    let meta = fs::symlink_metadata(path).map_err(|source| ExportError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let ft = meta.file_type();
    if ft.is_dir() {
        Ok((path.join("bundle-manifest.json"), path.to_path_buf()))
    } else if ft.is_file() {
        let bundle_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        Ok((path.to_path_buf(), bundle_dir))
    } else {
        Err(ExportError::Io {
            path: path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing symlink or non-regular bundle path",
            ),
        })
    }
}

fn read_manifest_bounded(manifest_path: &Path) -> Result<BundleManifest, ExportError> {
    let (file, _) = open_regular_readonly_nofollow(manifest_path)?;
    let mut raw = String::new();
    let mut limited = file.take(MAX_BUNDLE_MANIFEST_BYTES.saturating_add(1));
    limited
        .read_to_string(&mut raw)
        .map_err(|source| ExportError::Io {
            path: manifest_path.display().to_string(),
            source,
        })?;
    if raw.len() as u64 > MAX_BUNDLE_MANIFEST_BYTES {
        return Err(ExportError::Io {
            path: manifest_path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("bundle-manifest.json exceeds {MAX_BUNDLE_MANIFEST_BYTES} bytes"),
            ),
        });
    }
    Ok(serde_json::from_str(&raw)?)
}

fn resolve_adapter_dir(bundle_dir: &Path, manifest: &BundleManifest) -> PathBuf {
    let dpo_dir = bundle_dir.join("dpo").join("adapter");
    let sft_dir = bundle_dir.join("sft").join("adapter");
    match manifest.recipe.as_deref() {
        Some("sft-dpo-lora") => {
            if manifest.train_dpo_sha256.is_some() || fs::symlink_metadata(&dpo_dir).is_ok() {
                dpo_dir
            } else {
                sft_dir
            }
        }
        Some("sft-lora") => sft_dir,
        _ => {
            if fs::symlink_metadata(&dpo_dir).is_ok() {
                dpo_dir
            } else {
                sft_dir
            }
        }
    }
}

struct VerifyAcc {
    checks: Vec<BundleCheckEntry>,
    errors: Vec<String>,
    tampered: bool,
    incomplete: bool,
    verified_artifacts: usize,
}

impl VerifyAcc {
    fn new() -> Self {
        Self {
            checks: Vec::new(),
            errors: Vec::new(),
            tampered: false,
            incomplete: false,
            verified_artifacts: 0,
        }
    }

    fn pass(&mut self, name: &str, detail: impl Into<String>, counts_as_artifact: bool) {
        self.checks.push(BundleCheckEntry {
            name: name.to_string(),
            passed: true,
            detail: detail.into(),
        });
        if counts_as_artifact {
            self.verified_artifacts += 1;
        }
    }

    fn fail_tampered(&mut self, name: &str, detail: impl Into<String>) {
        let msg = detail.into();
        self.tampered = true;
        self.errors.push(format!("{name}: {msg}"));
        self.checks.push(BundleCheckEntry {
            name: name.to_string(),
            passed: false,
            detail: msg,
        });
    }

    fn fail_incomplete(&mut self, name: &str, detail: impl Into<String>) {
        let msg = detail.into();
        self.incomplete = true;
        self.errors.push(format!("{name}: {msg}"));
        self.checks.push(BundleCheckEntry {
            name: name.to_string(),
            passed: false,
            detail: msg,
        });
    }
}

fn validate_manifest_schema(manifest: &BundleManifest, acc: &mut VerifyAcc) {
    let mut issues = Vec::new();
    if manifest.schema_version != 2 {
        issues.push(format!(
            "unsupported schema_version {} (expected 2)",
            manifest.schema_version
        ));
    }
    if manifest.base_model.trim().is_empty() {
        issues.push("base_model must be non-empty".to_string());
    }
    for (field, opt) in [
        ("tokenizer_sha256", manifest.tokenizer_sha256.as_deref()),
        ("train_sft_sha256", manifest.train_sft_sha256.as_deref()),
        ("val_sft_sha256", manifest.val_sft_sha256.as_deref()),
        ("train_dpo_sha256", manifest.train_dpo_sha256.as_deref()),
        ("quant_gguf_sha256", manifest.quant_gguf_sha256.as_deref()),
    ] {
        if let Some(digest) = opt
            && !is_valid_sha256_hex(digest)
        {
            issues.push(format!("invalid lowercase SHA-256 in {field}"));
        }
    }
    for (map_name, map) in [
        ("adapter_hashes", &manifest.adapter_hashes),
        (
            "fused_safetensors_hashes",
            &manifest.fused_safetensors_hashes,
        ),
    ] {
        for (rel, digest) in map {
            if !is_safe_relative_manifest_path(rel) {
                issues.push(format!("unsafe relative path {rel:?} in {map_name}"));
            }
            if !is_valid_sha256_hex(digest) {
                issues.push(format!(
                    "invalid lowercase SHA-256 for {rel:?} in {map_name}"
                ));
            }
        }
    }
    if issues.is_empty() {
        acc.pass(
            "manifest_schema",
            "schema_version=2 and SHA-256 fields valid",
            false,
        );
    } else {
        acc.fail_tampered("manifest_schema", issues.join("; "));
    }
}

fn has_symlink_parent(root: &Path, subdirs: &[&str]) -> Option<PathBuf> {
    let mut cur = root.to_path_buf();
    for seg in subdirs {
        cur.push(seg);
        if fs::symlink_metadata(&cur).is_ok_and(|m| m.file_type().is_symlink()) {
            return Some(cur);
        }
    }
    None
}

fn verify_directory_hashes(
    check_name: &str,
    bundle_dir: &Path,
    parent_segs: &[&str],
    dir: &Path,
    expected: &BTreeMap<String, String>,
    acc: &mut VerifyAcc,
) {
    if let Some(sym) = has_symlink_parent(bundle_dir, parent_segs) {
        acc.fail_tampered(
            check_name,
            format!("refusing symlinked parent directory at {}", sym.display()),
        );
        return;
    }
    match fs::symlink_metadata(dir) {
        Ok(meta) if meta.file_type().is_dir() => {}
        Ok(_) => {
            acc.fail_tampered(
                check_name,
                format!("refusing symlink or non-directory at {}", dir.display()),
            );
            return;
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            acc.fail_incomplete(check_name, format!("directory missing: {}", dir.display()));
            return;
        }
        Err(err) => {
            acc.fail_tampered(
                check_name,
                format!("failed inspecting {}: {err}", dir.display()),
            );
            return;
        }
    }
    let actual = match hash_directory(dir) {
        Ok(map) => map,
        Err(err) => {
            acc.fail_tampered(
                check_name,
                format!("failed hashing {}: {err}", dir.display()),
            );
            return;
        }
    };
    let mut missing = Vec::new();
    let mut modified = Vec::new();
    let mut extra = Vec::new();
    for (rel, exp_sha) in expected {
        match actual.get(rel) {
            None => missing.push(rel.as_str()),
            Some(act_sha) if act_sha != exp_sha => modified.push(rel.as_str()),
            Some(_) => {}
        }
    }
    for rel in actual.keys() {
        if !expected.contains_key(rel) {
            extra.push(rel.as_str());
        }
    }
    if missing.is_empty() && modified.is_empty() && extra.is_empty() {
        acc.pass(
            check_name,
            format!(
                "verified {} file(s) under {}",
                expected.len(),
                dir.display()
            ),
            true,
        );
    } else if modified.is_empty() && extra.is_empty() {
        acc.fail_incomplete(
            check_name,
            format!("missing file(s): {}", missing.join(", ")),
        );
    } else {
        let mut parts = Vec::new();
        if !modified.is_empty() {
            parts.push(format!("modified: {}", modified.join(", ")));
        }
        if !extra.is_empty() {
            parts.push(format!("unexpected: {}", extra.join(", ")));
        }
        if !missing.is_empty() {
            parts.push(format!("missing: {}", missing.join(", ")));
        }
        acc.fail_tampered(check_name, parts.join("; "));
    }
}

fn verify_tokenizer(
    bundle_dir: &Path,
    fused_dir: &Path,
    adapter_dir: &Path,
    expected_sha: &str,
    acc: &mut VerifyAcc,
) {
    if let Some(sym) = has_symlink_parent(bundle_dir, &["export", "fused-safetensors"]) {
        acc.fail_tampered(
            "tokenizer",
            format!(
                "refusing symlinked tokenizer directory at {}",
                sym.display()
            ),
        );
        return;
    }
    match compute_tokenizer_sha256(fused_dir).or_else(|| compute_tokenizer_sha256(adapter_dir)) {
        Some(actual) if actual == expected_sha => {
            acc.pass("tokenizer", "tokenizer_sha256 matches", true);
        }
        Some(actual) => {
            acc.fail_tampered(
                "tokenizer",
                format!("tokenizer_sha256 mismatch: expected {expected_sha}, got {actual}"),
            );
        }
        None => {
            acc.fail_incomplete(
                "tokenizer",
                "no canonical tokenizer files found under export/fused-safetensors or adapter dir",
            );
        }
    }
}

fn verify_quant_gguf(bundle_dir: &Path, manifest: &BundleManifest, acc: &mut VerifyAcc) {
    let fname = manifest.quant_gguf_filename.as_str();
    if !is_safe_single_filename(fname) {
        acc.fail_tampered(
            "quant_gguf",
            format!("unsafe or empty quant_gguf_filename: {fname:?}"),
        );
        return;
    }
    let Some(expected_sha) = manifest.quant_gguf_sha256.as_deref() else {
        acc.fail_incomplete(
            "quant_gguf",
            "quant_gguf_sha256 missing for recorded GGUF artifact",
        );
        return;
    };
    if let Some(sym) = has_symlink_parent(bundle_dir, &["export", "gguf"]) {
        acc.fail_tampered(
            "quant_gguf",
            format!(
                "refusing symlinked GGUF parent directory at {}",
                sym.display()
            ),
        );
        return;
    }
    let gguf_path = bundle_dir.join("export").join("gguf").join(fname);
    let (mut file, meta) = match open_regular_readonly_nofollow(&gguf_path) {
        Ok(pair) => pair,
        Err(ExportError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
            acc.fail_incomplete(
                "quant_gguf",
                format!("quantized GGUF missing: {}", gguf_path.display()),
            );
            return;
        }
        Err(err) => {
            acc.fail_tampered("quant_gguf", format!("failed opening GGUF: {err}"));
            return;
        }
    };
    if let Some(expected_bytes) = manifest.quant_gguf_bytes
        && meta.len() != expected_bytes
    {
        acc.fail_tampered(
            "quant_gguf",
            format!(
                "GGUF byte length mismatch: expected {expected_bytes}, got {}",
                meta.len()
            ),
        );
        return;
    }
    match sha256_reader(&mut file) {
        Ok(actual_sha) if actual_sha == expected_sha => {}
        Ok(actual_sha) => {
            acc.fail_tampered(
                "quant_gguf",
                format!("GGUF SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"),
            );
            return;
        }
        Err(err) => {
            acc.fail_tampered("quant_gguf", format!("failed hashing GGUF: {err}"));
            return;
        }
    }
    if let Err(err) = file.seek(SeekFrom::Start(0)) {
        acc.fail_tampered("quant_gguf", format!("failed rewinding GGUF handle: {err}"));
        return;
    }
    let gguf_path_str = gguf_path.display().to_string();
    match verify_gguf_header_on_file(file, meta.len(), &gguf_path_str) {
        Ok(summary) => {
            acc.pass(
                "quant_gguf",
                format!(
                    "GGUF v{} ({} tensors, {} bytes) verified",
                    summary.version,
                    summary.tensor_count,
                    meta.len()
                ),
                true,
            );
        }
        Err(err) => {
            acc.fail_tampered(
                "quant_gguf",
                format!("GGUF header/structure invalid: {err}"),
            );
        }
    }
}

/// Cryptographically verify a `#1923` `bundle-manifest.json` against its artifacts on disk.
///
/// Accepts either a bundle output directory (containing `bundle-manifest.json`) or an explicit
/// `bundle-manifest.json` file path. Refuses symlinks, path traversal, oversized manifests,
/// modified or unexpected files, and corrupt GGUF binaries.
///
/// # Errors
///
/// Returns [`ExportError`] if `path` cannot be opened safely (e.g. symlink, missing manifest,
/// oversized file) or if `bundle-manifest.json` is not valid JSON.
pub fn verify_bundle_manifest(path: &Path) -> Result<BundleVerificationReport, ExportError> {
    let (manifest_path, bundle_dir) = resolve_manifest_and_bundle_dir(path)?;
    let manifest = read_manifest_bounded(&manifest_path)?;

    let mut acc = VerifyAcc::new();
    validate_manifest_schema(&manifest, &mut acc);

    let adapter_dir = resolve_adapter_dir(&bundle_dir, &manifest);
    let adapter_parent = if adapter_dir.starts_with(bundle_dir.join("dpo")) {
        &["dpo"][..]
    } else {
        &["sft"][..]
    };
    let fused_dir = bundle_dir.join("export").join("fused-safetensors");

    if !manifest.adapter_hashes.is_empty() {
        verify_directory_hashes(
            "adapter_files",
            &bundle_dir,
            adapter_parent,
            &adapter_dir,
            &manifest.adapter_hashes,
            &mut acc,
        );
    }
    if !manifest.fused_safetensors_hashes.is_empty() {
        verify_directory_hashes(
            "fused_safetensors",
            &bundle_dir,
            &["export"],
            &fused_dir,
            &manifest.fused_safetensors_hashes,
            &mut acc,
        );
    }
    if let Some(expected_tok) = manifest.tokenizer_sha256.as_deref() {
        verify_tokenizer(
            &bundle_dir,
            &fused_dir,
            &adapter_dir,
            expected_tok,
            &mut acc,
        );
    }
    if !manifest.quant_gguf_filename.is_empty()
        || manifest.quant_gguf_sha256.is_some()
        || manifest.quant_gguf_bytes.is_some()
    {
        verify_quant_gguf(&bundle_dir, &manifest, &mut acc);
    }

    if !acc.tampered && !acc.incomplete && acc.verified_artifacts == 0 {
        acc.fail_incomplete(
            "artifacts_present",
            "manifest records no verifiable artifact hashes",
        );
    }

    let status = if acc.tampered {
        BundleVerifyStatus::Tampered
    } else if acc.incomplete {
        BundleVerifyStatus::Incomplete
    } else {
        BundleVerifyStatus::Verified
    };

    Ok(BundleVerificationReport {
        status,
        manifest_path,
        bundle_dir,
        schema_version: manifest.schema_version,
        job_id: manifest.job_id,
        base_model: manifest.base_model,
        recipe: manifest.recipe,
        gate_decision: manifest.gate_decision,
        checks: acc.checks,
        errors: acc.errors,
    })
}
