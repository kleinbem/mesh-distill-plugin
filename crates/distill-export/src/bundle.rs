//! Pure-Rust immutable `#1923` `bundle-manifest.json` assembler recording model, tokenizer,
//! dataset, hyperparameter, trainer-version, runtime telemetry, adapter, GGUF, and gate identity.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use distill_core::{
    BundleManifest, BundleRunTelemetry, JobId, JobSpec, hash_directory, sha256_bytes, sha256_reader,
};
use serde::Deserialize;
use serde_json::json;
use uuid::Uuid;

use crate::gguf::{ExportError, open_regular_readonly_nofollow};

const MAX_BUNDLE_AUX_JSON_BYTES: u64 = 1024 * 1024;

/// Canonical tokenizer filenames hashed in deterministic sorted order for `tokenizer_sha256`.
pub(crate) const TOKENIZER_FILES: &[&str] = &[
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
];

#[derive(Debug, Default, Deserialize)]
struct WorkerMetricsFile {
    #[serde(default)]
    trainer_versions: BTreeMap<String, String>,
    #[serde(default)]
    elapsed_secs: Option<f64>,
    #[serde(default)]
    peak_mem_mib: Option<u64>,
    #[serde(default)]
    tokens_per_sec: Option<f64>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    max_seq_len: Option<u32>,
    #[serde(default)]
    train_sft_sha256: Option<String>,
    #[serde(default)]
    val_sft_sha256: Option<String>,
    #[serde(default)]
    train_dpo_sha256: Option<String>,
}

/// Inputs supplied by Rust orchestration when assembling `<output_dir>/bundle-manifest.json`.
#[derive(Debug, Clone)]
pub struct BundleAssemblyInput<'a> {
    /// Owning job identifier.
    pub job_id: &'a JobId,
    /// Persisted job specification.
    pub spec: &'a JobSpec,
    /// Selected trained adapter directory (`sft/adapter` or `dpo/adapter`).
    pub adapter_dir: &'a Path,
    /// Optional exported quantized GGUF path.
    pub quant_gguf_path: Option<&'a Path>,
    /// Optional precomputed SHA-256 of `quant_gguf_path`.
    pub quant_gguf_sha256: Option<&'a str>,
    /// Optional `#2575` Go/No-Go decision (`"GO"` or `"NO-GO"`).
    pub gate_decision: Option<&'a str>,
    /// Whether this artifact is currently promoted into the active slot.
    pub promoted_slot_active: Option<bool>,
    /// Wall-clock seconds measured by the Rust supervisor.
    pub supervisor_elapsed_secs: Option<f64>,
    /// Peak GPU/SoC temperature sampled by the Rust supervisor (degrees Celsius).
    pub peak_temp_celsius: Option<u32>,
    /// Peak Jetson INA3221 power sampled by the Rust supervisor (milliwatts).
    pub peak_power_mw: Option<u64>,
}

fn sha256_regular_file(path: &Path) -> Option<String> {
    let (mut file, _) = open_regular_readonly_nofollow(path).ok()?;
    sha256_reader(&mut file).ok()
}

fn read_bounded_json_string(path: &Path, limit: u64) -> Option<String> {
    let (file, _) = open_regular_readonly_nofollow(path).ok()?;
    let mut raw = String::new();
    let mut limited = file.take(limit.saturating_add(1));
    limited.read_to_string(&mut raw).ok()?;
    if raw.len() as u64 > limit {
        return None;
    }
    Some(raw)
}

/// Compute a deterministic composite SHA-256 over canonical tokenizer files in `dir`.
#[must_use]
pub fn compute_tokenizer_sha256(dir: &Path) -> Option<String> {
    if !fs::symlink_metadata(dir).is_ok_and(|m| m.file_type().is_dir()) {
        return None;
    }
    let mut parts = Vec::new();
    for name in TOKENIZER_FILES {
        let p = dir.join(name);
        if let Some(digest) = sha256_regular_file(&p) {
            parts.push(format!("{name}:{digest}\n"));
        }
    }
    if parts.is_empty() {
        return None;
    }
    let combined = parts.concat();
    Some(sha256_bytes(combined.as_bytes()))
}

fn read_worker_metrics(output_dir: &Path) -> WorkerMetricsFile {
    let path = output_dir.join("worker-metrics.json");
    read_bounded_json_string(&path, MAX_BUNDLE_AUX_JSON_BYTES)
        .and_then(|raw| serde_json::from_str::<WorkerMetricsFile>(&raw).ok())
        .unwrap_or_default()
}

fn write_json_atomic(dir: &Path, dest: &Path, payload: &[u8]) -> Result<(), ExportError> {
    let tmp = dir.join(format!(".bundle-manifest.{}.tmp", Uuid::new_v4()));
    let write_res = || -> Result<(), std::io::Error> {
        let mut f = File::create(&tmp)?;
        f.write_all(payload)?;
        f.sync_all()?;
        Ok(())
    };
    if let Err(source) = write_res() {
        let _ = fs::remove_file(&tmp);
        return Err(ExportError::Io {
            path: tmp.display().to_string(),
            source,
        });
    }
    fs::rename(&tmp, dest).map_err(|source| {
        let _ = fs::remove_file(&tmp);
        ExportError::Io {
            path: dest.display().to_string(),
            source,
        }
    })?;
    #[cfg(unix)]
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(())
}

fn read_existing_bundle_manifest(dest: &Path, job_id: &JobId) -> Option<BundleManifest> {
    let raw = read_bounded_json_string(dest, MAX_BUNDLE_AUX_JSON_BYTES)?;
    let existing: BundleManifest = serde_json::from_str(&raw).ok()?;
    (existing.job_id.as_deref() == Some(job_id.as_str())).then_some(existing)
}

fn max_opt_f64(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn max_opt_u64(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn max_opt_u32(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn build_run_telemetry(
    worker_metrics: &WorkerMetricsFile,
    input: &BundleAssemblyInput<'_>,
    existing: Option<&BundleRunTelemetry>,
) -> Option<BundleRunTelemetry> {
    let worker_elapsed = worker_metrics
        .elapsed_secs
        .filter(|v| v.is_finite() && *v >= 0.0);
    let sup_elapsed = input
        .supervisor_elapsed_secs
        .filter(|v| v.is_finite() && *v >= 0.0);
    let prev_elapsed = existing.and_then(|e| e.elapsed_secs);
    // Prefer cumulative supervisor wall-time when it exceeds a single worker attempt's timer.
    let elapsed_secs = max_opt_f64(max_opt_f64(sup_elapsed, worker_elapsed), prev_elapsed);
    let peak_mem_mib = max_opt_u64(
        worker_metrics.peak_mem_mib,
        existing.and_then(|e| e.peak_mem_mib),
    );
    let tokens_per_sec = worker_metrics
        .tokens_per_sec
        .filter(|v| v.is_finite() && *v >= 0.0)
        .or_else(|| existing.and_then(|e| e.tokens_per_sec));
    let peak_temp_celsius = max_opt_u32(
        input.peak_temp_celsius,
        existing.and_then(|e| e.peak_temp_celsius),
    );
    let peak_power_mw = max_opt_u64(input.peak_power_mw, existing.and_then(|e| e.peak_power_mw));
    if elapsed_secs.is_none()
        && peak_mem_mib.is_none()
        && tokens_per_sec.is_none()
        && peak_temp_celsius.is_none()
        && peak_power_mw.is_none()
    {
        return None;
    }
    Some(BundleRunTelemetry {
        elapsed_secs,
        peak_mem_mib,
        tokens_per_sec,
        peak_temp_celsius,
        peak_power_mw,
    })
}

fn resolve_quant_gguf_metadata(
    input: &BundleAssemblyInput<'_>,
    existing: Option<&BundleManifest>,
) -> (String, Option<String>, Option<u64>) {
    if let Some(gguf) = input.quant_gguf_path {
        let fname = gguf.file_name().map_or_else(
            || gguf.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        let opened = open_regular_readonly_nofollow(gguf).ok();
        let bytes = opened.as_ref().map(|(_, m)| m.len());
        let digest = input
            .quant_gguf_sha256
            .map(str::to_string)
            .or_else(|| opened.and_then(|(mut f, _)| sha256_reader(&mut f).ok()));
        (fname, digest, bytes)
    } else if let Some(prev) = existing {
        (
            prev.quant_gguf_filename.clone(),
            prev.quant_gguf_sha256.clone(),
            prev.quant_gguf_bytes,
        )
    } else {
        (String::new(), None, None)
    }
}

fn hash_dir_or_previous(
    dir: &Path,
    previous: Option<&BTreeMap<String, String>>,
) -> Result<BTreeMap<String, String>, ExportError> {
    match fs::symlink_metadata(dir) {
        Ok(meta) if meta.file_type().is_dir() => {
            hash_directory(dir).map_err(|source| ExportError::Io {
                path: dir.display().to_string(),
                source,
            })
        }
        Ok(_) => Err(ExportError::Io {
            path: dir.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing non-directory or symlinked artifact directory",
            ),
        }),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Ok(previous.cloned().unwrap_or_default())
        }
        Err(source) => Err(ExportError::Io {
            path: dir.display().to_string(),
            source,
        }),
    }
}

fn build_hyperparameters_json(spec: &JobSpec, effective_max_seq_len: u32) -> serde_json::Value {
    json!({
        "max_seq_len": effective_max_seq_len,
        "lora_r": spec.lora_r,
        "lora_alpha": spec.lora_alpha,
        "learning_rate": spec.learning_rate,
        "sft_epochs": spec.sft_epochs,
        "dpo_beta": spec.dpo_beta,
        "dpo_learning_rate": spec.dpo_learning_rate,
        "dpo_epochs": spec.dpo_epochs,
        "checkpoint_interval_steps": spec.checkpoint_interval_steps,
        "max_wall_secs": spec.max_wall_secs,
    })
}

fn non_empty_digest(opt: Option<&str>) -> Option<String> {
    opt.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn resolve_effective_max_seq_len(
    worker_metrics: &WorkerMetricsFile,
    existing: Option<&BundleManifest>,
    spec: &JobSpec,
) -> u32 {
    worker_metrics
        .max_seq_len
        .or_else(|| {
            existing
                .and_then(|m| m.hyperparameters.as_ref())
                .and_then(|h| h.get("max_seq_len"))
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
        })
        .unwrap_or(spec.max_seq_len)
}

fn normalized_rel_dir(base: &Path, child: &Path) -> Option<String> {
    let rel = child.strip_prefix(base).ok()?;
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            std::path::Component::Normal(seg) => {
                let s = seg.to_str()?;
                if s.contains('/') || s.contains('\\') || s.contains('\0') {
                    return None;
                }
                parts.push(s);
            }
            _ => return None,
        }
    }
    (!parts.is_empty()).then(|| parts.join("/"))
}

/// Assemble and atomically write `<output_dir>/bundle-manifest.json` (`#1923`).
///
/// # Errors
///
/// Returns [`ExportError`] if hashing output artifacts or atomically writing the manifest fails.
pub fn assemble_and_write_bundle_manifest(
    input: &BundleAssemblyInput<'_>,
) -> Result<BundleManifest, ExportError> {
    let out_dir = &input.spec.output_dir;
    fs::create_dir_all(out_dir).map_err(|source| ExportError::Io {
        path: out_dir.display().to_string(),
        source,
    })?;
    let dest: PathBuf = out_dir.join("bundle-manifest.json");
    let existing = read_existing_bundle_manifest(&dest, input.job_id);
    let worker_metrics = read_worker_metrics(out_dir);
    let fused_dir = out_dir.join("export").join("fused-safetensors");
    let tokenizer_sha256 = compute_tokenizer_sha256(&fused_dir)
        .or_else(|| compute_tokenizer_sha256(input.adapter_dir))
        .or_else(|| existing.as_ref().and_then(|m| m.tokenizer_sha256.clone()));
    let train_sft_sha256 = non_empty_digest(worker_metrics.train_sft_sha256.as_deref())
        .or_else(|| existing.as_ref().and_then(|m| m.train_sft_sha256.clone()))
        .or_else(|| sha256_regular_file(&input.spec.train_sft_path));
    let val_sft_sha256 = non_empty_digest(worker_metrics.val_sft_sha256.as_deref())
        .or_else(|| existing.as_ref().and_then(|m| m.val_sft_sha256.clone()))
        .or_else(|| {
            input
                .spec
                .val_sft_path
                .as_deref()
                .and_then(sha256_regular_file)
        });
    let train_dpo_sha256 = non_empty_digest(worker_metrics.train_dpo_sha256.as_deref())
        .or_else(|| existing.as_ref().and_then(|m| m.train_dpo_sha256.clone()))
        .or_else(|| {
            input
                .spec
                .train_dpo_path
                .as_deref()
                .and_then(sha256_regular_file)
        });
    let adapter_hashes = hash_dir_or_previous(
        input.adapter_dir,
        existing.as_ref().map(|m| &m.adapter_hashes),
    )?;
    let fused_safetensors_hashes = hash_dir_or_previous(
        &fused_dir,
        existing.as_ref().map(|m| &m.fused_safetensors_hashes),
    )?;
    let run_telemetry = build_run_telemetry(
        &worker_metrics,
        input,
        existing.as_ref().and_then(|m| m.run_telemetry.as_ref()),
    );
    let (quant_gguf_filename, quant_gguf_sha256, quant_gguf_bytes) =
        resolve_quant_gguf_metadata(input, existing.as_ref());
    let effective_max_seq_len =
        resolve_effective_max_seq_len(&worker_metrics, existing.as_ref(), input.spec);
    let trainer_versions = if worker_metrics.trainer_versions.is_empty() {
        existing
            .as_ref()
            .map_or_default(|m| m.trainer_versions.clone())
    } else {
        worker_metrics.trainer_versions
    };
    let seed = worker_metrics
        .seed
        .or_else(|| existing.as_ref().and_then(|m| m.seed))
        .or(Some(42));

    let adapter_rel_dir = normalized_rel_dir(out_dir, input.adapter_dir)
        .or_else(|| existing.as_ref().and_then(|m| m.adapter_rel_dir.clone()));

    let manifest = BundleManifest {
        schema_version: 2,
        job_id: Some(input.job_id.to_string()),
        recipe: Some(input.spec.effective_recipe().to_string()),
        base_model: input.spec.base_model.clone(),
        model_revision: input.spec.base_model_revision.clone(),
        tokenizer_sha256,
        train_sft_sha256,
        val_sft_sha256,
        train_dpo_sha256,
        seed,
        hyperparameters: Some(build_hyperparameters_json(
            input.spec,
            effective_max_seq_len,
        )),
        trainer_versions,
        run_telemetry,
        quant_type: input.spec.quant_type.clone(),
        quant_gguf_filename,
        quant_gguf_sha256,
        quant_gguf_bytes,
        adapter_rel_dir,
        adapter_hashes,
        fused_safetensors_hashes,
        gate_decision: input
            .gate_decision
            .map(str::to_string)
            .or_else(|| existing.as_ref().and_then(|m| m.gate_decision.clone())),
        promoted_slot_active: input
            .promoted_slot_active
            .or_else(|| existing.as_ref().and_then(|m| m.promoted_slot_active)),
        license: input.spec.license.clone(),
    };

    let mut payload = serde_json::to_vec_pretty(&manifest)?;
    payload.push(b'\n');
    write_json_atomic(out_dir, &dest, &payload)?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_bundle_manifest_with_tokenizer_data_and_telemetry_hashes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sft = dir.path().join("train_sft.jsonl");
        let val = dir.path().join("val_sft.jsonl");
        let out_dir = dir.path().join("job-out");
        let adapter_dir = out_dir.join("sft").join("adapter");
        let fused_dir = out_dir.join("export").join("fused-safetensors");
        fs::create_dir_all(&adapter_dir).expect("mkdir adapter");
        fs::create_dir_all(&fused_dir).expect("mkdir fused");
        fs::write(&sft, "{\"messages\":[]}\n").expect("write sft");
        fs::write(&val, "{\"messages\":[]}\n").expect("write val");
        fs::write(adapter_dir.join("adapter_model.safetensors"), b"adapter").expect("write ad");
        fs::write(fused_dir.join("tokenizer_config.json"), b"{\"bos\":1}").expect("write tok");
        fs::write(fused_dir.join("model.safetensors"), b"weights").expect("write weights");
        fs::write(
            out_dir.join("worker-metrics.json"),
            r#"{"trainer_versions":{"torch":"2.6.0","peft":"0.15.0"},"elapsed_secs":12.5,"peak_mem_mib":4096,"tokens_per_sec":420.5,"seed":42}"#,
        )
        .expect("write metrics");

        let mut spec = JobSpec::new("Qwen/Qwen3-4B".to_string(), sft, out_dir.clone());
        spec.val_sft_path = Some(val);
        spec.base_model_revision = Some("abc123def".to_string());
        spec.license = Some("Apache-2.0".to_string());
        let id = JobId::try_new("job-bundle-test").expect("job id");

        let bundle = assemble_and_write_bundle_manifest(&BundleAssemblyInput {
            job_id: &id,
            spec: &spec,
            adapter_dir: &adapter_dir,
            quant_gguf_path: None,
            quant_gguf_sha256: None,
            gate_decision: Some("GO"),
            promoted_slot_active: Some(true),
            supervisor_elapsed_secs: Some(13.0),
            peak_temp_celsius: Some(61),
            peak_power_mw: Some(11_400),
        })
        .expect("assemble bundle");

        assert_eq!(bundle.schema_version, 2);
        assert_eq!(bundle.recipe.as_deref(), Some("sft-lora"));
        assert!(bundle.tokenizer_sha256.is_some());
        assert!(bundle.train_sft_sha256.is_some());
        assert!(bundle.val_sft_sha256.is_some());
        assert_eq!(
            bundle.trainer_versions.get("torch").map(String::as_str),
            Some("2.6.0")
        );
        let tel = bundle.run_telemetry.expect("telemetry");
        assert_eq!(tel.peak_temp_celsius, Some(61));
        assert_eq!(tel.peak_power_mw, Some(11_400));
        assert_eq!(tel.peak_mem_mib, Some(4096));
        assert_eq!(bundle.license.as_deref(), Some("Apache-2.0"));
        assert!(out_dir.join("bundle-manifest.json").is_file());

        // Subsequent promotion update with None telemetry preserves supervisor-sampled peak temp/power.
        let updated = assemble_and_write_bundle_manifest(&BundleAssemblyInput {
            job_id: &id,
            spec: &spec,
            adapter_dir: &adapter_dir,
            quant_gguf_path: None,
            quant_gguf_sha256: None,
            gate_decision: Some("GO"),
            promoted_slot_active: Some(true),
            supervisor_elapsed_secs: None,
            peak_temp_celsius: None,
            peak_power_mw: None,
        })
        .expect("update bundle");
        let updated_tel = updated.run_telemetry.expect("preserved telemetry");
        assert_eq!(updated_tel.peak_temp_celsius, Some(61));
        assert_eq!(updated_tel.peak_power_mw, Some(11_400));
    }
}
