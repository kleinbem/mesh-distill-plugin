//! Per-job live thermal/power telemetry sampling and durable cross-attempt accumulation.

use std::path::Path;

use distill_core::JobId;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct PersistedRunTelemetry {
    pub(super) job_id: String,
    pub(super) elapsed_secs: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) peak_temp_celsius: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) peak_power_mw: Option<u64>,
}

pub(super) fn load_cumulative_telemetry(
    output_dir: &Path,
    job_id: &JobId,
) -> Option<PersistedRunTelemetry> {
    let path = output_dir.join(".run-telemetry.json");
    if !std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file()) {
        return None;
    }
    let raw = std::fs::read_to_string(&path).ok()?;
    let parsed: PersistedRunTelemetry = serde_json::from_str(&raw).ok()?;
    (parsed.job_id == job_id.as_str()).then_some(parsed)
}

pub(super) fn merge_and_save_cumulative_telemetry(
    output_dir: &Path,
    job_id: &JobId,
    claim_elapsed_secs: f64,
    claim_peak_temp: Option<u32>,
    claim_peak_power: Option<u64>,
) -> PersistedRunTelemetry {
    let prev = load_cumulative_telemetry(output_dir, job_id).unwrap_or(PersistedRunTelemetry {
        job_id: job_id.to_string(),
        elapsed_secs: 0.0,
        peak_temp_celsius: None,
        peak_power_mw: None,
    });
    let safe_elapsed = if claim_elapsed_secs.is_finite() && claim_elapsed_secs >= 0.0 {
        claim_elapsed_secs
    } else {
        0.0
    };
    let merged = PersistedRunTelemetry {
        job_id: job_id.to_string(),
        elapsed_secs: prev.elapsed_secs + safe_elapsed,
        peak_temp_celsius: match (prev.peak_temp_celsius, claim_peak_temp) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        },
        peak_power_mw: match (prev.peak_power_mw, claim_peak_power) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        },
    };
    if std::fs::create_dir_all(output_dir).is_ok()
        && let Ok(bytes) = serde_json::to_vec_pretty(&merged)
    {
        let tmp = output_dir.join(format!(".run-telemetry.{}.tmp", uuid::Uuid::new_v4()));
        let mut opts = std::fs::OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        if let Ok(mut f) = opts.open(&tmp) {
            use std::io::Write;
            if f.write_all(&bytes).is_ok() && f.sync_all().is_ok() {
                let _ = std::fs::rename(&tmp, output_dir.join(".run-telemetry.json"));
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }
    merged
}

pub(super) fn has_resumable_checkpoint(output_dir: &Path) -> bool {
    let sft_dir = output_dir.join("sft");
    let sft_adapter = sft_dir.join("adapter");
    if std::fs::symlink_metadata(sft_adapter.join("worker_stage.json"))
        .is_ok_and(|m| m.file_type().is_file())
        || std::fs::symlink_metadata(sft_adapter.join("adapters.safetensors"))
            .is_ok_and(|m| m.file_type().is_file())
    {
        return true;
    }
    if let Ok(entries) = std::fs::read_dir(&sft_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if name.to_string_lossy().starts_with("checkpoint-")
                && std::fs::symlink_metadata(entry.path().join("trainer_state.json"))
                    .is_ok_and(|m| m.file_type().is_file())
            {
                return true;
            }
        }
    }
    false
}

#[derive(Debug, Clone)]
pub(super) struct LiveRunTelemetry {
    pub(super) started_at: std::time::Instant,
    pub(super) peak_temp_celsius: Option<u32>,
    pub(super) peak_power_mw: Option<u64>,
}

impl LiveRunTelemetry {
    pub(super) fn new() -> Self {
        Self {
            started_at: std::time::Instant::now(),
            peak_temp_celsius: None,
            peak_power_mw: None,
        }
    }

    pub(super) fn record_sample(&mut self, temp_c: Option<u32>, power_mw: Option<u64>) {
        if let Some(c) = temp_c {
            self.peak_temp_celsius = Some(self.peak_temp_celsius.map_or(c, |p| p.max(c)));
        }
        if let Some(mw) = power_mw {
            self.peak_power_mw = Some(self.peak_power_mw.map_or(mw, |p| p.max(mw)));
        }
    }

    pub(super) fn snapshot(&self) -> (f64, Option<u32>, Option<u64>) {
        (
            self.started_at.elapsed().as_secs_f64(),
            self.peak_temp_celsius,
            self.peak_power_mw,
        )
    }
}
