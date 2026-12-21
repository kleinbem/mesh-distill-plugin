//! Per-job worker stderr logging (`<output_dir>/worker.log`) and bounded failure-tail extraction.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use distill_core::{JobId, JobProgress};
use serde::Deserialize;

const MAX_TAIL_READ_BYTES: u64 = 64 * 1024;
const MAX_DETAIL_CHARS: usize = 240;
const MAX_STAGE_CHARS: usize = 32;
const MAX_PROGRESS_MSG_CHARS: usize = 200;

/// Line prefix emitted by Python workers on stdout for structured live progress reporting.
pub const WORKER_PROGRESS_PREFIX: &str = "MESH_DISTILL_PROGRESS:";

#[derive(Debug, Deserialize)]
struct RawWorkerProgress {
    stage: String,
    #[serde(default)]
    completed: Option<u64>,
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    loss: Option<f64>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    updated_at_unix_secs: Option<u64>,
}

fn sanitize_bounded(raw: &str, max_chars: usize) -> Option<String> {
    let cleaned: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(max_chars)
        .collect();
    let trimmed = cleaned.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Parse a structured `MESH_DISTILL_PROGRESS:{...}` line emitted by a worker subprocess.
#[must_use]
pub fn parse_worker_progress_line(line: &str) -> Option<JobProgress> {
    let payload = line.trim().strip_prefix(WORKER_PROGRESS_PREFIX)?.trim();
    let raw: RawWorkerProgress = serde_json::from_str(payload).ok()?;
    let stage = sanitize_bounded(&raw.stage, MAX_STAGE_CHARS)?;
    let loss = raw.loss.filter(|v| v.is_finite());
    let message = raw
        .message
        .as_deref()
        .and_then(|m| sanitize_bounded(m, MAX_PROGRESS_MSG_CHARS));
    let updated_at_unix_secs = raw
        .updated_at_unix_secs
        .filter(|&ts| ts > 0)
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs())
        });
    Some(JobProgress {
        stage,
        completed: raw.completed,
        total: raw.total,
        loss,
        message,
        updated_at_unix_secs,
    })
}

/// Open `<output_dir>/worker.log` for appending (refusing symlinks), write a run banner,
/// and return the file handle, path, and byte offset after the banner.
///
/// # Errors
///
/// Returns an I/O error if `output_dir` cannot be created, `worker.log` is a symlink, or writing fails.
pub fn open_worker_log(output_dir: &Path, job_id: &JobId) -> std::io::Result<(File, PathBuf, u64)> {
    fs::create_dir_all(output_dir)?;
    let log_path = output_dir.join("worker.log");
    if let Ok(meta) = fs::symlink_metadata(&log_path)
        && meta.file_type().is_symlink()
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "refusing symlinked worker.log",
        ));
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = opts.open(&log_path)?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    writeln!(file, "=== job {job_id} worker run (unix={now}) ===")?;
    file.flush()?;
    let start_offset = file.metadata()?.len();
    Ok((file, log_path, start_offset))
}

/// Read the last meaningful non-empty line written to `log_path` after `start_offset`.
#[must_use]
pub fn read_worker_error_tail(log_path: &Path, start_offset: u64) -> Option<String> {
    let mut file = File::open(log_path).ok()?;
    let len = file.metadata().ok()?.len();
    if len <= start_offset {
        return None;
    }
    let read_from = len.saturating_sub(MAX_TAIL_READ_BYTES).max(start_offset);
    file.seek(SeekFrom::Start(read_from)).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_TAIL_READ_BYTES).read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf);
    let last_line = text
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    let sanitized: String = last_line
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(MAX_DETAIL_CHARS)
        .collect();
    let trimmed = sanitized.trim().to_string();
    (!trimmed.is_empty()).then_some(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_log_appends_and_extracts_bounded_last_error_line() {
        let dir = tempfile::tempdir().expect("tempdir");
        let id = JobId::try_new("job-log-test").expect("job id");
        let (mut file, path, offset) = open_worker_log(dir.path(), &id).expect("open log");
        writeln!(file, "Traceback (most recent call last):").expect("write");
        writeln!(
            file,
            "missing Python dependency 'bitsandbytes'; run 'mesh-distill setup-worker'"
        )
        .expect("write");
        file.flush().expect("flush");

        let tail = read_worker_error_tail(&path, offset).expect("error tail");
        assert_eq!(
            tail,
            "missing Python dependency 'bitsandbytes'; run 'mesh-distill setup-worker'"
        );
    }

    #[test]
    fn parse_worker_progress_line_validates_and_sanitizes_payload() {
        assert!(parse_worker_progress_line("regular stdout line").is_none());
        assert!(parse_worker_progress_line("MESH_DISTILL_PROGRESS:{bad json").is_none());
        assert!(parse_worker_progress_line(r#"MESH_DISTILL_PROGRESS:{"stage":"   "}"#).is_none());

        let parsed = parse_worker_progress_line(
            r#"MESH_DISTILL_PROGRESS:{"stage":"sft","completed":15,"total":60,"loss":0.42,"message":"step 15/60"}"#,
        )
        .expect("valid progress line");
        assert_eq!(parsed.stage, "sft");
        assert_eq!(parsed.completed, Some(15));
        assert_eq!(parsed.total, Some(60));
        assert_eq!(parsed.loss, Some(0.42));
        assert_eq!(parsed.message.as_deref(), Some("step 15/60"));
        assert!(parsed.updated_at_unix_secs > 0);
    }
}
