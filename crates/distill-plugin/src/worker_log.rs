//! Per-job worker stderr logging (`<output_dir>/worker-<job_id>.log`) and bounded failure-tail extraction.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use distill_core::{JobId, JobProgress};
use serde::{Deserialize, Serialize};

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

/// Open `<output_dir>/worker-<job_id>.log` for appending (refusing final-component symlinks),
/// write a run banner, and return the file handle, path, and byte offset after the banner.
///
/// # Errors
///
/// Returns an I/O error if `output_dir` cannot be created, the log file is a symlink, or writing fails.
pub fn open_worker_log(output_dir: &Path, job_id: &JobId) -> std::io::Result<(File, PathBuf, u64)> {
    fs::create_dir_all(output_dir)?;
    let log_path = output_dir.join(format!("worker-{job_id}.log"));
    if let Ok(meta) = fs::symlink_metadata(&log_path)
        && meta.file_type().is_symlink()
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "refusing symlinked worker log",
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

/// Bounded log tail snapshot returned by `mesh-distill job logs` and IPC `job_logs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobLogsSnapshot {
    /// Target job identifier.
    pub job_id: String,
    /// Path to `<output_dir>/worker-<job_id>.log` if present as a regular file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_log_path: Option<PathBuf>,
    /// Last bounded lines of `worker-<job_id>.log`.
    pub worker_log_tail: Vec<String>,
    /// Path to `<output_dir>/export/eval-server-<job_id>.log` if present as a regular file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_server_log_path: Option<PathBuf>,
    /// Last bounded lines of `eval-server-<job_id>.log`.
    pub eval_server_log_tail: Vec<String>,
}

fn open_regular_log_readonly(path: &Path) -> Option<(File, u64)> {
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = opts.open(path).ok()?;
    let opened_meta = file.metadata().ok()?;
    if !opened_meta.file_type().is_file() {
        return None;
    }
    Some((file, opened_meta.len()))
}

fn read_regular_log_tail_lines(path: &Path, max_lines: usize) -> Option<Vec<String>> {
    let (mut file, len) = open_regular_log_readonly(path)?;
    let read_from = len.saturating_sub(MAX_TAIL_READ_BYTES);
    file.seek(SeekFrom::Start(read_from)).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_TAIL_READ_BYTES).read_to_end(&mut buf).ok()?;
    // If we seeked into the middle of a large log, discard the leading partial line/UTF-8 fragment.
    let slice = if read_from > 0 {
        buf.iter()
            .position(|&b| b == b'\n')
            .map_or(&buf[..], |nl| &buf[nl + 1..])
    } else {
        &buf[..]
    };
    let text = String::from_utf8_lossy(slice);
    let mut lines: Vec<String> = text
        .lines()
        .rev()
        .take(max_lines)
        .map(|line| {
            line.chars()
                .map(|c| if c.is_control() { ' ' } else { c })
                .take(512)
                .collect::<String>()
        })
        .collect();
    lines.reverse();
    Some(lines)
}

/// Read bounded trailing lines from `<output_dir>/worker-<job_id>.log` and
/// `<output_dir>/export/eval-server-<job_id>.log`.
///
/// Refuses symlinks at the final log file components and the `export` subdirectory; symlinked
/// parent directories of `output_dir` are followed.
#[must_use]
pub fn read_job_logs(output_dir: &Path, job_id: &JobId, max_lines: usize) -> JobLogsSnapshot {
    let clamped = max_lines.clamp(1, 500);
    let worker_path = output_dir.join(format!("worker-{job_id}.log"));
    let export_dir = output_dir.join("export");
    let export_dir_safe = fs::symlink_metadata(&export_dir)
        .is_ok_and(|m| m.file_type().is_dir() && !m.file_type().is_symlink());
    let eval_path = export_dir.join(format!("eval-server-{job_id}.log"));
    let (worker_log_path, worker_log_tail) =
        match read_regular_log_tail_lines(&worker_path, clamped) {
            Some(lines) => (Some(worker_path), lines),
            None => (None, Vec::new()),
        };
    let (eval_server_log_path, eval_server_log_tail) = if export_dir_safe {
        match read_regular_log_tail_lines(&eval_path, clamped) {
            Some(lines) => (Some(eval_path), lines),
            None => (None, Vec::new()),
        }
    } else {
        (None, Vec::new())
    };
    JobLogsSnapshot {
        job_id: job_id.to_string(),
        worker_log_path,
        worker_log_tail,
        eval_server_log_path,
        eval_server_log_tail,
    }
}

/// Read the last meaningful non-empty line written to `log_path` after `start_offset`.
#[must_use]
pub fn read_worker_error_tail(log_path: &Path, start_offset: u64) -> Option<String> {
    let (mut file, len) = open_regular_log_readonly(log_path)?;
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

    #[test]
    fn read_job_logs_returns_bounded_worker_and_eval_tails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let id = JobId::try_new("job-tail-test").expect("job id");
        let (mut f, _, _) = open_worker_log(dir.path(), &id).expect("open log");
        writeln!(f, "line-1").expect("w1");
        writeln!(f, "line-2").expect("w2");
        writeln!(f, "line-3").expect("w3");
        f.flush().expect("flush");
        let export_dir = dir.path().join("export");
        fs::create_dir_all(&export_dir).expect("mkdir export");
        fs::write(
            export_dir.join(format!("eval-server-{id}.log")),
            "boot\nready\n",
        )
        .expect("write eval log");

        let snap = read_job_logs(dir.path(), &id, 2);
        assert!(snap.worker_log_path.is_some());
        assert_eq!(snap.worker_log_tail, vec!["line-2", "line-3"]);
        assert!(snap.eval_server_log_path.is_some());
        assert_eq!(snap.eval_server_log_tail, vec!["boot", "ready"]);

        // A distinct job sharing the same output_dir must not see the first job's worker log.
        let other = JobId::try_new("job-tail-other").expect("other job id");
        let other_snap = read_job_logs(dir.path(), &other, 10);
        assert!(other_snap.worker_log_path.is_none());
        assert_eq!(other_snap.worker_log_tail, Vec::<String>::new());
    }
}
