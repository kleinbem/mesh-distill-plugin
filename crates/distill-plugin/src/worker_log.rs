//! Per-job worker stderr logging (`<output_dir>/worker.log`) and bounded failure-tail extraction.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use distill_core::JobId;

const MAX_TAIL_READ_BYTES: u64 = 64 * 1024;
const MAX_DETAIL_CHARS: usize = 240;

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
    let _ = writeln!(file, "=== job {job_id} worker run (unix={now}) ===");
    let _ = file.flush();
    let start_offset = file.metadata().map_or(0, |m| m.len());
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
}
