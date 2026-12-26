//! OS-level worker script path resolution, PID start-marker fingerprinting, and process-group reaping.

use std::path::{Path, PathBuf};
#[cfg(not(target_os = "linux"))]
use std::process::Stdio;
use std::time::{Duration, Instant};

use tokio::process::Child;
#[cfg(windows)]
use tokio::process::Command;

const REAP_TIMEOUT: Duration = Duration::from_secs(3);

/// Resolve a configured worker script path, preferring the packaged archive layout adjacent to the
/// running `mesh-distill` executable when `configured` is relative and present there.
#[must_use]
pub fn resolve_worker_script_path(configured: &Path) -> PathBuf {
    let exe = std::env::current_exe().ok();
    resolve_worker_script_path_from(configured, exe.as_deref().and_then(Path::parent))
}

/// Resolve a configured worker script path relative to an explicit executable directory first,
/// falling back to the current working directory.
#[must_use]
pub fn resolve_worker_script_path_from(configured: &Path, exe_dir: Option<&Path>) -> PathBuf {
    if configured.is_absolute() {
        return configured.to_path_buf();
    }
    if let Some(dir) = exe_dir {
        let beside_exe = dir.join(configured);
        if beside_exe.is_file() {
            return beside_exe;
        }
    }
    if configured.is_file()
        && let Ok(abs) = std::path::absolute(configured)
    {
        return abs;
    }
    configured.to_path_buf()
}

/// Confirmed outcome of cross-process worker-group termination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminationOutcome {
    /// Verified worker process group was signalled and exited.
    Terminated,
    /// Original worker had already exited (or its PID was recycled to an unrelated process).
    AlreadyExited,
}

/// Probe an OS-specific process-start fingerprint for `pid` to prevent PID-reuse mis-targeting.
#[must_use]
pub fn probe_worker_start_marker(pid: u32) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let (_, after_comm) = raw.rsplit_once(") ")?;
        // Field 22 of `/proc/[pid]/stat` (`starttime`) is index 19 after `(comm) `.
        after_comm
            .split_whitespace()
            .nth(19)
            .map(str::to_string)
            .filter(|s| !s.is_empty())
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let out = std::process::Command::new("ps")
            .args(["-o", "lstart=", "-p", &pid.to_string()])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        (!s.is_empty()).then_some(s)
    }
    #[cfg(windows)]
    {
        windows_process_creation_time(pid).map(|t| t.to_string())
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        let _ = pid;
        None
    }
}

#[cfg(windows)]
fn windows_process_creation_time(pid: u32) -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> usize;
        fn GetExitCodeProcess(process: usize, exit_code: *mut u32) -> i32;
        fn GetProcessTimes(
            process: usize,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn CloseHandle(object: usize) -> i32;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    // SAFETY: `OpenProcess` with `PROCESS_QUERY_LIMITED_INFORMATION` reads kernel metadata only.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle == 0 {
        return None;
    }
    let mut exit_code = 0_u32;
    // SAFETY: `handle` is valid and `exit_code` is a valid stack local.
    let exit_ok = unsafe { GetExitCodeProcess(handle, &raw mut exit_code) };
    let mut creation = FileTime::default();
    let mut exit = FileTime::default();
    let mut kernel = FileTime::default();
    let mut user = FileTime::default();
    let ok = if exit_ok != 0 && exit_code == STILL_ACTIVE {
        // SAFETY: `handle` is a valid process handle and all four `FileTime` pointers are valid stack locals.
        unsafe {
            GetProcessTimes(
                handle,
                &raw mut creation,
                &raw mut exit,
                &raw mut kernel,
                &raw mut user,
            )
        }
    } else {
        0
    };
    // SAFETY: `handle` was returned by `OpenProcess` above and is closed once here.
    unsafe {
        let _ = CloseHandle(handle);
    }
    if ok == 0 {
        return None;
    }
    Some((u64::from(creation.high) << 32) | u64::from(creation.low))
}

/// Check whether a recorded `(worker_pgid, worker_start_marker)` still corresponds to a live worker.
#[must_use]
pub fn is_recorded_worker_live(pgid_or_pid: Option<u32>, expected_marker: Option<&str>) -> bool {
    let Some(pid) = pgid_or_pid else {
        return false;
    };
    match (probe_worker_start_marker(pid), expected_marker) {
        (Some(actual), Some(expected)) => actual == expected,
        (Some(_), None) => true,
        (None, _) => {
            #[cfg(unix)]
            if let Ok(pgid) = i32::try_from(pid)
                && pgid > 1
            {
                // SAFETY: signal 0 checks whether any descendant remains in process group `pgid`.
                // POSIX reserves `pgid` against PID reuse until the entire group exits.
                return unsafe { libc::kill(-pgid, 0) == 0 };
            }
            false
        }
    }
}

/// Verify and terminate an external worker process group recorded on disk (CLI `job cancel`).
///
/// # Errors
///
/// Returns [`std::io::Error`] if signalling fails (e.g. `EPERM`) or the group remains alive past
/// the reap timeout so callers preserve `worker_pgid` for retry rather than falsely reporting cancellation.
pub fn terminate_recorded_worker_group(
    pgid_or_pid: u32,
    expected_marker: Option<&str>,
) -> std::io::Result<TerminationOutcome> {
    if !is_recorded_worker_live(Some(pgid_or_pid), expected_marker) {
        return Ok(TerminationOutcome::AlreadyExited);
    }
    #[cfg(unix)]
    {
        let Ok(pgid) = i32::try_from(pgid_or_pid) else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("invalid worker process group ID {pgid_or_pid}"),
            ));
        };
        if pgid <= 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("refusing to signal reserved PGID {pgid}"),
            ));
        }
        // SAFETY: `pgid` was verified against `expected_marker` and spawned with `process_group(0)`.
        let rc = unsafe { libc::kill(-pgid, libc::SIGKILL) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ESRCH) {
                return Ok(TerminationOutcome::AlreadyExited);
            }
            return Err(err);
        }
        let deadline = Instant::now() + REAP_TIMEOUT;
        while Instant::now() < deadline {
            // SAFETY: signal 0 probes whether any member of process group `pgid` still exists.
            let alive = unsafe { libc::kill(-pgid, 0) == 0 };
            if !alive {
                return Ok(TerminationOutcome::Terminated);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            format!("worker process group {pgid} did not exit within {REAP_TIMEOUT:?}"),
        ))
    }
    #[cfg(windows)]
    {
        let status = std::process::Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pgid_or_pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()?;
        if status.success() || !is_recorded_worker_live(Some(pgid_or_pid), expected_marker) {
            return Ok(TerminationOutcome::Terminated);
        }
        Err(std::io::Error::other(format!(
            "taskkill exited with {status} for worker PID {pgid_or_pid}"
        )))
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        Ok(TerminationOutcome::AlreadyExited)
    }
}

#[cfg(unix)]
async fn wait_for_process_group_exit(pgid: i32, deadline: Instant) -> bool {
    loop {
        // SAFETY: signal 0 probes whether any member remains in process group `pgid`.
        let rc = unsafe { libc::kill(-pgid, 0) };
        if rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            return true;
        }
        // On macOS/BSD, `kill(-pgid, 0)` can transiently return `EPERM` while a SIGKILLed
        // descendant reparented to PID 1 is finishing teardown; retry until `deadline`.
        if Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Gracefully terminate (`SIGTERM` on Unix) then force-kill a worker process group, returning
/// `true` only when both the direct child and all process-group descendants are confirmed exited.
pub(crate) async fn reap_process_group_graceful(
    pid: Option<u32>,
    child: Child,
    grace: Duration,
) -> bool {
    #[cfg(unix)]
    let mut child = child;
    #[cfg(unix)]
    if let Some(raw_pid) = pid
        && let Ok(pgid) = i32::try_from(raw_pid)
        && pgid > 1
    {
        // SAFETY: `child` was spawned with `process_group(0)`, so `-pgid` signals only the worker group.
        unsafe {
            let _ = libc::kill(-pgid, libc::SIGTERM);
        }
        let deadline = Instant::now() + grace;
        if let Ok(Ok(_)) = tokio::time::timeout(grace, child.wait()).await
            && wait_for_process_group_exit(pgid, deadline).await
        {
            return true;
        }
    }
    #[cfg(not(unix))]
    let _ = grace;
    reap_process_group(pid, child).await
}

/// Force-kill and reap a worker process group, returning `true` only when termination of both the
/// direct child and any process-group descendants is confirmed within `REAP_TIMEOUT`.
pub(crate) async fn reap_process_group(pid: Option<u32>, mut child: Child) -> bool {
    #[cfg(any(unix, windows))]
    let deadline = Instant::now() + REAP_TIMEOUT;
    #[cfg(windows)]
    if let Some(raw_pid) = pid {
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &raw_pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }
    #[cfg(all(not(unix), not(windows)))]
    let _ = pid;
    #[cfg(unix)]
    let pgid_opt = pid
        .and_then(|raw| i32::try_from(raw).ok())
        .filter(|&p| p > 1);
    #[cfg(unix)]
    if let Some(pgid) = pgid_opt {
        // SAFETY: `child` was spawned with `process_group(0)`, so `pgid == raw_pid` names the
        // isolated worker's dedicated process group; sending SIGKILL to `-pgid` terminates both
        // the Python coordinator and any CUDA child workers without signalling our own group.
        unsafe {
            let _ = libc::kill(-pgid, libc::SIGKILL);
        }
    }
    let _ = child.start_kill();
    let child_reaped = matches!(
        tokio::time::timeout(REAP_TIMEOUT, child.wait()).await,
        Ok(Ok(_))
    );
    drop(child);
    if !child_reaped {
        return false;
    }
    #[cfg(unix)]
    if let Some(pgid) = pgid_opt {
        return wait_for_process_group_exit(pgid, deadline).await;
    }
    #[cfg(windows)]
    if let Some(raw_pid) = pid {
        while is_recorded_worker_live(Some(raw_pid), None) {
            if Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        return true;
    }
    true
}
