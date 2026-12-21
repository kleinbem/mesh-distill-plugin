//! Daemon-safe default paths (`XDG_STATE_HOME`/`XDG_DATA_HOME`), managed worker venv discovery,
//! host `mesh-llm` binary resolution, and `~/.mesh-llm/config.toml` snippet rendering.

use std::path::{Path, PathBuf};

use crate::cli::{DEFAULT_WORKER_PYTHON, DEFAULT_WORKER_SCRIPT};

/// Resolve the default daemon-safe state root for `mesh-distill` (never CWD-relative when a home
/// or XDG state directory is available).
#[must_use]
pub fn default_state_root() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(dir) = non_empty_env_path("LOCALAPPDATA")
            .or_else(|| non_empty_env_path("USERPROFILE").map(|h| h.join(".mesh-distill")))
        {
            return dir.join("mesh-distill");
        }
        PathBuf::from(".mesh-distill")
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = non_empty_env_path("XDG_STATE_HOME") {
            return xdg.join("mesh-distill");
        }
        if let Some(home) = non_empty_env_path("HOME") {
            return home.join(".local").join("state").join("mesh-distill");
        }
        PathBuf::from(".mesh-distill")
    }
}

/// Resolve the default data root storing managed worker virtual environments.
#[must_use]
pub fn default_data_root() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(dir) = non_empty_env_path("LOCALAPPDATA")
            .or_else(|| non_empty_env_path("USERPROFILE").map(|h| h.join(".mesh-distill")))
        {
            return dir.join("mesh-distill");
        }
        PathBuf::from(".mesh-distill")
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = non_empty_env_path("XDG_DATA_HOME") {
            return xdg.join("mesh-distill");
        }
        if let Some(home) = non_empty_env_path("HOME") {
            return home.join(".local").join("share").join("mesh-distill");
        }
        PathBuf::from(".mesh-distill")
    }
}

/// Default durable job-store directory (`$XDG_STATE_HOME/mesh-distill/jobs` on Unix).
///
/// Logs an actionable migration warning if the new default directory does not yet exist while
/// legacy pre-`0.3.0` `.mesh-distill/jobs` state is present in the current working directory.
#[must_use]
pub fn default_jobs_dir() -> PathBuf {
    let resolved = default_state_root().join("jobs");
    warn_if_legacy_state_present("jobs", &resolved, "--jobs-dir");
    resolved
}

/// Default promotion slot directory (`$XDG_STATE_HOME/mesh-distill/promoted` on Unix).
///
/// Logs an actionable migration warning if the new default directory does not yet exist while
/// legacy pre-`0.3.0` `.mesh-distill/promoted` state is present in the current working directory.
#[must_use]
pub fn default_promoted_slot_dir() -> PathBuf {
    let resolved = default_state_root().join("promoted");
    warn_if_legacy_state_present("promoted", &resolved, "--slot-dir");
    resolved
}

fn warn_if_legacy_state_present(leaf: &str, resolved: &Path, cli_flag: &str) {
    let legacy = Path::new(".mesh-distill").join(leaf);
    if legacy != resolved && !resolved.exists() && legacy.is_dir() {
        tracing::warn!(
            "legacy pre-0.3.0 state found at {}; default path is now {}. Move it to {} or pass `{cli_flag} {}` to keep using it.",
            legacy.display(),
            resolved.display(),
            resolved.display(),
            legacy.display(),
        );
    }
}

/// Default managed Python virtual environment directory (`$XDG_DATA_HOME/mesh-distill/venv`).
#[must_use]
pub fn default_worker_venv_dir() -> PathBuf {
    default_data_root().join("venv")
}

/// Return the Python interpreter path inside `venv_dir`.
#[must_use]
pub fn managed_venv_python(venv_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    }
}

/// Resolve a configured `jobs_dir`, treating empty or legacy relative `.mesh-distill/jobs` unset
/// placeholders cleanly while preserving any explicit user path.
#[must_use]
pub fn resolve_jobs_dir(configured: Option<&Path>) -> PathBuf {
    match configured {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => default_jobs_dir(),
    }
}

/// Resolve the effective Python interpreter for isolated worker launches.
///
/// When `configured` is still the generic default (`python3` / `python`) and a managed venv created
/// by `mesh-distill setup-worker` exists on disk, prefer that managed venv interpreter automatically.
#[must_use]
pub fn resolve_effective_worker_python(configured: &Path) -> PathBuf {
    resolve_effective_worker_python_with_venv(configured, &default_worker_venv_dir())
}

/// Resolve `configured` against an explicit managed `venv_dir` (exposed for deterministic tests).
#[must_use]
pub fn resolve_effective_worker_python_with_venv(configured: &Path, venv_dir: &Path) -> PathBuf {
    if configured.as_os_str().is_empty() || configured == Path::new(DEFAULT_WORKER_PYTHON) {
        let managed = managed_venv_python(venv_dir);
        if managed.is_file() {
            return managed;
        }
        return PathBuf::from(DEFAULT_WORKER_PYTHON);
    }
    configured.to_path_buf()
}

/// Resolve the host `mesh-llm` executable path.
///
/// When `configured` is the bare default `"mesh-llm"`, checks `MESH_LLM_BIN` and, on Linux,
/// inspects `/proc/<ppid>/exe` so a plugin spawned by a NixOS/systemd `mesh-llm` service discovers
/// its parent host binary even when `mesh-llm` is not on `PATH`.
#[must_use]
pub fn resolve_mesh_llm_bin(configured: &str) -> String {
    let trimmed = configured.trim();
    if !trimmed.is_empty() && trimmed != "mesh-llm" {
        return trimmed.to_string();
    }
    if let Some(env_bin) = non_empty_env_path("MESH_LLM_BIN") {
        return env_bin.display().to_string();
    }
    #[cfg(target_os = "linux")]
    if let Some(parent_exe) = probe_parent_mesh_llm_exe() {
        return parent_exe.display().to_string();
    }
    "mesh-llm".to_string()
}

#[cfg(target_os = "linux")]
fn probe_parent_mesh_llm_exe() -> Option<PathBuf> {
    // SAFETY: `getppid` is a read-only POSIX syscall with no pointer arguments or failure modes.
    let ppid = unsafe { libc::getppid() };
    if ppid <= 1 {
        return None;
    }
    let exe = std::fs::read_link(format!("/proc/{ppid}/exe")).ok()?;
    let name = exe.file_name()?.to_str()?;
    if name == "mesh-llm" || name == ".mesh-llm-wrapped" {
        if name == ".mesh-llm-wrapped" {
            let sibling = exe.with_file_name("mesh-llm");
            if sibling.is_file() {
                return Some(sibling);
            }
        }
        return Some(exe);
    }
    None
}

/// Render a ready-to-paste `[[plugin]]` configuration stanza for `~/.mesh-llm/config.toml`.
#[must_use]
pub fn render_init_config_toml(
    jobs_dir: &Path,
    worker_python: &Path,
    worker_script: &Path,
    auto_resume_idle_secs: u64,
) -> String {
    let jobs_escaped = toml_escape_path(jobs_dir);
    let py_escaped = toml_escape_path(worker_python);
    let script_escaped = toml_escape_path(worker_script);
    let default_note = if worker_script == Path::new(DEFAULT_WORKER_SCRIPT) {
        " # packaged default"
    } else {
        ""
    };
    format!(
        "[[plugin]]\n\
name = \"mesh-distill\"\n\
enabled = true\n\
allow_inference_observation = true\n\
\n\
[plugin.settings]\n\
jobs_dir = \"{jobs_escaped}\"\n\
worker_python = \"{py_escaped}\"\n\
worker_script = \"{script_escaped}\"{default_note}\n\
preempt_on_inference = true\n\
auto_resume_idle_secs = {auto_resume_idle_secs}\n"
    )
}

fn toml_escape_path(path: &Path) -> String {
    let raw = path.display().to_string();
    let mut escaped = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\u{0008}' => escaped.push_str("\\b"),
            '\t' => escaped.push_str("\\t"),
            '\n' => escaped.push_str("\\n"),
            '\u{000C}' => escaped.push_str("\\f"),
            '\r' => escaped.push_str("\\r"),
            c if c.is_control() => {
                use std::fmt::Write;
                let _ = write!(escaped, "\\u{:04X}", u32::from(c));
            }
            c => escaped.push(c),
        }
    }
    escaped
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn managed_venv_overrides_only_default_worker_python() {
        let dir = tempfile::tempdir().expect("tempdir");
        let venv = dir.path().join("venv");
        let py = managed_venv_python(&venv);
        std::fs::create_dir_all(py.parent().expect("bin dir")).expect("mkdir");
        std::fs::write(&py, b"stub").expect("write py");

        assert_eq!(
            resolve_effective_worker_python_with_venv(Path::new(DEFAULT_WORKER_PYTHON), &venv),
            py
        );
        let custom = dir.path().join("custom-python");
        assert_eq!(
            resolve_effective_worker_python_with_venv(&custom, &venv),
            custom
        );
    }

    #[test]
    fn init_config_toml_renders_valid_stanza() {
        let rendered = render_init_config_toml(
            Path::new("/var/lib/mesh-distill/jobs"),
            Path::new("/opt/venv/bin/python"),
            Path::new(DEFAULT_WORKER_SCRIPT),
            90,
        );
        let parsed: toml::Value = toml::from_str(&rendered).expect("valid TOML");
        let plugin = &parsed["plugin"][0];
        assert_eq!(plugin["name"].as_str(), Some("mesh-distill"));
        assert_eq!(plugin["allow_inference_observation"].as_bool(), Some(true));
        assert_eq!(
            plugin["settings"]["auto_resume_idle_secs"].as_integer(),
            Some(90)
        );
    }

    #[test]
    fn init_config_toml_escapes_control_characters_in_paths() {
        let rendered = render_init_config_toml(
            Path::new("/tmp/jobs\nline2\tdir"),
            Path::new("/opt/venv/bin/python"),
            Path::new(DEFAULT_WORKER_SCRIPT),
            30,
        );
        let parsed: toml::Value = toml::from_str(&rendered).expect("valid escaped TOML");
        assert_eq!(
            parsed["plugin"][0]["settings"]["jobs_dir"].as_str(),
            Some("/tmp/jobs\nline2\tdir")
        );
    }
}
