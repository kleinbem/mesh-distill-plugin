//! Zero-dependency pure-Rust workspace task runner (`cargo xtask <cmd>`).
//!
//! Compiles in under a second with only the Rust standard library.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

const MAX_SOURCE_LOC: usize = 2_000;

fn repo_root() -> Result<PathBuf, String> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "xtask must sit directly under workspace root".to_string())
}

fn run(cmd: &mut Command) -> Result<(), String> {
    let status = cmd
        .status()
        .map_err(|e| format!("failed to spawn {}: {e}", cmd.get_program().display()))?;
    if !status.success() {
        return Err(format!(
            "command {} exited with status {status}",
            cmd.get_program().display()
        ));
    }
    Ok(())
}

fn run_in(root: &Path, program: &str, args: &[&str]) -> Result<(), String> {
    let mut cmd = Command::new(program);
    cmd.current_dir(root).args(args);
    run(&mut cmd)
}

fn cmd_exists(program: &str) -> bool {
    Command::new(program)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

fn extract_toml_version(text: &str) -> Option<String> {
    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("version = \"")
            && let Some(end) = rest.find('"')
        {
            return Some(rest[..end].to_string());
        }
    }
    None
}

fn read_toml_version(root: &Path, rel: &str) -> Result<String, String> {
    let text = fs::read_to_string(root.join(rel)).map_err(|e| format!("read {rel}: {e}"))?;
    extract_toml_version(&text).ok_or_else(|| format!("version field not found in {rel}"))
}

fn is_valid_semver(ver: &str) -> bool {
    let parts: Vec<&str> = ver.split('.').collect();
    parts.len() == 3
        && parts.iter().all(|p| {
            !p.is_empty()
                && p.bytes().all(|b| b.is_ascii_digit())
                && (p.len() == 1 || !p.starts_with('0'))
        })
}

fn replace_line_prefix(text: &str, prefix: &str, suffix: &str, new_val: &str) -> Option<String> {
    let mut changed = false;
    let mut out = String::with_capacity(text.len() + 16);
    for segment in text.split_inclusive('\n') {
        let (line, nl) = segment
            .strip_suffix('\n')
            .map_or((segment, ""), |l| (l, "\n"));
        if !changed
            && let Some(rest) = line.strip_prefix(prefix)
            && let Some(end) = rest.find(suffix)
        {
            out.push_str(prefix);
            out.push_str(new_val);
            out.push_str(&rest[end..]);
            out.push_str(nl);
            changed = true;
            continue;
        }
        out.push_str(segment);
    }
    changed.then_some(out)
}

fn cmd_check_versions(root: &Path) -> Result<(), String> {
    let cargo_ver = read_toml_version(root, "Cargo.toml")?;
    let plugin_ver = read_toml_version(root, "plugin.toml")?;
    if cargo_ver != plugin_ver {
        return Err(format!(
            "version mismatch: Cargo.toml={cargo_ver} vs plugin.toml={plugin_ver}"
        ));
    }
    println!("version sync OK: {cargo_ver}");
    Ok(())
}

fn restore_file(path: &Path, original: Option<&str>) {
    if let Some(content) = original {
        let _ = fs::write(path, content);
    }
}

fn apply_bump_with<F>(root: &Path, ver: &str, refresh_lock: F) -> Result<(), String>
where
    F: FnOnce(&Path) -> Result<(), String>,
{
    if !is_valid_semver(ver) {
        return Err(format!("invalid semver: {ver}"));
    }

    let cargo_path = root.join("Cargo.toml");
    let plugin_path = root.join("plugin.toml");
    let lock_path = root.join("Cargo.lock");

    let orig_cargo =
        fs::read_to_string(&cargo_path).map_err(|e| format!("read Cargo.toml: {e}"))?;
    let orig_plugin =
        fs::read_to_string(&plugin_path).map_err(|e| format!("read plugin.toml: {e}"))?;
    let orig_lock = fs::read_to_string(&lock_path).ok();

    let next_cargo = replace_line_prefix(&orig_cargo, "version = \"", "\"", ver)
        .ok_or_else(|| "version line not found in Cargo.toml".to_string())?;
    let next_plugin = replace_line_prefix(&orig_plugin, "version = \"", "\"", ver)
        .ok_or_else(|| "version line not found in plugin.toml".to_string())?;

    let result = (|| -> Result<(), String> {
        fs::write(&cargo_path, &next_cargo).map_err(|e| format!("write Cargo.toml: {e}"))?;
        fs::write(&plugin_path, &next_plugin).map_err(|e| format!("write plugin.toml: {e}"))?;
        refresh_lock(root)?;
        cmd_check_versions(root)
    })();

    if result.is_err() {
        restore_file(&cargo_path, Some(&orig_cargo));
        restore_file(&plugin_path, Some(&orig_plugin));
        restore_file(&lock_path, orig_lock.as_deref());
    }
    result
}

fn cmd_bump(root: &Path, ver: &str) -> Result<(), String> {
    apply_bump_with(root, ver, |dir| {
        let mut meta = Command::new("cargo");
        meta.current_dir(dir)
            .args(["metadata", "--format-version", "1", "--offline"])
            .stdout(Stdio::null());
        run(&mut meta)
    })
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if !dir.exists() {
        return Ok(());
    }
    let entries = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry {}: {e}", dir.display()))?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') || name_str == "target" || name_str == "__pycache__" {
            continue;
        }
        let ft = entry
            .file_type()
            .map_err(|e| format!("file_type {}: {e}", path.display()))?;
        if ft.is_dir() {
            walk_files(&path, out)?;
        } else if ft.is_file()
            && matches!(path.extension().and_then(|e| e.to_str()), Some("rs" | "py"))
        {
            out.push(path);
        }
    }
    Ok(())
}

fn cmd_check_loc(root: &Path) -> Result<(), String> {
    let mut files = Vec::new();
    for rel in [
        "crates",
        "xtask",
        "workers",
        "benchmarks/gate0/src",
        "benchmarks/gate0/tests",
    ] {
        walk_files(&root.join(rel), &mut files)?;
    }
    files.sort();
    let mut violations = Vec::new();
    for file in &files {
        let content =
            fs::read_to_string(file).map_err(|e| format!("read {}: {e}", file.display()))?;
        let lines = content.lines().count();
        if lines > MAX_SOURCE_LOC {
            let rel = file.strip_prefix(root).unwrap_or(file);
            violations.push(format!(
                "  {} ({lines} lines > {MAX_SOURCE_LOC})",
                rel.display()
            ));
        }
    }
    if !violations.is_empty() {
        return Err(format!(
            "source files exceeding {MAX_SOURCE_LOC} LoC:\n{}",
            violations.join("\n")
        ));
    }
    println!(
        "LoC check OK ({} files <= {MAX_SOURCE_LOC} lines)",
        files.len()
    );
    Ok(())
}

#[cfg(target_os = "linux")]
fn can_run_idle() -> bool {
    Command::new("chrt")
        .args(["--idle", "0", "ionice", "-c3", "true"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn run_cargo_idle(root: &Path, args: &[&str]) -> Result<(), String> {
    let target_dir = env::var("CARGO_TARGET_DIR").ok();
    #[cfg(target_os = "linux")]
    let mut cmd = if can_run_idle() {
        let mut c = Command::new("chrt");
        c.args(["--idle", "0", "ionice", "-c3", "cargo"]);
        c
    } else {
        Command::new("cargo")
    };
    #[cfg(not(target_os = "linux"))]
    let mut cmd = Command::new("cargo");

    cmd.current_dir(root).args(args);
    if let Some(dir) = target_dir {
        cmd.env("CARGO_TARGET_DIR", dir);
    }
    run(&mut cmd)
}

fn cmd_fmt(root: &Path) -> Result<(), String> {
    run_in(root, "cargo", &["fmt", "--all"])?;
    if cmd_exists("ruff") {
        run_in(
            root,
            "ruff",
            &[
                "format",
                "workers",
                "benchmarks/gate0/src",
                "benchmarks/gate0/tests",
                "benchmarks/gate0/scripts",
            ],
        )?;
    }
    if cmd_exists("nix") {
        run_in(root, "nix", &["fmt"])?;
    }
    Ok(())
}

fn cmd_test_rust(root: &Path) -> Result<(), String> {
    run_cargo_idle(
        root,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--locked",
            "-j",
            "4",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    run_cargo_idle(root, &["test", "--workspace", "--locked", "-j", "4"])
}

fn cmd_preflight(root: &Path) -> Result<(), String> {
    cmd_check_versions(root)?;
    cmd_check_loc(root)?;
    run_in(root, "cargo", &["fmt", "--all", "--", "--check"])?;
    run_cargo_idle(
        root,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--locked",
            "-j",
            "4",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    if cmd_exists("ruff") {
        run_in(
            root,
            "ruff",
            &[
                "check",
                "workers",
                "benchmarks/gate0/src",
                "benchmarks/gate0/tests",
                "benchmarks/gate0/scripts",
            ],
        )?;
        run_in(
            root,
            "ruff",
            &[
                "format",
                "--check",
                "workers",
                "benchmarks/gate0/src",
                "benchmarks/gate0/tests",
                "benchmarks/gate0/scripts",
            ],
        )?;
    }
    if cmd_exists("cargo-deny") {
        run_in(root, "cargo", &["deny", "--locked", "check"])?;
    } else {
        eprintln!(
            "warning: cargo-deny not installed; skipping deny.toml check (install cargo-deny or enter `nix develop`)"
        );
    }
    if cmd_exists("nix-check-workarounds") {
        run_in(root, "nix-check-workarounds", &["."])?;
    }
    Ok(())
}

fn print_usage() {
    println!(
        "Usage: cargo xtask <command> [args]\n\
         \n\
         Commands:\n\
           check-versions      Verify Cargo.toml and plugin.toml versions match\n\
           check-loc           Verify tracked Rust/Python source files are <= 2,000 LoC\n\
           bump <X.Y.Z>        Bump Cargo.toml, plugin.toml, and Cargo.lock (offline)\n\
           fmt                 Format Rust, Python, and Nix files\n\
           preflight           Run version, LoC, fmt, clippy, ruff, cargo-deny, and workaround checks\n\
           test-rust           Run idle-priority workspace clippy (-D warnings) and tests"
    );
}

fn dispatch() -> Result<(), String> {
    let root = repo_root()?;
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("check-versions") => cmd_check_versions(&root),
        Some("check-loc") => cmd_check_loc(&root),
        Some("bump") => {
            let ver = args
                .get(1)
                .ok_or_else(|| "usage: cargo xtask bump <X.Y.Z>".to_string())?;
            cmd_bump(&root, ver)
        }
        Some("fmt") => cmd_fmt(&root),
        Some("preflight") => cmd_preflight(&root),
        Some("test-rust") => cmd_test_rust(&root),
        Some("-h" | "--help" | "help") | None => {
            print_usage();
            Ok(())
        }
        Some(other) => Err(format!("unknown xtask command '{other}'")),
    }
}

fn main() -> ExitCode {
    match dispatch() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("xtask error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{apply_bump_with, extract_toml_version, is_valid_semver, replace_line_prefix};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn parses_valid_semver_and_rejects_malformed() {
        assert!(is_valid_semver("0.7.1"));
        assert!(is_valid_semver("1.0.0"));
        assert!(!is_valid_semver("01.0.0"));
        assert!(!is_valid_semver("0.7"));
        assert!(!is_valid_semver("0.7.1-rc1"));
    }

    #[test]
    fn extracts_and_replaces_first_version_line() {
        let doc = "[workspace.package]\nversion = \"0.7.0\"\nedition = \"2024\"\n";
        assert_eq!(extract_toml_version(doc).as_deref(), Some("0.7.0"));
        let updated = replace_line_prefix(doc, "version = \"", "\"", "0.7.1");
        assert_eq!(
            updated.as_deref(),
            Some("[workspace.package]\nversion = \"0.7.1\"\nedition = \"2024\"\n")
        );
    }

    #[test]
    fn bump_restores_manifests_and_lockfile_on_failure() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!("xtask-bump-rollback-{nanos}"));
        assert!(fs::create_dir_all(&dir).is_ok());
        let cargo_orig = "[workspace.package]\nversion = \"0.7.0\"\n";
        let plugin_orig = "version = \"0.7.0\"\n";
        let lock_orig = "# lock v0.7.0\n";
        assert!(fs::write(dir.join("Cargo.toml"), cargo_orig).is_ok());
        assert!(fs::write(dir.join("plugin.toml"), plugin_orig).is_ok());
        assert!(fs::write(dir.join("Cargo.lock"), lock_orig).is_ok());

        let err = apply_bump_with(&dir, "0.7.1", |root| {
            let _ = fs::write(root.join("Cargo.lock"), "# corrupted\n");
            Err("simulated metadata failure".to_string())
        });
        assert!(err.is_err());
        assert_eq!(
            fs::read_to_string(dir.join("Cargo.toml")).ok().as_deref(),
            Some(cargo_orig)
        );
        assert_eq!(
            fs::read_to_string(dir.join("plugin.toml")).ok().as_deref(),
            Some(plugin_orig)
        );
        assert_eq!(
            fs::read_to_string(dir.join("Cargo.lock")).ok().as_deref(),
            Some(lock_orig)
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
