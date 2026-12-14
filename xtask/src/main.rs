//! Repository maintenance & preflight runner (`cargo xtask ...`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

const MAX_SOURCE_LOC: usize = 2_000;

#[derive(Debug, Parser)]
#[command(name = "xtask", about = "mesh-distill-plugin workspace maintenance")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Check version sync, source file `LoC <= 2000`, formatting, and Clippy.
    Preflight,
    /// Verify `Cargo.toml` and `plugin.toml` versions match.
    CheckVersions,
    /// Verify every tracked source file in `crates/`, `xtask/`, and `workers/` is `<= 2000` `LoC`.
    CheckLoc,
    /// Run `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace`.
    TestRust,
}

fn repo_root() -> Result<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .context("xtask must sit directly under workspace root")
}

fn check_versions(root: &Path) -> Result<()> {
    let cargo_toml: toml::Value =
        toml::from_str(&fs::read_to_string(root.join("Cargo.toml")).context("read Cargo.toml")?)
            .context("parse Cargo.toml")?;
    let plugin_toml: toml::Value =
        toml::from_str(&fs::read_to_string(root.join("plugin.toml")).context("read plugin.toml")?)
            .context("parse plugin.toml")?;

    let cargo_ver = cargo_toml
        .get("workspace")
        .and_then(|w| w.get("package"))
        .and_then(|p| p.get("version"))
        .and_then(toml::Value::as_str)
        .context("missing workspace.package.version in Cargo.toml")?;
    let plugin_ver = plugin_toml
        .get("version")
        .and_then(toml::Value::as_str)
        .context("missing version in plugin.toml")?;

    if cargo_ver != plugin_ver {
        bail!("version mismatch: Cargo.toml={cargo_ver} vs plugin.toml={plugin_ver}");
    }
    println!("version sync OK: {cargo_ver}");
    Ok(())
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') || name_str == "target" || name_str == "__pycache__" {
            continue;
        }
        let ft = entry.file_type()?;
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

fn check_loc(root: &Path) -> Result<()> {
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
            fs::read_to_string(file).with_context(|| format!("read {}", file.display()))?;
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
        bail!(
            "source files exceeding {MAX_SOURCE_LOC} LoC:\n{}",
            violations.join("\n")
        );
    }
    println!(
        "LoC check OK ({} files <= {MAX_SOURCE_LOC} lines)",
        files.len()
    );
    Ok(())
}

fn run_cargo(root: &Path, args: &[&str]) -> Result<()> {
    let status = Command::new("cargo")
        .current_dir(root)
        .args(args)
        .status()
        .with_context(|| format!("spawn cargo {}", args.join(" ")))?;
    if !status.success() {
        bail!("cargo {} exited with {status}", args.join(" "));
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let root = repo_root()?;
    match cli.cmd {
        Cmd::CheckVersions => check_versions(&root),
        Cmd::CheckLoc => check_loc(&root),
        Cmd::TestRust => {
            run_cargo(
                &root,
                &[
                    "clippy",
                    "--workspace",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ],
            )?;
            run_cargo(&root, &["test", "--workspace"])
        }
        Cmd::Preflight => {
            check_versions(&root)?;
            check_loc(&root)?;
            run_cargo(&root, &["fmt", "--all", "--", "--check"])?;
            run_cargo(
                &root,
                &[
                    "clippy",
                    "--workspace",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ],
            )
        }
    }
}
