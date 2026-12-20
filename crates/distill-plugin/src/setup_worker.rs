//! Isolated Python worker virtual environment bootstrapper (`mesh-distill setup-worker`).

use std::fmt;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::paths::{default_worker_venv_dir, managed_venv_python};

/// Target training backend for `mesh-distill setup-worker`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SetupBackend {
    /// Auto-select `mlx` on Apple Silicon (`macos-aarch64`) and `cuda` elsewhere.
    Auto,
    /// NVIDIA CUDA / Jetson `QLoRA` + DPO stack (`torch`, `peft`, `trl`, `bitsandbytes`).
    Cuda,
    /// Apple Silicon Metal unified-memory stack (`mlx-lm`).
    Mlx,
}

impl SetupBackend {
    /// Resolve `Auto` to a concrete backend for the current OS and architecture.
    #[must_use]
    pub const fn resolve(self) -> Self {
        match self {
            Self::Auto => {
                if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                    Self::Mlx
                } else {
                    Self::Cuda
                }
            }
            other => other,
        }
    }
}

impl fmt::Display for SetupBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Cuda => f.write_str("cuda"),
            Self::Mlx => f.write_str("mlx"),
        }
    }
}

/// Options controlling `mesh-distill setup-worker`.
#[derive(Debug, Clone)]
pub struct SetupWorkerOptions {
    /// Target backend (`auto`, `cuda`, or `mlx`).
    pub backend: SetupBackend,
    /// Optional destination virtual environment directory (defaults to `$XDG_DATA_HOME/mesh-distill/venv`).
    pub venv_dir: Option<PathBuf>,
    /// Optional base Python executable used to create the venv.
    pub base_python: Option<PathBuf>,
    /// Optional `PyTorch` wheel index URL (e.g., `https://download.pytorch.org/whl/cu124`).
    pub torch_index_url: Option<String>,
    /// Print the exact commands and target paths without executing anything.
    pub dry_run: bool,
}

/// Deterministic bootstrap plan produced by `mesh-distill setup-worker`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupWorkerPlan {
    /// Concrete resolved backend (`"cuda"` or `"mlx"`).
    pub backend: String,
    /// Virtual environment root directory.
    pub venv_dir: PathBuf,
    /// Python interpreter inside `venv_dir` (auto-detected by `mesh-distill`).
    pub venv_python: PathBuf,
    /// Package manager chosen (`"uv"` or `"venv+pip"`).
    pub installer: String,
    /// Ordered Python packages to install.
    pub packages: Vec<String>,
    /// Exact commands to execute.
    pub commands: Vec<Vec<String>>,
}

const CUDA_PACKAGES: &[&str] = &[
    "torch>=2.4",
    "transformers>=4.51,<5",
    "peft>=0.15",
    "trl>=0.20",
    "accelerate>=1.5",
    "datasets>=3.0",
    "bitsandbytes>=0.45",
    "safetensors>=0.4",
    "huggingface_hub>=0.29",
];

const MLX_PACKAGES: &[&str] = &["mlx-lm>=0.21", "huggingface_hub>=0.26"];

fn tool_on_path(bin: &str) -> bool {
    Command::new(bin)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Build a deterministic [`SetupWorkerPlan`] without mutating the filesystem.
#[must_use]
pub fn build_setup_worker_plan(opts: &SetupWorkerOptions, uv_available: bool) -> SetupWorkerPlan {
    let resolved_backend = opts.backend.resolve();
    let venv_dir = opts
        .venv_dir
        .clone()
        .unwrap_or_else(default_worker_venv_dir);
    let venv_python = managed_venv_python(&venv_dir);
    let packages: Vec<String> = match resolved_backend {
        SetupBackend::Mlx => MLX_PACKAGES.iter().map(|s| (*s).to_string()).collect(),
        SetupBackend::Cuda | SetupBackend::Auto => {
            CUDA_PACKAGES.iter().map(|s| (*s).to_string()).collect()
        }
    };

    let base_py = opts.base_python.as_deref().map_or_else(
        || {
            if cfg!(windows) {
                "python".to_string()
            } else {
                "python3".to_string()
            }
        },
        |p| p.display().to_string(),
    );

    let venv_exists = venv_python.is_file() && venv_dir.join("pyvenv.cfg").is_file();

    let (installer, commands) = if uv_available {
        let mut install_cmd = vec![
            "uv".to_string(),
            "pip".to_string(),
            "install".to_string(),
            "--python".to_string(),
            venv_python.display().to_string(),
        ];
        if let Some(index) = opts
            .torch_index_url
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            install_cmd.push("--extra-index-url".to_string());
            install_cmd.push(index.trim().to_string());
        }
        install_cmd.extend(packages.iter().cloned());
        if venv_exists {
            ("uv".to_string(), vec![install_cmd])
        } else {
            let mut create_cmd = vec!["uv".to_string(), "venv".to_string()];
            if opts.base_python.is_some() {
                create_cmd.push("--python".to_string());
                create_cmd.push(base_py);
            }
            create_cmd.push(venv_dir.display().to_string());
            ("uv".to_string(), vec![create_cmd, install_cmd])
        }
    } else {
        let mut install_cmd = vec![
            venv_python.display().to_string(),
            "-m".to_string(),
            "pip".to_string(),
            "install".to_string(),
            "--upgrade".to_string(),
        ];
        if let Some(index) = opts
            .torch_index_url
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            install_cmd.push("--extra-index-url".to_string());
            install_cmd.push(index.trim().to_string());
        }
        install_cmd.extend(packages.iter().cloned());
        if venv_exists {
            ("venv+pip".to_string(), vec![install_cmd])
        } else {
            let create_cmd = vec![
                base_py,
                "-m".to_string(),
                "venv".to_string(),
                venv_dir.display().to_string(),
            ];
            ("venv+pip".to_string(), vec![create_cmd, install_cmd])
        }
    };

    SetupWorkerPlan {
        backend: resolved_backend.to_string(),
        venv_dir,
        venv_python,
        installer,
        packages,
        commands,
    }
}

/// Execute `mesh-distill setup-worker`, creating or updating the managed isolated worker venv.
///
/// # Errors
///
/// Returns an error if neither `uv` nor a usable base Python is available, or if venv creation /
/// package installation exits non-zero.
pub fn execute_setup_worker(opts: &SetupWorkerOptions) -> Result<SetupWorkerPlan> {
    let uv_available = tool_on_path("uv");
    let plan = build_setup_worker_plan(opts, uv_available);
    if opts.dry_run {
        return Ok(plan);
    }

    if !uv_available {
        let base_py = plan
            .commands
            .first()
            .and_then(|c| c.first())
            .map_or("python3", String::as_str);
        if !tool_on_path(base_py) {
            bail!(
                "cannot bootstrap worker venv: neither `uv` nor `{base_py}` is on PATH. \
                 Pass `--python /path/to/python3` (on NixOS, point `worker_python` at a Nix Python environment with torch/peft/trl/bitsandbytes)."
            );
        }
    }

    if let Some(parent) = plan.venv_dir.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create parent directory {}", parent.display()))?;
    }

    for argv in &plan.commands {
        let Some((program, args)) = argv.split_first() else {
            continue;
        };
        let status = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .status()
            .with_context(|| format!("failed spawning `{program}`"))?;
        if !status.success() {
            bail!(
                "setup-worker command `{}` exited with {status}",
                argv.join(" ")
            );
        }
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_worker_plan_builds_uv_and_pip_commands_for_cuda_and_mlx() {
        let dir = tempfile::tempdir().expect("tempdir");
        let venv = dir.path().join("worker-venv");

        let cuda_uv = build_setup_worker_plan(
            &SetupWorkerOptions {
                backend: SetupBackend::Cuda,
                venv_dir: Some(venv.clone()),
                base_python: None,
                torch_index_url: Some("https://download.pytorch.org/whl/cu124".to_string()),
                dry_run: true,
            },
            true,
        );
        assert_eq!(cuda_uv.backend, "cuda");
        assert_eq!(cuda_uv.installer, "uv");
        assert!(cuda_uv.packages.iter().any(|p| p.starts_with("trl>=")));
        assert!(cuda_uv.commands[1].contains(&"--extra-index-url".to_string()));

        let mlx_pip = build_setup_worker_plan(
            &SetupWorkerOptions {
                backend: SetupBackend::Mlx,
                venv_dir: Some(venv),
                base_python: Some(PathBuf::from("/opt/bin/python3")),
                torch_index_url: None,
                dry_run: true,
            },
            false,
        );
        assert_eq!(mlx_pip.backend, "mlx");
        assert_eq!(mlx_pip.installer, "venv+pip");
        assert_eq!(mlx_pip.commands[0][0], "/opt/bin/python3");
        assert!(mlx_pip.packages.iter().any(|p| p.starts_with("mlx-lm>=")));
    }

    #[test]
    fn setup_worker_plan_reuses_existing_valid_venv() {
        let dir = tempfile::tempdir().expect("tempdir");
        let venv = dir.path().join("existing-venv");
        let py = managed_venv_python(&venv);
        std::fs::create_dir_all(py.parent().expect("bin dir")).expect("mkdir");
        std::fs::write(&py, b"stub").expect("write py");
        std::fs::write(venv.join("pyvenv.cfg"), b"home = /usr/bin\n").expect("write cfg");

        let opts = SetupWorkerOptions {
            backend: SetupBackend::Cuda,
            venv_dir: Some(venv),
            base_python: None,
            torch_index_url: None,
            dry_run: true,
        };
        let uv_plan = build_setup_worker_plan(&opts, true);
        assert_eq!(uv_plan.commands.len(), 1);
        assert_eq!(uv_plan.commands[0][0], "uv");
        assert_eq!(uv_plan.commands[0][1], "pip");

        let pip_plan = build_setup_worker_plan(&opts, false);
        assert_eq!(pip_plan.commands.len(), 1);
        assert_eq!(pip_plan.commands[0][0], py.display().to_string());
    }
}
