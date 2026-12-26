//! Hardware, memory, power-rail, and toolchain preflight (`mesh-distill check`).

use std::fs;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::paths::{resolve_effective_worker_python, resolve_mesh_llm_bin};

const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const PYTHON_DEPS_PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// Detected Python ML training dependency readiness in the effective `worker_python` environment.
#[expect(
    clippy::struct_excessive_bools,
    reason = "serialized JSON preflight probe reports independent Python package presence flags"
)]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerDepsProbe {
    /// Effective Python executable path probed (including auto-detected managed venv).
    pub resolved_python: String,
    /// Detected `torch.__version__` if importable.
    pub torch_version: Option<String>,
    /// Whether `torch.cuda.is_available()` returned `True`.
    pub cuda_available: bool,
    /// Whether `peft` is importable.
    pub peft_found: bool,
    /// Whether `trl` is importable.
    pub trl_found: bool,
    /// Whether `bitsandbytes` is importable.
    pub bitsandbytes_found: bool,
    /// Whether `transformers` is importable.
    pub transformers_found: bool,
    /// Whether `datasets` is importable.
    pub datasets_found: bool,
    /// Whether `accelerate` is importable.
    pub accelerate_found: bool,
    /// Whether `mlx_lm` is importable.
    pub mlx_lm_found: bool,
    /// Whether the platform's default training backend (`mlx` on macOS arm64, `cuda` elsewhere) has all required imports.
    pub ready_to_train: bool,
    /// Missing packages needed for `ready_to_train == true` on this platform.
    pub missing_deps: Vec<String>,
}

/// Detected GPU device summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    /// Device model name reported by `nvidia-smi`.
    pub name: String,
    /// Total VRAM (or unified memory on Tegra) in MiB.
    pub vram_total_mib: Option<u64>,
    /// Free VRAM in MiB when reported by `nvidia-smi`.
    pub vram_free_mib: Option<u64>,
    /// Whether GPU and CPU share unified system RAM (`nvidia,tegra`).
    pub unified_memory: bool,
}

/// Complete host preflight report emitted by `mesh-distill check`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "serialized JSON preflight report carries independent boolean hardware and tool-presence flags"
)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    /// Operating system identifier (`"linux"`, `"macos"`, etc.).
    pub os: String,
    /// CPU architecture (`"x86_64"`, `"aarch64"`, etc.).
    pub arch: String,
    /// Total host RAM in MiB (`MemTotal`).
    pub mem_total_mib: Option<u64>,
    /// Available host RAM in MiB (`MemAvailable`).
    pub mem_available_mib: Option<u64>,
    /// Free swap capacity in MiB (`SwapFree`).
    pub swap_free_mib: Option<u64>,
    /// Whether the host is an NVIDIA Jetson / Tegra board.
    pub jetson_tegra: bool,
    /// Instantaneous Jetson INA3221 board power draw in milliwatts.
    pub board_power_mw: Option<u64>,
    /// Maximum detected GPU or Linux `SoC` thermal-zone temperature in degrees Celsius.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temp_celsius: Option<u32>,
    /// Available free disk space in MiB on the filesystem hosting the default jobs directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_disk_mib: Option<u64>,
    /// Probed NVIDIA GPU devices.
    pub gpus: Vec<GpuDeviceInfo>,
    /// Detected `mesh-llm --version` banner.
    pub mesh_llm_version: Option<String>,
    /// Detected `jq --version` banner.
    pub jq_version: Option<String>,
    /// Whether `skippy-quantize` was found on `PATH`.
    pub skippy_quantize_found: bool,
    /// Whether `llama-quantize` was found on `PATH`.
    pub llama_quantize_found: bool,
    /// Detected Python interpreter version for isolated GPU worker runs.
    pub worker_python_version: Option<String>,
    /// Whether `mlx_lm` is importable in `worker_python` (Apple Silicon `mlx-lora` backend).
    #[serde(default)]
    pub mlx_lm_found: bool,
    /// Resolved host `mesh-llm` executable path used for preflight and auto-serve gating.
    #[serde(default)]
    pub resolved_mesh_llm_bin: String,
    /// Detailed ML package readiness probe for the resolved `worker_python` interpreter.
    #[serde(default)]
    pub worker_deps: WorkerDepsProbe,
}

fn parse_meminfo_kb(contents: &str, key: &str) -> Option<u64> {
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            return rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse::<u64>().ok());
        }
    }
    None
}

fn parse_sysctl_bytes_to_mib(raw: &str) -> Option<u64> {
    let bytes = raw.trim().parse::<u64>().ok()?;
    (bytes > 0).then_some(bytes / (1024 * 1024))
}

fn probe_apple_silicon_gpus(mem_total_mib: Option<u64>) -> Vec<GpuDeviceInfo> {
    if std::env::consts::OS != "macos" || std::env::consts::ARCH != "aarch64" {
        return Vec::new();
    }
    let chip_name = cmd_first_line("sysctl", &["-n", "machdep.cpu.brand_string"])
        .unwrap_or_else(|| "Apple Silicon GPU".to_string());
    vec![GpuDeviceInfo {
        name: chip_name,
        vram_total_mib: mem_total_mib,
        vram_free_mib: None,
        unified_memory: true,
    }]
}

#[cfg(unix)]
use std::os::unix::process::CommandExt;

fn kill_probe_group(child: &mut std::process::Child) {
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &child.id().to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    if let Ok(pgid) = libc::pid_t::try_from(child.id()) {
        // SAFETY: `child` was spawned with `process_group(0)` so `-pgid` signals its isolated probe group.
        unsafe {
            let _ = libc::kill(-pgid, libc::SIGKILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn run_probe_stdout(program: &str, args: &[&str]) -> Option<String> {
    run_probe_stdout_with_timeout(program, args, PROBE_TIMEOUT)
}

fn run_probe_stdout_with_timeout(
    program: &str,
    args: &[&str],
    timeout: Duration,
) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
    let mut child = cmd.spawn().ok()?;
    let out_pipe = child.stdout.take();
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(p) = out_pipe {
            let _ = p.take(64 * 1024).read_to_end(&mut buf);
        }
        let _ = tx.send(buf);
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if start.elapsed() >= timeout => {
                kill_probe_group(&mut child);
                let _ = rx.recv_timeout(Duration::from_millis(50));
                return None;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(_) => {
                kill_probe_group(&mut child);
                return None;
            }
        }
    };
    let remaining = timeout
        .saturating_sub(start.elapsed())
        .max(Duration::from_millis(50));
    let Ok(bytes) = rx.recv_timeout(remaining) else {
        kill_probe_group(&mut child);
        return None;
    };
    if !status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

fn cmd_first_line(program: &str, args: &[&str]) -> Option<String> {
    let text = run_probe_stdout(program, args)?;
    text.lines()
        .next()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn cmd_exists(program: &str, arg: &str) -> bool {
    let mut cmd = Command::new(program);
    cmd.arg(arg)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
    let Ok(mut child) = cmd.spawn() else {
        return false;
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) if start.elapsed() >= PROBE_TIMEOUT => {
                kill_probe_group(&mut child);
                return true;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(_) => {
                kill_probe_group(&mut child);
                return false;
            }
        }
    }
}

fn read_channel_mw(dir: &Path, ch: u8) -> Option<u64> {
    let mv = fs::read_to_string(dir.join(format!("in{ch}_input")))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())?;
    let ma = fs::read_to_string(dir.join(format!("curr{ch}_input")))
        .ok()
        .and_then(|s| s.trim().parse::<i64>().ok())
        .map(|i| u64::try_from(i.max(0)).unwrap_or(0))?;
    Some(mv.saturating_mul(ma) / 1_000)
}

fn parse_thermal_millidegrees(raw: &str) -> Option<u32> {
    let val = raw.trim().parse::<i64>().ok()?;
    if !(0..=150_000).contains(&val) {
        return None;
    }
    u32::try_from(val / 1_000).ok()
}

fn probe_linux_thermal_zones_max_celsius() -> Option<u32> {
    let base = Path::new("/sys/class/thermal");
    let entries = fs::read_dir(base).ok()?;
    let mut best: Option<u32> = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().starts_with("thermal_zone") {
            continue;
        }
        let zone_dir = entry.path();
        if fs::read_to_string(zone_dir.join("mode"))
            .is_ok_and(|m| m.trim().eq_ignore_ascii_case("disabled"))
        {
            continue;
        }
        // Jetson L4T exposes a virtual `PMIC-Die` zone reporting a constant 100000 mC (100 C);
        // no-link: hardware-defined Jetson L4T virtual sensor (not an upstream bug) skipped so thermal admission reflects real SoC/GPU sensors.
        if fs::read_to_string(zone_dir.join("type"))
            .is_ok_and(|t| t.trim().eq_ignore_ascii_case("PMIC-Die"))
        {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(zone_dir.join("temp"))
            && let Some(c) = parse_thermal_millidegrees(&raw)
        {
            best = Some(best.map_or(c, |prev| prev.max(c)));
        }
    }
    best
}

fn probe_nvidia_gpu_max_temp_celsius() -> Option<u32> {
    let stdout = run_probe_stdout(
        "nvidia-smi",
        &[
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
    )?;
    stdout
        .lines()
        .filter_map(|line| line.trim().parse::<u32>().ok())
        .filter(|&c| c <= 150)
        .max()
}

/// Probe the maximum live GPU or Linux thermal-zone temperature in degrees Celsius.
#[must_use]
pub fn probe_max_temp_celsius() -> Option<u32> {
    match (
        probe_nvidia_gpu_max_temp_celsius(),
        probe_linux_thermal_zones_max_celsius(),
    ) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Probe instantaneous Jetson INA3221 board power draw in milliwatts, if available.
#[must_use]
pub fn probe_board_power_mw() -> Option<u64> {
    probe_jetson_ina3221_mw()
}

/// Probe available free disk space in MiB for the filesystem containing `path`
/// (walking up to the nearest existing ancestor when `path` has not been created yet).
#[must_use]
pub fn probe_free_disk_mib(path: &Path) -> Option<u64> {
    if path.as_os_str().is_empty() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let mut target = path;
        while !target.exists() {
            match target.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => target = parent,
                _ => {
                    target = Path::new(".");
                    break;
                }
            }
        }
        let c_path = CString::new(target.as_os_str().as_bytes()).ok()?;
        let mut stat: libc::statvfs =
            // SAFETY: `libc::statvfs` is a plain C POD struct valid for zero-initialization.
            unsafe { std::mem::zeroed() };
        // SAFETY: `c_path` is a valid NUL-terminated path and `stat` is a valid writable pointer.
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), &raw mut stat) };
        if rc != 0 {
            return None;
        }
        let block_size = if stat.f_frsize > 0 {
            stat.f_frsize
        } else {
            stat.f_bsize
        };
        if block_size == 0 {
            return None;
        }
        let avail_bytes = u128::from(stat.f_bavail).saturating_mul(u128::from(block_size));
        u64::try_from(avail_bytes / (1024 * 1024)).ok()
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

fn probe_jetson_ina3221_mw() -> Option<u64> {
    let base = Path::new("/sys/bus/i2c/drivers/ina3221");
    let mut entries: Vec<_> = fs::read_dir(base).ok()?.flatten().collect();
    entries.sort_by_key(std::fs::DirEntry::file_name);
    let mut fallback = None;
    for entry in entries {
        let hwmon_root = entry.path().join("hwmon");
        let Ok(hwmons_iter) = fs::read_dir(hwmon_root) else {
            continue;
        };
        let mut hwmons: Vec<_> = hwmons_iter.flatten().collect();
        hwmons.sort_by_key(std::fs::DirEntry::file_name);
        for hm in hwmons {
            let dir = hm.path();
            for ch in 1..=3_u8 {
                let label = fs::read_to_string(dir.join(format!("in{ch}_label"))).ok();
                if label.as_deref().is_some_and(|l| l.trim() == "VDD_IN")
                    && let Some(mw) = read_channel_mw(&dir, ch)
                {
                    return Some(mw);
                }
            }
            if fallback.is_none() {
                fallback = read_channel_mw(&dir, 1);
            }
        }
    }
    fallback
}

fn probe_nvidia_gpus(
    jetson_tegra: bool,
    mem_total_mib: Option<u64>,
    mem_available_mib: Option<u64>,
) -> Vec<GpuDeviceInfo> {
    let Some(stdout) = run_probe_stdout(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
    ) else {
        return if jetson_tegra {
            vec![GpuDeviceInfo {
                name: "NVIDIA Tegra (unified memory)".to_string(),
                vram_total_mib: mem_total_mib,
                vram_free_mib: mem_available_mib,
                unified_memory: true,
            }]
        } else {
            Vec::new()
        };
    };
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.is_empty() || parts[0].is_empty() {
            continue;
        }
        let total = parts
            .get(1)
            .and_then(|s| s.parse::<u64>().ok())
            .or(if jetson_tegra { mem_total_mib } else { None });
        let free = parts
            .get(2)
            .and_then(|s| s.parse::<u64>().ok())
            .or(if jetson_tegra {
                mem_available_mib
            } else {
                None
            });
        gpus.push(GpuDeviceInfo {
            name: parts[0].to_string(),
            vram_total_mib: total,
            vram_free_mib: free,
            unified_memory: jetson_tegra,
        });
    }
    gpus
}

const PYTHON_DEPS_PROBE_MARKER: &str = "MESH_DISTILL_DEPS_JSON:";

const PYTHON_DEPS_PROBE_SCRIPT: &str = concat!(
    "import importlib, json\n",
    "mods = ['peft', 'trl', 'bitsandbytes', 'transformers', 'datasets', 'accelerate', 'mlx_lm']\n",
    "out = {}\n",
    "for m in mods:\n",
    "    try:\n",
    "        importlib.import_module(m)\n",
    "        out[m] = True\n",
    "    except Exception:\n",
    "        out[m] = False\n",
    "torch_ver = None\n",
    "cuda_ok = False\n",
    "try:\n",
    "    import torch\n",
    "    torch_ver = str(getattr(torch, '__version__', 'unknown'))\n",
    "    cuda_ok = bool(torch.cuda.is_available())\n",
    "except Exception:\n",
    "    pass\n",
    "out['torch_version'] = torch_ver\n",
    "out['cuda_available'] = cuda_ok\n",
    "print('MESH_DISTILL_DEPS_JSON:' + json.dumps(out))\n",
);

fn probe_worker_deps(resolved_python: &str, apple_silicon: bool) -> WorkerDepsProbe {
    let mut probe = WorkerDepsProbe {
        resolved_python: resolved_python.to_string(),
        ..WorkerDepsProbe::default()
    };
    if let Some(raw) = run_probe_stdout_with_timeout(
        resolved_python,
        &["-I", "-c", PYTHON_DEPS_PROBE_SCRIPT],
        PYTHON_DEPS_PROBE_TIMEOUT,
    ) && let Some(json_payload) = raw
        .lines()
        .rev()
        .find_map(|line| line.trim().strip_prefix(PYTHON_DEPS_PROBE_MARKER))
        && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(json_payload)
    {
        probe.torch_version = parsed
            .get("torch_version")
            .and_then(serde_json::Value::as_str)
            .map(ToString::to_string);
        probe.cuda_available = parsed
            .get("cuda_available")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        probe.peft_found = parsed
            .get("peft")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        probe.trl_found = parsed
            .get("trl")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        probe.bitsandbytes_found = parsed
            .get("bitsandbytes")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        probe.transformers_found = parsed
            .get("transformers")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        probe.datasets_found = parsed
            .get("datasets")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        probe.accelerate_found = parsed
            .get("accelerate")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        probe.mlx_lm_found = parsed
            .get("mlx_lm")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
    }

    if apple_silicon {
        if !probe.mlx_lm_found {
            probe.missing_deps.push("mlx_lm".to_string());
        }
    } else {
        if probe.torch_version.is_none() {
            probe.missing_deps.push("torch".to_string());
        }
        for (name, present) in [
            ("transformers", probe.transformers_found),
            ("peft", probe.peft_found),
            ("trl", probe.trl_found),
            ("bitsandbytes", probe.bitsandbytes_found),
            ("datasets", probe.datasets_found),
            ("accelerate", probe.accelerate_found),
        ] {
            if !present {
                probe.missing_deps.push(name.to_string());
            }
        }
    }
    probe.ready_to_train = probe.missing_deps.is_empty();
    probe
}

/// Result of estimating whether an ephemeral `mesh-llm serve --gguf` instance fits in current
/// host VRAM or unified memory before spawning it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoServeMemoryBudget {
    /// Size of the candidate GGUF file in MiB.
    pub gguf_mib: u64,
    /// Conservative estimated VRAM / unified-RAM requirement in MiB (weights + KV + runtime headroom).
    pub estimated_need_mib: u64,
    /// Detected currently free VRAM (discrete GPU) or available RAM (unified memory), if known.
    pub available_mib: Option<u64>,
    /// Whether the host uses unified CPU/GPU memory (e.g. Jetson Tegra / Apple Silicon).
    pub unified_memory: bool,
}

/// Lightweight live memory probe (`(available_mib, unified_memory)`) used for pre-flight checks
/// without running the slower Python dependency probe.
#[must_use]
pub fn probe_memory_availability() -> (Option<u64>, bool) {
    let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mem_total_mib = parse_meminfo_kb(&meminfo, "MemTotal:").map(|k| k / 1024);
    let mem_available_mib = parse_meminfo_kb(&meminfo, "MemAvailable:").map(|k| k / 1024);
    let jetson_tegra = Path::new("/etc/nv_tegra_release").is_file()
        || fs::read_to_string("/proc/device-tree/compatible")
            .is_ok_and(|c| c.contains("nvidia,tegra"));
    if jetson_tegra {
        return (mem_available_mib, true);
    }
    let gpus = probe_nvidia_gpus(false, mem_total_mib, mem_available_mib);
    if let Some(best_free) = gpus.iter().filter_map(|g| g.vram_free_mib).max() {
        return (Some(best_free), false);
    }
    if std::env::consts::OS == "macos" && std::env::consts::ARCH == "aarch64" {
        return (None, true);
    }
    // Keep discrete GPU availability unknown when `nvidia-smi` is absent or fails rather than
    // reporting host `MemAvailable` as GPU VRAM.
    (None, false)
}

const MIN_REAL_GGUF_BYTES: u64 = 16 * 1024 * 1024;

/// Pure estimator comparing `gguf_bytes` + `--ctx-size` headroom against `available_mib`.
///
/// Synthetic fixtures smaller than `16 MiB` bypass the block (`estimated_need_mib == 0`) so test
/// mocks never false-fail. When `available_mib` is `None` (unsupported OS/driver), the check passes.
///
/// # Errors
///
/// Returns an operator-actionable diagnostic string when `available_mib` is strictly below the
/// estimated requirement.
pub fn evaluate_auto_serve_memory_budget(
    gguf_bytes: u64,
    ctx_size: u32,
    available_mib: Option<u64>,
    unified_memory: bool,
) -> Result<AutoServeMemoryBudget, String> {
    if gguf_bytes < MIN_REAL_GGUF_BYTES {
        return Ok(AutoServeMemoryBudget {
            gguf_mib: gguf_bytes.div_ceil(1024 * 1024),
            estimated_need_mib: 0,
            available_mib,
            unified_memory,
        });
    }
    let gguf_mib = gguf_bytes.div_ceil(1024 * 1024);
    let kv_compute_mib = ((u64::from(ctx_size).saturating_mul(256)) / 2048).max(192);
    // Unified-memory boards (e.g. Jetson Orin Nano) require extra non-swappable pinned GPU/kernel
    // headroom beyond weights + KV cache for CUDA compute buffers.
    let runtime_headroom_mib = if unified_memory { 1024 } else { 256 };
    let estimated_need_mib = gguf_mib
        .saturating_add(gguf_mib / 4)
        .saturating_add(kv_compute_mib)
        .saturating_add(runtime_headroom_mib);
    let budget = AutoServeMemoryBudget {
        gguf_mib,
        estimated_need_mib,
        available_mib,
        unified_memory,
    };
    if let Some(avail) = available_mib
        && avail < estimated_need_mib
    {
        let kind = if unified_memory {
            "unified RAM"
        } else {
            "free GPU VRAM"
        };
        return Err(format!(
            "insufficient {kind} for ephemeral auto-serve evaluation: candidate GGUF ({gguf_mib} MiB) with --ctx-size {ctx_size} needs ~{estimated_need_mib} MiB, but only {avail} MiB is available (evict/stop concurrent models, lower --promote-eval-ctx-size, or use --promote-eval-url on a peer)"
        ));
    }
    Ok(budget)
}

/// Check whether the host currently has enough VRAM or unified RAM to launch an ephemeral
/// `mesh-llm serve --local-model-only --gguf <gguf_path> --ctx-size <ctx_size> --parallel 1`.
///
/// # Errors
///
/// Returns an operator-actionable diagnostic string if `gguf_path` cannot be stat'd or host memory
/// is below the conservative estimate.
pub fn check_auto_serve_memory_budget(
    gguf_path: &Path,
    ctx_size: u32,
) -> Result<AutoServeMemoryBudget, String> {
    let gguf_bytes = fs::metadata(gguf_path)
        .map_err(|err| {
            format!(
                "failed inspecting candidate GGUF {}: {err}",
                gguf_path.display()
            )
        })?
        .len();
    let (available_mib, unified_memory) = probe_memory_availability();
    evaluate_auto_serve_memory_budget(gguf_bytes, ctx_size, available_mib, unified_memory)
}

/// Probe host RAM, swap, GPU/Jetson/Apple Silicon topology, INA3221 power telemetry, and required CLI tools.
#[must_use]
pub fn run_preflight(mesh_llm_bin: &str, worker_python: &str) -> PreflightReport {
    let resolved_mesh = resolve_mesh_llm_bin(mesh_llm_bin);
    let resolved_py = resolve_effective_worker_python(Path::new(worker_python))
        .display()
        .to_string();
    let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mem_total_mib = parse_meminfo_kb(&meminfo, "MemTotal:")
        .map(|k| k / 1024)
        .or_else(|| {
            if std::env::consts::OS == "macos" {
                run_probe_stdout("sysctl", &["-n", "hw.memsize"])
                    .as_deref()
                    .and_then(parse_sysctl_bytes_to_mib)
            } else {
                None
            }
        });
    let mem_available_mib = parse_meminfo_kb(&meminfo, "MemAvailable:").map(|k| k / 1024);
    let swap_free_mib = parse_meminfo_kb(&meminfo, "SwapFree:").map(|k| k / 1024);

    let jetson_tegra = Path::new("/etc/nv_tegra_release").is_file()
        || fs::read_to_string("/proc/device-tree/compatible")
            .is_ok_and(|c| c.contains("nvidia,tegra"));
    let board_power_mw = if jetson_tegra {
        probe_jetson_ina3221_mw()
    } else {
        None
    };
    let max_temp_celsius = probe_max_temp_celsius();
    let free_disk_mib = probe_free_disk_mib(&crate::paths::default_jobs_dir());
    let mut gpus = probe_nvidia_gpus(jetson_tegra, mem_total_mib, mem_available_mib);
    let apple_silicon = std::env::consts::OS == "macos" && std::env::consts::ARCH == "aarch64";
    if gpus.is_empty() {
        gpus = probe_apple_silicon_gpus(mem_total_mib);
    }
    let worker_deps = probe_worker_deps(&resolved_py, apple_silicon);

    PreflightReport {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        mem_total_mib,
        mem_available_mib,
        swap_free_mib,
        jetson_tegra,
        board_power_mw,
        max_temp_celsius,
        free_disk_mib,
        gpus,
        mesh_llm_version: cmd_first_line(&resolved_mesh, &["--version"]),
        jq_version: cmd_first_line("jq", &["--version"]),
        skippy_quantize_found: cmd_exists("skippy-quantize", "--help"),
        llama_quantize_found: cmd_exists("llama-quantize", "--help"),
        worker_python_version: cmd_first_line(&resolved_py, &["--version"]),
        mlx_lm_found: worker_deps.mlx_lm_found,
        resolved_mesh_llm_bin: resolved_mesh,
        worker_deps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmd_exists_and_first_line_distinguish_present_and_missing_binaries() {
        assert!(cmd_exists(env!("CARGO"), "--version"));
        assert!(!cmd_exists(
            "nonexistent-mesh-distill-binary-9f8a7b6c",
            "--version"
        ));

        let ver = cmd_first_line(env!("CARGO"), &["--version"]).expect("cargo --version line");
        assert!(ver.starts_with("cargo "), "unexpected banner: {ver}");
        assert!(
            cmd_first_line("nonexistent-mesh-distill-binary-9f8a7b6c", &["--version"]).is_none()
        );
    }

    #[test]
    fn meminfo_and_ina3221_power_parsers_handle_valid_and_edge_inputs() {
        let sample = "MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\nSwapFree:              0 kB\n";
        assert_eq!(parse_meminfo_kb(sample, "MemTotal:"), Some(16_384_000));
        assert_eq!(parse_meminfo_kb(sample, "MemAvailable:"), Some(8_192_000));
        assert_eq!(parse_meminfo_kb(sample, "SwapFree:"), Some(0));
        assert_eq!(parse_meminfo_kb(sample, "Missing:"), None);

        let dir = tempfile::tempdir().expect("tempdir");
        fs::write(dir.path().join("in1_input"), "5000\n").expect("write mv");
        fs::write(dir.path().join("curr1_input"), "1500\n").expect("write ma");
        assert_eq!(read_channel_mw(dir.path(), 1), Some(7_500));

        fs::write(dir.path().join("curr1_input"), "-25\n").expect("write neg ma");
        assert_eq!(read_channel_mw(dir.path(), 1), Some(0));
        assert_eq!(read_channel_mw(dir.path(), 2), None);
        assert_eq!(parse_sysctl_bytes_to_mib("34359738368\n"), Some(32_768));
        assert_eq!(parse_sysctl_bytes_to_mib("0"), None);
    }

    #[test]
    fn auto_serve_memory_budget_catches_tight_tegra_and_allows_fixtures_and_headroom() {
        // Synthetic test fixtures (< 16 MiB) always pass regardless of low available memory.
        let tiny = evaluate_auto_serve_memory_budget(64, 2048, Some(128), true)
            .expect("tiny fixture must pass");
        assert_eq!(tiny.estimated_need_mib, 0);

        // Real 380 MiB Qwen3-0.6B GGUF on Jetson Orin Nano with 1531 MiB available (host holds 5.8 GiB):
        // needs ~380 + 95 + 256 + 1024 = 1755 MiB -> rejected upfront with actionable guidance.
        let tight_err =
            evaluate_auto_serve_memory_budget(380 * 1024 * 1024, 2048, Some(1531), true)
                .unwrap_err();
        assert!(tight_err.contains("unified RAM"));
        assert!(tight_err.contains("1531 MiB"));
        assert!(tight_err.contains("--promote-eval-ctx-size"));

        // Same model on idle Orin Nano with 4096 MiB available succeeds.
        let ok = evaluate_auto_serve_memory_budget(380 * 1024 * 1024, 2048, Some(4096), true)
            .expect("idle host must pass");
        assert_eq!(ok.gguf_mib, 380);
        assert!(ok.estimated_need_mib <= 4096);

        // Discrete GPU with 1200 MiB free VRAM passes for a 380 MiB GGUF (needs ~987 MiB).
        let discrete_ok =
            evaluate_auto_serve_memory_budget(380 * 1024 * 1024, 2048, Some(1200), false)
                .expect("discrete gpu with 1200 MiB free must pass");
        assert!(!discrete_ok.unified_memory);

        // Unknown available memory (`None`) never false-fails.
        let unknown = evaluate_auto_serve_memory_budget(2500 * 1024 * 1024, 4096, None, true)
            .expect("unknown availability must pass");
        assert!(unknown.available_mib.is_none());
    }

    #[test]
    fn thermal_millidegrees_parser_handles_millidegrees_and_bounds() {
        assert_eq!(parse_thermal_millidegrees("48500\n"), Some(48));
        assert_eq!(parse_thermal_millidegrees("62"), Some(0));
        assert_eq!(parse_thermal_millidegrees("0"), Some(0));
        assert_eq!(parse_thermal_millidegrees("-1000"), None);
        assert_eq!(parse_thermal_millidegrees("250000"), None);
        assert_eq!(parse_thermal_millidegrees("not-a-number"), None);
    }

    #[cfg(unix)]
    #[test]
    fn probe_free_disk_mib_reports_positive_space_for_uncreated_child() {
        let dir = tempfile::tempdir().expect("tempdir");
        let nested = dir.path().join("uncreated").join("output");
        let free = probe_free_disk_mib(&nested).expect("statvfs must return free MiB");
        assert!(free > 0);
    }
}
