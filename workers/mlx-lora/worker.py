#!/usr/bin/env python3
"""Process-isolated Apple Silicon MLX LoRA SFT + preference refinement + SafeTensors fusion worker.

Spawned on demand by `mesh-distill`'s Rust `TrainerSupervisor` in its own Unix process
group (`process_group(0)`). On incoming local Mesh-LLM inference, the Rust supervisor
sends SIGKILL to the process group and reaps it synchronously so Metal unified memory is
reclaimed immediately (`0 MB` idle GPU footprint).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _spec_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(canonical).hexdigest()


def _adapter_weights_file(adapter_dir: Path) -> Path | None:
    for name in ("adapters.safetensors", "adapter_model.safetensors"):
        cand = adapter_dir / name
        if cand.is_file():
            return cand
    return None


def _adapter_matches_spec(adapter_dir: Path, expected_digest: str) -> bool:
    if _adapter_weights_file(adapter_dir) is None:
        return False
    if not (adapter_dir / "adapter_config.json").is_file():
        return False
    stamp_path = adapter_dir / "worker_stage.json"
    if not stamp_path.is_file():
        return False
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(stamp, dict) and stamp.get("spec_sha256") == expected_digest


def _write_stage_stamp(
    adapter_dir: Path,
    spec_sha256: str,
    telemetry: dict[str, Any] | None = None,
) -> None:
    stamp_path = adapter_dir / "worker_stage.json"
    tmp_path = adapter_dir / f".worker_stage.{os.getpid()}.tmp"
    payload: dict[str, Any] = {"spec_sha256": spec_sha256}
    if telemetry:
        samples = telemetry.get("tokens_per_sec_samples")
        if isinstance(samples, list) and samples:
            payload["tokens_per_sec_samples"] = samples
        peak = telemetry.get("peak_mem_mib")
        if isinstance(peak, int) and not isinstance(peak, bool) and peak > 0:
            payload["peak_mem_mib"] = peak
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(stamp_path)


def _merge_stage_stamp_telemetry(adapter_dir: Path, target: dict[str, Any]) -> None:
    stamp_path = adapter_dir / "worker_stage.json"
    if stamp_path.is_symlink() or not stamp_path.is_file():
        return
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(stamp, dict):
        return
    samples = stamp.get("tokens_per_sec_samples")
    if isinstance(samples, list):
        valid = [
            float(v)
            for v in samples
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v > 0.0
        ]
        if valid:
            target.setdefault("tokens_per_sec_samples", []).extend(valid)
    peak = stamp.get("peak_mem_mib")
    if (
        isinstance(peak, int)
        and not isinstance(peak, bool)
        and peak > target.get("peak_mem_mib", 0)
    ):
        target["peak_mem_mib"] = peak


def _probe_unified_memory_bytes() -> int | None:
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "hw.memsize"],
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            return int(out.decode("utf-8").strip())
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if (
            isinstance(pages, int)
            and isinstance(page_size, int)
            and pages > 0
            and page_size > 0
        ):
            return pages * page_size
    except (AttributeError, OSError, ValueError):
        pass
    return None


def select_mlx_profile(
    requested_seq_len: int, mem_bytes: int | None = None
) -> dict[str, Any]:
    """Select bounded Apple Silicon unified-memory LoRA parameters."""
    detected = _probe_unified_memory_bytes() if mem_bytes is None else mem_bytes
    gib = (detected / (1024**3)) if detected else 16.0
    if gib < 16.0:
        return {
            "preset": "apple-uma-8gb",
            "num_layers": 8,
            "batch_size": 1,
            "max_seq_len": min(requested_seq_len, 1024),
            "grad_checkpoint": True,
        }
    if gib < 32.0:
        return {
            "preset": "apple-uma-16gb",
            "num_layers": 16,
            "batch_size": 1,
            "max_seq_len": min(requested_seq_len, 2048),
            "grad_checkpoint": True,
        }
    return {
        "preset": "apple-uma-32gb+",
        "num_layers": 24,
        "batch_size": 2,
        "max_seq_len": requested_seq_len,
        "grad_checkpoint": True,
    }


def _read_mlx_chat_rows(jsonl_path: Path) -> list[str]:
    rows: list[str] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict) or not isinstance(
                parsed.get("messages"), list
            ):
                raise TypeError(f"{jsonl_path} contains row without `messages` list")
            rows.append(
                json.dumps({"messages": parsed["messages"]}, ensure_ascii=False)
            )
    return rows


def stage_mlx_chat_dataset(
    sft_jsonl: Path, data_dir: Path, *, val_jsonl: Path | None = None
) -> tuple[int, int]:
    """Split `train_sft.jsonl` (`{"messages": ...}`) into MLX `train.jsonl` + `valid.jsonl`."""
    rows = _read_mlx_chat_rows(sft_jsonl)
    if not rows:
        raise ValueError(f"{sft_jsonl} contains zero training examples")

    data_dir.mkdir(parents=True, exist_ok=True)
    if val_jsonl is not None:
        val_rows = _read_mlx_chat_rows(val_jsonl)
        if not val_rows:
            raise ValueError(f"{val_jsonl} contains zero validation examples")
        train_rows = rows
        valid_rows = val_rows
    elif len(rows) <= 2:
        train_rows = rows
        valid_rows = [rows[-1]]
    else:
        val_count = max(1, len(rows) // 20)
        train_rows = rows[:-val_count]
        valid_rows = rows[-val_count:]

    (data_dir / "train.jsonl").write_text(
        "\n".join(train_rows) + "\n", encoding="utf-8"
    )
    (data_dir / "valid.jsonl").write_text(
        "\n".join(valid_rows) + "\n", encoding="utf-8"
    )
    return len(train_rows), len(valid_rows)


def stage_dpo_chosen_dataset(dpo_jsonl: Path, data_dir: Path) -> tuple[int, int]:
    """Stage verified `#3298` DPO winners as low-LR adapter continuation rows for `mlx_lm`."""
    rows: list[str] = []
    with dpo_jsonl.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict):
                continue
            prompt_msgs = parsed.get("prompt_messages")
            chosen = parsed.get("chosen")
            if (
                isinstance(prompt_msgs, list)
                and isinstance(chosen, str)
                and chosen.strip()
            ):
                msgs = [*prompt_msgs, {"role": "assistant", "content": chosen}]
                rows.append(json.dumps({"messages": msgs}, ensure_ascii=False))
    if not rows:
        return 0, 0

    data_dir.mkdir(parents=True, exist_ok=True)
    valid_rows = [rows[-1]] if len(rows) <= 2 else rows[-max(1, len(rows) // 20) :]
    train_rows = rows if len(rows) <= 2 else rows[: -max(1, len(rows) // 20)]
    (data_dir / "train.jsonl").write_text(
        "\n".join(train_rows) + "\n", encoding="utf-8"
    )
    (data_dir / "valid.jsonl").write_text(
        "\n".join(valid_rows) + "\n", encoding="utf-8"
    )
    return len(train_rows), len(valid_rows)


def build_mlx_lora_config(
    *,
    base_model: str,
    data_dir: Path,
    adapter_dir: Path,
    train_examples: int,
    valid_examples: int | None = None,
    epochs: int,
    learning_rate: float,
    lora_r: int,
    lora_alpha: int,
    profile: dict[str, Any],
    resume_adapter_file: Path | None = None,
    save_every: int | None = None,
) -> dict[str, Any]:
    """Build a YAML-1.2-compatible JSON config dictionary for `mlx_lm` LoRA training."""
    val_count = train_examples if valid_examples is None else valid_examples
    smaller_split = max(1, min(train_examples, val_count))
    batch_size = max(1, min(int(profile["batch_size"]), smaller_split))
    val_batches = min(4, max(1, val_count // batch_size))
    iters = max(4, math.ceil((train_examples * max(1, epochs)) / max(1, batch_size)))
    scale = round(float(lora_alpha) / float(max(1, lora_r)), 4)
    effective_save_every = (
        int(save_every)
        if isinstance(save_every, int) and save_every > 0
        else max(10, iters)
    )
    cfg: dict[str, Any] = {
        "model": base_model,
        "train": True,
        "fine_tune_type": "lora",
        "data": str(data_dir),
        "seed": 42,
        "num_layers": int(profile["num_layers"]),
        "batch_size": batch_size,
        "iters": iters,
        "val_batches": val_batches,
        "learning_rate": float(learning_rate),
        "steps_per_report": 5,
        "steps_per_eval": max(10, iters),
        "save_every": effective_save_every,
        "adapter_path": str(adapter_dir),
        "max_seq_length": int(profile["max_seq_len"]),
        "grad_checkpoint": bool(profile["grad_checkpoint"]),
        "mask_prompt": True,
        "lora_parameters": {
            "rank": int(lora_r),
            "dropout": 0.05,
            "scale": scale,
        },
    }
    if resume_adapter_file is not None:
        cfg["resume_adapter_file"] = str(resume_adapter_file)
    return cfg


_MISSING_MODULE_RE = re.compile(
    r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]"
)
_MLX_ITER_RE = re.compile(r"Iter\s+(\d+):\s+Train loss\s+([0-9]+(?:\.[0-9]+)?)")
_MLX_TOKENS_SEC_RE = re.compile(r"Tokens/sec\s+([0-9]+(?:\.[0-9]+)?)")
_MLX_PEAK_MEM_GB_RE = re.compile(
    r"peak(?:\s+mem(?:ory)?)?[:\s]+([0-9]+(?:\.[0-9]+)?)\s*GB", re.IGNORECASE
)


def _emit_progress(
    stage: str,
    *,
    completed: int | None = None,
    total: int | None = None,
    loss: float | None = None,
    message: str | None = None,
) -> None:
    payload: dict[str, Any] = {"stage": stage}
    if completed is not None:
        payload["completed"] = completed
    if total is not None:
        payload["total"] = total
    if loss is not None:
        payload["loss"] = loss
    if message:
        payload["message"] = message
    print(
        f"MESH_DISTILL_PROGRESS:{json.dumps(payload, separators=(',', ':'))}",
        flush=True,
    )


def _run_mlx_subprocess(
    cmd: list[str],
    *,
    progress_stage: str | None = None,
    total_iters: int | None = None,
    telemetry: dict[str, Any] | None = None,
) -> int:
    missing_mod: str | None = None
    with subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stderr.write(line)
            sys.stderr.flush()
            match = _MISSING_MODULE_RE.search(line)
            if match is not None:
                missing_mod = match.group(1)
            if telemetry is not None:
                tps_match = _MLX_TOKENS_SEC_RE.search(line)
                if tps_match is not None:
                    tps = float(tps_match.group(1))
                    if math.isfinite(tps) and tps > 0.0:
                        samples: list[float] = telemetry.setdefault(
                            "tokens_per_sec_samples", []
                        )
                        samples.append(tps)
                mem_match = _MLX_PEAK_MEM_GB_RE.search(line)
                if mem_match is not None:
                    gb = float(mem_match.group(1))
                    if math.isfinite(gb) and gb > 0.0:
                        # mlx_lm divides peak bytes by 1e9 (decimal GB); convert to MiB.
                        mib = round(gb * 1_000_000_000.0 / (1024.0 * 1024.0))
                        prev_mib = telemetry.get("peak_mem_mib", 0)
                        if mib > prev_mib:
                            telemetry["peak_mem_mib"] = mib
            if progress_stage is not None:
                iter_match = _MLX_ITER_RE.search(line)
                if iter_match is not None:
                    step = int(iter_match.group(1))
                    loss_val = float(iter_match.group(2))
                    _emit_progress(
                        progress_stage,
                        completed=step,
                        total=total_iters,
                        loss=loss_val,
                        message=f"iter {step}/{total_iters}"
                        if total_iters
                        else f"iter {step}",
                    )
        rc = proc.wait()
    if rc != 0 and missing_mod is not None:
        raise ModuleNotFoundError(f"No module named '{missing_mod}'", name=missing_mod)
    return rc


def _mlx_module_cmd(subcommand: str) -> list[str]:
    if importlib.util.find_spec(f"mlx_lm.{subcommand}") is not None:
        return [sys.executable, "-m", f"mlx_lm.{subcommand}"]
    return [sys.executable, "-m", "mlx_lm", subcommand]


def run_mlx_lora(
    config_path: Path,
    *,
    progress_stage: str | None = None,
    total_iters: int | None = None,
    telemetry: dict[str, Any] | None = None,
) -> int:
    cmd = [*_mlx_module_cmd("lora"), "--config", str(config_path)]
    return _run_mlx_subprocess(
        cmd,
        progress_stage=progress_stage,
        total_iters=total_iters,
        telemetry=telemetry,
    )


def run_mlx_fuse(base_model: str, adapter_dir: Path, fused_dir: Path) -> int:
    fused_dir.parent.mkdir(parents=True, exist_ok=True)
    if fused_dir.exists():
        shutil.rmtree(fused_dir)
    cmd = [
        *_mlx_module_cmd("fuse"),
        "--model",
        base_model,
        "--adapter-path",
        str(adapter_dir),
        "--save-path",
        str(fused_dir),
        "--de-quantize",
    ]
    return _run_mlx_subprocess(cmd)


def _ensure_compat_adapter_filenames(adapter_dir: Path) -> None:
    mlx_weights = adapter_dir / "adapters.safetensors"
    peft_weights = adapter_dir / "adapter_model.safetensors"
    if mlx_weights.is_file() and not peft_weights.exists():
        shutil.copy2(mlx_weights, peft_weights)
    elif peft_weights.is_file() and not mlx_weights.exists():
        shutil.copy2(peft_weights, mlx_weights)


def _write_json_atomic_fsync(dest: Path, payload: dict[str, Any]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(dest)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _matches_in_progress_stage(stage_dir: Path, expected_digest: str) -> bool:
    marker = stage_dir / "in_progress_stage.json"
    if marker.is_symlink() or not marker.is_file():
        return False
    try:
        parsed = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(parsed, dict) and parsed.get("spec_sha256") == expected_digest


_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _is_valid_safetensors_file(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        size = path.stat().st_size
        if size < 10:
            return False
        with path.open("rb") as fh:
            header_len = int.from_bytes(fh.read(8), "little")
            if (
                header_len == 0
                or header_len > 16 * 1024 * 1024
                or 8 + header_len > size
            ):
                return False
            header_raw = fh.read(header_len)
        header = json.loads(header_raw.decode("utf-8"))
        if not isinstance(header, dict):
            return False
        data_len = size - (8 + header_len)
        tensor_count = 0
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(meta, dict):
                return False
            offsets = meta.get("data_offsets")
            dtype = meta.get("dtype")
            shape = meta.get("shape")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(
                    isinstance(v, int) and not isinstance(v, bool) for v in offsets
                )
                or not isinstance(dtype, str)
                or dtype not in _SAFETENSORS_DTYPE_BYTES
                or not isinstance(shape, list)
                or not all(
                    isinstance(d, int) and not isinstance(d, bool) and d >= 0
                    for d in shape
                )
            ):
                return False
            start, end = offsets[0], offsets[1]
            if start < 0 or end < start or end > data_len:
                return False
            expected_bytes = _SAFETENSORS_DTYPE_BYTES[dtype]
            for dim in shape:
                expected_bytes *= dim
            if end - start != expected_bytes:
                return False
            tensor_count += 1
        return tensor_count > 0
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False


def _resolve_mlx_model_source(base_model: str, base_model_revision: str | None) -> str:
    if not base_model_revision:
        return base_model
    if Path(base_model).exists():
        raise RuntimeError(
            f"base_model_revision '{base_model_revision}' cannot be enforced on local path '{base_model}'"
        )
    try:
        from huggingface_hub import (  # pyright: ignore[reportMissingImports]
            snapshot_download,
        )
    except ImportError as exc:
        raise RuntimeError(
            f"base_model_revision '{base_model_revision}' requires huggingface_hub.snapshot_download for MLX"
        ) from exc
    return str(snapshot_download(repo_id=base_model, revision=base_model_revision))


def _write_mlx_worker_metrics(
    out_dir: Path,
    elapsed_secs: float,
    *,
    max_seq_len: int,
    train_sft_sha256: str,
    val_sft_sha256: str | None = None,
    train_dpo_sha256: str | None = None,
    tokens_per_sec: float | None = None,
    peak_mem_mib: int | None = None,
) -> None:
    versions: dict[str, str] = {}
    for pkg in ("mlx", "mlx-lm"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    metrics: dict[str, Any] = {
        "trainer_versions": versions,
        "elapsed_secs": round(elapsed_secs, 2),
        "seed": 42,
        "max_seq_len": max_seq_len,
    }
    if train_sft_sha256:
        metrics["train_sft_sha256"] = train_sft_sha256
    if val_sft_sha256:
        metrics["val_sft_sha256"] = val_sft_sha256
    if train_dpo_sha256:
        metrics["train_dpo_sha256"] = train_dpo_sha256
    if (
        tokens_per_sec is not None
        and math.isfinite(tokens_per_sec)
        and tokens_per_sec > 0.0
    ):
        metrics["tokens_per_sec"] = round(tokens_per_sec, 2)
    if peak_mem_mib is not None and peak_mem_mib > 0:
        metrics["peak_mem_mib"] = peak_mem_mib
    try:
        _write_json_atomic_fsync(out_dir / "worker-metrics.json", metrics)
    except OSError as exc:
        print(f"warning: failed writing worker-metrics.json: {exc}", file=sys.stderr)


def run_worker_job(envelope: dict[str, Any]) -> None:
    t0 = time.monotonic()
    job_id = str(envelope.get("job_id") or "")
    spec = envelope["spec"]
    base_model = str(spec["base_model"])
    base_model_revision = spec.get("base_model_revision")
    resolved_model = _resolve_mlx_model_source(
        base_model, str(base_model_revision) if base_model_revision else None
    )
    profile = select_mlx_profile(int(spec["max_seq_len"]))
    sft_path = Path(spec["train_sft_path"])
    val_sft_raw = spec.get("val_sft_path")
    val_sft_path: Path | None = None
    if val_sft_raw:
        val_sft_path = Path(val_sft_raw)
        if val_sft_path.is_symlink() or not val_sft_path.is_file():
            raise FileNotFoundError(
                f"val_sft_path does not exist or is not a regular file: {val_sft_path}"
            )
    dpo_path_raw = spec.get("train_dpo_path")
    ckpt_steps = spec.get("checkpoint_interval_steps")
    save_every = (
        ckpt_steps
        if isinstance(ckpt_steps, int)
        and not isinstance(ckpt_steps, bool)
        and ckpt_steps > 0
        else None
    )
    out_dir = Path(spec["output_dir"])
    sft_dir = out_dir / "sft"
    sft_adapter = sft_dir / "adapter"
    train_sft_sha256 = _sha256_file(sft_path) if sft_path.is_file() else ""
    val_sft_sha256 = _sha256_file(val_sft_path) if val_sft_path is not None else ""
    train_dpo_sha256: str | None = None
    mlx_telemetry: dict[str, Any] = {}

    sft_digest = _spec_digest(
        {
            "backend": "mlx-lora",
            "job_id": job_id,
            "stage": "sft",
            "base_model": base_model,
            "base_model_revision": base_model_revision,
            "preset": profile["preset"],
            "train_sft_sha256": train_sft_sha256,
            "val_sft_sha256": val_sft_sha256,
            "max_seq_len": profile["max_seq_len"],
            "lora_r": spec["lora_r"],
            "lora_alpha": spec["lora_alpha"],
            "learning_rate": spec["learning_rate"],
            "sft_epochs": spec["sft_epochs"],
        }
    )

    if not _adapter_matches_spec(sft_adapter, sft_digest):
        can_resume_mid_stage = (
            _matches_in_progress_stage(sft_dir, sft_digest)
            and not (sft_adapter / "worker_stage.json").exists()
        )
        partial_resume = (
            adapter_resume_path(sft_adapter)
            if (can_resume_mid_stage and sft_adapter.is_dir())
            else None
        )
        if (
            not can_resume_mid_stage or partial_resume is None
        ) and sft_adapter.exists():
            shutil.rmtree(sft_adapter)
        _write_json_atomic_fsync(
            sft_dir / "in_progress_stage.json", {"spec_sha256": sft_digest}
        )
        sft_data_dir = sft_dir / "mlx_data"
        train_count, valid_count = stage_mlx_chat_dataset(
            sft_path, sft_data_dir, val_jsonl=val_sft_path
        )
        sft_adapter.mkdir(parents=True, exist_ok=True)
        cfg = build_mlx_lora_config(
            base_model=resolved_model,
            data_dir=sft_data_dir,
            adapter_dir=sft_adapter,
            train_examples=train_count,
            valid_examples=valid_count,
            epochs=int(spec["sft_epochs"]),
            learning_rate=float(spec["learning_rate"]),
            lora_r=int(spec["lora_r"]),
            lora_alpha=int(spec["lora_alpha"]),
            profile=profile,
            resume_adapter_file=partial_resume,
            save_every=save_every,
        )
        cfg_path = sft_dir / "mlx_lora_config.yaml"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        sft_iters = int(cfg["iters"])
        _emit_progress(
            "sft",
            completed=0,
            total=sft_iters,
            message=f"starting MLX SFT ({profile['preset']})",
        )
        sft_stage_tel: dict[str, Any] = {}
        sft_rc = run_mlx_lora(
            cfg_path,
            progress_stage="sft",
            total_iters=sft_iters,
            telemetry=sft_stage_tel,
        )
        if sft_rc != 0:
            raise RuntimeError(f"mlx_lm lora SFT exited with {sft_rc}")
        _ensure_compat_adapter_filenames(sft_adapter)
        if (
            _adapter_weights_file(sft_adapter) is None
            or not (sft_adapter / "adapter_config.json").is_file()
        ):
            raise RuntimeError(
                f"mlx_lm lora produced incomplete adapter at {sft_adapter}"
            )
        _write_stage_stamp(sft_adapter, sft_digest, telemetry=sft_stage_tel)
        _merge_stage_stamp_telemetry(sft_adapter, mlx_telemetry)
        (sft_dir / "in_progress_stage.json").unlink(missing_ok=True)
    else:
        _merge_stage_stamp_telemetry(sft_adapter, mlx_telemetry)
        _emit_progress("sft", message="resumed cached MLX SFT adapter")

    final_adapter = sft_adapter
    if dpo_path_raw:
        dpo_path = Path(dpo_path_raw)
        if dpo_path.is_file() and dpo_path.stat().st_size > 0:
            dpo_dir = out_dir / "dpo"
            dpo_adapter = dpo_dir / "adapter"
            sft_weights = _adapter_weights_file(sft_adapter)
            train_dpo_sha256 = _sha256_file(dpo_path)
            dpo_digest = _spec_digest(
                {
                    "backend": "mlx-lora",
                    "job_id": job_id,
                    "stage": "dpo",
                    "sft_spec_sha256": sft_digest,
                    "sft_adapter_weights_sha256": _sha256_file(sft_weights)
                    if sft_weights is not None
                    else "",
                    "train_dpo_sha256": train_dpo_sha256,
                    "max_seq_len": profile["max_seq_len"],
                    "dpo_learning_rate": spec["dpo_learning_rate"],
                    "dpo_epochs": spec["dpo_epochs"],
                }
            )
            if not _adapter_matches_spec(dpo_adapter, dpo_digest):
                if dpo_adapter.exists():
                    shutil.rmtree(dpo_adapter)
                dpo_data_dir = dpo_dir / "mlx_data"
                pair_count, dpo_val_count = stage_dpo_chosen_dataset(
                    dpo_path, dpo_data_dir
                )
                if pair_count > 0:
                    dpo_adapter.mkdir(parents=True, exist_ok=True)
                    resume_weights = adapter_resume_path(sft_adapter)
                    dpo_cfg = build_mlx_lora_config(
                        base_model=resolved_model,
                        data_dir=dpo_data_dir,
                        adapter_dir=dpo_adapter,
                        train_examples=pair_count,
                        valid_examples=dpo_val_count,
                        epochs=int(spec["dpo_epochs"]),
                        learning_rate=float(spec["dpo_learning_rate"]),
                        lora_r=int(spec["lora_r"]),
                        lora_alpha=int(spec["lora_alpha"]),
                        profile=profile,
                        resume_adapter_file=resume_weights,
                    )
                    dpo_cfg_path = dpo_dir / "mlx_dpo_config.yaml"
                    dpo_cfg_path.write_text(
                        json.dumps(dpo_cfg, indent=2) + "\n", encoding="utf-8"
                    )
                    dpo_iters = int(dpo_cfg["iters"])
                    _emit_progress(
                        "dpo",
                        completed=0,
                        total=dpo_iters,
                        message="starting MLX preference refinement",
                    )
                    dpo_stage_tel: dict[str, Any] = {}
                    dpo_rc = run_mlx_lora(
                        dpo_cfg_path,
                        progress_stage="dpo",
                        total_iters=dpo_iters,
                        telemetry=dpo_stage_tel,
                    )
                    if dpo_rc != 0:
                        raise RuntimeError(
                            f"mlx_lm preference refinement exited with {dpo_rc}"
                        )
                    _ensure_compat_adapter_filenames(dpo_adapter)
                    if (
                        _adapter_weights_file(dpo_adapter) is None
                        or not (dpo_adapter / "adapter_config.json").is_file()
                    ):
                        raise RuntimeError(
                            f"mlx_lm preference stage produced incomplete adapter at {dpo_adapter}"
                        )
                    _write_stage_stamp(dpo_adapter, dpo_digest, telemetry=dpo_stage_tel)
                    _merge_stage_stamp_telemetry(dpo_adapter, mlx_telemetry)
                    final_adapter = dpo_adapter
            else:
                _merge_stage_stamp_telemetry(dpo_adapter, mlx_telemetry)
                _emit_progress("dpo", message="resumed cached MLX DPO adapter")
                final_adapter = dpo_adapter
    elif (out_dir / "dpo").exists():
        shutil.rmtree(out_dir / "dpo")

    fused_dir = out_dir / "export" / "fused-safetensors"
    _emit_progress(
        "fuse", completed=0, total=1, message="fusing MLX adapter to SafeTensors"
    )
    fuse_rc = run_mlx_fuse(resolved_model, final_adapter, fused_dir)
    if fuse_rc != 0:
        raise RuntimeError(f"mlx_lm fuse exited with {fuse_rc}")
    _emit_progress("fuse", completed=1, total=1, message="fused SafeTensors ready")
    export_dir = out_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    sel_tmp = export_dir / f".selected_adapter.{os.getpid()}.tmp"
    sel_tmp.write_text(
        json.dumps({"job_id": job_id, "adapter_dir": str(final_adapter)}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    sel_tmp.replace(export_dir / "selected_adapter.json")
    tps_samples: list[float] = mlx_telemetry.get("tokens_per_sec_samples", [])
    mean_tps = sum(tps_samples) / len(tps_samples) if tps_samples else None
    peak_mem_mib = mlx_telemetry.get("peak_mem_mib")
    _write_mlx_worker_metrics(
        out_dir,
        time.monotonic() - t0,
        max_seq_len=int(profile["max_seq_len"]),
        train_sft_sha256=train_sft_sha256,
        val_sft_sha256=val_sft_sha256 or None,
        train_dpo_sha256=train_dpo_sha256,
        tokens_per_sec=mean_tps,
        peak_mem_mib=peak_mem_mib if isinstance(peak_mem_mib, int) else None,
    )


def adapter_resume_path(adapter_dir: Path) -> Path | None:
    if not adapter_dir.is_dir() or adapter_dir.is_symlink():
        return None
    cand = adapter_dir / "adapters.safetensors"
    if _is_valid_safetensors_file(cand):
        return cand
    numbered: list[tuple[int, Path]] = []
    for entry in adapter_dir.iterdir():
        if entry.name.endswith("_adapters.safetensors"):
            prefix = entry.name.removesuffix("_adapters.safetensors")
            if prefix.isdigit():
                numbered.append((int(prefix), entry))
    numbered.sort(key=lambda item: item[0], reverse=True)
    for _step, entry in numbered:
        if _is_valid_safetensors_file(entry):
            return entry
    fallback = _adapter_weights_file(adapter_dir)
    if fallback is not None and _is_valid_safetensors_file(fallback):
        return fallback
    return None


def main() -> int:
    line = sys.stdin.readline()
    if not line.strip():
        print("missing worker job envelope on stdin", file=sys.stderr)
        return 2
    try:
        envelope = json.loads(line)
    except json.JSONDecodeError as exc:
        print(f"invalid worker job envelope JSON: {exc}", file=sys.stderr)
        return 2
    if not isinstance(envelope, dict) or not isinstance(envelope.get("spec"), dict):
        print(
            "worker job envelope must be an object with a `spec` dict", file=sys.stderr
        )
        return 2
    try:
        run_worker_job(envelope)
    except ModuleNotFoundError as exc:
        missing = exc.name or str(exc)
        print(
            f"missing Python dependency '{missing}'; run 'mesh-distill setup-worker --backend mlx' "
            f"to install into the managed venv (and point worker_python to it if customized), "
            f"or install '{missing}' into the configured worker_python",
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
