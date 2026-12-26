#!/usr/bin/env python3
"""Process-isolated GPU QLoRA SFT + #3298 DPO + SafeTensors fusion worker.

Spawned on demand by `mesh-distill`'s Rust `TrainerSupervisor` in its own Unix process
group (`process_group(0)`). When local Mesh-LLM inference begins, the Rust supervisor
sends SIGKILL to the process group and reaps it synchronously so 100% of VRAM and CUDA
driver context are reclaimed immediately (`0 MB` idle GPU memory).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any


def _is_valid_hf_checkpoint(entry: Path) -> bool:
    if entry.is_symlink() or not entry.is_dir():
        return False
    state_file = entry / "trainer_state.json"
    if state_file.is_symlink() or not state_file.is_file():
        return False
    try:
        parsed = json.loads(state_file.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            return False
    except (OSError, json.JSONDecodeError):
        return False
    required = ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt")
    for name in required:
        p = entry / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size == 0:
            return False
    return True


def _latest_hf_checkpoint(stage_dir: Path) -> Path | None:
    if not stage_dir.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for entry in stage_dir.iterdir():
        if (
            entry.is_symlink()
            or not entry.is_dir()
            or not entry.name.startswith("checkpoint-")
        ):
            continue
        suffix = entry.name.removeprefix("checkpoint-")
        if suffix.isdigit():
            candidates.append((int(suffix), entry))
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _step, entry in candidates:
        if _is_valid_hf_checkpoint(entry):
            return entry
        # Remove SIGKILL-truncated newer checkpoint so it does not poison future resumes.
        shutil.rmtree(entry, ignore_errors=True)
    return None


def _matches_in_progress_stage(stage_dir: Path, expected_digest: str) -> bool:
    marker = stage_dir / "in_progress_stage.json"
    if marker.is_symlink() or not marker.is_file():
        return False
    try:
        parsed = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(parsed, dict) and parsed.get("spec_sha256") == expected_digest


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


def _collect_trainer_versions(names: tuple[str, ...]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in names:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _write_worker_metrics(
    out_dir: Path,
    elapsed_secs: float,
    *,
    max_seq_len: int,
    train_sft_sha256: str,
    val_sft_sha256: str | None = None,
    train_dpo_sha256: str | None = None,
) -> None:
    metrics: dict[str, Any] = {
        "trainer_versions": _collect_trainer_versions(
            ("torch", "transformers", "peft", "trl", "bitsandbytes")
        ),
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
    peak_vram: float = 0.0
    stage_tps: list[float] = []
    stage_tokens: list[tuple[int, float]] = []
    all_stages_have_token_counts = True
    stage_configs = [out_dir / "sft" / "run_config.json"]
    if train_dpo_sha256:
        stage_configs.append(out_dir / "dpo" / "dpo_config.json")
    for cfg_path in stage_configs:
        if cfg_path.is_symlink() or not cfg_path.is_file():
            continue
        try:
            parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                continue
            tel = (
                parsed.get("telemetry")
                if isinstance(parsed.get("telemetry"), dict)
                else parsed
            )
            if not isinstance(tel, dict):
                continue
            vram = tel.get("peak_vram_mib")
            if (
                isinstance(vram, (int, float))
                and not isinstance(vram, bool)
                and math.isfinite(vram)
                and vram > peak_vram
            ):
                peak_vram = float(vram)
            tps = tel.get("tokens_per_sec")
            if (
                isinstance(tps, (int, float))
                and not isinstance(tps, bool)
                and math.isfinite(tps)
                and tps > 0.0
            ):
                stage_tps.append(float(tps))
                toks = tel.get("trained_tokens")
                wall = tel.get("wall_seconds")
                if (
                    isinstance(toks, int)
                    and not isinstance(toks, bool)
                    and toks > 0
                    and isinstance(wall, (int, float))
                    and not isinstance(wall, bool)
                    and math.isfinite(wall)
                    and wall > 0.0
                ):
                    stage_tokens.append((toks, float(wall)))
                else:
                    all_stages_have_token_counts = False
        except (OSError, json.JSONDecodeError):
            pass
    if peak_vram > 0.0:
        metrics["peak_mem_mib"] = round(peak_vram)
    if stage_tps:
        if all_stages_have_token_counts and len(stage_tokens) == len(stage_tps):
            total_toks = sum(toks for toks, _ in stage_tokens)
            total_wall = sum(wall for _, wall in stage_tokens)
            if total_wall > 0.0:
                metrics["tokens_per_sec"] = round(total_toks / total_wall, 2)
        else:
            metrics["tokens_per_sec"] = round(sum(stage_tps) / len(stage_tps), 2)
    try:
        _write_json_atomic_fsync(out_dir / "worker-metrics.json", metrics)
    except OSError as exc:
        print(f"warning: failed writing worker-metrics.json: {exc}", file=sys.stderr)


def _repo_gate0_src() -> Path:
    return Path(__file__).resolve().parents[2] / "benchmarks" / "gate0" / "src"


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


def _adapter_matches_spec(adapter_dir: Path, expected_digest: str) -> bool:
    required = (
        "adapter_model.safetensors",
        "adapter_config.json",
        "tokenizer_config.json",
    )
    if not all((adapter_dir / name).is_file() for name in required):
        return False
    stamp_path = adapter_dir / "worker_stage.json"
    if not stamp_path.is_file():
        return False
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(stamp, dict) and stamp.get("spec_sha256") == expected_digest


def _write_stage_stamp(adapter_dir: Path, spec_sha256: str) -> None:
    stamp_path = adapter_dir / "worker_stage.json"
    tmp_path = adapter_dir / f".worker_stage.{os.getpid()}.tmp"
    tmp_path.write_text(
        json.dumps({"spec_sha256": spec_sha256}, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(stamp_path)


def _select_preset() -> str:
    if Path("/etc/nv_tegra_release").is_file():
        return "orin-nano-8gb"
    try:
        import torch  # pyright: ignore[reportMissingImports]

        if torch.cuda.is_available():
            total_bytes = torch.cuda.get_device_properties(0).total_memory
            if total_bytes < 16 * 1024 * 1024 * 1024:
                return "orin-nano-8gb"
    except (ImportError, RuntimeError, AttributeError):
        return "cloud-24gb"
    return "cloud-24gb"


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


def run_worker_job(envelope: dict[str, Any]) -> None:
    t0 = time.monotonic()
    os.environ["MESH_DISTILL_PROGRESS"] = "1"
    gate0_src = _repo_gate0_src()
    if gate0_src.is_dir():
        sys.path.insert(0, str(gate0_src))

    from mesh_moa_distill import fuse_and_export, train_dpo, train_lora  # type: ignore[import-not-found]

    job_id = str(envelope.get("job_id") or "")
    spec = envelope["spec"]
    base_model = str(spec["base_model"])
    base_model_revision = spec.get("base_model_revision")
    preset = _select_preset()
    sft_path = Path(spec["train_sft_path"])
    val_sft_raw = spec.get("val_sft_path")
    dpo_path_raw = spec.get("train_dpo_path")
    ckpt_steps = spec.get("checkpoint_interval_steps")
    out_dir = Path(spec["output_dir"])
    sft_dir = out_dir / "sft"
    sft_adapter = sft_dir / "adapter"

    val_sft_path: Path | None = None
    if val_sft_raw:
        val_sft_path = Path(val_sft_raw)
        if val_sft_path.is_symlink() or not val_sft_path.is_file():
            raise FileNotFoundError(
                f"val_sft_path does not exist or is not a regular file: {val_sft_path}"
            )

    train_sft_sha256 = _sha256_file(sft_path) if sft_path.is_file() else ""
    val_sft_sha256 = _sha256_file(val_sft_path) if val_sft_path is not None else ""
    train_dpo_sha256: str | None = None

    sft_digest = _spec_digest(
        {
            "job_id": job_id,
            "stage": "sft",
            "base_model": base_model,
            "base_model_revision": base_model_revision,
            "preset": preset,
            "train_sft_sha256": train_sft_sha256,
            "val_sft_sha256": val_sft_sha256,
            "max_seq_len": spec["max_seq_len"],
            "lora_r": spec["lora_r"],
            "lora_alpha": spec["lora_alpha"],
            "learning_rate": spec["learning_rate"],
            "sft_epochs": spec["sft_epochs"],
        }
    )

    if not _adapter_matches_spec(sft_adapter, sft_digest):
        _emit_progress("sft", completed=0, message=f"starting SFT ({preset})")
        can_resume_mid_stage = (
            _matches_in_progress_stage(sft_dir, sft_digest)
            and not (sft_adapter / "worker_stage.json").exists()
        )
        if sft_adapter.exists():
            shutil.rmtree(sft_adapter)
        if not can_resume_mid_stage and sft_dir.is_dir():
            for ckpt in sft_dir.glob("checkpoint-*"):
                if ckpt.is_dir() and not ckpt.is_symlink():
                    shutil.rmtree(ckpt)
        _write_json_atomic_fsync(
            sft_dir / "in_progress_stage.json", {"spec_sha256": sft_digest}
        )
        sft_argv = [
            "--model",
            base_model,
            "--preset",
            preset,
            "--max-seq-len",
            str(spec["max_seq_len"]),
            "--lora-r",
            str(spec["lora_r"]),
            "--lora-alpha",
            str(spec["lora_alpha"]),
            "--lr",
            str(spec["learning_rate"]),
            "--epochs",
            str(spec["sft_epochs"]),
            "--train-file",
            str(sft_path),
            "--output-dir",
            str(sft_dir),
        ]
        if base_model_revision:
            sft_argv.extend(["--model-revision", str(base_model_revision)])
        if val_sft_path is not None:
            sft_argv.extend(["--eval-file", str(val_sft_path)])
        if (
            isinstance(ckpt_steps, int)
            and not isinstance(ckpt_steps, bool)
            and ckpt_steps > 0
        ):
            sft_argv.extend(["--save-steps", str(ckpt_steps)])
        latest_ckpt = _latest_hf_checkpoint(sft_dir) if can_resume_mid_stage else None
        if latest_ckpt is not None:
            sft_argv.extend(["--resume-from-checkpoint", str(latest_ckpt)])
        sft_rc = train_lora.main(sft_argv)
        if sft_rc != 0:
            raise RuntimeError(f"train_lora exited with {sft_rc}")
        if sft_adapter.is_dir():
            _write_stage_stamp(sft_adapter, sft_digest)
        (sft_dir / "in_progress_stage.json").unlink(missing_ok=True)
    else:
        _emit_progress("sft", message="resumed cached SFT adapter")

    final_adapter = sft_adapter
    if dpo_path_raw:
        dpo_path = Path(dpo_path_raw)
        if dpo_path.is_file() and dpo_path.stat().st_size > 0:
            dpo_dir = out_dir / "dpo"
            dpo_adapter = dpo_dir / "adapter"
            train_dpo_sha256 = _sha256_file(dpo_path)
            dpo_digest = _spec_digest(
                {
                    "job_id": job_id,
                    "stage": "dpo",
                    "sft_spec_sha256": sft_digest,
                    "sft_adapter_weights_sha256": _sha256_file(
                        sft_adapter / "adapter_model.safetensors"
                    )
                    if (sft_adapter / "adapter_model.safetensors").is_file()
                    else "",
                    "train_dpo_sha256": train_dpo_sha256,
                    "max_seq_len": spec["max_seq_len"],
                    "dpo_beta": spec["dpo_beta"],
                    "dpo_learning_rate": spec["dpo_learning_rate"],
                    "dpo_epochs": spec["dpo_epochs"],
                }
            )
            if not _adapter_matches_spec(dpo_adapter, dpo_digest):
                _emit_progress("dpo", completed=0, message="starting DPO refinement")
                if dpo_adapter.exists():
                    shutil.rmtree(dpo_adapter)
                dpo_argv = [
                    "--base-model",
                    base_model,
                    "--sft-adapter-dir",
                    str(final_adapter),
                    "--dpo-file",
                    str(dpo_path),
                    "--output-dir",
                    str(dpo_dir),
                    "--max-seq-len",
                    str(spec["max_seq_len"]),
                    "--beta",
                    str(spec["dpo_beta"]),
                    "--lr",
                    str(spec["dpo_learning_rate"]),
                    "--epochs",
                    str(spec["dpo_epochs"]),
                ]
                if base_model_revision:
                    dpo_argv.extend(["--model-revision", str(base_model_revision)])
                dpo_rc = train_dpo.main(dpo_argv)
                if dpo_rc != 0:
                    raise RuntimeError(f"train_dpo exited with {dpo_rc}")
                if dpo_adapter.is_dir():
                    _write_stage_stamp(dpo_adapter, dpo_digest)
            else:
                _emit_progress("dpo", message="resumed cached DPO adapter")
            final_adapter = dpo_adapter

    _emit_progress(
        "fuse", completed=0, total=1, message="fusing LoRA adapter to SafeTensors"
    )
    fuse_argv = [
        "--base-model",
        base_model,
        "--adapter-dir",
        str(final_adapter),
        "--work-dir",
        str(out_dir / "export"),
        "--skip-quantize",
    ]
    if base_model_revision:
        fuse_argv.extend(["--model-revision", str(base_model_revision)])
    fuse_rc = fuse_and_export.main(fuse_argv)
    if fuse_rc != 0:
        raise RuntimeError(f"fuse_and_export exited with {fuse_rc}")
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
    _write_worker_metrics(
        out_dir,
        time.monotonic() - t0,
        max_seq_len=int(spec["max_seq_len"]),
        train_sft_sha256=train_sft_sha256,
        val_sft_sha256=val_sft_sha256 or None,
        train_dpo_sha256=train_dpo_sha256,
    )


def main() -> int:
    line = sys.stdin.readline()
    if not line.strip():
        print("missing worker job envelope on stdin", file=sys.stderr)
        return 2
    envelope = json.loads(line)
    try:
        run_worker_job(envelope)
    except ModuleNotFoundError as exc:
        missing = exc.name or str(exc)
        print(
            f"missing Python dependency '{missing}'; run 'mesh-distill setup-worker --backend cuda' "
            f"to install into the managed venv (and point worker_python to it if customized), "
            f"or install '{missing}' into the configured worker_python",
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
