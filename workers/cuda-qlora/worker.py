#!/usr/bin/env python3
"""Process-isolated GPU QLoRA SFT + #3298 DPO + SafeTensors fusion worker.

Spawned on demand by `mesh-distill`'s Rust `TrainerSupervisor` in its own Unix process
group (`process_group(0)`). When local Mesh-LLM inference begins, the Rust supervisor
sends SIGKILL to the process group and reaps it synchronously so 100% of VRAM and CUDA
driver context are reclaimed immediately (`0 MB` idle GPU memory).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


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
    os.environ["MESH_DISTILL_PROGRESS"] = "1"
    gate0_src = _repo_gate0_src()
    if gate0_src.is_dir():
        sys.path.insert(0, str(gate0_src))

    from mesh_moa_distill import fuse_and_export, train_dpo, train_lora  # type: ignore[import-not-found]

    job_id = str(envelope.get("job_id") or "")
    spec = envelope["spec"]
    base_model = str(spec["base_model"])
    preset = _select_preset()
    sft_path = Path(spec["train_sft_path"])
    dpo_path_raw = spec.get("train_dpo_path")
    out_dir = Path(spec["output_dir"])
    sft_dir = out_dir / "sft"
    sft_adapter = sft_dir / "adapter"

    sft_digest = _spec_digest(
        {
            "job_id": job_id,
            "stage": "sft",
            "base_model": base_model,
            "preset": preset,
            "train_sft_sha256": _sha256_file(sft_path) if sft_path.is_file() else "",
            "max_seq_len": spec["max_seq_len"],
            "lora_r": spec["lora_r"],
            "lora_alpha": spec["lora_alpha"],
            "learning_rate": spec["learning_rate"],
            "sft_epochs": spec["sft_epochs"],
        }
    )

    if not _adapter_matches_spec(sft_adapter, sft_digest):
        _emit_progress("sft", completed=0, message=f"starting SFT ({preset})")
        if sft_adapter.exists():
            shutil.rmtree(sft_adapter)
        sft_rc = train_lora.main(
            [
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
        )
        if sft_rc != 0:
            raise RuntimeError(f"train_lora exited with {sft_rc}")
        if sft_adapter.is_dir():
            _write_stage_stamp(sft_adapter, sft_digest)
    else:
        _emit_progress("sft", message="resumed cached SFT adapter")

    final_adapter = sft_adapter
    if dpo_path_raw:
        dpo_path = Path(dpo_path_raw)
        if dpo_path.is_file() and dpo_path.stat().st_size > 0:
            dpo_dir = out_dir / "dpo"
            dpo_adapter = dpo_dir / "adapter"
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
                    "train_dpo_sha256": _sha256_file(dpo_path),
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
                dpo_rc = train_dpo.main(
                    [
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
                )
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
    fuse_rc = fuse_and_export.main(
        [
            "--base-model",
            base_model,
            "--adapter-dir",
            str(final_adapter),
            "--work-dir",
            str(out_dir / "export"),
            "--skip-quantize",
        ]
    )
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
