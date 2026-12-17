"""Stage reproducible Hugging Face Dataset & Model cards locally (opt-in upload only)."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, cast

from .grade import evaluate_go_no_go, format_comparison, load_tasks, validate_matched_cohorts
from .schema import normalize_prompt

SAFE_ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
)


def _basename(value: Any) -> Any:
    if isinstance(value, str) and ("/" in value or "\\" in value):
        parts = [p for p in value.replace("\\", "/").split("/") if p]
        return parts[-1] if parts else value
    return value


def _sanitize_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Strip host-local directory prefixes before writing manifest.json to a public bundle."""
    clean = dict(manifest)
    if isinstance(clean.get("capture_files"), list):
        clean["capture_files"] = [_basename(p) for p in clean["capture_files"]]
    if isinstance(clean.get("outputs"), dict):
        clean["outputs"] = {k: _basename(v) for k, v in clean["outputs"].items()}
    if "tasks_file" in clean and clean["tasks_file"] is not None:
        clean["tasks_file"] = _basename(clean["tasks_file"])
    return clean


def _sanitize_config_paths(cfg: dict[str, Any]) -> dict[str, Any]:
    """Replace host-local filesystem paths in training configs with basenames."""
    clean = dict(cfg)
    for key in ("train_file", "eval_file", "output_dir", "sft_adapter_dir", "dpo_file"):
        if key in clean and clean[key] is not None:
            clean[key] = _basename(clean[key])
    return clean


def _check_messages_leakage(jsonl_path: Path, key: str, blocked: set[str]) -> int:
    count = 0
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for msg in row.get(key, []):
                if normalize_prompt(str(msg.get("content", ""))) in blocked:
                    raise ValueError(
                        f"leakage check failed: eval/control prompt found in {jsonl_path}"
                    )
            for field in ("chosen", "rejected"):
                val = row.get(field)
                if isinstance(val, str) and normalize_prompt(val) in blocked:
                    raise ValueError(
                        f"leakage check failed: eval/control content found in {jsonl_path}"
                    )
            count += 1
    return count


def stage_dataset_repo(
    *,
    prepared_dir: Path,
    tasks_path: Path,
    out_dir: Path,
    repo_id: str = "kleinbem/mesh-moa-distill-v0",
    domain_summary: str | None = None,
    capture_note: str | None = None,
) -> Path:
    """Create a clean, leak-verified local Hugging Face dataset staging directory."""
    provenance_path = prepared_dir / "train_provenance.jsonl"
    manifest_path = prepared_dir / "manifest.json"
    if not provenance_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"expected train_provenance.jsonl and manifest.json in {prepared_dir}"
        )

    all_tasks = load_tasks(tasks_path)
    eval_tasks = [t for t in all_tasks if t["split"] == "eval"]
    control_tasks = [t for t in all_tasks if t["split"] == "control"]
    blocked = {normalize_prompt(t["prompt"]) for t in eval_tasks + control_tasks}

    # Snapshot training files into a private temp directory, verify zero holdout leakage on those
    # exact copied bytes, and replace stale optional outputs when publishing into out_dir.
    train_rows: list[dict[str, Any]] = []
    sft_src = prepared_dir / "train_sft.jsonl"
    dpo_src = prepared_dir / "train_dpo.jsonl"
    has_sft = sft_src.is_file()
    has_dpo = dpo_src.is_file()
    dpo_count = 0

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as stage_tmp_raw:
        stage_tmp = Path(stage_tmp_raw)
        prov_copy = stage_tmp / "train_captured.jsonl"
        shutil.copy2(provenance_path, prov_copy)
        with prov_copy.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                for m in row.get("messages", []):
                    if normalize_prompt(str(m.get("content", ""))) in blocked:
                        raise ValueError(
                            f"leakage check failed: eval/control prompt found in {provenance_path}"
                        )
                train_rows.append(row)

        sft_copy = stage_tmp / "train_sft.jsonl"
        if has_sft:
            shutil.copy2(sft_src, sft_copy)
            _check_messages_leakage(sft_copy, "messages", blocked)

        dpo_copy = stage_tmp / "train_dpo.jsonl"
        if has_dpo:
            shutil.copy2(dpo_src, dpo_copy)
            dpo_count = _check_messages_leakage(dpo_copy, "prompt_messages", blocked)

        manifest = _sanitize_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
        prov_copy.replace(out_dir / "train_captured.jsonl")
        if has_sft:
            sft_copy.replace(out_dir / "train_sft.jsonl")
        else:
            (out_dir / "train_sft.jsonl").unlink(missing_ok=True)
        if has_dpo:
            dpo_copy.replace(out_dir / "train_dpo.jsonl")
        else:
            (out_dir / "train_dpo.jsonl").unlink(missing_ok=True)

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    with (out_dir / "eval_tasks.jsonl").open("w", encoding="utf-8") as fh:
        for task in eval_tasks:
            fh.write(json.dumps(task, ensure_ascii=False) + "\n")
    with (out_dir / "control_tasks.jsonl").open("w", encoding="utf-8") as fh:
        for task in control_tasks:
            fh.write(json.dumps(task, ensure_ascii=False) + "\n")

    is_exec_suite = any(t.get("task_type") == "exec" for t in eval_tasks)
    eval_desc = domain_summary or (
        "held-out execution-verified tasks with multi-fixture deterministic grading rubrics"
        if is_exec_suite
        else "held-out Rust/Cargo/Nix/NixOS/jj/systemd diagnosis tasks with deterministic grading rubrics"
    )
    tags = ["mesh-llm", "mixture-of-agents", "distillation"]
    if is_exec_suite:
        tags.extend(["sql", "dpo", "execution-verified"])
    else:
        tags.extend(["rust", "nixos"])
    tags_yaml = "\n".join(f"  - {t}" for t in tags)

    extra_contents = ""
    if has_sft:
        extra_contents += f"- `train_sft.jsonl`: {len(train_rows)} chat-format SFT rows (`messages` only) ready for QLoRA training.\n"
    if has_dpo:
        extra_contents += f"- `train_dpo.jsonl`: {dpo_count} `#3298` worker-draft preference pairs (`prompt_messages`, `chosen`, `rejected`, scores, rejected worker model) for DPO.\n"

    stats = manifest.get("stats", {})
    readme = f"""---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
{tags_yaml}
pretty_name: Mesh-LLM MoA Distillation Dataset (Gate 0)
---

# {repo_id}

Verified Mixture-of-Agents committee turns captured via `MESH_MOA_CAPTURE_PATH` ([Mesh-LLM/mesh-llm#3298](https://github.com/Mesh-LLM/mesh-llm/pull/3298)) for the bounded local distillation experiment in [Mesh-LLM/mesh-llm#2575](https://github.com/Mesh-LLM/mesh-llm/issues/2575) and [kleinbem/mesh-distill-plugin](https://github.com/kleinbem/mesh-distill-plugin).

## Contents

- `train_captured.jsonl`: {len(train_rows)} verified `synthesized: true` committee turns (`messages`, `draft_models`, `num_drafts`, `refined`, `turn_kind`, `elapsed_ms`, `teacher_score`, `selected_source`).
{extra_contents}- `eval_tasks.jsonl`: {len(eval_tasks)} {eval_desc} (zero prompt overlap with `train_captured.jsonl`).
- `control_tasks.jsonl`: {len(control_tasks)} plain-text control prompts for detecting JSON-format overfit or catastrophic forgetting.
- `manifest.json`: sanitized capture and filter provenance statistics.

## Capture & Filtering Summary

- Raw capture lines read: {stats.get("capture_lines_read", 0)}
- Kept verified training examples: {stats.get("kept_examples", len(train_rows))} (including {stats.get("kept_replay", 0)} plain-text replay rows)
- Kept multi-draft (`drafts >= 2`) examples: {stats.get("kept_multi_draft", 0)}
- Recovered from verified `#3298` worker drafts: {stats.get("kept_recovered_drafts", 0)}
- Extracted `#3298` worker-draft DPO pairs: {stats.get("kept_dpo_pairs", dpo_count)}
- Blocked eval/control leaks: {stats.get("skipped_eval_or_control_leak", 0)}
- Rejected unverified teacher turns: {stats.get("skipped_failed_verification", 0)}
{f"{chr(10)}## Capture Provenance{chr(10)}{chr(10)}{capture_note}{chr(10)}" if capture_note else ""}
Holdout `eval`/`control` prompts and local host paths were scrubbed during staging; operators must review multi-turn capture history for private user context before public publication.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return out_dir


def _copy_safe_adapter_files(adapter_dir: Path, dest_dir: Path) -> list[str]:
    """Copy SafeTensors + JSON/Jinja adapter artifacts only (skips pickle .bin and ref/)."""
    src_resolved = adapter_dir.resolve()
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    dst_resolved = dest_dir.parent.resolve() / dest_dir.name
    if (
        src_resolved == dst_resolved
        or src_resolved.is_relative_to(dst_resolved)
        or dst_resolved.is_relative_to(src_resolved)
    ):
        raise ValueError(f"adapter_dir ({adapter_dir}) overlaps staging destination ({dest_dir})")
    if dest_dir.exists() or dest_dir.is_symlink():
        if dest_dir.is_dir() and not dest_dir.is_symlink():
            shutil.rmtree(dest_dir)
        else:
            dest_dir.unlink()
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in SAFE_ADAPTER_FILES:
        src = adapter_dir / name
        if not src.is_symlink() and src.is_file():
            shutil.copy2(src, dest_dir / name)
            copied.append(name)
    return copied


def _is_filesystem_model_path(model: str) -> bool:
    if model.startswith(("local-gguf/",)):
        return False
    if "\\" in model or ":" in model or model.startswith(("/", "./", "../", "~")):
        return True
    return model.endswith(".gguf") and "/" in model


def _sanitize_eval_report_obj(rep: dict[str, Any]) -> dict[str, Any]:
    clean = dict(rep)
    model_val = clean.get("model")
    if isinstance(model_val, str) and _is_filesystem_model_path(model_val):
        clean["model"] = _basename(model_val)
    if clean.get("tasks_file") is not None:
        clean["tasks_file"] = _basename(clean["tasks_file"])
    if clean.get("base_url") is not None:
        clean["base_url"] = "http://127.0.0.1/v1"
    return clean


def stage_model_repo(
    *,
    base_report: Path,
    tuned_report: Path,
    out_dir: Path,
    repo_id: str,
    base_model: str,
    dataset_repo_id: str = "kleinbem/mesh-moa-distill-v0",
    teacher_report: Path | None = None,
    run_config_path: Path | None = None,
    dpo_config_path: Path | None = None,
    artifact_manifest_path: Path | None = None,
    adapter_dir: Path | None = None,
    quant_gguf_name: str | None = None,
    quant_gguf_sha256: str | None = None,
    quant_gguf_bytes: int | None = None,
    export_method: str | None = None,
) -> Path:
    """Create a local Hugging Face Model Card + metadata staging directory."""
    base = json.loads(base_report.read_text(encoding="utf-8"))
    tuned = json.loads(tuned_report.read_text(encoding="utf-8"))
    validate_matched_cohorts(base, tuned)
    verdict = evaluate_go_no_go(base["summary"], tuned["summary"])
    comparison_md = format_comparison(base_report, tuned_report, teacher_report)
    teacher_obj = (
        json.loads(teacher_report.read_text(encoding="utf-8"))
        if teacher_report and teacher_report.is_file()
        else None
    )
    run_cfg_obj = (
        json.loads(run_config_path.read_text(encoding="utf-8"))
        if run_config_path and run_config_path.is_file()
        else None
    )
    dpo_cfg_obj = (
        json.loads(dpo_config_path.read_text(encoding="utf-8"))
        if dpo_config_path and dpo_config_path.is_file()
        else None
    )
    artifact_manifest_obj = (
        json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
        if artifact_manifest_path and artifact_manifest_path.is_file()
        else None
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in (
        "eval-teacher.json",
        "run_config.json",
        "dpo_config.json",
        "artifact-manifest.json",
    ):
        (out_dir / stale_name).unlink(missing_ok=True)
    if adapter_dir is None or not adapter_dir.is_dir():
        stale_adapter = out_dir / "adapter"
        if stale_adapter.is_symlink():
            stale_adapter.unlink()
        elif stale_adapter.is_dir():
            shutil.rmtree(stale_adapter)
    (out_dir / "eval-base.json").write_text(
        json.dumps(_sanitize_eval_report_obj(base), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "eval-tuned.json").write_text(
        json.dumps(_sanitize_eval_report_obj(tuned), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if teacher_obj is not None:
        (out_dir / "eval-teacher.json").write_text(
            json.dumps(_sanitize_eval_report_obj(teacher_obj), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    telemetry_lines: list[str] = []
    if run_cfg_obj is not None:
        rc = _sanitize_config_paths(run_cfg_obj)
        (out_dir / "run_config.json").write_text(
            json.dumps(rc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        tel = rc.get("telemetry", {})
        preset = rc.get("preset", {})
        if tel:
            telemetry_lines.append(
                f"- **Stage 1 (QLoRA SFT):** `{tel.get('gpu_name', 'unknown')}`, "
                f"`{rc.get('train_examples', '?')}` rows (`{tel.get('dropped_over_max_seq_len', 0)}` dropped at "
                f"`max_seq_len={preset.get('max_seq_len', '?')}`), `r={preset.get('lora_r', '?')}/alpha={preset.get('lora_alpha', '?')}`, "
                f"`{tel.get('global_step', '?')}` steps in `{tel.get('wall_seconds', '?')} s`, "
                f"peak VRAM `{tel.get('peak_vram_mib', '?')} MiB`, final loss `{tel.get('training_loss', '?')}`"
            )

    if dpo_cfg_obj is not None:
        dc = _sanitize_config_paths(dpo_cfg_obj)
        (out_dir / "dpo_config.json").write_text(
            json.dumps(dc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        telemetry_lines.append(
            f"- **Stage 2 (`#3298` Draft DPO):** `{dc.get('gpu_name', 'unknown')}`, "
            f"`{dc.get('pairs_used', '?')}` pairs (`{dc.get('dropped_over_max_seq_len', 0)}` dropped), "
            f"`beta={dc.get('beta', '?')}`, `lr={dc.get('learning_rate', '?')}`, `{dc.get('epochs', '?')}` epoch, "
            f"`{dc.get('global_step', '?')}` steps in `{dc.get('wall_seconds', '?')} s`, "
            f"peak VRAM `{dc.get('peak_vram_mib', '?')} MiB`, final loss `{dc.get('training_loss', '?')}`"
        )

    telemetry_block = ""
    if telemetry_lines:
        telemetry_block = "\n## Training Telemetry\n\n" + "\n".join(telemetry_lines) + "\n"

    gguf_filename = quant_gguf_name or "<model>-MoA-Distill-Q4_K_M.gguf"
    if artifact_manifest_obj is not None:
        am = dict(artifact_manifest_obj)
        if am.get("quant_gguf") and quant_gguf_name is None:
            gguf_filename = str(_basename(am["quant_gguf"]))
        for k in ("adapter_dir", "fused_safetensors_dir", "bf16_gguf", "quant_gguf"):
            if k in am and am[k] is not None:
                am[k] = _basename(am[k])
        if isinstance(am.get("commands"), dict):
            cmds_dict = cast(dict[str, object], am["commands"])
            am["commands"] = {
                ck: [_basename(str(arg)) for arg in cast(list[object], cv)]
                if isinstance(cv, list)
                else cv
                for ck, cv in cmds_dict.items()
            }
        (out_dir / "artifact-manifest.json").write_text(
            json.dumps(am, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    copied_adapter: list[str] = []
    if adapter_dir and adapter_dir.is_dir():
        copied_adapter = _copy_safe_adapter_files(adapter_dir, out_dir / "adapter")

    artifact_lines: list[str] = []
    if quant_gguf_sha256:
        size_part = (
            f" ({quant_gguf_bytes:,} bytes / {quant_gguf_bytes / (1024**3):.2f} GiB)"
            if quant_gguf_bytes
            else ""
        )
        artifact_lines.append(
            f"- `{gguf_filename}`{size_part} — file SHA-256: `{quant_gguf_sha256}` "
            "(note: `local-gguf/sha256-...` above is `mesh-llm serve`'s internal model ID, not the whole-file SHA-256)"
        )
    if copied_adapter:
        artifact_lines.append(f"- `adapter/`: PEFT LoRA SafeTensors ({', '.join(copied_adapter)})")
    artifact_block = (
        "\n## Included Artifacts\n\n" + "\n".join(artifact_lines) + "\n" if artifact_lines else ""
    )

    export_blurb = export_method or (
        "LoRA weights were fused into BF16 SafeTensors and converted/quantized to GGUF via "
        "`skippy-quantize` so the model runs directly through `mesh-llm serve` without requiring "
        "native `--lora` support."
    )

    readme = f"""---
license: apache-2.0
base_model: {base_model}
datasets:
  - {dataset_repo_id}
tags:
  - mesh-llm
  - moa-distillation
  - gguf
  - lora
  - dpo
---

# {repo_id}

Bounded local MoA distillation artifact trained from verified committee turns in [`{dataset_repo_id}`](https://huggingface.co/datasets/{dataset_repo_id}) for [Mesh-LLM/mesh-llm#2575](https://github.com/Mesh-LLM/mesh-llm/issues/2575) and [#1923](https://github.com/Mesh-LLM/mesh-llm/issues/1923) using [kleinbem/mesh-distill-plugin](https://github.com/kleinbem/mesh-distill-plugin).

{export_blurb}

{comparison_md}
{telemetry_block}{artifact_block}
## Serving in Mesh-LLM

```bash
mesh-llm serve --local-model-only --model ./{gguf_filename} --ctx-size 4096 --parallel 1 --port 9337
```

## Gate 0 Verdict

Automated verdict: **`{verdict["decision"]}`**
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage local Hugging Face Dataset and Model cards")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ds = sub.add_parser("dataset", help="Stage local HF dataset directory")
    ds.add_argument("--prepared-dir", type=Path, required=True)
    ds.add_argument("--tasks", type=Path, default=Path("prompts/tasks.jsonl"))
    ds.add_argument("--out-dir", type=Path, default=Path("staging/hf-dataset"))
    ds.add_argument("--repo-id", default="kleinbem/mesh-moa-distill-v0")
    ds.add_argument("--domain-summary", default=None)
    ds.add_argument("--capture-note", default=None)

    md = sub.add_parser("model", help="Stage local HF model directory")
    md.add_argument("--base-report", type=Path, required=True)
    md.add_argument("--tuned-report", type=Path, required=True)
    md.add_argument("--teacher-report", type=Path, default=None)
    md.add_argument("--run-config", type=Path, default=None)
    md.add_argument("--dpo-config", type=Path, default=None)
    md.add_argument("--artifact-manifest", type=Path, default=None)
    md.add_argument("--adapter-dir", type=Path, default=None)
    md.add_argument("--quant-gguf-name", default=None)
    md.add_argument("--quant-gguf-sha256", default=None)
    md.add_argument("--quant-gguf-bytes", type=int, default=None)
    md.add_argument("--export-method", default=None)
    md.add_argument("--out-dir", type=Path, default=Path("staging/hf-model"))
    md.add_argument("--repo-id", default="kleinbem/Qwen3-4B-MoA-Distill-GGUF")
    md.add_argument("--base-model", default="Qwen/Qwen3-4B")
    md.add_argument("--dataset-repo-id", default="kleinbem/mesh-moa-distill-v0")

    args = parser.parse_args(argv)
    if args.cmd == "dataset":
        out = stage_dataset_repo(
            prepared_dir=args.prepared_dir,
            tasks_path=args.tasks,
            out_dir=args.out_dir,
            repo_id=args.repo_id,
            domain_summary=args.domain_summary,
            capture_note=args.capture_note,
        )
        print(f"Staged dataset repo locally at {out}")
    else:
        out = stage_model_repo(
            base_report=args.base_report,
            tuned_report=args.tuned_report,
            teacher_report=args.teacher_report,
            run_config_path=args.run_config,
            dpo_config_path=args.dpo_config,
            artifact_manifest_path=args.artifact_manifest,
            adapter_dir=args.adapter_dir,
            quant_gguf_name=args.quant_gguf_name,
            quant_gguf_sha256=args.quant_gguf_sha256,
            quant_gguf_bytes=args.quant_gguf_bytes,
            export_method=args.export_method,
            out_dir=args.out_dir,
            repo_id=args.repo_id,
            base_model=args.base_model,
            dataset_repo_id=args.dataset_repo_id,
        )
        print(f"Staged model repo locally at {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
