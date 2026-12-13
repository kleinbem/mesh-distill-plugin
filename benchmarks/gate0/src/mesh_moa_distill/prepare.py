"""Convert MESH_MOA_CAPTURE_PATH JSONL into verified, leak-checked SFT datasets."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from .grade import grade_task, load_tasks
from .schema import normalize_prompt, parse_strict_json, strip_thinking


def _canonicalize_verified_exec(
    task: dict[str, Any], raw_text: str
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Grade raw_text; return (canonical_or_clean_text, effective_grade, original_grade)."""
    cleaned = strip_thinking(raw_text)
    orig_graded = grade_task(task, cleaned)
    if (
        orig_graded["strict_pass"]
        or task.get("task_type") != "exec"
        or orig_graded.get("grounding_violation")
        or orig_graded.get("reasoning_score") != 60
        or not orig_graded.get("checks", {}).get("schema_exact")
    ):
        return cleaned, orig_graded, orig_graded
    parsed, _, _ = parse_strict_json(cleaned)
    if parsed is None:
        return cleaned, orig_graded, orig_graded
    canonical = json.dumps(parsed, ensure_ascii=False)
    return canonical, grade_task(task, canonical), orig_graded


def _as_list(value: object) -> list[Any] | None:
    if not isinstance(value, list):
        return None
    return cast(list[Any], value)  # type: ignore[redundant-cast]


def _extract_user_prompt(messages: list[dict[str, Any]]) -> str | None:
    for msg in reversed(messages):
        content = msg.get("content")
        if msg.get("role") == "user" and isinstance(content, str):
            return content
    return None


def _is_draft_truncated(draft: Mapping[str, Any]) -> bool:
    """Return True when a #3298 worker draft hit its token limit."""
    val = draft.get("truncated")
    return val is not None and val is not False


def prepare_dataset(
    capture_paths: list[Path],
    tasks_path: Path,
    out_dir: Path,
    *,
    min_drafts: int = 1,
    require_grade_pass: bool = True,
    min_score: int = 100,
    recover_verified_drafts: bool = False,
) -> dict[str, Any]:
    all_tasks = load_tasks(tasks_path)
    train_by_prompt: dict[str, dict[str, Any]] = {}
    blocked_prompts: set[str] = set()

    for task in all_tasks:
        norm = normalize_prompt(task["prompt"])
        if task["split"] in {"train", "train_replay"}:
            train_by_prompt[norm] = task
        else:
            blocked_prompts.add(norm)

    stats = {
        "capture_lines_read": 0,
        "skipped_invalid_json": 0,
        "skipped_not_synthesized": 0,
        "skipped_too_few_drafts": 0,
        "skipped_missing_user_or_final": 0,
        "skipped_eval_or_control_leak": 0,
        "skipped_unknown_task": 0,
        "skipped_failed_verification": 0,
        "skipped_duplicate_prompt": 0,
        "kept_examples": 0,
        "kept_replay": 0,
        "kept_refined": 0,
        "kept_multi_draft": 0,
        "kept_recovered_drafts": 0,
        "kept_dpo_pairs": 0,
    }

    seen_index: dict[str, int] = {}
    kept_sft: list[dict[str, Any]] = []
    kept_meta: list[dict[str, Any]] = []
    kept_dpo: list[dict[str, Any] | None] = []

    for capture_path in capture_paths:
        with capture_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                stats["capture_lines_read"] += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    stats["skipped_invalid_json"] += 1
                    continue

                if not isinstance(rec, dict):
                    stats["skipped_not_synthesized"] += 1
                    continue
                rec_dict = cast(dict[str, Any], rec)
                if rec_dict.get("synthesized") is not True:
                    stats["skipped_not_synthesized"] += 1
                    continue

                drafts = _as_list(rec_dict.get("drafts"))
                if drafts is None or len(drafts) < min_drafts:
                    stats["skipped_too_few_drafts"] += 1
                    continue

                raw_message_list = _as_list(rec_dict.get("messages"))
                raw_final = rec_dict.get("final")
                if raw_message_list is None or not isinstance(raw_final, dict):
                    stats["skipped_missing_user_or_final"] += 1
                    continue
                final_msg = cast(dict[str, Any], raw_final)
                final_raw_content = final_msg.get("content")
                if not isinstance(final_raw_content, str):
                    stats["skipped_missing_user_or_final"] += 1
                    continue
                messages = [
                    cast(dict[str, Any], m) for m in raw_message_list if isinstance(m, dict)
                ]

                user_prompt = _extract_user_prompt(messages)
                final_content = strip_thinking(final_raw_content)
                if not user_prompt or not final_content:
                    stats["skipped_missing_user_or_final"] += 1
                    continue

                norm = normalize_prompt(user_prompt)
                has_blocked_turn = any(
                    isinstance(c := m.get("content"), str)
                    and normalize_prompt(c) in blocked_prompts
                    for m in messages
                )
                if has_blocked_turn or norm in blocked_prompts:
                    stats["skipped_eval_or_control_leak"] += 1
                    continue

                matched_task = train_by_prompt.get(norm)
                selected_source = "final"
                graded: dict[str, Any] | None
                if require_grade_pass:
                    if matched_task is None:
                        stats["skipped_unknown_task"] += 1
                        continue
                    if recover_verified_drafts:
                        cand_text, cand_graded, orig_final_graded = _canonicalize_verified_exec(
                            matched_task, final_content
                        )
                        if cand_text != final_content and cand_graded["score"] >= min_score:
                            final_content = cand_text
                            selected_source = "final_canonicalized"
                            graded = cand_graded
                        else:
                            graded = orig_final_graded
                        if graded["score"] < min_score or graded.get("grounding_violation"):
                            best_draft_hit: tuple[int, str, str, dict[str, Any]] | None = None
                            for raw_draft in drafts:
                                if not isinstance(raw_draft, dict):
                                    continue
                                draft_d = cast(dict[str, Any], raw_draft)
                                if _is_draft_truncated(draft_d):
                                    continue
                                d_raw = str(draft_d.get("text") or "")
                                if not d_raw.strip():
                                    continue
                                d_clean, d_grade, _ = _canonicalize_verified_exec(
                                    matched_task, d_raw
                                )
                                if (
                                    d_grade["score"] >= min_score
                                    and not d_grade.get("grounding_violation")
                                    and (
                                        best_draft_hit is None
                                        or int(d_grade["score"]) > best_draft_hit[0]
                                    )
                                ):
                                    best_draft_hit = (
                                        int(d_grade["score"]),
                                        d_clean,
                                        str(draft_d.get("model") or "draft"),
                                        d_grade,
                                    )
                            if best_draft_hit is not None:
                                final_content = best_draft_hit[1]
                                graded = best_draft_hit[3]
                                selected_source = f"verified_draft:{best_draft_hit[2]}"
                    else:
                        graded = grade_task(matched_task, final_content)
                    if graded["score"] < min_score or graded.get("grounding_violation"):
                        stats["skipped_failed_verification"] += 1
                        continue
                else:
                    graded = (
                        grade_task(matched_task, final_content)
                        if matched_task is not None
                        else None
                    )

                sft_messages: list[dict[str, str]] = [
                    {"role": role, "content": content}
                    for m in messages
                    if isinstance((role := m.get("role")), str)
                    and isinstance((content := m.get("content")), str)
                ]
                prompt_messages = list(sft_messages)
                sft_messages.append({"role": "assistant", "content": final_content})

                dpo_pair: dict[str, Any] | None = None
                dpo_min_score = min_score if require_grade_pass else 100
                if (
                    matched_task is not None
                    and graded is not None
                    and not graded.get("grounding_violation")
                    and int(graded["score"]) >= dpo_min_score
                ):
                    best_rej: tuple[int, str, str] | None = None
                    for raw_draft in drafts:
                        if not isinstance(raw_draft, dict):
                            continue
                        draft_d = cast(dict[str, Any], raw_draft)
                        if _is_draft_truncated(draft_d):
                            continue
                        draft_text = strip_thinking(str(draft_d.get("text") or ""))
                        if not draft_text or draft_text == final_content:
                            continue
                        cand_rej, _, dg = _canonicalize_verified_exec(matched_task, draft_text)
                        if cand_rej == final_content:
                            continue
                        d_score = int(dg["score"])
                        # Prefer the highest-scoring failing draft (valid JSON, wrong logic)
                        # so DPO focuses gradient on reasoning bugs rather than syntax noise.
                        if d_score < int(graded["score"]) and (
                            best_rej is None or d_score > best_rej[0]
                        ):
                            best_rej = (d_score, str(draft_d.get("model") or ""), draft_text)
                    if best_rej is not None:
                        dpo_pair = {
                            "task_id": matched_task["id"],
                            "prompt_messages": prompt_messages,
                            "chosen": final_content,
                            "rejected": best_rej[2],
                            "chosen_score": int(graded["score"]),
                            "rejected_score": best_rej[0],
                            "rejected_model": best_rej[1],
                        }

                new_sft = {"messages": sft_messages}
                new_meta: dict[str, Any] = {
                    "task_id": matched_task["id"] if matched_task else None,
                    "split": matched_task["split"] if matched_task else None,
                    "ts": rec_dict.get("ts"),
                    "refined": bool(rec_dict.get("refined", False)),
                    "num_drafts": len(drafts),
                    "draft_models": [
                        cast(dict[str, Any], d).get("model") for d in drafts if isinstance(d, dict)
                    ],
                    "turn_kind": rec_dict.get("turn_kind"),
                    "elapsed_ms": rec_dict.get("elapsed_ms"),
                    "teacher_score": graded["score"] if graded else None,
                    "selected_source": selected_source,
                    "messages": sft_messages,
                }

                if norm in seen_index:
                    stats["skipped_duplicate_prompt"] += 1
                    prev_idx = seen_index[norm]
                    prev_score = kept_meta[prev_idx].get("teacher_score")
                    new_score = new_meta.get("teacher_score")
                    if (
                        isinstance(new_score, int)
                        and isinstance(prev_score, int)
                        and new_score > prev_score
                    ):
                        kept_sft[prev_idx] = new_sft
                        kept_meta[prev_idx] = new_meta
                        kept_dpo[prev_idx] = dpo_pair
                    continue

                seen_index[norm] = len(kept_sft)
                kept_sft.append(new_sft)
                kept_meta.append(new_meta)
                kept_dpo.append(dpo_pair)

    dpo_rows = [row for row in kept_dpo if row is not None]
    stats["kept_examples"] = len(kept_meta)
    stats["kept_replay"] = sum(1 for m in kept_meta if m.get("split") == "train_replay")
    stats["kept_refined"] = sum(1 for m in kept_meta if m.get("refined") is True)
    stats["kept_multi_draft"] = sum(1 for m in kept_meta if int(m.get("num_drafts", 0)) >= 2)
    stats["kept_recovered_drafts"] = sum(
        1 for m in kept_meta if str(m.get("selected_source", "")).startswith("verified_draft:")
    )
    stats["kept_dpo_pairs"] = len(dpo_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "train_sft.jsonl"
    meta_path = out_dir / "train_provenance.jsonl"
    dpo_path = out_dir / "train_dpo.jsonl"
    manifest_path = out_dir / "manifest.json"

    def _write_atomic(dest: Path, text: str) -> None:
        fd, tmp_str = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=out_dir)
        tmp_path = Path(tmp_str)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            tmp_path.replace(dest)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    _write_atomic(
        sft_path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept_sft),
    )
    _write_atomic(
        meta_path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept_meta),
    )
    _write_atomic(
        dpo_path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dpo_rows),
    )

    manifest = {
        "capture_files": [p.name for p in capture_paths],
        "tasks_file": tasks_path.name,
        "filters": {
            "min_drafts": min_drafts,
            "require_grade_pass": require_grade_pass,
            "min_score": min_score,
            "recover_verified_drafts": recover_verified_drafts,
        },
        "stats": stats,
        "outputs": {
            "train_sft": sft_path.name,
            "train_provenance": meta_path.name,
            "train_dpo": dpo_path.name,
        },
    }
    _write_atomic(manifest_path, json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Filter MESH_MOA_CAPTURE_PATH JSONL into verified SFT training splits"
    )
    parser.add_argument("--capture", type=Path, nargs="+", required=True)
    parser.add_argument("--tasks", type=Path, default=Path("prompts/tasks.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--min-drafts", type=int, default=1)
    parser.add_argument(
        "--no-grade-filter",
        action="store_true",
        help="Keep synthesized turns without grading against prompts/tasks.jsonl",
    )
    parser.add_argument("--min-score", type=int, default=100)
    parser.add_argument(
        "--recover-verified-drafts",
        action="store_true",
        help="Strip markdown fences on execution-verified JSON finals and promote verified #3298 worker drafts when reducer missed",
    )
    args = parser.parse_args(argv)

    manifest = prepare_dataset(
        args.capture,
        args.tasks,
        args.out_dir,
        min_drafts=args.min_drafts,
        require_grade_pass=not args.no_grade_filter,
        min_score=args.min_score,
        recover_verified_drafts=args.recover_verified_drafts,
    )
    print(json.dumps(manifest["stats"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
