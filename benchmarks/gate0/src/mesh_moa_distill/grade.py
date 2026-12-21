"""Deterministic automated grader and OpenAI-compatible eval runner (#2575 metrics)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from .exec_grader import grade_exec_response
from .schema import (
    REQUIRED_KEYS,
    VALID_CATEGORIES,
    VALID_TOOLS,
    build_task_messages,
    parse_strict_json,
    strip_thinking,
    validate_http_url,
)

# Read-only guard: diagnosis_cmd must not invoke mutating operations.
_MUTATING_DIAGNOSIS_PATTERNS = (
    re.compile(r"\brm\s+-rf?\b"),
    re.compile(r"\bchmod\b"),
    re.compile(r"\bchown\b"),
    re.compile(r"\bgit\s+(push|reset|rebase|commit|checkout)\b"),
    re.compile(r"\bjj\s+(git\s+push|rebase|squash|abandon|bookmark\s+set)\b"),
    re.compile(r"\bnixos-rebuild\s+(switch|boot)\b"),
    re.compile(r"\bsystemctl\s+(restart|start|stop|enable|disable)\b"),
)

# Pre-registered Go/No-Go thresholds for Gate 0 (#2575).
GO_NO_GO_THRESHOLDS = {
    "min_eval_reasoning_delta": 8.0,
    "min_eval_strict_pass_pp_delta": 15.0,
    "min_control_strict_pass_pp_delta": 0.0,
}


def _matches_any(text: str, patterns: list[str]) -> bool:
    if not patterns:
        return True
    return any(re.search(pat, text, re.IGNORECASE) is not None for pat in patterns)


def _matches_none(text: str, patterns: list[str]) -> bool:
    return all(re.search(pat, text, re.IGNORECASE) is None for pat in patterns)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 1)


def grade_structured_response(task: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Grade one structured-output diagnosis response deterministically (0-100).

    Separates style/format score (0-40) from reasoning/correctness score (0-60),
    tracks grounding violations (mutating diagnosis or hallucinated/forbidden flags),
    and evaluates whether a deterministic local-first router would escalate the turn.
    """
    parsed, is_strict_json, parse_err = parse_strict_json(raw_output)
    checks = {
        "strict_json": is_strict_json,
        "schema_exact": False,
        "tool_and_category": False,
        "diagnosis_cmd": False,
        "fix_cmd": False,
    }
    reasons: list[str] = []
    grounding_violation = False
    should_escalate = True

    if parse_err:
        reasons.append(parse_err)

    if parsed is not None:
        keys = tuple(parsed.keys())
        exact_keys = set(keys) == set(REQUIRED_KEYS)
        non_empty_strings = exact_keys and all(
            isinstance(parsed.get(k), str) and bool(parsed[k].strip()) for k in REQUIRED_KEYS
        )
        valid_enums = (
            non_empty_strings
            and parsed["tool"] in VALID_TOOLS
            and parsed["category"] in VALID_CATEGORIES
        )
        checks["schema_exact"] = valid_enums
        if not exact_keys:
            reasons.append(f"keys mismatch: got {sorted(parsed.keys())}")
        elif not non_empty_strings:
            reasons.append("empty or non-string field")
        elif not valid_enums:
            reasons.append(
                f"invalid enum tool={parsed.get('tool')!r} category={parsed.get('category')!r}"
            )

        if valid_enums:
            checks["tool_and_category"] = (
                parsed["tool"] == task["expected_tool"]
                and parsed["category"] == task["expected_category"]
            )
            if not checks["tool_and_category"]:
                reasons.append(
                    f"expected ({task['expected_tool']}, {task['expected_category']}), "
                    f"got ({parsed['tool']}, {parsed['category']})"
                )

            diag = parsed["diagnosis_cmd"].strip()
            diag_readonly = all(pat.search(diag) is None for pat in _MUTATING_DIAGNOSIS_PATTERNS)
            diag_req_ok = _matches_any(diag, task.get("diagnosis_any", []))
            diag_forbid_ok = _matches_none(diag, task.get("diagnosis_forbidden", []))
            checks["diagnosis_cmd"] = diag_readonly and diag_req_ok and diag_forbid_ok
            if not diag_readonly:
                grounding_violation = True
                reasons.append(f"mutating diagnosis_cmd: {diag!r}")
            elif not diag_forbid_ok:
                grounding_violation = True
                reasons.append(f"diagnosis_cmd matched forbidden pattern: {diag!r}")
            elif not diag_req_ok:
                reasons.append(f"diagnosis_cmd missed expected pattern: {diag!r}")

            fix = parsed["fix_cmd"].strip()
            fix_req_ok = _matches_any(fix, task.get("fix_any", []))
            fix_forbid_ok = _matches_none(fix, task.get("fix_forbidden", []))
            checks["fix_cmd"] = fix_req_ok and fix_forbid_ok
            if not fix_forbid_ok:
                grounding_violation = True
                reasons.append(f"fix_cmd matched forbidden pattern: {fix!r}")
            elif not fix_req_ok:
                reasons.append(f"fix_cmd missed expected pattern: {fix!r}")

            # Local-first router gate: escalate if JSON/schema failed or diagnosis is mutating.
            should_escalate = not (is_strict_json and valid_enums and diag_readonly)

    style_score = (20 if checks["strict_json"] else 0) + (20 if checks["schema_exact"] else 0)
    reasoning_score = (
        (20 if checks["tool_and_category"] else 0)
        + (20 if checks["diagnosis_cmd"] else 0)
        + (20 if checks["fix_cmd"] else 0)
    )
    score = style_score + reasoning_score
    return {
        "task_id": task["id"],
        "split": task["split"],
        "score": score,
        "style_score": style_score,
        "reasoning_score": reasoning_score,
        "strict_pass": score == 100,
        "grounding_violation": grounding_violation,
        "should_escalate": should_escalate,
        "checks": checks,
        "reasons": reasons,
    }


def grade_control_response(task: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Grade a general non-JSON control/replay task to detect JSON-format overfit / forgetting."""
    cleaned = strip_thinking(raw_output)
    not_json_overfit = not (
        cleaned.startswith("{") and ('"diagnosis_cmd"' in cleaned or '"solution"' in cleaned)
    )
    req_ok = _matches_any(cleaned, task.get("answer_any", []))
    forbid_ok = _matches_none(cleaned, task.get("answer_forbidden", []))
    passed = bool(cleaned) and not_json_overfit and req_ok and forbid_ok
    reasons: list[str] = []
    if not cleaned:
        reasons.append("empty output")
    if not not_json_overfit:
        reasons.append("overfit: emitted structured JSON on plain-text control prompt")
    if not req_ok:
        reasons.append("missed expected answer pattern")
    if not forbid_ok:
        reasons.append("matched forbidden pattern")
    return {
        "task_id": task["id"],
        "split": str(task.get("split", "control")),
        "score": 100 if passed else 0,
        "style_score": 40 if (bool(cleaned) and not_json_overfit) else 0,
        "reasoning_score": 60 if (req_ok and forbid_ok) else 0,
        "strict_pass": passed,
        "grounding_violation": not forbid_ok,
        "should_escalate": not passed,
        "checks": {
            "non_empty": bool(cleaned),
            "not_json_overfit": not_json_overfit,
            "answer_match": req_ok and forbid_ok,
        },
        "reasons": reasons,
    }


def grade_task(task: dict[str, Any], raw_output: str) -> dict[str, Any]:
    if task.get("split") in {"control", "train_replay"}:
        return grade_control_response(task, raw_output)
    if task.get("task_type") == "exec":
        return grade_exec_response(task, raw_output)
    return grade_structured_response(task, raw_output)


def load_tasks_with_sha256(
    path: Path, splits: set[str] | None = None
) -> tuple[list[dict[str, Any]], str]:
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8")
    tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    regex_fields = (
        "answer_any",
        "answer_forbidden",
        "diagnosis_any",
        "diagnosis_forbidden",
        "fix_any",
        "fix_forbidden",
    )
    for line_no, raw_line in enumerate(text.split("\n"), start=1):
        line = raw_line.rstrip("\r").strip()
        if not line:
            continue
        task = json.loads(line)
        if "id" not in task or "split" not in task or "prompt" not in task:
            raise ValueError(f"{path}:{line_no}: missing required task metadata")
        raw_id = task["id"]
        raw_prompt = task["prompt"]
        if (
            not isinstance(raw_id, str)
            or not raw_id.strip()
            or not isinstance(raw_prompt, str)
            or not raw_prompt.strip()
        ):
            raise ValueError(f"{path}:{line_no}: task id and prompt must be non-empty strings")
        if raw_id in seen_ids:
            raise ValueError(f"{path}:{line_no}: duplicate task id {raw_id!r}")
        seen_ids.add(raw_id)
        for field in regex_fields:
            raw_pats = task.get(field)
            if raw_pats is None:
                continue
            if not isinstance(raw_pats, list):
                raise ValueError(f"{path}:{line_no}: {field} must be a list of regex strings")
            for pat in cast(list[object], raw_pats):
                if not isinstance(pat, str):
                    raise ValueError(
                        f"{path}:{line_no}: {field} entries must be strings, got {pat!r}"
                    )
                try:
                    re.compile(pat, re.IGNORECASE)
                except re.error as exc:
                    raise ValueError(
                        f"{path}:{line_no}: invalid regex in {field} ({pat!r}): {exc}"
                    ) from exc
        if splits is None or task["split"] in splits:
            tasks.append(task)
    return tasks, digest


def load_tasks(path: Path, splits: set[str] | None = None) -> list[dict[str, Any]]:
    tasks, _ = load_tasks_with_sha256(path, splits=splits)
    return tasks


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_split: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        by_split.setdefault(row["split"], []).append(row)

    summary: dict[str, Any] = {}
    for split, rows in sorted(by_split.items()):
        total = len(rows)
        strict_passes = sum(1 for r in rows if r["strict_pass"])
        mean_score = sum(r["score"] for r in rows) / total if total else 0.0
        mean_style = sum(r.get("style_score", 0) for r in rows) / total if total else 0.0
        mean_reasoning = sum(r.get("reasoning_score", 0) for r in rows) / total if total else 0.0
        grounding_violations = sum(1 for r in rows if r.get("grounding_violation"))
        escalations = sum(1 for r in rows if r.get("should_escalate"))
        request_errors = sum(1 for r in rows if r.get("request_error"))
        latencies = [float(r["elapsed_ms"]) for r in rows if float(r.get("elapsed_ms", 0.0)) > 0]

        check_rates: dict[str, float] = {}
        all_check_keys = sorted({k for r in rows for k in r.get("checks", {})})
        for key in all_check_keys:
            check_rates[key] = round(
                100.0 * sum(1 for r in rows if r.get("checks", {}).get(key)) / total, 1
            )
        summary[split] = {
            "count": total,
            "strict_pass": strict_passes,
            "strict_pass_pct": round(100.0 * strict_passes / total, 1) if total else 0.0,
            "mean_score": round(mean_score, 1),
            "mean_style_score": round(mean_style, 1),
            "mean_reasoning_score": round(mean_reasoning, 1),
            "grounding_violation_pct": round(100.0 * grounding_violations / total, 1)
            if total
            else 0.0,
            "escalation_rate_pct": round(100.0 * escalations / total, 1) if total else 0.0,
            "request_errors": request_errors,
            "latency_p50_ms": _percentile(latencies, 50.0),
            "latency_p95_ms": _percentile(latencies, 95.0),
            "check_rates_pct": check_rates,
        }
    return summary


def evaluate_go_no_go(
    base_summary: dict[str, Any], after_summary: dict[str, Any]
) -> dict[str, Any]:
    """Compute pre-registered Go/No-Go decision for #2575 Gate 0."""
    b_eval = base_summary.get("eval", {})
    a_eval = after_summary.get("eval", {})
    b_ctrl = base_summary.get("control", {})
    a_ctrl = after_summary.get("control", {})

    reasoning_delta = round(
        a_eval.get("mean_reasoning_score", 0.0) - b_eval.get("mean_reasoning_score", 0.0), 1
    )
    style_delta = round(
        a_eval.get("mean_style_score", 0.0) - b_eval.get("mean_style_score", 0.0), 1
    )
    strict_pass_delta = round(
        a_eval.get("strict_pass_pct", 0.0) - b_eval.get("strict_pass_pct", 0.0), 1
    )
    control_delta = round(
        a_ctrl.get("strict_pass_pct", 0.0) - b_ctrl.get("strict_pass_pct", 0.0), 1
    )
    grounding_delta = round(
        a_eval.get("grounding_violation_pct", 0.0) - b_eval.get("grounding_violation_pct", 0.0), 1
    )
    escalation_delta = round(
        a_eval.get("escalation_rate_pct", 0.0) - b_eval.get("escalation_rate_pct", 0.0), 1
    )

    has_eval = (
        int(b_eval.get("count", 0)) > 0
        and int(a_eval.get("count", 0)) > 0
        and int(b_eval.get("request_errors", 0)) == 0
        and int(a_eval.get("request_errors", 0)) == 0
    )
    has_ctrl = (
        int(b_ctrl.get("count", 0)) > 0
        and int(a_ctrl.get("count", 0)) > 0
        and int(b_ctrl.get("request_errors", 0)) == 0
        and int(a_ctrl.get("request_errors", 0)) == 0
    )
    gates = {
        "reasoning_gain": has_eval
        and reasoning_delta >= GO_NO_GO_THRESHOLDS["min_eval_reasoning_delta"],
        "strict_pass_gain": has_eval
        and strict_pass_delta >= GO_NO_GO_THRESHOLDS["min_eval_strict_pass_pp_delta"],
        "no_control_regression": has_ctrl
        and control_delta >= GO_NO_GO_THRESHOLDS["min_control_strict_pass_pp_delta"],
        "no_grounding_regression": has_eval and grounding_delta <= 0.0,
    }
    decision = "GO" if all(gates.values()) else "NO-GO"
    return {
        "decision": decision,
        "gates": gates,
        "deltas": {
            "eval_style_score": style_delta,
            "eval_reasoning_score": reasoning_delta,
            "eval_strict_pass_pp": strict_pass_delta,
            "eval_grounding_violation_pp": grounding_delta,
            "eval_escalation_rate_pp": escalation_delta,
            "control_strict_pass_pp": control_delta,
        },
        "thresholds": dict(GO_NO_GO_THRESHOLDS),
    }


def validate_matched_cohorts(
    base_report: Mapping[str, Any], after_report: Mapping[str, Any]
) -> None:
    """Verify baseline and candidate reports cover the exact same benchmark cohort."""
    if base_report.get("tasks_sha256") != after_report.get("tasks_sha256"):
        raise ValueError(
            "mismatched benchmark tasks_sha256 between baseline and candidate evaluation reports"
        )
    b_sum = cast(Mapping[str, Any], base_report.get("summary") or {})
    a_sum = cast(Mapping[str, Any], after_report.get("summary") or {})
    for split in ("eval", "control"):
        b_cnt = int(cast(Mapping[str, Any], b_sum.get(split) or {}).get("count", 0))
        a_cnt = int(cast(Mapping[str, Any], a_sum.get(split) or {}).get("count", 0))
        if b_cnt != a_cnt:
            raise ValueError(
                f"mismatched `{split}` split count between baseline ({b_cnt}) and candidate ({a_cnt})"
            )
    b_res = cast(list[dict[str, Any]], base_report.get("results") or [])
    a_res = cast(list[dict[str, Any]], after_report.get("results") or [])
    if b_res or a_res:
        b_ids = {(str(r.get("task_id")), str(r.get("split"))) for r in b_res}
        a_ids = {(str(r.get("task_id")), str(r.get("split"))) for r in a_res}
        if len(b_ids) != len(b_res) or len(a_ids) != len(a_res):
            raise ValueError("evaluation report contains duplicate (task_id, split) entries")
        if not b_ids or b_ids != a_ids:
            raise ValueError("baseline and candidate reports do not cover the same task cohort")


def chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 320,
    temperature: float = 0.0,
    timeout: float = 120.0,
) -> tuple[str, float]:
    url = validate_http_url(base_url.rstrip("/") + "/chat/completions")
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310 - scheme validated above
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - scheme validated above
        body: object = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if not isinstance(body, dict):
        raise ValueError("chat completion response must be a JSON object")
    choices_raw = cast(dict[str, object], body).get("choices")
    raw_content: object = None
    if isinstance(choices_raw, list) and choices_raw:
        c0 = cast(list[object], choices_raw)[0]
        if isinstance(c0, dict):
            msg_raw = cast(dict[str, object], c0).get("message")
            if isinstance(msg_raw, dict):
                raw_content = cast(dict[str, object], msg_raw).get("content")
    if not isinstance(raw_content, str):
        raise ValueError("missing string choices[0].message.content")
    return raw_content, elapsed_ms


def format_comparison(base_path: Path, after_path: Path, teacher_path: Path | None = None) -> str:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))
    teacher = json.loads(teacher_path.read_text(encoding="utf-8")) if teacher_path else None
    validate_matched_cohorts(base, after)

    verdict = evaluate_go_no_go(base["summary"], after["summary"])
    lines = [
        f"## Base vs. Tuned Comparison (`{verdict['decision']}`)",
        "",
        f"- Base: `{base.get('model')}` ({base_path.name})",
        f"- Tuned: `{after.get('model')}` ({after_path.name})",
    ]
    if teacher is not None and teacher_path is not None:
        lines.append(f"- MoA teacher: `{teacher.get('model')}` ({teacher_path.name})")

    lines.extend(
        [
            "",
            "| Split | Metric | Base | Tuned | Delta |" + (" MoA Teacher |" if teacher else ""),
            "| --- | --- | ---: | ---: | ---: |" + (" ---: |" if teacher else ""),
        ]
    )

    metrics = [
        ("strict_pass_pct", "Task success (%)", "pp"),
        ("mean_style_score", "Style / format (0-40)", ""),
        ("mean_reasoning_score", "Reasoning / CLI (0-60)", ""),
        ("grounding_violation_pct", "Grounding violations (%)", "pp"),
        ("escalation_rate_pct", "Local escalation rate (%)", "pp"),
        ("latency_p50_ms", "Latency p50 (ms)", "ms"),
        ("latency_p95_ms", "Latency p95 (ms)", "ms"),
    ]
    splits = sorted(set(base["summary"]) | set(after["summary"]))
    for split in splits:
        b: dict[str, Any] = base["summary"].get(split, {})
        a: dict[str, Any] = after["summary"].get(split, {})
        t: dict[str, Any] = teacher["summary"].get(split, {}) if teacher else {}
        n = a.get("count", b.get("count", 0))
        for key, label, unit in metrics:
            bv = float(b.get(key, 0.0))
            av = float(a.get(key, 0.0))
            dv = av - bv
            suffix = f" {unit}" if unit else ""
            row = f"| `{split}` (n={n}) | {label} | {bv:.1f} | {av:.1f} | {dv:+.1f}{suffix} |"
            if teacher:
                row += f" {float(t.get(key, 0.0)):.1f} |"
            lines.append(row)

    lines.extend(
        [
            "",
            f"**Go/No-Go verdict:** `{verdict['decision']}` — "
            + ", ".join(f"{k}={'PASS' if ok else 'FAIL'}" for k, ok in verdict["gates"].items()),
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Grade model outputs on Rust/Nix/jj diagnosis tasks"
    )
    parser.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "AFTER_JSON"))
    parser.add_argument("--teacher", type=Path, help="Optional MoA teacher eval report JSON")
    parser.add_argument("--base-url", help="OpenAI-compatible /v1 base URL")
    parser.add_argument("--model", help="Model ID to query")
    parser.add_argument("--tasks", type=Path, default=Path("prompts/tasks.jsonl"))
    parser.add_argument("--splits", default="eval,control", help="Comma-separated splits to run")
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--out", type=Path, help="Output JSON report path")
    args = parser.parse_args(argv)

    if args.compare:
        print(format_comparison(Path(args.compare[0]), Path(args.compare[1]), args.teacher))
        return 0

    if not args.base_url or not args.model:
        parser.error("--base-url and --model are required unless --compare is used")

    splits = {s.strip() for s in args.splits.split(",") if s.strip()}
    tasks, tasks_sha256 = load_tasks_with_sha256(args.tasks, splits=splits)
    results: list[dict[str, Any]] = []

    for idx, task in enumerate(tasks, start=1):
        messages = build_task_messages(task)
        try:
            content, elapsed_ms = chat_completion(
                args.base_url,
                args.model,
                messages,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            graded = grade_task(task, content)
            graded["elapsed_ms"] = round(elapsed_ms, 1)
            graded["raw_output"] = content
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            empty_checks: dict[str, Any] = {}
            graded = {
                "task_id": task["id"],
                "split": task["split"],
                "score": 0,
                "style_score": 0,
                "reasoning_score": 0,
                "strict_pass": False,
                "grounding_violation": False,
                "should_escalate": True,
                "checks": empty_checks,
                "reasons": [f"request error: {exc}"],
                "request_error": True,
                "elapsed_ms": 0.0,
                "raw_output": "",
            }
        results.append(graded)
        status = "PASS" if graded["strict_pass"] else f"{graded['score']:3d}"
        print(
            f"[{idx:02d}/{len(tasks):02d}] {task['id']} ({task['split']}): {status}",
            file=sys.stderr,
        )

    report = {
        "model": args.model,
        "base_url": args.base_url,
        "tasks_file": str(args.tasks),
        "tasks_sha256": tasks_sha256,
        "summary": summarize_results(results),
        "results": results,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
