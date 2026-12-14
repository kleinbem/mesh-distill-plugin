"""Drive a local mesh-llm client (model="mesh") to collect real MoA turns via MESH_MOA_CAPTURE_PATH."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, cast

from .grade import grade_task, load_tasks
from .schema import build_task_messages, validate_http_url


def send_moa_turn(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 320,
    temperature: float = 0.0,
    timeout: float = 120.0,
) -> tuple[int, dict[str, str], dict[str, Any], float]:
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
        status = resp.status
        headers = {k.lower(): v for k, v in resp.headers.items() if k.lower().startswith("x-moa-")}
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return status, headers, body, elapsed_ms


def load_completed_task_ids(log_path: Path) -> set[str]:
    """Return task_ids already collected with reducer synthesis and strict rubric pass."""
    completed: set[str] = set()
    if not log_path.exists():
        return completed
    with log_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            headers: dict[str, Any] = ev.get("moa_headers") or {}
            if (
                ev.get("strict_pass") is True
                and str(headers.get("x-moa-reducer", "")).lower() == "true"
                and isinstance(ev.get("task_id"), str)
            ):
                completed.add(ev["task_id"])
    return completed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Send train prompts to mesh-llm (model=mesh) with MESH_MOA_CAPTURE_PATH enabled"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:9337/v1")
    parser.add_argument("--model", default="mesh")
    parser.add_argument("--tasks", type=Path, default=Path("prompts/tasks.jsonl"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=0, help="0 = run all tasks in split")
    parser.add_argument(
        "--max-attempts", type=int, default=1, help="Retries per task if not synthesized+pass"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Skip tasks already verified in --log"
    )
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--delay-s",
        type=float,
        default=0.0,
        help="Polite sleep in seconds between requests to avoid saturating public mesh queues",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent in-flight requests (keep small, e.g. 1-2, on shared meshes)",
    )
    parser.add_argument("--log", type=Path, default=Path("data/raw/collect-log.jsonl"))
    args = parser.parse_args(argv)

    target_splits = {s.strip() for s in args.split.split(",") if s.strip()}
    tasks = load_tasks(args.tasks, splits=target_splits)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    completed: set[str] = load_completed_task_ids(args.log) if args.resume else set()
    pending = [t for t in tasks if t["id"] not in completed]

    args.log.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    counters = {"synthesized": 0, "strict_passes": 0, "verified_synthesized": 0, "done": 0}
    total_pending = len(pending)

    with args.log.open("a", encoding="utf-8") as log_fh:

        def _run_one(task: dict[str, Any]) -> None:
            messages = build_task_messages(task)
            for attempt in range(1, max(1, args.max_attempts) + 1):
                try:
                    status, moa_headers, body, elapsed_ms = send_moa_turn(
                        args.base_url,
                        args.model,
                        messages,
                        max_tokens=args.max_tokens,
                        timeout=args.timeout,
                    )
                    choices_raw = body.get("choices")
                    content = ""
                    if isinstance(choices_raw, list) and choices_raw:
                        c0 = cast(list[object], choices_raw)[0]
                        if isinstance(c0, dict):
                            msg_raw = cast(dict[str, object], c0).get("message")
                            if isinstance(msg_raw, dict):
                                raw_c = cast(dict[str, object], msg_raw).get("content")
                                if isinstance(raw_c, str):
                                    content = raw_c
                    graded = grade_task(task, content)
                    reducer_used = moa_headers.get("x-moa-reducer", "").lower() == "true"
                    event = {
                        "ts": int(time.time()),
                        "task_id": task["id"],
                        "split": task["split"],
                        "attempt": attempt,
                        "http_status": status,
                        "elapsed_ms": round(elapsed_ms, 1),
                        "moa_headers": moa_headers,
                        "score": graded["score"],
                        "style_score": graded["style_score"],
                        "reasoning_score": graded["reasoning_score"],
                        "strict_pass": graded["strict_pass"],
                        "reasons": graded["reasons"],
                    }
                    with lock:
                        if reducer_used:
                            counters["synthesized"] += 1
                        if graded["strict_pass"]:
                            counters["strict_passes"] += 1
                        if reducer_used and graded["strict_pass"]:
                            counters["verified_synthesized"] += 1
                        log_fh.write(json.dumps(event) + "\n")
                        log_fh.flush()
                        done_idx = counters["done"] + 1
                        print(
                            f"[{done_idx:03d}/{total_pending:03d}] {task['id']} (try {attempt}): "
                            f"reducer={moa_headers.get('x-moa-reducer', '?')} "
                            f"workers_ok={moa_headers.get('x-moa-workers-ok', '?')} "
                            f"score={graded['score']}",
                            file=sys.stderr,
                        )
                    if reducer_used and graded["strict_pass"]:
                        if args.delay_s > 0:
                            time.sleep(args.delay_s)
                        break
                except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                    event = {
                        "ts": int(time.time()),
                        "task_id": task["id"],
                        "split": task["split"],
                        "attempt": attempt,
                        "error": str(exc),
                    }
                    with lock:
                        log_fh.write(json.dumps(event) + "\n")
                        log_fh.flush()
                        print(
                            f"[{counters['done'] + 1:03d}/{total_pending:03d}] "
                            f"{task['id']} (try {attempt}): ERR {exc}",
                            file=sys.stderr,
                        )
                if args.delay_s > 0:
                    time.sleep(args.delay_s)
            with lock:
                counters["done"] += 1

        max_workers = max(1, args.workers)
        if max_workers == 1:
            for task in pending:
                _run_one(task)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_run_one, task) for task in pending]
                for fut in as_completed(futures):
                    fut.result()

    summary = {
        "tasks_in_split": len(tasks),
        "skipped_resumed": len(tasks) - len(pending),
        "tasks_attempted": len(pending),
        "reducer_turns_observed": counters["synthesized"],
        "teacher_strict_passes": counters["strict_passes"],
        "verified_synthesized_turns": counters["verified_synthesized"],
        "log_path": str(args.log),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
