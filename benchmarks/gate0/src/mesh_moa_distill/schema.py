"""Shared schema and system prompt for the Rust/Nix/jj CLI diagnosis task family."""

from __future__ import annotations

import json
import re
import urllib.parse
from typing import Any, cast

VALID_TOOLS = frozenset({"cargo", "rustc", "nix", "nixos-rebuild", "jj", "systemd"})

VALID_CATEGORIES = frozenset(
    {
        "linker",
        "feature_flag",
        "borrow_checker",
        "flake_lock",
        "impermanence",
        "sandbox",
        "bookmark",
        "permissions",
        "unit_ordering",
    }
)

REQUIRED_KEYS = ("tool", "category", "diagnosis_cmd", "fix_cmd", "why")

VALID_EXEC_KINDS = frozenset({"jq", "sql", "python"})

EXEC_REQUIRED_KEYS = ("kind", "solution", "why")

EXEC_PLAN_REQUIRED_KEYS = ("kind", "plan", "solution")

EXEC_SYSTEM_PROMPT = (
    "You solve deterministic jq, SQLite SQL, and pure-Python data transformation tasks.\n"
    "Reply with ONLY one raw JSON object and nothing else (no markdown fences, no prose).\n"
    "Exact keys required:\n"
    '- "kind": one of "jq", "sql", "python"\n'
    '- "solution": the exact executable jq filter, single read-only SQLite SELECT/WITH query, '
    "or pure-Python code defining `def solve(data):` using only standard-library pure logic\n"
    '- "why": one concise sentence explaining the approach'
)

EXEC_PLAN_SYSTEM_PROMPT = (
    "You solve deterministic jq, SQLite SQL, and pure-Python data transformation tasks.\n"
    "Reply with ONLY one raw JSON object and nothing else (no markdown fences, no prose).\n"
    "Exact keys required in this exact order:\n"
    '- "kind": one of "jq", "sql", "python"\n'
    '- "plan": 1-3 concise sentences planning the exact transformation steps, variable bindings '
    "(such as `as $x`), and edge cases BEFORE writing the solution\n"
    '- "solution": the exact executable jq filter, single read-only SQLite SELECT/WITH query, '
    "or pure-Python code defining `def solve(data):` using only standard-library pure logic"
)

SYSTEM_PROMPT = (
    "You diagnose Rust, Cargo, Nix/NixOS, Jujutsu (jj), and systemd CLI failures.\n"
    "Reply with ONLY one raw JSON object and nothing else (no markdown fences, no prose).\n"
    "Exact keys required:\n"
    '- "tool": one of "cargo", "rustc", "nix", "nixos-rebuild", "jj", "systemd"\n'
    '- "category": one of "linker", "feature_flag", "borrow_checker", "flake_lock", '
    '"impermanence", "sandbox", "bookmark", "permissions", "unit_ordering"\n'
    '- "diagnosis_cmd": one read-only shell command to inspect or confirm the root cause\n'
    '- "fix_cmd": one concrete shell command or minimal CLI invocation that fixes the issue\n'
    '- "why": one concise sentence explaining the root cause'
)

CONTROL_SYSTEM_PROMPT = (
    "Answer concisely in plain text. Follow any formatting instruction in the user prompt."
)

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_JSON_DECODER = json.JSONDecoder()


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks outside valid JSON object/array literals.

    Preserves literal <think> tags that appear inside JSON string values (for example
    inside a SQL or jq `solution` string).
    """
    out: list[str] = []
    idx = 0
    length = len(text)
    while idx < length:
        if text.startswith("<think>", idx):
            end_idx = text.find("</think>", idx + len("<think>"))
            if end_idx != -1:
                idx = end_idx + len("</think>")
                while idx < length and text[idx].isspace():
                    idx += 1
                continue
        ch = text[idx]
        if ch in "{[":
            try:
                _, end_pos = _JSON_DECODER.raw_decode(text, idx)
            except (json.JSONDecodeError, RecursionError):
                pass
            else:
                out.append(text[idx:end_pos])
                idx = end_pos
                continue
        out.append(ch)
        idx += 1
    return "".join(out).strip()


def normalize_prompt(text: str) -> str:
    """Normalize prompt text for deterministic prompt matching and leak detection."""
    return " ".join(text.split())


def parse_strict_json(raw: str) -> tuple[dict[str, Any] | None, bool, str | None]:
    """Parse raw model output.

    Returns (parsed_object, is_strict_json, error_reason).
    is_strict_json is True only when raw (after stripping whitespace/thinking)
    parses directly as a JSON object without markdown fences or surrounding prose.
    """
    cleaned = strip_thinking(raw)
    if not cleaned:
        return None, False, "empty output"

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return cast(dict[str, Any], obj), True, None
        return None, False, f"expected JSON object, got {type(obj).__name__}"
    except json.JSONDecodeError:
        pass

    for fence in ("```json", "```JSON", "```"):
        open_idx = cleaned.find(fence)
        if open_idx != -1:
            after_open = cleaned[open_idx + len(fence) :]
            close_idx = after_open.find("```")
            if close_idx != -1:
                try:
                    obj = json.loads(after_open[:close_idx].strip())
                    if isinstance(obj, dict):
                        return (
                            cast(dict[str, Any], obj),
                            False,
                            "wrapped in non-JSON text or markdown fence",
                        )
                except json.JSONDecodeError:
                    pass

    # Fallback extraction for diagnostics only (strict_json stays False).
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return (
                    cast(dict[str, Any], obj),
                    False,
                    "wrapped in non-JSON text or markdown fence",
                )
        except json.JSONDecodeError as exc:
            return None, False, f"invalid JSON: {exc.msg}"

    return None, False, "no JSON object found"


def validate_http_url(url: str) -> str:
    """Reject non-HTTP(S) URL schemes before opening with urllib."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"unsupported URL (expected http:// or https://): {url!r}")
    return url


def build_task_messages(task: dict[str, Any]) -> list[dict[str, str]]:
    """Build OpenAI chat messages for a benchmark task."""
    custom_system = task.get("system_prompt")
    if isinstance(custom_system, str) and custom_system.strip():
        system = custom_system
    elif task.get("split") in {"control", "train_replay"}:
        system = CONTROL_SYSTEM_PROMPT
    elif task.get("task_type") == "exec":
        system = (
            EXEC_PLAN_SYSTEM_PROMPT
            if task.get("schema_mode") == "plan_first"
            else EXEC_SYSTEM_PROMPT
        )
    else:
        system = SYSTEM_PROMPT
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": task["prompt"]},
    ]
