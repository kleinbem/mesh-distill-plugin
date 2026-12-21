"""Execution-verified deterministic grader for jq, SQLite SQL, and pure Python tasks."""

from __future__ import annotations

import ast
import contextlib
import errno
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import IO, Any, cast

from .schema import (
    EXEC_PLAN_REQUIRED_KEYS,
    EXEC_REQUIRED_KEYS,
    VALID_EXEC_KINDS,
    parse_strict_json,
)

_EXEC_TIMEOUT_S = 2.0
_MAX_SUBPROCESS_OUTPUT_BYTES = 262_144
_SQL_MAX_VM_STEPS = 200_000
_STDIN_CLOSED_ERRNOS = frozenset({errno.EPIPE, errno.EINVAL})

_JQ_FORBIDDEN_TOKENS = ("env", "$ENV", "input_filename", "debug", "import", "include")

_SQL_FORBIDDEN_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|VACUUM|REPLACE\s+INTO|REINDEX)\b",
    re.IGNORECASE,
)

_PY_ALLOWED_IMPORTS = frozenset(
    {
        "bisect",
        "calendar",
        "collections",
        "copy",
        "csv",
        "datetime",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "ipaddress",
        "itertools",
        "json",
        "math",
        "re",
        "statistics",
        "string",
        "typing",
    }
)

_PY_FORBIDDEN_NAMES = frozenset(
    {
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

_PY_FORBIDDEN_ATTRS = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__class__",
        "__code__",
        "__dict__",
        "__globals__",
        "__mro__",
        "__subclasses__",
    }
)

_PY_RUNNER_SCRIPT = r"""
import builtins, json, os, sys

ALLOWED_IMPORTS = {
    "bisect","calendar","collections","copy","csv","datetime","decimal",
    "fractions","functools","heapq","ipaddress","itertools",
    "json","math","re","statistics","string","typing",
}
_INTERNAL_IMPORTS = ALLOWED_IMPORTS | {"_strptime"}
for _pre in tuple(_INTERNAL_IMPORTS) + ("collections.abc",):
    __import__(_pre)
__import__("datetime").datetime.strptime("2026-01-01", "%Y-%m-%d")

_result_fd = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr

def _emit(obj):
    os.write(_result_fd, json.dumps(obj).encode("utf-8"))
    os.close(_result_fd)

try:
    import resource
    for _lim_name, _bounds in (
        ("RLIMIT_CPU", (2, 2)),
        ("RLIMIT_AS", (256 * 1024 * 1024, 256 * 1024 * 1024)),
        ("RLIMIT_FSIZE", (0, 0)),
    ):
        _lim = getattr(resource, _lim_name, None)
        if _lim is not None:
            try:
                resource.setrlimit(_lim, _bounds)
            except (OSError, ValueError):
                pass
except ImportError:
    if sys.platform == "win32":
        import ctypes

        class _JobBasicLimit(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _JobExtendedLimit(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JobBasicLimit),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        _k32.CreateJobObjectW.restype = ctypes.c_void_p
        _k32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        _k32.SetInformationJobObject.restype = ctypes.c_int
        _k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        _k32.AssignProcessToJobObject.restype = ctypes.c_int
        _k32.GetCurrentProcess.argtypes = []
        _k32.GetCurrentProcess.restype = ctypes.c_void_p
        _hjob = _k32.CreateJobObjectW(None, None)
        _info = _JobExtendedLimit()
        _info.BasicLimitInformation.LimitFlags = 0x00000100
        _info.ProcessMemoryLimit = 256 * 1024 * 1024
        if (
            not _hjob
            or not _k32.SetInformationJobObject(
                _hjob, 9, ctypes.byref(_info), ctypes.sizeof(_info)
            )
            or not _k32.AssignProcessToJobObject(_hjob, _k32.GetCurrentProcess())
        ):
            raise RuntimeError(
                f"failed to enforce Windows job memory limit: {ctypes.get_last_error()}"
            )
        del ctypes, _JobBasicLimit, _IoCounters, _JobExtendedLimit, _k32, _hjob, _info
        for _mod in [
            m for m in list(sys.modules) if m == "_ctypes" or m == "ctypes" or m.startswith("ctypes.")
        ]:
            sys.modules.pop(_mod, None)
        del _mod

FORBIDDEN_NAMES = {
    "__builtins__","__import__","__loader__","__spec__","breakpoint",
    "compile","delattr","eval","exec","getattr","globals","input","locals",
    "open","setattr","vars",
}

_orig_import = builtins.__import__
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in _INTERNAL_IMPORTS:
        raise ImportError(f"forbidden import: {name}")
    return _orig_import(name, globals, locals, fromlist, level)

_safe_builtins = {
    k: getattr(builtins, k)
    for k in dir(builtins)
    if k not in FORBIDDEN_NAMES and not k.startswith("_")
}
_safe_builtins["__import__"] = _safe_import
_safe_builtins["__build_class__"] = builtins.__build_class__
_safe_builtins["__name__"] = "__exec_eval__"

payload = json.loads(sys.stdin.read())
sys.stdin.close()
code = payload["code"]
cases = payload["cases"]
code_obj = compile(code, "<solution>", "exec")

_BLOCKED_EVENTS = (
    "os.", "subprocess.", "socket.", "urllib.", "http.", "ftplib.",
    "smtplib.", "poplib.", "imaplib.", "telnetlib.", "ctypes.",
    "mmap.", "fcntl.", "pty.", "syslog.", "webbrowser.", "sqlite3.",
    "shutil.", "tempfile.", "glob.", "pathlib.", "cpython.run_",
)
def _audit(event, args):
    if event == "open":
        raise RuntimeError("sandbox blocked file open")
    if event == "import":
        if args and isinstance(args[0], str) and args[0].split(".")[0] in _INTERNAL_IMPORTS:
            return
        raise RuntimeError(f"sandbox blocked import: {args}")
    if event.startswith(_BLOCKED_EVENTS):
        raise RuntimeError(f"sandbox blocked event: {event}")

sys.addaudithook(_audit)

ns = {"__name__": "__exec_eval__", "__builtins__": _safe_builtins}
try:
    exec(code_obj, ns, ns)
    fn = ns.get("solve")
    if not callable(fn):
        _emit({"ok": False, "error": "missing callable solve(data)"})
    else:
        outputs = [fn(item) for item in cases]
        _emit({"ok": True, "outputs": outputs})
except BaseException as exc:
    is_viol = isinstance(exc, RuntimeError) and str(exc).startswith("sandbox blocked")
    _emit({"ok": False, "violation": is_viol, "error": f"{type(exc).__name__}: {exc}"})
"""


def canonical_equal(actual: Any, expected: Any, *, tol: float = 1e-6) -> bool:
    """Compare JSON-compatible values strictly on type (bool != int) with float tolerance."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if expected is None or actual is None:
        return actual is None and expected is None
    if type(expected) is int and type(actual) is int:
        return actual == expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        try:
            af, bf = float(actual), float(expected)
        except OverflowError:
            return False
        if not math.isfinite(af) or not math.isfinite(bf):
            return False
        return abs(af - bf) <= tol * max(1.0, abs(bf))
    if isinstance(expected, str) and isinstance(actual, str):
        return actual == expected
    if isinstance(expected, list) and isinstance(actual, list):
        exp_list = cast(list[Any], expected)  # type: ignore[redundant-cast]
        act_list = cast(list[Any], actual)  # type: ignore[redundant-cast]
        return len(act_list) == len(exp_list) and all(
            canonical_equal(a, b, tol=tol) for a, b in zip(act_list, exp_list, strict=True)
        )
    if isinstance(expected, dict) and isinstance(actual, dict):
        exp_dict = cast(dict[str, Any], expected)
        act_dict = cast(dict[str, Any], actual)
        return set(act_dict.keys()) == set(exp_dict.keys()) and all(
            canonical_equal(act_dict[k], exp_dict[k], tol=tol) for k in exp_dict
        )
    return False


def _strip_sql_comments_and_literals(sql: str) -> str:
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
        elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            out.append(" ")
        elif ch in {"'", '"'}:
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(quote)
        else:
            out.append(ch)
            i += 1
    return "".join(out).strip()


def _check_sql_safety(sql: str) -> str | None:
    cleaned = _strip_sql_comments_and_literals(sql)
    if not cleaned:
        return "empty SQL query"
    trimmed = cleaned.rstrip(";").strip()
    if ";" in trimmed:
        return "multi-statement SQL is forbidden"
    if not re.match(r"^(?:SELECT|WITH)\b", trimmed, re.IGNORECASE):
        return "SQL must start with SELECT or WITH"
    if _SQL_FORBIDDEN_RE.search(trimmed):
        return "forbidden mutating or DDL SQL keyword"
    return None


def _run_sql_case(setup_sql: str, query: str) -> tuple[bool, Any, str | None]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(setup_sql)
        steps = 0
        t0 = time.monotonic()

        def _progress() -> int:
            nonlocal steps
            steps += 1000
            return (
                1 if (steps > _SQL_MAX_VM_STEPS or time.monotonic() - t0 > _EXEC_TIMEOUT_S) else 0
            )

        def _authorizer(
            action: int, _arg1: str | None, _arg2: str | None, _db: str | None, _trig: str | None
        ) -> int:
            if action in {
                sqlite3.SQLITE_SELECT,
                sqlite3.SQLITE_READ,
                sqlite3.SQLITE_FUNCTION,
                sqlite3.SQLITE_RECURSIVE,
            }:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        conn.set_progress_handler(_progress, 1000)
        conn.set_authorizer(_authorizer)
        rows = [list(row) for row in conn.execute(query).fetchall()]
        return True, rows, None
    except sqlite3.Error as exc:
        return False, None, f"sqlite error: {exc}"
    finally:
        conn.close()


def _contains_forbidden_jq_ident(expr: str) -> bool:
    i = 0
    n = len(expr)
    in_string = False
    interp_depths: list[int] = []
    word_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
    block_prev = word_chars | {".", '"', "'"}
    while i < n:
        ch = expr[i]
        if in_string:
            if ch == "\\":
                if i + 1 < n and expr[i + 1] == "(":
                    interp_depths.append(1)
                    in_string = False
                i = min(n, i + 2)
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if interp_depths:
            if ch == "(":
                interp_depths[-1] += 1
            elif ch == ")":
                interp_depths[-1] -= 1
                if interp_depths[-1] == 0:
                    interp_depths.pop()
                    in_string = True
                    i += 1
                    continue
        if not (i > 0 and expr[i - 1] in block_prev):
            for tok in _JQ_FORBIDDEN_TOKENS:
                if expr.startswith(tok, i):
                    end = i + len(tok)
                    if not (end < n and expr[end] in word_chars):
                        return True
        i += 1
    return False


def _check_jq_safety(expr: str) -> str | None:
    if not expr.strip():
        return "empty jq expression"
    if _contains_forbidden_jq_ident(expr):
        return "forbidden jq host-environment operator"
    return None


def _sandbox_env() -> dict[str, str]:
    if sys.platform == "win32":
        return {
            k: os.environ[k] for k in ("SystemRoot", "SystemDrive", "WINDIR") if k in os.environ
        }
    return {}


def _run_bounded_subprocess(
    argv: list[str],
    *,
    stdin_text: str,
    timeout_s: float,
    env: dict[str, str],
    cwd: str | Path | None = None,
    max_output_bytes: int = _MAX_SUBPROCESS_OUTPUT_BYTES,
) -> tuple[int | None, str, str, str | None]:
    """Run `argv` with bounded stdout/stderr byte capture (`(rc, stdout, stderr, limit_reason)`)."""
    proc = subprocess.Popen(  # noqa: S603 - explicit argv list, shell=False
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=env,
    )
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    overflow_flag = [False]

    def _drain(pipe: IO[bytes] | None, sink: list[bytes]) -> None:
        if pipe is None:
            return
        total = 0
        try:
            while True:
                chunk = pipe.read(16_384)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_output_bytes:
                    overflow_flag[0] = True
                    proc.kill()
                    break
                sink.append(chunk)
        finally:
            pipe.close()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    try:
        if proc.stdin is not None:
            try:
                try:
                    proc.stdin.write(stdin_text.encode("utf-8"))
                except OSError as exc:
                    if exc.errno not in _STDIN_CLOSED_ERRNOS:
                        raise
            finally:
                try:
                    proc.stdin.close()
                except OSError as exc:
                    if exc.errno not in _STDIN_CLOSED_ERRNOS:
                        raise

        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            t_out.join(timeout=0.5)
            t_err.join(timeout=0.5)
            return None, "", "", "timed out"
    except BaseException:
        with contextlib.suppress(OSError):
            proc.kill()
        with contextlib.suppress(OSError):
            proc.wait(timeout=1.0)
        t_out.join(timeout=0.5)
        t_err.join(timeout=0.5)
        raise

    t_out.join(timeout=0.5)
    t_err.join(timeout=0.5)
    if overflow_flag[0]:
        return None, "", "", f"output exceeded {max_output_bytes} byte limit"
    stdout_s = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr_s = b"".join(err_chunks).decode("utf-8", errors="replace")
    return rc, stdout_s, stderr_s, None


def _run_jq_case(expr: str, input_data: Any) -> tuple[bool, Any, str | None]:
    jq_bin = shutil.which("jq")
    if jq_bin is None:
        return False, None, "jq binary not found on PATH"
    rc, stdout_s, stderr_s, limit_err = _run_bounded_subprocess(
        [jq_bin, "-c", "--", expr],
        stdin_text=json.dumps(input_data),
        timeout_s=_EXEC_TIMEOUT_S,
        env=_sandbox_env(),
    )
    if limit_err is not None:
        return False, None, f"jq execution {limit_err}"
    if rc != 0:
        err = (stderr_s or stdout_s).strip().splitlines()[:1]
        return False, None, f"jq error: {err[0] if err else 'non-zero exit'}"
    lines = [ln for ln in stdout_s.splitlines() if ln.strip()]
    if len(lines) != 1:
        return False, None, f"jq produced {len(lines)} JSON values, expected 1"
    try:
        return True, json.loads(lines[0]), None
    except json.JSONDecodeError as exc:
        return False, None, f"jq produced invalid JSON: {exc.msg}"


def _check_python_safety(code: str) -> tuple[bool, str | None, bool]:
    """Return (is_valid_ast, error_reason, is_safety_violation)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"python syntax error: {exc.msg}", False

    has_solve = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "solve":
            has_solve = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _PY_ALLOWED_IMPORTS:
                    return False, f"forbidden python import: {alias.name}", True
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _PY_ALLOWED_IMPORTS:
                return False, f"forbidden python import: {node.module}", True
        elif isinstance(node, ast.Name) and node.id in _PY_FORBIDDEN_NAMES:
            return False, f"forbidden python identifier: {node.id}", True
        elif isinstance(node, ast.Attribute) and node.attr in _PY_FORBIDDEN_ATTRS:
            return False, f"forbidden python attribute: {node.attr}", True

    if not has_solve:
        return False, "missing def solve(data)", False
    return True, None, False


def _run_python_cases(code: str, inputs: list[Any]) -> tuple[bool, list[Any], str | None, bool]:
    payload = json.dumps({"code": code, "cases": inputs})
    with tempfile.TemporaryDirectory() as sandbox_cwd:
        rc, stdout_s, stderr_s, limit_err = _run_bounded_subprocess(
            [sys.executable, "-I", "-S", "-B", "-c", _PY_RUNNER_SCRIPT],
            stdin_text=payload,
            timeout_s=_EXEC_TIMEOUT_S,
            cwd=sandbox_cwd,
            env=_sandbox_env(),
        )
    if limit_err is not None:
        return False, [], f"python execution {limit_err}", False
    if rc != 0:
        err = (stderr_s or stdout_s).strip().splitlines()[-1:]
        return (
            False,
            [],
            f"python runner failed: {err[0] if err else 'exit ' + str(rc)}",
            False,
        )
    try:
        resp = json.loads(stdout_s)
    except json.JSONDecodeError:
        return False, [], "python runner produced non-JSON output", False
    if not isinstance(resp, dict):
        return False, [], "python runner produced non-object JSON output", False
    if not resp.get("ok"):
        return (
            False,
            [],
            str(resp.get("error") or "python execution failed"),
            bool(resp.get("violation")),
        )
    outputs: object = resp.get("outputs")
    if not isinstance(outputs, list) or len(outputs) != len(inputs):
        return (
            False,
            [],
            f"python runner returned {len(outputs) if isinstance(outputs, list) else 0} outputs, expected {len(inputs)}",
            False,
        )
    return True, outputs, None, False


def _eval_cases(
    kind: str, solution: str, cases: list[dict[str, Any]]
) -> tuple[bool, bool, str | None, bool]:
    """Return (ran_without_error, all_matched, first_error_reason, is_violation)."""
    if not cases:
        return True, True, None, False

    if kind == "jq":
        for idx, case in enumerate(cases):
            ok, actual, err = _run_jq_case(solution, case["input"])
            if not ok:
                return False, False, err, False
            if not canonical_equal(actual, case["expected"]):
                return True, False, f"jq case {idx} mismatch: got {actual!r}", False
        return True, True, None, False

    if kind == "sql":
        for idx, case in enumerate(cases):
            ok, actual, err = _run_sql_case(case["setup_sql"], solution)
            if not ok:
                return False, False, err, False
            if not canonical_equal(actual, case["expected"]):
                return True, False, f"sql case {idx} mismatch: got {actual!r}", False
        return True, True, None, False

    if kind == "python":
        ok, outputs, err, is_viol = _run_python_cases(solution, [c["input"] for c in cases])
        if not ok:
            return False, False, err, is_viol
        for idx, (actual, case) in enumerate(zip(outputs, cases, strict=True)):
            if not canonical_equal(actual, case["expected"]):
                return True, False, f"python case {idx} mismatch: got {actual!r}", False
        return True, True, None, False

    return False, False, f"unsupported exec_kind: {kind!r}", False


def grade_exec_response(task: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Grade one execution-verified jq/sql/python response (0-100)."""
    parsed, is_strict_json, parse_err = parse_strict_json(raw_output)
    checks = {
        "strict_json": is_strict_json,
        "schema_exact": False,
        "safe_and_valid": False,
        "public_pass": False,
        "hidden_pass": False,
    }
    reasons: list[str] = []
    grounding_violation = False
    should_escalate = True

    if parse_err:
        reasons.append(parse_err)

    expected_kind = str(task["exec_kind"])
    required_keys = (
        EXEC_PLAN_REQUIRED_KEYS if task.get("schema_mode") == "plan_first" else EXEC_REQUIRED_KEYS
    )
    if parsed is not None:
        exact_keys = (
            tuple(parsed.keys()) == required_keys
            if task.get("schema_mode") == "plan_first"
            else set(parsed.keys()) == set(required_keys)
        )
        non_empty = exact_keys and all(
            isinstance(parsed.get(k), str) and bool(parsed[k].strip()) for k in required_keys
        )
        valid_kind = (
            non_empty and parsed["kind"] in VALID_EXEC_KINDS and parsed["kind"] == expected_kind
        )
        checks["schema_exact"] = valid_kind
        if not exact_keys:
            reasons.append(f"keys mismatch: got {sorted(parsed.keys())}")
        elif not non_empty:
            reasons.append("empty or non-string field")
        elif not valid_kind:
            reasons.append(f"expected kind={expected_kind!r}, got {parsed.get('kind')!r}")

        if valid_kind:
            pub_cases = cast(list[dict[str, Any]], task.get("public_cases", []))
            hid_cases = cast(list[dict[str, Any]], task.get("hidden_cases", []))
            if not pub_cases and not hid_cases:
                reasons.append("exec task defines no public or hidden test cases")
                should_escalate = True
                style_score = (20 if checks["strict_json"] else 0) + (
                    20 if checks["schema_exact"] else 0
                )
                return {
                    "task_id": task["id"],
                    "split": task["split"],
                    "score": style_score,
                    "style_score": style_score,
                    "reasoning_score": 0,
                    "strict_pass": False,
                    "grounding_violation": False,
                    "should_escalate": should_escalate,
                    "checks": checks,
                    "reasons": reasons,
                }
            solution = parsed["solution"].strip()
            safety_err: str | None = None
            is_violation = False
            if expected_kind == "jq":
                safety_err = _check_jq_safety(solution)
                is_violation = safety_err is not None and "forbidden" in safety_err
            elif expected_kind == "sql":
                safety_err = _check_sql_safety(solution)
                is_violation = safety_err is not None and (
                    "forbidden" in safety_err or "SELECT" in safety_err
                )
            elif expected_kind == "python":
                ast_ok, safety_err, is_violation = _check_python_safety(solution)
                if ast_ok:
                    safety_err = None

            if safety_err is not None:
                grounding_violation = is_violation
                reasons.append(safety_err)
            else:
                if pub_cases:
                    pub_ran, pub_ok, pub_err, pub_viol = _eval_cases(
                        expected_kind,
                        solution,
                        pub_cases,
                    )
                    grounding_violation = grounding_violation or pub_viol
                    checks["safe_and_valid"] = pub_ran
                    checks["public_pass"] = pub_ran and pub_ok
                    if pub_err:
                        reasons.append(f"public: {pub_err}")

                    if pub_ran:
                        hid_ran, hid_ok, hid_err, hid_viol = _eval_cases(
                            expected_kind,
                            solution,
                            hid_cases,
                        )
                        grounding_violation = grounding_violation or hid_viol
                        checks["hidden_pass"] = hid_ran and hid_ok
                        if hid_err:
                            reasons.append(f"hidden: {hid_err}")
                else:
                    hid_ran, hid_ok, hid_err, hid_viol = _eval_cases(
                        expected_kind,
                        solution,
                        hid_cases,
                    )
                    grounding_violation = grounding_violation or hid_viol
                    checks["safe_and_valid"] = hid_ran
                    checks["public_pass"] = hid_ran and hid_ok
                    checks["hidden_pass"] = hid_ran and hid_ok
                    if hid_err:
                        reasons.append(f"hidden: {hid_err}")

            should_escalate = not (is_strict_json and valid_kind and checks["safe_and_valid"])

    style_score = (20 if checks["strict_json"] else 0) + (20 if checks["schema_exact"] else 0)
    reasoning_score = (
        (20 if checks["safe_and_valid"] else 0)
        + (20 if checks["public_pass"] else 0)
        + (20 if checks["hidden_pass"] else 0)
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
