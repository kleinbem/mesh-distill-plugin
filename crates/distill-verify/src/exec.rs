//! Sandboxed deterministic execution graders for SQLite SQL, `jq`, and Python (`v2`–`v4.1`).
//!
//! # Threat Model
//!
//! These graders are designed for local-operator benchmark evaluation and distillation dataset
//! curation. The Python runner applies defense-in-depth in-process restrictions (`-I -S -B`,
//! cleared environment, isolated scratch working directory, `setrlimit`, AST allowlisting,
//! restricted builtins, and `sys.addaudithook`) rather than OS-level container/namespace
//! isolation, and should not be exposed as a multi-tenant untrusted code execution service.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use distill_core::{
    ExecCase, ExecKind, ParseJsonOutcome, SchemaMode, Task, parse_strict_json_object,
};
use regex::Regex;
use rusqlite::Connection;
use rusqlite::types::ValueRef;
use serde_json::{Number, Value};

use crate::rubric::GradedTaskResult;

const EXEC_TIMEOUT: Duration = Duration::from_secs(2);
const SQL_MAX_VM_OPS: i64 = 200_000;
const MAX_SUBPROCESS_BYTES: u64 = 1 << 20;

static SQL_SELECT_OR_WITH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:SELECT|WITH)\b").expect("valid sql prefix regex"));
static SQL_FORBIDDEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|VACUUM|REPLACE\s+INTO|REINDEX)\b",
    )
    .expect("valid sql forbidden regex")
});

const PY_RUNNER: &str = r#"
import ast, builtins, json, os, sys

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
    data = json.dumps(obj).encode("utf-8")
    os.write(_result_fd, data)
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
FORBIDDEN_ATTRS = {
    "__bases__","__builtins__","__class__","__code__","__dict__",
    "__globals__","__mro__","__subclasses__",
}

payload = json.loads(sys.stdin.read())
sys.stdin.close()
code = payload["code"]
try:
    tree = ast.parse(code)
except SyntaxError as exc:
    _emit({"ok": False, "violation": False, "error": f"python syntax error: {exc.msg}"})
    raise SystemExit(0)

has_solve = False
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "solve":
        has_solve = True
    elif isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                _emit({"ok": False, "violation": True, "error": f"forbidden python import: {alias.name}"})
                raise SystemExit(0)
    elif isinstance(node, ast.ImportFrom):
        root = (node.module or "").split(".")[0]
        if root not in ALLOWED_IMPORTS:
            _emit({"ok": False, "violation": True, "error": f"forbidden python import: {node.module}"})
            raise SystemExit(0)
    elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
        _emit({"ok": False, "violation": True, "error": f"forbidden python identifier: {node.id}"})
        raise SystemExit(0)
    elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
        _emit({"ok": False, "violation": True, "error": f"forbidden python attribute: {node.attr}"})
        raise SystemExit(0)

if not has_solve:
    _emit({"ok": False, "violation": False, "error": "missing def solve(data)"})
    raise SystemExit(0)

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

code_obj = compile(tree, "<solution>", "exec")
sys.addaudithook(_audit)

ns = {"__name__": "__exec_eval__", "__builtins__": _safe_builtins}
try:
    exec(code_obj, ns, ns)
    fn = ns.get("solve")
    if not callable(fn):
        _emit({"ok": False, "violation": False, "error": "missing callable solve(data)"})
    else:
        outputs = [fn(item) for item in payload["cases"]]
        _emit({"ok": True, "violation": False, "outputs": outputs})
except BaseException as exc:
    msg = f"{type(exc).__name__}: {exc}"
    is_viol = isinstance(exc, RuntimeError) and str(exc).startswith("sandbox blocked")
    _emit({"ok": False, "violation": is_viol, "error": msg})
"#;

/// Compare two JSON values strictly on type (`bool != int`), using relative tolerance `tol` on numbers.
#[must_use]
pub fn canonical_equal(actual: &Value, expected: &Value, tol: f64) -> bool {
    match (actual, expected) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Number(a), Value::Number(b)) => {
            if let (Some(ai), Some(bi)) = (a.as_i64(), b.as_i64()) {
                return ai == bi;
            }
            if let (Some(au), Some(bu)) = (a.as_u64(), b.as_u64()) {
                return au == bu;
            }
            let Some(af) = a.as_f64() else {
                return false;
            };
            let Some(bf) = b.as_f64() else {
                return false;
            };
            if !af.is_finite() || !bf.is_finite() {
                return false;
            }
            (af - bf).abs() <= tol * bf.abs().max(1.0)
        }
        (Value::String(a), Value::String(b)) => a == b,
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|(x, y)| canonical_equal(x, y, tol))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, av)| b.get(k).is_some_and(|bv| canonical_equal(av, bv, tol)))
        }
        _ => false,
    }
}

fn strip_sql_comments_and_literals(sql: &str) -> String {
    let bytes = sql.as_bytes();
    let mut out = String::with_capacity(sql.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'-' if i + 1 < bytes.len() && bytes[i + 1] == b'-' => {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                out.push(' ');
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'*' => {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
                out.push(' ');
            }
            quote @ (b'\'' | b'"') => {
                out.push(char::from(quote));
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == quote {
                        if i + 1 < bytes.len() && bytes[i + 1] == quote {
                            i += 2;
                            continue;
                        }
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                out.push(char::from(quote));
            }
            b'`' => {
                out.push('`');
                let mut j = i + 1;
                let mut closed = false;
                while j < bytes.len() {
                    if bytes[j] == b'`' {
                        if j + 1 < bytes.len() && bytes[j + 1] == b'`' {
                            j += 2;
                            continue;
                        }
                        j += 1;
                        closed = true;
                        break;
                    }
                    j += 1;
                }
                if closed {
                    out.push('`');
                    i = j;
                } else {
                    i += 1;
                }
            }
            b'[' => {
                out.push('[');
                if let Some(rel_end) = bytes[i + 1..].iter().position(|&b| b == b']') {
                    out.push(']');
                    i = i + 1 + rel_end + 1;
                } else {
                    i += 1;
                }
            }
            _ => {
                let ch = sql[i..].chars().next().unwrap_or(' ');
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

fn check_sql_safety(sql: &str) -> Result<(), (String, bool)> {
    let cleaned = strip_sql_comments_and_literals(sql);
    let cleaned = cleaned.trim();
    if cleaned.is_empty() {
        return Err(("empty SQL query".to_string(), false));
    }
    let trimmed = cleaned.trim_end_matches(';').trim();
    if trimmed.contains(';') {
        return Err(("multi-statement SQL is forbidden".to_string(), true));
    }
    if !SQL_SELECT_OR_WITH_RE.is_match(trimmed) {
        return Err(("SQL must start with SELECT or WITH".to_string(), true));
    }
    if SQL_FORBIDDEN_RE.is_match(trimmed) {
        return Err(("forbidden mutating or DDL SQL keyword".to_string(), true));
    }
    Ok(())
}

fn strip_jq_comments(expr: &str) -> String {
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len());
    let mut i = 0;
    let mut in_string = false;
    let mut interp_depths: Vec<u32> = Vec::new();
    while i < bytes.len() {
        if in_string {
            if bytes[i] == b'\\' {
                out.push('\\');
                i += 1;
                if let Some(ch) = expr[i..].chars().next() {
                    if ch == '(' {
                        interp_depths.push(1);
                        in_string = false;
                    }
                    out.push(ch);
                    i += ch.len_utf8();
                }
                continue;
            }
            if bytes[i] == b'"' {
                in_string = false;
                out.push('"');
                i += 1;
                continue;
            }
        } else if bytes[i] == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        } else if bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(' ');
            continue;
        } else if let Some(depth) = interp_depths.last_mut() {
            if bytes[i] == b'(' {
                *depth += 1;
            } else if bytes[i] == b')' {
                *depth -= 1;
                if *depth == 0 {
                    interp_depths.pop();
                    in_string = true;
                }
            }
        }
        let ch = expr[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn contains_forbidden_jq_ident(expr: &str) -> bool {
    const FORBIDDEN: &[&[u8]] = &[
        b"env",
        b"$ENV",
        b"input_filename",
        b"debug",
        b"import",
        b"include",
    ];
    let stripped = strip_jq_comments(expr);
    let bytes = stripped.as_bytes();
    let mut i = 0;
    let mut in_string = false;
    let mut interp_depths: Vec<u32> = Vec::new();
    let mut delim_stack: Vec<u8> = Vec::new();
    while i < bytes.len() {
        if in_string {
            if bytes[i] == b'\\' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'(' {
                    interp_depths.push(1);
                    delim_stack.push(b'(');
                    in_string = false;
                }
                i = (i + 2).min(bytes.len());
                continue;
            }
            if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if let Some(depth) = interp_depths.last_mut() {
            if bytes[i] == b'(' {
                *depth += 1;
            } else if bytes[i] == b')' {
                *depth -= 1;
                if *depth == 0 {
                    interp_depths.pop();
                    if delim_stack.last() == Some(&b'(') {
                        delim_stack.pop();
                    }
                    in_string = true;
                    i += 1;
                    continue;
                }
            }
        }
        if matches!(bytes[i], b'{' | b'[' | b'(') {
            delim_stack.push(bytes[i]);
            i += 1;
            continue;
        }
        if matches!(bytes[i], b'}' | b']' | b')') {
            let expected_open = match bytes[i] {
                b'}' => b'{',
                b']' => b'[',
                _ => b'(',
            };
            if delim_stack.last() == Some(&expected_open) {
                delim_stack.pop();
            }
            i += 1;
            continue;
        }
        let prev_blocks = i > 0
            && matches!(
                bytes[i - 1],
                b'.' | b'"' | b'\'' | b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_'
            );
        if !prev_blocks {
            for tok in FORBIDDEN {
                if bytes[i..].starts_with(tok) {
                    let end = i + tok.len();
                    let next_word = end < bytes.len()
                        && matches!(bytes[end], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_');
                    if !next_word {
                        let is_obj_key = !tok.starts_with(b"$")
                            && delim_stack.last() == Some(&b'{')
                            && is_jq_object_key(bytes, i, end);
                        if !is_obj_key {
                            return true;
                        }
                    }
                }
            }
        }
        i += 1;
    }
    false
}

fn is_jq_object_key(bytes: &[u8], start: usize, end: usize) -> bool {
    let next_non_ws = bytes[end..]
        .iter()
        .copied()
        .find(|b| !b.is_ascii_whitespace());
    if next_non_ws == Some(b':') {
        return true;
    }
    let prev_non_ws = bytes[..start]
        .iter()
        .rev()
        .copied()
        .find(|b| !b.is_ascii_whitespace());
    matches!(prev_non_ws, Some(b'{' | b',')) && matches!(next_non_ws, Some(b',' | b'}'))
}

fn check_jq_safety(expr: &str) -> Result<(), (String, bool)> {
    if expr.trim().is_empty() {
        return Err(("empty jq expression".to_string(), false));
    }
    if contains_forbidden_jq_ident(expr) {
        return Err(("forbidden jq host-environment operator".to_string(), true));
    }
    Ok(())
}

fn utf8_lossy_len(bytes: &[u8]) -> usize {
    bytes
        .utf8_chunks()
        .map(|chunk| {
            chunk
                .valid()
                .len()
                .saturating_add(if chunk.invalid().is_empty() { 0 } else { 3 })
        })
        .fold(0usize, usize::saturating_add)
}

fn run_sql_case(setup_sql: &str, query: &str) -> Result<Value, String> {
    let mut conn = Connection::open_in_memory().map_err(|e| format!("sqlite open: {e}"))?;
    conn.execute_batch(setup_sql)
        .map_err(|e| format!("sqlite setup error: {e}"))?;
    conn.execute_batch("PRAGMA hard_heap_limit = 67108864; PRAGMA query_only = ON;")
        .map_err(|e| format!("sqlite query_only error: {e}"))?;
    conn.set_limit(
        rusqlite::limits::Limit::SQLITE_LIMIT_LENGTH,
        i32::try_from(MAX_SUBPROCESS_BYTES).unwrap_or(i32::MAX),
    )
    .map_err(|e| format!("sqlite limit error: {e}"))?;

    let start = Instant::now();
    let mut vm_ops: i64 = 0;
    conn.progress_handler(
        1_000,
        Some(move || {
            vm_ops += 1_000;
            vm_ops > SQL_MAX_VM_OPS || start.elapsed() > EXEC_TIMEOUT
        }),
    )
    .map_err(|e| format!("sqlite progress_handler error: {e}"))?;
    let mut stmt = conn
        .prepare(query)
        .map_err(|e| format!("sqlite error: {e}"))?;
    if !stmt.readonly() {
        return Err("non-readonly SQLite statement".to_string());
    }
    let col_count = stmt.column_count();
    let mut rows = stmt.query([]).map_err(|e| format!("sqlite error: {e}"))?;
    let mut out_rows = Vec::new();
    let mut row_steps: i64 = 0;
    let mut total_bytes: usize = 0;
    let max_bytes = usize::try_from(MAX_SUBPROCESS_BYTES).unwrap_or(usize::MAX);

    while let Some(row) = rows.next().map_err(|e| format!("sqlite error: {e}"))? {
        row_steps += 1;
        if row_steps > SQL_MAX_VM_OPS || start.elapsed() > EXEC_TIMEOUT {
            return Err("sqlite execution exceeded step/time bound".to_string());
        }
        let mut vals = Vec::with_capacity(col_count);
        for col in 0..col_count {
            let vref = row
                .get_ref(col)
                .map_err(|e| format!("sqlite column error: {e}"))?;
            let cell_bytes = match vref {
                ValueRef::Null => 4,
                ValueRef::Integer(_) | ValueRef::Real(_) => 8,
                ValueRef::Text(bytes) => utf8_lossy_len(bytes),
                ValueRef::Blob(bytes) => bytes.len().saturating_mul(2),
            };
            total_bytes = total_bytes
                .checked_add(cell_bytes)
                .filter(|&n| n <= max_bytes)
                .ok_or_else(|| "sqlite result exceeded byte limit".to_string())?;
            let json_val = match vref {
                ValueRef::Null => Value::Null,
                ValueRef::Integer(i) => Value::Number(i.into()),
                ValueRef::Real(f) => Number::from_f64(f).map_or(Value::Null, Value::Number),
                ValueRef::Text(bytes) => Value::String(String::from_utf8_lossy(bytes).into_owned()),
                ValueRef::Blob(bytes) => Value::String(hex::encode(bytes)),
            };
            vals.push(json_val);
        }
        out_rows.push(Value::Array(vals));
    }
    Ok(Value::Array(out_rows))
}

fn run_piped_with_timeout(
    mut child: std::process::Child,
    stdin_payload: Vec<u8>,
    timeout: Duration,
) -> Result<std::process::Output, String> {
    let stdin_thr = child.stdin.take().map(|mut stdin| {
        std::thread::spawn(move || {
            let _ = stdin.write_all(&stdin_payload);
        })
    });
    let out_pipe = child.stdout.take();
    let err_pipe = child.stderr.take();
    let out_thr = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(p) = out_pipe {
            let _ = p.take(MAX_SUBPROCESS_BYTES + 1).read_to_end(&mut buf);
        }
        buf
    });
    let err_thr = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(p) = err_pipe {
            let _ = p.take(MAX_SUBPROCESS_BYTES + 1).read_to_end(&mut buf);
        }
        buf
    });

    let start = Instant::now();
    let mut exit_status = None;
    let status = loop {
        if exit_status.is_none() {
            match child.try_wait() {
                Ok(Some(status)) => exit_status = Some(status),
                Ok(None) => {}
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("try_wait failed: {e}"));
                }
            }
        }
        if let Some(status) = exit_status
            && out_thr.is_finished()
            && err_thr.is_finished()
            && stdin_thr
                .as_ref()
                .is_none_or(std::thread::JoinHandle::is_finished)
        {
            break status;
        }
        if start.elapsed() >= timeout {
            if exit_status.is_none() {
                let _ = child.kill();
                let _ = child.wait();
            }
            // Do not join reader threads on timeout: a forked grandchild
            // holding the pipe open would block `read_to_end`.
            drop(stdin_thr);
            drop(out_thr);
            drop(err_thr);
            return Err("execution timed out".to_string());
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    if let Some(t) = stdin_thr {
        let _ = t.join();
    }
    let stdout = out_thr.join().unwrap_or_default();
    let stderr = err_thr.join().unwrap_or_default();
    if stdout.len() as u64 > MAX_SUBPROCESS_BYTES || stderr.len() as u64 > MAX_SUBPROCESS_BYTES {
        return Err("subprocess output exceeded byte limit".to_string());
    }
    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

fn probe_verified_binary(
    candidate: &std::path::Path,
    probe_arg: &str,
    expected_prefix: Option<&str>,
) -> bool {
    let Ok(child) = Command::new(candidate)
        .arg(probe_arg)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return false;
    };
    let Ok(out) = run_piped_with_timeout(child, Vec::new(), PROBE_TIMEOUT) else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    if let Some(prefix) = expected_prefix {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        return stdout.trim_start().starts_with(prefix) || stderr.trim_start().starts_with(prefix);
    }
    true
}

fn resolve_verified_binary(
    candidates: &[&str],
    probe_arg: &str,
    expected_prefix: Option<&str>,
    search_path: Option<&std::ffi::OsStr>,
) -> PathBuf {
    if let Some(path_os) = search_path {
        let dirs: Vec<PathBuf> = std::env::split_paths(path_os).collect();
        let exts: &[&str] = if cfg!(windows) { &[".exe", ""] } else { &[""] };
        for base in candidates {
            for dir in &dirs {
                for ext in exts {
                    let full = dir.join(format!("{base}{ext}"));
                    if full.is_file() && probe_verified_binary(&full, probe_arg, expected_prefix) {
                        return std::path::absolute(&full).unwrap_or(full);
                    }
                }
            }
        }
    }
    PathBuf::from(candidates[0])
}

static JQ_BIN: LazyLock<PathBuf> = LazyLock::new(|| {
    let path_os = std::env::var_os("PATH");
    resolve_verified_binary(&["jq"], "--version", None, path_os.as_deref())
});
static PYTHON_BIN: LazyLock<PathBuf> = LazyLock::new(|| {
    let path_os = std::env::var_os("PATH");
    resolve_verified_binary(
        &["python3", "python"],
        "--version",
        Some("Python 3."),
        path_os.as_deref(),
    )
});

fn apply_sandbox_env(cmd: &mut Command) {
    cmd.env_clear();
    #[cfg(windows)]
    for key in ["SystemRoot", "SystemDrive", "WINDIR"] {
        if let Some(val) = std::env::var_os(key) {
            cmd.env(key, val);
        }
    }
}

fn run_jq_case(expr: &str, input: &Value) -> Result<Value, String> {
    let payload = serde_json::to_vec(input).map_err(|e| e.to_string())?;
    let mut cmd = Command::new(&*JQ_BIN);
    cmd.args(["-c", "--", expr])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    apply_sandbox_env(&mut cmd);
    let child = cmd.spawn().map_err(|e| format!("jq spawn failed: {e}"))?;

    let output = run_piped_with_timeout(child, payload, EXEC_TIMEOUT)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let first = stderr.lines().next().unwrap_or("non-zero exit");
        return Err(format!("jq error: {first}"));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() != 1 {
        return Err(format!(
            "jq produced {} JSON values, expected 1",
            lines.len()
        ));
    }
    serde_json::from_str(lines[0]).map_err(|e| format!("jq produced invalid JSON: {e}"))
}

fn run_python_cases(code: &str, cases: &[ExecCase]) -> Result<Vec<Value>, (String, bool)> {
    let inputs: Vec<Value> = cases
        .iter()
        .map(|c| c.input.clone().unwrap_or(Value::Null))
        .collect();
    let payload = serde_json::json!({ "code": code, "cases": inputs });
    let bytes = serde_json::to_vec(&payload).map_err(|e| (e.to_string(), false))?;
    let sandbox_dir =
        tempfile::tempdir().map_err(|e| (format!("python sandbox dir failed: {e}"), false))?;
    let mut cmd = Command::new(&*PYTHON_BIN);
    cmd.args(["-I", "-S", "-B", "-c", PY_RUNNER])
        .current_dir(sandbox_dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    apply_sandbox_env(&mut cmd);
    let child = cmd
        .spawn()
        .map_err(|e| (format!("python spawn failed: {e}"), false))?;

    let output = run_piped_with_timeout(child, bytes, EXEC_TIMEOUT).map_err(|e| (e, false))?;
    if !output.status.success() {
        return Err(("python runner exited non-zero".to_string(), false));
    }
    let resp: Value = serde_json::from_slice(&output.stdout)
        .map_err(|_| ("python runner produced non-JSON".to_string(), false))?;
    if resp.get("ok").and_then(Value::as_bool) != Some(true) {
        let violation = resp
            .get("violation")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let err = resp
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("python execution failed")
            .to_string();
        return Err((err, violation));
    }
    let arr = resp
        .get("outputs")
        .and_then(Value::as_array)
        .cloned()
        .ok_or_else(|| ("python runner returned no outputs".to_string(), false))?;
    if arr.len() != cases.len() {
        return Err((
            format!(
                "python runner returned {} outputs for {} cases",
                arr.len(),
                cases.len()
            ),
            false,
        ));
    }
    Ok(arr)
}

#[derive(Debug)]
struct CaseEvalOutcome {
    ran_without_error: bool,
    all_matched: bool,
    violation: bool,
    error: Option<String>,
}

fn eval_cases(kind: ExecKind, solution: &str, cases: &[ExecCase]) -> CaseEvalOutcome {
    if cases.is_empty() {
        return CaseEvalOutcome {
            ran_without_error: true,
            all_matched: true,
            violation: false,
            error: None,
        };
    }
    match kind {
        ExecKind::Sql => {
            for (idx, case) in cases.iter().enumerate() {
                let setup = case.setup_sql.as_deref().unwrap_or_default();
                match run_sql_case(setup, solution) {
                    Ok(actual) => {
                        if !canonical_equal(&actual, &case.expected, 1e-6) {
                            return CaseEvalOutcome {
                                ran_without_error: true,
                                all_matched: false,
                                violation: false,
                                error: Some(format!("sql case {idx} mismatch")),
                            };
                        }
                    }
                    Err(err) => {
                        return CaseEvalOutcome {
                            ran_without_error: false,
                            all_matched: false,
                            violation: false,
                            error: Some(err),
                        };
                    }
                }
            }
            CaseEvalOutcome {
                ran_without_error: true,
                all_matched: true,
                violation: false,
                error: None,
            }
        }
        ExecKind::Jq => {
            for (idx, case) in cases.iter().enumerate() {
                let input = case.input.as_ref().unwrap_or(&Value::Null);
                match run_jq_case(solution, input) {
                    Ok(actual) => {
                        if !canonical_equal(&actual, &case.expected, 1e-6) {
                            return CaseEvalOutcome {
                                ran_without_error: true,
                                all_matched: false,
                                violation: false,
                                error: Some(format!("jq case {idx} mismatch")),
                            };
                        }
                    }
                    Err(err) => {
                        return CaseEvalOutcome {
                            ran_without_error: false,
                            all_matched: false,
                            violation: false,
                            error: Some(err),
                        };
                    }
                }
            }
            CaseEvalOutcome {
                ran_without_error: true,
                all_matched: true,
                violation: false,
                error: None,
            }
        }
        ExecKind::Python => match run_python_cases(solution, cases) {
            Ok(outputs) => {
                for (idx, (actual, case)) in outputs.iter().zip(cases.iter()).enumerate() {
                    if !canonical_equal(actual, &case.expected, 1e-6) {
                        return CaseEvalOutcome {
                            ran_without_error: true,
                            all_matched: false,
                            violation: false,
                            error: Some(format!("python case {idx} mismatch")),
                        };
                    }
                }
                CaseEvalOutcome {
                    ran_without_error: true,
                    all_matched: true,
                    violation: false,
                    error: None,
                }
            }
            Err((err, violation)) => CaseEvalOutcome {
                ran_without_error: false,
                all_matched: false,
                violation,
                error: Some(err),
            },
        },
    }
}

fn run_verified_solution(
    exec_kind: ExecKind,
    solution: &str,
    public_cases: &[ExecCase],
    hidden_cases: &[ExecCase],
    checks: &mut BTreeMap<String, bool>,
    reasons: &mut Vec<String>,
) -> bool {
    if public_cases.is_empty() && hidden_cases.is_empty() {
        reasons.push("exec task defines no public or hidden test cases".to_string());
        return false;
    }
    let preflight = match exec_kind {
        ExecKind::Sql => check_sql_safety(solution),
        ExecKind::Jq => check_jq_safety(solution),
        ExecKind::Python => {
            if public_cases.is_empty() {
                run_python_cases(solution, &[]).map(|_| ())
            } else {
                Ok(())
            }
        }
    };
    if let Err((err, is_viol)) = preflight {
        reasons.push(err);
        return is_viol;
    }

    let pub_out = eval_cases(exec_kind, solution, public_cases);
    let mut grounding_violation = pub_out.violation;
    checks.insert("safe_and_valid".to_string(), pub_out.ran_without_error);
    checks.insert(
        "public_pass".to_string(),
        pub_out.ran_without_error && pub_out.all_matched,
    );
    if let Some(err) = pub_out.error {
        reasons.push(format!("public: {err}"));
    }
    if pub_out.ran_without_error {
        let hid_out = eval_cases(exec_kind, solution, hidden_cases);
        grounding_violation |= hid_out.violation;
        checks.insert(
            "hidden_pass".to_string(),
            hid_out.ran_without_error && hid_out.all_matched,
        );
        if let Some(err) = hid_out.error {
            reasons.push(format!("hidden: {err}"));
        }
    }
    grounding_violation
}

/// Deterministically grade an execution-verified `jq` / SQLite / Python task (`0..=100`).
#[must_use]
pub fn grade_exec_task(
    task: &Task,
    exec_kind: ExecKind,
    schema_mode: SchemaMode,
    public_cases: &[ExecCase],
    hidden_cases: &[ExecCase],
    raw_output: &str,
) -> GradedTaskResult {
    let parse_out = parse_strict_json_object(raw_output);
    let (parsed_opt, is_strict_json, parse_err) = match parse_out {
        ParseJsonOutcome::StrictObject(m) => (Some(m), true, None),
        ParseJsonOutcome::WrappedObject { object, reason } => (Some(object), false, Some(reason)),
        ParseJsonOutcome::Invalid { reason } => (None, false, Some(reason)),
    };

    let mut checks = BTreeMap::new();
    checks.insert("strict_json".to_string(), is_strict_json);
    checks.insert("schema_exact".to_string(), false);
    checks.insert("safe_and_valid".to_string(), false);
    checks.insert("public_pass".to_string(), false);
    checks.insert("hidden_pass".to_string(), false);

    let mut reasons = Vec::new();
    if let Some(err) = parse_err {
        reasons.push(err);
    }
    let mut grounding_violation = false;
    let mut should_escalate = true;

    let required_keys = schema_mode.required_keys();
    if let Some(parsed) = parsed_opt {
        let exact_keys = match schema_mode {
            SchemaMode::PlanFirst => parsed
                .keys()
                .map(String::as_str)
                .eq(required_keys.iter().copied()),
            SchemaMode::Compact => {
                parsed.len() == required_keys.len()
                    && required_keys.iter().all(|k| parsed.contains_key(*k))
            }
        };
        let non_empty = exact_keys
            && required_keys.iter().all(|k| {
                parsed
                    .get(*k)
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty())
            });
        let kind_str = parsed
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let valid_kind = non_empty && kind_str == exec_kind.as_str();
        checks.insert("schema_exact".to_string(), valid_kind);

        if !exact_keys {
            let got: Vec<&String> = parsed.keys().collect();
            reasons.push(format!("keys mismatch: got {got:?}"));
        } else if !non_empty {
            reasons.push("empty or non-string field".to_string());
        } else if !valid_kind {
            reasons.push(format!("expected kind={exec_kind}, got {kind_str:?}"));
        }

        if valid_kind {
            let solution = parsed
                .get("solution")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim();
            grounding_violation = run_verified_solution(
                exec_kind,
                solution,
                public_cases,
                hidden_cases,
                &mut checks,
                &mut reasons,
            );
            let safe_and_valid = checks.get("safe_and_valid").copied().unwrap_or(false);
            should_escalate = !(is_strict_json && valid_kind && safe_and_valid);
        }
    }

    let style_score =
        u32::from(checks["strict_json"]) * 20 + u32::from(checks["schema_exact"]) * 20;
    let reasoning_score = u32::from(checks["safe_and_valid"]) * 20
        + u32::from(checks["public_pass"]) * 20
        + u32::from(checks["hidden_pass"]) * 20;
    let score = style_score + reasoning_score;

    GradedTaskResult {
        task_id: task.id.clone(),
        split: task.split.as_str().to_string(),
        score,
        style_score,
        reasoning_score,
        strict_pass: score == 100,
        grounding_violation,
        should_escalate,
        elapsed_ms: 0.0,
        checks,
        reasons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_env_clears_inherited_vars_and_resolver_skips_non_working_entries() {
        let mut cmd = Command::new(&*PYTHON_BIN);
        apply_sandbox_env(&mut cmd);
        let out = cmd
            .args([
                "-I",
                "-S",
                "-c",
                "import os; print('PATH' in os.environ or 'HOME' in os.environ)",
            ])
            .output()
            .expect("spawn sandboxed python");
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "False");

        let dir = tempfile::tempdir().expect("tempdir");
        let dir_collision = dir.path().join("dir_entry");
        std::fs::create_dir_all(dir_collision.join("jq")).expect("create dir collision");
        let real_parent = JQ_BIN.parent().expect("jq parent").to_path_buf();
        let joined = std::env::join_paths([dir_collision, real_parent]).expect("join_paths");
        let resolved = resolve_verified_binary(&["jq"], "--version", None, Some(&joined));
        assert!(resolved.is_file(), "resolved={}", resolved.display());
        assert!(resolved.is_absolute(), "resolved={}", resolved.display());

        // Relative PATH entries must resolve to an absolute path so `.current_dir(...)` works.
        let rel_probe = resolve_verified_binary(
            &["python3", "python"],
            "--version",
            Some("Python 3."),
            Some(std::ffi::OsStr::new(".")),
        );
        if rel_probe.is_file() {
            assert!(rel_probe.is_absolute());
        }
    }

    #[cfg(unix)]
    #[test]
    fn resolver_prefers_python3_over_earlier_python2_and_times_out_hung_probes() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let early_py2_dir = dir.path().join("early_py2");
        let hung_dir = dir.path().join("hung_dir");
        std::fs::create_dir_all(&early_py2_dir).expect("early_py2");
        std::fs::create_dir_all(&hung_dir).expect("hung_dir");

        let fake_py2 = early_py2_dir.join("python");
        std::fs::write(&fake_py2, "#!/bin/sh\necho 'Python 2.7.18' >&2\nexit 0\n")
            .expect("write fake py2");
        std::fs::set_permissions(&fake_py2, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake py2");

        let hung_py3 = hung_dir.join("python3");
        std::fs::write(&hung_py3, "#!/bin/sh\nsleep 30\n").expect("write hung py3");
        std::fs::set_permissions(&hung_py3, std::fs::Permissions::from_mode(0o755))
            .expect("chmod hung py3");

        let real_py_parent = PYTHON_BIN.parent().expect("python parent").to_path_buf();
        let joined =
            std::env::join_paths([early_py2_dir, hung_dir, real_py_parent]).expect("join_paths");
        let started = Instant::now();
        let resolved = resolve_verified_binary(
            &["python3", "python"],
            "--version",
            Some("Python 3."),
            Some(&joined),
        );
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "hung probe with forked child must time out promptly, took {:?}",
            started.elapsed()
        );
        assert_ne!(resolved, fake_py2);
        assert_ne!(resolved, hung_py3);
        assert!(resolved.is_absolute());
        assert!(resolved.is_file());
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn python_sandbox_enforces_256_mib_memory_cap() {
        let cases = vec![ExecCase {
            input: Some(serde_json::json!(1)),
            setup_sql: None,
            expected: serde_json::json!(1),
        }];
        let err = run_python_cases(
            "def solve(data):\n    buf = bytearray(320 * 1024 * 1024)\n    return len(buf)\n",
            &cases,
        )
        .expect_err("allocation above 256 MiB cap must fail");
        assert!(
            err.0.contains("MemoryError"),
            "expected MemoryError, got: {err:?}"
        );
    }

    #[test]
    fn sql_safety_allows_bracketed_and_backtick_identifiers() {
        assert!(check_sql_safety("SELECT [update], `delete;drop` FROM t").is_ok());
        assert!(check_sql_safety("SELECT `a``update` FROM t").is_ok());
        assert!(check_sql_safety("SELECT 1 [ ; DROP TABLE t").is_err());
        assert!(check_sql_safety("SELECT 1 ` ; DROP TABLE t").is_err());
        assert!(check_sql_safety("UPDATE t SET x = 1").is_err());
    }

    #[test]
    fn jq_safety_allows_object_keys_but_rejects_host_calls() {
        assert!(check_jq_safety("{env}").is_ok());
        assert!(check_jq_safety("{ env , a: 1 }").is_ok());
        assert!(check_jq_safety("{ # comment\n env , a: 1 }").is_ok());
        assert!(check_jq_safety(r#"{"env": .env, env: 1}"#).is_ok());
        assert!(check_jq_safety(r#""\({env})""#).is_ok());

        assert!(check_jq_safety("{k: env}").is_err());
        assert!(check_jq_safety("{a: # {\nenv, b: 1}").is_err());
        assert!(check_jq_safety("{a: (1, env, 2)}").is_err());
        assert!(check_jq_safety(r#""\(env)""#).is_err());
    }

    #[test]
    fn sqlite_rejects_oversized_result_bytes() {
        let setup = "CREATE TABLE t (b BLOB); INSERT INTO t VALUES (zeroblob(600000)); INSERT INTO t VALUES (zeroblob(600000));";
        let err = run_sql_case(setup, "SELECT b FROM t").expect_err("over-limit result must fail");
        assert!(
            err.contains("byte limit") || err.contains("string or blob too big"),
            "unexpected error: {err}"
        );

        let err = run_sql_case(
            "",
            "SELECT CAST(replace(hex(zeroblob(400000)), '00', x'80') AS TEXT)",
        )
        .expect_err("lossy UTF-8 expansion over 1 MiB must fail");
        assert!(err.contains("byte limit"), "unexpected error: {err}");
    }

    #[cfg(unix)]
    #[test]
    fn piped_timeout_rejects_overflow_and_grandchild_open_pipe() {
        let child = Command::new(&*PYTHON_BIN)
            .args([
                "-c",
                "import sys; sys.stdout.buffer.write(b'a' * (1024 * 1024 + 8))",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn python");
        let err = run_piped_with_timeout(child, Vec::new(), Duration::from_secs(2))
            .expect_err("over-limit output must fail");
        assert!(err.contains("byte limit"), "unexpected error: {err}");

        let started = Instant::now();
        let child = Command::new("sh")
            .args(["-c", "sleep 30 & exit 0"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn sh");
        let err = run_piped_with_timeout(child, Vec::new(), Duration::from_millis(200))
            .expect_err("inherited open pipe must time out");
        assert!(err.contains("timed out"), "unexpected error: {err}");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "timeout took too long: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn python_hidden_only_task_validates_ast_before_scoring() {
        let task = Task {
            id: "py-hidden-only".to_string(),
            split: distill_core::Split::Eval,
            prompt: "return x + 1".to_string(),
            system_prompt: None,
            spec: distill_core::TaskSpec::Control {
                answer_any: Vec::new(),
                answer_forbidden: Vec::new(),
            },
            raw_json: Value::Null,
        };
        let hidden = vec![ExecCase {
            input: Some(serde_json::json!(1)),
            setup_sql: None,
            expected: serde_json::json!(2),
        }];

        let bad_raw = serde_json::json!({
            "kind": "python",
            "solution": "def broken(:",
            "why": "increment input"
        })
        .to_string();
        let bad_res = grade_exec_task(
            &task,
            ExecKind::Python,
            SchemaMode::Compact,
            &[],
            &hidden,
            &bad_raw,
        );
        assert_eq!(bad_res.score, 40);
        assert!(!bad_res.checks["safe_and_valid"]);
        assert!(!bad_res.checks["public_pass"]);
        assert!(bad_res.should_escalate);

        let good_raw = serde_json::json!({
            "kind": "python",
            "solution": "def solve(data):\n    return data + 1\n",
            "why": "increment input"
        })
        .to_string();
        let good_res = grade_exec_task(
            &task,
            ExecKind::Python,
            SchemaMode::Compact,
            &[],
            &hidden,
            &good_raw,
        );
        assert_eq!(good_res.score, 100);
        assert!(!good_res.should_escalate);
    }
}
