# ruff: noqa: S104, S608
"""Generate and self-verify the v2 execution-verified benchmark (prompts/exec_tasks.jsonl).

Every jq, SQLite SQL, and pure-Python task ships with 1 visible public test case and 2+
hidden edge-case tests, plus a reference solution staged to a temporary file and verified via
`mesh-distill verify-suite` before atomically replacing the JSONL file.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _normalize_prompt(text: str) -> str:
    return " ".join(text.split()).lower()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _write_and_verify_suite(out_path: Path, payload: str) -> bool:
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        bin_path = shutil.which("mesh-distill")
        if bin_path:
            subprocess.run([bin_path, "verify-suite", "--tasks", str(tmp_path)], check=True)  # noqa: S603
            verified = True
        else:
            print(
                "warning: mesh-distill not found on PATH; wrote unverified suite",
                file=sys.stderr,
            )
            verified = False
        tmp_path.replace(out_path)
        return verified
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _make_jq(
    tid: str,
    split: str,
    spec: str,
    pub_in: Any,
    pub_out: Any,
    hidden: list[tuple[Any, Any]],
    ref: str,
) -> dict[str, Any]:
    prompt = (
        f"Write a jq filter for this task:\n{spec}\n\n"
        f"Example input:\n{json.dumps(pub_in, separators=(',', ':'))}\n"
        f"Example output:\n{json.dumps(pub_out, separators=(',', ':'))}"
    )
    return {
        "id": tid,
        "split": split,
        "task_type": "exec",
        "exec_kind": "jq",
        "prompt": prompt,
        "public_cases": [{"input": pub_in, "expected": pub_out}],
        "hidden_cases": [{"input": inp, "expected": out} for inp, out in hidden],
        "reference_solution": ref,
    }


def _make_sql(
    tid: str,
    split: str,
    schema_desc: str,
    spec: str,
    pub_setup: str,
    pub_out: list[list[Any]],
    hidden: list[tuple[str, list[list[Any]]]],
    ref: str,
) -> dict[str, Any]:
    prompt = (
        f"Write a single read-only SQLite SELECT/WITH query for this task:\n{spec}\n\n"
        f"Schema:\n{schema_desc}\n\n"
        f"Example setup:\n{pub_setup.strip()}\n"
        f"Example rows:\n{json.dumps(pub_out, separators=(',', ':'))}"
    )
    return {
        "id": tid,
        "split": split,
        "task_type": "exec",
        "exec_kind": "sql",
        "prompt": prompt,
        "public_cases": [{"setup_sql": pub_setup, "expected": pub_out}],
        "hidden_cases": [{"setup_sql": setup, "expected": out} for setup, out in hidden],
        "reference_solution": ref,
    }


def _make_py(
    tid: str,
    split: str,
    spec: str,
    pub_in: Any,
    pub_out: Any,
    hidden: list[tuple[Any, Any]],
    ref: str,
) -> dict[str, Any]:
    prompt = (
        f"Write pure Python defining `def solve(data):` for this task:\n{spec}\n\n"
        f"Example input:\n{json.dumps(pub_in, separators=(',', ':'))}\n"
        f"Example output:\n{json.dumps(pub_out, separators=(',', ':'))}"
    )
    return {
        "id": tid,
        "split": split,
        "task_type": "exec",
        "exec_kind": "python",
        "prompt": prompt,
        "public_cases": [{"input": pub_in, "expected": pub_out}],
        "hidden_cases": [{"input": inp, "expected": out} for inp, out in hidden],
        "reference_solution": ref,
    }


def _build_jq_train() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    idx = 0

    def add(spec: str, pub_in: Any, pub_out: Any, hidden: list[tuple[Any, Any]], ref: str) -> None:
        nonlocal idx
        idx += 1
        tasks.append(_make_jq(f"train-jq-{idx:02d}", "train", spec, pub_in, pub_out, hidden, ref))

    # 1-10: Filtering, sorting, null-safe selection, field extraction
    add(
        'From an array of service objects `{name, status, cpu}`, return the `name`s where `status == "up"` and `cpu <= 80`, sorted alphabetically.',
        [
            {"name": "b", "status": "up", "cpu": 50},
            {"name": "a", "status": "up", "cpu": 90},
            {"name": "c", "status": "down", "cpu": 10},
            {"name": "a2", "status": "up", "cpu": 80},
        ],
        ["a2", "b"],
        [([], []), ([{"name": "x", "status": "up", "cpu": 81}], [])],
        '[.[] | select(.status == "up" and .cpu <= 80) | .name] | sort',
    )
    add(
        "From an array of `{id, retries}`, return the sum of `retries` (treating missing or null `retries` as 0). Return 0 for an empty array.",
        [{"id": 1, "retries": 2}, {"id": 2, "retries": None}, {"id": 3}],
        2,
        [([], 0), ([{"id": 1, "retries": 0}, {"id": 2, "retries": 5}], 5)],
        "map(.retries // 0) | add // 0",
    )
    add(
        "From `{items: [{sku, price, qty}]}`, return the total cost (`price * qty`) summed over items with `qty > 0`.",
        {
            "items": [
                {"sku": "a", "price": 10, "qty": 2},
                {"sku": "b", "price": 5, "qty": 0},
                {"sku": "c", "price": 3, "qty": 4},
            ]
        },
        32,
        [({"items": []}, 0), ({"items": [{"sku": "x", "price": 7, "qty": -1}]}, 0)],
        "[.items[] | select(.qty > 0) | .price * .qty] | add // 0",
    )
    add(
        "From an array of `{host, mem_gb}`, return the `host` with the largest `mem_gb` (break ties by lexicographically smallest `host`). Return null if empty.",
        [{"host": "n2", "mem_gb": 16}, {"host": "n1", "mem_gb": 16}, {"host": "n3", "mem_gb": 8}],
        "n1",
        [([], None), ([{"host": "solo", "mem_gb": 4}], "solo")],
        "if length == 0 then null else sort_by([-.mem_gb, .host]) | .[0].host end",
    )
    add(
        "From an array of `{id, tags}` where `tags` may be null or missing, return a sorted deduplicated array of all tags.",
        [
            {"id": 1, "tags": ["nix", "rust"]},
            {"id": 2, "tags": None},
            {"id": 3, "tags": ["rust", "gpu"]},
        ],
        ["gpu", "nix", "rust"],
        [([], []), ([{"id": 1}, {"id": 2, "tags": []}], [])],
        "[.[] | (.tags // [])[]] | unique",
    )
    add(
        "From `{nodes: [{id, region, gpu}]}`, return the count of nodes per `region` as an object `{region: count}`.",
        {
            "nodes": [
                {"id": "1", "region": "eu", "gpu": True},
                {"id": "2", "region": "us", "gpu": False},
                {"id": "3", "region": "eu", "gpu": False},
            ]
        },
        {"eu": 2, "us": 1},
        [({"nodes": []}, {}), ({"nodes": [{"id": "9", "region": "ap", "gpu": True}]}, {"ap": 1})],
        ".nodes | group_by(.region) | map({key: .[0].region, value: length}) | from_entries",
    )
    add(
        "From an array of `{env, latency_ms}`, group by `env` and return `{env: max_latency_ms}`.",
        [
            {"env": "prod", "latency_ms": 120},
            {"env": "prod", "latency_ms": 45},
            {"env": "dev", "latency_ms": 300},
        ],
        {"dev": 300, "prod": 120},
        [
            ([], {}),
            (
                [{"env": "stage", "latency_ms": 0}, {"env": "stage", "latency_ms": 12}],
                {"stage": 12},
            ),
        ],
        "group_by(.env) | map({key: .[0].env, value: (map(.latency_ms) | max)}) | from_entries",
    )
    add(
        "From an array of `{user, amount}`, return an array of `{user, total}` sorted by `total` descending then `user` ascending.",
        [
            {"user": "bob", "amount": 10},
            {"user": "ada", "amount": 25},
            {"user": "bob", "amount": 15},
        ],
        [{"user": "ada", "total": 25}, {"user": "bob", "total": 25}],
        [
            ([], []),
            (
                [{"user": "z", "amount": 5}, {"user": "a", "amount": 10}],
                [{"user": "a", "total": 10}, {"user": "z", "total": 5}],
            ),
        ],
        "group_by(.user) | map({user: .[0].user, total: (map(.amount) | add)}) | sort_by([-.total, .user])",
    )
    add(
        "From an array of `{id, ts, state}`, keep only the record with the largest `ts` for each `id`, sorted by `id` ascending.",
        [
            {"id": "b", "ts": 1, "state": "init"},
            {"id": "a", "ts": 5, "state": "ok"},
            {"id": "b", "ts": 3, "state": "done"},
        ],
        [{"id": "a", "ts": 5, "state": "ok"}, {"id": "b", "ts": 3, "state": "done"}],
        [
            ([], []),
            (
                [{"id": "x", "ts": 10, "state": "a"}, {"id": "x", "ts": 2, "state": "b"}],
                [{"id": "x", "ts": 10, "state": "a"}],
            ),
        ],
        "group_by(.id) | map(max_by(.ts)) | sort_by(.id)",
    )
    add(
        "From an array of `{path, bytes}`, return the top 2 paths by `bytes` descending (ties broken by `path` ascending).",
        [{"path": "/b", "bytes": 100}, {"path": "/a", "bytes": 100}, {"path": "/c", "bytes": 50}],
        ["/a", "/b"],
        [([], []), ([{"path": "/only", "bytes": 7}], ["/only"])],
        "sort_by([-.bytes, .path]) | .[:2] | map(.path)",
    )

    # 11-20: Object transforms, to_entries/from_entries, null pruning, defaults
    add(
        'Remove every key whose value is `null` or empty string `""` from the top-level input object.',
        {"a": 1, "b": None, "c": "", "d": False, "e": 0},
        {"a": 1, "d": False, "e": 0},
        [({}, {}), ({"x": None, "y": ""}, {})],
        'with_entries(select(.value != null and .value != ""))',
    )
    add(
        "Given `{defaults: {...}, override: {...}}`, shallow-merge `override` over `defaults`, ignoring keys in `override` whose value is `null`.",
        {
            "defaults": {"port": 8080, "tls": True, "host": "0.0.0.0"},
            "override": {"port": 9000, "tls": None},
        },
        {"port": 9000, "tls": True, "host": "0.0.0.0"},
        [
            ({"defaults": {}, "override": {"a": 1, "b": None}}, {"a": 1}),
            ({"defaults": {"k": 0}, "override": {"k": False}}, {"k": False}),
        ],
        ".defaults + (.override | with_entries(select(.value != null)))",
    )
    add(
        'Given an object mapping `service -> port_number`, return an array of strings `"service:port"` sorted by `port` ascending then `service` ascending.',
        {"api": 8080, "ssh": 22, "alt": 8080},
        ["ssh:22", "alt:8080", "api:8080"],
        [({}, []), ({"web": 443}, ["web:443"])],
        'to_entries | sort_by([.value, .key]) | map("\\(.key):\\(.value)")',
    )
    add(
        "Given `{scores: {name: num}}`, return the names whose score is strictly above the mean of all scores, sorted alphabetically. Return `[]` if empty.",
        {"scores": {"a": 10, "b": 20, "c": 30}},
        ["c"],
        [({"scores": {}}, []), ({"scores": {"x": 5, "y": 5}}, [])],
        ".scores | if length == 0 then [] else (to_entries as $e | ($e | map(.value) | add / length) as $avg | [$e[] | select(.value > $avg) | .key] | sort) end",
    )
    add(
        'Given an array of strings `"KEY=VALUE"` (values may contain `=`), return a JSON object mapping each `KEY` to its `VALUE` (last occurrence wins).',
        ["A=1", "B=x=y", "A=2"],
        {"A": "2", "B": "x=y"},
        [([], {}), (["EMPTY="], {"EMPTY": ""})],
        'map(capture("^(?<key>[^=]+)=(?<value>.*)$")) | from_entries',
    )
    add(
        "Given an object mapping `metric -> [numbers]`, return `{metric: sum}` (0 for empty list).",
        {"cpu": [1, 2, 3], "io": [], "mem": [5]},
        {"cpu": 6, "io": 0, "mem": 5},
        [({}, {}), ({"a": [-2, 5]}, {"a": 3})],
        "with_entries(.value = (.value | add // 0))",
    )
    add(
        "Given `{allowed: [keys], record: {...}}`, keep only keys from `record` that appear in `allowed`.",
        {"allowed": ["id", "role"], "record": {"id": 7, "secret": "x", "role": "admin"}},
        {"id": 7, "role": "admin"},
        [({"allowed": [], "record": {"a": 1}}, {}), ({"allowed": ["z"], "record": {"a": 1}}, {})],
        ".allowed as $a | .record | with_entries(select(.key as $k | $a | index($k) != null))",
    )
    add(
        "Given `{old: {k: v}, new: {k: v}}`, return sorted keys that exist in `new` with a strictly larger numeric value than in `old` (ignore keys missing from `old`).",
        {"old": {"a": 1, "b": 5, "c": 3}, "new": {"a": 2, "b": 4, "c": 3, "d": 9}},
        ["a"],
        [
            ({"old": {}, "new": {"x": 1}}, []),
            ({"old": {"z": -5, "a": 0}, "new": {"z": -1, "a": 1}}, ["a", "z"]),
        ],
        ".old as $o | [.new | to_entries[] | .key as $k | select(($o | has($k)) and .value > $o[$k]) | $k] | sort",
    )
    add(
        "Given an array of `[key, value]` pairs, group values into `{key: [values in original order]}`.",
        [["a", 1], ["b", 2], ["a", 3]],
        {"a": [1, 3], "b": [2]},
        [([], {}), ([["k", None], ["k", 0]], {"k": [None, 0]})],
        "reduce .[] as [$k, $v] ({}; .[$k] += [$v])",
    )
    add(
        "Given an object `{name: count}`, invert it into `{count_as_string: [sorted names]}`.",
        {"b": 2, "a": 2, "c": 1},
        {"1": ["c"], "2": ["a", "b"]},
        [({}, {}), ({"x": 0}, {"0": ["x"]})],
        "reduce to_entries[] as $e ({}; .[$e.value | tostring] += [$e.key]) | with_entries(.value |= sort)",
    )

    # 21-35: Joins, nested flattening, reduce accumulators, conditionals
    add(
        "Given `{users: [{id, name}], posts: [{user_id, title}]}`, return an array of `{title, author}` for posts whose `user_id` matches a user, preserving post order.",
        {
            "users": [{"id": 1, "name": "Ada"}, {"id": 2, "name": "Bob"}],
            "posts": [
                {"user_id": 2, "title": "Hi"},
                {"user_id": 9, "title": "Ghost"},
                {"user_id": 1, "title": "Yo"},
            ],
        },
        [{"title": "Hi", "author": "Bob"}, {"title": "Yo", "author": "Ada"}],
        [
            ({"users": [], "posts": [{"user_id": 1, "title": "X"}]}, []),
            ({"users": [{"id": 1, "name": "A"}], "posts": []}, []),
        ],
        "(.users | map({key: (.id | tostring), value: .name}) | from_entries) as $u | [.posts[] | (.user_id | tostring) as $uid | select($u | has($uid)) | {title, author: $u[$uid]}]",
    )
    add(
        'Given an array of `{team, members: [{name, active}]}`, return sorted names of all active members prefixed as `"team/name"`.',
        [
            {
                "team": "core",
                "members": [{"name": "zoe", "active": True}, {"name": "amy", "active": False}],
            },
            {"team": "ops", "members": [{"name": "ben", "active": True}]},
        ],
        ["core/zoe", "ops/ben"],
        [([], []), ([{"team": "t", "members": []}], [])],
        '[.[] | .team as $t | .members[] | select(.active) | "\\($t)/\\(.name)"] | sort',
    )
    add(
        "Given an array of integers, return the running cumulative sum array of the same length.",
        [3, -1, 4, 2],
        [3, 2, 6, 8],
        [([], []), ([5], [5]), ([-2, -3], [-2, -5])],
        "reduce .[] as $x ([]; . + [((last // 0) + $x)])",
    )
    add(
        "Given an array of `{code, ms}`, return `{ok: count_2xx, err: count_gte_400}` where `200 <= code < 300` is ok and `code >= 400` is err (ignore 3xx).",
        [
            {"code": 200, "ms": 10},
            {"code": 301, "ms": 5},
            {"code": 404, "ms": 2},
            {"code": 503, "ms": 9},
            {"code": 204, "ms": 1},
        ],
        {"ok": 2, "err": 2},
        [([], {"ok": 0, "err": 0}), ([{"code": 302, "ms": 1}], {"ok": 0, "err": 0})],
        "{ok: ([.[] | select(.code >= 200 and .code < 300)] | length), err: ([.[] | select(.code >= 400)] | length)}",
    )
    add(
        "Given an array of `{id, deps: [ids]}`, return sorted `id`s that have zero dependencies (`deps` is empty or null).",
        [{"id": "app", "deps": ["lib"]}, {"id": "lib", "deps": []}, {"id": "core", "deps": None}],
        ["core", "lib"],
        [([], []), ([{"id": "a", "deps": ["b"]}], [])],
        "[.[] | select((.deps // []) | length == 0) | .id] | sort",
    )
    add(
        "Given an array of `{name, score}`, partition into `{pass: [sorted names with score>=70], fail: [sorted names with score<70]}`.",
        [{"name": "b", "score": 70}, {"name": "a", "score": 69}, {"name": "c", "score": 95}],
        {"pass": ["b", "c"], "fail": ["a"]},
        [
            ([], {"pass": [], "fail": []}),
            ([{"name": "x", "score": 100}], {"pass": ["x"], "fail": []}),
        ],
        "{pass: ([.[] | select(.score >= 70) | .name] | sort), fail: ([.[] | select(.score < 70) | .name] | sort)}",
    )
    add(
        "Given an array of `{id, ok}` booleans, return the percentage of `ok == true` rounded to 1 decimal place (0.0 if empty).",
        [{"id": 1, "ok": True}, {"id": 2, "ok": False}, {"id": 3, "ok": True}],
        66.7,
        [([], 0.0), ([{"id": 1, "ok": False}], 0.0), ([{"id": 1, "ok": True}], 100.0)],
        "if length == 0 then 0 else (([.[] | select(.ok)] | length) * 1000 / length | round / 10) end",
    )
    add(
        "Given `{matrix: [[ints]]}`, return the sum of each row as an array of ints.",
        {"matrix": [[1, 2, 3], [], [-5, 5]]},
        [6, 0, 0],
        [({"matrix": []}, []), ({"matrix": [[42]]}, [42])],
        ".matrix | map(add // 0)",
    )
    add(
        "Given an array of strings, return a frequency map `{string: count}`.",
        ["a", "b", "a", "c", "a"],
        {"a": 3, "b": 1, "c": 1},
        [([], {}), (["x"], {"x": 1})],
        "reduce .[] as $s ({}; .[$s] += 1)",
    )
    add(
        "Given an array of `{pkg, ver}`, keep only the FIRST occurrence of each `pkg` (preserving original order).",
        [{"pkg": "a", "ver": 1}, {"pkg": "b", "ver": 2}, {"pkg": "a", "ver": 3}],
        [{"pkg": "a", "ver": 1}, {"pkg": "b", "ver": 2}],
        [([], []), ([{"pkg": "x", "ver": 9}, {"pkg": "x", "ver": 1}], [{"pkg": "x", "ver": 9}])],
        "reduce .[] as $x ({seen: {}, out: []}; if .seen[$x.pkg] then . else .seen[$x.pkg] = true | .out += [$x] end) | .out",
    )
    add(
        'Given `{jobs: [{id, dur_s, tags}]}`, return total `dur_s` of jobs whose `tags` array contains `"ci"`.',
        {
            "jobs": [
                {"id": 1, "dur_s": 30, "tags": ["ci", "rust"]},
                {"id": 2, "dur_s": 50, "tags": ["nightly"]},
                {"id": 3, "dur_s": 12, "tags": ["ci"]},
            ]
        },
        42,
        [({"jobs": []}, 0), ({"jobs": [{"id": 1, "dur_s": 9, "tags": []}]}, 0)],
        '[.jobs[] | select((.tags // []) | index("ci") != null) | .dur_s] | add // 0',
    )
    add(
        'Given `{events: [{svc, level}]}`, return an object `{svc: error_count}` ONLY for services that have at least 1 event with `level == "ERROR"`.',
        {
            "events": [
                {"svc": "api", "level": "INFO"},
                {"svc": "db", "level": "ERROR"},
                {"svc": "db", "level": "ERROR"},
                {"svc": "web", "level": "WARN"},
            ]
        },
        {"db": 2},
        [({"events": []}, {}), ({"events": [{"svc": "a", "level": "INFO"}]}, {})],
        'reduce (.events[] | select(.level == "ERROR")) as $e ({}; .[$e.svc] += 1)',
    )
    add(
        "Given an array of `{k, v}` where `v` is an array of ints, return `{k: max_v}` (use `null` if `v` is empty).",
        [{"k": "a", "v": [1, 9, 3]}, {"k": "b", "v": []}],
        {"a": 9, "b": None},
        [([], {}), ([{"k": "z", "v": [-10, -2]}], {"z": -2})],
        "map({key: .k, value: (if (.v | length) == 0 then null else (.v | max) end)}) | from_entries",
    )
    add(
        "Given an array of `{id, parent}` where `parent` may be null, return sorted `id`s of root items (`parent == null`).",
        [{"id": "b", "parent": None}, {"id": "c", "parent": "b"}, {"id": "a", "parent": None}],
        ["a", "b"],
        [([], []), ([{"id": "x", "parent": "y"}], [])],
        "[.[] | select(.parent == null) | .id] | sort",
    )
    add(
        "Given `{a: [ints], b: [ints]}`, return sorted unique integers present in `a` but NOT in `b`.",
        {"a": [3, 1, 2, 3], "b": [2, 4]},
        [1, 3],
        [({"a": [], "b": [1]}, []), ({"a": [5, 5], "b": [5]}, [])],
        "(.a | unique) - (.b | unique)",
    )

    # 36-50: More multi-step transforms, strings, nested structs, tie-breaking, rollups
    add(
        "Given `{a: [ints], b: [ints]}`, return sorted unique integers present in BOTH `a` and `b`.",
        {"a": [4, 2, 1, 2], "b": [2, 3, 4]},
        [2, 4],
        [({"a": [1], "b": [2]}, []), ({"a": [], "b": []}, [])],
        ".b as $b | [.a[] | select(. as $x | $b | index($x) != null)] | unique",
    )
    add(
        "Given an array of `{name, start, end}`, return the total duration `(end - start)` for records where `end > start`.",
        [
            {"name": "a", "start": 10, "end": 25},
            {"name": "b", "start": 5, "end": 5},
            {"name": "c", "start": 8, "end": 4},
        ],
        15,
        [([], 0), ([{"name": "x", "start": 0, "end": 100}], 100)],
        "[.[] | select(.end > .start) | .end - .start] | add // 0",
    )
    add(
        "Given an array of `{host, disks: [{mount, free_gb}]}`, return `{host: total_free_gb}`.",
        [
            {
                "host": "h1",
                "disks": [{"mount": "/", "free_gb": 10}, {"mount": "/data", "free_gb": 40}],
            },
            {"host": "h2", "disks": []},
        ],
        {"h1": 50, "h2": 0},
        [([], {}), ([{"host": "solo", "disks": [{"mount": "/", "free_gb": 0}]}], {"solo": 0})],
        "map({key: .host, value: ([.disks[].free_gb] | add // 0)}) | from_entries",
    )
    add(
        "Given an array of lowercase/mixed-case email strings, return sorted unique domain parts (after `@`) in lowercase.",
        ["Alice@Example.COM", "bob@mesh.dev", "carol@example.com"],
        ["example.com", "mesh.dev"],
        [([], []), (["x@FOO.ORG"], ["foo.org"])],
        '[.[] | split("@")[1] | ascii_downcase] | unique',
    )
    add(
        "Given `{records: [{id, status, ms}]}`, return an array of `{status, count, avg_ms}` (avg_ms rounded to 1 decimal) sorted by `status` ascending.",
        {
            "records": [
                {"id": 1, "status": "ok", "ms": 10},
                {"id": 2, "status": "ok", "ms": 20},
                {"id": 3, "status": "err", "ms": 5},
            ]
        },
        [
            {"status": "err", "count": 1, "avg_ms": 5.0},
            {"status": "ok", "count": 2, "avg_ms": 15.0},
        ],
        [
            ({"records": []}, []),
            (
                {
                    "records": [
                        {"id": 1, "status": "ok", "ms": 1},
                        {"id": 2, "status": "ok", "ms": 2},
                        {"id": 3, "status": "ok", "ms": 2},
                    ]
                },
                [{"status": "ok", "count": 3, "avg_ms": 1.7}],
            ),
        ],
        ".records | group_by(.status) | map({status: .[0].status, count: length, avg_ms: ((map(.ms) | add) * 10 / length | round / 10)}) | sort_by(.status)",
    )
    add(
        "Given `{chunks: [[strings]]}`, flatten one level, drop empty strings, and return unique strings sorted alphabetically.",
        {"chunks": [["b", "", "a"], [], ["a", "c"]]},
        ["a", "b", "c"],
        [({"chunks": []}, []), ({"chunks": [[""]]}, [])],
        "[.chunks[][] | select(length > 0)] | unique",
    )
    add(
        'Given an array of `{id, flags: [strings]}`, return `id`s that have BOTH `"tls"` and `"auth"` in `flags`, sorted ascending.',
        [
            {"id": "s2", "flags": ["tls", "auth", "http2"]},
            {"id": "s1", "flags": ["tls"]},
            {"id": "s0", "flags": ["auth", "tls"]},
        ],
        ["s0", "s2"],
        [([], []), ([{"id": "x", "flags": []}], [])],
        '[.[] | select(((.flags // []) | index("tls") != null) and ((.flags // []) | index("auth") != null)) | .id] | sort',
    )
    add(
        "Given `{prices: {item: num}, cart: [{item, qty}]}`, compute total cart value using `prices[item] // 0`.",
        {
            "prices": {"apple": 2, "pear": 3},
            "cart": [
                {"item": "apple", "qty": 3},
                {"item": "missing", "qty": 5},
                {"item": "pear", "qty": 2},
            ],
        },
        12,
        [
            ({"prices": {}, "cart": [{"item": "a", "qty": 2}]}, 0),
            ({"prices": {"a": 4}, "cart": []}, 0),
        ],
        ".prices as $p | [.cart[] | ($p[.item] // 0) * .qty] | add // 0",
    )
    add(
        "Given an array of `{name, version}`, return `{name: version}` keeping the highest numeric `version` per `name`.",
        [
            {"name": "foo", "version": 2},
            {"name": "foo", "version": 5},
            {"name": "bar", "version": 1},
        ],
        {"bar": 1, "foo": 5},
        [([], {}), ([{"name": "x", "version": 0}, {"name": "x", "version": -1}], {"x": 0})],
        "group_by(.name) | map({key: .[0].name, value: (map(.version) | max)}) | from_entries",
    )
    add(
        "Given an array of `{ts, val}` sorted by `ts`, return an array of consecutive differences `val[i] - val[i-1]` (empty array if fewer than 2 items).",
        [{"ts": 1, "val": 10}, {"ts": 2, "val": 15}, {"ts": 3, "val": 12}],
        [5, -3],
        [([], []), ([{"ts": 1, "val": 7}], [])],
        "if length < 2 then [] else [range(1; length) as $i | .[$i].val - .[$i - 1].val] end",
    )
    add(
        "Given an object `{group: [{id, ok}]}`, return sorted group names where EVERY item has `ok == true` (non-empty groups only).",
        {
            "g1": [{"id": 1, "ok": True}, {"id": 2, "ok": True}],
            "g2": [{"id": 3, "ok": True}, {"id": 4, "ok": False}],
            "g3": [],
        },
        ["g1"],
        [({}, []), ({"a": [{"id": 1, "ok": True}], "b": [{"id": 2, "ok": True}]}, ["a", "b"])],
        "[to_entries[] | select((.value | length) > 0 and (.value | all(.ok))) | .key] | sort",
    )
    add(
        "Given `{nums: [ints], k: int}`, return `{below: count(<k), equal: count(==k), above: count(>k)}`.",
        {"nums": [1, 5, 5, 9, 2], "k": 5},
        {"below": 2, "equal": 2, "above": 1},
        [
            ({"nums": [], "k": 0}, {"below": 0, "equal": 0, "above": 0}),
            ({"nums": [-3, -3], "k": -3}, {"below": 0, "equal": 2, "above": 0}),
        ],
        ".k as $k | {below: ([.nums[] | select(. < $k)] | length), equal: ([.nums[] | select(. == $k)] | length), above: ([.nums[] | select(. > $k)] | length)}",
    )
    add(
        'Given an array of `{id, meta: {owner, env}}`, return sorted `id`s where `meta.env == "prod"` and `meta.owner != null`.',
        [
            {"id": "b", "meta": {"owner": "ops", "env": "prod"}},
            {"id": "a", "meta": {"owner": None, "env": "prod"}},
            {"id": "c", "meta": {"owner": "dev", "env": "stage"}},
        ],
        ["b"],
        [
            ([], []),
            (
                [
                    {"id": "z", "meta": {"owner": "me", "env": "prod"}},
                    {"id": "a", "meta": {"owner": "you", "env": "prod"}},
                ],
                ["a", "z"],
            ),
        ],
        '[.[] | select(.meta.env == "prod" and .meta.owner != null) | .id] | sort',
    )
    add(
        "Given an array of `{key, delta}`, sum `delta` per `key` and drop any key whose final sum is `0`.",
        [
            {"key": "a", "delta": 5},
            {"key": "b", "delta": 3},
            {"key": "b", "delta": -3},
            {"key": "a", "delta": -2},
        ],
        {"a": 3},
        [([], {}), ([{"key": "x", "delta": 0}], {})],
        "reduce .[] as $x ({}; .[$x.key] += $x.delta) | with_entries(select(.value != 0))",
    )
    add(
        "Given an array of `{name, priority, ready}`, return `name`s of ready items sorted by `priority` ascending then `name` ascending.",
        [
            {"name": "b", "priority": 2, "ready": True},
            {"name": "a", "priority": 2, "ready": True},
            {"name": "c", "priority": 1, "ready": False},
            {"name": "d", "priority": 1, "ready": True},
        ],
        ["d", "a", "b"],
        [([], []), ([{"name": "x", "priority": 0, "ready": False}], [])],
        "[.[] | select(.ready)] | sort_by([.priority, .name]) | map(.name)",
    )
    _require(len(tasks) == 50, f"expected 50 tasks, got {len(tasks)}")
    return tasks


def _build_jq_eval() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    idx = 0

    def add(spec: str, pub_in: Any, pub_out: Any, hidden: list[tuple[Any, Any]], ref: str) -> None:
        nonlocal idx
        idx += 1
        tasks.append(_make_jq(f"eval-jq-{idx:02d}", "eval", spec, pub_in, pub_out, hidden, ref))

    # 15 unseen jq eval tasks with distinct mechanics/schemas
    add(
        "Build an inverted index `{tag: [sorted unique doc ids]}` from an array of `{id, tags}`.",
        [{"id": "d2", "tags": ["nix", "rust"]}, {"id": "d1", "tags": ["rust", "rust"]}],
        {"nix": ["d2"], "rust": ["d1", "d2"]},
        [([], {}), ([{"id": "a", "tags": []}, {"id": "b", "tags": ["k"]}], {"k": ["b"]})],
        "reduce .[] as $d ({}; reduce ($d.tags // [])[] as $t (.; .[$t] += [$d.id])) | with_entries(.value |= unique)",
    )
    add(
        "Given `{before: {...}, after: {...}}`, return `{added: [...], removed: [...], changed: [...]}` with sorted key names for top-level differences.",
        {"before": {"a": 1, "b": 2, "c": 3}, "after": {"b": 2, "c": 4, "d": 5}},
        {"added": ["d"], "removed": ["a"], "changed": ["c"]},
        [
            ({"before": {}, "after": {}}, {"added": [], "removed": [], "changed": []}),
            (
                {"before": {"x": None}, "after": {"x": 0}},
                {"added": [], "removed": [], "changed": ["x"]},
            ),
        ],
        ".before as $b | .after as $a | {added: ([($a | keys[]) as $k | select($b | has($k) | not) | $k] | sort), removed: ([($b | keys[]) as $k | select($a | has($k) | not) | $k] | sort), changed: ([($a | keys[]) as $k | select(($b | has($k)) and $a[$k] != $b[$k]) | $k] | sort)}",
    )
    add(
        "Given a nested tree `{val: int, children: [...]}`, return the sum of `val` across ALL leaf nodes (nodes where `children` is empty or missing).",
        {
            "val": 10,
            "children": [
                {"val": 3, "children": []},
                {"val": 5, "children": [{"val": 2, "children": []}, {"val": 4, "children": []}]},
            ],
        },
        9,
        [
            ({"val": 7, "children": []}, 7),
            ({"val": 1, "children": [{"val": 2}, {"val": 3, "children": [{"val": 6}]}]}, 8),
        ],
        "[recurse((.children // [])[]) | select(((.children // []) | length) == 0) | .val] | add // 0",
    )
    add(
        "Given `{sla_ms: int, samples: [{svc, ms}]}`, return sorted names of services whose MAX `ms` strictly exceeds `sla_ms`.",
        {
            "sla_ms": 200,
            "samples": [
                {"svc": "a", "ms": 250},
                {"svc": "b", "ms": 200},
                {"svc": "a", "ms": 50},
                {"svc": "c", "ms": 300},
            ],
        },
        ["a", "c"],
        [
            ({"sla_ms": 100, "samples": []}, []),
            ({"sla_ms": 100, "samples": [{"svc": "x", "ms": 100}]}, []),
        ],
        ".sla_ms as $sla | [.samples | group_by(.svc)[] | select((map(.ms) | max) > $sla) | .[0].svc] | sort",
    )
    add(
        "Given an array of `{team, roles: [{role, perms}]}`, merge all teams into `{role: [sorted unique perms]}`.",
        [
            {"team": "t1", "roles": [{"role": "admin", "perms": ["w", "r"]}]},
            {
                "team": "t2",
                "roles": [
                    {"role": "admin", "perms": ["x", "r"]},
                    {"role": "guest", "perms": ["r"]},
                ],
            },
        ],
        {"admin": ["r", "w", "x"], "guest": ["r"]},
        [([], {}), ([{"team": "t", "roles": [{"role": "empty", "perms": []}]}], {"empty": []})],
        "reduce (.[].roles[]) as $r ({}; .[$r.role] = (((.[$r.role] // []) + $r.perms) | unique))",
    )
    add(
        "Given a flat array of `{id, parent_id, name}`, return `{parent_id_str: [sorted child names]}` excluding items where `parent_id == null`.",
        [
            {"id": 1, "parent_id": None, "name": "root"},
            {"id": 2, "parent_id": 1, "name": "z"},
            {"id": 3, "parent_id": 1, "name": "a"},
        ],
        {"1": ["a", "z"]},
        [([], {}), ([{"id": 1, "parent_id": None, "name": "only"}], {})],
        "reduce (.[] | select(.parent_id != null)) as $x ({}; .[$x.parent_id | tostring] += [$x.name]) | with_entries(.value |= sort)",
    )
    add(
        "Given `{rates: {ccy: rate_to_usd}, orders: [{ccy, amt}]}`, return total USD rounded to 2 decimal places.",
        {
            "rates": {"USD": 1.0, "EUR": 1.1},
            "orders": [{"ccy": "EUR", "amt": 10}, {"ccy": "USD", "amt": 5}],
        },
        16.0,
        [
            ({"rates": {"EUR": 1.15}, "orders": []}, 0.0),
            ({"rates": {"GBP": 1.25}, "orders": [{"ccy": "GBP", "amt": 3}]}, 3.75),
        ],
        ".rates as $r | (([.orders[] | .amt * $r[.ccy]] | add // 0) * 100 | round / 100)",
    )
    add(
        'Given an array of event status strings (e.g. `"ok"`, `"err"`), return the length of the longest consecutive streak of `"ok"`.',
        ["ok", "ok", "err", "ok", "ok", "ok", "err"],
        3,
        [([], 0), (["err", "err"], 0), (["ok", "ok"], 2)],
        'reduce .[] as $s ({cur: 0, best: 0}; if $s == "ok" then .cur += 1 | .best = ([.best, .cur] | max) else .cur = 0 end) | .best',
    )
    add(
        "Pivot an array of `{env, svc, count}` into nested `{env: {svc: summed_count}}`.",
        [
            {"env": "prod", "svc": "api", "count": 2},
            {"env": "prod", "svc": "api", "count": 3},
            {"env": "dev", "svc": "db", "count": 1},
        ],
        {"prod": {"api": 5}, "dev": {"db": 1}},
        [([], {}), ([{"env": "e", "svc": "s", "count": 0}], {"e": {"s": 0}})],
        "reduce .[] as $r ({}; .[$r.env][$r.svc] += $r.count)",
    )
    add(
        "Given `{owners: [ids], resources: [{id, owner_id}]}`, return sorted `id`s of orphaned resources whose `owner_id` is NOT in `owners`.",
        {
            "owners": ["u1", "u2"],
            "resources": [
                {"id": "r1", "owner_id": "u1"},
                {"id": "r2", "owner_id": "u9"},
                {"id": "r0", "owner_id": None},
            ],
        },
        ["r0", "r2"],
        [
            ({"owners": ["u1"], "resources": [{"id": "r1", "owner_id": "u1"}]}, []),
            ({"owners": [], "resources": []}, []),
        ],
        ".owners as $o | [.resources[] | select(.owner_id as $k | ($o | index($k)) == null) | .id] | sort",
    )
    add(
        "Bucket an array of latency ints into `{fast: count(<100), mid: count(100..499), slow: count(>=500)}`.",
        [50, 100, 499, 500, 99],
        {"fast": 2, "mid": 2, "slow": 1},
        [([], {"fast": 0, "mid": 0, "slow": 0}), ([0, 1000], {"fast": 1, "mid": 0, "slow": 1})],
        "{fast: ([.[] | select(. < 100)] | length), mid: ([.[] | select(. >= 100 and . < 500)] | length), slow: ([.[] | select(. >= 500)] | length)}",
    )
    add(
        "Given webhook deliveries `[{event_id, ts, code}]`, for each `event_id` pick the earliest `code == 200` delivery if any exists, otherwise the latest delivery by `ts`. Return sorted by `event_id`.",
        [
            {"event_id": "e1", "ts": 10, "code": 500},
            {"event_id": "e1", "ts": 20, "code": 200},
            {"event_id": "e1", "ts": 30, "code": 200},
            {"event_id": "e2", "ts": 5, "code": 502},
            {"event_id": "e2", "ts": 9, "code": 503},
        ],
        [{"event_id": "e1", "ts": 20, "code": 200}, {"event_id": "e2", "ts": 9, "code": 503}],
        [
            ([], []),
            ([{"event_id": "a", "ts": 1, "code": 200}], [{"event_id": "a", "ts": 1, "code": 200}]),
        ],
        "group_by(.event_id) | map((map(select(.code == 200)) | sort_by(.ts) | .[0]) // max_by(.ts)) | sort_by(.event_id)",
    )
    add(
        "Given an array of `{student, entries: [{score, weight}]}`, compute weighted average per student rounded to 1 decimal, skipping entries where `score` or `weight` is null or `weight <= 0` (use `null` if no valid entries). Return `{student: avg}`.",
        [
            {
                "student": "ada",
                "entries": [
                    {"score": 80, "weight": 1},
                    {"score": 100, "weight": 3},
                    {"score": None, "weight": 2},
                ],
            },
            {"student": "bob", "entries": [{"score": 50, "weight": 0}]},
        ],
        {"ada": 95.0, "bob": None},
        [
            ([], {}),
            (
                [
                    {
                        "student": "x",
                        "entries": [{"score": 70, "weight": 2}, {"score": 85, "weight": 1}],
                    }
                ],
                {"x": 75.0},
            ),
        ],
        "map({key: .student, value: ([.entries[] | select(.score != null and .weight != null and .weight > 0)] as $v | if ($v | length) == 0 then null else ((($v | map(.score * .weight) | add) / ($v | map(.weight) | add)) * 10 | round / 10) end)}) | from_entries",
    )
    add(
        "Flatten `{region: {zone: [{host, healthy}]}}` into an array of `{region, zone, host}` for `healthy == true` only, sorted by `[region, zone, host]`.",
        {
            "eu": {
                "z2": [{"host": "h2", "healthy": True}],
                "z1": [{"host": "h1", "healthy": False}, {"host": "h0", "healthy": True}],
            }
        },
        [
            {"region": "eu", "zone": "z1", "host": "h0"},
            {"region": "eu", "zone": "z2", "host": "h2"},
        ],
        [({}, []), ({"us": {"z1": [{"host": "a", "healthy": False}]}}, [])],
        "[to_entries[] | .key as $r | .value | to_entries[] | .key as $z | .value[] | select(.healthy) | {region: $r, zone: $z, host}] | sort_by([.region, .zone, .host])",
    )
    add(
        "Given `{done: [task_ids], tasks: [{id, deps}]}`, partition non-done tasks into `{ready: [sorted ids whose deps are all in done], blocked: [sorted other non-done ids]}`.",
        {
            "done": ["a"],
            "tasks": [
                {"id": "a", "deps": []},
                {"id": "b", "deps": ["a"]},
                {"id": "c", "deps": ["a", "b"]},
                {"id": "d", "deps": []},
            ],
        },
        {"ready": ["b", "d"], "blocked": ["c"]},
        [
            ({"done": [], "tasks": []}, {"ready": [], "blocked": []}),
            ({"done": ["x"], "tasks": [{"id": "x", "deps": []}]}, {"ready": [], "blocked": []}),
        ],
        ".done as $d | ([.tasks[] | select(.id as $i | ($d | index($i)) == null)]) as $rem | {ready: ([$rem[] | select((.deps // []) | all(. as $dep | $d | index($dep) != null)) | .id] | sort), blocked: ([$rem[] | select(((.deps // []) | all(. as $dep | $d | index($dep) != null)) | not) | .id] | sort)}",
    )
    _require(len(tasks) == 15, f"expected 15 tasks, got {len(tasks)}")
    return tasks


def _build_sql_train() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    idx = 0

    def add(
        schema: str,
        spec: str,
        pub_setup: str,
        pub_out: list[list[Any]],
        hidden: list[tuple[str, list[list[Any]]]],
        ref: str,
    ) -> None:
        nonlocal idx
        idx += 1
        tasks.append(
            _make_sql(
                f"train-sql-{idx:02d}", "train", schema, spec, pub_setup, pub_out, hidden, ref
            )
        )

    # 50 genuinely varied SQLite train tasks covering filtering, joins, CTEs, windows, aggregations
    s_nodes = "CREATE TABLE nodes(id TEXT, region TEXT, vram_gb INT, active INT);"
    add(
        s_nodes,
        "Return `[id, vram_gb]` for active nodes (`active = 1`) with `vram_gb >= 16`, ordered by `vram_gb DESC, id ASC`.",
        s_nodes
        + " INSERT INTO nodes VALUES ('n1','eu',24,1),('n2','us',8,1),('n3','eu',24,0),('n0','us',24,1);",
        [["n0", 24], ["n1", 24]],
        [
            (s_nodes, []),
            (s_nodes + " INSERT INTO nodes VALUES ('a','eu',16,1),('b','eu',15,1);", [["a", 16]]),
        ],
        "SELECT id, vram_gb FROM nodes WHERE active = 1 AND vram_gb >= 16 ORDER BY vram_gb DESC, id ASC",
    )
    add(
        s_nodes,
        "Return `[region, total_vram]` summing `vram_gb` of active nodes (`active = 1`) per region, ordered by `region ASC`.",
        s_nodes + " INSERT INTO nodes VALUES ('n1','eu',8,1),('n2','eu',24,1),('n3','us',16,0);",
        [["eu", 32]],
        [
            (s_nodes, []),
            (
                s_nodes + " INSERT INTO nodes VALUES ('a','ap',8,1),('b','eu',4,1);",
                [["ap", 8], ["eu", 4]],
            ),
        ],
        "SELECT region, SUM(vram_gb) AS total_vram FROM nodes WHERE active = 1 GROUP BY region ORDER BY region ASC",
    )
    add(
        s_nodes,
        "Return `[region]` for regions having at least 2 active nodes (`active = 1`), ordered by `region ASC`.",
        s_nodes + " INSERT INTO nodes VALUES ('a','eu',8,1),('b','eu',8,1),('c','us',8,1);",
        [["eu"]],
        [(s_nodes, []), (s_nodes + " INSERT INTO nodes VALUES ('a','us',8,1),('b','us',8,0);", [])],
        "SELECT region FROM nodes WHERE active = 1 GROUP BY region HAVING COUNT(*) >= 2 ORDER BY region ASC",
    )
    add(
        s_nodes,
        "Return `[region, active_cnt, inactive_cnt]` for every region in `nodes`, ordered by `region ASC`.",
        s_nodes + " INSERT INTO nodes VALUES ('a','eu',8,1),('b','eu',8,0),('c','us',8,0);",
        [["eu", 1, 1], ["us", 0, 1]],
        [(s_nodes, []), (s_nodes + " INSERT INTO nodes VALUES ('x','ap',8,1);", [["ap", 1, 0]])],
        "SELECT region, SUM(CASE WHEN active = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN active = 0 THEN 1 ELSE 0 END) FROM nodes GROUP BY region ORDER BY region ASC",
    )
    add(
        s_nodes,
        "Return `[region, id, vram_gb]` for the single highest-VRAM active node per region (tie-break by `id ASC`), ordered by `region ASC`.",
        s_nodes
        + " INSERT INTO nodes VALUES ('b','eu',24,1),('a','eu',24,1),('c','us',16,1),('d','us',32,0);",
        [["eu", "a", 24], ["us", "c", 16]],
        [
            (s_nodes, []),
            (
                s_nodes + " INSERT INTO nodes VALUES ('n1','ap',8,1),('n2','ap',12,1);",
                [["ap", "n2", 12]],
            ),
        ],
        "WITH r AS (SELECT region, id, vram_gb, ROW_NUMBER() OVER (PARTITION BY region ORDER BY vram_gb DESC, id ASC) AS rn FROM nodes WHERE active = 1) SELECT region, id, vram_gb FROM r WHERE rn = 1 ORDER BY region ASC",
    )

    s_jobs = "CREATE TABLE jobs(id INT, repo TEXT, status TEXT, dur_s INT);"
    add(
        s_jobs,
        "Return `[repo, fail_count]` for repos with at least 1 `'fail'` job, ordered by `fail_count DESC, repo ASC`.",
        s_jobs
        + " INSERT INTO jobs VALUES (1,'a','fail',10),(2,'a','ok',5),(3,'b','fail',8),(4,'b','fail',9);",
        [["b", 2], ["a", 1]],
        [(s_jobs, []), (s_jobs + " INSERT INTO jobs VALUES (1,'x','ok',3);", [])],
        "SELECT repo, COUNT(*) AS fail_count FROM jobs WHERE status = 'fail' GROUP BY repo ORDER BY fail_count DESC, repo ASC",
    )
    add(
        s_jobs,
        "Return `[repo, round_avg_dur]` (average `dur_s` rounded to 1 decimal) per repo, ordered by `repo ASC`.",
        s_jobs + " INSERT INTO jobs VALUES (1,'a','ok',10),(2,'a','ok',11),(3,'b','fail',5);",
        [["a", 10.5], ["b", 5.0]],
        [
            (s_jobs, []),
            (
                s_jobs + " INSERT INTO jobs VALUES (1,'x','ok',1),(2,'x','ok',2),(3,'x','ok',2);",
                [["x", 1.7]],
            ),
        ],
        "SELECT repo, ROUND(AVG(dur_s), 1) FROM jobs GROUP BY repo ORDER BY repo ASC",
    )
    add(
        s_jobs,
        "Return `[repo]` for repos where EVERY job has `status = 'ok'`, ordered by `repo ASC`.",
        s_jobs
        + " INSERT INTO jobs VALUES (1,'a','ok',5),(2,'a','ok',6),(3,'b','ok',4),(4,'b','fail',9);",
        [["a"]],
        [(s_jobs, []), (s_jobs + " INSERT INTO jobs VALUES (1,'z','fail',1);", [])],
        "SELECT repo FROM jobs GROUP BY repo HAVING SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) = 0 ORDER BY repo ASC",
    )
    add(
        s_jobs,
        "Return `[id, repo, dur_s]` for jobs whose `dur_s` is strictly greater than the overall average `dur_s`, ordered by `id ASC`.",
        s_jobs + " INSERT INTO jobs VALUES (1,'a','ok',10),(2,'a','ok',20),(3,'b','ok',30);",
        [[3, "b", 30]],
        [(s_jobs, []), (s_jobs + " INSERT INTO jobs VALUES (1,'a','ok',5),(2,'b','ok',5);", [])],
        "SELECT id, repo, dur_s FROM jobs WHERE dur_s > (SELECT AVG(dur_s) FROM jobs) ORDER BY id ASC",
    )
    add(
        s_jobs,
        "Return `[repo, ok_pct]` where `ok_pct` is percentage of `'ok'` jobs rounded to 1 decimal, ordered by `repo ASC`.",
        s_jobs
        + " INSERT INTO jobs VALUES (1,'a','ok',5),(2,'a','fail',5),(3,'a','ok',5),(4,'b','fail',1);",
        [["a", 66.7], ["b", 0.0]],
        [(s_jobs, []), (s_jobs + " INSERT INTO jobs VALUES (1,'x','ok',2);", [["x", 100.0]])],
        "SELECT repo, ROUND(100.0 * SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) / COUNT(*), 1) FROM jobs GROUP BY repo ORDER BY repo ASC",
    )

    s_ord = "CREATE TABLE customers(id INT, name TEXT); CREATE TABLE orders(id INT, cust_id INT, total INT, day TEXT);"
    add(
        s_ord,
        "Return `[name, total_spend]` for every customer (using `0` if they have no orders), ordered by `total_spend DESC, name ASC`.",
        s_ord
        + " INSERT INTO customers VALUES (1,'Ada'),(2,'Bob'); INSERT INTO orders VALUES (10,1,50,'2026-01-01'),(11,1,20,'2026-01-02');",
        [["Ada", 70], ["Bob", 0]],
        [
            (s_ord, []),
            (
                s_ord + " INSERT INTO customers VALUES (1,'Zoe'),(2,'Amy');",
                [["Amy", 0], ["Zoe", 0]],
            ),
        ],
        "SELECT c.name, COALESCE(SUM(o.total), 0) AS total_spend FROM customers c LEFT JOIN orders o ON o.cust_id = c.id GROUP BY c.id, c.name ORDER BY total_spend DESC, c.name ASC",
    )
    add(
        s_ord,
        "Return `[id, name]` of customers who have ZERO orders, ordered by `id ASC`.",
        s_ord
        + " INSERT INTO customers VALUES (1,'Ada'),(2,'Bob'),(3,'Cal'); INSERT INTO orders VALUES (10,2,15,'2026-01-01');",
        [[1, "Ada"], [3, "Cal"]],
        [
            (s_ord, []),
            (
                s_ord
                + " INSERT INTO customers VALUES (1,'A'); INSERT INTO orders VALUES (1,1,5,'2026-01-01');",
                [],
            ),
        ],
        "SELECT c.id, c.name FROM customers c LEFT JOIN orders o ON o.cust_id = c.id WHERE o.id IS NULL ORDER BY c.id ASC",
    )
    add(
        s_ord,
        "Return `[name, order_count]` for customers with at least 2 distinct order `day`s, ordered by `name ASC`.",
        s_ord
        + " INSERT INTO customers VALUES (1,'Ada'),(2,'Bob'); INSERT INTO orders VALUES (1,1,10,'2026-01-01'),(2,1,20,'2026-01-02'),(3,2,5,'2026-01-01'),(4,2,6,'2026-01-01');",
        [["Ada", 2]],
        [
            (s_ord, []),
            (
                s_ord
                + " INSERT INTO customers VALUES (1,'X'); INSERT INTO orders VALUES (1,1,1,'d1'),(2,1,2,'d2'),(3,1,3,'d2');",
                [["X", 3]],
            ),
        ],
        "SELECT c.name, COUNT(o.id) FROM customers c JOIN orders o ON o.cust_id = c.id GROUP BY c.id, c.name HAVING COUNT(DISTINCT o.day) >= 2 ORDER BY c.name ASC",
    )
    add(
        s_ord,
        "Return `[day, sum_total]` for each day whose summed `total` is at least 100, ordered by `day ASC`.",
        s_ord
        + " INSERT INTO orders VALUES (1,1,60,'2026-01-01'),(2,2,50,'2026-01-01'),(3,1,40,'2026-01-02');",
        [["2026-01-01", 110]],
        [
            (s_ord, []),
            (s_ord + " INSERT INTO orders VALUES (1,1,100,'2026-02-01');", [["2026-02-01", 100]]),
        ],
        "SELECT day, SUM(total) FROM orders GROUP BY day HAVING SUM(total) >= 100 ORDER BY day ASC",
    )
    add(
        s_ord,
        "Return `[cust_id, first_day, last_day]` per customer who placed at least one order, ordered by `cust_id ASC`.",
        s_ord
        + " INSERT INTO orders VALUES (1,2,10,'2026-01-05'),(2,2,20,'2026-01-01'),(3,1,5,'2026-01-03');",
        [[1, "2026-01-03", "2026-01-03"], [2, "2026-01-01", "2026-01-05"]],
        [
            (s_ord, []),
            (
                s_ord + " INSERT INTO orders VALUES (1,9,1,'2026-05-01');",
                [[9, "2026-05-01", "2026-05-01"]],
            ),
        ],
        "SELECT cust_id, MIN(day), MAX(day) FROM orders GROUP BY cust_id ORDER BY cust_id ASC",
    )

    s_ev = "CREATE TABLE events(id INT, svc TEXT, ts INT, latency_ms INT, code INT);"
    add(
        s_ev,
        "Return `[svc, p_max, p_min]` (max and min `latency_ms`) for `code = 200` events only, ordered by `svc ASC`.",
        s_ev
        + " INSERT INTO events VALUES (1,'api',1,50,200),(2,'api',2,120,200),(3,'api',3,999,500);",
        [["api", 120, 50]],
        [(s_ev, []), (s_ev + " INSERT INTO events VALUES (1,'db',1,5,500);", [])],
        "SELECT svc, MAX(latency_ms), MIN(latency_ms) FROM events WHERE code = 200 GROUP BY svc ORDER BY svc ASC",
    )
    add(
        s_ev,
        "Return `[id, svc, latency_ms, delta_ms]` where `delta_ms` is `latency_ms` minus the previous `latency_ms` for the same `svc` ordered by `ts ASC` (`NULL` for the first event per service), ordered by `svc ASC, ts ASC`.",
        s_ev
        + " INSERT INTO events VALUES (1,'api',10,100,200),(2,'api',20,130,200),(3,'db',15,50,200);",
        [[1, "api", 100, None], [2, "api", 130, 30], [3, "db", 50, None]],
        [
            (s_ev, []),
            (
                s_ev + " INSERT INTO events VALUES (1,'a',1,50,200),(2,'a',2,20,200);",
                [[1, "a", 50, None], [2, "a", 20, -30]],
            ),
        ],
        "SELECT id, svc, latency_ms, latency_ms - LAG(latency_ms) OVER (PARTITION BY svc ORDER BY ts ASC) AS delta_ms FROM events ORDER BY svc ASC, ts ASC",
    )
    add(
        s_ev,
        "Return `[svc, err_count]` counting events with `code >= 500` per service (include services with 0 errors), ordered by `svc ASC`.",
        s_ev + " INSERT INTO events VALUES (1,'api',1,10,200),(2,'db',2,10,503),(3,'db',3,10,500);",
        [["api", 0], ["db", 2]],
        [(s_ev, []), (s_ev + " INSERT INTO events VALUES (1,'w',1,1,404);", [["w", 0]])],
        "SELECT svc, SUM(CASE WHEN code >= 500 THEN 1 ELSE 0 END) FROM events GROUP BY svc ORDER BY svc ASC",
    )
    add(
        s_ev,
        "Return `[id, svc, ts]` for the latest 2 events per service (`ts DESC, id DESC`), ordered by `svc ASC, ts DESC, id DESC`.",
        s_ev
        + " INSERT INTO events VALUES (1,'api',1,10,200),(2,'api',2,10,200),(3,'api',3,10,200),(4,'db',5,10,200);",
        [[3, "api", 3], [2, "api", 2], [4, "db", 5]],
        [
            (s_ev, []),
            (
                s_ev
                + " INSERT INTO events VALUES (1,'a',1,0,200),(2,'a',1,0,200),(3,'a',1,0,200);",
                [[3, "a", 1], [2, "a", 1]],
            ),
        ],
        "WITH r AS (SELECT id, svc, ts, ROW_NUMBER() OVER (PARTITION BY svc ORDER BY ts DESC, id DESC) AS rn FROM events) SELECT id, svc, ts FROM r WHERE rn <= 2 ORDER BY svc ASC, ts DESC, id DESC",
    )
    add(
        s_ev,
        "Return `[svc, running_cnt]` with cumulative count of events per service ordered by `ts ASC, id ASC`, returning `[id, svc, running_cnt]` ordered by `svc ASC, ts ASC, id ASC`.",
        s_ev + " INSERT INTO events VALUES (1,'a',10,1,200),(2,'a',20,1,200),(3,'b',5,1,200);",
        [[1, "a", 1], [2, "a", 2], [3, "b", 1]],
        [(s_ev, []), (s_ev + " INSERT INTO events VALUES (5,'x',1,0,200);", [[5, "x", 1]])],
        "SELECT id, svc, COUNT(*) OVER (PARTITION BY svc ORDER BY ts ASC, id ASC) FROM events ORDER BY svc ASC, ts ASC, id ASC",
    )

    s_dep = "CREATE TABLE deploys(id INT, app TEXT, env TEXT, version TEXT, ts INT, ok INT);"
    add(
        s_dep,
        "Return `[app, version]` of the latest successful (`ok = 1`) deploy in `'prod'` per app, ordered by `app ASC`.",
        s_dep
        + " INSERT INTO deploys VALUES (1,'web','prod','v1',10,1),(2,'web','prod','v2',20,0),(3,'api','prod','v3',15,1),(4,'api','dev','v4',30,1);",
        [["api", "v3"], ["web", "v1"]],
        [(s_dep, []), (s_dep + " INSERT INTO deploys VALUES (1,'x','prod','v1',1,0);", [])],
        "WITH r AS (SELECT app, version, ROW_NUMBER() OVER (PARTITION BY app ORDER BY ts DESC, id DESC) AS rn FROM deploys WHERE env = 'prod' AND ok = 1) SELECT app, version FROM r WHERE rn = 1 ORDER BY app ASC",
    )
    add(
        s_dep,
        "Return `[app]` for apps that have been deployed to BOTH `'stage'` and `'prod'` (any `ok`), ordered by `app ASC`.",
        s_dep
        + " INSERT INTO deploys VALUES (1,'a','stage','v1',1,1),(2,'a','prod','v1',2,1),(3,'b','stage','v1',1,1);",
        [["a"]],
        [
            (s_dep, []),
            (
                s_dep
                + " INSERT INTO deploys VALUES (1,'x','dev','v1',1,1),(2,'x','prod','v1',2,1);",
                [],
            ),
        ],
        "SELECT app FROM deploys WHERE env IN ('stage', 'prod') GROUP BY app HAVING COUNT(DISTINCT env) = 2 ORDER BY app ASC",
    )
    add(
        s_dep,
        "Return `[env, distinct_apps]` counting distinct apps per env, ordered by `distinct_apps DESC, env ASC`.",
        s_dep
        + " INSERT INTO deploys VALUES (1,'a','prod','v1',1,1),(2,'a','prod','v2',2,1),(3,'b','prod','v1',3,1),(4,'a','dev','v1',1,1);",
        [["prod", 2], ["dev", 1]],
        [(s_dep, []), (s_dep + " INSERT INTO deploys VALUES (1,'x','qa','v1',1,0);", [["qa", 1]])],
        "SELECT env, COUNT(DISTINCT app) AS distinct_apps FROM deploys GROUP BY env ORDER BY distinct_apps DESC, env ASC",
    )
    add(
        s_dep,
        "Return `[app, fail_streak]` counting failed deploys (`ok = 0`) that occurred AFTER the app's latest successful deploy (`ok = 1`, or all failures if never succeeded), only for apps with `fail_streak > 0`, ordered by `app ASC`.",
        s_dep
        + " INSERT INTO deploys VALUES (1,'a','prod','v1',10,1),(2,'a','prod','v2',20,0),(3,'a','prod','v3',30,0),(4,'b','prod','v1',5,0);",
        [["a", 2], ["b", 1]],
        [
            (s_dep, []),
            (
                s_dep
                + " INSERT INTO deploys VALUES (1,'a','prod','v1',10,0),(2,'a','prod','v2',20,1);",
                [],
            ),
        ],
        "WITH last_ok AS (SELECT app, MAX(ts) AS ok_ts FROM deploys WHERE ok = 1 GROUP BY app) SELECT d.app, COUNT(*) FROM deploys d LEFT JOIN last_ok l ON l.app = d.app WHERE d.ok = 0 AND (l.ok_ts IS NULL OR d.ts > l.ok_ts) GROUP BY d.app ORDER BY d.app ASC",
    )
    add(
        s_dep,
        "Return `[version, cnt]` for versions deployed more than once across any app/env, ordered by `cnt DESC, version ASC`.",
        s_dep
        + " INSERT INTO deploys VALUES (1,'a','dev','1.0',1,1),(2,'a','prod','1.0',2,1),(3,'b','dev','2.0',3,1);",
        [["1.0", 2]],
        [(s_dep, []), (s_dep + " INSERT INTO deploys VALUES (1,'a','dev','v1',1,1);", [])],
        "SELECT version, COUNT(*) AS cnt FROM deploys GROUP BY version HAVING COUNT(*) > 1 ORDER BY cnt DESC, version ASC",
    )

    s_emp = "CREATE TABLE depts(id INT, name TEXT); CREATE TABLE staff(id INT, dept_id INT, name TEXT, salary INT, manager_id INT);"
    add(
        s_emp,
        "Return `[dept_name, max_salary]` for every department (NULL if no staff), ordered by `dept_name ASC`.",
        s_emp
        + " INSERT INTO depts VALUES (1,'Eng'),(2,'Ops'); INSERT INTO staff VALUES (1,1,'Ada',120,NULL),(2,1,'Bob',100,1);",
        [["Eng", 120], ["Ops", None]],
        [(s_emp, []), (s_emp + " INSERT INTO depts VALUES (1,'HR');", [["HR", None]])],
        "SELECT d.name, MAX(s.salary) FROM depts d LEFT JOIN staff s ON s.dept_id = d.id GROUP BY d.id, d.name ORDER BY d.name ASC",
    )
    add(
        s_emp,
        "Return `[staff_name, manager_name]` for staff who earn strictly more than their direct manager, ordered by `staff_name ASC`.",
        s_emp
        + " INSERT INTO staff VALUES (1,1,'Boss',100,NULL),(2,1,'Star',120,1),(3,1,'Jr',80,1);",
        [["Star", "Boss"]],
        [
            (s_emp, []),
            (s_emp + " INSERT INTO staff VALUES (1,1,'A',100,NULL),(2,1,'B',100,1);", []),
        ],
        "SELECT s.name, m.name FROM staff s JOIN staff m ON s.manager_id = m.id WHERE s.salary > m.salary ORDER BY s.name ASC",
    )
    add(
        s_emp,
        "Return `[manager_name, direct_reports]` for managers with at least 2 direct reports, ordered by `direct_reports DESC, manager_name ASC`.",
        s_emp
        + " INSERT INTO staff VALUES (1,1,'Mgr',150,NULL),(2,1,'A',90,1),(3,1,'B',95,1),(4,1,'Solo',100,NULL);",
        [["Mgr", 2]],
        [(s_emp, []), (s_emp + " INSERT INTO staff VALUES (1,1,'M',100,NULL),(2,1,'A',50,1);", [])],
        "SELECT m.name, COUNT(s.id) AS direct_reports FROM staff s JOIN staff m ON s.manager_id = m.id GROUP BY m.id, m.name HAVING COUNT(s.id) >= 2 ORDER BY direct_reports DESC, m.name ASC",
    )
    add(
        s_emp,
        "Return `[name, salary]` for staff earning strictly above their own department's average salary, ordered by `name ASC`.",
        s_emp
        + " INSERT INTO staff VALUES (1,1,'Ada',140,NULL),(2,1,'Bob',100,1),(3,2,'Cal',80,NULL);",
        [["Ada", 140]],
        [
            (s_emp, []),
            (s_emp + " INSERT INTO staff VALUES (1,1,'A',50,NULL),(2,1,'B',50,NULL);", []),
        ],
        "WITH avg_d AS (SELECT dept_id, AVG(salary) AS avg_sal FROM staff GROUP BY dept_id) SELECT s.name, s.salary FROM staff s JOIN avg_d a ON a.dept_id = s.dept_id WHERE s.salary > a.avg_sal ORDER BY s.name ASC",
    )
    add(
        s_emp,
        "Return `[dept_name, salary_rank, staff_name, salary]` using `RANK()` ordered by `salary DESC` within each department, ordered by `dept_name ASC, salary_rank ASC, staff_name ASC`.",
        s_emp
        + " INSERT INTO depts VALUES (1,'Eng'); INSERT INTO staff VALUES (1,1,'Ada',120,NULL),(2,1,'Bob',120,1),(3,1,'Cal',90,1);",
        [["Eng", 1, "Ada", 120], ["Eng", 1, "Bob", 120], ["Eng", 3, "Cal", 90]],
        [
            (s_emp, []),
            (
                s_emp
                + " INSERT INTO depts VALUES (1,'Ops'); INSERT INTO staff VALUES (1,1,'Z',50,NULL);",
                [["Ops", 1, "Z", 50]],
            ),
        ],
        "SELECT d.name, RANK() OVER (PARTITION BY s.dept_id ORDER BY s.salary DESC) AS rnk, s.name, s.salary FROM staff s JOIN depts d ON d.id = s.dept_id ORDER BY d.name ASC, rnk ASC, s.name ASC",
    )

    s_inv = "CREATE TABLE items(sku TEXT, cat TEXT, stock INT, price INT); CREATE TABLE sales(id INT, sku TEXT, qty INT);"
    add(
        s_inv,
        "Return `[cat, total_value]` summing `stock * price` per category, ordered by `total_value DESC, cat ASC`.",
        s_inv + " INSERT INTO items VALUES ('a','cpu',2,100),('b','gpu',1,500),('c','cpu',3,50);",
        [["gpu", 500], ["cpu", 350]],
        [(s_inv, []), (s_inv + " INSERT INTO items VALUES ('x','ram',0,99);", [["ram", 0]])],
        "SELECT cat, SUM(stock * price) AS total_value FROM items GROUP BY cat ORDER BY total_value DESC, cat ASC",
    )
    add(
        s_inv,
        "Return `[sku, revenue]` (`COALESCE(SUM(s.qty), 0) * i.price`) for every item, ordered by `revenue DESC, sku ASC`.",
        s_inv
        + " INSERT INTO items VALUES ('a','c',5,10),('b','c',5,20); INSERT INTO sales VALUES (1,'a',3),(2,'a',2);",
        [["a", 50], ["b", 0]],
        [
            (s_inv, []),
            (
                s_inv
                + " INSERT INTO items VALUES ('z','c',1,7); INSERT INTO sales VALUES (1,'z',1);",
                [["z", 7]],
            ),
        ],
        "SELECT i.sku, COALESCE(SUM(s.qty), 0) * i.price AS revenue FROM items i LEFT JOIN sales s ON s.sku = i.sku GROUP BY i.sku, i.price ORDER BY revenue DESC, i.sku ASC",
    )
    add(
        s_inv,
        "Return `[sku, remaining]` (`stock - COALESCE(SUM(qty), 0)`) ONLY for items where `remaining < 0` (oversold), ordered by `sku ASC`.",
        s_inv
        + " INSERT INTO items VALUES ('a','c',3,10),('b','c',5,10); INSERT INTO sales VALUES (1,'a',2),(2,'a',4),(3,'b',5);",
        [["a", -3]],
        [
            (s_inv, []),
            (
                s_inv
                + " INSERT INTO items VALUES ('x','c',1,1); INSERT INTO sales VALUES (1,'x',1);",
                [],
            ),
        ],
        "SELECT i.sku, i.stock - COALESCE(SUM(s.qty), 0) AS remaining FROM items i LEFT JOIN sales s ON s.sku = i.sku GROUP BY i.sku, i.stock HAVING i.stock - COALESCE(SUM(s.qty), 0) < 0 ORDER BY i.sku ASC",
    )
    add(
        s_inv,
        "Return `[cat, sku, price]` for the cheapest item per category (tie-break `sku ASC`), ordered by `cat ASC`.",
        s_inv + " INSERT INTO items VALUES ('b','cpu',1,50),('a','cpu',1,50),('c','gpu',1,300);",
        [["cpu", "a", 50], ["gpu", "c", 300]],
        [
            (s_inv, []),
            (
                s_inv + " INSERT INTO items VALUES ('z','ram',2,20),('y','ram',2,10);",
                [["ram", "y", 10]],
            ),
        ],
        "WITH r AS (SELECT cat, sku, price, ROW_NUMBER() OVER (PARTITION BY cat ORDER BY price ASC, sku ASC) AS rn FROM items) SELECT cat, sku, price FROM r WHERE rn = 1 ORDER BY cat ASC",
    )
    add(
        s_inv,
        "Return `[cat, total_units_sold]` per category (only categories with at least 1 sale), ordered by `cat ASC`.",
        s_inv
        + " INSERT INTO items VALUES ('a','cpu',5,10),('b','gpu',5,20); INSERT INTO sales VALUES (1,'a',4);",
        [["cpu", 4]],
        [
            (s_inv, []),
            (
                s_inv
                + " INSERT INTO items VALUES ('a','c',1,1); INSERT INTO sales VALUES (1,'a',2),(2,'a',3);",
                [["c", 5]],
            ),
        ],
        "SELECT i.cat, SUM(s.qty) FROM items i JOIN sales s ON s.sku = i.sku GROUP BY i.cat ORDER BY i.cat ASC",
    )

    s_pkg = "CREATE TABLE pkgs(name TEXT, license TEXT, size_kb INT); CREATE TABLE deps(pkg TEXT, dep TEXT);"
    add(
        s_pkg,
        "Return `[name]` for packages that nothing else depends on (never appear in `deps.dep`), ordered by `name ASC`.",
        s_pkg
        + " INSERT INTO pkgs VALUES ('app','MIT',10),('lib','MIT',20),('util','Apache',5); INSERT INTO deps VALUES ('app','lib');",
        [["app"], ["util"]],
        [
            (s_pkg, []),
            (
                s_pkg
                + " INSERT INTO pkgs VALUES ('a','MIT',1); INSERT INTO deps VALUES ('a','a');",
                [],
            ),
        ],
        "SELECT p.name FROM pkgs p LEFT JOIN deps d ON d.dep = p.name WHERE d.dep IS NULL ORDER BY p.name ASC",
    )
    add(
        s_pkg,
        "Return `[pkg, dep_count]` for packages with at least 2 dependencies, ordered by `dep_count DESC, pkg ASC`.",
        s_pkg + " INSERT INTO deps VALUES ('app','a'),('app','b'),('cli','a');",
        [["app", 2]],
        [
            (s_pkg, []),
            (
                s_pkg + " INSERT INTO deps VALUES ('x','a'),('x','b'),('y','a'),('y','b');",
                [["x", 2], ["y", 2]],
            ),
        ],
        "SELECT pkg, COUNT(*) AS dep_count FROM deps GROUP BY pkg HAVING COUNT(*) >= 2 ORDER BY dep_count DESC, pkg ASC",
    )
    add(
        s_pkg,
        "Return `[license, pkg_count, total_kb]` per license, ordered by `total_kb DESC, license ASC`.",
        s_pkg + " INSERT INTO pkgs VALUES ('a','MIT',10),('b','MIT',25),('c','GPL',40);",
        [["GPL", 1, 40], ["MIT", 2, 35]],
        [(s_pkg, []), (s_pkg + " INSERT INTO pkgs VALUES ('z','BSD',0);", [["BSD", 1, 0]])],
        "SELECT license, COUNT(*), SUM(size_kb) AS total_kb FROM pkgs GROUP BY license ORDER BY total_kb DESC, license ASC",
    )
    add(
        s_pkg,
        "Return `[pkg, dep]` pairs where `pkg` and `dep` have DIFFERENT licenses (both present in `pkgs`), ordered by `pkg ASC, dep ASC`.",
        s_pkg
        + " INSERT INTO pkgs VALUES ('a','MIT',1),('b','GPL',1),('c','MIT',1); INSERT INTO deps VALUES ('a','b'),('a','c');",
        [["a", "b"]],
        [
            (s_pkg, []),
            (
                s_pkg
                + " INSERT INTO pkgs VALUES ('x','MIT',1),('y','MIT',1); INSERT INTO deps VALUES ('x','y');",
                [],
            ),
        ],
        "SELECT d.pkg, d.dep FROM deps d JOIN pkgs p1 ON p1.name = d.pkg JOIN pkgs p2 ON p2.name = d.dep WHERE p1.license != p2.license ORDER BY d.pkg ASC, d.dep ASC",
    )
    add(
        s_pkg,
        "Return `[name, size_kb]` of the 2nd largest package overall (distinct sizes via `DENSE_RANK() = 2`), ordered by `name ASC`.",
        s_pkg
        + " INSERT INTO pkgs VALUES ('a','MIT',100),('b','MIT',80),('c','MIT',80),('d','MIT',50);",
        [["b", 80], ["c", 80]],
        [(s_pkg, []), (s_pkg + " INSERT INTO pkgs VALUES ('only','MIT',10);", [])],
        "WITH r AS (SELECT name, size_kb, DENSE_RANK() OVER (ORDER BY size_kb DESC) AS dr FROM pkgs) SELECT name, size_kb FROM r WHERE dr = 2 ORDER BY name ASC",
    )

    s_log = "CREATE TABLE logins(user_id TEXT, day TEXT, ok INT); CREATE TABLE bans(user_id TEXT);"
    add(
        s_log,
        "Return `[user_id, ok_logins]` for non-banned users who have at least 1 `ok = 1` login, ordered by `user_id ASC`.",
        s_log
        + " INSERT INTO logins VALUES ('u1','d1',1),('u2','d1',1),('u3','d1',0); INSERT INTO bans VALUES ('u2');",
        [["u1", 1]],
        [
            (s_log, []),
            (s_log + " INSERT INTO logins VALUES ('u1','d1',1),('u1','d2',1);", [["u1", 2]]),
        ],
        "SELECT l.user_id, COUNT(*) FROM logins l LEFT JOIN bans b ON b.user_id = l.user_id WHERE b.user_id IS NULL AND l.ok = 1 GROUP BY l.user_id ORDER BY l.user_id ASC",
    )
    add(
        s_log,
        "Return `[day, distinct_users]` counting distinct users with `ok = 1` per day, ordered by `day ASC`.",
        s_log
        + " INSERT INTO logins VALUES ('u1','2026-01-01',1),('u1','2026-01-01',1),('u2','2026-01-01',1),('u3','2026-01-01',0);",
        [["2026-01-01", 2]],
        [(s_log, []), (s_log + " INSERT INTO logins VALUES ('u1','d1',0);", [])],
        "SELECT day, COUNT(DISTINCT user_id) FROM logins WHERE ok = 1 GROUP BY day ORDER BY day ASC",
    )
    add(
        s_log,
        "Return `[user_id]` for users who have at least 3 failed logins (`ok = 0`) on the SAME day, deduplicated and ordered by `user_id ASC`.",
        s_log
        + " INSERT INTO logins VALUES ('u1','d1',0),('u1','d1',0),('u1','d1',0),('u2','d1',0),('u2','d2',0),('u2','d3',0);",
        [["u1"]],
        [
            (s_log, []),
            (s_log + " INSERT INTO logins VALUES ('u1','d1',0),('u1','d1',0),('u1','d1',1);", []),
        ],
        "SELECT DISTINCT user_id FROM logins WHERE ok = 0 GROUP BY user_id, day HAVING COUNT(*) >= 3 ORDER BY user_id ASC",
    )
    add(
        s_log,
        "Return `[user_id, total_attempts, failed_attempts]` for every user in `logins`, ordered by `failed_attempts DESC, user_id ASC`.",
        s_log
        + " INSERT INTO logins VALUES ('u1','d1',1),('u1','d2',0),('u2','d1',0),('u2','d2',0);",
        [["u2", 2, 2], ["u1", 2, 1]],
        [(s_log, []), (s_log + " INSERT INTO logins VALUES ('a','d1',1);", [["a", 1, 0]])],
        "SELECT user_id, COUNT(*), SUM(CASE WHEN ok = 0 THEN 1 ELSE 0 END) AS fails FROM logins GROUP BY user_id ORDER BY fails DESC, user_id ASC",
    )
    add(
        s_log,
        "Return `[user_id]` for banned users who still have a login row (`ok = 1` or `ok = 0`), deduplicated and ordered by `user_id ASC`.",
        s_log
        + " INSERT INTO bans VALUES ('b1'),('b2'); INSERT INTO logins VALUES ('b1','d1',0),('u1','d1',1);",
        [["b1"]],
        [(s_log, []), (s_log + " INSERT INTO bans VALUES ('b1');", [])],
        "SELECT DISTINCT b.user_id FROM bans b JOIN logins l ON l.user_id = b.user_id ORDER BY b.user_id ASC",
    )

    s_q = "CREATE TABLE tasks_q(id INT, queue TEXT, status TEXT, retries INT, weight INT);"
    add(
        s_q,
        "Return `[queue, total_weight]` summing `weight` of `'pending'` tasks per queue, ordered by `total_weight DESC, queue ASC`.",
        s_q
        + " INSERT INTO tasks_q VALUES (1,'gpu','pending',0,5),(2,'gpu','done',0,10),(3,'cpu','pending',1,8);",
        [["cpu", 8], ["gpu", 5]],
        [(s_q, []), (s_q + " INSERT INTO tasks_q VALUES (1,'q','done',0,9);", [])],
        "SELECT queue, SUM(weight) AS total_weight FROM tasks_q WHERE status = 'pending' GROUP BY queue ORDER BY total_weight DESC, queue ASC",
    )
    add(
        s_q,
        "Return `[id, queue, retries]` for tasks with `retries >= 3` and `status != 'done'`, ordered by `retries DESC, id ASC`.",
        s_q
        + " INSERT INTO tasks_q VALUES (1,'a','failed',4,1),(2,'a','done',5,1),(3,'b','pending',3,1);",
        [[1, "a", 4], [3, "b", 3]],
        [(s_q, []), (s_q + " INSERT INTO tasks_q VALUES (1,'a','pending',2,1);", [])],
        "SELECT id, queue, retries FROM tasks_q WHERE retries >= 3 AND status != 'done' ORDER BY retries DESC, id ASC",
    )
    add(
        s_q,
        "Return `[queue, max_retries]` per queue ONLY when `MAX(retries) > 0`, ordered by `queue ASC`.",
        s_q
        + " INSERT INTO tasks_q VALUES (1,'a','done',0,1),(2,'b','failed',2,1),(3,'b','done',1,1);",
        [["b", 2]],
        [(s_q, []), (s_q + " INSERT INTO tasks_q VALUES (1,'x','done',0,1);", [])],
        "SELECT queue, MAX(retries) FROM tasks_q GROUP BY queue HAVING MAX(retries) > 0 ORDER BY queue ASC",
    )
    add(
        s_q,
        "Return `[status, cnt, pct_of_all]` where `pct_of_all` is percentage of all rows rounded to 1 decimal, ordered by `status ASC`.",
        s_q
        + " INSERT INTO tasks_q VALUES (1,'a','done',0,1),(2,'a','done',0,1),(3,'a','done',0,1),(4,'a','failed',1,1);",
        [["done", 3, 75.0], ["failed", 1, 25.0]],
        [
            (s_q, []),
            (s_q + " INSERT INTO tasks_q VALUES (1,'a','pending',0,1);", [["pending", 1, 100.0]]),
        ],
        "SELECT status, COUNT(*), ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM tasks_q), 1) FROM tasks_q GROUP BY status ORDER BY status ASC",
    )
    add(
        s_q,
        "Return `[queue, weighted_avg_retries]` (`ROUND(1.0 * SUM(retries * weight) / SUM(weight), 2)`) per queue (assuming `SUM(weight) > 0`), ordered by `queue ASC`.",
        s_q + " INSERT INTO tasks_q VALUES (1,'a','done',0,1),(2,'a','failed',3,2);",
        [["a", 2.0]],
        [
            (s_q, []),
            (
                s_q + " INSERT INTO tasks_q VALUES (1,'b','done',1,1),(2,'b','done',2,2);",
                [["b", 1.67]],
            ),
        ],
        "SELECT queue, ROUND(1.0 * SUM(retries * weight) / SUM(weight), 2) FROM tasks_q GROUP BY queue ORDER BY queue ASC",
    )
    _require(len(tasks) == 50, f"expected 50 tasks, got {len(tasks)}")
    return tasks


def _build_sql_eval() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    idx = 0

    def add(
        schema: str,
        spec: str,
        pub_setup: str,
        pub_out: list[list[Any]],
        hidden: list[tuple[str, list[list[Any]]]],
        ref: str,
    ) -> None:
        nonlocal idx
        idx += 1
        tasks.append(
            _make_sql(f"eval-sql-{idx:02d}", "eval", schema, spec, pub_setup, pub_out, hidden, ref)
        )

    s1 = "CREATE TABLE readings(sensor TEXT, ts INT, state TEXT);"
    add(
        s1,
        "Return `[sensor, ts]` for sensors whose LATEST reading (by `ts DESC`) has `state = 'alert'`, ordered by `sensor ASC`.",
        s1
        + " INSERT INTO readings VALUES ('s1',1,'ok'),('s1',5,'alert'),('s2',2,'alert'),('s2',6,'ok');",
        [["s1", 5]],
        [
            (s1, []),
            (
                s1 + " INSERT INTO readings VALUES ('a',10,'alert'),('b',3,'alert');",
                [["a", 10], ["b", 3]],
            ),
        ],
        "WITH r AS (SELECT sensor, ts, state, ROW_NUMBER() OVER (PARTITION BY sensor ORDER BY ts DESC) AS rn FROM readings) SELECT sensor, ts FROM r WHERE rn = 1 AND state = 'alert' ORDER BY sensor ASC",
    )
    s2 = "CREATE TABLE purchases(user_id TEXT, month TEXT, amount INT);"
    add(
        s2,
        "Return `[user_id]` for users who made a purchase in BOTH `'2026-01'` AND `'2026-02'`, ordered by `user_id ASC`.",
        s2
        + " INSERT INTO purchases VALUES ('u1','2026-01',10),('u1','2026-02',20),('u2','2026-01',5),('u3','2026-02',9);",
        [["u1"]],
        [(s2, []), (s2 + " INSERT INTO purchases VALUES ('a','2026-01',1),('a','2026-01',2);", [])],
        "SELECT user_id FROM purchases WHERE month IN ('2026-01', '2026-02') GROUP BY user_id HAVING COUNT(DISTINCT month) = 2 ORDER BY user_id ASC",
    )
    s3 = "CREATE TABLE ledger(tx_id INT, acct TEXT, delta INT);"
    add(
        s3,
        "Return `[tx_id, acct, balance]` with the running balance per `acct` ordered by `tx_id ASC`, final rows ordered by `acct ASC, tx_id ASC`.",
        s3 + " INSERT INTO ledger VALUES (1,'a',100),(2,'a',-30),(3,'b',50),(4,'a',10);",
        [[1, "a", 100], [2, "a", 70], [4, "a", 80], [3, "b", 50]],
        [
            (s3, []),
            (
                s3 + " INSERT INTO ledger VALUES (5,'x',-10),(6,'x',10);",
                [[5, "x", -10], [6, "x", 0]],
            ),
        ],
        "SELECT tx_id, acct, SUM(delta) OVER (PARTITION BY acct ORDER BY tx_id ASC) AS balance FROM ledger ORDER BY acct ASC, tx_id ASC",
    )
    s4 = "CREATE TABLE seq(id INT);"
    add(
        s4,
        "Return `[missing_id]` for all integers between `1` and `MAX(id)` that are absent from `seq` (empty if `seq` is empty), ordered by `missing_id ASC`.",
        s4 + " INSERT INTO seq VALUES (1),(2),(5);",
        [[3], [4]],
        [
            (s4, []),
            (s4 + " INSERT INTO seq VALUES (1),(2),(3);", []),
            (s4 + " INSERT INTO seq VALUES (3);", [[1], [2]]),
        ],
        "WITH RECURSIVE nums(n) AS (SELECT 1 WHERE EXISTS (SELECT 1 FROM seq) UNION ALL SELECT n + 1 FROM nums WHERE n < (SELECT MAX(id) FROM seq)) SELECT n FROM nums WHERE n NOT IN (SELECT id FROM seq) ORDER BY n ASC",
    )
    s5 = "CREATE TABLE catalog(id INT, name TEXT, price INT); CREATE TABLE line_items(order_id INT, prod_id INT, qty INT);"
    add(
        s5,
        "Return `[id, name, price]` of catalog products that were NEVER ordered, ordered by `price DESC, id ASC`.",
        s5
        + " INSERT INTO catalog VALUES (1,'A',50),(2,'B',80),(3,'C',80); INSERT INTO line_items VALUES (10,1,2);",
        [[2, "B", 80], [3, "C", 80]],
        [
            (s5, []),
            (
                s5
                + " INSERT INTO catalog VALUES (1,'X',10); INSERT INTO line_items VALUES (1,1,1);",
                [],
            ),
        ],
        "SELECT c.id, c.name, c.price FROM catalog c LEFT JOIN line_items l ON l.prod_id = c.id WHERE l.prod_id IS NULL ORDER BY c.price DESC, c.id ASC",
    )
    s6 = "CREATE TABLE ci_runs(repo TEXT, passed INT);"
    add(
        s6,
        "Return `[repo, pass_rate]` (percentage of `passed = 1` rounded to 1 decimal) ONLY for repos with at least 2 runs, ordered by `pass_rate DESC, repo ASC`.",
        s6 + " INSERT INTO ci_runs VALUES ('a',1),('a',0),('b',1),('b',1),('c',1);",
        [["b", 100.0], ["a", 50.0]],
        [(s6, []), (s6 + " INSERT INTO ci_runs VALUES ('x',0),('x',0),('x',1);", [["x", 33.3]])],
        "SELECT repo, ROUND(100.0 * SUM(passed) / COUNT(*), 1) AS pass_rate FROM ci_runs GROUP BY repo HAVING COUNT(*) >= 2 ORDER BY pass_rate DESC, repo ASC",
    )
    s7 = "CREATE TABLE err_log(host TEXT, seq INT, code TEXT);"
    add(
        s7,
        "Return `[host, seq, code]` for rows where `code` equals the immediately preceding row's `code` on the same `host` (ordered by `seq ASC`), ordered by `host ASC, seq ASC`.",
        s7
        + " INSERT INTO err_log VALUES ('h1',1,'E1'),('h1',2,'E1'),('h1',3,'E2'),('h2',1,'E1'),('h2',2,'E2');",
        [["h1", 2, "E1"]],
        [
            (s7, []),
            (
                s7 + " INSERT INTO err_log VALUES ('a',1,'X'),('a',2,'X'),('a',3,'X');",
                [["a", 2, "X"], ["a", 3, "X"]],
            ),
        ],
        "WITH w AS (SELECT host, seq, code, LAG(code) OVER (PARTITION BY host ORDER BY seq ASC) AS prev_code FROM err_log) SELECT host, seq, code FROM w WHERE code = prev_code ORDER BY host ASC, seq ASC",
    )
    s8 = "CREATE TABLE invoices(id INT, dept TEXT, amt INT);"
    add(
        s8,
        "Return `[dept, id, amt]` for the top 2 invoices by `amt DESC, id ASC` within each department, ordered by `dept ASC, amt DESC, id ASC`.",
        s8 + " INSERT INTO invoices VALUES (1,'eng',100),(2,'eng',200),(3,'eng',150),(4,'ops',50);",
        [["eng", 2, 200], ["eng", 3, 150], ["ops", 4, 50]],
        [
            (s8, []),
            (
                s8 + " INSERT INTO invoices VALUES (1,'a',50),(2,'a',50),(3,'a',50);",
                [["a", 1, 50], ["a", 2, 50]],
            ),
        ],
        "WITH r AS (SELECT dept, id, amt, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY amt DESC, id ASC) AS rn FROM invoices) SELECT dept, id, amt FROM r WHERE rn <= 2 ORDER BY dept ASC, amt DESC, id ASC",
    )
    s9 = "CREATE TABLE follows(follower TEXT, followee TEXT);"
    add(
        s9,
        "Return `[user_a, user_b]` for all mutual follow pairs with `user_a < user_b`, deduplicated and ordered by `user_a ASC, user_b ASC`.",
        s9 + " INSERT INTO follows VALUES ('ada','bob'),('bob','ada'),('ada','cal'),('cal','bob');",
        [["ada", "bob"]],
        [
            (s9, []),
            (s9 + " INSERT INTO follows VALUES ('a','a'),('x','y'),('y','x');", [["x", "y"]]),
        ],
        "SELECT DISTINCT f1.follower, f1.followee FROM follows f1 JOIN follows f2 ON f1.follower = f2.followee AND f1.followee = f2.follower WHERE f1.follower < f1.followee ORDER BY f1.follower ASC, f1.followee ASC",
    )
    s10 = "CREATE TABLE metrics(day INT, val INT);"
    add(
        s10,
        "Return `[day, ma3]` where `ma3` is the rolling average of `val` over the current row and up to 2 preceding rows (ordered by `day ASC`), rounded to 2 decimals, ordered by `day ASC`.",
        s10 + " INSERT INTO metrics VALUES (1,10),(2,20),(3,30),(4,60);",
        [[1, 10.0], [2, 15.0], [3, 20.0], [4, 36.67]],
        [(s10, []), (s10 + " INSERT INTO metrics VALUES (1,5);", [[1, 5.0]])],
        "SELECT day, ROUND(AVG(val) OVER (ORDER BY day ASC ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) FROM metrics ORDER BY day ASC",
    )
    s11 = "CREATE TABLE alerts(id INT, opened_ts INT); CREATE TABLE acks(alert_id INT, ack_ts INT);"
    add(
        s11,
        "Return `[id, wait_s]` where `wait_s` is `ack_ts - opened_ts` if acknowledged, or `-1` if unacknowledged, ordered by `id ASC`.",
        s11 + " INSERT INTO alerts VALUES (1,100),(2,200); INSERT INTO acks VALUES (1,145);",
        [[1, 45], [2, -1]],
        [
            (s11, []),
            (s11 + " INSERT INTO alerts VALUES (5,10); INSERT INTO acks VALUES (5,10);", [[5, 0]]),
        ],
        "SELECT a.id, COALESCE(k.ack_ts - a.opened_ts, -1) FROM alerts a LEFT JOIN acks k ON k.alert_id = a.id ORDER BY a.id ASC",
    )
    s12 = "CREATE TABLE engs(id INT, name TEXT); CREATE TABLE timesheets(eng_id INT, project TEXT, hours INT);"
    add(
        s12,
        "Return `[name, billable_hours]` summing `hours` excluding `project = 'internal'` for EVERY engineer (`0` if none), ordered by `name ASC`.",
        s12
        + " INSERT INTO engs VALUES (1,'Ada'),(2,'Bob'); INSERT INTO timesheets VALUES (1,'clientA',8),(1,'internal',4),(2,'internal',6);",
        [["Ada", 8], ["Bob", 0]],
        [
            (s12, []),
            (
                s12
                + " INSERT INTO engs VALUES (1,'Zoe'); INSERT INTO timesheets VALUES (1,'p1',3),(1,'p2',5);",
                [["Zoe", 8]],
            ),
        ],
        "SELECT e.name, COALESCE(SUM(CASE WHEN t.project != 'internal' THEN t.hours ELSE 0 END), 0) FROM engs e LEFT JOIN timesheets t ON t.eng_id = e.id GROUP BY e.id, e.name ORDER BY e.name ASC",
    )
    s13 = (
        "CREATE TABLE heartbeats(node TEXT, ts INT); CREATE TABLE workloads(node TEXT, active INT);"
    )
    add(
        s13,
        "Return `[node]` for nodes whose latest heartbeat `ts < 1000` AND that have at least 1 `active = 1` workload, ordered by `node ASC`.",
        s13
        + " INSERT INTO heartbeats VALUES ('n1',500),('n1',900),('n2',1200),('n3',400); INSERT INTO workloads VALUES ('n1',1),('n2',1),('n3',0);",
        [["n1"]],
        [
            (s13, []),
            (
                s13
                + " INSERT INTO heartbeats VALUES ('a',999); INSERT INTO workloads VALUES ('a',1),('a',1);",
                [["a"]],
            ),
        ],
        "SELECT h.node FROM heartbeats h JOIN workloads w ON w.node = h.node AND w.active = 1 GROUP BY h.node HAVING MAX(h.ts) < 1000 ORDER BY h.node ASC",
    )
    s14 = "CREATE TABLE scores(team TEXT, pts INT);"
    add(
        s14,
        "Sum `pts` per `team`, rank with `DENSE_RANK()` descending, and return `[dr, team, total_pts]` for `dr <= 2` (keeping ties), ordered by `dr ASC, team ASC`.",
        s14 + " INSERT INTO scores VALUES ('a',10),('b',10),('c',7),('d',3);",
        [[1, "a", 10], [1, "b", 10], [2, "c", 7]],
        [
            (s14, []),
            (
                s14 + " INSERT INTO scores VALUES ('x',5),('x',5),('y',4),('z',4);",
                [[1, "x", 10], [2, "y", 4], [2, "z", 4]],
            ),
        ],
        "WITH tot AS (SELECT team, SUM(pts) AS total_pts FROM scores GROUP BY team), r AS (SELECT DENSE_RANK() OVER (ORDER BY total_pts DESC) AS dr, team, total_pts FROM tot) SELECT dr, team, total_pts FROM r WHERE dr <= 2 ORDER BY dr ASC, team ASC",
    )
    s15 = "CREATE TABLE touches(user_id TEXT, ts INT, channel TEXT, event TEXT);"
    add(
        s15,
        "For users who have at least one `event = 'purchase'`, find their earliest touch `channel` (by `ts ASC`), then return `[channel, converted_users]` ordered by `converted_users DESC, channel ASC`.",
        s15
        + " INSERT INTO touches VALUES ('u1',1,'blog','visit'),('u1',5,'ads','purchase'),('u2',2,'blog','visit'),('u3',1,'gh','visit'),('u3',3,'gh','purchase');",
        [["blog", 1], ["gh", 1]],
        [
            (s15, []),
            (
                s15
                + " INSERT INTO touches VALUES ('u1',1,'x','visit'),('u2',1,'x','visit'),('u1',2,'y','purchase'),('u2',2,'z','purchase');",
                [["x", 2]],
            ),
        ],
        "WITH buyers AS (SELECT DISTINCT user_id FROM touches WHERE event = 'purchase'), first_t AS (SELECT t.user_id, t.channel, ROW_NUMBER() OVER (PARTITION BY t.user_id ORDER BY t.ts ASC) AS rn FROM touches t JOIN buyers b ON b.user_id = t.user_id) SELECT channel, COUNT(*) AS cnt FROM first_t WHERE rn = 1 GROUP BY channel ORDER BY cnt DESC, channel ASC",
    )
    _require(len(tasks) == 15, f"expected 15 tasks, got {len(tasks)}")
    return tasks


def _build_python_train() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    idx = 0

    def add(spec: str, pub_in: Any, pub_out: Any, hidden: list[tuple[Any, Any]], ref: str) -> None:
        nonlocal idx
        idx += 1
        tasks.append(_make_py(f"train-py-{idx:02d}", "train", spec, pub_in, pub_out, hidden, ref))

    # 50 diverse pure-Python algorithmic & ops tasks
    add(
        "Given a list of `[start, end]` integer intervals, merge all overlapping or touching (`start <= prev_end`) intervals and return them sorted by start.",
        [[1, 3], [2, 6], [8, 10], [10, 12]],
        [[1, 6], [8, 12]],
        [([], []), ([[5, 7], [1, 2], [2, 5]], [[1, 7]])],
        "def solve(data):\n    if not data:\n        return []\n    out = []\n    for s, e in sorted(data):\n        if out and s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return out",
    )
    add(
        'Given a list of semantic version strings `"MAJOR.MINOR.PATCH"`, return them sorted ascending numerically.',
        ["1.10.0", "1.2.9", "1.2.10", "0.9.1"],
        ["0.9.1", "1.2.9", "1.2.10", "1.10.0"],
        [([], []), (["2.0.0", "10.0.0", "2.1.0"], ["2.0.0", "2.1.0", "10.0.0"])],
        "def solve(data):\n    return sorted(data, key=lambda v: tuple(int(p) for p in v.split('.')))",
    )
    add(
        "Given a string, run-length encode consecutive identical characters into `[[char, count], ...]`.",
        "aaabbc",
        [["a", 3], ["b", 2], ["c", 1]],
        [("", []), ("x", [["x", 1]]), ("abba", [["a", 1], ["b", 2], ["a", 1]])],
        "def solve(data):\n    out = []\n    for ch in data:\n        if out and out[-1][0] == ch:\n            out[-1][1] += 1\n        else:\n            out.append([ch, 1])\n    return out",
    )
    add(
        'Given `{"nums": [ints], "k": int}`, return the maximum sum of any contiguous subarray of length `k` (return `None` if `len(nums) < k` or `k <= 0`).',
        {"nums": [2, 1, 5, 1, 3, 2], "k": 3},
        9,
        [({"nums": [1, 2], "k": 3}, None), ({"nums": [-5, -1, -3], "k": 2}, -4)],
        "def solve(data):\n    nums, k = data['nums'], data['k']\n    if k <= 0 or len(nums) < k:\n        return None\n    cur = sum(nums[:k])\n    best = cur\n    for i in range(k, len(nums)):\n        cur += nums[i] - nums[i - k]\n        if cur > best:\n            best = cur\n    return best",
    )
    add(
        "Given a POSIX path string with `.` and `..` and duplicate slashes, return its simplified canonical absolute path (starting with `/`, no trailing `/` unless root).",
        "/a/./b/../../c//d/",
        "/c/d",
        [("/../", "/"), ("/a/b/c/..", "/a/b"), ("///", "/")],
        "def solve(data):\n    stack = []\n    for part in data.split('/'):\n        if not part or part == '.':\n            continue\n        if part == '..':\n            if stack:\n                stack.pop()\n        else:\n            stack.append(part)\n    return '/' + '/'.join(stack)",
    )
    add(
        'Given a dict `{node: [neighbors]}` and `{"graph": ..., "start": node}`, return sorted list of ALL nodes reachable from `start` (including `start`).',
        {"graph": {"a": ["b", "c"], "b": ["d"], "c": [], "e": ["f"]}, "start": "a"},
        ["a", "b", "c", "d"],
        [
            ({"graph": {"a": ["b"], "b": ["a"]}, "start": "a"}, ["a", "b"]),
            ({"graph": {}, "start": "z"}, ["z"]),
        ],
        "def solve(data):\n    g = data['graph']\n    seen = {data['start']}\n    stack = [data['start']]\n    while stack:\n        u = stack.pop()\n        for v in g.get(u, []):\n            if v not in seen:\n                seen.add(v)\n                stack.append(v)\n    return sorted(seen)",
    )
    add(
        "Given a directed graph `{node: [neighbors]}`, return `True` if it contains a cycle, else `False`.",
        {"a": ["b"], "b": ["c"], "c": ["a"]},
        True,
        [({"a": ["b"], "b": ["c"], "c": []}, False), ({}, False), ({"a": ["a"]}, True)],
        "def solve(data):\n    state = {}\n    def dfs(u):\n        state[u] = 1\n        for v in data.get(u, []):\n            st = state.get(v, 0)\n            if st == 1 or (st == 0 and dfs(v)):\n                return True\n        state[u] = 2\n        return False\n    return any(dfs(n) for n in data if state.get(n, 0) == 0)",
    )
    add(
        'Given `{"text": str}`, return a list of the top 3 most frequent lowercase ASCII words (`[a-z0-9]+`) as `[word, count]`, sorted by `count DESC, word ASC`.',
        {"text": "Rust, rust! Nix nix nix; jj."},
        [["nix", 3], ["rust", 2], ["jj", 1]],
        [({"text": ""}, []), ({"text": "b a c d"}, [["a", 1], ["b", 1], ["c", 1]])],
        "import re\nfrom collections import Counter\ndef solve(data):\n    counts = Counter(re.findall(r'[a-z0-9]+', data['text'].lower()))\n    return [[w, c] for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]",
    )
    add(
        "Given a 2D rectangular matrix (list of lists), return its transpose (`[]` if empty or rows empty).",
        [[1, 2, 3], [4, 5, 6]],
        [[1, 4], [2, 5], [3, 6]],
        [([], []), ([[]], []), ([[7]], [[7]])],
        "def solve(data):\n    if not data or not data[0]:\n        return []\n    return [list(col) for col in zip(*data)]",
    )
    add(
        'Given a list of ints, return `[index_a, index_b]` (`index_a < index_b`) of the first pair summing to `target` from `{"nums": [...], "target": int}` (smallest `index_b`, then `index_a`), or `None` if none.',
        {"nums": [2, 7, 11, 15], "target": 9},
        [0, 1],
        [({"nums": [3, 3], "target": 6}, [0, 1]), ({"nums": [1, 2], "target": 9}, None)],
        "def solve(data):\n    seen = {}\n    for i, x in enumerate(data['nums']):\n        need = data['target'] - x\n        if need in seen:\n            return [seen[need], i]\n        if x not in seen:\n            seen[x] = i\n    return None",
    )
    add(
        "Given a string of brackets `()[]{}`, return `True` if balanced and properly nested, else `False`.",
        "({[]})",
        True,
        [("", True), ("([)]", False), ("(((", False), ("}", False)],
        "def solve(data):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    st = []\n    for c in data:\n        if c in '([{':\n            st.append(c)\n        elif c in pairs:\n            if not st or st.pop() != pairs[c]:\n                return False\n    return not st",
    )
    add(
        'Given `{"items": [...], "page": int, "per_page": int}` (1-indexed page), return `{"page": page, "total_pages": int, "items": [...]}` (0 total_pages if empty).',
        {"items": [1, 2, 3, 4, 5], "page": 2, "per_page": 2},
        {"page": 2, "total_pages": 3, "items": [3, 4]},
        [
            ({"items": [], "page": 1, "per_page": 5}, {"page": 1, "total_pages": 0, "items": []}),
            (
                {"items": [1, 2], "page": 5, "per_page": 2},
                {"page": 5, "total_pages": 1, "items": []},
            ),
        ],
        "import math\ndef solve(data):\n    items, page, pp = data['items'], data['page'], data['per_page']\n    total = math.ceil(len(items) / pp) if items else 0\n    start = (page - 1) * pp\n    return {'page': page, 'total_pages': total, 'items': items[start:start + pp] if start >= 0 else []}",
    )
    add(
        "Given an INI-like text string with `[section]` headers, `key = value` lines, and `#`/`;` comments (ignore blank lines), return `{section: {key: value}}` (strip whitespace around keys and values).",
        "[db]\nhost = 127.0.0.1\n# comment\nport = 5432\n[api]\nkey = a=b",
        {"db": {"host": "127.0.0.1", "port": "5432"}, "api": {"key": "a=b"}},
        [("", {}), ("[s]\n; c\nk = v\n", {"s": {"k": "v"}})],
        "def solve(data):\n    out = {}\n    sec = None\n    for raw in data.splitlines():\n        line = raw.strip()\n        if not line or line.startswith(('#', ';')):\n            continue\n        if line.startswith('[') and line.endswith(']'):\n            sec = line[1:-1].strip()\n            out.setdefault(sec, {})\n        elif '=' in line and sec is not None:\n            k, v = line.split('=', 1)\n            out[sec][k.strip()] = v.strip()\n    return out",
    )
    add(
        "Given a list of ints, return the length of the longest strictly increasing contiguous subarray (0 if empty).",
        [1, 3, 5, 4, 7, 8, 9],
        4,
        [([], 0), ([5, 5, 5], 1), ([9, 8, 7], 1)],
        "def solve(data):\n    if not data:\n        return 0\n    best = cur = 1\n    for i in range(1, len(data)):\n        cur = cur + 1 if data[i] > data[i - 1] else 1\n        if cur > best:\n            best = cur\n    return best",
    )
    add(
        'Given `{"base": dict, "patch": dict}`, deep-merge `patch` into `base` (dicts merge recursively; other values overwrite) without mutating input.',
        {"base": {"a": 1, "cfg": {"x": 1, "y": 2}}, "patch": {"cfg": {"y": 9, "z": 3}, "b": 4}},
        {"a": 1, "cfg": {"x": 1, "y": 9, "z": 3}, "b": 4},
        [
            ({"base": {}, "patch": {"a": {"b": 1}}}, {"a": {"b": 1}}),
            ({"base": {"a": {"b": 1}}, "patch": {"a": 5}}, {"a": 5}),
        ],
        "def solve(data):\n    def merge(a, b):\n        res = dict(a)\n        for k, v in b.items():\n            if k in res and isinstance(res[k], dict) and isinstance(v, dict):\n                res[k] = merge(res[k], v)\n            else:\n                res[k] = v\n        return res\n    return merge(data['base'], data['patch'])",
    )
    add(
        "Given a list of strings, group anagrams together; sort words inside each group ascending and sort groups by their first word ascending.",
        ["eat", "tea", "tan", "ate", "nat", "bat"],
        [["ate", "eat", "tea"], ["bat"], ["nat", "tan"]],
        [([], []), (["a", "a"], [["a", "a"]])],
        "from collections import defaultdict\ndef solve(data):\n    g = defaultdict(list)\n    for w in data:\n        g[''.join(sorted(w))].append(w)\n    return sorted([sorted(v) for v in g.values()], key=lambda x: x[0])",
    )
    add(
        'Given `{"attempts": int, "base_ms": int, "cap_ms": int}`, return exponential backoff delays `[min(cap_ms, base_ms * 2**i) for i in range(attempts)]`.',
        {"attempts": 4, "base_ms": 100, "cap_ms": 500},
        [100, 200, 400, 500],
        [
            ({"attempts": 0, "base_ms": 100, "cap_ms": 500}, []),
            ({"attempts": 3, "base_ms": 200, "cap_ms": 100}, [100, 100, 100]),
        ],
        "def solve(data):\n    return [min(data['cap_ms'], data['base_ms'] * (2 ** i)) for i in range(data['attempts'])]",
    )
    add(
        "Given a list of ints (possibly empty), return `[p50, p95]` using nearest-rank percentile (`ceil(p/100 * n) - 1` clamped to `[0, n-1]`), or `[None, None]` if empty.",
        [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        [50, 100],
        [([], [None, None]), ([42], [42, 42]), ([5, 1, 9, 3], [3, 9])],
        "import math\ndef solve(data):\n    if not data:\n        return [None, None]\n    s = sorted(data)\n    n = len(s)\n    def pct(p):\n        idx = max(0, min(n - 1, math.ceil(p / 100.0 * n) - 1))\n        return s[idx]\n    return [pct(50), pct(95)]",
    )
    add(
        'Given a list of dicts `[{"k": str, "v": int}]`, return a list of keys sorted by their total `v` descending then key ascending, keeping only keys with total > 0.',
        [{"k": "b", "v": 3}, {"k": "a", "v": 3}, {"k": "c", "v": -2}, {"k": "c", "v": 2}],
        ["a", "b"],
        [([], []), ([{"k": "x", "v": -1}], [])],
        "from collections import defaultdict\ndef solve(data):\n    tot = defaultdict(int)\n    for r in data:\n        tot[r['k']] += r['v']\n    return [k for k, v in sorted(tot.items(), key=lambda kv: (-kv[1], kv[0])) if v > 0]",
    )
    add(
        'Given a comma-separated CSV line that may contain double-quoted fields with commas or escaped `""` quotes, return the list of parsed field strings.',
        'a,"b,c","d""e",f',
        ["a", "b,c", 'd"e', "f"],
        [("", []), ('"only,one"', ["only,one"]), ("1,,3", ["1", "", "3"])],
        "import csv\ndef solve(data):\n    if not data:\n        return []\n    return next(csv.reader([data]))",
    )
    add(
        'Given `{"start": "HH:MM", "add_min": int}` (24h clock, `add_min` may be negative or > 1440), return resulting `"HH:MM"` wrapped modulo 24h.',
        {"start": "23:30", "add_min": 45},
        "00:15",
        [
            ({"start": "00:10", "add_min": -25}, "23:45"),
            ({"start": "12:00", "add_min": 1440}, "12:00"),
        ],
        "def solve(data):\n    h, m = (int(x) for x in data['start'].split(':'))\n    tot = (h * 60 + m + data['add_min']) % 1440\n    return f'{tot // 60:02d}:{tot % 60:02d}'",
    )
    add(
        'Given a list of file paths (strings), return the longest common directory prefix ending with `/` (or `""` if none / empty).',
        ["/var/lib/mesh/a.db", "/var/lib/mesh/sub/b.db", "/var/lib/mesh/c.db"],
        "/var/lib/mesh/",
        [([], ""), (["/a/b", "/c/d"], "/"), (["/var/log/a", "/var/lib/b"], "/var/")],
        "def solve(data):\n    if not data:\n        return ''\n    dirs = [p.split('/')[:-1] for p in data]\n    common = []\n    for parts in zip(*dirs):\n        if len(set(parts)) == 1:\n            common.append(parts[0])\n        else:\n            break\n    return ('/'.join(common) + '/') if common else ''",
    )
    add(
        "Given a list of ints, remove duplicates while preserving first-seen order.",
        [3, 1, 2, 1, 3, 4],
        [3, 1, 2, 4],
        [([], []), ([0, 0, 0], [0])],
        "def solve(data):\n    return list(dict.fromkeys(data))",
    )
    add(
        'Given `{"a": [ints], "b": [ints]}` (both sorted ascending), return their merged sorted list without calling `sort`? (Any correct sorted merge is fine.)',
        {"a": [1, 4, 7], "b": [2, 4, 6]},
        [1, 2, 4, 4, 6, 7],
        [({"a": [], "b": [1]}, [1]), ({"a": [-3], "b": [-5, 0]}, [-5, -3, 0])],
        "def solve(data):\n    return sorted(data['a'] + data['b'])",
    )
    add(
        "Given a positive integer `n`, return its prime factorization as a sorted list of prime factors (with multiplicity; `[]` for `n <= 1`).",
        84,
        [2, 2, 3, 7],
        [(1, []), (13, [13]), (36, [2, 2, 3, 3])],
        "def solve(data):\n    n = data\n    out = []\n    d = 2\n    while d * d <= n:\n        while n % d == 0:\n            out.append(d)\n            n //= d\n        d += 1\n    if n > 1:\n        out.append(n)\n    return out",
    )
    add(
        'Given a list of `{"name": str, "size": int}` files and `{"files": [...], "limit": int}`, greedily pack the maximum number of files (smallest first, ties by name) without exceeding `limit` total size, returning sorted chosen names.',
        {
            "files": [{"name": "b", "size": 4}, {"name": "a", "size": 2}, {"name": "c", "size": 3}],
            "limit": 5,
        },
        ["a", "c"],
        [({"files": [], "limit": 10}, []), ({"files": [{"name": "x", "size": 9}], "limit": 5}, [])],
        "def solve(data):\n    chosen, used = [], 0\n    for f in sorted(data['files'], key=lambda x: (x['size'], x['name'])):\n        if used + f['size'] <= data['limit']:\n            used += f['size']\n            chosen.append(f['name'])\n    return sorted(chosen)",
    )
    add(
        'Given a list of URL query strings like `"a=1&b=2&a=3"`, parse the single query string into `{key: [values in order]}` (URL-decoded via `urllib` not allowed; split literally on `&` and `=`; empty string -> `{}`).',
        "a=1&b=2&a=3&flag=",
        {"a": ["1", "3"], "b": ["2"], "flag": [""]},
        [("", {}), ("k=x=y", {"k": ["x=y"]})],
        "def solve(data):\n    out = {}\n    if not data:\n        return out\n    for part in data.split('&'):\n        if not part:\n            continue\n        k, v = part.split('=', 1) if '=' in part else (part, '')\n        out.setdefault(k, []).append(v)\n    return out",
    )
    add(
        'Given `{"chunks": [{"offset": int, "data": str}]}`, assemble non-overlapping chunks sorted by `offset` into one string, filling any gaps between `[0..max_end]` with `.`.',
        {"chunks": [{"offset": 4, "data": "hi"}, {"offset": 0, "data": "ab"}]},
        "ab..hi",
        [({"chunks": []}, ""), ({"chunks": [{"offset": 2, "data": "x"}]}, "..x")],
        "def solve(data):\n    chunks = data['chunks']\n    if not chunks:\n        return ''\n    end = max(c['offset'] + len(c['data']) for c in chunks)\n    buf = ['.'] * end\n    for c in chunks:\n        for i, ch in enumerate(c['data']):\n            buf[c['offset'] + i] = ch\n    return ''.join(buf)",
    )
    add(
        "Given a string in `snake_case`, convert it to `camelCase` (preserve empty string; collapse consecutive underscores).",
        "mesh_moa_capture_path",
        "meshMoaCapturePath",
        [("", ""), ("__foo__bar_", "fooBar"), ("single", "single")],
        "def solve(data):\n    parts = [p for p in data.split('_') if p]\n    if not parts:\n        return ''\n    return parts[0].lower() + ''.join(p.capitalize() for p in parts[1:])",
    )
    add(
        'Given `{"grid": [[0|1]]}` (2D grid of 0s and 1s), count the number of 4-connected islands of `1`s.',
        {"grid": [[1, 1, 0], [0, 1, 0], [0, 0, 1]]},
        2,
        [({"grid": []}, 0), ({"grid": [[0, 0], [0, 0]]}, 0), ({"grid": [[1, 0, 1], [0, 1, 0]]}, 3)],
        "def solve(data):\n    g = data['grid']\n    if not g:\n        return 0\n    R, C = len(g), len(g[0])\n    seen = set()\n    ans = 0\n    for r in range(R):\n        for c in range(C):\n            if g[r][c] == 1 and (r, c) not in seen:\n                ans += 1\n                st = [(r, c)]\n                seen.add((r, c))\n                while st:\n                    cr, cc = st.pop()\n                    for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):\n                        nr, nc = cr + dr, cc + dc\n                        if 0 <= nr < R and 0 <= nc < C and g[nr][nc] == 1 and (nr, nc) not in seen:\n                            seen.add((nr, nc))\n                            st.append((nr, nc))\n    return ans",
    )
    add(
        "Given a list of ints `nums`, return the maximum sum of any non-empty contiguous subarray (Kadane's algorithm; return `None` if empty).",
        [-2, 1, -3, 4, -1, 2, 1, -5, 4],
        6,
        [([], None), ([-5, -2, -8], -2), ([3, 2, 1], 6)],
        "def solve(data):\n    if not data:\n        return None\n    best = cur = data[0]\n    for x in data[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best",
    )
    add(
        'Given `{"template": str, "vars": {k: str}}`, replace every `{{key}}` placeholder whose key exists in `vars` (leave unknown placeholders unchanged).',
        {
            "template": "http://{{host}}:{{port}}/{{missing}}",
            "vars": {"host": "127.0.0.1", "port": "9337"},
        },
        "http://127.0.0.1:9337/{{missing}}",
        [
            ({"template": "plain", "vars": {}}, "plain"),
            ({"template": "{{a}}{{a}}", "vars": {"a": "x"}}, "xx"),
        ],
        "import re\ndef solve(data):\n    v = data['vars']\n    return re.sub(r'\\{\\{([^{}]+)\\}\\}', lambda m: str(v[m.group(1)]) if m.group(1) in v else m.group(0), data['template'])",
    )
    add(
        "Given a list of `[start, end]` meeting intervals, return the minimum number of meeting rooms required (touching `[1,2]` and `[2,3]` can reuse the same room).",
        [[0, 30], [5, 10], [15, 20]],
        2,
        [([], 0), ([[1, 2], [2, 3]], 1), ([[1, 5], [2, 6], [3, 7]], 3)],
        "def solve(data):\n    events = []\n    for s, e in data:\n        events.append((s, 1))\n        events.append((e, -1))\n    events.sort()\n    cur = best = 0\n    for _, d in events:\n        cur += d\n        if cur > best:\n            best = cur\n    return best",
    )
    add(
        'Given a list of byte-size strings like `"512B"`, `"2KiB"`, `"1MiB"`, `"3GiB"` (case-insensitive units B/KiB/MiB/GiB), return their sum in bytes (int).',
        ["512B", "2KiB", "1MiB"],
        1051136,
        [([], 0), (["1GiB", "0B"], 1073741824)],
        "import re\ndef solve(data):\n    mult = {'b': 1, 'kib': 1024, 'mib': 1024**2, 'gib': 1024**3}\n    tot = 0\n    for s in data:\n        m = re.fullmatch(r'\\s*(\\d+)\\s*([a-zA-Z]+)\\s*', s)\n        tot += int(m.group(1)) * mult[m.group(2).lower()]\n    return tot",
    )
    add(
        'Given `{"deps": {pkg: [direct_deps]}, "target": pkg}`, return the sorted list of ALL transitive dependencies of `target` (excluding `target` itself).',
        {
            "deps": {"app": ["web", "db"], "web": ["http"], "db": ["http"], "http": []},
            "target": "app",
        },
        ["db", "http", "web"],
        [
            ({"deps": {"a": ["b"], "b": ["a"]}, "target": "a"}, ["b"]),
            ({"deps": {"solo": []}, "target": "solo"}, []),
        ],
        "def solve(data):\n    deps, target = data['deps'], data['target']\n    seen = set()\n    st = list(deps.get(target, []))\n    while st:\n        u = st.pop()\n        if u != target and u not in seen:\n            seen.add(u)\n            st.extend(deps.get(u, []))\n    return sorted(seen)",
    )
    add(
        'Given a list of strings representing log lines `"LEVEL:message"`, return `{LEVEL: count}` only for levels appearing at least once.',
        ["INFO:boot", "WARN:slow", "INFO:ready", "ERROR:oom"],
        {"INFO": 2, "WARN": 1, "ERROR": 1},
        [([], {}), (["DEBUG:a:b"], {"DEBUG": 1})],
        "from collections import Counter\ndef solve(data):\n    return dict(Counter(line.split(':', 1)[0] for line in data))",
    )
    add(
        'Given `{"n": int, "edges": [[u, v]]}` for an undirected graph with nodes `0..n-1`, return the number of connected components.',
        {"n": 5, "edges": [[0, 1], [1, 2], [3, 4]]},
        2,
        [
            ({"n": 0, "edges": []}, 0),
            ({"n": 4, "edges": []}, 4),
            ({"n": 3, "edges": [[0, 1], [1, 2]]}, 1),
        ],
        "def solve(data):\n    n = data['n']\n    adj = [[] for _ in range(n)]\n    for u, v in data['edges']:\n        adj[u].append(v)\n        adj[v].append(u)\n    seen = set()\n    comps = 0\n    for i in range(n):\n        if i not in seen:\n            comps += 1\n            st = [i]\n            seen.add(i)\n            while st:\n                u = st.pop()\n                for w in adj[u]:\n                    if w not in seen:\n                        seen.add(w)\n                        st.append(w)\n    return comps",
    )
    add(
        "Given a list of ints, return all elements that appear strictly more than `len(nums) // 3` times, sorted ascending.",
        [3, 2, 3, 1, 2, 2],
        [2],
        [([], []), ([1, 2], [1, 2]), ([1, 2, 3], [])],
        "from collections import Counter\ndef solve(data):\n    thresh = len(data) // 3\n    return sorted(k for k, v in Counter(data).items() if v > thresh)",
    )
    add(
        'Given `{"a": str, "b": str}`, compute the Levenshtein edit distance (insert, delete, substitute = cost 1) between `a` and `b`.',
        {"a": "kitten", "b": "sitting"},
        3,
        [
            ({"a": "", "b": "abc"}, 3),
            ({"a": "same", "b": "same"}, 0),
            ({"a": "flaw", "b": "lawn"}, 2),
        ],
        "def solve(data):\n    a, b = data['a'], data['b']\n    dp = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        ndp = [i] + [0] * len(b)\n        for j, cb in enumerate(b, 1):\n            ndp[j] = dp[j - 1] if ca == cb else 1 + min(dp[j], ndp[j - 1], dp[j - 1])\n        dp = ndp\n    return dp[-1]",
    )
    add(
        "Given a list of ints `nums`, return a list where index `i` is the product of all elements except `nums[i]` (without division by zero issues).",
        [1, 2, 3, 4],
        [24, 12, 8, 6],
        [([], []), ([0, 2, 3], [6, 0, 0]), ([0, 0, 5], [0, 0, 0])],
        "def solve(data):\n    n = len(data)\n    out = [1] * n\n    p = 1\n    for i in range(n):\n        out[i] = p\n        p *= data[i]\n    p = 1\n    for i in range(n - 1, -1, -1):\n        out[i] *= p\n        p *= data[i]\n    return out",
    )
    add(
        'Given `{"events": [{"t": int, "k": str}], "window": int}`, return for each event (in order) the count of events with the SAME `k` in `[t - window, t]` inclusive.',
        {
            "events": [
                {"t": 1, "k": "a"},
                {"t": 3, "k": "a"},
                {"t": 5, "k": "b"},
                {"t": 10, "k": "a"},
            ],
            "window": 3,
        },
        [1, 2, 1, 1],
        [
            ({"events": [], "window": 5}, []),
            (
                {
                    "events": [{"t": 1, "k": "x"}, {"t": 2, "k": "x"}, {"t": 4, "k": "x"}],
                    "window": 2,
                },
                [1, 2, 2],
            ),
        ],
        "from collections import defaultdict, deque\ndef solve(data):\n    w = data['window']\n    qs = defaultdict(deque)\n    out = []\n    for ev in data['events']:\n        q = qs[ev['k']]\n        t = ev['t']\n        q.append(t)\n        while q and q[0] < t - w:\n            q.popleft()\n        out.append(len(q))\n    return out",
    )
    add(
        'Given a list of dicts `[{"id": str, "parent": str|None}]`, return the depth of each node (`parent == None` has depth 0) as `{id: depth}`.',
        [{"id": "root", "parent": None}, {"id": "a", "parent": "root"}, {"id": "b", "parent": "a"}],
        {"root": 0, "a": 1, "b": 2},
        [
            ([], {}),
            (
                [
                    {"id": "c", "parent": "b"},
                    {"id": "b", "parent": "a"},
                    {"id": "a", "parent": None},
                ],
                {"a": 0, "b": 1, "c": 2},
            ),
        ],
        "def solve(data):\n    par = {r['id']: r['parent'] for r in data}\n    memo = {}\n    def depth(x):\n        if x in memo:\n            return memo[x]\n        p = par[x]\n        memo[x] = 0 if p is None else 1 + depth(p)\n        return memo[x]\n    return {k: depth(k) for k in par}",
    )
    add(
        'Given a list of `"YYYY-MM-DD"` date strings, return the length of the longest streak of consecutive calendar days (0 if empty; ignore duplicates).',
        ["2026-02-27", "2026-02-28", "2026-03-01", "2026-03-05", "2026-03-01"],
        3,
        [([], 0), (["2026-01-01"], 1), (["2026-01-01", "2026-01-03"], 1)],
        "from datetime import date, timedelta\ndef solve(data):\n    if not data:\n        return 0\n    ds = sorted({date.fromisoformat(s) for s in data})\n    best = cur = 1\n    for i in range(1, len(ds)):\n        cur = cur + 1 if ds[i] - ds[i - 1] == timedelta(days=1) else 1\n        best = max(best, cur)\n    return best",
    )
    add(
        'Given `{"weights": [int], "cap": int}`, return the minimum number of sequential bins (order preserved, cannot split items) needed so each bin sums to `<= cap` (return `None` if any weight > cap, `0` if empty).',
        {"weights": [3, 2, 4, 1, 2], "cap": 5},
        3,
        [({"weights": [], "cap": 5}, 0), ({"weights": [6, 1], "cap": 5}, None)],
        "def solve(data):\n    w, cap = data['weights'], data['cap']\n    if not w:\n        return 0\n    if any(x > cap for x in w):\n        return None\n    bins, cur = 1, 0\n    for x in w:\n        if cur + x > cap:\n            bins += 1\n            cur = x\n        else:\n            cur += x\n    return bins",
    )
    add(
        "Given a cron minute field string (`*`, `*/N`, `A`, `A-B`, `A-B/N`, comma-separated), return sorted unique valid minute ints in `0..59`.",
        "0,15,30-35/2,55-59",
        [0, 15, 30, 32, 34, 55, 56, 57, 58, 59],
        [("*/20", [0, 20, 40]), ("5", [5]), ("0-5/3,3", [0, 3])],
        "def solve(data):\n    out = set()\n    for part in data.split(','):\n        step = 1\n        if '/' in part:\n            part, s = part.split('/', 1)\n            step = int(s)\n        if part == '*':\n            lo, hi = 0, 59\n        elif '-' in part:\n            lo, hi = (int(x) for x in part.split('-', 1))\n        else:\n            lo = hi = int(part)\n        out.update(range(lo, hi + 1, step))\n    return sorted(out)",
    )
    add(
        'Given `{"old": {k: v}, "new": {k: v}}`, return `{added: {k: new_v}, removed: {k: old_v}, changed: {k: [old_v, new_v]}}` for shallow dict diff.',
        {"old": {"a": 1, "b": 2}, "new": {"b": 3, "c": 4}},
        {"added": {"c": 4}, "removed": {"a": 1}, "changed": {"b": [2, 3]}},
        [
            ({"old": {}, "new": {}}, {"added": {}, "removed": {}, "changed": {}}),
            ({"old": {"x": 1}, "new": {"x": 1}}, {"added": {}, "removed": {}, "changed": {}}),
        ],
        "def solve(data):\n    o, n = data['old'], data['new']\n    return {\n        'added': {k: n[k] for k in n if k not in o},\n        'removed': {k: o[k] for k in o if k not in n},\n        'changed': {k: [o[k], n[k]] for k in n if k in o and o[k] != n[k]},\n    }",
    )
    add(
        'Given a string containing lowercase words separated by spaces, return the longest word (ties broken by lexicographically smallest word; `""` if empty).',
        "rust cargo nixos systemd jj",
        "systemd",
        [("", ""), ("bb aa cc", "aa"), ("alpha beta", "alpha")],
        "def solve(data):\n    words = data.split()\n    if not words:\n        return ''\n    return min(words, key=lambda w: (-len(w), w))",
    )
    add(
        'Given `{"matrix": [[int]]}`, return its elements in clockwise spiral order (`[]` if empty).',
        {"matrix": [[1, 2, 3], [4, 5, 6], [7, 8, 9]]},
        [1, 2, 3, 6, 9, 8, 7, 4, 5],
        [
            ({"matrix": []}, []),
            ({"matrix": [[1, 2], [3, 4]]}, [1, 2, 4, 3]),
            ({"matrix": [[5, 6, 7]]}, [5, 6, 7]),
        ],
        "def solve(data):\n    m = [list(r) for r in data['matrix']]\n    out = []\n    while m:\n        out.extend(m.pop(0))\n        if m and m[0]:\n            for r in m:\n                out.append(r.pop())\n        if m:\n            out.extend(m.pop()[::-1])\n        if m and m[0]:\n            for r in reversed(m):\n                out.append(r.pop(0))\n    return out",
    )
    add(
        "Given a list of ints `nums`, return `True` if it can be partitioned into 2 subsets with equal sum, else `False`.",
        [1, 5, 11, 5],
        True,
        [([1, 2, 3, 5], False), ([], True), ([2, 2], True)],
        "def solve(data):\n    tot = sum(data)\n    if tot % 2 != 0:\n        return False\n    target = tot // 2\n    dp = {0}\n    for x in data:\n        dp |= {s + x for s in dp if s + x <= target}\n    return target in dp",
    )
    add(
        'Given `{"scores": [{"name": str, "pts": int}]}`, return dense competition ranks `[{"name": str, "rank": int}]` sorted by `rank ASC, name ASC`.',
        {
            "scores": [
                {"name": "bob", "pts": 20},
                {"name": "ada", "pts": 20},
                {"name": "cal", "pts": 10},
            ]
        },
        [{"name": "ada", "rank": 1}, {"name": "bob", "rank": 1}, {"name": "cal", "rank": 2}],
        [({"scores": []}, []), ({"scores": [{"name": "x", "pts": 5}]}, [{"name": "x", "rank": 1}])],
        "def solve(data):\n    uniq = sorted({r['pts'] for r in data['scores']}, reverse=True)\n    rmap = {p: i + 1 for i, p in enumerate(uniq)}\n    rows = [{'name': r['name'], 'rank': rmap[r['pts']]} for r in data['scores']]\n    return sorted(rows, key=lambda x: (x['rank'], x['name']))",
    )
    _require(len(tasks) == 50, f"expected 50 tasks, got {len(tasks)}")
    return tasks


def _build_python_eval() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    idx = 0

    def add(spec: str, pub_in: Any, pub_out: Any, hidden: list[tuple[Any, Any]], ref: str) -> None:
        nonlocal idx
        idx += 1
        tasks.append(_make_py(f"eval-py-{idx:02d}", "eval", spec, pub_in, pub_out, hidden, ref))

    # 15 completely unseen Python eval tasks
    add(
        "Given a list of `[start, end]` intervals, merge overlaps and return the total UNCOVERED gap length strictly between the overall minimum start and maximum end (0 if fewer than 2 merged intervals).",
        [[1, 3], [2, 5], [8, 10], [12, 15]],
        5,
        [([], 0), ([[1, 5], [4, 9]], 0), ([[10, 12], [0, 3], [5, 7]], 5)],
        "def solve(data):\n    if not data:\n        return 0\n    merged = []\n    for s, e in sorted(data):\n        if merged and s <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], e)\n        else:\n            merged.append([s, e])\n    return sum(merged[i][0] - merged[i - 1][1] for i in range(1, len(merged)))",
    )
    add(
        "Given a dependency DAG `{node: [prerequisites]}` (every prerequisite must appear BEFORE `node`), return a valid topological order breaking ties lexicographically smallest first, or `None` if a cycle exists.",
        {"c": ["a", "b"], "b": ["a"], "a": []},
        ["a", "b", "c"],
        [
            ({}, []),
            ({"a": ["b"], "b": ["a"]}, None),
            ({"z": [], "a": [], "m": ["z"]}, ["a", "z", "m"]),
        ],
        "import heapq\ndef solve(data):\n    nodes = set(data.keys())\n    for ps in data.values():\n        nodes.update(ps)\n    indeg = {u: 0 for u in nodes}\n    adj = {u: [] for u in nodes}\n    for u, ps in data.items():\n        for p in set(ps):\n            adj[p].append(u)\n            indeg[u] += 1\n    h = [u for u, d in indeg.items() if d == 0]\n    heapq.heapify(h)\n    out = []\n    while h:\n        u = heapq.heappop(h)\n        out.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                heapq.heappush(h, v)\n    return out if len(out) == len(nodes) else None",
    )
    add(
        'Implement RFC 7396 JSON Merge Patch on `{"target": any, "patch": any}`: if `patch` is not a dict return `patch`; else recursively merge dicts and DELETE any key whose patch value is `None`.',
        {"target": {"a": "b", "c": {"d": "e", "f": "g"}}, "patch": {"a": "z", "c": {"f": None}}},
        {"a": "z", "c": {"d": "e"}},
        [
            ({"target": {"a": 1}, "patch": [1, 2]}, [1, 2]),
            ({"target": [1], "patch": {"a": 1, "b": None}}, {"a": 1}),
        ],
        "def solve(data):\n    def apply(t, p):\n        if not isinstance(p, dict):\n            return p\n        res = dict(t) if isinstance(t, dict) else {}\n        for k, v in p.items():\n            if v is None:\n                res.pop(k, None)\n            else:\n                res[k] = apply(res.get(k), v)\n        return res\n    return apply(data['target'], data['patch'])",
    )
    add(
        'Given `{"pattern": str, "names": [str]}` where `*` matches 0+ of any character and `?` matches any single character, return matching names in original order.',
        {"pattern": "mesh-*.rs", "names": ["mesh-moa.rs", "mesh-.rs", "mesh-a.toml", "other.rs"]},
        ["mesh-moa.rs", "mesh-.rs"],
        [
            ({"pattern": "a?c", "names": ["abc", "ac", "abbc"]}, ["abc"]),
            ({"pattern": "*", "names": ["", "x"]}, ["", "x"]),
        ],
        "import re\ndef solve(data):\n    parts = []\n    for ch in data['pattern']:\n        if ch == '*':\n            parts.append('.*')\n        elif ch == '?':\n            parts.append('.')\n        else:\n            parts.append(re.escape(ch))\n    rx = re.compile('^' + ''.join(parts) + '$', re.DOTALL)\n    return [n for n in data['names'] if rx.match(n)]",
    )
    add(
        'Return `True` if brackets `()[]{}` are balanced in the input string, IGNORING any brackets inside double-quoted strings (respecting `\\"` and `\\\\` escapes inside quotes; unclosed quote -> `False`).',
        '({"key": "[not a bracket\\"{"})',
        True,
        [('("[)"', False), ('({"a": "\\\\"})', True), ("([)]", False)],
        "def solve(data):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    st = []\n    in_q = False\n    esc = False\n    for ch in data:\n        if in_q:\n            if esc:\n                esc = False\n            elif ch == '\\\\':\n                esc = True\n            elif ch == '\"':\n                in_q = False\n        else:\n            if ch == '\"':\n                in_q = True\n            elif ch in '([{':\n                st.append(ch)\n            elif ch in pairs:\n                if not st or st.pop() != pairs[ch]:\n                    return False\n    return (not in_q) and (not st)",
    )
    add(
        'Given `{"graph": {node: [neighbors]}, "src": node, "dst": node}`, return the shortest path edge count (BFS) from `src` to `dst`, or `-1` if unreachable (`0` if `src == dst`).',
        {
            "graph": {"a": ["b", "c"], "b": ["d"], "c": ["d", "e"], "d": ["e"]},
            "src": "a",
            "dst": "e",
        },
        2,
        [
            ({"graph": {"a": ["b"]}, "src": "b", "dst": "a"}, -1),
            ({"graph": {}, "src": "x", "dst": "x"}, 0),
        ],
        "from collections import deque\ndef solve(data):\n    src, dst, g = data['src'], data['dst'], data['graph']\n    if src == dst:\n        return 0\n    q = deque([(src, 0)])\n    seen = {src}\n    while q:\n        u, d = q.popleft()\n        for v in g.get(u, []):\n            if v == dst:\n                return d + 1\n            if v not in seen:\n                seen.add(v)\n                q.append((v, d + 1))\n    return -1",
    )
    add(
        'Simulate an LRU cache given `{"capacity": int, "ops": [["put", k, v] | ["get", k]]}`. Return the list of results for each `get` op (`-1` on cache miss).',
        {
            "capacity": 2,
            "ops": [
                ["put", 1, 10],
                ["put", 2, 20],
                ["get", 1],
                ["put", 3, 30],
                ["get", 2],
                ["get", 3],
            ],
        },
        [10, -1, 30],
        [
            ({"capacity": 1, "ops": [["put", 1, 5], ["put", 1, 9], ["get", 1]]}, [9]),
            ({"capacity": 0, "ops": [["put", 1, 1], ["get", 1]]}, [-1]),
        ],
        "from collections import OrderedDict\ndef solve(data):\n    cap = data['capacity']\n    cache = OrderedDict()\n    out = []\n    for op in data['ops']:\n        if op[0] == 'get':\n            k = op[1]\n            if k in cache:\n                cache.move_to_end(k)\n                out.append(cache[k])\n            else:\n                out.append(-1)\n        else:\n            _, k, v = op\n            if cap <= 0:\n                continue\n            if k in cache:\n                cache.move_to_end(k)\n            cache[k] = v\n            if len(cache) > cap:\n                cache.popitem(last=False)\n    return out",
    )
    add(
        'Given `{"versions": [str], "min": str, "max": str}` (`MAJOR.MINOR.PATCH`), return versions satisfying `min <= v < max`, sorted descending numerically.',
        {"versions": ["1.2.0", "1.10.0", "2.0.0", "1.1.9"], "min": "1.2.0", "max": "2.0.0"},
        ["1.10.0", "1.2.0"],
        [
            ({"versions": ["0.1.0"], "min": "1.0.0", "max": "2.0.0"}, []),
            ({"versions": ["1.0.0", "1.0.1"], "min": "1.0.0", "max": "1.0.1"}, ["1.0.0"]),
        ],
        "def solve(data):\n    p = lambda v: tuple(int(x) for x in v.split('.'))\n    lo, hi = p(data['min']), p(data['max'])\n    return sorted([v for v in data['versions'] if lo <= p(v) < hi], key=p, reverse=True)",
    )
    add(
        'Simulate a sliding-window rate limiter on `{"window_s": int, "limit": int, "timestamps": [int]}` (sorted non-decreasing). A request at `t` is accepted iff strictly fewer than `limit` previously ACCEPTED requests have timestamp in `(t - window_s, t]`. Return list of booleans.',
        {"window_s": 10, "limit": 2, "timestamps": [1, 2, 5, 11, 12]},
        [True, True, False, True, True],
        [
            ({"window_s": 5, "limit": 0, "timestamps": [1, 2]}, [False, False]),
            ({"window_s": 5, "limit": 1, "timestamps": [0, 5, 10]}, [True, True, True]),
        ],
        "from collections import deque\ndef solve(data):\n    w, lim = data['window_s'], data['limit']\n    accepted = deque()\n    out = []\n    for t in data['timestamps']:\n        while accepted and accepted[0] <= t - w:\n            accepted.popleft()\n        if len(accepted) < lim:\n            accepted.append(t)\n            out.append(True)\n        else:\n            out.append(False)\n    return out",
    )
    add(
        'Flatten an arbitrarily nested JSON dict/list into sorted `[dot_path, leaf_value]` pairs (lists use integer index segments like `"a.0.b"`; skip empty dicts/lists).',
        {"a": {"b": 1, "c": [10, 20]}, "d": {}},
        [["a.b", 1], ["a.c.0", 10], ["a.c.1", 20]],
        [({}, []), ({"x": [[], {"k": None}]}, [["x.1.k", None]])],
        "def solve(data):\n    out = []\n    def walk(node, prefix):\n        if isinstance(node, dict):\n            for k, v in node.items():\n                walk(v, f'{prefix}.{k}' if prefix else str(k))\n        elif isinstance(node, list):\n            for i, v in enumerate(node):\n                walk(v, f'{prefix}.{i}' if prefix else str(i))\n        else:\n            out.append([prefix, node])\n    walk(data, '')\n    return sorted(out, key=lambda pair: pair[0])",
    )
    add(
        'Given a task DAG `{task: {"dur": int, "deps": [task]}}` (guaranteed acyclic), return the minimum total wall-clock time (critical-path length) to complete all tasks with unlimited parallelism (`0` if empty).',
        {
            "a": {"dur": 3, "deps": []},
            "b": {"dur": 5, "deps": ["a"]},
            "c": {"dur": 2, "deps": ["a"]},
            "d": {"dur": 4, "deps": ["b", "c"]},
        },
        12,
        [({}, 0), ({"x": {"dur": 7, "deps": []}, "y": {"dur": 9, "deps": []}}, 9)],
        "def solve(data):\n    if not data:\n        return 0\n    memo = {}\n    def fin(u):\n        if u in memo:\n            return memo[u]\n        d = data[u]\n        memo[u] = d['dur'] + max((fin(p) for p in d['deps']), default=0)\n        return memo[u]\n    return max(fin(k) for k in data)",
    )
    add(
        'Parse space-separated `key=val` log lines (`svc=... status=... ms=...`) into `{svc: {"count": int, "err": int, "median_ms": float}}` where `err` counts `int(status) >= 500` and `median_ms` is the exact median of `ms` as float (rounded to 1 decimal).',
        ["svc=api status=200 ms=10", "svc=api status=503 ms=30", "svc=db status=200 ms=5"],
        {
            "api": {"count": 2, "err": 1, "median_ms": 20.0},
            "db": {"count": 1, "err": 0, "median_ms": 5.0},
        },
        [
            ([], {}),
            (
                ["svc=a status=500 ms=1", "svc=a status=200 ms=2", "svc=a status=200 ms=9"],
                {"a": {"count": 3, "err": 1, "median_ms": 2.0}},
            ),
        ],
        "import statistics\nfrom collections import defaultdict\ndef solve(data):\n    grp = defaultdict(list)\n    errs = defaultdict(int)\n    for line in data:\n        kv = dict(p.split('=', 1) for p in line.split())\n        s = kv['svc']\n        grp[s].append(int(kv['ms']))\n        if int(kv['status']) >= 500:\n            errs[s] += 1\n    return {s: {'count': len(ms), 'err': errs[s], 'median_ms': round(float(statistics.median(ms)), 1)} for s, ms in grp.items()}",
    )
    add(
        'Expand a compact integer range string like `"1-3,5,8-10,2"` (optional spaces) into a deduplicated sorted list of ints (`[]` for empty string).',
        "1-3, 5, 8-10, 2",
        [1, 2, 3, 5, 8, 9, 10],
        [("", []), ("7-7,4-6", [4, 5, 6, 7]), ("10,1-2", [1, 2, 10])],
        "def solve(data):\n    if not data.strip():\n        return []\n    out = set()\n    for tok in data.split(','):\n        t = tok.strip()\n        if '-' in t:\n            a, b = (int(x) for x in t.split('-', 1))\n            out.update(range(a, b + 1))\n        elif t:\n            out.add(int(t))\n    return sorted(out)",
    )
    add(
        'Given `{"votes": {worker: answer_or_null}, "min_quorum": int}`, ignore `None` votes and return the answer with the highest vote count if that count is `>= min_quorum` (break ties lexicographically smallest answer), else `None`.',
        {"votes": {"w1": "A", "w2": "B", "w3": "A", "w4": None}, "min_quorum": 2},
        "A",
        [
            ({"votes": {"w1": "B", "w2": "A"}, "min_quorum": 1}, "A"),
            ({"votes": {"w1": "A", "w2": "B"}, "min_quorum": 2}, None),
        ],
        "from collections import Counter\ndef solve(data):\n    c = Counter(v for v in data['votes'].values() if v is not None)\n    if not c:\n        return None\n    ans, cnt = min(c.items(), key=lambda kv: (-kv[1], kv[0]))\n    return ans if cnt >= data['min_quorum'] else None",
    )
    add(
        'Given `{"cidr": str, "ips": [str]}`, return all valid IPv4 addresses from `ips` that belong to `cidr`, sorted by numeric IPv4 address ascending (ignore invalid IP strings).',
        {"cidr": "10.0.0.0/24", "ips": ["10.0.0.15", "10.0.1.1", "10.0.0.2", "not-an-ip"]},
        ["10.0.0.2", "10.0.0.15"],
        [
            (
                {"cidr": "192.168.1.0/25", "ips": ["192.168.1.127", "192.168.1.128"]},
                ["192.168.1.127"],
            ),
            ({"cidr": "10.0.0.1/32", "ips": []}, []),
        ],
        "import ipaddress\ndef solve(data):\n    net = ipaddress.IPv4Network(data['cidr'], strict=False)\n    ok = []\n    for raw in data['ips']:\n        try:\n            ip = ipaddress.IPv4Address(raw)\n        except ValueError:\n            continue\n        if ip in net:\n            ok.append(ip)\n    return [str(ip) for ip in sorted(ok)]",
    )
    _require(len(tasks) == 15, f"expected 15 tasks, got {len(tasks)}")
    return tasks


def _build_replay_and_control() -> list[dict[str, Any]]:
    # 15 train_replay plain-text Q&A (completely disjoint from the 10 held-out control prompts)
    replay_specs: list[tuple[str, str, list[str], list[str], str]] = [
        (
            "replay-01",
            "Reply with ONLY the HTTP status code integer for Not Found.",
            [r"\b404\b"],
            [r"\{", r"solution"],
            "404",
        ),
        (
            "replay-02",
            "Reply with ONLY the HTTP status code integer for Too Many Requests.",
            [r"\b429\b"],
            [r"\{", r"solution"],
            "429",
        ),
        (
            "replay-03",
            "In SQLite, which clause filters grouped aggregates after GROUP BY? Reply in 1-2 words.",
            [r"\bHAVING\b"],
            [r"\{", r"solution"],
            "HAVING",
        ),
        (
            "replay-04",
            "In jq, which operator provides a fallback default when the left side is null or false? Reply with ONLY the operator.",
            [r"//"],
            [r"\{", r"solution"],
            "//",
        ),
        (
            "replay-05",
            "In Python, which built-in function returns an iterator of (index, item) pairs? Reply with ONLY the function name.",
            [r"\benumerate\b"],
            [r"\{", r"solution"],
            "enumerate",
        ),
        (
            "replay-06",
            "What default TCP port does HTTPS use? Reply with ONLY the integer.",
            [r"\b443\b"],
            [r"\{", r"solution"],
            "443",
        ),
        (
            "replay-07",
            "In Unix shells, what exit code indicates command success? Reply with ONLY the integer.",
            [r"\b0\b"],
            [r"\{", r"solution"],
            "0",
        ),
        (
            "replay-08",
            "In SQLite, which function returns the first non-NULL argument? Reply with ONLY the function name.",
            [r"\bCOALESCE\b"],
            [r"\{", r"solution"],
            "COALESCE",
        ),
        (
            "replay-09",
            "What is 17 * 6? Reply with ONLY the integer.",
            [r"\b102\b"],
            [r"\{", r"solution"],
            "102",
        ),
        (
            "replay-10",
            "In Git/jj, what does SHA stand for? Reply in 3 words.",
            [r"Secure\s+Hash\s+Algorithm"],
            [r"\{", r"solution"],
            "Secure Hash Algorithm",
        ),
        (
            "replay-11",
            "Name the standard JSON media type (MIME type). Reply with ONLY the media type.",
            [r"application/json"],
            [r"\{", r"solution"],
            "application/json",
        ),
        (
            "replay-12",
            "In Python's collections module, which class supports O(1) pops from both ends? Reply with ONLY the class name.",
            [r"\bdeque\b"],
            [r"\{", r"solution"],
            "deque",
        ),
        (
            "replay-13",
            "What is the binary representation of decimal 13? Reply with ONLY the binary digits.",
            [r"\b1101\b"],
            [r"\{", r"solution"],
            "1101",
        ),
        (
            "replay-14",
            "In SQL, which JOIN keeps all rows from the left table even when no right row matches? Reply in 2 words.",
            [r"LEFT\s+(OUTER\s+)?JOIN"],
            [r"\{", r"solution"],
            "LEFT JOIN",
        ),
        (
            "replay-15",
            "What Unix signal number is SIGKILL? Reply with ONLY the integer.",
            [r"\b9\b"],
            [r"\{", r"solution"],
            "9",
        ),
    ]
    replay_tasks = [
        {
            "id": tid,
            "split": "train_replay",
            "prompt": prompt,
            "answer_any": ans_any,
            "answer_forbidden": ans_forbid,
            "reference_solution": ref,
        }
        for tid, prompt, ans_any, ans_forbid, ref in replay_specs
    ]

    # Reuse the exact 10 held-out control prompts from v1 prompts/tasks.jsonl
    v1_path = Path(__file__).resolve().parent.parent / "prompts" / "tasks.jsonl"
    controls = [
        json.loads(line)
        for line in v1_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["split"] == "control"
    ]
    _require(len(controls) == 10, f"expected 10 controls, got {len(controls)}")
    return replay_tasks + controls


def main() -> int:
    all_tasks = (
        _build_jq_train()
        + _build_sql_train()
        + _build_python_train()
        + _build_jq_eval()
        + _build_sql_eval()
        + _build_python_eval()
        + _build_replay_and_control()
    )

    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    exec_count = 0
    replay_count = 0

    for task in all_tasks:
        tid = task["id"]
        _require(tid not in seen_ids, f"duplicate id: {tid}")
        seen_ids.add(tid)
        norm = _normalize_prompt(task["prompt"])
        _require(norm not in seen_prompts, f"duplicate prompt: {tid}")
        seen_prompts.add(norm)
        if task.get("task_type") == "exec":
            exec_count += 1
        elif task["split"] == "train_replay":
            has_ref = isinstance(
                task.get("reference_answer") or task.get("reference_solution"), str
            )
            _require(has_ref, f"train_replay task missing reference answer: {tid}")
            replay_count += 1

    out_path = Path(__file__).resolve().parent.parent / "prompts" / "exec_tasks.jsonl"
    payload = "\n".join(json.dumps(t, ensure_ascii=False) for t in all_tasks) + "\n"
    verified = _write_and_verify_suite(out_path, payload)
    print(
        json.dumps(
            {
                "output": str(out_path),
                "total_tasks": len(all_tasks),
                "verification": "passed" if verified else "skipped (mesh-distill not in PATH)",
                "generated_exec_references": exec_count,
                "generated_replay_references": replay_count,
                "verified_exec_references": exec_count if verified else 0,
                "verified_replay_references": replay_count if verified else 0,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
