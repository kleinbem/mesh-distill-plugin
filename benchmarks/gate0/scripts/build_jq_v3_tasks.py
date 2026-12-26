"""Generate and live-verify the v3 jq domain-specialization benchmark (prompts/jq_exec_tasks.jsonl).

Design for Gate 0 (#2575):
- 200 train jq tasks (50 from v2 + 150 new compositional jq idiom tasks)
- 25 train_replay plain-text tasks (15 from v2 + 10 new, preventing JSON-overfit on control)
- 50 strictly held-out eval jq tasks (exact 15 from v2 + 35 new unseen jq tasks)
- 10 control plain-text tasks (exact 10 from v1/v2)

All jq tasks use `schema_mode="plan_first"` (`{"kind", "plan", "solution"}`) so small models
(and the MoA teacher) emit a concise step-by-step plan BEFORE the jq filter under standard
`mesh-llm serve` (`enable_thinking=False`). Reference solutions and replay reference answers are
staged to a temporary file and verified via `mesh-distill verify-suite` before atomically replacing
the output suite.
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
        "schema_mode": "plan_first",
        "exec_kind": "jq",
        "prompt": prompt,
        "public_cases": [{"input": pub_in, "expected": pub_out}],
        "hidden_cases": [{"input": inp, "expected": out} for inp, out in hidden],
        "reference_solution": ref,
    }


def _load_v2_base(
    v2_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_jq: list[dict[str, Any]] = []
    eval_jq: list[dict[str, Any]] = []
    replay: list[dict[str, Any]] = []
    control: list[dict[str, Any]] = []
    for raw in v2_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        t = json.loads(raw)
        if t.get("exec_kind") == "jq" and t["split"] == "train":
            t["schema_mode"] = "plan_first"
            train_jq.append(t)
        elif t.get("exec_kind") == "jq" and t["split"] == "eval":
            t["schema_mode"] = "plan_first"
            eval_jq.append(t)
        elif t["split"] == "train_replay":
            replay.append(t)
        elif t["split"] == "control":
            control.append(t)
    _require(len(train_jq) == 50, f"expected 50 v2 train jq, got {len(train_jq)}")
    _require(len(eval_jq) == 15, f"expected 15 v2 eval jq, got {len(eval_jq)}")
    _require(len(replay) == 15, f"expected 15 v2 replay, got {len(replay)}")
    _require(len(control) == 10, f"expected 10 v2 control, got {len(control)}")
    return train_jq, eval_jq, replay, control


def _build_new_train_jq() -> list[dict[str, Any]]:
    """Build train-jq-51 through train-jq-200 (150 compositional jq tasks across 6 idiom families)."""
    tasks: list[dict[str, Any]] = []
    idx = 50

    def add(spec: str, pub_in: Any, pub_out: Any, hidden: list[tuple[Any, Any]], ref: str) -> None:
        nonlocal idx
        idx += 1
        tasks.append(_make_jq(f"train-jq-{idx:03d}", "train", spec, pub_in, pub_out, hidden, ref))

    # =========================================================================
    # GROUP B (51-75): reduce & stateful folding
    # =========================================================================
    # 51
    add(
        "From an array of `{acct, delta}` ledger entries, compute final balances `{acct: balance}` using `reduce`.",
        [{"acct": "a", "delta": 10}, {"acct": "b", "delta": 5}, {"acct": "a", "delta": -3}],
        {"a": 7, "b": 5},
        [([], {}), ([{"acct": "x", "delta": 0}, {"acct": "x", "delta": 4}], {"x": 4})],
        "reduce .[] as $x ({}; .[$x.acct] += $x.delta)",
    )
    # 52
    add(
        "From an array of `{dept, role, headcount}`, build nested `{dept: {role: total_headcount}}`.",
        [
            {"dept": "eng", "role": "be", "headcount": 3},
            {"dept": "eng", "role": "be", "headcount": 2},
            {"dept": "ops", "role": "sre", "headcount": 4},
        ],
        {"eng": {"be": 5}, "ops": {"sre": 4}},
        [([], {}), ([{"dept": "d", "role": "r", "headcount": 1}], {"d": {"r": 1}})],
        "reduce .[] as $x ({}; .[$x.dept][$x.role] += $x.headcount)",
    )
    # 53
    add(
        "From an array of `{file, labels: [str]}`, map each label to the count of distinct files carrying that label as `{label: count}`.",
        [{"file": "a.rs", "labels": ["io", "net", "io"]}, {"file": "b.rs", "labels": ["net"]}],
        {"io": 1, "net": 2},
        [([], {}), ([{"file": "c.rs", "labels": []}], {})],
        "reduce .[] as $f ({}; reduce ($f.labels | unique)[] as $l (.; .[$l] += 1))",
    )
    # 54
    add(
        "From an array of integers, compute the maximum consecutive run of strictly positive (`> 0`) numbers.",
        [1, 2, 0, 3, 4, 5, -1, 2],
        3,
        [([], 0), ([-1, 0, -2], 0), ([7, 8], 2)],
        "reduce .[] as $n ({cur:0, best:0}; if $n > 0 then .cur += 1 | .best = ([.best, .cur] | max) else .cur = 0 end) | .best",
    )
    # 55
    add(
        "From an array of strings, deduplicate while preserving FIRST-seen order (do NOT sort).",
        ["b", "a", "b", "c", "a"],
        ["b", "a", "c"],
        [([], []), (["z", "z", "z"], ["z"])],
        "reduce .[] as $x ({seen:{}, out:[]}; if .seen[$x] then . else .seen[$x]=true | .out += [$x] end) | .out",
    )
    # 56
    add(
        "From an array of integers, return an array of prefix maximums (same length; `out[i] = max(in[0..i])`).",
        [3, 1, 5, 2, 6],
        [3, 3, 5, 5, 6],
        [([], []), ([-5, -2, -9], [-5, -2, -2])],
        "reduce .[] as $x ([]; . + [if length == 0 then $x elif $x > .[-1] then $x else .[-1] end])",
    )
    # 57
    add(
        'From an array of `{ts, op, val}` where `op` is `"add"`, `"sub"`, or `"set"`, fold starting from `0` and return the final integer.',
        [
            {"ts": 1, "op": "add", "val": 10},
            {"ts": 2, "op": "sub", "val": 3},
            {"ts": 3, "op": "set", "val": 20},
            {"ts": 4, "op": "add", "val": 5},
        ],
        25,
        [([], 0), ([{"ts": 1, "op": "sub", "val": 4}], -4)],
        'reduce .[] as $e (0; if $e.op == "add" then . + $e.val elif $e.op == "sub" then . - $e.val elif $e.op == "set" then $e.val else . end)',
    )
    # 58
    add(
        "From an array of `{k, v}` pairs, build `{k: [sorted unique v]}` using `reduce`.",
        [{"k": "x", "v": 3}, {"k": "x", "v": 1}, {"k": "x", "v": 3}, {"k": "y", "v": 2}],
        {"x": [1, 3], "y": [2]},
        [([], {}), ([{"k": "a", "v": 5}], {"a": [5]})],
        "reduce .[] as $i ({}; .[$i.k] = ((.[$i.k] // []) + [$i.v] | unique))",
    )
    # 59
    add(
        "From an array of `{path: [keys], val}` entries, set each nested path in an initially empty object and return it.",
        [
            {"path": ["db", "host"], "val": "localhost"},
            {"path": ["db", "port"], "val": 5432},
            {"path": ["debug"], "val": True},
        ],
        {"db": {"host": "localhost", "port": 5432}, "debug": True},
        [([], {}), ([{"path": ["a", "b", "c"], "val": 1}], {"a": {"b": {"c": 1}}})],
        "reduce .[] as $e ({}; setpath($e.path; $e.val))",
    )
    # 60
    add(
        "From an array of non-empty lowercase strings, group them by first letter into `{first_letter: [sorted unique words]}`.",
        ["ant", "apple", "bat", "ant"],
        {"a": ["ant", "apple"], "b": ["bat"]},
        [([], {}), (["cat", "car"], {"c": ["car", "cat"]})],
        "reduce .[] as $w ({}; .[$w[0:1]] = ((.[$w[0:1]] // []) + [$w] | unique))",
    )
    # 61
    add(
        "From an array of `{id, size}` items and `{limit, items}` wrapper, greedily pack items in order while cumulative size `<= limit`, returning the packed `id`s.",
        {
            "limit": 10,
            "items": [
                {"id": "a", "size": 4},
                {"id": "b", "size": 7},
                {"id": "c", "size": 5},
                {"id": "d", "size": 2},
            ],
        },
        ["a", "c"],
        [({"limit": 3, "items": [{"id": "x", "size": 5}]}, []), ({"limit": 10, "items": []}, [])],
        ".limit as $lim | reduce .items[] as $it ({used:0, ids:[]}; if .used + $it.size <= $lim then .used += $it.size | .ids += [$it.id] else . end) | .ids",
    )
    # 62
    add(
        "From an array of strings, run-length encode consecutive duplicates into `[[value, count], ...]`.",
        ["a", "a", "b", "a", "a", "a"],
        [["a", 2], ["b", 1], ["a", 3]],
        [([], []), (["x"], [["x", 1]])],
        "reduce .[] as $x ([]; if length > 0 and .[-1][0] == $x then .[-1][1] += 1 else . + [[$x, 1]] end)",
    )
    # 63
    add(
        "From an array of `{id, score}` objects, track `{min: int|null, max: int|null, sum: int, count: int}` in a single pass.",
        [{"id": 1, "score": 10}, {"id": 2, "score": 30}, {"id": 3, "score": 20}],
        {"min": 10, "max": 30, "sum": 60, "count": 3},
        [
            ([], {"min": None, "max": None, "sum": 0, "count": 0}),
            ([{"id": 1, "score": -5}], {"min": -5, "max": -5, "sum": -5, "count": 1}),
        ],
        "reduce .[] as $x ({min:null, max:null, sum:0, count:0}; .count += 1 | .sum += $x.score | .min = (if .min == null or $x.score < .min then $x.score else .min end) | .max = (if .max == null or $x.score > .max then $x.score else .max end))",
    )
    # 64
    add(
        "From an array of `{cat, item, price}`, return `{cat: {count: int, total: number}}`.",
        [
            {"cat": "book", "item": "a", "price": 12},
            {"cat": "book", "item": "b", "price": 8},
            {"cat": "pen", "item": "c", "price": 3},
        ],
        {"book": {"count": 2, "total": 20}, "pen": {"count": 1, "total": 3}},
        [([], {}), ([{"cat": "x", "item": "y", "price": 0}], {"x": {"count": 1, "total": 0}})],
        "reduce .[] as $i ({}; .[$i.cat].count += 1 | .[$i.cat].total += $i.price)",
    )
    # 65
    add(
        'From an array of `{epoch, status}` where status is `"up"` or `"down"`, count how many transitions occurred (adjacent elements with different `status`).',
        [
            {"epoch": 1, "status": "up"},
            {"epoch": 2, "status": "up"},
            {"epoch": 3, "status": "down"},
            {"epoch": 4, "status": "up"},
        ],
        2,
        [
            ([], 0),
            ([{"epoch": 1, "status": "up"}], 0),
            ([{"epoch": 1, "status": "up"}, {"epoch": 2, "status": "up"}], 0),
        ],
        "reduce .[] as $x ({prev:null, n:0}; if .prev != null and .prev != $x.status then .n += 1 else . end | .prev = $x.status) | .n",
    )
    # 66
    add(
        "From an array of `{src, dst}` directed edges, build adjacency list `{src: [sorted unique dst]}`.",
        [
            {"src": "a", "dst": "c"},
            {"src": "a", "dst": "b"},
            {"src": "a", "dst": "b"},
            {"src": "b", "dst": "c"},
        ],
        {"a": ["b", "c"], "b": ["c"]},
        [([], {}), ([{"src": "x", "dst": "y"}], {"x": ["y"]})],
        "reduce .[] as $e ({}; .[$e.src] = ((.[$e.src] // []) + [$e.dst] | unique))",
    )
    # 67
    add(
        "From an array of `{src, dst}` directed edges, compute the in-degree of every destination node `{dst: count}`.",
        [{"src": "a", "dst": "b"}, {"src": "c", "dst": "b"}, {"src": "b", "dst": "d"}],
        {"b": 2, "d": 1},
        [([], {}), ([{"src": "x", "dst": "x"}], {"x": 1})],
        "reduce .[] as $e ({}; .[$e.dst] += 1)",
    )
    # 68
    add(
        "From an array of `{tag, weight}`, return `{tag: max_weight}` keeping the maximum weight seen per tag.",
        [
            {"tag": "a", "weight": 3},
            {"tag": "b", "weight": 7},
            {"tag": "a", "weight": 9},
            {"tag": "a", "weight": 2},
        ],
        {"a": 9, "b": 7},
        [([], {}), ([{"tag": "z", "weight": -4}, {"tag": "z", "weight": -1}], {"z": -1})],
        "reduce .[] as $x ({}; .[$x.tag] = (if has($x.tag) then ([.[$x.tag], $x.weight] | max) else $x.weight end))",
    )
    # 69
    add(
        "From an array of `{id, amount}`, split into `{pos: sum_of_positive, neg: sum_of_negative}` (0 if none).",
        [
            {"id": 1, "amount": 10},
            {"id": 2, "amount": -4},
            {"id": 3, "amount": 5},
            {"id": 4, "amount": -6},
        ],
        {"pos": 15, "neg": -10},
        [([], {"pos": 0, "neg": 0}), ([{"id": 1, "amount": 0}], {"pos": 0, "neg": 0})],
        "reduce .[] as $x ({pos:0, neg:0}; if $x.amount > 0 then .pos += $x.amount elif $x.amount < 0 then .neg += $x.amount else . end)",
    )
    # 70
    add(
        "From `{seed: int, steps: [int]}`, compute the array of running balances starting AFTER each step applied to `seed`.",
        {"seed": 100, "steps": [10, -25, 5]},
        [110, 85, 90],
        [({"seed": 5, "steps": []}, []), ({"seed": 0, "steps": [-3, -2]}, [-3, -5])],
        "reduce .steps[] as $d ({cur:.seed, out:[]}; .cur += $d | .out += [.cur]) | .out",
    )
    # 71
    add(
        'From an array of flag-operation strings where `"-x"` removes flag `"x"` and any other string adds that flag starting from an empty set, return the sorted final active flags.',
        ["a", "b", "-a", "c", "b"],
        ["b", "c"],
        [([], []), (["x", "-x", "-y"], [])],
        'reduce .[] as $op ({}; if ($op | startswith("-")) then del(.[$op[1:]]) else .[$op] = true end) | keys',
    )
    # 72
    add(
        "From an array of `{key, val}` objects, merge them left-to-right so LATER non-null values overwrite earlier ones, ignoring entries where `val == null`.",
        [
            {"key": "a", "val": 1},
            {"key": "b", "val": 2},
            {"key": "a", "val": None},
            {"key": "b", "val": 9},
        ],
        {"a": 1, "b": 9},
        [([], {}), ([{"key": "k", "val": None}], {})],
        "reduce .[] as $x ({}; if $x.val != null then .[$x.key] = $x.val else . end)",
    )
    # 73
    add(
        "From an array of `{group, items: [str]}`, return `{group: [sorted unique items]}` merging duplicate groups.",
        [
            {"group": "g1", "items": ["b", "a"]},
            {"group": "g1", "items": ["a", "c"]},
            {"group": "g2", "items": []},
        ],
        {"g1": ["a", "b", "c"], "g2": []},
        [([], {}), ([{"group": "x", "items": ["z"]}], {"x": ["z"]})],
        "reduce .[] as $g ({}; .[$g.group] = ((.[$g.group] // []) + $g.items | unique))",
    )
    # 74
    add(
        "From an array of numbers, count elements in 3 ranges: `{neg: count(<0), zero: count(==0), pos: count(>0)}`.",
        [-3, 0, 5, 0, -1, 2],
        {"neg": 2, "zero": 2, "pos": 2},
        [([], {"neg": 0, "zero": 0, "pos": 0}), ([1, 2], {"neg": 0, "zero": 0, "pos": 2})],
        "reduce .[] as $n ({neg:0, zero:0, pos:0}; if $n < 0 then .neg += 1 elif $n == 0 then .zero += 1 else .pos += 1 end)",
    )
    # 75
    add(
        "From an array of directed edges `{from, to}`, build the reverse adjacency map `{to: [sorted unique from]}`.",
        [{"from": "a", "to": "c"}, {"from": "b", "to": "c"}, {"from": "a", "to": "b"}],
        {"b": ["a"], "c": ["a", "b"]},
        [([], {}), ([{"from": "x", "to": "y"}, {"from": "x", "to": "y"}], {"y": ["x"]})],
        "reduce .[] as $e ({}; .[$e.to] = ((.[$e.to] // []) + [$e.from] | unique))",
    )

    # =========================================================================
    # GROUP C (76-100): Lexical binding (`as $x`) & multi-source joins/lookups
    # =========================================================================
    # 76
    add(
        "Given `{threshold: num, readings: [{sensor, val}]}`, return sorted unique `sensor` names that have at least one reading `>= threshold`.",
        {
            "threshold": 50,
            "readings": [
                {"sensor": "s2", "val": 60},
                {"sensor": "s1", "val": 49},
                {"sensor": "s2", "val": 70},
                {"sensor": "s3", "val": 50},
            ],
        },
        ["s2", "s3"],
        [
            ({"threshold": 100, "readings": [{"sensor": "a", "val": 10}]}, []),
            ({"threshold": 0, "readings": []}, []),
        ],
        ".threshold as $t | [.readings[] | select(.val >= $t) | .sensor] | unique",
    )
    # 77
    add(
        "Given `{tax_rate: num, lines: [{sku, subtotal}]}`, return each line as `{sku, total}` where `total = ((subtotal * (1 + tax_rate)) * 100 | round) / 100`.",
        {"tax_rate": 0.1, "lines": [{"sku": "a", "subtotal": 10}, {"sku": "b", "subtotal": 25.5}]},
        [{"sku": "a", "total": 11}, {"sku": "b", "total": 28.05}],
        [
            ({"tax_rate": 0, "lines": []}, []),
            (
                {"tax_rate": 0.075, "lines": [{"sku": "x", "subtotal": 100}]},
                [{"sku": "x", "total": 107.5}],
            ),
        ],
        ".tax_rate as $r | [.lines[] | {sku, total: ((.subtotal * (1 + $r) * 100 | round) / 100)}]",
    )
    # 78
    add(
        "Given `{weights: {field: num}, items: [{id, scores: {field: num}}]}`, compute `{id: weighted_sum}` for each item (missing field score defaults to 0).",
        {
            "weights": {"a": 2, "b": 3},
            "items": [{"id": "i1", "scores": {"a": 5, "b": 1}}, {"id": "i2", "scores": {"a": 4}}],
        },
        {"i1": 13, "i2": 8},
        [
            ({"weights": {"a": 1}, "items": []}, {}),
            ({"weights": {}, "items": [{"id": "z", "scores": {"a": 9}}]}, {"z": 0}),
        ],
        ".weights as $w | reduce .items[] as $it ({}; .[$it.id] = ([($w | to_entries[]) | .value * ($it.scores[.key] // 0)] | add // 0))",
    )
    # 79
    add(
        "Given `{catalog: [{id, price}], orders: [{id, qty}]}`, return total revenue across all orders (skip unknown catalog ids).",
        {
            "catalog": [{"id": "p1", "price": 10}, {"id": "p2", "price": 25}],
            "orders": [{"id": "p1", "qty": 3}, {"id": "p9", "qty": 2}, {"id": "p2", "qty": 1}],
        },
        55,
        [
            ({"catalog": [], "orders": [{"id": "p1", "qty": 2}]}, 0),
            ({"catalog": [{"id": "a", "price": 5}], "orders": []}, 0),
        ],
        "(reduce .catalog[] as $c ({}; .[$c.id] = $c.price)) as $p | [.orders[] | ($p[.id] // 0) * .qty] | add // 0",
    )
    # 80
    add(
        "Given `{aliases: {old: new}, names: [str]}`, rewrite every name using `aliases[name] // name` preserving order.",
        {"aliases": {"js": "javascript", "py": "python"}, "names": ["py", "rust", "js"]},
        ["python", "rust", "javascript"],
        [({"aliases": {}, "names": ["a"]}, ["a"]), ({"aliases": {"a": "b"}, "names": []}, [])],
        ".aliases as $a | [.names[] | $a[.] // .]",
    )
    # 81
    add(
        "Given `{banned: [str], comments: [{id, author}]}`, return `id`s of comments whose `author` is NOT in `banned`, preserving order.",
        {
            "banned": ["spam", "bot"],
            "comments": [
                {"id": 1, "author": "alice"},
                {"id": 2, "author": "bot"},
                {"id": 3, "author": "bob"},
            ],
        },
        [1, 3],
        [
            ({"banned": [], "comments": [{"id": 9, "author": "x"}]}, [9]),
            ({"banned": ["a"], "comments": [{"id": 1, "author": "a"}]}, []),
        ],
        "(.banned | map({(.): true}) | add // {}) as $b | [.comments[] | select($b[.author] | not) | .id]",
    )
    # 82
    add(
        "Given `{quotas: {team: int}, usage: [{team, gb}]}`, return sorted `team` names whose summed `gb` strictly exceeds `quotas[team]` (ignore teams missing from `quotas`).",
        {
            "quotas": {"a": 100, "b": 50},
            "usage": [
                {"team": "a", "gb": 60},
                {"team": "a", "gb": 50},
                {"team": "b", "gb": 50},
                {"team": "c", "gb": 999},
            ],
        },
        ["a"],
        [
            ({"quotas": {"x": 10}, "usage": []}, []),
            (
                {
                    "quotas": {"x": 10, "y": 5},
                    "usage": [{"team": "y", "gb": 6}, {"team": "x", "gb": 11}],
                },
                ["x", "y"],
            ),
        ],
        ".quotas as $q | (reduce .usage[] as $u ({}; .[$u.team] += $u.gb)) | [to_entries[] | select(($q[.key] != null) and (.value > $q[.key])) | .key] | sort",
    )
    # 83
    add(
        "Given `{base_url: str, routes: [{name, path}]}`, return `{name: base_url + path}`.",
        {
            "base_url": "https://api.example.com",
            "routes": [
                {"name": "health", "path": "/health"},
                {"name": "users", "path": "/v1/users"},
            ],
        },
        {"health": "https://api.example.com/health", "users": "https://api.example.com/v1/users"},
        [({"base_url": "http://x", "routes": []}, {})],
        ".base_url as $b | reduce .routes[] as $r ({}; .[$r.name] = ($b + $r.path))",
    )
    # 84
    add(
        "Given `{env: str, services: [{name, envs: {env: port}}]}`, return `{name: port}` for services that define a non-null port for `env`.",
        {
            "env": "prod",
            "services": [
                {"name": "api", "envs": {"dev": 8080, "prod": 443}},
                {"name": "worker", "envs": {"dev": 9000}},
                {"name": "db", "envs": {"prod": None}},
            ],
        },
        {"api": 443},
        [({"env": "stage", "services": [{"name": "a", "envs": {"prod": 80}}]}, {})],
        ".env as $e | reduce .services[] as $s ({}; if $s.envs[$e] != null then .[$s.name] = $s.envs[$e] else . end)",
    )
    # 85
    add(
        "Given `{users: [{id, team}], tasks: [{id, owner_id}]}`, return `{team: task_count}` counting tasks per owner's team (skip tasks with unknown `owner_id`).",
        {
            "users": [{"id": "u1", "team": "core"}, {"id": "u2", "team": "ui"}],
            "tasks": [
                {"id": "t1", "owner_id": "u1"},
                {"id": "t2", "owner_id": "u1"},
                {"id": "t3", "owner_id": "u9"},
            ],
        },
        {"core": 2},
        [
            ({"users": [], "tasks": [{"id": "t1", "owner_id": "u1"}]}, {}),
            ({"users": [{"id": "u1", "team": "a"}], "tasks": []}, {}),
        ],
        "(reduce .users[] as $u ({}; .[$u.id] = $u.team)) as $t | reduce .tasks[] as $x ({}; if $t[$x.owner_id] != null then .[$t[$x.owner_id]] += 1 else . end)",
    )
    # 86
    add(
        "Given `{min: num, max: num, values: [num]}`, clamp every value into `[min, max]` preserving order.",
        {"min": 0, "max": 10, "values": [-5, 0, 4, 10, 25]},
        [0, 0, 4, 10, 10],
        [
            ({"min": 2, "max": 5, "values": []}, []),
            ({"min": -10, "max": -1, "values": [0, -20, -3]}, [-1, -10, -3]),
        ],
        ".min as $lo | .max as $hi | [.values[] | if . < $lo then $lo elif . > $hi then $hi else . end]",
    )
    # 87
    add(
        "Given `{required: [str], configs: [{name, keys: [str]}]}`, return sorted `name`s of configs that contain EVERY key in `required`.",
        {
            "required": ["host", "port"],
            "configs": [
                {"name": "b", "keys": ["host", "port", "tls"]},
                {"name": "a", "keys": ["host"]},
                {"name": "c", "keys": ["port", "host"]},
            ],
        },
        ["b", "c"],
        [
            ({"required": [], "configs": [{"name": "x", "keys": []}]}, ["x"]),
            ({"required": ["k"], "configs": []}, []),
        ],
        ".required as $req | [.configs[] | select((.keys | map({(.): true}) | add // {}) as $has | ($req | all($has[.]))) | .name] | sort",
    )
    # 88
    add(
        "Given `{scale: num, points: [{x, y}]}`, scale each point's `x` and `y` by `scale` and drop points where both are `0`.",
        {"scale": 2, "points": [{"x": 1, "y": -2}, {"x": 0, "y": 0}, {"x": 3, "y": 0}]},
        [{"x": 2, "y": -4}, {"x": 6, "y": 0}],
        [({"scale": 0, "points": [{"x": 1, "y": 2}]}, []), ({"scale": 3, "points": []}, [])],
        ".scale as $s | [.points[] | {x: (.x * $s), y: (.y * $s)} | select(.x != 0 or .y != 0)]",
    )
    # 89
    add(
        "Given `{defaults: {k: v}, rows: [{...}]}`, fill missing keys in each row from `defaults` (existing row keys win, even if `0` or `false`).",
        {
            "defaults": {"retries": 3, "tls": True},
            "rows": [{"name": "a", "tls": False}, {"name": "b", "retries": 0}],
        },
        [{"retries": 3, "tls": False, "name": "a"}, {"retries": 0, "tls": True, "name": "b"}],
        [
            ({"defaults": {"x": 1}, "rows": []}, []),
            ({"defaults": {"x": 1}, "rows": [{}]}, [{"x": 1}]),
        ],
        ".defaults as $d | [.rows[] | $d + .]",
    )
    # 90
    add(
        "Given `{prefix: str, items: [str]}`, return items starting with `prefix` with `prefix` stripped, sorted ascending.",
        {"prefix": "app_", "items": ["app_web", "sys_db", "app_api", "app_"]},
        ["", "api", "web"],
        [
            ({"prefix": "x", "items": ["y", "z"]}, []),
            ({"prefix": "", "items": ["b", "a"]}, ["a", "b"]),
        ],
        ".prefix as $p | [.items[] | select(startswith($p)) | ltrimstr($p)] | sort",
    )
    # 91
    add(
        "Given `{now: int, ttl: int, sessions: [{id, updated_at}]}`, return sorted `id`s of active sessions where `now - updated_at <= ttl`.",
        {
            "now": 1000,
            "ttl": 60,
            "sessions": [
                {"id": "s2", "updated_at": 940},
                {"id": "s1", "updated_at": 939},
                {"id": "s3", "updated_at": 995},
            ],
        },
        ["s2", "s3"],
        [
            ({"now": 100, "ttl": 10, "sessions": []}, []),
            ({"now": 50, "ttl": 0, "sessions": [{"id": "a", "updated_at": 50}]}, ["a"]),
        ],
        ".now as $now | .ttl as $ttl | [.sessions[] | select(($now - .updated_at) <= $ttl) | .id] | sort",
    )
    # 92
    add(
        'Given `{mapping: {code: label}, events: [{id, code}]}`, group event `id`s (sorted) under each mapped label (`mapping[code] // "unknown"`).',
        {
            "mapping": {"E1": "net", "E2": "disk"},
            "events": [{"id": 3, "code": "E1"}, {"id": 1, "code": "E1"}, {"id": 2, "code": "E9"}],
        },
        {"net": [1, 3], "unknown": [2]},
        [
            ({"mapping": {}, "events": []}, {}),
            ({"mapping": {"A": "ok"}, "events": [{"id": 5, "code": "A"}]}, {"ok": [5]}),
        ],
        '.mapping as $m | reduce .events[] as $e ({}; ($m[$e.code] // "unknown") as $lbl | .[$lbl] = ((.[$lbl] // []) + [$e.id] | sort))',
    )
    # 93
    add(
        'Given `{owners: {svc: team}, alerts: [{svc, sev}]}`, return `{team: count}` counting `sev == "crit"` alerts per team (use `"unowned"` if svc not in `owners`).',
        {
            "owners": {"api": "core"},
            "alerts": [
                {"svc": "api", "sev": "crit"},
                {"svc": "api", "sev": "warn"},
                {"svc": "web", "sev": "crit"},
            ],
        },
        {"core": 1, "unowned": 1},
        [({"owners": {}, "alerts": [{"svc": "a", "sev": "warn"}]}, {})],
        '.owners as $o | reduce (.alerts[] | select(.sev == "crit")) as $a ({}; .[$o[$a.svc] // "unowned"] += 1)',
    )
    # 94
    add(
        "Given `{discounts: {tier: pct}, buyers: [{name, tier, spend}]}`, return `{name: net}` where `net = ((spend * (1 - (discounts[tier] // 0) / 100)) * 100 | round) / 100`.",
        {
            "discounts": {"gold": 20, "silver": 10},
            "buyers": [
                {"name": "ada", "tier": "gold", "spend": 100},
                {"name": "bob", "tier": "free", "spend": 50},
            ],
        },
        {"ada": 80, "bob": 50},
        [
            ({"discounts": {}, "buyers": []}, {}),
            (
                {
                    "discounts": {"vip": 15},
                    "buyers": [{"name": "c", "tier": "vip", "spend": 33.33}],
                },
                {"c": 28.33},
            ),
        ],
        ".discounts as $d | reduce .buyers[] as $b ({}; .[$b.name] = ((($b.spend * (1 - (($d[$b.tier] // 0) / 100))) * 100 | round) / 100))",
    )
    # 95
    add(
        "Given `{hosts: [{id, region}], metrics: [{host_id, cpu}]}`, return `{region: avg_cpu}` rounded to 1 decimal for regions with at least 1 metric.",
        {
            "hosts": [
                {"id": "h1", "region": "us"},
                {"id": "h2", "region": "us"},
                {"id": "h3", "region": "eu"},
            ],
            "metrics": [{"host_id": "h1", "cpu": 40}, {"host_id": "h2", "cpu": 55}],
        },
        {"us": 47.5},
        [
            ({"hosts": [], "metrics": [{"host_id": "h1", "cpu": 10}]}, {}),
            (
                {
                    "hosts": [{"id": "h1", "region": "ap"}],
                    "metrics": [
                        {"host_id": "h1", "cpu": 10},
                        {"host_id": "h1", "cpu": 20},
                        {"host_id": "h1", "cpu": 20},
                    ],
                },
                {"ap": 16.7},
            ),
        ],
        "(reduce .hosts[] as $h ({}; .[$h.id] = $h.region)) as $r | [.metrics[] | select($r[.host_id] != null) | {region: $r[.host_id], cpu}] | group_by(.region) | map({key: .[0].region, value: (((map(.cpu) | add / length) * 10 | round) / 10)}) | from_entries",
    )
    # 96
    add(
        "Given `{target: str, grid: [[str]]}`, return an array of `[row_idx, col_idx]` pairs where `grid[r][c] == target` in row-major order.",
        {"target": "X", "grid": [["O", "X"], ["X", "O"], ["O", "O"]]},
        [[0, 1], [1, 0]],
        [({"target": "Z", "grid": [["A"]]}, []), ({"target": "A", "grid": []}, [])],
        ".target as $t | [range(0; .grid | length) as $r | range(0; .grid[$r] | length) as $c | select(.grid[$r][$c] == $t) | [$r, $c]]",
    )
    # 97
    add(
        "Given `{k: int, nums: [int]}`, return all elements strictly greater than the `k`-th smallest unique element (1-indexed; return `[]` if fewer than `k` unique elements).",
        {"k": 2, "nums": [5, 1, 3, 1, 4, 2]},
        [3, 4, 5],
        [({"k": 5, "nums": [1, 2]}, []), ({"k": 1, "nums": [4, 4, 9]}, [9])],
        ".k as $k | (.nums | unique) as $u | if ($u | length) < $k then [] else ($u[$k - 1]) as $cut | [$u[] | select(. > $cut)] end",
    )
    # 98
    add(
        "Given `{exclude_keys: [str], obj: {...}}`, delete all keys listed in `exclude_keys` from `obj`.",
        {"exclude_keys": ["secret", "token"], "obj": {"id": 1, "secret": "x", "name": "a"}},
        {"id": 1, "name": "a"},
        [
            ({"exclude_keys": [], "obj": {"a": 1}}, {"a": 1}),
            ({"exclude_keys": ["a"], "obj": {}}, {}),
        ],
        ".exclude_keys as $ex | reduce $ex[] as $k (.obj; del(.[$k]))",
    )
    # 99
    add(
        "Given `{schema: {field: default_val}, record: {...}}`, output an object having EXACTLY the keys in `schema`, taking `record[k]` when `record | has(k)` and `record[k] != null`, else `schema[k]`.",
        {
            "schema": {"host": "localhost", "port": 80, "tls": False},
            "record": {"port": 443, "host": None, "extra": 9},
        },
        {"host": "localhost", "port": 443, "tls": False},
        [
            ({"schema": {"a": 1}, "record": {"a": 0}}, {"a": 0}),
            ({"schema": {}, "record": {"x": 1}}, {}),
        ],
        ".record as $r | .schema | with_entries(.key as $k | .value = (if ($r | has($k)) and $r[$k] != null then $r[$k] else .value end))",
    )
    # 100
    add(
        "Given `{factor: num, budgets: {dept: num}}`, return `{dept: (budget * factor | floor)}` only for departments whose scaled budget is `>= 10`.",
        {"factor": 0.5, "budgets": {"eng": 50, "ops": 19, "hr": 20}},
        {"eng": 25, "hr": 10},
        [
            ({"factor": 1, "budgets": {}}, {}),
            ({"factor": 2, "budgets": {"a": 5, "b": 4}}, {"a": 10}),
        ],
        ".factor as $f | .budgets | with_entries(.value = (.value * $f | floor) | select(.value >= 10))",
    )

    # =========================================================================
    # GROUP D (101-125): group_by, sort_by, min_by, max_by, unique_by, rollups
    # =========================================================================
    # 101
    add(
        "From an array of `{dept, emp, salary}`, return `{dept: emp}` for the highest-paid employee in each department (tie-break by smallest `emp`).",
        [
            {"dept": "eng", "emp": "b", "salary": 100},
            {"dept": "eng", "emp": "a", "salary": 100},
            {"dept": "ops", "emp": "c", "salary": 90},
        ],
        {"eng": "a", "ops": "c"},
        [
            ([], {}),
            (
                [{"dept": "x", "emp": "z", "salary": 50}, {"dept": "x", "emp": "y", "salary": 75}],
                {"x": "y"},
            ),
        ],
        "group_by(.dept) | map({key: .[0].dept, value: (sort_by([-.salary, .emp])[0].emp)}) | from_entries",
    )
    # 102
    add(
        "From an array of `{svc, ms}`, return `{svc: median_ms}` where median of an even-length list is the average of the two middle values.",
        [
            {"svc": "api", "ms": 10},
            {"svc": "api", "ms": 30},
            {"svc": "api", "ms": 20},
            {"svc": "db", "ms": 4},
            {"svc": "db", "ms": 8},
        ],
        {"api": 20, "db": 6},
        [([], {}), ([{"svc": "x", "ms": 5}], {"x": 5})],
        "group_by(.svc) | map({key: .[0].svc, value: (map(.ms) | sort | length as $n | if $n % 2 == 1 then .[$n / 2 | floor] else (.[$n/2 - 1] + .[$n/2]) / 2 end)}) | from_entries",
    )
    # 103
    add(
        "From an array of `{repo, lang, stars}`, return top 2 repos per `lang` as `{lang: [repo_names]}` ordered by `stars` desc then `repo` asc.",
        [
            {"repo": "r1", "lang": "rs", "stars": 50},
            {"repo": "r2", "lang": "rs", "stars": 100},
            {"repo": "r3", "lang": "rs", "stars": 50},
            {"repo": "p1", "lang": "py", "stars": 10},
        ],
        {"py": ["p1"], "rs": ["r2", "r1"]},
        [
            ([], {}),
            (
                [
                    {"repo": "b", "lang": "go", "stars": 1},
                    {"repo": "a", "lang": "go", "stars": 1},
                    {"repo": "c", "lang": "go", "stars": 1},
                ],
                {"go": ["a", "b"]},
            ),
        ],
        "group_by(.lang) | map({key: .[0].lang, value: (sort_by([-.stars, .repo])[:2] | map(.repo))}) | from_entries",
    )
    # 104
    add(
        "From an array of `{svc, ts, ok}`, return sorted `svc` names whose MOST RECENT event (largest `ts`) has `ok == false`.",
        [
            {"svc": "api", "ts": 1, "ok": False},
            {"svc": "api", "ts": 2, "ok": True},
            {"svc": "db", "ts": 1, "ok": True},
            {"svc": "db", "ts": 5, "ok": False},
        ],
        ["db"],
        [
            ([], []),
            ([{"svc": "a", "ts": 1, "ok": False}, {"svc": "b", "ts": 1, "ok": False}], ["a", "b"]),
        ],
        "[group_by(.svc)[] | max_by(.ts) | select(.ok == false) | .svc] | sort",
    )
    # 105
    add(
        "From an array of `{id, group, prio}`, keep ONE item per `group`: the item with lowest `prio` (tie-break by smallest `id`). Return sorted by `group`.",
        [
            {"id": "b", "group": "g1", "prio": 2},
            {"id": "a", "group": "g1", "prio": 2},
            {"id": "c", "group": "g2", "prio": 1},
        ],
        [{"id": "a", "group": "g1", "prio": 2}, {"id": "c", "group": "g2", "prio": 1}],
        [
            ([], []),
            (
                [{"id": "x", "group": "g", "prio": 5}, {"id": "y", "group": "g", "prio": 1}],
                [{"id": "y", "group": "g", "prio": 1}],
            ),
        ],
        "group_by(.group) | map(sort_by([.prio, .id])[0])",
    )
    # 106
    add(
        "From an array of `{day, sales}`, return `{day, total, pct}` for each day (sorted by `day`), where `pct` is percentage of grand total rounded to 1 decimal.",
        [{"day": "Mon", "sales": 30}, {"day": "Tue", "sales": 50}, {"day": "Mon", "sales": 20}],
        [{"day": "Mon", "total": 50, "pct": 50}, {"day": "Tue", "total": 50, "pct": 50}],
        [
            ([], []),
            (
                [{"day": "Fri", "sales": 1}, {"day": "Sat", "sales": 2}],
                [{"day": "Fri", "total": 1, "pct": 33.3}, {"day": "Sat", "total": 2, "pct": 66.7}],
            ),
        ],
        "(map(.sales) | add // 0) as $tot | group_by(.day) | map((map(.sales) | add) as $s | {day: .[0].day, total: $s, pct: (if $tot == 0 then 0 else (($s * 100 / $tot) * 10 | round) / 10 end)})",
    )
    # 107
    add(
        "From an array of `{user, host}` logins, return sorted `user`s who logged into 2 or more DISTINCT hosts.",
        [
            {"user": "a", "host": "h1"},
            {"user": "a", "host": "h1"},
            {"user": "b", "host": "h1"},
            {"user": "b", "host": "h2"},
        ],
        ["b"],
        [
            ([], []),
            (
                [
                    {"user": "x", "host": "h1"},
                    {"user": "x", "host": "h2"},
                    {"user": "a", "host": "h1"},
                    {"user": "a", "host": "h3"},
                ],
                ["a", "x"],
            ),
        ],
        "[group_by(.user)[] | select((map(.host) | unique | length) >= 2) | .[0].user] | sort",
    )
    # 108
    add(
        "From an array of `{category, price}`, return `{category: {min: num, max: num}}`.",
        [
            {"category": "a", "price": 10},
            {"category": "a", "price": 4},
            {"category": "b", "price": 7},
        ],
        {"a": {"min": 4, "max": 10}, "b": {"min": 7, "max": 7}},
        [
            ([], {}),
            (
                [{"category": "x", "price": -2}, {"category": "x", "price": 3}],
                {"x": {"min": -2, "max": 3}},
            ),
        ],
        "group_by(.category) | map({key: .[0].category, value: {min: (map(.price) | min), max: (map(.price) | max)}}) | from_entries",
    )
    # 109
    add(
        "From an array of `{name, tags: [str]}`, sort by number of tags DESCENDING, then `name` ASCENDING, returning only `name`s.",
        [
            {"name": "b", "tags": ["x"]},
            {"name": "c", "tags": ["x", "y"]},
            {"name": "a", "tags": ["z"]},
        ],
        ["c", "a", "b"],
        [([], []), ([{"name": "z", "tags": []}, {"name": "a", "tags": []}], ["a", "z"])],
        "sort_by([-((.tags // []) | length), .name]) | map(.name)",
    )
    # 110
    add(
        "From an array of `{env, host, alive}`, return `{env: {up: count_true, down: count_false}}`.",
        [
            {"env": "prod", "host": "h1", "alive": True},
            {"env": "prod", "host": "h2", "alive": False},
            {"env": "dev", "host": "h3", "alive": True},
        ],
        {"dev": {"up": 1, "down": 0}, "prod": {"up": 1, "down": 1}},
        [([], {}), ([{"env": "qa", "host": "h", "alive": False}], {"qa": {"up": 0, "down": 1}})],
        "group_by(.env) | map({key: .[0].env, value: {up: ([.[] | select(.alive)] | length), down: ([.[] | select(.alive | not)] | length)}}) | from_entries",
    )
    # 111
    add(
        "From an array of `{job, dur}` records, return the `job` with the largest TOTAL duration (tie-break smallest `job`, null if empty).",
        [{"job": "b", "dur": 10}, {"job": "a", "dur": 4}, {"job": "a", "dur": 6}],
        "a",
        [([], None), ([{"job": "x", "dur": 5}, {"job": "y", "dur": 9}], "y")],
        "if length == 0 then null else group_by(.job) | map({job: .[0].job, tot: (map(.dur) | add)}) | sort_by([-.tot, .job])[0].job end",
    )
    # 112
    add(
        "From an array of `{id, ts, msg}`, deduplicate by `id` keeping the entry with the SMALLEST `ts`, returning sorted by `ts` ascending then `id` ascending.",
        [
            {"id": "b", "ts": 20, "msg": "m2"},
            {"id": "a", "ts": 10, "msg": "m1"},
            {"id": "a", "ts": 5, "msg": "m0"},
        ],
        [{"id": "a", "ts": 5, "msg": "m0"}, {"id": "b", "ts": 20, "msg": "m2"}],
        [
            ([], []),
            (
                [{"id": "x", "ts": 1, "msg": "a"}, {"id": "y", "ts": 1, "msg": "b"}],
                [{"id": "x", "ts": 1, "msg": "a"}, {"id": "y", "ts": 1, "msg": "b"}],
            ),
        ],
        "group_by(.id) | map(min_by(.ts)) | sort_by([.ts, .id])",
    )
    # 113
    add(
        "From an array of `{team, score}`, return sorted `team` names whose average score is strictly below the overall average across all records.",
        [
            {"team": "a", "score": 90},
            {"team": "a", "score": 80},
            {"team": "b", "score": 40},
            {"team": "c", "score": 70},
        ],
        ["b"],
        [([], []), ([{"team": "x", "score": 10}, {"team": "y", "score": 10}], [])],
        "if length == 0 then [] else (map(.score) | add / length) as $avg | [group_by(.team)[] | select((map(.score) | add / length) < $avg) | .[0].team] | sort end",
    )
    # 114
    add(
        "From an array of `{id, category, active}`, return an array of `{category, active_ids}` (sorted by `category`, `active_ids` sorted) omitting categories with zero active items.",
        [
            {"id": "2", "category": "c", "active": True},
            {"id": "1", "category": "c", "active": True},
            {"id": "3", "category": "d", "active": False},
        ],
        [{"category": "c", "active_ids": ["1", "2"]}],
        [([], []), ([{"id": "1", "category": "a", "active": False}], [])],
        "[.[] | select(.active)] | group_by(.category) | map({category: .[0].category, active_ids: (map(.id) | sort)})",
    )
    # 115
    add(
        "From an array of `{cluster, node, pods}`, return `{cluster: total_pods}` only for clusters with `total_pods >= 10`.",
        [
            {"cluster": "c1", "node": "n1", "pods": 6},
            {"cluster": "c1", "node": "n2", "pods": 5},
            {"cluster": "c2", "node": "n3", "pods": 9},
        ],
        {"c1": 11},
        [([], {}), ([{"cluster": "x", "node": "n", "pods": 10}], {"x": 10})],
        "group_by(.cluster) | map({key: .[0].cluster, value: (map(.pods) | add)} | select(.value >= 10)) | from_entries",
    )
    # 116
    add(
        "From an array of `{bucket, val}`, return `{bucket: spread}` where `spread = max(val) - min(val)`.",
        [{"bucket": "a", "val": 2}, {"bucket": "a", "val": 10}, {"bucket": "b", "val": 5}],
        {"a": 8, "b": 0},
        [([], {}), ([{"bucket": "z", "val": -5}, {"bucket": "z", "val": 5}], {"z": 10})],
        "group_by(.bucket) | map({key: .[0].bucket, value: ((map(.val) | max) - (map(.val) | min))}) | from_entries",
    )
    # 117
    add(
        "From an array of `{pkg, ver_major, ver_minor}`, return `{pkg: [major, minor]}` for the highest `(ver_major, ver_minor)` version per `pkg`.",
        [
            {"pkg": "a", "ver_major": 1, "ver_minor": 9},
            {"pkg": "a", "ver_major": 2, "ver_minor": 1},
            {"pkg": "a", "ver_major": 2, "ver_minor": 0},
        ],
        {"a": [2, 1]},
        [([], {}), ([{"pkg": "x", "ver_major": 0, "ver_minor": 3}], {"x": [0, 3]})],
        "group_by(.pkg) | map({key: .[0].pkg, value: (map([.ver_major, .ver_minor]) | max)}) | from_entries",
    )
    # 118
    add(
        'From an array of `{app, status}` (`"ok"` or `"fail"`), return `{app: error_rate_pct}` rounded to 1 decimal place.',
        [
            {"app": "a", "status": "ok"},
            {"app": "a", "status": "fail"},
            {"app": "a", "status": "ok"},
            {"app": "b", "status": "ok"},
        ],
        {"a": 33.3, "b": 0},
        [([], {}), ([{"app": "x", "status": "fail"}], {"x": 100})],
        'group_by(.app) | map({key: .[0].app, value: (((([.[] | select(.status == "fail")] | length) * 100 / length) * 10 | round) / 10)}) | from_entries',
    )
    # 119
    add(
        'From an array of `{id, group, ts, priority}`, for each `group` pick the item with `priority == "high"` and largest `ts` if any exists, else the item with largest `ts`. Return sorted by `group`.',
        [
            {"id": 1, "group": "g1", "ts": 10, "priority": "low"},
            {"id": 2, "group": "g1", "ts": 5, "priority": "high"},
            {"id": 3, "group": "g2", "ts": 8, "priority": "low"},
        ],
        [
            {"id": 2, "group": "g1", "ts": 5, "priority": "high"},
            {"id": 3, "group": "g2", "ts": 8, "priority": "low"},
        ],
        [
            ([], []),
            (
                [
                    {"id": 1, "group": "a", "ts": 2, "priority": "high"},
                    {"id": 2, "group": "a", "ts": 9, "priority": "high"},
                ],
                [{"id": 2, "group": "a", "ts": 9, "priority": "high"}],
            ),
        ],
        'group_by(.group) | map((map(select(.priority == "high")) | if length > 0 then max_by(.ts) else null end) // max_by(.ts))',
    )
    # 120
    add(
        "From an array of `{suite, test, passed}`, return sorted `suite` names that have at least one failed test AND at least one passed test (mixed suites).",
        [
            {"suite": "s1", "test": "t1", "passed": True},
            {"suite": "s1", "test": "t2", "passed": False},
            {"suite": "s2", "test": "t1", "passed": True},
            {"suite": "s3", "test": "t1", "passed": False},
        ],
        ["s1"],
        [
            ([], []),
            (
                [
                    {"suite": "b", "test": "1", "passed": True},
                    {"suite": "b", "test": "2", "passed": False},
                ],
                ["b"],
            ),
        ],
        "[group_by(.suite)[] | select(any(.passed) and any(.passed | not)) | .[0].suite] | sort",
    )
    # 121
    add(
        "From an array of `{region, az, capacity}`, return an array of `{region, az_count, total_capacity}` sorted by `total_capacity` desc then `region` asc.",
        [
            {"region": "us", "az": "a", "capacity": 10},
            {"region": "us", "az": "b", "capacity": 20},
            {"region": "eu", "az": "a", "capacity": 30},
        ],
        [
            {"region": "eu", "az_count": 1, "total_capacity": 30},
            {"region": "us", "az_count": 2, "total_capacity": 30},
        ],
        [
            ([], []),
            (
                [
                    {"region": "ap", "az": "a", "capacity": 5},
                    {"region": "ap", "az": "a", "capacity": 5},
                ],
                [{"region": "ap", "az_count": 1, "total_capacity": 10}],
            ),
        ],
        "group_by(.region) | map({region: .[0].region, az_count: (map(.az) | unique | length), total_capacity: (map(.capacity) | add)}) | sort_by([-.total_capacity, .region])",
    )
    # 122
    add(
        "From an array of `{id, name}`, find duplicate `name`s (appearing >= 2 times) and return `{name: [sorted ids]}`.",
        [{"id": 3, "name": "dup"}, {"id": 1, "name": "dup"}, {"id": 2, "name": "uniq"}],
        {"dup": [1, 3]},
        [([], {}), ([{"id": 1, "name": "a"}, {"id": 2, "name": "b"}], {})],
        "group_by(.name) | map(select(length >= 2) | {key: .[0].name, value: (map(.id) | sort)}) | from_entries",
    )
    # 123
    add(
        "From an array of `{user, pts}` sorted arbitrarily, return the rank-1, rank-2, ... dense leaderboard `[{rank, user, pts}]` sorted by `pts` desc then `user` asc (`rank` starts at 1, equal `pts` share the same dense rank).",
        [{"user": "b", "pts": 20}, {"user": "a", "pts": 20}, {"user": "c", "pts": 10}],
        [
            {"rank": 1, "user": "a", "pts": 20},
            {"rank": 1, "user": "b", "pts": 20},
            {"rank": 2, "user": "c", "pts": 10},
        ],
        [([], []), ([{"user": "z", "pts": 5}], [{"rank": 1, "user": "z", "pts": 5}])],
        "sort_by([-.pts, .user]) | reduce .[] as $x ({rank:0, last:null, out:[]}; (if .last == $x.pts then .rank else .rank + 1 end) as $r | .rank = $r | .last = $x.pts | .out += [{rank: $r, user: $x.user, pts: $x.pts}]) | .out",
    )
    # 124
    add(
        "From an array of `{day, temp}`, return `{day, temp}` of the record with the lowest `temp` (tie-break smallest `day`; null if empty).",
        [{"day": "Tue", "temp": 5}, {"day": "Mon", "temp": 5}, {"day": "Wed", "temp": 12}],
        {"day": "Mon", "temp": 5},
        [([], None), ([{"day": "Fri", "temp": -3}], {"day": "Fri", "temp": -3})],
        "if length == 0 then null else sort_by([.temp, .day])[0] end",
    )
    # 125
    add(
        "From an array of `{kind, bytes}`, return the sorted list of `kind`s whose total bytes is strictly greater than 0, mapped as `[{kind, kb}]` where `kb = (bytes / 1024 | floor)`.",
        [
            {"kind": "log", "bytes": 1500},
            {"kind": "log", "bytes": 1000},
            {"kind": "tmp", "bytes": 0},
        ],
        [{"kind": "log", "kb": 2}],
        [([], []), ([{"kind": "a", "bytes": 500}], [{"kind": "a", "kb": 0}])],
        "group_by(.kind) | map({kind: .[0].kind, total: (map(.bytes) | add)} | select(.total > 0) | {kind, kb: (.total / 1024 | floor)})",
    )

    # =========================================================================
    # GROUP E (126-150): to_entries, with_entries, from_entries, object ops
    # =========================================================================
    # 126
    add(
        "Given an object `{k: v}`, convert all keys to uppercase while keeping values unchanged.",
        {"host": "db1", "port": 5432},
        {"HOST": "db1", "PORT": 5432},
        [({}, {}), ({"a_1": True}, {"A_1": True})],
        "with_entries(.key |= ascii_upcase)",
    )
    # 127
    add(
        "Given an object `{k: v}`, keep only entries where `v` is a number and `v > 0`.",
        {"a": 5, "b": 0, "c": -2, "d": "5", "e": 1.5, "f": None},
        {"a": 5, "e": 1.5},
        [({}, {}), ({"x": True, "y": 1}, {"y": 1})],
        'with_entries(select((.value | type) == "number" and .value > 0))',
    )
    # 128
    add(
        "Given `{a: {...}, b: {...}}` two flat objects, return sorted keys present in BOTH `a` and `b` with EQUAL values.",
        {"a": {"x": 1, "y": 2, "z": 3}, "b": {"y": 2, "z": 9, "w": 4}},
        ["y"],
        [({"a": {}, "b": {"x": 1}}, []), ({"a": {"k": None}, "b": {"k": None}}, ["k"])],
        ". as $root | [($root.a | keys[]) as $k | select(($root.b | has($k)) and $root.a[$k] == $root.b[$k]) | $k] | sort",
    )
    # 129
    add(
        "Given `{a: {...}, b: {...}}`, return sorted keys present in `a` OR `b` but NOT both (symmetric key difference).",
        {"a": {"x": 1, "y": 2}, "b": {"y": 9, "z": 3}},
        ["x", "z"],
        [({"a": {}, "b": {}}, []), ({"a": {"k": 1}, "b": {"k": 2}}, [])],
        "((.a | keys) - (.b | keys)) + ((.b | keys) - (.a | keys)) | sort",
    )
    # 130
    add(
        "Given an object `{env: {svc: port}}`, invert it to `{svc: {env: port}}`.",
        {"dev": {"api": 8080, "web": 3000}, "prod": {"api": 443}},
        {"api": {"dev": 8080, "prod": 443}, "web": {"dev": 3000}},
        [({}, {}), ({"a": {}}, {})],
        "reduce to_entries[] as $e ({}; reduce ($e.value | to_entries[]) as $s (.; .[$s.key][$e.key] = $s.value))",
    )
    # 131
    add(
        "Given `{map: {k: v}}`, invert a bijective string-to-string object `{k: v}` into `{v: k}`.",
        {"us": "USD", "eu": "EUR"},
        {"USD": "us", "EUR": "eu"},
        [({}, {}), ({"a": "1"}, {"1": "a"})],
        "to_entries | map({key: .value, value: .key}) | from_entries",
    )
    # 132
    add(
        "Given a flat object `{k: v}`, rename keys using a `{rename: {old: new}, data: {...}}` wrapper (unmapped keys stay as-is).",
        {"rename": {"usr": "user", "pwd": "password"}, "data": {"usr": "ada", "id": 1}},
        {"user": "ada", "id": 1},
        [({"rename": {}, "data": {"a": 1}}, {"a": 1}), ({"rename": {"a": "b"}, "data": {}}, {})],
        ".rename as $r | .data | with_entries(.key = ($r[.key] // .key))",
    )
    # 133
    add(
        "Given an object `{group: [nums]}`, return `{group: avg}` rounded to 2 decimals, dropping groups with an empty list.",
        {"a": [1, 2, 3], "b": [], "c": [1, 2]},
        {"a": 2, "c": 1.5},
        [({}, {}), ({"x": [1, 1, 2]}, {"x": 1.33})],
        "with_entries(select((.value | length) > 0) | .value = (((.value | add / length) * 100 | round) / 100))",
    )
    # 134
    add(
        "Given `{prefix: str, obj: {...}}`, prepend `prefix` to every top-level key of `obj`.",
        {"prefix": "cfg_", "obj": {"host": "a", "port": 80}},
        {"cfg_host": "a", "cfg_port": 80},
        [({"prefix": "p.", "obj": {}}, {})],
        ".prefix as $p | .obj | with_entries(.key = ($p + .key))",
    )
    # 135
    add(
        "Given an object `{host: {cpu: num, mem: num}}`, return sorted `host` names where `cpu > 80` OR `mem > 90`.",
        {"h1": {"cpu": 85, "mem": 50}, "h2": {"cpu": 20, "mem": 95}, "h3": {"cpu": 80, "mem": 90}},
        ["h1", "h2"],
        [({}, []), ({"z": {"cpu": 99, "mem": 1}, "a": {"cpu": 1, "mem": 99}}, ["a", "z"])],
        "[to_entries[] | select(.value.cpu > 80 or .value.mem > 90) | .key] | sort",
    )
    # 136
    add(
        'Given an object of 2 levels `{section: {key: val}}`, flatten to a single-level object `{"section.key": val}`.',
        {"db": {"host": "localhost", "port": 5432}, "cache": {"ttl": 60}},
        {"db.host": "localhost", "db.port": 5432, "cache.ttl": 60},
        [({}, {}), ({"a": {}}, {})],
        r'[to_entries[] | .key as $s | .value | to_entries[] | {key: "\($s).\(.key)", value}] | from_entries',
    )
    # 137
    add(
        'Given a flat object with dotted keys `{"section.key": val}` (exactly one dot per key), unflatten to `{section: {key: val}}`.',
        {"db.host": "localhost", "db.port": 5432, "cache.ttl": 60},
        {"db": {"host": "localhost", "port": 5432}, "cache": {"ttl": 60}},
        [({}, {}), ({"a.b": 1}, {"a": {"b": 1}})],
        'reduce to_entries[] as $e ({}; ($e.key | split(".")) as $p | .[$p[0]][$p[1]] = $e.value)',
    )
    # 138
    add(
        "Given an array of `{k: v}` single-or-multi-key objects, merge them all summing numeric values for matching keys.",
        [{"a": 1, "b": 2}, {"b": 3, "c": 4}, {"a": 5}],
        {"a": 6, "b": 5, "c": 4},
        [([], {}), ([{}], {})],
        "reduce .[] as $obj ({}; reduce ($obj | to_entries[]) as $e (.; .[$e.key] += $e.value))",
    )
    # 139
    add(
        "Given `{base: {...}, patch: {...}}`, merge `patch` into `base` where any key mapped to `null` in `patch` is DELETED from the result (shallow RFC 7396).",
        {"base": {"a": 1, "b": 2, "c": 3}, "patch": {"b": None, "c": 9, "d": 4, "e": None}},
        {"a": 1, "c": 9, "d": 4},
        [({"base": {}, "patch": {"a": None}}, {}), ({"base": {"x": 1}, "patch": {}}, {"x": 1})],
        "reduce (.patch | to_entries[]) as $e (.base; if $e.value == null then del(.[$e.key]) else .[$e.key] = $e.value end)",
    )
    # 140
    add(
        "Given an object `{name: {tags: [str]}}`, return `{tag: [sorted names]}`.",
        {"s1": {"tags": ["web", "prod"]}, "s2": {"tags": ["prod"]}},
        {"prod": ["s1", "s2"], "web": ["s1"]},
        [({}, {}), ({"a": {"tags": []}}, {})],
        "reduce to_entries[] as $e ({}; reduce ($e.value.tags // [])[] as $t (.; .[$t] = ((.[$t] // []) + [$e.key] | unique)))",
    )
    # 141
    add(
        "Given an object `{k: v}`, return an array of `{key, value}` sorted by `value` descending then `key` ascending.",
        {"b": 5, "a": 5, "c": 10},
        [{"key": "c", "value": 10}, {"key": "a", "value": 5}, {"key": "b", "value": 5}],
        [({}, [])],
        "to_entries | sort_by([-.value, .key])",
    )
    # 142
    add(
        "Given `{keys: [str], values: [any]}`, zip them into a JSON object `{keys[i]: values[i]}` (up to the shorter array length).",
        {"keys": ["a", "b", "c"], "values": [1, 2]},
        {"a": 1, "b": 2},
        [({"keys": [], "values": [1]}, {}), ({"keys": ["x"], "values": [None]}, {"x": None})],
        ". as $r | [range(0; ([($r.keys | length), ($r.values | length)] | min)) | {key: $r.keys[.], value: $r.values[.]}] | from_entries",
    )
    # 143
    add(
        "Given an object `{k: [items]}`, return `{k: length}` sorted (as a standard object) dropping keys whose value is NOT an array.",
        {"a": [1, 2], "b": "nope", "c": [], "d": 5},
        {"a": 2, "c": 0},
        [({}, {}), ({"x": [1]}, {"x": 1})],
        'with_entries(select((.value | type) == "array") | .value |= length)',
    )
    # 144
    add(
        "Given `{prev: {k: num}, curr: {k: num}}`, return `{k: curr[k] - prev[k]}` for every key present in EITHER object (missing defaults to `0`), omitting keys where the diff is `0`.",
        {"prev": {"a": 10, "b": 5, "c": 3}, "curr": {"a": 10, "b": 8, "d": 4}},
        {"b": 3, "c": -3, "d": 4},
        [({"prev": {}, "curr": {}}, {}), ({"prev": {"x": 2}, "curr": {"x": 2}}, {})],
        ". as $r | ((($r.prev | keys) + ($r.curr | keys)) | unique) | map({key: ., value: (($r.curr[.] // 0) - ($r.prev[.] // 0))} | select(.value != 0)) | from_entries",
    )
    # 145
    add(
        "Given `{cluster: {rack: [{id, ok}]}}`, return an array of `{cluster, rack, id}` for every item with `ok == false`, sorted by `[cluster, rack, id]`.",
        {
            "c1": {
                "r2": [{"id": "n1", "ok": False}],
                "r1": [{"id": "n2", "ok": True}, {"id": "n0", "ok": False}],
            }
        },
        [{"cluster": "c1", "rack": "r1", "id": "n0"}, {"cluster": "c1", "rack": "r2", "id": "n1"}],
        [({}, []), ({"c": {"r": [{"id": "a", "ok": True}]}}, [])],
        "[to_entries[] | .key as $c | .value | to_entries[] | .key as $r | .value[] | select(.ok == false) | {cluster: $c, rack: $r, id}] | sort_by([.cluster, .rack, .id])",
    )
    # 146
    add(
        "Given an object `{svc: {cpu: num, mem: num, disk: num}}`, return `{metric: total}` summing each metric across all services.",
        {"api": {"cpu": 2, "mem": 4, "disk": 10}, "db": {"cpu": 4, "mem": 16, "disk": 100}},
        {"cpu": 6, "mem": 20, "disk": 110},
        [({}, {})],
        "reduce to_entries[] as $s ({}; reduce ($s.value | to_entries[]) as $m (.; .[$m.key] += $m.value))",
    )
    # 147
    add(
        "Given an object `{k: v}`, split its entries into `{scalars: {...}, nested: {...}}` where `nested` contains object/array values and `scalars` contains everything else.",
        {"a": 1, "b": [2, 3], "c": "hi", "d": {"x": 1}, "e": None},
        {"scalars": {"a": 1, "c": "hi", "e": None}, "nested": {"b": [2, 3], "d": {"x": 1}}},
        [({}, {"scalars": {}, "nested": {}})],
        'reduce to_entries[] as $e ({scalars:{}, nested:{}}; if (($e.value | type) == "object" or ($e.value | type) == "array") then .nested[$e.key] = $e.value else .scalars[$e.key] = $e.value end)',
    )
    # 148
    add(
        "Given an array of column objects `{col: [vals]}` as `{cols: {name: [vals]}}` of equal length, transpose into an array of row objects `[{name: val, ...}]`.",
        {"cols": {"id": [1, 2], "name": ["ada", "bob"]}},
        [{"id": 1, "name": "ada"}, {"id": 2, "name": "bob"}],
        [({"cols": {}}, []), ({"cols": {"a": []}}, [])],
        ".cols as $c | ($c | keys) as $ks | if ($ks | length) == 0 then [] else [range(0; $c[$ks[0]] | length) as $i | reduce $ks[] as $k ({}; .[$k] = $c[$k][$i])] end",
    )
    # 149
    add(
        "Given an array of uniform flat row objects `[{k: v}]`, convert to columnar format `{k: [vals]}` preserving row order (empty object `{}` if empty array).",
        [{"id": 1, "name": "ada"}, {"id": 2, "name": "bob"}],
        {"id": [1, 2], "name": ["ada", "bob"]},
        [([], {})],
        "reduce .[] as $row ({}; reduce ($row | to_entries[]) as $e (.; .[$e.key] += [$e.value]))",
    )
    # 150
    add(
        "Given an object `{k: {enabled: bool, weight: int}}`, compute total weight of enabled entries and return `{k: pct}` for enabled entries only (pct rounded to 1 decimal; `{}` if total is 0).",
        {
            "a": {"enabled": True, "weight": 3},
            "b": {"enabled": False, "weight": 5},
            "c": {"enabled": True, "weight": 1},
        },
        {"a": 75, "c": 25},
        [({}, {}), ({"a": {"enabled": False, "weight": 10}}, {})],
        "([to_entries[] | select(.value.enabled) | .value.weight] | add // 0) as $tot | if $tot == 0 then {} else with_entries(select(.value.enabled) | .value = (((.value.weight * 100 / $tot) * 10 | round) / 10)) end",
    )

    # =========================================================================
    # GROUP F (151-175): sets, membership, partitioning, validation, bucketing
    # =========================================================================
    # 151
    add(
        "Given `{have: [str], want: [str]}`, return `{missing: [sorted], extra: [sorted]}` comparing `have` against `want`.",
        {"have": ["b", "a", "x"], "want": ["a", "c"]},
        {"missing": ["c"], "extra": ["b", "x"]},
        [
            ({"have": [], "want": []}, {"missing": [], "extra": []}),
            ({"have": ["a", "a"], "want": ["a"]}, {"missing": [], "extra": []}),
        ],
        "{missing: ((.want | unique) - (.have | unique)), extra: ((.have | unique) - (.want | unique))}",
    )
    # 152
    add(
        "Given `{groups: [[str]]}` (an array of non-empty string arrays), return sorted unique strings that appear in EVERY group.",
        {"groups": [["a", "b", "c"], ["b", "c", "d"], ["c", "b", "e"]]},
        ["b", "c"],
        [
            ({"groups": []}, []),
            ({"groups": [["x", "y"]]}, ["x", "y"]),
            ({"groups": [["a"], ["b"]]}, []),
        ],
        "if (.groups | length) == 0 then [] else reduce (.groups[1:][]) as $g (.groups[0] | unique; ($g | map({(.): true}) | add // {}) as $s | [.[] | select($s[.])]) end",
    )
    # 153
    add(
        "Given an array of `{id, roles: [str]}` and `{allowed_roles: [str], users: [...]}`, partition users into `{authorized: [sorted ids having >=1 allowed role], denied: [sorted other ids]}`.",
        {
            "allowed_roles": ["admin", "ops"],
            "users": [
                {"id": "u2", "roles": ["viewer"]},
                {"id": "u1", "roles": ["viewer", "ops"]},
                {"id": "u3", "roles": []},
            ],
        },
        {"authorized": ["u1"], "denied": ["u2", "u3"]},
        [
            (
                {"allowed_roles": [], "users": [{"id": "a", "roles": ["admin"]}]},
                {"authorized": [], "denied": ["a"]},
            )
        ],
        "(.allowed_roles | map({(.): true}) | add // {}) as $ok | reduce .users[] as $u ({authorized:[], denied:[]}; if ($u.roles | any($ok[.])) then .authorized += [$u.id] else .denied += [$u.id] end) | .authorized |= sort | .denied |= sort",
    )
    # 154
    add(
        'Given an array of non-negative integers, bucket them into 10-wide bins `"0-9"`, `"10-19"`, etc. as `{bin: count}`.',
        [0, 5, 9, 10, 19, 25],
        {"0-9": 3, "10-19": 2, "20-29": 1},
        [([], {}), ([100], {"100-109": 1})],
        r'reduce .[] as $n ({}; (($n / 10 | floor) * 10) as $lo | "\($lo)-\($lo + 9)" as $k | .[$k] += 1)',
    )
    # 155
    add(
        "Given `{nodes: [str], edges: [[src, dst]]}`, return sorted `nodes` that have ZERO incoming edges and ZERO outgoing edges (isolated nodes).",
        {"nodes": ["a", "b", "c", "d"], "edges": [["a", "b"], ["b", "c"]]},
        ["d"],
        [({"nodes": ["x", "y"], "edges": []}, ["x", "y"]), ({"nodes": [], "edges": []}, [])],
        "([.edges[][] ] | map({(.): true}) | add // {}) as $used | [.nodes[] | select($used[.] | not)] | sort",
    )
    # 156
    add(
        "Given `{valid_states: [str], items: [{id, state}]}`, return `{valid: count, invalid_ids: [sorted ids]}`.",
        {
            "valid_states": ["open", "closed"],
            "items": [
                {"id": "i2", "state": "open"},
                {"id": "i1", "state": "draft"},
                {"id": "i3", "state": "bad"},
            ],
        },
        {"valid": 1, "invalid_ids": ["i1", "i3"]},
        [({"valid_states": ["ok"], "items": []}, {"valid": 0, "invalid_ids": []})],
        "(.valid_states | map({(.): true}) | add // {}) as $v | {valid: ([.items[] | select($v[.state])] | length), invalid_ids: ([.items[] | select($v[.state] | not) | .id] | sort)}",
    )
    # 157
    add(
        "Given an array of `{id, checks: {name: bool}}`, partition into `{all_pass: [sorted ids], partial: [sorted ids with some pass and some fail], all_fail: [sorted ids]}` (assume non-empty checks).",
        [
            {"id": "a", "checks": {"c1": True, "c2": True}},
            {"id": "b", "checks": {"c1": True, "c2": False}},
            {"id": "c", "checks": {"c1": False}},
        ],
        {"all_pass": ["a"], "partial": ["b"], "all_fail": ["c"]},
        [([], {"all_pass": [], "partial": [], "all_fail": []})],
        "reduce .[] as $x ({all_pass:[], partial:[], all_fail:[]}; ($x.checks | [.[]]) as $vs | if ($vs | all) then .all_pass += [$x.id] elif ($vs | any) then .partial += [$x.id] else .all_fail += [$x.id] end) | map_values(sort)",
    )
    # 158
    add(
        "Given `{installed: {pkg: ver}, required: {pkg: ver}}`, return `{ok: [sorted], wrong_ver: [sorted], missing: [sorted]}` for each pkg in `required`.",
        {"installed": {"a": "1.0", "b": "1.0"}, "required": {"a": "1.0", "b": "2.0", "c": "1.0"}},
        {"ok": ["a"], "wrong_ver": ["b"], "missing": ["c"]},
        [({"installed": {}, "required": {}}, {"ok": [], "wrong_ver": [], "missing": []})],
        ".installed as $inst | reduce (.required | to_entries[]) as $r ({ok:[], wrong_ver:[], missing:[]}; if ($inst | has($r.key) | not) then .missing += [$r.key] elif $inst[$r.key] == $r.value then .ok += [$r.key] else .wrong_ver += [$r.key] end) | map_values(sort)",
    )
    # 159
    add(
        "Given an array of `{id, parent_id}` nodes, return sorted `id`s that are LEAF nodes (no other item lists their `id` as its `parent_id`).",
        [
            {"id": 1, "parent_id": None},
            {"id": 2, "parent_id": 1},
            {"id": 3, "parent_id": 1},
            {"id": 4, "parent_id": 2},
        ],
        [3, 4],
        [([], []), ([{"id": 10, "parent_id": None}], [10])],
        "([.[] | .parent_id | select(. != null) | tostring] | map({(.): true}) | add // {}) as $p | [.[] | select($p[.id | tostring] | not) | .id] | sort",
    )
    # 160
    add(
        "Given `{limit: int, items: [{id, tags: [str]}]}`, return sorted `id`s whose `tags` count is strictly greater than `limit`.",
        {
            "limit": 2,
            "items": [
                {"id": "a", "tags": ["x", "y", "z"]},
                {"id": "b", "tags": ["x", "y"]},
                {"id": "c", "tags": []},
            ],
        },
        ["a"],
        [({"limit": 0, "items": [{"id": "x", "tags": ["a"]}]}, ["x"])],
        ".limit as $l | [.items[] | select((.tags | length) > $l) | .id] | sort",
    )
    # 161
    add(
        "Given `{blacklist: [str], whitelist: [str], items: [str]}`, keep items that are in `whitelist` AND NOT in `blacklist`, sorted unique.",
        {"blacklist": ["b"], "whitelist": ["a", "b", "c"], "items": ["c", "b", "d", "a", "a"]},
        ["a", "c"],
        [({"blacklist": [], "whitelist": [], "items": ["a"]}, [])],
        "(.whitelist | map({(.): true}) | add // {}) as $w | (.blacklist | map({(.): true}) | add // {}) as $b | [.items[] | select($w[.] and ($b[.] | not))] | unique",
    )
    # 162
    add(
        "Given an array of `{id, start, end}` intervals, return `true` if ANY two intervals strictly overlap (`a.start < b.end and b.start < a.end`), else `false`.",
        [
            {"id": 1, "start": 1, "end": 5},
            {"id": 2, "start": 5, "end": 8},
            {"id": 3, "start": 4, "end": 6},
        ],
        True,
        [([], False), ([{"id": 1, "start": 1, "end": 3}, {"id": 2, "start": 3, "end": 6}], False)],
        "sort_by([.start, .end]) | [range(0; length - 1) as $i | .[$i].end > .[$i + 1].start] | any",
    )
    # 163
    add(
        "Given an array of `{id, start, end}` intervals, merge all overlapping or touching (`next.start <= cur.end`) intervals and return `[[start, end], ...]` sorted by start.",
        [
            {"id": 1, "start": 5, "end": 8},
            {"id": 2, "start": 1, "end": 3},
            {"id": 3, "start": 3, "end": 6},
        ],
        [[1, 8]],
        [
            ([], []),
            ([{"id": 1, "start": 1, "end": 2}, {"id": 2, "start": 4, "end": 5}], [[1, 2], [4, 5]]),
        ],
        "sort_by([.start, .end]) | reduce .[] as $iv ([]; if length > 0 and $iv.start <= .[-1][1] then .[-1][1] = ([.[-1][1], $iv.end] | max) else . + [[$iv.start, $iv.end]] end)",
    )
    # 164
    add(
        "Given `{k: int, nums: [int]}`, split `nums` into consecutive chunks of size `k` (last chunk may be shorter).",
        {"k": 2, "nums": [1, 2, 3, 4, 5]},
        [[1, 2], [3, 4], [5]],
        [({"k": 3, "nums": []}, []), ({"k": 5, "nums": [1, 2]}, [[1, 2]])],
        ".k as $k | .nums as $a | [range(0; $a | length; $k) | $a[.: . + $k]]",
    )
    # 165
    add(
        "Given `{nums: [int], window: int}`, compute sliding window sums of length `window` (empty array if `len(nums) < window`).",
        {"nums": [1, 2, 3, 4, 5], "window": 3},
        [6, 9, 12],
        [({"nums": [1, 2], "window": 3}, []), ({"nums": [4, 5], "window": 1}, [4, 5])],
        ".window as $w | .nums as $a | if ($a | length) < $w then [] else [range(0; ($a | length) - $w + 1) | ($a[.: . + $w] | add)] end",
    )
    # 166
    add(
        "Given an array of `{id, tags: [str]}`, return sorted `id`s that share NO tags with ANY other item (all their tags are unique to them; items with empty tags are included).",
        [
            {"id": "a", "tags": ["x", "y"]},
            {"id": "b", "tags": ["y", "z"]},
            {"id": "c", "tags": ["w"]},
            {"id": "d", "tags": []},
        ],
        ["c", "d"],
        [([], []), ([{"id": "x", "tags": ["t", "t"]}], ["x"])],
        "(reduce .[] as $it ({}; reduce ($it.tags | unique)[] as $t (.; .[$t] += 1))) as $cnt | [.[] | select((.tags | all($cnt[.] == 1))) | .id] | sort",
    )
    # 167
    add(
        "Given `{targets: [str], rules: [{allow: [str], deny: [str]}]}`, return sorted `targets` that are allowed by AT LEAST ONE rule AND denied by ZERO rules.",
        {
            "targets": ["a", "b", "c", "d"],
            "rules": [{"allow": ["a", "b"], "deny": ["b"]}, {"allow": ["c"], "deny": []}],
        },
        ["a", "c"],
        [({"targets": ["x"], "rules": []}, [])],
        "([.rules[].allow[]] | map({(.): true}) | add // {}) as $al | ([.rules[].deny[]] | map({(.): true}) | add // {}) as $dn | [.targets[] | select($al[.] and ($dn[.] | not))] | sort",
    )
    # 168
    add(
        "Given an array of integers, partition into `{even: [sorted evens], odd: [sorted odds]}` (keeping duplicates).",
        [5, 2, 4, 1, 2, 3],
        {"even": [2, 2, 4], "odd": [1, 3, 5]},
        [([], {"even": [], "odd": []}), ([-3, -2, 0], {"even": [-2, 0], "odd": [-3]})],
        "{even: ([.[] | select(. % 2 == 0)] | sort), odd: ([.[] | select(. % 2 != 0)] | sort)}",
    )
    # 169
    add(
        "Given `{members: [{id, skills: [str]}], needed: [str]}`, return `true` if the UNION of all members' skills covers EVERY skill in `needed`, else `false`.",
        {
            "members": [{"id": 1, "skills": ["rust", "sql"]}, {"id": 2, "skills": ["jq"]}],
            "needed": ["rust", "jq"],
        },
        True,
        [({"members": [], "needed": ["a"]}, False), ({"members": [], "needed": []}, True)],
        "([.members[].skills[]] | map({(.): true}) | add // {}) as $have | .needed | all($have[.])",
    )
    # 170
    add(
        "Given `{votes: [str]}`, return the winning candidate (most votes; tie-break lexicographically smallest; null if empty).",
        {"votes": ["bob", "ada", "bob", "ada", "c"]},
        "ada",
        [({"votes": []}, None), ({"votes": ["z", "z", "a"]}, "z")],
        "if (.votes | length) == 0 then null else (.votes | reduce .[] as $v ({}; .[$v] += 1) | to_entries | sort_by([-.value, .key])[0].key) end",
    )
    # 171
    add(
        'Given an array of `{id, status}` events, return the index (0-based) of the FIRST event with `status == "error"` (or `-1` if none).',
        [{"id": 1, "status": "ok"}, {"id": 2, "status": "error"}, {"id": 3, "status": "error"}],
        1,
        [([], -1), ([{"id": 1, "status": "ok"}], -1)],
        '[to_entries[] | select(.value.status == "error") | .key][0] // -1',
    )
    # 172
    add(
        "Given an array of `{id, cpu, mem}`, filter to items where `cpu` is strictly above the median `cpu` OR `mem` is strictly above 80, returning sorted `id`s.",
        [
            {"id": "a", "cpu": 10, "mem": 50},
            {"id": "b", "cpu": 30, "mem": 40},
            {"id": "c", "cpu": 50, "mem": 20},
            {"id": "d", "cpu": 5, "mem": 90},
        ],
        ["b", "c", "d"],
        [([], []), ([{"id": "x", "cpu": 10, "mem": 10}], [])],
        "if length == 0 then [] else (map(.cpu) | sort | length as $n | if $n % 2 == 1 then .[$n / 2 | floor] else (.[$n/2 - 1] + .[$n/2]) / 2 end) as $med | [.[] | select(.cpu > $med or .mem > 80) | .id] | sort end",
    )
    # 173
    add(
        "Given `{a: [int], b: [int]}`, return `true` if `a` and `b` have the EXACT same multiset of integers (same elements and counts, ignoring order).",
        {"a": [1, 2, 2, 3], "b": [3, 2, 1, 2]},
        True,
        [({"a": [1, 2], "b": [1, 2, 2]}, False), ({"a": [], "b": []}, True)],
        "(.a | sort) == (.b | sort)",
    )
    # 174
    add(
        "Given an array of `{name, depends_on: [str]}`, return sorted `name`s that list at least one dependency NOT present among the array's own `name`s (dangling dependency).",
        [{"name": "app", "depends_on": ["db", "cache"]}, {"name": "db", "depends_on": []}],
        ["app"],
        [([], []), ([{"name": "a", "depends_on": ["b"]}, {"name": "b", "depends_on": ["a"]}], [])],
        "(map({(.name): true}) | add // {}) as $known | [.[] | select(.depends_on | any($known[.] | not)) | .name] | sort",
    )
    # 175
    add(
        'Given an array of `{id, score}` objects, assign letter grades (`>=90` `"A"`, `>=80` `"B"`, `>=70` `"C"`, else `"F"`) and return `{grade: count}` for grades that appear.',
        [
            {"id": 1, "score": 95},
            {"id": 2, "score": 82},
            {"id": 3, "score": 90},
            {"id": 4, "score": 50},
        ],
        {"A": 2, "B": 1, "F": 1},
        [([], {}), ([{"id": 1, "score": 70}], {"C": 1})],
        'reduce .[] as $x ({}; (if $x.score >= 90 then "A" elif $x.score >= 80 then "B" elif $x.score >= 70 then "C" else "F" end) as $g | .[$g] += 1)',
    )

    # =========================================================================
    # GROUP G (176-200): recursive trees, paths, matrices, string/log parsing
    # =========================================================================
    # 176
    add(
        "Given a nested tree `{name, children: [...]}` (`children` may be empty or missing), return the total number of nodes in the tree.",
        {
            "name": "root",
            "children": [
                {"name": "a", "children": [{"name": "a1"}]},
                {"name": "b", "children": []},
            ],
        },
        4,
        [({"name": "solo"}, 1), ({"name": "r", "children": [{"name": "c1"}, {"name": "c2"}]}, 3)],
        "def cnt: 1 + ([(.children // [])[] | cnt] | add // 0); cnt",
    )
    # 177
    add(
        "Given a nested tree `{name, children: [...]}` (`children` may be empty or missing), return its maximum depth (a single node has depth `1`).",
        {"name": "root", "children": [{"name": "a", "children": [{"name": "a1"}]}, {"name": "b"}]},
        3,
        [({"name": "solo"}, 1), ({"name": "r", "children": []}, 1)],
        "def depth: 1 + ([(.children // [])[] | depth] | max // 0); depth",
    )
    # 178
    add(
        "Given a nested tree `{name, size: int, children: [...]}`, return `{name: subtree_total_size}` for every node in the tree (assume unique node names).",
        {
            "name": "root",
            "size": 1,
            "children": [
                {"name": "a", "size": 2, "children": [{"name": "a1", "size": 5}]},
                {"name": "b", "size": 3},
            ],
        },
        {"root": 11, "a": 7, "a1": 5, "b": 3},
        [({"name": "solo", "size": 4}, {"solo": 4})],
        "def total: .size + ([(.children // [])[] | total] | add // 0); def nodes: ., ((.children // [])[] | nodes); [nodes | {key: .name, value: total}] | from_entries",
    )
    # 179
    add(
        'Given a nested tree `{name, children: [...]}` (`children` may be empty or missing), return sorted full `/`-joined paths to every LEAF node (e.g. `"root/a/a1"`).',
        {"name": "root", "children": [{"name": "b"}, {"name": "a", "children": [{"name": "x"}]}]},
        ["root/a/x", "root/b"],
        [({"name": "only"}, ["only"])],
        r'def paths($p): (if $p == "" then .name else "\($p)/\(.name)" end) as $cur | if ((.children // []) | length) == 0 then $cur else (.children[] | paths($cur)) end; [paths("")] | sort',
    )
    # 180
    add(
        "Given an arbitrarily nested JSON value, return the sum of ALL numeric values anywhere inside it (0 if none).",
        {"a": 1, "b": [2, {"c": 3, "d": "4"}], "e": True},
        6,
        [({}, 0), ([10, -3, [2.5, None]], 9.5)],
        "[.. | numbers] | add // 0",
    )
    # 181
    add(
        "Given an arbitrarily nested JSON structure, recursively remove EVERY key whose value is `null` from all objects (leave arrays unchanged).",
        {"a": 1, "b": None, "c": {"d": None, "e": 2}, "f": [None, {"g": None, "h": 3}]},
        {"a": 1, "c": {"e": 2}, "f": [None, {"h": 3}]},
        [({}, {}), ({"x": None}, {})],
        'walk(if type == "object" then with_entries(select(.value != null)) else . end)',
    )
    # 182
    add(
        "Given an arbitrarily nested JSON value, return sorted unique key names that appear inside ANY object at any depth.",
        {"z": 1, "a": {"b": [{"c": 2}, {"a": 3}]}},
        ["a", "b", "c", "z"],
        [([], []), ({"k": {}}, ["k"])],
        "[.. | objects | keys[]] | unique",
    )
    # 183
    add(
        "Given an array of slash-separated file paths, return `{ext: count}` for files that have a dot-extension after the last `/` (lowercase extension, ignore files without an extension).",
        ["src/main.RS", "README", "a.b/file.json", "a.b/noext", "test.rs"],
        {"json": 1, "rs": 2},
        [([], {}), (["foo/bar"], {})],
        'reduce .[] as $p ({}; ($p | split("/") | .[-1]) as $b | if ($b | contains(".")) then ($b | split(".") | .[-1] | ascii_downcase) as $e | if $e != "" then .[$e] += 1 else . end else . end)',
    )
    # 184
    add(
        'Given an array of semver strings `"MAJOR.MINOR.PATCH"`, return them sorted in ascending semantic version order.',
        ["1.10.0", "1.2.3", "0.9.1", "1.2.10"],
        ["0.9.1", "1.2.3", "1.2.10", "1.10.0"],
        [([], []), (["2.0.0", "10.0.0", "1.0.0"], ["1.0.0", "2.0.0", "10.0.0"])],
        'sort_by(split(".") | map(tonumber))',
    )
    # 185
    add(
        'Given an array of log lines `"LEVEL:SERVICE:MESSAGE"` (message may contain `:`), return `{service: count}` for lines where `LEVEL == "ERROR"`.',
        ["ERROR:auth:bad:token", "INFO:api:ok", "ERROR:auth:expired", "ERROR:db:timeout"],
        {"auth": 2, "db": 1},
        [([], {}), (["WARN:x:y"], {})],
        'reduce .[] as $l ({}; ($l | split(":")) as $p | if $p[0] == "ERROR" then .[$p[1]] += 1 else . end)',
    )
    # 186
    add(
        'Given a URL query string `"a=1&b=2"` (values may contain `=`), parse into `{key: [values in order]}`.',
        "tag=rust&page=1&tag=nix",
        {"tag": ["rust", "nix"], "page": ["1"]},
        [("", {}), ("k=v", {"k": ["v"]})],
        'if . == "" then {} else reduce (split("&")[]) as $p ({}; ($p | split("=")) as $kv | .[$kv[0]] += [($kv[1:] | join("="))]) end',
    )
    # 187
    add(
        "Given a CSV string with a header line and comma-separated rows (no quoted commas), return an array of objects mapping header names to cell strings.",
        "id,name\n1,ada\n2,bob",
        [{"id": "1", "name": "ada"}, {"id": "2", "name": "bob"}],
        [("a,b", []), ("k\nv1\nv2", [{"k": "v1"}, {"k": "v2"}])],
        'split("\n") | map(select(length > 0)) | if length <= 1 then [] else (.[0] | split(",")) as $h | [.[1:][] | split(",") as $r | reduce range(0; $h | length) as $i ({}; .[$h[$i]] = $r[$i])] end',
    )
    # 188
    add(
        "Given a rectangular 2D matrix `[[int]]`, return its transpose `[[int]]` (return `[]` if empty).",
        [[1, 2, 3], [4, 5, 6]],
        [[1, 4], [2, 5], [3, 6]],
        [([], []), ([[7]], [[7]])],
        "if length == 0 then [] else transpose end",
    )
    # 189
    add(
        "Given a rectangular 2D matrix `[[int]]`, return the sum of each column as `[int]` (return `[]` if empty).",
        [[1, 2, 3], [4, 5, 6]],
        [5, 7, 9],
        [([], []), ([[2, -1]], [2, -1])],
        "if length == 0 then [] else transpose | map(add) end",
    )
    # 190
    add(
        "Given a string of space-separated words (with arbitrary extra whitespace and mixed case), return a sorted list of unique lowercase words.",
        "  Hello   world  hello  JQ ",
        ["hello", "jq", "world"],
        [("", []), ("   ", [])],
        '[ascii_downcase | split(" ")[] | select(length > 0)] | unique',
    )
    # 191
    add(
        "Given an array of strings, return the array of `{line, nums}` where `nums` is the list of all non-negative integer tokens found in `line` (as numbers), dropping lines with no integers.",
        ["cpu 42 mem 88", "no digits here", "err500 at 12"],
        [{"line": "cpu 42 mem 88", "nums": [42, 88]}, {"line": "err500 at 12", "nums": [500, 12]}],
        [([], []), (["abc"], [])],
        '[.[] | {line: ., nums: ([scan("[0-9]+") | tonumber])} | select((.nums | length) > 0)]',
    )
    # 192
    add(
        'Given an array of ISO dates `"YYYY-MM-DD"`, group them by `"YYYY-MM"` into `{ym: count}`.',
        ["2026-01-05", "2026-01-19", "2026-02-01"],
        {"2026-01": 2, "2026-02": 1},
        [([], {}), (["2025-12-31"], {"2025-12": 1})],
        "reduce .[] as $d ({}; .[$d[0:7]] += 1)",
    )
    # 193
    add(
        'Given an object tree `{k: v}` of arbitrary depth containing only objects and leaf scalars, flatten it to `{"a.b.c": leaf_val}`.',
        {"a": {"b": 1, "c": {"d": 2}}, "e": 3},
        {"a.b": 1, "a.c.d": 2, "e": 3},
        [({}, {}), ({"x": {"y": None}}, {"x.y": None})],
        '[paths(type != "object" and type != "array") as $p | {key: ($p | map(tostring) | join(".")), value: getpath($p)}] | from_entries',
    )
    # 194
    add(
        'Given an array of `{host, port}` strings formatted as `"host:port"`, return `{host: [sorted unique int ports]}`.',
        ["db:5432", "web:443", "web:80", "web:443"],
        {"db": [5432], "web": [80, 443]},
        [([], {}), (["a:1"], {"a": [1]})],
        'reduce .[] as $s ({}; ($s | split(":")) as $p | .[$p[0]] = ((.[$p[0]] // []) + [$p[1] | tonumber] | unique))',
    )
    # 195
    add(
        'Given an array of `{id, text}`, redact any substring matching `[0-9]{4}` inside `text` by replacing it with `"XXXX"`.',
        [{"id": 1, "text": "card 1234 and 5678"}, {"id": 2, "text": "pin 123"}],
        [{"id": 1, "text": "card XXXX and XXXX"}, {"id": 2, "text": "pin 123"}],
        [([], [])],
        '[.[] | .text |= gsub("[0-9]{4}"; "XXXX")]',
    )
    # 196
    add(
        'Given an array of `{svc, version}` where `version` is `"vMAJOR.MINOR"`, return sorted `svc` names with `MAJOR >= 2`.',
        [
            {"svc": "b", "version": "v2.0"},
            {"svc": "a", "version": "v1.9"},
            {"svc": "c", "version": "v10.1"},
        ],
        ["b", "c"],
        [([], []), ([{"svc": "x", "version": "v0.1"}], [])],
        '[.[] | select((.version | ltrimstr("v") | split(".")[0] | tonumber) >= 2) | .svc] | sort',
    )
    # 197
    add(
        "Given a nested tree `{name, children}` (`children` may be empty or missing), return sorted unique `name`s of ALL internal (non-leaf) nodes where `children` is a non-empty array.",
        {
            "name": "root",
            "children": [
                {"name": "a", "children": [{"name": "leaf1"}]},
                {"name": "b", "children": []},
            ],
        },
        ["a", "root"],
        [({"name": "solo"}, []), ({"name": "r", "children": [{"name": "x"}]}, ["r"])],
        "[def walk_n: (if ((.children // []) | length) > 0 then .name else empty end), ((.children // [])[] | walk_n); walk_n] | unique",
    )
    # 198
    add(
        'Given an array of URLs `"https://host/path..."`, return `{host: count}` (strip protocol and everything from first `/` onward).',
        ["https://a.com/x/y", "http://b.org/z", "https://a.com/"],
        {"a.com": 2, "b.org": 1},
        [([], {}), (["https://c.io"], {"c.io": 1})],
        'reduce .[] as $u ({}; ($u | split("://")[1] | split("/")[0]) as $h | .[$h] += 1)',
    )
    # 199
    add(
        "Given `{nodes: {id: {val, next}}}`, starting from `.start` follow `.next` pointers until `null` and return the array of `val`s visited.",
        {
            "start": "n1",
            "nodes": {
                "n1": {"val": 10, "next": "n3"},
                "n2": {"val": 99, "next": None},
                "n3": {"val": 20, "next": None},
            },
        },
        [10, 20],
        [
            ({"start": None, "nodes": {}}, []),
            ({"start": "a", "nodes": {"a": {"val": 1, "next": None}}}, [1]),
        ],
        ".nodes as $n | def follow($id): if $id == null then [] else [$n[$id].val] + follow($n[$id].next) end; follow(.start)",
    )
    # 200
    add(
        'Given an array of `snake_case` identifier strings, convert each to `camelCase` (e.g. `"max_retry_count"` -> `"maxRetryCount"`).',
        ["max_retry_count", "host", "a_b_c"],
        ["maxRetryCount", "host", "aBC"],
        [([], []), (["http_status"], ["httpStatus"])],
        '[.[] | split("_") | .[0] + ([.[1:][] | (.[0:1] | ascii_upcase) + .[1:]] | join(""))]',
    )

    _require(len(tasks) == 150, f"expected 150 new train jq tasks, got {len(tasks)}")
    return tasks


def _build_new_eval_jq() -> list[dict[str, Any]]:
    """Build eval-jq-16 through eval-jq-50 (35 unseen compositional jq tasks)."""
    tasks: list[dict[str, Any]] = []
    idx = 15

    def add(spec: str, pub_in: Any, pub_out: Any, hidden: list[tuple[Any, Any]], ref: str) -> None:
        nonlocal idx
        idx += 1
        tasks.append(_make_jq(f"eval-jq-{idx:02d}", "eval", spec, pub_in, pub_out, hidden, ref))

    # 16: stateful inventory balance + low-stock alert
    add(
        "Given `{min_stock: int, ops: [{sku, qty}]}`, sum `qty` per `sku` and return sorted `sku`s whose final stock is strictly below `min_stock`.",
        {
            "min_stock": 5,
            "ops": [
                {"sku": "a", "qty": 10},
                {"sku": "a", "qty": -6},
                {"sku": "b", "qty": 5},
                {"sku": "c", "qty": 2},
            ],
        },
        ["a", "c"],
        [
            ({"min_stock": 1, "ops": []}, []),
            ({"min_stock": 0, "ops": [{"sku": "x", "qty": -1}, {"sku": "y", "qty": 0}]}, ["x"]),
        ],
        ".min_stock as $m | (reduce .ops[] as $o ({}; .[$o.sku] += $o.qty)) | [to_entries[] | select(.value < $m) | .key] | sort",
    )
    # 17: multi-level budget rollup with default fallback
    add(
        "Given `{caps: {cat: num}, expenses: [{cat, amt}]}`, return `{cat: remaining}` where `remaining = (caps[cat] // 0) - summed_amt` for EVERY category in `caps`.",
        {
            "caps": {"travel": 500, "cloud": 1000},
            "expenses": [
                {"cat": "travel", "amt": 120},
                {"cat": "travel", "amt": 80},
                {"cat": "food", "amt": 50},
            ],
        },
        {"travel": 300, "cloud": 1000},
        [
            ({"caps": {}, "expenses": [{"cat": "a", "amt": 10}]}, {}),
            ({"caps": {"a": 10}, "expenses": [{"cat": "a", "amt": 15}]}, {"a": -5}),
        ],
        "(reduce .expenses[] as $e ({}; .[$e.cat] += $e.amt)) as $s | .caps | with_entries(.value = .value - ($s[.key] // 0))",
    )
    # 18: longest consecutive failure window with timestamp/id extraction
    add(
        "Given an array of `{seq, ok}` sorted by `seq`, return the length of the longest consecutive run where `ok == false`.",
        [
            {"seq": 1, "ok": True},
            {"seq": 2, "ok": False},
            {"seq": 3, "ok": False},
            {"seq": 4, "ok": True},
            {"seq": 5, "ok": False},
        ],
        2,
        [
            ([], 0),
            ([{"seq": 1, "ok": True}], 0),
            ([{"seq": 1, "ok": False}, {"seq": 2, "ok": False}, {"seq": 3, "ok": False}], 3),
        ],
        "reduce .[] as $e ({cur:0, best:0}; if $e.ok == false then .cur += 1 | .best = ([.best, .cur] | max) else .cur = 0 end) | .best",
    )
    # 19: join tickets with SLA table and detect breaches
    add(
        "Given `{sla_hours: {sev: num}, tickets: [{id, sev, hours}]}`, return sorted `id`s of tickets where `hours > sla_hours[sev]` (ignore tickets whose `sev` is not in `sla_hours`).",
        {
            "sla_hours": {"p1": 4, "p2": 24},
            "tickets": [
                {"id": "t2", "sev": "p1", "hours": 5},
                {"id": "t1", "sev": "p2", "hours": 24},
                {"id": "t3", "sev": "p3", "hours": 99},
            ],
        },
        ["t2"],
        [
            ({"sla_hours": {"p1": 2}, "tickets": []}, []),
            (
                {
                    "sla_hours": {"p1": 1, "p2": 2},
                    "tickets": [
                        {"id": "b", "sev": "p2", "hours": 3},
                        {"id": "a", "sev": "p1", "hours": 2},
                    ],
                },
                ["a", "b"],
            ),
        ],
        ".sla_hours as $s | [.tickets[] | select($s[.sev] != null and .hours > $s[.sev]) | .id] | sort",
    )
    # 20: nested object filter + count
    add(
        "Given `{org: {team: {repo: stars}}}`, return `{org: total_stars}` summing stars across all teams and repos in each org.",
        {"acme": {"be": {"api": 10, "auth": 5}, "fe": {"web": 7}}, "beta": {"core": {}}},
        {"acme": 22, "beta": 0},
        [({}, {}), ({"x": {}}, {"x": 0})],
        "with_entries(.value = ([.value[]?[]?] | add // 0))",
    )
    # 21: deduplicate events keeping latest per (svc, kind) pair
    add(
        "Given an array of `{svc, kind, ts, msg}`, keep only the latest record (largest `ts`) per `(svc, kind)` pair, sorted by `[svc, kind]`.",
        [
            {"svc": "api", "kind": "err", "ts": 1, "msg": "old"},
            {"svc": "api", "kind": "err", "ts": 5, "msg": "new"},
            {"svc": "api", "kind": "ok", "ts": 2, "msg": "hi"},
        ],
        [
            {"svc": "api", "kind": "err", "ts": 5, "msg": "new"},
            {"svc": "api", "kind": "ok", "ts": 2, "msg": "hi"},
        ],
        [
            ([], []),
            (
                [
                    {"svc": "b", "kind": "x", "ts": 1, "msg": "m"},
                    {"svc": "a", "kind": "x", "ts": 1, "msg": "n"},
                ],
                [
                    {"svc": "a", "kind": "x", "ts": 1, "msg": "n"},
                    {"svc": "b", "kind": "x", "ts": 1, "msg": "m"},
                ],
            ),
        ],
        "group_by([.svc, .kind]) | map(max_by(.ts))",
    )
    # 22: compute p90 (nearest-rank) per endpoint
    add(
        "Given an array of `{endpoint, ms}`, return `{endpoint: p90}` using nearest-rank `idx = ((0.9 * n) | ceil) - 1` on sorted `ms`.",
        [
            {"endpoint": "/a", "ms": 10},
            {"endpoint": "/a", "ms": 50},
            {"endpoint": "/a", "ms": 20},
            {"endpoint": "/a", "ms": 40},
            {"endpoint": "/a", "ms": 30},
        ],
        {"/a": 50},
        [
            ([], {}),
            ([{"endpoint": "/x", "ms": 7}], {"/x": 7}),
            (
                [
                    {"endpoint": "/y", "ms": 1},
                    {"endpoint": "/y", "ms": 2},
                    {"endpoint": "/y", "ms": 3},
                    {"endpoint": "/y", "ms": 4},
                    {"endpoint": "/y", "ms": 5},
                    {"endpoint": "/y", "ms": 6},
                    {"endpoint": "/y", "ms": 7},
                    {"endpoint": "/y", "ms": 8},
                    {"endpoint": "/y", "ms": 9},
                    {"endpoint": "/y", "ms": 100},
                ],
                {"/y": 9},
            ),
        ],
        "group_by(.endpoint) | map({key: .[0].endpoint, value: (map(.ms) | sort | .[((length * 0.9 | ceil) - 1)])}) | from_entries",
    )
    # 23: config override cascade (global -> region -> host)
    add(
        "Given `{global: {...}, region: {...}, host: {...}}`, merge `global`, then `region`, then `host`, skipping `null` overrides at each layer.",
        {
            "global": {"a": 1, "b": 2, "c": 3},
            "region": {"b": 20, "c": None},
            "host": {"a": None, "d": 4},
        },
        {"a": 1, "b": 20, "c": 3, "d": 4},
        [
            ({"global": {}, "region": {"x": None}, "host": {"x": 5}}, {"x": 5}),
            ({"global": {"k": False}, "region": {"k": None}, "host": {}}, {"k": False}),
        ],
        "(.global // {}) + ((.region // {}) | with_entries(select(.value != null))) + ((.host // {}) | with_entries(select(.value != null)))",
    )
    # 24: tree maximum leaf-to-root path sum
    add(
        "Given a nested tree `{val: int, children: [...]}` (`children` may be empty or missing), return the maximum sum of `val` along any path from root to a leaf.",
        {
            "val": 5,
            "children": [
                {"val": 2, "children": [{"val": 10}]},
                {"val": 8, "children": [{"val": 1}]},
            ],
        },
        17,
        [({"val": 4}, 4), ({"val": -1, "children": [{"val": -5}, {"val": -2}]}, -3)],
        "def msum: .val + (if ((.children // []) | length) == 0 then 0 else ([.children[] | msum] | max) end); msum",
    )
    # 25: multi-tenant billing with per-unit tier pricing
    add(
        "Given `{unit_price: {svc: num}, records: [{tenant, svc, units}]}`, return `{tenant: total_cost}` rounded to 2 decimals (unknown `svc` costs 0).",
        {
            "unit_price": {"cpu": 0.05, "gpu": 1.25},
            "records": [
                {"tenant": "t1", "svc": "cpu", "units": 10},
                {"tenant": "t1", "svc": "gpu", "units": 2},
                {"tenant": "t2", "svc": "disk", "units": 5},
            ],
        },
        {"t1": 3, "t2": 0},
        [
            ({"unit_price": {}, "records": []}, {}),
            (
                {"unit_price": {"a": 0.333}, "records": [{"tenant": "x", "svc": "a", "units": 1}]},
                {"x": 0.33},
            ),
        ],
        ".unit_price as $p | reduce .records[] as $r ({}; .[$r.tenant] += ($r.units * ($p[$r.svc] // 0))) | with_entries(.value = ((.value * 100 | round) / 100))",
    )
    # 26: active feature flags per user (global enabled OR user explicitly opted in, minus opt-outs)
    add(
        "Given `{flags: [{name, default, allow: [uid], deny: [uid]}], user: str}`, return sorted flag `name`s enabled for `user` (`deny` overrides `allow` which overrides `default`).",
        {
            "user": "u1",
            "flags": [
                {"name": "f1", "default": True, "allow": [], "deny": ["u1"]},
                {"name": "f2", "default": False, "allow": ["u1"], "deny": []},
                {"name": "f3", "default": True, "allow": [], "deny": []},
            ],
        },
        ["f2", "f3"],
        [
            ({"user": "u9", "flags": []}, []),
            (
                {
                    "user": "u1",
                    "flags": [{"name": "x", "default": False, "allow": ["u1"], "deny": ["u1"]}],
                },
                [],
            ),
        ],
        ".user as $u | [.flags[] | select(((.deny | index($u)) == null) and (((.allow | index($u)) != null) or .default)) | .name] | sort",
    )
    # 27: detect missing sequential IDs in 1..max
    add(
        "Given an array of positive integers (possibly unsorted with duplicates), return sorted missing integers in `1..max` (empty array if input is empty).",
        [4, 1, 4, 2],
        [3],
        [([], []), ([1, 2, 3], []), ([3], [1, 2])],
        "if length == 0 then [] else ([range(1; (max + 1))]) - unique end",
    )
    # 28: pivot `{date, status}` into `{date: {ok: n, err: n}}`
    add(
        'Given an array of `{date, status}` where status is `"ok"` or `"err"`, return `{date: {ok: count, err: count}}` (always include both keys, 0 if absent).',
        [
            {"date": "2026-01-01", "status": "ok"},
            {"date": "2026-01-01", "status": "err"},
            {"date": "2026-01-02", "status": "ok"},
        ],
        {"2026-01-01": {"ok": 1, "err": 1}, "2026-01-02": {"ok": 1, "err": 0}},
        [
            ([], {}),
            ([{"date": "2026-03-01", "status": "err"}], {"2026-03-01": {"ok": 0, "err": 1}}),
        ],
        'group_by(.date) | map({key: .[0].date, value: {ok: ([.[] | select(.status == "ok")] | length), err: ([.[] | select(.status == "err")] | length)}}) | from_entries',
    )
    # 29: parse key-value log lines into structured summary
    add(
        'Given an array of log strings `"svc=X code=Y ms=Z"` (space-separated `k=v` pairs in any order), return `{svc: avg_ms}` rounded to 1 decimal ONLY for entries with `code == 200`.',
        [
            "svc=api code=200 ms=10",
            "ms=30 svc=api code=200",
            "svc=api code=500 ms=999",
            "code=200 svc=db ms=5",
        ],
        {"api": 20, "db": 5},
        [([], {}), (["svc=x code=404 ms=12"], {})],
        '[.[] | (reduce (split(" ")[]) as $p ({}; ($p | split("=")) as $kv | .[$kv[0]] = $kv[1])) | select(.code == "200") | {svc, ms: (.ms | tonumber)}] | group_by(.svc) | map({key: .[0].svc, value: (((map(.ms) | add / length) * 10 | round) / 10)}) | from_entries',
    )
    # 30: top-K most frequent tags across records
    add(
        "Given `{k: int, records: [{id, tags: [str]}]}`, return the top `k` most frequent tags (count desc, tag name asc).",
        {
            "k": 2,
            "records": [
                {"id": 1, "tags": ["b", "a"]},
                {"id": 2, "tags": ["c", "b"]},
                {"id": 3, "tags": ["a"]},
            ],
        },
        ["a", "b"],
        [
            ({"k": 3, "records": []}, []),
            ({"k": 1, "records": [{"id": 1, "tags": ["z", "z", "a"]}]}, ["z"]),
        ],
        ".k as $k | (reduce (.records[].tags[]) as $t ({}; .[$t] += 1)) | to_entries | sort_by([-.value, .key])[:$k] | map(.key)",
    )
    # 31: deep count of string leaves matching a prefix
    add(
        "Given `{prefix: str, data: any}`, count how many string values anywhere inside `data` (at any depth, values only — not object keys) start with `prefix`.",
        {"prefix": "err_", "data": {"a": "err_1", "b": ["ok", {"c": "err_2", "err_key": "ok"}]}},
        2,
        [({"prefix": "x", "data": {}}, 0), ({"prefix": "", "data": ["a", "b", 3]}, 2)],
        ".prefix as $p | [.data | .. | strings | select(startswith($p))] | length",
    )
    # 32: normalize & deduplicate contact lists by lowercase email
    add(
        "Given an array of `{name, email}`, deduplicate by lowercase `email` keeping the FIRST occurrence (with `email` lowercased), preserving original order.",
        [
            {"name": "Ada", "email": "Ada@Ex.com"},
            {"name": "Bob", "email": "bob@ex.com"},
            {"name": "Ada2", "email": "ada@ex.com"},
        ],
        [{"name": "Ada", "email": "ada@ex.com"}, {"name": "Bob", "email": "bob@ex.com"}],
        [([], [])],
        "reduce .[] as $c ({seen:{}, out:[]}; ($c.email | ascii_downcase) as $e | if .seen[$e] then . else .seen[$e] = true | .out += [{name: $c.name, email: $e}] end) | .out",
    )
    # 33: detect services missing from any required environment
    add(
        "Given `{required_envs: [str], deployments: [{svc, env}]}`, return `{svc: [sorted missing envs]}` ONLY for services missing at least one required env.",
        {
            "required_envs": ["dev", "stage", "prod"],
            "deployments": [
                {"svc": "api", "env": "dev"},
                {"svc": "api", "env": "prod"},
                {"svc": "db", "env": "dev"},
                {"svc": "db", "env": "stage"},
                {"svc": "db", "env": "prod"},
            ],
        },
        {"api": ["stage"]},
        [
            ({"required_envs": ["prod"], "deployments": []}, {}),
            (
                {"required_envs": ["a", "b"], "deployments": [{"svc": "s", "env": "c"}]},
                {"s": ["a", "b"]},
            ),
        ],
        "(.required_envs | unique) as $req | .deployments | group_by(.svc) | map((($req - (map(.env) | unique))) as $miss | select(($miss | length) > 0) | {key: .[0].svc, value: $miss}) | from_entries",
    )
    # 34: compute share-weighted portfolio return
    add(
        "Given `{prices: {sym: num}, prev_prices: {sym: num}, holdings: [{sym, shares}]}`, return total dollar change `sum(shares * (prices[sym] - prev_prices[sym]))` rounded to 2 decimals.",
        {
            "prices": {"A": 12, "B": 5},
            "prev_prices": {"A": 10, "B": 6},
            "holdings": [{"sym": "A", "shares": 10}, {"sym": "B", "shares": 4}],
        },
        16,
        [
            ({"prices": {}, "prev_prices": {}, "holdings": []}, 0),
            (
                {
                    "prices": {"X": 1.11},
                    "prev_prices": {"X": 1.0},
                    "holdings": [{"sym": "X", "shares": 3}],
                },
                0.33,
            ),
        ],
        ".prices as $cur | .prev_prices as $pre | (([.holdings[] | .shares * (($cur[.sym] // 0) - ($pre[.sym] // 0))] | add // 0) * 100 | round) / 100",
    )
    # 35: cluster health summary with per-node condition check
    add(
        "Given an array of `{cluster, node, disk_pct, mem_pct}`, return `{cluster: {healthy: count, degraded: count}}` where a node is healthy iff `disk_pct < 85` AND `mem_pct < 90`.",
        [
            {"cluster": "c1", "node": "n1", "disk_pct": 80, "mem_pct": 70},
            {"cluster": "c1", "node": "n2", "disk_pct": 85, "mem_pct": 50},
            {"cluster": "c2", "node": "n3", "disk_pct": 10, "mem_pct": 95},
        ],
        {"c1": {"healthy": 1, "degraded": 1}, "c2": {"healthy": 0, "degraded": 1}},
        [([], {})],
        "group_by(.cluster) | map({key: .[0].cluster, value: {healthy: ([.[] | select(.disk_pct < 85 and .mem_pct < 90)] | length), degraded: ([.[] | select(.disk_pct >= 85 or .mem_pct >= 90)] | length)}}) | from_entries",
    )
    # 36: compute cumulative percentage share (Pareto)
    add(
        "Given an array of `{item, count}`, sort by `count` desc then `item` asc and return `[{item, count, cum_pct}]` where `cum_pct` is cumulative percentage rounded to 1 decimal.",
        [{"item": "b", "count": 30}, {"item": "a", "count": 50}, {"item": "c", "count": 20}],
        [
            {"item": "a", "count": 50, "cum_pct": 50},
            {"item": "b", "count": 30, "cum_pct": 80},
            {"item": "c", "count": 20, "cum_pct": 100},
        ],
        [
            ([], []),
            (
                [{"item": "x", "count": 1}, {"item": "y", "count": 2}],
                [
                    {"item": "y", "count": 2, "cum_pct": 66.7},
                    {"item": "x", "count": 1, "cum_pct": 100},
                ],
            ),
        ],
        "(map(.count) | add // 0) as $tot | sort_by([-.count, .item]) | reduce .[] as $x ({acc:0, out:[]}; .acc += $x.count | .out += [{item: $x.item, count: $x.count, cum_pct: (if $tot == 0 then 0 else ((.acc * 100 / $tot) * 10 | round) / 10 end)}]) | .out",
    )
    # 37: extract shortest & longest string per category
    add(
        "Given an array of `{cat, word}`, return `{cat: {shortest: str, longest: str}}` (tie-break lexicographically smallest word).",
        [
            {"cat": "a", "word": "pear"},
            {"cat": "a", "word": "fig"},
            {"cat": "a", "word": "apple"},
            {"cat": "b", "word": "go"},
        ],
        {"a": {"shortest": "fig", "longest": "apple"}, "b": {"shortest": "go", "longest": "go"}},
        [
            ([], {}),
            (
                [{"cat": "x", "word": "bb"}, {"cat": "x", "word": "aa"}],
                {"x": {"shortest": "aa", "longest": "aa"}},
            ),
        ],
        "group_by(.cat) | map({key: .[0].cat, value: {shortest: (map(.word) | sort_by([length, .])[0]), longest: (map(.word) | sort_by([-length, .])[0])}}) | from_entries",
    )
    # 38: merge two sorted-by-key objects by summing nested counts
    add(
        "Given `{left: {k: {sub: int}}, right: {k: {sub: int}}}`, merge both 2-level count maps summing matching `[k][sub]` entries.",
        {"left": {"us": {"ok": 3, "err": 1}}, "right": {"us": {"ok": 2}, "eu": {"err": 4}}},
        {"us": {"ok": 5, "err": 1}, "eu": {"err": 4}},
        [
            ({"left": {}, "right": {}}, {}),
            ({"left": {"a": {"x": 1}}, "right": {}}, {"a": {"x": 1}}),
        ],
        "reduce (.right | to_entries[]) as $o (.left; reduce ($o.value | to_entries[]) as $i (.; .[$o.key][$i.key] += $i.value))",
    )
    # 39: filter array of semver releases by major.minor floor
    add(
        'Given `{min_ver: "M.m.p", releases: [{tag, ver}]}`, return `tag`s whose `ver` is `>= min_ver` by semver tuple, sorted by semver ascending then `tag` ascending.',
        {
            "min_ver": "1.5.0",
            "releases": [
                {"tag": "r1", "ver": "1.10.0"},
                {"tag": "r2", "ver": "1.4.9"},
                {"tag": "r3", "ver": "1.5.0"},
            ],
        },
        ["r3", "r1"],
        [({"min_ver": "2.0.0", "releases": [{"tag": "a", "ver": "1.9.9"}]}, [])],
        '(.min_ver | split(".") | map(tonumber)) as $min | [.releases[] | (.ver | split(".") | map(tonumber)) as $v | select($v >= $min) | {tag, v: $v}] | sort_by([.v, .tag]) | map(.tag)',
    )
    # 40: build 1-hop reachable sets from directed edge list
    add(
        "Given `{nodes: [str], edges: [{from, to}]}`, return `{node: [sorted unique outgoing neighbors]}` including EVERY node from `nodes` (empty array if no outgoing edges).",
        {
            "nodes": ["a", "b", "c"],
            "edges": [{"from": "a", "to": "c"}, {"from": "a", "to": "b"}, {"from": "a", "to": "b"}],
        },
        {"a": ["b", "c"], "b": [], "c": []},
        [({"nodes": [], "edges": []}, {}), ({"nodes": ["x"], "edges": []}, {"x": []})],
        "(reduce .nodes[] as $n ({}; .[$n] = [])) as $init | reduce .edges[] as $e ($init; .[$e.from] = ((.[$e.from] // []) + [$e.to] | unique))",
    )
    # 41: classify HTTP status codes per service
    add(
        'Given an array of `{svc, code}`, return `{svc: {"2xx": n, "4xx": n, "5xx": n}}` counting codes in `200..299`, `400..499`, `500..599` (ignore others; always include all 3 keys per service).',
        [
            {"svc": "api", "code": 200},
            {"svc": "api", "code": 404},
            {"svc": "api", "code": 302},
            {"svc": "web", "code": 503},
        ],
        {"api": {"2xx": 1, "4xx": 1, "5xx": 0}, "web": {"2xx": 0, "4xx": 0, "5xx": 1}},
        [([], {})],
        'group_by(.svc) | map({key: .[0].svc, value: {"2xx": ([.[] | select(.code >= 200 and .code < 300)] | length), "4xx": ([.[] | select(.code >= 400 and .code < 500)] | length), "5xx": ([.[] | select(.code >= 500 and .code < 600)] | length)}}) | from_entries',
    )
    # 42: compute weighted moving / batch average ignoring nulls
    add(
        "Given an array of `{id, readings: [num|null]}`, return `{id: avg}` rounded to 1 decimal ignoring `null` entries (`null` if no non-null readings).",
        [
            {"id": "s1", "readings": [10, None, 20]},
            {"id": "s2", "readings": [None, None]},
            {"id": "s3", "readings": [1, 2]},
        ],
        {"s1": 15, "s2": None, "s3": 1.5},
        [([], {}), ([{"id": "a", "readings": []}], {"a": None})],
        "reduce .[] as $s ({}; ([$s.readings[] | select(. != null)]) as $v | .[$s.id] = (if ($v | length) == 0 then null else ((($v | add / length) * 10 | round) / 10) end))",
    )
    # 43: detect schedule conflicts per room
    add(
        "Given an array of `{room, start, end}`, return sorted `room` names that have at least one overlapping pair of bookings (`a.start < b.end and b.start < a.end`).",
        [
            {"room": "r1", "start": 9, "end": 11},
            {"room": "r1", "start": 10, "end": 12},
            {"room": "r2", "start": 9, "end": 10},
            {"room": "r2", "start": 10, "end": 11},
        ],
        ["r1"],
        [([], []), ([{"room": "a", "start": 1, "end": 2}], [])],
        "[group_by(.room)[] | sort_by([.start, .end]) | select([range(0; length - 1) as $i | .[$i].end > .[$i + 1].start] | any) | .[0].room] | sort",
    )
    # 44: extract unique normalized domains from nested user contact objects
    add(
        "Given an array of `{dept, contacts: [{email}]}`, return `{dept: [sorted unique lowercase domains]}`.",
        [
            {
                "dept": "sales",
                "contacts": [{"email": "A@Foo.COM"}, {"email": "b@bar.io"}, {"email": "c@foo.com"}],
            },
            {"dept": "hr", "contacts": []},
        ],
        {"sales": ["bar.io", "foo.com"], "hr": []},
        [([], {})],
        'reduce .[] as $d ({}; .[$d.dept] = ((.[$d.dept] // []) + [$d.contacts[].email | ascii_downcase | split("@")[1]] | unique))',
    )
    # 45: deep replace string values matching a lookup map
    add(
        'Given `{vars: {k: v}, template: any}`, recursively replace any string equal to `"${k}"` anywhere inside `template` with `vars[k]` (leave unknown placeholders untouched).',
        {
            "vars": {"HOST": "db1", "PORT": "5432"},
            "template": {"url": "${HOST}", "nested": ["${PORT}", "${OTHER}", 42]},
        },
        {"url": "db1", "nested": ["5432", "${OTHER}", 42]},
        [
            ({"vars": {}, "template": "${A}"}, "${A}"),
            ({"vars": {"X": "ok"}, "template": "${X}"}, "ok"),
        ],
        '.vars as $v | .template | walk(if type == "string" and startswith("${") and endswith("}") then (.[2:-1]) as $k | if ($v | has($k)) then $v[$k] else . end else . end)',
    )
    # 46: summarize test runs by flaky tests (passed at least once AND failed at least once)
    add(
        "Given an array of `{run_id, results: [{name, ok}]}`, return sorted test `name`s that had BOTH `ok == true` and `ok == false` across runs.",
        [
            {"run_id": 1, "results": [{"name": "t1", "ok": True}, {"name": "t2", "ok": True}]},
            {"run_id": 2, "results": [{"name": "t1", "ok": False}, {"name": "t2", "ok": True}]},
        ],
        ["t1"],
        [([], []), ([{"run_id": 1, "results": [{"name": "x", "ok": False}]}], [])],
        "[.[].results[]] | [group_by(.name)[] | select(any(.ok) and any(.ok | not)) | .[0].name] | sort",
    )
    # 47: compute per-currency totals and convert all to EUR
    add(
        "Given `{to_eur: {ccy: rate}, txns: [{id, ccy, amt, refund: bool}]}`, return net EUR (add `amt * rate` when `refund == false`, subtract when `refund == true`), rounded to 2 decimals.",
        {
            "to_eur": {"USD": 0.9, "EUR": 1.0},
            "txns": [
                {"id": 1, "ccy": "USD", "amt": 100, "refund": False},
                {"id": 2, "ccy": "EUR", "amt": 20, "refund": True},
            ],
        },
        70,
        [
            ({"to_eur": {}, "txns": []}, 0),
            (
                {
                    "to_eur": {"GBP": 1.15},
                    "txns": [{"id": 1, "ccy": "GBP", "amt": 10, "refund": False}],
                },
                11.5,
            ),
        ],
        ".to_eur as $r | (([.txns[] | ((if .refund then -1 else 1 end) * .amt * ($r[.ccy] // 0))] | add // 0) * 100 | round) / 100",
    )
    # 48: invert a permission matrix `{role: [perms]}` with inheritance `{role: {inherits: str|null, perms: [str]}}` (1-hop inheritance)
    add(
        "Given an object `{role: {parent: str|null, perms: [str]}}` (at most 1 parent hop), return `{role: [sorted unique effective perms]}` combining own `perms` and parent's `perms`.",
        {
            "base": {"parent": None, "perms": ["read"]},
            "editor": {"parent": "base", "perms": ["write", "read"]},
            "admin": {"parent": None, "perms": ["all"]},
        },
        {"base": ["read"], "editor": ["read", "write"], "admin": ["all"]},
        [({}, {}), ({"a": {"parent": "missing", "perms": ["x"]}}, {"a": ["x"]})],
        ". as $all | with_entries(.value = ((.value.perms + (if .value.parent != null then ($all[.value.parent].perms // []) else [] end)) | unique))",
    )
    # 49: find all nodes in a nested tree `{id, active: bool, children: [...]}` whose `active == true` AND have no inactive ancestor
    add(
        "Given a nested tree `{id, active: bool, children: [...]}`, return sorted `id`s of nodes reachable from the root via ONLY `active == true` nodes (including root if active).",
        {
            "id": "r",
            "active": True,
            "children": [
                {"id": "a", "active": True, "children": [{"id": "a1", "active": True}]},
                {"id": "b", "active": False, "children": [{"id": "b1", "active": True}]},
            ],
        },
        ["a", "a1", "r"],
        [
            ({"id": "r", "active": False, "children": [{"id": "a", "active": True}]}, []),
            ({"id": "solo", "active": True}, ["solo"]),
        ],
        "[def live: if .active then .id, ((.children // [])[] | live) else empty end; live] | sort",
    )
    # 50: group tasks by owner, summing hours only for `status != "cancelled"`, and return top-3 owners by hours desc then owner asc
    add(
        'Given an array of `{owner, status, hours}`, sum `hours` per `owner` excluding `status == "cancelled"` and return top 3 `{owner, hours}` sorted by `hours` desc then `owner` asc (exclude owners with 0 non-cancelled tasks).',
        [
            {"owner": "b", "status": "done", "hours": 5},
            {"owner": "a", "status": "open", "hours": 5},
            {"owner": "c", "status": "cancelled", "hours": 99},
            {"owner": "d", "status": "done", "hours": 8},
            {"owner": "e", "status": "done", "hours": 2},
        ],
        [{"owner": "d", "hours": 8}, {"owner": "a", "hours": 5}, {"owner": "b", "hours": 5}],
        [([], []), ([{"owner": "x", "status": "cancelled", "hours": 10}], [])],
        '[.[] | select(.status != "cancelled")] | group_by(.owner) | map({owner: .[0].owner, hours: (map(.hours) | add)}) | sort_by([-.hours, .owner])[:3]',
    )

    _require(len(tasks) == 35, f"expected 35 new eval jq tasks, got {len(tasks)}")
    return tasks


def _build_extra_replay() -> list[dict[str, Any]]:
    """Add 10 concise plain-text replay tasks (replay-16..25) to preserve general chat quality."""
    specs = [
        (
            "replay-16",
            "What does HTTP status code 429 indicate? Answer in one sentence.",
            [r"too many requests|rate limit"],
            "HTTP 429 indicates that the client has sent too many requests and hit a rate limit.",
        ),
        (
            "replay-17",
            "In Git or Jujutsu, what is a conflict marker? Answer in one short sentence.",
            [r"conflict|merge|both|sides"],
            "A conflict marker highlights regions in a file where two diverging edits could not be automatically merged.",
        ),
        (
            "replay-18",
            "What is the purpose of a SHA-256 hash in package management? Answer in one sentence.",
            [r"integrity|verify|tamper|checksum|identical"],
            "A SHA-256 hash lets package managers verify download integrity and ensure the artifact has not been tampered with.",
        ),
        ("replay-19", "Name the default port for SSH as a single number.", [r"\b22\b"], "22"),
        (
            "replay-20",
            "What is the difference between stdout and stderr on Unix? Answer in one sentence.",
            [r"standard output|normal|diagnostic|error"],
            "stdout carries normal program output while stderr carries diagnostic and error messages on a separate stream.",
        ),
        (
            "replay-21",
            "What does DNS stand for? Answer concisely.",
            [r"domain name system"],
            "Domain Name System.",
        ),
        (
            "replay-22",
            "Why use parameterized queries in SQL? Answer in one sentence.",
            [r"injection|escape|separate|safe"],
            "Parameterized queries separate SQL code from user data to prevent SQL injection attacks.",
        ),
        ("replay-23", "What is the binary representation of decimal 10?", [r"\b1010\b"], "1010"),
        (
            "replay-24",
            "In Linux, what does `chmod +x script.sh` do? Answer in one sentence.",
            [r"execut"],
            "It adds execute permission to script.sh so the file can be run as a program.",
        ),
        (
            "replay-25",
            "What does TLS provide for an HTTP connection? Answer in one sentence.",
            [r"encrypt|authenticat|integrit|privacy"],
            "TLS provides encryption, integrity, and server authentication for HTTP connections.",
        ),
    ]
    return [
        {
            "id": tid,
            "split": "train_replay",
            "prompt": prompt,
            "answer_any": pats,
            "answer_forbidden": [r'"solution"\s*:'],
            "reference_answer": ref,
        }
        for tid, prompt, pats, ref in specs
    ]


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    v2_path = repo_root / "prompts" / "exec_tasks.jsonl"
    out_path = repo_root / "prompts" / "jq_exec_tasks.jsonl"

    v2_train, v2_eval, v2_replay, v2_control = _load_v2_base(v2_path)
    new_train = _build_new_train_jq()
    new_eval = _build_new_eval_jq()
    extra_replay = _build_extra_replay()

    all_tasks = [*v2_train, *new_train, *v2_replay, *extra_replay, *v2_eval, *new_eval, *v2_control]

    # Verify zero duplicate prompts and zero train/eval overlap
    seen_prompts: dict[str, str] = {}
    for task in all_tasks:
        norm = _normalize_prompt(task["prompt"])
        if norm in seen_prompts:
            raise AssertionError(f"Duplicate prompt between {seen_prompts[norm]} and {task['id']}")
        seen_prompts[norm] = task["id"]

    jq_count = sum(1 for t in all_tasks if t.get("task_type") == "exec")
    replay_tasks = [t for t in all_tasks if t["split"] == "train_replay"]
    for t in replay_tasks:
        has_ref = isinstance(t.get("reference_answer") or t.get("reference_solution"), str)
        _require(has_ref, f"train_replay task missing reference answer: {t['id']}")
    replay_count = len(replay_tasks)

    payload = "".join(json.dumps(task, separators=(",", ":")) + "\n" for task in all_tasks)
    verified = _write_and_verify_suite(out_path, payload)

    print(
        json.dumps(
            {
                "output": str(out_path),
                "total_tasks": len(all_tasks),
                "train_jq": len(v2_train) + len(new_train),
                "train_replay": len(v2_replay) + len(extra_replay),
                "eval_jq": len(v2_eval) + len(new_eval),
                "control": len(v2_control),
                "verification": "passed" if verified else "skipped (mesh-distill not in PATH)",
                "generated_jq_references": jq_count,
                "generated_replay_references": replay_count,
                "verified_jq_references": jq_count if verified else 0,
                "verified_replay_references": replay_count if verified else 0,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
