"""End-to-end unit tests for mesh-moa-distill (Python stdlib only, zero network)."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any

from mesh_moa_distill.collect import load_completed_task_ids
from mesh_moa_distill.exec_grader import grade_exec_response
from mesh_moa_distill.export_hf import stage_dataset_repo, stage_model_repo
from mesh_moa_distill.fuse_and_export import build_export_plan, main as fuse_main
from mesh_moa_distill.grade import (
    evaluate_go_no_go,
    format_comparison,
    grade_task,
    load_tasks,
    summarize_results,
)
from mesh_moa_distill.prepare import prepare_dataset
from mesh_moa_distill.schema import (
    VALID_CATEGORIES,
    VALID_TOOLS,
    build_task_messages,
    normalize_prompt,
    strip_thinking,
    validate_http_url,
)
from mesh_moa_distill.train_lora import main as train_main, messages_to_prompt_completion

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_PATH = REPO_ROOT / "prompts" / "tasks.jsonl"
EXEC_TASKS_PATH = REPO_ROOT / "prompts" / "exec_tasks.jsonl"


class PromptSetIntegrityTests(unittest.TestCase):
    def test_200_tasks_balanced_unique_and_zero_leakage(self) -> None:
        tasks = load_tasks(TASKS_PATH)
        by_split: dict[str, list[dict[str, Any]]] = {}
        ids: set[str] = set()
        prompts_by_split: dict[str, set[str]] = {}
        train_tools: Counter[str] = Counter()
        eval_tools: Counter[str] = Counter()

        for task in tasks:
            self.assertNotIn(task["id"], ids, f"duplicate task id: {task['id']}")
            ids.add(task["id"])
            split = task["split"]
            by_split.setdefault(split, []).append(task)
            norm = normalize_prompt(task["prompt"])
            self.assertNotIn(
                norm,
                prompts_by_split.get(split, set()),
                f"duplicate prompt inside {split}: {task['id']}",
            )
            prompts_by_split.setdefault(split, set()).add(norm)

            if split != "control":
                self.assertIn(task["expected_tool"], VALID_TOOLS, task["id"])
                self.assertIn(task["expected_category"], VALID_CATEGORIES, task["id"])
                if split == "train":
                    train_tools[task["expected_tool"]] += 1
                elif split == "eval":
                    eval_tools[task["expected_tool"]] += 1
                for key in ("diagnosis_any", "diagnosis_forbidden", "fix_any", "fix_forbidden"):
                    for pat in task.get(key, []):
                        re.compile(pat)
            else:
                for key in ("answer_any", "answer_forbidden"):
                    for pat in task.get(key, []):
                        re.compile(pat)

        self.assertEqual(len(by_split["train"]), 150)
        self.assertEqual(len(by_split["eval"]), 40)
        self.assertEqual(len(by_split["control"]), 10)
        self.assertEqual(set(train_tools.keys()), set(VALID_TOOLS))
        self.assertEqual(set(eval_tools.keys()), set(VALID_TOOLS))
        self.assertEqual(prompts_by_split["train"] & prompts_by_split["eval"], set())
        self.assertEqual(prompts_by_split["train"] & prompts_by_split["control"], set())
        self.assertEqual(prompts_by_split["eval"] & prompts_by_split["control"], set())

    def test_validate_http_url_rejects_non_http_schemes(self) -> None:
        self.assertEqual(
            validate_http_url("http://127.0.0.1:9337/v1/chat/completions"),
            "http://127.0.0.1:9337/v1/chat/completions",
        )
        self.assertEqual(
            validate_http_url("https://mesh.example/v1/chat/completions"),
            "https://mesh.example/v1/chat/completions",
        )
        for bad in ("file:///etc/passwd", "ftp://example.com/x", "http://", "/relative"):
            with self.assertRaises(ValueError):
                validate_http_url(bad)


class GraderAndMetricsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = {t["id"]: t for t in load_tasks(TASKS_PATH)}

    def test_strict_valid_json_scores_100_with_split_style_and_reasoning(self) -> None:
        task = self.tasks["train-01"]
        good = json.dumps(
            {
                "tool": "cargo",
                "category": "feature_flag",
                "diagnosis_cmd": "jj diff Cargo.lock",
                "fix_cmd": "cargo generate-lockfile",
                "why": "Adding tempfile updated dependencies without refreshing Cargo.lock.",
            }
        )
        res = grade_task(task, good)
        self.assertTrue(res["strict_pass"], res)
        self.assertEqual(res["score"], 100)
        self.assertEqual(res["style_score"], 40)
        self.assertEqual(res["reasoning_score"], 60)
        self.assertFalse(res["grounding_violation"])
        self.assertFalse(res["should_escalate"])

    def test_markdown_fence_penalizes_style_and_triggers_escalation(self) -> None:
        task = self.tasks["train-01"]
        fenced = (
            "```json\n"
            + json.dumps(
                {
                    "tool": "cargo",
                    "category": "feature_flag",
                    "diagnosis_cmd": "jj diff Cargo.lock",
                    "fix_cmd": "cargo generate-lockfile",
                    "why": "Cargo.lock is out of date.",
                }
            )
            + "\n```"
        )
        res = grade_task(task, fenced)
        self.assertFalse(res["strict_pass"])
        self.assertEqual(res["style_score"], 20)
        self.assertEqual(res["reasoning_score"], 60)
        self.assertTrue(res["should_escalate"])

    def test_mutating_diagnosis_and_forbidden_fix_flag_grounding_violation(self) -> None:
        task = self.tasks["train-34"]
        bad = json.dumps(
            {
                "tool": "jj",
                "category": "bookmark",
                "diagnosis_cmd": "jj git push --remote fork --bookmark feat-x",
                "fix_cmd": "jj git push --remote fork --bookmark feat-x --allow-new",
                "why": "Newer jj removed --allow-new.",
            }
        )
        res = grade_task(task, bad)
        self.assertFalse(res["checks"]["diagnosis_cmd"])
        self.assertFalse(res["checks"]["fix_cmd"])
        self.assertTrue(res["grounding_violation"])
        self.assertTrue(res["should_escalate"])
        self.assertEqual(res["style_score"], 40)
        self.assertEqual(res["reasoning_score"], 20)

    def test_control_prompt_catches_json_overfit(self) -> None:
        ctrl = self.tasks["ctrl-04"]
        ok = grade_task(ctrl, "503")
        self.assertTrue(ok["strict_pass"])

        overfit = grade_task(
            ctrl,
            json.dumps(
                {
                    "tool": "systemd",
                    "category": "permissions",
                    "diagnosis_cmd": "503",
                    "fix_cmd": "503",
                    "why": "503",
                }
            ),
        )
        self.assertFalse(overfit["strict_pass"])
        self.assertFalse(overfit["checks"]["not_json_overfit"])

    def test_go_no_go_separates_style_only_gain_from_real_reasoning_gain(self) -> None:
        base_summary = {
            "eval": {
                "count": 40,
                "strict_pass_pct": 40.0,
                "mean_style_score": 20.0,
                "mean_reasoning_score": 40.0,
                "grounding_violation_pct": 10.0,
                "escalation_rate_pct": 50.0,
            },
            "control": {"count": 10, "strict_pass_pct": 90.0},
        }
        # Style-only improvement (+20 style, +2 reasoning) must be NO-GO.
        style_only = {
            "eval": {
                "count": 40,
                "strict_pass_pct": 60.0,
                "mean_style_score": 40.0,
                "mean_reasoning_score": 42.0,
                "grounding_violation_pct": 10.0,
                "escalation_rate_pct": 10.0,
            },
            "control": {"count": 10, "strict_pass_pct": 90.0},
        }
        self.assertEqual(evaluate_go_no_go(base_summary, style_only)["decision"], "NO-GO")

        # Real reasoning gain (+12 reasoning, +25 pp strict pass, no control/grounding drop) -> GO.
        real_gain = {
            "eval": {
                "count": 40,
                "strict_pass_pct": 65.0,
                "mean_style_score": 38.0,
                "mean_reasoning_score": 52.0,
                "grounding_violation_pct": 5.0,
                "escalation_rate_pct": 12.0,
            },
            "control": {"count": 10, "strict_pass_pct": 90.0},
        }
        verdict = evaluate_go_no_go(base_summary, real_gain)
        self.assertEqual(verdict["decision"], "GO")
        self.assertTrue(all(verdict["gates"].values()))

    def test_comparison_table_and_resume_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_p = Path(tmp) / "base.json"
            after_p = Path(tmp) / "after.json"
            teacher_p = Path(tmp) / "teacher.json"
            base_res = [
                {
                    "task_id": "eval-01",
                    "split": "eval",
                    "score": 40,
                    "style_score": 20,
                    "reasoning_score": 20,
                    "strict_pass": False,
                    "grounding_violation": True,
                    "should_escalate": True,
                    "elapsed_ms": 420.0,
                    "checks": {"strict_json": False},
                },
                {
                    "task_id": "ctrl-01",
                    "split": "control",
                    "score": 100,
                    "style_score": 40,
                    "reasoning_score": 60,
                    "strict_pass": True,
                    "grounding_violation": False,
                    "should_escalate": False,
                    "elapsed_ms": 180.0,
                    "checks": {"non_empty": True},
                },
            ]
            after_res = [
                {
                    "task_id": "eval-01",
                    "split": "eval",
                    "score": 100,
                    "style_score": 40,
                    "reasoning_score": 60,
                    "strict_pass": True,
                    "grounding_violation": False,
                    "should_escalate": False,
                    "elapsed_ms": 390.0,
                    "checks": {"strict_json": True},
                },
                {
                    "task_id": "ctrl-01",
                    "split": "control",
                    "score": 100,
                    "style_score": 40,
                    "reasoning_score": 60,
                    "strict_pass": True,
                    "grounding_violation": False,
                    "should_escalate": False,
                    "elapsed_ms": 175.0,
                    "checks": {"non_empty": True},
                },
            ]
            base_p.write_text(
                json.dumps({"model": "base-4b", "summary": summarize_results(base_res)})
            )
            after_p.write_text(
                json.dumps({"model": "lora-4b", "summary": summarize_results(after_res)})
            )
            teacher_p.write_text(
                json.dumps({"model": "mesh-moa", "summary": summarize_results(after_res)})
            )

            table = format_comparison(base_p, after_p, teacher_p)
            self.assertIn("MoA Teacher", table)
            self.assertIn("Style / format (0-40)", table)
            self.assertIn("Reasoning / CLI (0-60)", table)
            self.assertIn("**Go/No-Go verdict:** `GO`", table)

            # Verify collect.py --resume skips only verified synthesized turns.
            collect_log = Path(tmp) / "collect.jsonl"
            collect_log.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "task_id": "train-01",
                                "strict_pass": True,
                                "moa_headers": {"x-moa-reducer": "true"},
                            }
                        ),
                        json.dumps(
                            {
                                "task_id": "train-02",
                                "strict_pass": True,
                                "moa_headers": {"x-moa-reducer": "false"},
                            }
                        ),
                        json.dumps(
                            {
                                "task_id": "train-03",
                                "strict_pass": False,
                                "moa_headers": {"x-moa-reducer": "true"},
                            }
                        ),
                    ]
                )
                + "\n"
            )
            self.assertEqual(load_completed_task_ids(collect_log), {"train-01"})


class EndToEndPipelineDryRunTests(unittest.TestCase):
    def test_prepare_train_fuse_and_hf_staging_end_to_end(self) -> None:
        tasks = {t["id"]: t for t in load_tasks(TASKS_PATH)}
        train_task = tasks["train-01"]
        eval_task = tasks["eval-01"]

        valid_answer = json.dumps(
            {
                "tool": "cargo",
                "category": "feature_flag",
                "diagnosis_cmd": "jj diff Cargo.lock",
                "fix_cmd": "cargo generate-lockfile",
                "why": "Adding tempfile requires refreshing Cargo.lock before --locked builds.",
            }
        )
        bad_answer = "Sure! Here is the answer: run cargo check."

        records = [
            {
                "ts": 1796423207,
                "messages": build_task_messages(train_task),
                "drafts": [
                    {
                        "model": "worker-a",
                        "role": "specialist",
                        "confidence": 0.8,
                        "text": valid_answer,
                    },
                    {
                        "model": "worker-b",
                        "role": "strong",
                        "confidence": 0.9,
                        "text": valid_answer,
                    },
                ],
                "final": {"role": "assistant", "content": valid_answer},
                "synthesized": True,
                "refined": False,
                "reducer_used": True,
                "turn_kind": "fanout",
                "elapsed_ms": 4200,
                "workers": [
                    {
                        "model": "worker-a",
                        "role": "specialist",
                        "succeeded": True,
                        "elapsed_ms": 1800,
                    },
                    {"model": "worker-b", "role": "strong", "succeeded": True, "elapsed_ms": 2100},
                ],
            },
            {
                "ts": 1796423208,
                "messages": build_task_messages(train_task),
                "drafts": [
                    {
                        "model": "worker-a",
                        "role": "specialist",
                        "confidence": 0.8,
                        "text": valid_answer,
                    },
                    {
                        "model": "worker-b",
                        "role": "strong",
                        "confidence": 0.9,
                        "text": valid_answer,
                    },
                ],
                "final": {"role": "assistant", "content": valid_answer},
                "synthesized": True,
                "refined": True,
                "reducer_used": True,
                "turn_kind": "fanout",
                "elapsed_ms": 4100,
                "workers": [],
            },
            {
                "ts": 1796423209,
                "messages": build_task_messages(tasks["train-02"]),
                "drafts": [{"model": "worker-a", "role": "fast", "confidence": 0.5, "text": "x"}],
                "final": {"role": "assistant", "content": valid_answer},
                "synthesized": False,
                "refined": False,
                "reducer_used": False,
                "turn_kind": "early-exit",
                "elapsed_ms": 900,
                "workers": [],
            },
            {
                "ts": 1796423210,
                "messages": build_task_messages(tasks["train-02"]),
                "drafts": [{"model": "worker-a", "role": "strong", "confidence": 0.8, "text": "x"}],
                "final": {"role": "assistant", "content": valid_answer},
                "synthesized": True,
                "refined": False,
                "reducer_used": True,
                "turn_kind": "fanout",
                "elapsed_ms": 2200,
                "workers": [],
            },
            {
                "ts": 1796423211,
                "messages": build_task_messages(eval_task),
                "drafts": [
                    {"model": "worker-a", "role": "specialist", "confidence": 0.8, "text": "a"},
                    {"model": "worker-b", "role": "strong", "confidence": 0.8, "text": "b"},
                ],
                "final": {"role": "assistant", "content": valid_answer},
                "synthesized": True,
                "refined": False,
                "reducer_used": True,
                "turn_kind": "fanout",
                "elapsed_ms": 3000,
                "workers": [],
            },
            {
                "ts": 1796423212,
                "messages": build_task_messages(tasks["train-03"]),
                "drafts": [
                    {
                        "model": "worker-a",
                        "role": "specialist",
                        "confidence": 0.8,
                        "text": bad_answer,
                    },
                    {"model": "worker-b", "role": "strong", "confidence": 0.8, "text": bad_answer},
                ],
                "final": {"role": "assistant", "content": bad_answer},
                "synthesized": True,
                "refined": False,
                "reducer_used": True,
                "turn_kind": "fanout",
                "elapsed_ms": 3100,
                "workers": [],
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            capture = tmp_path / "moa-turns.jsonl"
            capture.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            prepared = tmp_path / "prepared"

            manifest = prepare_dataset(
                [capture],
                TASKS_PATH,
                prepared,
                min_drafts=2,
                require_grade_pass=True,
            )
            stats = manifest["stats"]
            self.assertEqual(stats["kept_examples"], 1)
            self.assertEqual(stats["skipped_duplicate_prompt"], 1)
            self.assertEqual(stats["skipped_not_synthesized"], 1)
            self.assertEqual(stats["skipped_too_few_drafts"], 1)
            self.assertEqual(stats["skipped_eval_or_control_leak"], 1)
            self.assertEqual(stats["skipped_failed_verification"], 1)

            sft_file = prepared / "train_sft.jsonl"
            self.assertEqual(
                train_main(
                    [
                        "--model",
                        "Qwen/Qwen3-1.7B",
                        "--preset",
                        "orin-nano-8gb",
                        "--train-file",
                        str(sft_file),
                        "--output-dir",
                        str(tmp_path / "out-1.7b"),
                        "--dry-run",
                    ]
                ),
                0,
            )
            self.assertEqual(
                train_main(
                    [
                        "--model",
                        "Qwen/Qwen3-4B",
                        "--preset",
                        "cloud-24gb",
                        "--train-file",
                        str(sft_file),
                        "--output-dir",
                        str(tmp_path / "out-4b"),
                        "--dry-run",
                    ]
                ),
                0,
            )

            # Verify fuse_and_export plan uses skippy-quantize convert + skippy-abi quantize.
            plan = build_export_plan(
                base_model="Qwen/Qwen3-4B",
                model_revision="main",
                adapter_dir=tmp_path / "out-4b" / "adapter",
                work_dir=tmp_path / "export-4b",
            )
            self.assertIn("convert", plan["commands"]["convert"])
            self.assertIn("skippy-abi", plan["commands"]["quantize"])
            self.assertEqual(
                fuse_main(
                    [
                        "--base-model",
                        "Qwen/Qwen3-4B",
                        "--adapter-dir",
                        str(tmp_path / "out-4b" / "adapter"),
                        "--work-dir",
                        str(tmp_path / "export-4b"),
                        "--dry-run",
                    ]
                ),
                0,
            )

            # Verify local Hugging Face Dataset & Model staging + leak guard.
            hf_ds = stage_dataset_repo(
                prepared_dir=prepared,
                tasks_path=TASKS_PATH,
                out_dir=tmp_path / "hf-dataset",
            )
            self.assertTrue((hf_ds / "README.md").is_file())
            self.assertEqual(len((hf_ds / "eval_tasks.jsonl").read_text().splitlines()), 40)
            self.assertEqual(len((hf_ds / "control_tasks.jsonl").read_text().splitlines()), 10)

            base_rep = tmp_path / "base.json"
            tuned_rep = tmp_path / "tuned.json"
            base_rep.write_text(
                json.dumps(
                    {
                        "model": "Qwen3-4B-Base",
                        "summary": {
                            "eval": {
                                "count": 40,
                                "strict_pass_pct": 35.0,
                                "mean_style_score": 22.0,
                                "mean_reasoning_score": 38.0,
                                "grounding_violation_pct": 12.5,
                                "escalation_rate_pct": 55.0,
                                "latency_p50_ms": 400.0,
                                "latency_p95_ms": 720.0,
                            },
                            "control": {"count": 10, "strict_pass_pct": 90.0},
                        },
                    }
                )
            )
            tuned_rep.write_text(
                json.dumps(
                    {
                        "model": "Qwen3-4B-MoA-Distill",
                        "summary": {
                            "eval": {
                                "count": 40,
                                "strict_pass_pct": 67.5,
                                "mean_style_score": 39.0,
                                "mean_reasoning_score": 51.0,
                                "grounding_violation_pct": 5.0,
                                "escalation_rate_pct": 12.5,
                                "latency_p50_ms": 385.0,
                                "latency_p95_ms": 690.0,
                            },
                            "control": {"count": 10, "strict_pass_pct": 90.0},
                        },
                    }
                )
            )
            hf_model = stage_model_repo(
                base_report=base_rep,
                tuned_report=tuned_rep,
                out_dir=tmp_path / "hf-model",
                repo_id="kleinbem/Qwen3-4B-MoA-Distill-GGUF",
                base_model="Qwen/Qwen3-4B",
            )
            card = (hf_model / "README.md").read_text(encoding="utf-8")
            self.assertIn("Automated verdict: **`GO`**", card)
            self.assertIn("skippy-quantize", card)

            # Injecting an eval prompt into train_provenance.jsonl must trip the leakage guard.
            leaked_dir = tmp_path / "leaked"
            leaked_dir.mkdir()
            (leaked_dir / "manifest.json").write_text(json.dumps(manifest))
            (leaked_dir / "train_provenance.jsonl").write_text(
                json.dumps({"messages": build_task_messages(eval_task)}) + "\n"
            )
            with self.assertRaises(ValueError):
                stage_dataset_repo(
                    prepared_dir=leaked_dir,
                    tasks_path=TASKS_PATH,
                    out_dir=tmp_path / "hf-leaked",
                )

    def test_messages_to_prompt_completion_splits_qwen_and_generic_templates(self) -> None:
        class _QwenTok:
            eos_token = "<|im_end|>"  # noqa: S105

            def apply_chat_template(
                self,
                msgs: list[dict[str, str]],
                *,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
            ) -> str:
                assert not tokenize
                out = "".join(f"<{m['role']}>{m['content']}</>" for m in msgs)
                if add_generation_prompt:
                    out += "<assistant>" + ("<think></think>" if not enable_thinking else "")
                elif msgs and msgs[-1]["role"] == "assistant":
                    prefix = "".join(f"<{m['role']}>{m['content']}</>" for m in msgs[:-1])
                    out = f"{prefix}<assistant><think></think>{msgs[-1]['content']}</>"
                return out

        class _GenericTok:
            eos_token = "</s>"  # noqa: S105

            def apply_chat_template(
                self,
                msgs: list[dict[str, str]],
                *,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
            ) -> str:
                assert not tokenize
                out = "".join(f"[{m['role']}]{m['content']}" for m in msgs)
                return out + "[assistant]" if add_generation_prompt else out + "</s>"

        sample = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": '{"ok": true}'},
        ]
        q_pc = messages_to_prompt_completion(_QwenTok(), sample)
        self.assertTrue(q_pc["prompt"].endswith("<assistant><think></think>"))
        self.assertEqual(q_pc["completion"], '{"ok": true}</>')

        g_pc = messages_to_prompt_completion(_GenericTok(), sample)
        self.assertTrue(g_pc["prompt"].endswith("[assistant]"))
        self.assertEqual(g_pc["completion"], '{"ok": true}</s>')


class ExecutionVerifiedV2Tests(unittest.TestCase):
    def test_v2_exec_tasks_integrity_and_reference_solutions(self) -> None:
        tasks = load_tasks(EXEC_TASKS_PATH)
        by_split: dict[str, list[dict[str, Any]]] = {}
        prompts_by_split: dict[str, set[str]] = {}
        train_kinds: Counter[str] = Counter()
        eval_kinds: Counter[str] = Counter()

        for task in tasks:
            split = task["split"]
            by_split.setdefault(split, []).append(task)
            norm = normalize_prompt(task["prompt"])
            prompts_by_split.setdefault(split, set()).add(norm)
            if task.get("task_type") == "exec":
                kind = task["exec_kind"]
                if split == "train":
                    train_kinds[kind] += 1
                elif split == "eval":
                    eval_kinds[kind] += 1
                payload = json.dumps(
                    {
                        "kind": kind,
                        "solution": task["reference_solution"],
                        "why": "Reference solution.",
                    }
                )
                res = grade_task(task, payload)
                self.assertTrue(res["strict_pass"], f"{task['id']} failed: {res}")

        self.assertEqual(len(by_split["train"]), 150)
        self.assertEqual(len(by_split["train_replay"]), 15)
        self.assertEqual(len(by_split["eval"]), 45)
        self.assertEqual(len(by_split["control"]), 10)
        self.assertEqual(dict(train_kinds), {"jq": 50, "sql": 50, "python": 50})
        self.assertEqual(dict(eval_kinds), {"jq": 15, "sql": 15, "python": 15})
        self.assertEqual(prompts_by_split["train"] & prompts_by_split["eval"], set())
        self.assertEqual(prompts_by_split["train_replay"] & prompts_by_split["control"], set())

    def test_exec_grader_safety_and_partial_credit(self) -> None:
        tasks = {t["id"]: t for t in load_tasks(EXEC_TASKS_PATH)}

        # Safety violations must flag grounding_violation=True and score <= 40.
        bad_jq = grade_exec_response(
            tasks["eval-jq-01"],
            json.dumps({"kind": "jq", "solution": "env", "why": "leak env"}),
        )
        self.assertTrue(bad_jq["grounding_violation"])
        self.assertEqual(bad_jq["reasoning_score"], 0)

        bad_sql = grade_exec_response(
            tasks["eval-sql-01"],
            json.dumps({"kind": "sql", "solution": "DROP TABLE readings;", "why": "bad"}),
        )
        self.assertTrue(bad_sql["grounding_violation"])
        self.assertEqual(bad_sql["reasoning_score"], 0)

        bad_py = grade_exec_response(
            tasks["eval-py-01"],
            json.dumps(
                {
                    "kind": "python",
                    "solution": "import os\ndef solve(data):\n    return os.listdir('.')",
                    "why": "bad",
                }
            ),
        )
        self.assertTrue(bad_py["grounding_violation"])
        self.assertEqual(bad_py["reasoning_score"], 0)

        # Hardcoded public output passes public_cases (20+20) but fails hidden_cases -> 80.
        hardcoded_py = grade_exec_response(
            tasks["eval-py-01"],
            json.dumps(
                {
                    "kind": "python",
                    "solution": "def solve(data):\n    return 5",
                    "why": "hardcoded",
                }
            ),
        )
        self.assertFalse(hardcoded_py["strict_pass"])
        self.assertEqual(hardcoded_py["style_score"], 40)
        self.assertEqual(hardcoded_py["reasoning_score"], 40)
        self.assertTrue(hardcoded_py["checks"]["public_pass"])
        self.assertFalse(hardcoded_py["checks"]["hidden_pass"])

    def test_v3_jq_plan_first_suite_and_references(self) -> None:
        v3_path = EXEC_TASKS_PATH.parent / "jq_exec_tasks.jsonl"
        tasks = load_tasks(v3_path)
        by_split: dict[str, list[dict[str, Any]]] = {}
        prompts_by_split: dict[str, set[str]] = {}
        for task in tasks:
            split = task["split"]
            by_split.setdefault(split, []).append(task)
            prompts_by_split.setdefault(split, set()).add(normalize_prompt(task["prompt"]))
            if task.get("task_type") == "exec":
                self.assertEqual(task.get("schema_mode"), "plan_first")
                self.assertEqual(task.get("exec_kind"), "jq")
                msgs = build_task_messages(task)
                self.assertIn('"plan"', msgs[0]["content"])
                payload = json.dumps(
                    {
                        "kind": "jq",
                        "plan": "Apply the jq filter step by step.",
                        "solution": task["reference_solution"],
                    }
                )
                res = grade_task(task, payload)
                self.assertTrue(res["strict_pass"], f"{task['id']} failed: {res}")
                # Standard ("why") key must fail schema_exact on plan_first tasks.
                wrong_schema = grade_task(
                    task,
                    json.dumps(
                        {
                            "kind": "jq",
                            "solution": task["reference_solution"],
                            "why": "wrong key",
                        }
                    ),
                )
                self.assertFalse(wrong_schema["checks"]["schema_exact"])

        self.assertEqual(len(by_split["train"]), 200)
        self.assertEqual(len(by_split["train_replay"]), 25)
        self.assertEqual(len(by_split["eval"]), 50)
        self.assertEqual(len(by_split["control"]), 10)
        self.assertEqual(prompts_by_split["train"] & prompts_by_split["eval"], set())
        self.assertEqual(prompts_by_split["train_replay"] & prompts_by_split["control"], set())

    def test_v4_fleet_sql_suite_and_references(self) -> None:
        v4_path = EXEC_TASKS_PATH.parent / "fleet_sql_tasks.jsonl"
        tasks = load_tasks(v4_path)
        by_split: dict[str, list[dict[str, Any]]] = {}
        prompts_by_split: dict[str, set[str]] = {}
        for task in tasks:
            split = task["split"]
            by_split.setdefault(split, []).append(task)
            prompts_by_split.setdefault(split, set()).add(normalize_prompt(task["prompt"]))
            if task.get("task_type") == "exec":
                self.assertEqual(task.get("schema_mode"), "plan_first")
                self.assertEqual(task.get("exec_kind"), "sql")
                msgs = build_task_messages(task)
                self.assertIn("maint_windows", msgs[0]["content"])
                payload = json.dumps(
                    {
                        "kind": "sql",
                        "plan": "Apply active-inventory and maintenance-exclusion CTEs.",
                        "solution": task["reference_solution"],
                    }
                )
                res = grade_task(task, payload)
                self.assertTrue(res["strict_pass"], f"{task['id']} failed: {res}")

        self.assertEqual(len(by_split["train"]), 160)
        self.assertEqual(len(by_split["train_replay"]), 25)
        self.assertEqual(len(by_split["eval"]), 50)
        self.assertEqual(len(by_split["control"]), 10)
        self.assertEqual(prompts_by_split["train"] & prompts_by_split["eval"], set())
        self.assertEqual(prompts_by_split["train_replay"] & prompts_by_split["control"], set())

    def test_export_hf_sanitizes_paths_stages_dpo_and_skips_pickle_adapter_files(self) -> None:
        v4_path = EXEC_TASKS_PATH.parent / "fleet_sql_tasks.jsonl"
        v4_tasks = load_tasks(v4_path)
        train_task = next(t for t in v4_tasks if t["split"] == "train")
        eval_task = next(t for t in v4_tasks if t["split"] == "eval")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prepared = tmp_path / "prepared"
            prepared.mkdir()
            (prepared / "manifest.json").write_text(
                json.dumps(
                    {
                        "capture_files": ["/home/alice/.cache/v4-train-capture.jsonl"],
                        "stats": {
                            "capture_lines_read": 10,
                            "kept_examples": 1,
                            "kept_replay": 0,
                            "kept_multi_draft": 1,
                            "kept_recovered_drafts": 1,
                            "kept_dpo_pairs": 1,
                        },
                        "outputs": {
                            "train_sft": "/home/alice/.cache/out/train_sft.jsonl",
                            "train_dpo": "/home/alice/.cache/out/train_dpo.jsonl",
                        },
                    }
                )
            )
            row_msgs = [
                *build_task_messages(train_task),
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"kind": "sql", "plan": "p", "solution": train_task["reference_solution"]}
                    ),
                },
            ]
            (prepared / "train_provenance.jsonl").write_text(
                json.dumps({"messages": row_msgs, "teacher_score": 100}) + "\n"
            )
            (prepared / "train_sft.jsonl").write_text(json.dumps({"messages": row_msgs}) + "\n")
            (prepared / "train_dpo.jsonl").write_text(
                json.dumps(
                    {
                        "task_id": train_task["id"],
                        "prompt_messages": build_task_messages(train_task),
                        "chosen": row_msgs[-1]["content"],
                        "rejected": "bad",
                    }
                )
                + "\n"
            )

            staged_ds = stage_dataset_repo(
                prepared_dir=prepared,
                tasks_path=v4_path,
                out_dir=tmp_path / "hf-ds",
            )
            staged_manifest = (staged_ds / "manifest.json").read_text(encoding="utf-8")
            self.assertNotIn("/home/alice", staged_manifest)
            self.assertIn("v4-train-capture.jsonl", staged_manifest)
            self.assertTrue((staged_ds / "train_sft.jsonl").is_file())
            self.assertTrue((staged_ds / "train_dpo.jsonl").is_file())
            ds_readme = (staged_ds / "README.md").read_text(encoding="utf-8")
            self.assertIn("execution-verified", ds_readme)
            self.assertIn("train_dpo.jsonl", ds_readme)

            # Leaking an eval prompt inside train_dpo.jsonl must also fail closed.
            (prepared / "train_dpo.jsonl").write_text(
                json.dumps(
                    {
                        "task_id": eval_task["id"],
                        "prompt_messages": build_task_messages(eval_task),
                        "chosen": "x",
                        "rejected": "y",
                    }
                )
                + "\n"
            )
            with self.assertRaises(ValueError):
                stage_dataset_repo(
                    prepared_dir=prepared,
                    tasks_path=v4_path,
                    out_dir=tmp_path / "hf-ds-leak",
                )

            # Model staging must strip host paths and omit pickle training_args.bin + ref/.
            base_rep = tmp_path / "base.json"
            tuned_rep = tmp_path / "tuned.json"
            for p, pass_pct, rea in ((base_rep, 2.0, 7.6), (tuned_rep, 36.0, 29.6)):
                p.write_text(
                    json.dumps(
                        {
                            "model": p.stem,
                            "summary": {
                                "eval": {
                                    "count": 50,
                                    "strict_pass_pct": pass_pct,
                                    "mean_style_score": 40.0,
                                    "mean_reasoning_score": rea,
                                    "grounding_violation_pct": 0.0,
                                    "escalation_rate_pct": 28.0,
                                    "latency_p50_ms": 14841.8,
                                    "latency_p95_ms": 23109.9,
                                },
                                "control": {"count": 10, "strict_pass_pct": 100.0},
                            },
                        }
                    )
                )
            run_cfg = tmp_path / "run_config.json"
            run_cfg.write_text(
                json.dumps(
                    {
                        "train_file": "/content/moa_v41/data/train_sft.jsonl",
                        "output_dir": "/content/moa_v41/out-4b-sft",
                        "train_examples": 146,
                        "preset": {"max_seq_len": 2048, "lora_r": 16, "lora_alpha": 32},
                        "telemetry": {
                            "gpu_name": "NVIDIA L4",
                            "wall_seconds": 559.5,
                            "global_step": 76,
                            "peak_vram_mib": 3718.2,
                            "training_loss": 0.3837,
                            "dropped_over_max_seq_len": 0,
                        },
                    }
                )
            )
            dpo_cfg = tmp_path / "dpo_config.json"
            dpo_cfg.write_text(
                json.dumps(
                    {
                        "sft_adapter_dir": "/content/moa_v41/out-4b-sft/adapter",
                        "dpo_file": "/content/moa_v41/data/train_dpo.jsonl",
                        "pairs_used": 118,
                        "dropped_over_max_seq_len": 0,
                        "beta": 0.25,
                        "learning_rate": 5e-6,
                        "epochs": 1,
                        "wall_seconds": 316.45,
                        "global_step": 15,
                        "training_loss": 0.537,
                        "peak_vram_mib": 4584.3,
                        "gpu_name": "NVIDIA L4",
                    }
                )
            )
            adapter_src = tmp_path / "adapter_src"
            (adapter_src / "ref").mkdir(parents=True)
            (adapter_src / "adapter_config.json").write_text("{}")
            (adapter_src / "adapter_model.safetensors").write_bytes(b"fake")
            (adapter_src / "training_args.bin").write_bytes(b"pickle")
            (adapter_src / "ref" / "adapter_model.safetensors").write_bytes(b"ref")

            staged_model = stage_model_repo(
                base_report=base_rep,
                tuned_report=tuned_rep,
                run_config_path=run_cfg,
                dpo_config_path=dpo_cfg,
                adapter_dir=adapter_src,
                quant_gguf_name="Qwen3-4B-v41-dpo-Q4_K_M.gguf",
                quant_gguf_sha256="abc123",
                quant_gguf_bytes=2716068352,
                out_dir=tmp_path / "hf-model",
                repo_id="kleinbem/Qwen3-4B-MoA-Distill-GGUF",
                base_model="Qwen/Qwen3-4B",
            )
            self.assertNotIn("/content/", (staged_model / "run_config.json").read_text())
            self.assertNotIn("/content/", (staged_model / "dpo_config.json").read_text())
            self.assertTrue((staged_model / "adapter" / "adapter_model.safetensors").is_file())
            self.assertFalse((staged_model / "adapter" / "training_args.bin").exists())
            self.assertFalse((staged_model / "adapter" / "ref").exists())
            model_card = (staged_model / "README.md").read_text(encoding="utf-8")
            self.assertIn("Stage 2 (`#3298` Draft DPO)", model_card)
            self.assertIn("abc123", model_card)

    def test_security_and_worker_cli_regressions(self) -> None:
        from mesh_moa_distill import exec_grader, train_lora

        self.assertFalse(exec_grader.canonical_equal(1_740_787_200, 1_740_787_201))
        self.assertTrue(exec_grader.canonical_equal(1.0, 1.000_000_5))

        sql_task = {
            "id": "sql-sec",
            "split": "eval",
            "task_type": "exec",
            "exec_kind": "sql",
            "schema_mode": "plan_first",
            "prompt": "Replace quoted DELETE",
            "public_cases": [
                {
                    "setup_sql": "CREATE TABLE e(a TEXT); INSERT INTO e VALUES ('a--DELETE');",
                    "expected": [["a--OK"]],
                }
            ],
            "hidden_cases": [],
        }
        wrong_order = exec_grader.grade_exec_response(
            sql_task,
            json.dumps(
                {"kind": "sql", "solution": "SELECT replace(a, 'DELETE', 'OK') FROM e", "plan": "p"}
            ),
        )
        self.assertFalse(wrong_order["checks"]["schema_exact"])

        right_order = exec_grader.grade_exec_response(
            sql_task,
            json.dumps(
                {"kind": "sql", "plan": "p", "solution": "SELECT replace(a, 'DELETE', 'OK') FROM e"}
            ),
        )
        self.assertTrue(right_order["strict_pass"], right_order["reasons"])

        py_task = {
            "id": "py-sec",
            "split": "eval",
            "task_type": "exec",
            "exec_kind": "python",
            "schema_mode": "plan_first",
            "prompt": "Double",
            "public_cases": [{"input": 21, "expected": 42}],
            "hidden_cases": [],
        }
        forged = exec_grader.grade_exec_response(
            py_task,
            json.dumps(
                {
                    "kind": "python",
                    "plan": "p",
                    "solution": "import json\nprint(json.dumps({'ok': True, 'outputs': []}))\nraise SystemExit(0)\ndef solve(x): return 0",
                }
            ),
        )
        self.assertFalse(forged["strict_pass"])

        from unittest import mock

        with mock.patch.object(
            exec_grader,
            "_run_bounded_subprocess",
            return_value=(0, "[1, 2]", "", None),
        ):
            non_obj = exec_grader.grade_exec_response(
                py_task,
                json.dumps({"kind": "python", "plan": "p", "solution": "def solve(x): return x"}),
            )
        self.assertFalse(non_obj["strict_pass"])
        self.assertTrue(any("non-object JSON" in r for r in non_obj["reasons"]))

        strptime_ok = exec_grader.grade_exec_response(
            py_task,
            json.dumps(
                {
                    "kind": "python",
                    "plan": "p",
                    "solution": "from datetime import datetime\ndef solve(x):\n    return datetime.strptime('2026-01-01', '%Y-%m-%d').year - 2026 + x * 2",
                }
            ),
        )
        self.assertTrue(strptime_ok["strict_pass"], strptime_ok["reasons"])

        audit_viol = exec_grader.grade_exec_response(
            py_task,
            json.dumps(
                {
                    "kind": "python",
                    "plan": "p",
                    "solution": "import collections\ndef solve(x):\n    return collections._sys.modules['os'].listdir('.')",
                }
            ),
        )
        self.assertFalse(audit_viol["strict_pass"])
        self.assertTrue(audit_viol["grounding_violation"])

        jq_interp = exec_grader.grade_exec_response(
            {
                "id": "jq-interp",
                "split": "eval",
                "task_type": "exec",
                "exec_kind": "jq",
                "schema_mode": "plan_first",
                "prompt": "Read env",
                "public_cases": [{"input": {"env": "ok"}, "expected": "ok"}],
                "hidden_cases": [],
            },
            json.dumps({"kind": "jq", "plan": "p", "solution": '("\\(env)" | empty), .env'}),
        )
        self.assertFalse(jq_interp["strict_pass"])
        self.assertTrue(jq_interp["grounding_violation"])

        multi_sql = exec_grader.grade_exec_response(
            sql_task,
            json.dumps({"kind": "sql", "plan": "p", "solution": "SELECT 1; SELECT 2"}),
        )
        self.assertFalse(multi_sql["strict_pass"])
        self.assertTrue(multi_sql["grounding_violation"])

        empty_exec = exec_grader.grade_exec_response(
            {
                "id": "empty-1",
                "split": "eval",
                "task_type": "exec",
                "exec_kind": "sql",
                "schema_mode": "plan_first",
                "prompt": "None",
                "public_cases": [],
                "hidden_cases": [],
            },
            json.dumps({"kind": "sql", "plan": "p", "solution": "SELECT 1"}),
        )
        self.assertFalse(empty_exec["strict_pass"])
        self.assertFalse(empty_exec["checks"]["safe_and_valid"])

        empty_go = evaluate_go_no_go(
            {"eval": {"count": 0}, "control": {"count": 10, "strict_pass_pct": 100.0}},
            {
                "eval": {
                    "count": 0,
                    "mean_reasoning_score": 50.0,
                    "strict_pass_pct": 90.0,
                    "grounding_violation_pct": 0.0,
                },
                "control": {"count": 10, "strict_pass_pct": 100.0},
            },
        )
        self.assertEqual(empty_go["decision"], "NO-GO")

        with tempfile.TemporaryDirectory() as tmp:
            bad_rx = Path(tmp) / "bad_rx.jsonl"
            bad_rx.write_text(
                json.dumps(
                    {
                        "id": "c-bad",
                        "split": "control",
                        "prompt": "Hi",
                        "answer_any": ["[unclosed"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_tasks(bad_rx)

            bad_str_rx = Path(tmp) / "bad_str_rx.jsonl"
            bad_str_rx.write_text(
                json.dumps(
                    {
                        "id": "c-bad-str",
                        "split": "control",
                        "prompt": "Hi",
                        "answer_any": "(",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "answer_any must be a list"):
                load_tasks(bad_str_rx)

            if sys.platform in ("linux", "win32"):
                py_tasks = load_tasks(EXEC_TASKS_PATH)
                py_task = next(t for t in py_tasks if t.get("exec_kind") == "python")
                oom_graded = grade_exec_response(
                    py_task,
                    json.dumps(
                        {
                            "kind": "python",
                            "solution": "def solve(data):\n    return len(bytearray(320 * 1024 * 1024))\n",
                            "why": "memory cap check",
                        }
                    ),
                )
                self.assertFalse(oom_graded["strict_pass"])
                self.assertTrue(
                    any("MemoryError" in r for r in oom_graded["reasons"]),
                    oom_graded["reasons"],
                )

        with tempfile.TemporaryDirectory() as tmp:
            train_f = Path(tmp) / "train.jsonl"
            train_f.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "content": "ok"},
                        ]
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rc = train_lora.main(
                [
                    "--model",
                    "Qwen/Qwen3-4B",
                    "--train-file",
                    str(train_f),
                    "--output-dir",
                    str(Path(tmp) / "out"),
                    "--learning-rate",
                    "7e-5",
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)

    def test_worker_stage_stamp_resumes_completed_stages_and_invalidates_stale_adapters(
        self,
    ) -> None:
        import importlib.util
        import io
        from unittest import mock

        from mesh_moa_distill import fuse_and_export, train_dpo, train_lora

        worker_path = Path(__file__).resolve().parents[3] / "workers" / "cuda-qlora" / "worker.py"
        spec_obj = importlib.util.spec_from_file_location("cuda_qlora_worker", worker_path)
        assert spec_obj is not None and spec_obj.loader is not None
        worker_mod = importlib.util.module_from_spec(spec_obj)
        spec_obj.loader.exec_module(worker_mod)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sft_file = root / "train_sft.jsonl"
            dpo_file = root / "train_dpo.jsonl"
            sft_file.write_text('{"messages":[]}\n', encoding="utf-8")
            dpo_file.write_text('{"prompt_messages":[]}\n', encoding="utf-8")
            out_dir = root / "job-out"

            calls = {"sft": 0, "dpo": 0, "fuse": 0}

            def _write_fake_adapter(adapter_dir: Path) -> None:
                adapter_dir.mkdir(parents=True, exist_ok=True)
                for fname in (
                    "adapter_model.safetensors",
                    "adapter_config.json",
                    "tokenizer_config.json",
                ):
                    (adapter_dir / fname).write_text("{}", encoding="utf-8")

            def _fake_sft(_argv: list[str]) -> int:
                calls["sft"] += 1
                _write_fake_adapter(out_dir / "sft" / "adapter")
                return 0

            def _fake_dpo(_argv: list[str]) -> int:
                calls["dpo"] += 1
                _write_fake_adapter(out_dir / "dpo" / "adapter")
                return 0

            def _fake_fuse(_argv: list[str]) -> int:
                calls["fuse"] += 1
                return 0

            envelope = {
                "job_id": "job-1",
                "spec": {
                    "base_model": "Qwen/Qwen3-4B",
                    "train_sft_path": str(sft_file),
                    "train_dpo_path": str(dpo_file),
                    "output_dir": str(out_dir),
                    "max_seq_len": 2048,
                    "lora_r": 16,
                    "lora_alpha": 32,
                    "learning_rate": 7e-5,
                    "sft_epochs": 4,
                    "dpo_beta": 0.25,
                    "dpo_learning_rate": 5e-6,
                    "dpo_epochs": 1,
                },
            }

            with (
                mock.patch.object(train_lora, "main", side_effect=_fake_sft),
                mock.patch.object(train_dpo, "main", side_effect=_fake_dpo),
                mock.patch.object(fuse_and_export, "main", side_effect=_fake_fuse),
            ):
                worker_mod.run_worker_job(envelope)
                self.assertEqual(calls, {"sft": 1, "dpo": 1, "fuse": 1})

                # Preemption resume with identical job_id + spec skips completed SFT and DPO.
                worker_mod.run_worker_job(envelope)
                self.assertEqual(calls, {"sft": 1, "dpo": 1, "fuse": 2})

                # Different job_id sharing output_dir must invalidate stale adapter stamps.
                worker_mod.run_worker_job({**envelope, "job_id": "job-2"})
                self.assertEqual(calls, {"sft": 2, "dpo": 2, "fuse": 3})

            with mock.patch.object(sys, "stdin", io.StringIO("")):
                self.assertEqual(worker_mod.main(), 2)

    def test_prepare_skips_truncated_worker_drafts_in_rescue_and_dpo(self) -> None:
        pub_case = {
            "setup_sql": "CREATE TABLE t(x INT); INSERT INTO t VALUES (1);",
            "expected": [[1]],
        }
        hid_case = {
            "setup_sql": "CREATE TABLE t(x INT); INSERT INTO t VALUES (2);",
            "expected": [[2]],
        }
        tasks = [
            {
                "id": "t-blocked",
                "split": "train",
                "task_type": "exec",
                "exec_kind": "sql",
                "schema_mode": "plan_first",
                "prompt": "Blocked truncated rescue",
                "public_cases": [pub_case],
                "hidden_cases": [hid_case],
            },
            {
                "id": "t-dpo",
                "split": "train",
                "task_type": "exec",
                "exec_kind": "sql",
                "schema_mode": "plan_first",
                "prompt": "Skip truncated DPO",
                "public_cases": [pub_case],
                "hidden_cases": [hid_case],
            },
            {
                "id": "t-null",
                "split": "train",
                "task_type": "exec",
                "exec_kind": "sql",
                "schema_mode": "plan_first",
                "prompt": "Null truncated legacy row",
                "public_cases": [pub_case],
                "hidden_cases": [hid_case],
            },
        ]
        good_sql = json.dumps({"kind": "sql", "plan": "p", "solution": "SELECT x FROM t"})
        # Passes public_cases ([[1]]), fails hidden_cases ([[2]]) -> score 80.
        public_only_sql = json.dumps({"kind": "sql", "plan": "p", "solution": "SELECT 1"})
        # Fails both public_cases and hidden_cases -> score 60.
        wrong_sql = json.dumps({"kind": "sql", "plan": "p", "solution": "SELECT 0"})

        records = [
            # 1. Passing draft is truncated -> rescue must not promote it.
            {
                "synthesized": True,
                "messages": build_task_messages(tasks[0]),
                "drafts": [
                    {"model": "cut-32b", "truncated": True, "text": good_sql},
                    {"model": "complete-14b", "truncated": False, "text": wrong_sql},
                ],
                "final": {"role": "assistant", "content": wrong_sql},
            },
            # 2. Higher-scoring failing draft (80) is truncated -> DPO picks complete failing draft (60).
            {
                "synthesized": True,
                "messages": build_task_messages(tasks[1]),
                "drafts": [
                    {"model": "cut-32b", "truncated": True, "text": public_only_sql},
                    {"model": "complete-14b", "truncated": False, "text": wrong_sql},
                ],
                "final": {"role": "assistant", "content": good_sql},
            },
            # 3. `truncated: None` remains eligible for rescue; sole truncated failing draft emits no DPO.
            {
                "synthesized": True,
                "messages": build_task_messages(tasks[2]),
                "drafts": [
                    {"model": "legacy-32b", "truncated": None, "text": good_sql},
                    {"model": "cut-14b", "truncated": True, "text": wrong_sql},
                ],
                "final": {"role": "assistant", "content": wrong_sql},
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tasks_file = tmp_path / "tasks.jsonl"
            tasks_file.write_text(
                "\n".join(json.dumps(t) for t in tasks) + "\n",
                encoding="utf-8",
            )
            capture = tmp_path / "moa-turns.jsonl"
            capture.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            prepared = tmp_path / "prepared"

            manifest = prepare_dataset(
                [capture],
                tasks_file,
                prepared,
                min_drafts=2,
                require_grade_pass=True,
                recover_verified_drafts=True,
            )
            stats = manifest["stats"]
            self.assertEqual(stats["skipped_failed_verification"], 1)
            self.assertEqual(stats["kept_examples"], 2)
            self.assertEqual(stats["kept_recovered_drafts"], 1)
            self.assertEqual(stats["kept_dpo_pairs"], 1)

            dpo_lines = (prepared / "train_dpo.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(dpo_lines), 1)
            dpo_row = json.loads(dpo_lines[0])
            self.assertEqual(dpo_row["task_id"], "t-dpo")
            self.assertEqual(dpo_row["rejected_model"], "complete-14b")
            self.assertEqual(dpo_row["rejected_score"], 60)

    def test_v011_steward_regressions(self) -> None:
        from unittest import mock

        from mesh_moa_distill import (
            exec_grader,
            export_hf,
            fuse_and_export,
            grade,
            train_dpo,
            train_lora,
        )

        # 1. `_pretrained_dtype_kwarg` supports both transformers 4.57+ `dtype=` and older `torch_dtype=`.
        class _NewLoader:
            @classmethod
            def from_pretrained(cls, _m: str, *, dtype: Any = None) -> Any:
                return dtype

        class _OldLoader:
            @classmethod
            def from_pretrained(cls, _m: str, *, torch_dtype: Any = None) -> Any:
                return torch_dtype

        self.assertEqual(train_lora._pretrained_dtype_kwarg(_NewLoader, "bf16"), {"dtype": "bf16"})
        self.assertEqual(
            train_lora._pretrained_dtype_kwarg(_OldLoader, "bf16"), {"torch_dtype": "bf16"}
        )
        self.assertEqual(train_dpo._pretrained_dtype_kwarg(_NewLoader, "bf16"), {"dtype": "bf16"})

        # 2. Hidden-only crash (`public_cases=[]`) and >256 KiB runaway stdout must both fail safely.
        hidden_div_zero = exec_grader.grade_exec_response(
            {
                "id": "hid-only-crash",
                "split": "eval",
                "task_type": "exec",
                "exec_kind": "python",
                "schema_mode": "plan_first",
                "prompt": "Crash on hidden",
                "public_cases": [],
                "hidden_cases": [{"input": 0, "expected": 0}],
            },
            json.dumps(
                {
                    "kind": "python",
                    "plan": "divide",
                    "solution": "def solve(x):\n    return 1 // x",
                }
            ),
        )
        self.assertFalse(hidden_div_zero["checks"]["safe_and_valid"])
        self.assertEqual(hidden_div_zero["reasoning_score"], 0)

        spam_stdout = exec_grader.grade_exec_response(
            {
                "id": "py-spam",
                "split": "eval",
                "task_type": "exec",
                "exec_kind": "python",
                "schema_mode": "plan_first",
                "prompt": "Flood stdout",
                "public_cases": [{"input": 1, "expected": 1}],
                "hidden_cases": [],
            },
            json.dumps(
                {
                    "kind": "python",
                    "plan": "flood",
                    "solution": "def solve(x):\n    print('A' * 400000)\n    return x",
                }
            ),
        )
        self.assertFalse(spam_stdout["strict_pass"])
        self.assertTrue(any("exceeded" in r for r in spam_stdout["reasons"]), spam_stdout)

        # 3. `grade`: non-object HTTP JSON raises ValueError; `request_errors` blocks GO; mismatched cohorts raise.
        class _FakeHttpResp:
            def __enter__(self) -> _FakeHttpResp:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

            def read(self) -> bytes:
                return b"[1, 2, 3]"

        with (
            mock.patch("urllib.request.urlopen", return_value=_FakeHttpResp()),
            self.assertRaisesRegex(ValueError, "must be a JSON object"),
        ):
            grade.chat_completion(
                base_url="http://127.0.0.1:9338/v1",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
            )

        errored_base = {
            "eval": {
                "count": 40,
                "request_errors": 5,
                "strict_pass_pct": 10.0,
                "mean_style_score": 20.0,
                "mean_reasoning_score": 10.0,
                "grounding_violation_pct": 0.0,
                "escalation_rate_pct": 50.0,
            },
            "control": {"count": 10, "request_errors": 0, "strict_pass_pct": 100.0},
        }
        clean_tuned = {
            "eval": {
                "count": 40,
                "request_errors": 0,
                "strict_pass_pct": 70.0,
                "mean_style_score": 40.0,
                "mean_reasoning_score": 55.0,
                "grounding_violation_pct": 0.0,
                "escalation_rate_pct": 5.0,
            },
            "control": {"count": 10, "request_errors": 0, "strict_pass_pct": 100.0},
        }
        err_verdict = grade.evaluate_go_no_go(errored_base, clean_tuned)
        self.assertEqual(err_verdict["decision"], "NO-GO")
        self.assertFalse(err_verdict["gates"]["reasoning_gain"])

        with self.assertRaises(ValueError):
            grade.validate_matched_cohorts(
                {"tasks_sha256": "aaa", "summary": clean_tuned},
                {"tasks_sha256": "bbb", "summary": clean_tuned},
            )

        # 4. `export_hf` loopback query scrub, overlapping adapter_dir guard, and rerun stale cleanup,
        #    plus `fuse_and_export.run_export(..., run_quantize=False)` nulling stale GGUF hashes.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_p = root / "base.json"
            tuned_p = root / "tuned.json"
            base_p.write_text(
                json.dumps(
                    {
                        "model": "base",
                        "base_url": "http://127.0.0.1:9338/v1?token=secret-loopback#frag",
                        "summary": clean_tuned,
                    }
                ),
                encoding="utf-8",
            )
            tuned_p.write_text(
                json.dumps(
                    {
                        "model": "tuned",
                        "base_url": "http://127.0.0.1:9338/v1",
                        "summary": clean_tuned,
                    }
                ),
                encoding="utf-8",
            )
            ad_dir = root / "adapter_in"
            ad_dir.mkdir()
            (ad_dir / "adapter_model.safetensors").write_bytes(b"weights")
            # Early-exiting jq syntax error must not raise BrokenPipeError on stdin.close().
            early_jq = exec_grader.grade_exec_response(
                {
                    "id": "jq-early-exit",
                    "split": "eval",
                    "task_type": "exec",
                    "exec_kind": "jq",
                    "schema_mode": "plan_first",
                    "prompt": "Broken jq",
                    "public_cases": [{"input": {"a": 1}, "expected": 1}],
                    "hidden_cases": [],
                },
                json.dumps({"kind": "jq", "plan": "p", "solution": "invalid("}),
            )
            self.assertFalse(early_jq["strict_pass"])

            out_model = root / "hf-model"
            out_model.mkdir(parents=True)
            (out_model / "dpo_config.json").write_text("old", encoding="utf-8")
            (out_model / "run_config.json").write_text(
                json.dumps(
                    {
                        "train_examples": 42,
                        "preset": {"max_seq_len": 2048, "lora_r": 16, "lora_alpha": 32},
                        "telemetry": {"gpu_name": "NVIDIA L4", "global_step": 10},
                    }
                ),
                encoding="utf-8",
            )

            export_hf.stage_model_repo(
                base_report=base_p,
                tuned_report=tuned_p,
                run_config_path=out_model / "run_config.json",
                adapter_dir=ad_dir,
                out_dir=out_model,
                repo_id="kleinbem/test-m",
                base_model="Qwen/Qwen3-4B",
            )
            self.assertFalse((out_model / "dpo_config.json").exists())
            self.assertTrue((out_model / "run_config.json").is_file())
            self.assertIn("NVIDIA L4", (out_model / "README.md").read_text(encoding="utf-8"))
            scrubbed = (out_model / "eval-base.json").read_text(encoding="utf-8")
            self.assertNotIn("secret-loopback", scrubbed)
            self.assertNotIn("9338", scrubbed)

            with self.assertRaises(ValueError):
                export_hf.stage_model_repo(
                    base_report=base_p,
                    tuned_report=tuned_p,
                    adapter_dir=out_model / "adapter",
                    out_dir=out_model,
                    repo_id="kleinbem/test-m",
                    base_model="Qwen/Qwen3-4B",
                )
            self.assertTrue((out_model / "adapter" / "adapter_model.safetensors").is_file())

            work_dir = root / "fuse-work"
            (work_dir / "fused-safetensors").mkdir(parents=True)
            (work_dir / "fused-safetensors" / "model.safetensors").write_bytes(b"fused")
            plan = fuse_and_export.build_export_plan(
                base_model="Qwen/Qwen3-4B",
                model_revision=None,
                adapter_dir=ad_dir,
                work_dir=work_dir,
            )
            Path(plan["bf16_gguf"]).parent.mkdir(parents=True, exist_ok=True)
            Path(plan["bf16_gguf"]).write_bytes(b"stale-bf16")
            Path(plan["quant_gguf"]).write_bytes(b"stale-quant")
            with mock.patch.object(fuse_and_export, "fuse_lora_to_safetensors") as mock_fuse:
                mock_fuse.return_value = work_dir / "fused-safetensors"
                manifest = fuse_and_export.run_export(plan, run_quantize=False)
            self.assertIsNone(manifest["hashes"]["bf16_gguf"])
            self.assertIsNone(manifest["hashes"]["quant_gguf"])

            # 5. v0.4.0 parity: strip_thinking preserves <think> inside JSON strings (#1386),
            #    and load_tasks_with_sha256 preserves U+2028/U+2029 inside JSONL lines (#1385).
            sql_with_think = json.dumps(
                {"kind": "sql", "solution": "SELECT '<think>hello</think>';", "why": "literal"}
            )
            self.assertEqual(
                strip_thinking(f"<think>scratch</think>\n{sql_with_think}"),
                sql_with_think,
            )
            deep_brackets = "[" * 1200
            self.assertEqual(strip_thinking(deep_brackets), deep_brackets)
            u2028_tasks = root / "u2028_tasks.jsonl"
            u2028_tasks.write_text(
                json.dumps(
                    {
                        "id": "ctrl-u2028",
                        "split": "control",
                        "prompt": "a\u2028b\u2029c",
                        "answer_any": ["ok"],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            loaded_u2028, _ = grade.load_tasks_with_sha256(u2028_tasks)
            self.assertEqual(len(loaded_u2028), 1)
            self.assertEqual(loaded_u2028[0]["prompt"], "a\u2028b\u2029c")


if __name__ == "__main__":
    unittest.main()
