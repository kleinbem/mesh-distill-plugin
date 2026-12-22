"""Unit tests for the active Python CUDA QLoRA trainer, DPO formatter, fusion dry-run, and worker."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mesh_moa_distill import fuse_and_export, train_dpo, train_lora
from mesh_moa_distill.train_lora import messages_to_prompt_completion


class ActivePythonTrainerTests(unittest.TestCase):
    def test_train_lora_and_fuse_dry_run_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_f = root / "train.jsonl"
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
            self.assertEqual(
                train_lora.main(
                    [
                        "--model",
                        "Qwen/Qwen3-4B",
                        "--train-file",
                        str(train_f),
                        "--output-dir",
                        str(root / "out"),
                        "--learning-rate",
                        "7e-5",
                        "--save-steps",
                        "25",
                        "--dry-run",
                    ]
                ),
                0,
            )
            adapter_dir = root / "fake-adapter"
            adapter_dir.mkdir()
            self.assertEqual(
                fuse_and_export.main(
                    [
                        "--base-model",
                        "Qwen/Qwen3-4B",
                        "--adapter-dir",
                        str(adapter_dir),
                        "--work-dir",
                        str(root / "export"),
                        "--dry-run",
                    ]
                ),
                0,
            )

    def test_messages_to_prompt_completion_and_dpo_formatter(self) -> None:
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

        dpo_row = train_dpo.format_dpo_row(
            _GenericTok(),
            {
                "prompt_messages": [{"role": "user", "content": "hi"}],
                "chosen": "good",
                "rejected": "bad",
            },
        )
        self.assertTrue(dpo_row["prompt"].endswith("[assistant]"))
        self.assertIn("good", dpo_row["chosen"])
        self.assertIn("bad", dpo_row["rejected"])

    def test_worker_stage_stamp_resumes_completed_stages_and_invalidates_stale_adapters(
        self,
    ) -> None:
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


if __name__ == "__main__":
    unittest.main()
