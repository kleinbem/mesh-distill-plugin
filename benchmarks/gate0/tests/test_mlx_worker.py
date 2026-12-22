"""Unit tests for the Apple Silicon `workers/mlx-lora/worker.py` backend (stdlib only)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def _load_mlx_worker_module() -> object:
    worker_path = Path(__file__).resolve().parents[3] / "workers" / "mlx-lora" / "worker.py"
    spec = importlib.util.spec_from_file_location("mlx_lora_worker", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class MlxLoraWorkerTests(unittest.TestCase):
    def test_memory_profiles_dataset_staging_and_stage_stamp_resume(self) -> None:
        mod: Any = _load_mlx_worker_module()

        low = mod.select_mlx_profile(2048, mem_bytes=8 * 1024**3)
        self.assertEqual(low["preset"], "apple-uma-8gb")
        self.assertEqual(low["max_seq_len"], 1024)
        self.assertEqual(low["batch_size"], 1)

        mid = mod.select_mlx_profile(4096, mem_bytes=24 * 1024**3)
        self.assertEqual(mid["preset"], "apple-uma-16gb")
        self.assertEqual(mid["max_seq_len"], 2048)

        high = mod.select_mlx_profile(4096, mem_bytes=64 * 1024**3)
        self.assertEqual(high["preset"], "apple-uma-32gb+")
        self.assertEqual(high["max_seq_len"], 4096)
        self.assertEqual(high["batch_size"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capped_cfg = mod.build_mlx_lora_config(
                base_model="Qwen/Qwen3-4B",
                data_dir=root / "data",
                adapter_dir=root / "ad",
                train_examples=3,
                valid_examples=1,
                epochs=3,
                learning_rate=7e-5,
                lora_r=16,
                lora_alpha=32,
                profile=high,
            )
            self.assertEqual(capped_cfg["batch_size"], 1)
            full_cfg = mod.build_mlx_lora_config(
                base_model="Qwen/Qwen3-4B",
                data_dir=root / "data",
                adapter_dir=root / "ad",
                train_examples=40,
                valid_examples=2,
                epochs=3,
                learning_rate=7e-5,
                lora_r=16,
                lora_alpha=32,
                profile=high,
            )
            self.assertEqual(full_cfg["batch_size"], 2)
            sft_file = root / "train_sft.jsonl"
            dpo_file = root / "train_dpo.jsonl"
            sft_rows = [
                {
                    "messages": [
                        {"role": "user", "content": f"q{i}"},
                        {"role": "assistant", "content": f"a{i}"},
                    ]
                }
                for i in range(4)
            ]
            sft_file.write_text(
                "\n".join(json.dumps(r) for r in sft_rows) + "\n",
                encoding="utf-8",
            )
            dpo_file.write_text(
                json.dumps(
                    {
                        "prompt_messages": [{"role": "user", "content": "q0"}],
                        "chosen": "good",
                        "rejected": "bad",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            out_dir = root / "mlx-out"
            calls = {"lora": 0, "fuse": 0}

            def _fake_lora(cfg_path: Path, *_args: Any, **_kwargs: Any) -> int:
                calls["lora"] += 1
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                ad_dir = Path(cfg["adapter_path"])
                ad_dir.mkdir(parents=True, exist_ok=True)
                (ad_dir / "adapters.safetensors").write_bytes(b"mlx-weights")
                (ad_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
                return 0

            def _fake_fuse(_base: str, _ad: Path, fused_dir: Path) -> int:
                calls["fuse"] += 1
                fused_dir.mkdir(parents=True, exist_ok=True)
                (fused_dir / "model.safetensors").write_bytes(b"fused-weights")
                return 0

            envelope = {
                "job_id": "mlx-job-1",
                "spec": {
                    "base_model": "Qwen/Qwen3-4B",
                    "train_sft_path": str(sft_file),
                    "train_dpo_path": str(dpo_file),
                    "output_dir": str(out_dir),
                    "max_seq_len": 2048,
                    "lora_r": 16,
                    "lora_alpha": 32,
                    "learning_rate": 7e-5,
                    "sft_epochs": 3,
                    "dpo_beta": 0.25,
                    "dpo_learning_rate": 5e-6,
                    "dpo_epochs": 1,
                },
            }

            with (
                mock.patch.object(mod, "run_mlx_lora", side_effect=_fake_lora),
                mock.patch.object(mod, "run_mlx_fuse", side_effect=_fake_fuse),
            ):
                mod.run_worker_job(envelope)
                self.assertEqual(calls, {"lora": 2, "fuse": 1})
                self.assertTrue(
                    (out_dir / "sft" / "adapter" / "adapter_model.safetensors").is_file()
                )
                self.assertTrue(
                    (out_dir / "dpo" / "adapter" / "adapter_model.safetensors").is_file()
                )

                # Resuming the preempted job skips completed SFT + DPO stages.
                mod.run_worker_job(envelope)
                self.assertEqual(calls, {"lora": 2, "fuse": 2})

                # Different job_id invalidates stale stage stamps.
                mod.run_worker_job({**envelope, "job_id": "mlx-job-2"})
                self.assertEqual(calls, {"lora": 4, "fuse": 3})

            with mock.patch.object(sys, "stdin", io.StringIO("")):
                self.assertEqual(mod.main(), 2)

            buf = io.StringIO()
            with mock.patch.object(sys, "stdout", buf):
                rc = mod._run_mlx_subprocess(
                    [
                        sys.executable,
                        "-c",
                        "print('Iter 5: Train loss 0.750, It/sec 2.1')",
                    ],
                    progress_stage="sft",
                    total_iters=20,
                )
            self.assertEqual(rc, 0)
            lines = [
                line
                for line in buf.getvalue().splitlines()
                if line.startswith("MESH_DISTILL_PROGRESS:")
            ]
            self.assertEqual(len(lines), 1)
            parsed = json.loads(lines[0].split("MESH_DISTILL_PROGRESS:", 1)[1])
            self.assertEqual(parsed["stage"], "sft")
            self.assertEqual(parsed["completed"], 5)
            self.assertEqual(parsed["total"], 20)
            self.assertAlmostEqual(parsed["loss"], 0.75)

    def test_tokens_per_sec_and_peak_mem_telemetry_for_mlx_and_cuda(self) -> None:
        mlx_mod: Any = _load_mlx_worker_module()
        cuda_path = Path(__file__).resolve().parents[3] / "workers" / "cuda-qlora" / "worker.py"
        cuda_spec = importlib.util.spec_from_file_location("cuda_qlora_worker_tel", cuda_path)
        assert cuda_spec is not None and cuda_spec.loader is not None
        cuda_mod: Any = importlib.util.module_from_spec(cuda_spec)
        cuda_spec.loader.exec_module(cuda_mod)

        from mesh_moa_distill.train_lora import compute_tokens_per_sec

        self.assertEqual(compute_tokens_per_sec(1000, 2.5), 400.0)
        self.assertIsNone(compute_tokens_per_sec(0, 2.5))
        self.assertIsNone(compute_tokens_per_sec(1000, 0.0))

        tel: dict[str, Any] = {}
        rc = mlx_mod._run_mlx_subprocess(
            [
                sys.executable,
                "-c",
                (
                    "print('Iter 5: Train loss 0.75, Tokens/sec 400.0, Peak mem 5.5 GB')\n"
                    "print('Iter 10: Train loss 0.50, Tokens/sec 600.0, peak 6.0 GB')"
                ),
            ],
            progress_stage="sft",
            total_iters=10,
            telemetry=tel,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(tel["tokens_per_sec_samples"], [400.0, 600.0])
        self.assertEqual(tel["peak_mem_mib"], 5722)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mlx_out = root / "mlx"
            mlx_mod._write_mlx_worker_metrics(
                mlx_out,
                12.3,
                max_seq_len=1024,
                train_sft_sha256="abc",
                tokens_per_sec=500.0,
                peak_mem_mib=6144,
            )
            mlx_metrics = json.loads((mlx_out / "worker-metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(mlx_metrics["tokens_per_sec"], 500.0)
            self.assertEqual(mlx_metrics["peak_mem_mib"], 6144)

            cuda_out = root / "cuda"
            (cuda_out / "sft").mkdir(parents=True)
            (cuda_out / "sft" / "run_config.json").write_text(
                json.dumps({"telemetry": {"peak_vram_mib": 3210.4, "tokens_per_sec": 284.75}}),
                encoding="utf-8",
            )
            cuda_mod._write_worker_metrics(
                cuda_out,
                9.5,
                max_seq_len=1024,
                train_sft_sha256="def",
            )
            cuda_metrics = json.loads(
                (cuda_out / "worker-metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(cuda_metrics["tokens_per_sec"], 284.75)
            self.assertEqual(cuda_metrics["peak_mem_mib"], 3210)

            # Unequal stage durations (10s @ 300 tok/s + 20s @ 100 tok/s -> weighted 166.67, not mean 200.0).
            cuda_both = root / "cuda-both"
            (cuda_both / "sft").mkdir(parents=True)
            (cuda_both / "dpo").mkdir(parents=True)
            (cuda_both / "sft" / "run_config.json").write_text(
                json.dumps(
                    {
                        "telemetry": {
                            "peak_vram_mib": 3000.0,
                            "trained_tokens": 3000,
                            "wall_seconds": 10.0,
                            "tokens_per_sec": 300.0,
                        }
                    }
                ),
                encoding="utf-8",
            )
            (cuda_both / "dpo" / "dpo_config.json").write_text(
                json.dumps(
                    {
                        "peak_vram_mib": 4100.0,
                        "trained_tokens": 2000,
                        "wall_seconds": 20.0,
                        "tokens_per_sec": 100.0,
                    }
                ),
                encoding="utf-8",
            )
            cuda_mod._write_worker_metrics(
                cuda_both,
                30.0,
                max_seq_len=2048,
                train_sft_sha256="sft",
                train_dpo_sha256="dpo",
            )
            both_metrics = json.loads(
                (cuda_both / "worker-metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(both_metrics["peak_mem_mib"], 4100)
            self.assertEqual(both_metrics["tokens_per_sec"], 166.67)

            # SFT-only run reusing output dir with stale dpo_config.json must ignore stale DPO telemetry.
            cuda_mod._write_worker_metrics(
                cuda_both,
                10.0,
                max_seq_len=2048,
                train_sft_sha256="sft",
                train_dpo_sha256=None,
            )
            sft_only_metrics = json.loads(
                (cuda_both / "worker-metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(sft_only_metrics["peak_mem_mib"], 3000)
            self.assertEqual(sft_only_metrics["tokens_per_sec"], 300.0)

        from mesh_moa_distill.train_dpo import count_dpo_epoch_tokens

        class _FakeTok:
            eos_token_id = 99

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                return list(range(len(text.split())))

        plain_rows = [
            {"prompt": "a b c", "chosen": "d e", "rejected": "f g h i"},
        ]
        # Plain-string rows mirror TRL EOS append: chosen = min(3+2+1, 6)=6, rejected = min(3+4+1, 6)=6 => 12.
        self.assertEqual(count_dpo_epoch_tokens(_FakeTok(), plain_rows, max_seq_len=6), 12)

        trl_rows = [
            {
                "prompt_input_ids": [1, 2, 3],
                "chosen_input_ids": [4, 5, 99],
                "rejected_input_ids": [6, 7, 8, 99],
            }
        ]
        # Pre-tokenized TRL rows: chosen = min(6, 10)=6, rejected = min(7, 10)=7 => 13.
        self.assertEqual(count_dpo_epoch_tokens(_FakeTok(), trl_rows, max_seq_len=10), 13)


from typing import Any  # noqa: E402

if __name__ == "__main__":
    unittest.main()
