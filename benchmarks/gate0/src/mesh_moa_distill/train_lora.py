"""Bounded QLoRA SFT trainer for Qwen3-1.7B / Qwen3-4B with Orin Nano and cloud GPU presets."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def _pretrained_dtype_kwarg(model_cls: Any, dtype: Any) -> dict[str, Any]:
    """Select `dtype` vs `torch_dtype` according to the installed `transformers` signature."""
    try:
        params = inspect.signature(model_cls.from_pretrained).parameters
    except (TypeError, ValueError):
        return {"torch_dtype": dtype}
    return {"dtype": dtype} if "dtype" in params else {"torch_dtype": dtype}


@dataclass(frozen=True, slots=True)
class TrainPreset:
    name: str
    max_seq_len: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    batch_size: int
    grad_accum: int
    learning_rate: float
    weight_decay: float
    max_grad_norm: float
    epochs: int
    use_4bit: bool
    gradient_checkpointing: bool
    max_steps: int


PRESETS: dict[str, TrainPreset] = {
    "orin-nano-8gb": TrainPreset(
        name="orin-nano-8gb",
        max_seq_len=1024,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        batch_size=1,
        grad_accum=8,
        learning_rate=6e-5,
        weight_decay=0.01,
        max_grad_norm=1.0,
        epochs=3,
        use_4bit=True,
        gradient_checkpointing=True,
        max_steps=-1,
    ),
    "orin-nano-4b": TrainPreset(
        name="orin-nano-4b",
        max_seq_len=1024,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        batch_size=1,
        grad_accum=8,
        learning_rate=5e-5,
        weight_decay=0.01,
        max_grad_norm=1.0,
        epochs=3,
        use_4bit=True,
        gradient_checkpointing=True,
        max_steps=-1,
    ),
    "cloud-24gb": TrainPreset(
        name="cloud-24gb",
        max_seq_len=1536,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        batch_size=2,
        grad_accum=4,
        learning_rate=8e-5,
        weight_decay=0.01,
        max_grad_norm=1.0,
        epochs=3,
        use_4bit=True,
        gradient_checkpointing=True,
        max_steps=-1,
    ),
}

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_run_config(
    *,
    model: str,
    model_revision: str | None,
    preset_name: str,
    train_file: Path,
    eval_file: Path | None,
    output_dir: Path,
    seed: int = 42,
    epochs: int | None = None,
    max_steps: int | None = None,
    learning_rate: float | None = None,
    max_seq_len: int | None = None,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
) -> dict[str, Any]:
    if preset_name not in PRESETS:
        raise ValueError(f"unknown preset {preset_name!r}; choose from {sorted(PRESETS)}")
    preset = PRESETS[preset_name]
    cfg = asdict(preset)
    if epochs is not None:
        cfg["epochs"] = epochs
    if max_steps is not None:
        cfg["max_steps"] = max_steps
    if learning_rate is not None:
        cfg["learning_rate"] = learning_rate
    if max_seq_len is not None:
        cfg["max_seq_len"] = max_seq_len
    if lora_r is not None:
        cfg["lora_r"] = lora_r
    if lora_alpha is not None:
        cfg["lora_alpha"] = lora_alpha
    return {
        "model": model,
        "model_revision": model_revision,
        "train_file": str(train_file),
        "train_file_sha256": sha256_file(train_file),
        "eval_file": str(eval_file) if eval_file else None,
        "eval_file_sha256": sha256_file(eval_file) if eval_file else None,
        "output_dir": str(output_dir),
        "seed": seed,
        "target_modules": list(TARGET_MODULES),
        "assistant_only_loss": True,
        "preset": cfg,
    }


def _count_jsonl_rows(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row.get("messages"), list) or len(row["messages"]) < 2:
                    raise ValueError(f"invalid SFT row in {path}: expected messages list")
                count += 1
    return count


def _apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
) -> str:
    """Render messages with Qwen3 thinking disabled when supported, matching skippy's default."""
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    return str(rendered)


def messages_to_prompt_completion(tokenizer: Any, messages: list[dict[str, str]]) -> dict[str, str]:
    """Split a chat example into (prompt, completion) so TRL masks prompt tokens reliably."""
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("SFT example must end with an assistant message")
    prompt = _apply_chat_template(tokenizer, messages[:-1], add_generation_prompt=True)
    full = _apply_chat_template(tokenizer, messages, add_generation_prompt=False)
    if full.startswith(prompt):
        completion = full[len(prompt) :]
    else:
        eos = getattr(tokenizer, "eos_token", None) or ""
        completion = messages[-1]["content"] + eos
    return {"prompt": prompt, "completion": completion}


def compute_tokens_per_sec(trained_tokens: int, wall_secs: float) -> float | None:
    """Return rounded training throughput in tokens/sec when both counts are positive and finite."""
    if (
        isinstance(trained_tokens, bool)
        or isinstance(wall_secs, bool)
        or trained_tokens <= 0
        or not math.isfinite(wall_secs)
        or wall_secs <= 0.0
    ):
        return None
    rate = trained_tokens / wall_secs
    return round(rate, 2) if math.isfinite(rate) and rate > 0.0 else None


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    import bitsandbytes  # pyright: ignore[reportMissingImports]
    import peft  # pyright: ignore[reportMissingImports]
    import torch  # pyright: ignore[reportMissingImports]
    import transformers  # pyright: ignore[reportMissingImports]
    import trl  # pyright: ignore[reportMissingImports]
    from datasets import load_dataset  # pyright: ignore[reportMissingImports]
    from peft import LoraConfig  # pyright: ignore[reportMissingImports]
    from transformers import (  # pyright: ignore[reportMissingImports]
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from trl import SFTConfig, SFTTrainer  # pyright: ignore[reportMissingImports]

    preset = config["preset"]
    model_id = config["model"]
    revision = config.get("model_revision")
    out_dir = Path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    config["versions"] = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "trl": trl.__version__,
        "bitsandbytes": bitsandbytes.__version__,
    }

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    quant_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        if preset["use_4bit"]
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "quantization_config": quant_config,
        **_pretrained_dtype_kwarg(AutoModelForCausalLM, compute_dtype),
        "device_map": "auto",
    }
    if config.get("attn_implementation"):
        model_kwargs["attn_implementation"] = config["attn_implementation"]
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.config.use_cache = False

    def _to_pc(row: dict[str, Any]) -> dict[str, str]:
        return messages_to_prompt_completion(tokenizer, row["messages"])

    max_len = int(preset["max_seq_len"])
    bos_extra = 1 if getattr(tokenizer, "bos_token_id", None) is not None else 0

    def _fits_eos_safe(row: dict[str, str]) -> bool:
        p_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        c_ids = tokenizer.encode(row["completion"], add_special_tokens=False)
        return len(p_ids) + len(c_ids) + bos_extra <= max_len

    raw_train = load_dataset("json", data_files=config["train_file"], split="train")
    mapped_train = raw_train.map(_to_pc, remove_columns=list(raw_train.column_names))
    train_dataset = mapped_train.filter(_fits_eos_safe)
    dropped_over_max = len(mapped_train) - len(train_dataset)
    if len(train_dataset) == 0:
        raise ValueError(f"all {len(mapped_train)} training rows exceeded max_seq_len={max_len}")
    epoch_tokens = sum(
        len(tokenizer.encode(r["prompt"], add_special_tokens=False))
        + len(tokenizer.encode(r["completion"], add_special_tokens=False))
        + bos_extra
        for r in train_dataset
    )

    eval_dataset = None
    if config.get("eval_file"):
        raw_eval = load_dataset("json", data_files=config["eval_file"], split="train")
        filtered_eval = raw_eval.map(_to_pc, remove_columns=list(raw_eval.column_names)).filter(
            _fits_eos_safe
        )
        if len(filtered_eval) > 0:
            eval_dataset = filtered_eval

    eff_batch = max(1, int(preset["batch_size"]) * int(preset["grad_accum"]))
    est_steps = max(1, math.ceil(len(train_dataset) / eff_batch) * int(preset["epochs"]))
    total_steps = int(preset["max_steps"]) if int(preset["max_steps"]) > 0 else est_steps
    warmup_steps = max(1, round(total_steps * 0.05))

    peft_config = LoraConfig(
        r=preset["lora_r"],
        lora_alpha=preset["lora_alpha"],
        lora_dropout=preset["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=config["target_modules"],
    )
    save_steps_raw = config.get("save_steps")
    save_steps = (
        save_steps_raw
        if isinstance(save_steps_raw, int)
        and not isinstance(save_steps_raw, bool)
        and save_steps_raw > 0
        else None
    )
    sft_args = SFTConfig(
        output_dir=str(out_dir),
        max_length=max_len,
        per_device_train_batch_size=preset["batch_size"],
        gradient_accumulation_steps=preset["grad_accum"],
        learning_rate=preset["learning_rate"],
        weight_decay=float(preset.get("weight_decay", 0.01)),
        max_grad_norm=float(preset.get("max_grad_norm", 1.0)),
        num_train_epochs=preset["epochs"],
        max_steps=preset["max_steps"],
        gradient_checkpointing=preset["gradient_checkpointing"],
        completion_only_loss=True,
        optim="paged_adamw_8bit" if preset["use_4bit"] else "adamw_torch",
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=5,
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_strategy="steps" if save_steps is not None else "epoch",
        save_steps=save_steps if save_steps is not None else 500,
        save_total_limit=2,
        seed=config["seed"],
        bf16=compute_dtype == torch.bfloat16,
        # With 4-bit NF4 on FP16-only GPUs (e.g. T4), bnb_4bit_compute_dtype=float16 already runs
        # matmuls in FP16; enabling AMP GradScaler (fp16=True) trips on FP16 LoRA gradients.
        fp16=(compute_dtype == torch.float16) and not preset["use_4bit"],
        report_to=[],
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    import os

    callbacks: list[Any] = []
    if os.environ.get("MESH_DISTILL_PROGRESS") == "1":
        from transformers import TrainerCallback  # pyright: ignore[reportMissingImports]

        class _MeshProgressCallback(TrainerCallback):  # type: ignore[misc]
            def on_log(
                self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any
            ) -> None:
                step = int(getattr(state, "global_step", 0))
                total = int(getattr(state, "max_steps", 0))
                payload: dict[str, Any] = {"stage": "sft", "completed": step}
                if total > 0:
                    payload["total"] = total
                    payload["message"] = f"step {step}/{total}"
                if isinstance(logs, dict) and isinstance(logs.get("loss"), (int, float)):
                    payload["loss"] = round(float(logs["loss"]), 4)
                print(
                    f"MESH_DISTILL_PROGRESS:{json.dumps(payload, separators=(',', ':'))}",
                    flush=True,
                )

        callbacks.append(_MeshProgressCallback())

    t0 = time.monotonic()
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
    )
    resume_ckpt = config.get("resume_from_checkpoint")
    start_tokens = 0
    start_epoch = 0.0
    if resume_ckpt:
        state_file = Path(str(resume_ckpt)) / "trainer_state.json"
        if state_file.is_file():
            try:
                prev_state = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(prev_state, dict):
                    prev_tok = prev_state.get("num_input_tokens_seen", 0)
                    if (
                        isinstance(prev_tok, (int, float))
                        and not isinstance(prev_tok, bool)
                        and prev_tok > 0
                    ):
                        start_tokens = int(prev_tok)
                    prev_ep = prev_state.get("epoch", 0.0)
                    if (
                        isinstance(prev_ep, (int, float))
                        and not isinstance(prev_ep, bool)
                        and math.isfinite(prev_ep)
                        and prev_ep > 0.0
                    ):
                        start_epoch = float(prev_ep)
            except (OSError, json.JSONDecodeError):
                pass
    train_output = trainer.train(resume_from_checkpoint=resume_ckpt)
    wall_secs = round(time.monotonic() - t0, 2)
    raw_seen = getattr(trainer.state, "num_input_tokens_seen", 0)
    if (
        isinstance(raw_seen, (int, float))
        and not isinstance(raw_seen, bool)
        and int(raw_seen) > start_tokens
    ):
        trained_tokens = int(raw_seen) - start_tokens
    else:
        raw_metric_tokens = train_output.metrics.get("num_tokens")
        if (
            isinstance(raw_metric_tokens, (int, float))
            and not isinstance(raw_metric_tokens, bool)
            and int(raw_metric_tokens) > start_tokens
        ):
            trained_tokens = int(raw_metric_tokens) - start_tokens
        else:
            state_epoch = getattr(trainer.state, "epoch", None)
            if (
                isinstance(state_epoch, (int, float))
                and not isinstance(state_epoch, bool)
                and math.isfinite(state_epoch)
                and state_epoch > 0.0
            ):
                final_epoch = float(state_epoch)
            else:
                epochs_done = train_output.metrics.get("epoch", preset["epochs"])
                final_epoch = (
                    float(epochs_done)
                    if isinstance(epochs_done, (int, float))
                    and not isinstance(epochs_done, bool)
                    and math.isfinite(epochs_done)
                    and epochs_done > 0
                    else float(preset["epochs"])
                )
            delta_epochs = max(0.0, final_epoch - start_epoch)
            trained_tokens = round(epoch_tokens * delta_epochs)
    tokens_per_sec = compute_tokens_per_sec(trained_tokens, wall_secs)

    import shutil

    adapter_dir = out_dir / "adapter"
    tmp_adapter = out_dir / f".adapter.{os.getpid()}.tmp"
    if tmp_adapter.exists():
        shutil.rmtree(tmp_adapter)
    trainer.save_model(str(tmp_adapter))
    tokenizer.save_pretrained(str(tmp_adapter))
    (tmp_adapter / "adapter_complete.json").write_text(
        json.dumps({"stage": "sft", "complete": True}) + "\n", encoding="utf-8"
    )
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    tmp_adapter.replace(adapter_dir)

    telemetry: dict[str, Any] = {
        "wall_seconds": wall_secs,
        "global_step": train_output.global_step,
        "training_loss": round(float(train_output.training_loss), 4),
        "dropped_over_max_seq_len": dropped_over_max,
        "trained_tokens": trained_tokens,
        "tokens_per_sec": tokens_per_sec,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "metrics": train_output.metrics,
    }
    config["telemetry"] = telemetry
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return telemetry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bounded QLoRA fine-tuning from captured MoA JSONL"
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-1.7B",
        help="HF base model ID (e.g. Qwen/Qwen3-1.7B or Qwen/Qwen3-4B)",
    )
    parser.add_argument(
        "--model-revision", default=None, help="Pinned HF commit SHA for reproducibility"
    )
    parser.add_argument("--preset", choices=sorted(PRESETS), default="orin-nano-8gb")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=None,
        help="Optional validation SFT file carved out of train (never held-out eval)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--lr",
        "--learning-rate",
        dest="lr",
        type=float,
        default=None,
        help="Override preset learning rate",
    )
    parser.add_argument(
        "--max-seq-len", type=int, default=None, help="Override preset max sequence length"
    )
    parser.add_argument("--lora-r", type=int, default=None, help="Override preset LoRA rank r")
    parser.add_argument("--lora-alpha", type=int, default=None, help="Override preset LoRA alpha")
    parser.add_argument(
        "--attn-implementation",
        default=None,
        help="Optional transformers attn_implementation override (e.g. eager or sdpa)",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=None,
        help="Optional optimizer-step checkpoint interval for mid-epoch preemption resume",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Optional checkpoint-* directory to resume interrupted SFT training",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset and print resolved training config without requiring torch/CUDA",
    )
    args = parser.parse_args(argv)

    row_count = _count_jsonl_rows(args.train_file)
    if row_count == 0:
        raise SystemExit(f"error: {args.train_file} contains 0 training examples")
    eval_count = _count_jsonl_rows(args.eval_file) if args.eval_file else 0

    config = build_run_config(
        model=args.model,
        model_revision=args.model_revision,
        preset_name=args.preset,
        train_file=args.train_file,
        eval_file=args.eval_file,
        output_dir=args.output_dir,
        seed=args.seed,
        epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        max_seq_len=args.max_seq_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )
    config["attn_implementation"] = args.attn_implementation
    if args.save_steps is not None and args.save_steps > 0:
        config["save_steps"] = args.save_steps
    if args.resume_from_checkpoint:
        config["resume_from_checkpoint"] = args.resume_from_checkpoint
    config["train_examples"] = row_count
    config["eval_examples"] = eval_count

    if args.dry_run:
        print(json.dumps(config, indent=2))
        return 0

    telemetry = run_training(config)
    print(json.dumps(telemetry, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
