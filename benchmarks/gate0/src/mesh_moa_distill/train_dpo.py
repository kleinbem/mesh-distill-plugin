"""Bounded DPO preference-tuning stage using #3298 captured (synthesized, failed-draft) pairs."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from .train_lora import (
    _apply_chat_template,
    _pretrained_dtype_kwarg,
    compute_tokens_per_sec,
    sha256_file,
)


def count_dpo_epoch_tokens(tokenizer: Any, rows: Any, max_seq_len: int) -> int:
    """Count total chosen + rejected tokens processed in one DPO epoch.

    Uses TRL's pre-tokenized `prompt_input_ids`/`chosen_input_ids`/`rejected_input_ids` when
    present on `trainer.train_dataset`; otherwise encodes plain-string rows and mirrors TRL's
    EOS append + `max_seq_len` cap per branch.
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    total = 0
    for row in rows:
        if "prompt_input_ids" in row and "chosen_input_ids" in row and "rejected_input_ids" in row:
            p_len = len(row["prompt_input_ids"])
            c_len = len(row["chosen_input_ids"])
            r_len = len(row["rejected_input_ids"])
            total += min(p_len + c_len, max_seq_len) + min(p_len + r_len, max_seq_len)
            continue
        p_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        c_ids = tokenizer.encode(row["chosen"], add_special_tokens=False)
        r_ids = tokenizer.encode(row["rejected"], add_special_tokens=False)
        c_eos = 1 if (eos_id is not None and (not c_ids or c_ids[-1] != eos_id)) else 0
        r_eos = 1 if (eos_id is not None and (not r_ids or r_ids[-1] != eos_id)) else 0
        total += min(len(p_ids) + len(c_ids) + c_eos, max_seq_len) + min(
            len(p_ids) + len(r_ids) + r_eos, max_seq_len
        )
    return total


def format_dpo_row(tokenizer: Any, row: dict[str, Any]) -> dict[str, str]:
    """Render a prepared DPO pair into (prompt, chosen, rejected) matching skippy's template."""
    prompt_msgs: list[dict[str, str]] = row["prompt_messages"]
    prompt = _apply_chat_template(tokenizer, prompt_msgs, add_generation_prompt=True)
    eos = getattr(tokenizer, "eos_token", None) or ""

    def _suffix(content: str) -> str:
        full = _apply_chat_template(
            tokenizer,
            [*prompt_msgs, {"role": "assistant", "content": content}],
            add_generation_prompt=False,
        )
        return full[len(prompt) :] if full.startswith(prompt) else content + eos

    return {
        "prompt": prompt,
        "chosen": _suffix(str(row["chosen"])),
        "rejected": _suffix(str(row["rejected"])),
    }


def run_dpo_training(
    *,
    base_model: str,
    model_revision: str | None = None,
    sft_adapter_dir: Path,
    dpo_file: Path,
    output_dir: Path,
    beta: float = 0.1,
    learning_rate: float = 1.5e-5,
    epochs: int = 2,
    batch_size: int = 1,
    grad_accum: int = 8,
    max_seq_len: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    import torch  # pyright: ignore[reportMissingImports]
    from datasets import load_dataset  # pyright: ignore[reportMissingImports]
    from peft import PeftModel  # pyright: ignore[reportMissingImports]
    from transformers import (  # pyright: ignore[reportMissingImports]
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from trl import DPOConfig, DPOTrainer  # pyright: ignore[reportMissingImports]

    output_dir.mkdir(parents=True, exist_ok=True)
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(sft_adapter_dir), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rev_kwargs: dict[str, Any] = {"revision": model_revision} if model_revision else {}
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant_config,
        device_map="auto",
        **rev_kwargs,
        **_pretrained_dtype_kwarg(AutoModelForCausalLM, compute_dtype),
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(sft_adapter_dir), is_trainable=True)

    raw_ds = load_dataset("json", data_files=str(dpo_file), split="train")
    mapped = raw_ds.map(
        lambda row: format_dpo_row(tokenizer, row),
        remove_columns=list(raw_ds.column_names),
    )

    def _fits(row: dict[str, str]) -> bool:
        p_len = len(tokenizer.encode(row["prompt"], add_special_tokens=False))
        c_len = len(tokenizer.encode(row["chosen"], add_special_tokens=False))
        r_len = len(tokenizer.encode(row["rejected"], add_special_tokens=False))
        return max(p_len + c_len, p_len + r_len) <= max_seq_len

    train_ds = mapped.filter(_fits)
    dropped = len(mapped) - len(train_ds)
    if len(train_ds) == 0:
        raise ValueError(f"all {len(mapped)} DPO rows exceeded max_seq_len={max_seq_len}")

    eff_batch = max(1, batch_size * grad_accum)
    total_steps = max(1, math.ceil(len(train_ds) / eff_batch) * epochs)
    warmup_steps = max(1, round(total_steps * 0.1))

    dpo_args = DPOConfig(
        output_dir=str(output_dir),
        beta=beta,
        learning_rate=learning_rate,
        weight_decay=0.01,
        max_grad_norm=1.0,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        max_length=max_seq_len,
        max_prompt_length=None,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=5,
        save_strategy="epoch",
        seed=seed,
        bf16=compute_dtype == torch.bfloat16,
        fp16=False,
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
                payload: dict[str, Any] = {"stage": "dpo", "completed": step}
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
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    train_out = trainer.train()
    wall_s = round(time.monotonic() - t0, 2)

    state_epoch = getattr(getattr(trainer, "state", None), "epoch", None)
    if (
        isinstance(state_epoch, (int, float))
        and not isinstance(state_epoch, bool)
        and math.isfinite(state_epoch)
        and state_epoch > 0
    ):
        final_epoch = float(state_epoch)
    else:
        metrics_epoch = (
            train_out.metrics.get("epoch", epochs)
            if isinstance(getattr(train_out, "metrics", None), dict)
            else epochs
        )
        final_epoch = (
            float(metrics_epoch)
            if isinstance(metrics_epoch, (int, float))
            and not isinstance(metrics_epoch, bool)
            and math.isfinite(metrics_epoch)
            and metrics_epoch > 0
            else float(epochs)
        )
    tokenized_rows = getattr(trainer, "train_dataset", None)
    epoch_tokens = count_dpo_epoch_tokens(
        tokenizer, tokenized_rows if tokenized_rows is not None else train_ds, max_seq_len
    )
    trained_tokens = round(epoch_tokens * final_epoch)
    tokens_per_sec = compute_tokens_per_sec(trained_tokens, wall_s)

    import shutil

    adapter_dir = output_dir / "adapter"
    tmp_adapter = output_dir / f".adapter.{os.getpid()}.tmp"
    if tmp_adapter.exists():
        shutil.rmtree(tmp_adapter)
    trainer.save_model(str(tmp_adapter))
    tokenizer.save_pretrained(str(tmp_adapter))
    (tmp_adapter / "adapter_complete.json").write_text(
        json.dumps({"stage": "dpo", "complete": True}) + "\n", encoding="utf-8"
    )
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    tmp_adapter.replace(adapter_dir)

    telemetry = {
        "base_model": base_model,
        "model_revision": model_revision,
        "sft_adapter_dir": str(sft_adapter_dir),
        "dpo_file": str(dpo_file),
        "dpo_file_sha256": sha256_file(dpo_file),
        "pairs_used": len(train_ds),
        "dropped_over_max_seq_len": dropped,
        "beta": beta,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "wall_seconds": wall_s,
        "trained_tokens": trained_tokens,
        "global_step": train_out.global_step,
        "training_loss": round(float(train_out.training_loss), 4),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    if tokens_per_sec is not None:
        telemetry["tokens_per_sec"] = tokens_per_sec
    (output_dir / "dpo_config.json").write_text(
        json.dumps(telemetry, indent=2) + "\n", encoding="utf-8"
    )
    return telemetry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded DPO refinement from #3298 MoA drafts")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--sft-adapter-dir", type=Path, required=True)
    parser.add_argument("--dpo-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", "--learning-rate", dest="lr", type=float, default=1.5e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    telemetry = run_dpo_training(
        base_model=args.base_model,
        model_revision=args.model_revision,
        sft_adapter_dir=args.sft_adapter_dir,
        dpo_file=args.dpo_file,
        output_dir=args.output_dir,
        beta=args.beta,
        learning_rate=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )
    print(json.dumps(telemetry, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
