# mesh-distill-plugin

Idle-GPU Mixture-of-Agents (MoA) distillation, deterministic execution verification, anti-regression gating, and bounded LoRA/DPO fine-tuning CLI and Mesh-LLM v3 plugin (`model-trainer.v1`).

## Layout

| Path | What lives here |
|---|---|
| `crates/distill-core/` | `#3298` `moa-turns.jsonl` parser, `--recover-verified-drafts`, `#3298` DPO pair mining, zero-leak guard, SHA-256 `bundle-manifest.json`, and atomic restart-safe `JobStore`. |
| `crates/distill-verify/` | Deterministic execution graders (in-memory read-only SQLite via `rusqlite`, sandboxed `jq`, CLI regex rubric, plain-text controls), style-vs-reasoning split, and pre-registered `GO / NO-GO` promotion gate. |
| `crates/distill-export/` | `skippy-quantize` & `llama.cpp` GGUF conversion/quantization plans, atomic model promotion/rollback, and sanitized Hugging Face dataset/model staging. |
| `crates/distill-plugin/` | Dual-mode standalone `mesh-distill` CLI and native Mesh-LLM v3 plugin (`local_inference_observation.v1` idle-GPU admission & process-group preemption for 0 MB idle VRAM, `plugin_status.v1`, MCP tools, SEP-2663 `tasks/*`, hardware `check`). |
| `workers/` | Process-isolated Python GPU trainer workers (`cuda-qlora` for 4-bit NF4 QLoRA SFT, `#3298` DPO, and materialized `lm_head.weight` SafeTensors fusion; `mlx-lora` for Apple Silicon unified memory) invoked via JSON job spec. |
| `benchmarks/gate0/` | Complete Gate 0 empirical suites (`v1`–`v4.1`), deterministic task generators, and active PyTorch/TRL/PEFT trainer modules (`train_lora.py`, `train_dpo.py`, `fuse_and_export.py`). |
| `xtask/` | Zero-dependency Rust task runner (`cargo xtask preflight`, `fmt`, `bump`, `test-rust`, `check-versions`, `check-loc`). |

## Conventions

- **Rust safety & lints:** Rust Edition 2024 (`rust-version = "1.99"`). Enforced via `[workspace.lints.rust]` and `[workspace.lints.clippy]` (`missing_docs`, `unreachable_pub`, `unsafe_op_in_unsafe_fn`, `clippy::pedantic`, `-D warnings`): no `.unwrap()` outside tests, no `bool` flags in public library APIs, and every `unsafe` block carries a `// SAFETY:` comment.
- **Version sync:** `Cargo.toml` and `plugin.toml` versions must match (`cargo xtask check-versions`).
- **Max 2,000 LoC per source file:** Enforced on `crates/`, `xtask/`, `workers/`, and `benchmarks/gate0/{src,tests}/` via `cargo xtask check-loc`.
- **Supply-chain policy:** Enforced unconditionally in CI via `deny.toml` (`cargo deny --locked check`); `cargo xtask preflight` also runs it when `cargo-deny` is on `PATH` (included in `nix develop`) and prints a warning if skipped.
- **Workarounds need links:** Every workaround comment must include an open `upstream: Owner/repo#123` or `tracking: Owner/repo#123` link. Never write closing keywords before external repo links.
- **Local builds:** Set `CARGO_TARGET_DIR=~/.cache/cargo-targets/mesh-distill-plugin` and run heavy builds at idle priority (`chrt --idle 0 ionice -c3 cargo ... -j 4`).
