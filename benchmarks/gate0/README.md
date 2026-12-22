# mesh-moa-distill

Reproducible Gate 0 distillation harness for [Mesh-LLM/mesh-llm#2575](https://github.com/Mesh-LLM/mesh-llm/issues/2575) (*"Distill network intelligence into the local model"*) and [#1923](https://github.com/Mesh-LLM/mesh-llm/issues/1923) (*bounded local LoRA fine-tuning*).

Consumes opt-in Mixture-of-Agents (MoA) committee turn logs written by `MESH_MOA_CAPTURE_PATH` ([Mesh-LLM/mesh-llm#3298](https://github.com/Mesh-LLM/mesh-llm/pull/3298), shipped in `mesh-llm v0.81.0+`), verifies teacher outputs and individual `#3298` worker `"drafts"` with deterministic execution graders (zero LLM-as-a-judge), trains bounded QLoRA SFT + `#3298` worker-draft DPO on small local student models (`Qwen3-1.7B` / `Qwen3-4B`), fuses to `Q4_K_M` GGUF with exact tensor parity, serves through unmodified `mesh-llm serve`, and evaluates against pre-registered Go/No-Go gates.

## Headline Result: Gate 0 **`GO`** (`4/4` Pre-Registered Gates Pass)

On the recurring 7-table fleet operations SQL suite (`prompts/fleet_sql_tasks.jsonl`: `50` strictly unseen multi-fixture SQLite eval tasks + `10` plain-text control tasks), distilling `146` execution-verified SFT turns + `118` `#3298` worker-draft DPO pairs into `Qwen/Qwen3-4B` (served as a `2.53 GiB` `Q4_K_M` GGUF through unmodified `mesh-llm serve` on an 8 GB NVIDIA Jetson Orin Nano):

- **Strict task success (`50` unseen SQLite evals, 3 fixtures each):** `1/50 (2.0%)` -> **`18/50 (36.0%, +34.0 pp, 18x Base)`** (`14/20 = 70%` on `eval-sql-01..20`, vs. Teacher's `16/20 = 80%`)
- **Reasoning score (`0–60`, zero format confound, Base already `40.0/40` on JSON):** `7.6` -> **`29.6 (+22.0)`**, closing **`63.2%`** of the gap to the 27B/35B Live Public-Mesh MoA Teacher (`42.4`)
- **Valid SQL rate:** `30.0%` -> **`72.0% (+42.0 pp)`** · **Hidden-fixture pass rate:** `6.0%` -> **`40.0% (+34.0 pp)`**
- **Local escalation rate:** `70.0%` -> **`28.0% (-42.0 pp)`**
- **Control retention (`10` plain-text tasks):** **`10/10 (100%)`** · **Grounding violations:** **`0.0%`**
- **Edge latency (`orin-nano`, `Q4_K_M`, `mesh-llm serve`):** **`14.84 s` p50** (`-470 ms` vs. Base `15.31 s`, **`1.77x` faster** than Live MoA Teacher `26.28 s`)
- **Training capture provenance:** Before [Mesh-LLM/mesh-llm#3316](https://github.com/Mesh-LLM/mesh-llm/pull/3316) shipped in `mesh-llm v0.81.0`, a public-mesh `first_answer_grace` early-cancellation quirk (`1500 ms` from dispatch canceling workers on all-big-tier committees) skipped synthesis on multi-second public turns, so v4/v4.1 training capture combined live public-mesh `#3298` turns with an unmodified `#3298` Rust private-gateway MoA pool over open-weight Qwen3 (`qwen3-14b`, `qwen3-32b`, `qwen3-235b-a22b-2507`). Held-out evaluation ran against the unmodified live public-mesh MoA teacher.
- **Training footprint (`max_seq_len=2048`, `0` rows/pairs dropped):** `3.63 GiB` peak VRAM (SFT, 560 s on L4) / `4.48 GiB` peak VRAM (DPO, 316 s on L4), within an 8 GB edge GPU budget.

## Complete 4-Round Gate 0 Progression (Honest `NO-GO` and `GO` History)

All four rounds are kept in the repository so both negative bounds and positive results are reproducible:

| Round | Task Suite (`prompts/`) | Grader | Student | Eval Strict Pass (Base -> Best) | Reasoning `0–60` (Base -> Best) | Control (`10`) | Verdict | Key `#2575` Finding |
| --- | --- | --- | --- | ---: | ---: | ---: | :---: | --- |
| **v1** | CLI-ops diagnosis (`tasks.jsonl`, 40 eval) | Deterministic regex | `Qwen3-1.7B` | `0/40 -> 3/40` (`+7.5 pp`) | `18.5 -> 23.5` (`+5.0`) | `9/10 -> 10/10` | `NO-GO` | Pure unfiltered MoA turns (`n=144`) beat strict oracle filtering (`n=38`) on every metric; 1.7B fit in `1.44 GiB` VRAM on `orin-nano`. |
| **v2** | 3-lang throwaway schemas (`exec_tasks.jsonl`, 45 eval: `jq`+`sql`+`py`) | Live execution (`jq`/SQLite/Python) | `Qwen3-4B` | `10/45 -> 9/45` (`-2.2 pp`) | `23.6 -> 24.0` (`+0.4`) | `10/10 -> 10/10` | `NO-GO` | Mixed-domain SFT improved `jq` (`0->2/15`) but regressed `sql` (`8->5/15`) -> proves `#2575` **requires** an automated held-out anti-regression gate. |
| **v3** | Cold-start `jq` `plan_first` (`jq_exec_tasks.jsonl`, 50 eval) | Live `jq` (3 fixtures) | `Qwen3-4B` | `0/50 -> 0/50` (`+0.0 pp`) | `0.0 -> 3.2` (`+3.2`) | `10/10 -> 10/10` | `NO-GO` | Establishes lower bound: `~100` text-SFT rows cannot teach an esoteric DSL from `0%` base syntax fluency (`valid_jq: 0% -> 10%`). |
| **v4** | Recurring 7-table Fleet SQL (`fleet_sql_tasks.jsonl`, 50 eval) | Read-only SQLite (3 fixtures) | `Qwen3-4B` (`seq=1024, r=8`) | `1/50 -> 9/50` (`+16.0 pp`) | `7.6 -> 19.2` (`+11.6`) | `10/10 -> 10/10` | **`GO`** | Recurring per-node schema + invariants unlocks real transfer; `#3298` draft recovery lifted verified SQL yield `+58%` (`78 -> 123`). |
| **v4.1** | Recurring 7-table Fleet SQL (`fleet_sql_tasks.jsonl`, 50 eval) | Read-only SQLite (3 fixtures) | `Qwen3-4B` (`seq=2048, r=16`) | **`1/50 -> 18/50` (`+34.0 pp`)** | **`7.6 -> 29.6` (`+22.0`)** | **`10/10 -> 10/10`** | **`GO`** | Eliminating `1024` truncation (`0` rows/pairs dropped) doubled pass rate (`9/50 -> 18/50`); `#3298` draft DPO beat SFT cleanly (`31W/4L/15T`). |

### Detailed v4 & v4.1 Evaluation Table (`mesh-llm serve` `Q4_K_M` on 8 GB Jetson Orin Nano)

Every local model was fused to BF16 SafeTensors with tied `lm_head.weight` materialized (preserving exact Qwen3 tensor counts: `311` on `1.7B`, `399` on `4B`, with `Q6_K` `output.weight`), converted/quantized to `Q4_K_M`, and served via unmodified `mesh-llm serve --local-model-only --ctx-size 4096 --parallel 1 --max-vram 4`:

| Model | Strict Pass (`50`) | `01–20` / `21–50` | Mean (`0–100`) | Style (`0–40`) | Reasoning (`0–60`) | Valid SQL | Hidden Pass | Escalation | Control (`10`) | Eval p50 | W/L/T vs Base | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Base `Qwen3-1.7B` | `0/50` (`0.0%`) | `0/20` / `0/30` | `39.2` | `39.2` | `0.0` | `0.0%` | `0.0%` | `100.0%` | `9/10` | `5.18 s` | - | - |
| `1.7B-v4-sft` (`1024, r=8`) | `1/50` (`2.0%`) | `1/20` / `0/30` | `40.8` | `35.2` | `5.6` (`+5.6`) | `22.0%` | `4.0%` | `78.0%` | `9/10` | `5.52 s` | - | `NO-GO` |
| **Base `Qwen3-4B`** | `1/50` (`2.0%`) | `1/20` / `0/30` | `47.6` | `40.0` | `7.6` | `30.0%` | `6.0%` | `70.0%` | `10/10` | `15.31 s` | - | - |
| `4B-v4-sft` (`1024, r=8, 118` rows) | `9/50` (`18.0%`) | `8/20` / `1/30` | `58.8` | `40.0` | `18.8` (`+11.2`) | `58.0%` | `18.0%` | `42.0%` | `10/10` | `14.18 s` | `25/8/17` | **`GO`** |
| `4B-v4-dpo` (`1024, 75` pairs) | `9/50` (`18.0%`) | `8/20` / `1/30` | `59.2` | `40.0` | `19.2` (`+11.6`) | `58.0%` | `20.0%` | `42.0%` | `10/10` | `14.98 s` | `24/8/18` | **`GO`** |
| **`4B-v4.1-sft`** (`2048, r=16, 146` rows) | **`18/50` (`36.0%`)** | `13/20` / **`5/30`** | `68.0` | `40.0` | `28.0` (`+20.4`) | `68.0%` | `36.0%` | `32.0%` | `10/10` | `15.57 s` | `28/4/18` | **`GO`** |
| **`4B-v4.1-dpo`** (`2048, 118` pairs) | **`18/50` (`36.0%`)** | **`14/20` (`70%`)** / `4/30` | **`69.6`** | **`40.0`** | **`29.6` (`+22.0`)** | **`72.0%`** | **`40.0%`** | **`28.0%`** | **`10/10`** | **`14.84 s`** | **`31/4/15`** | **`GO`** |
| **Live Public-Mesh MoA Teacher** | `29/50` (`58.0%`) | `16/20` / `13/30` | `77.6` | `35.2` | `42.4` | `84.0%` | `64.0%` | `20.0%` | `10/10` | `26.28 s` | - | - |

## Architectural Findings for `#2575`, `#3298`, and `#1923`

1. **Capturing `#3298` worker `"drafts"` paid off twice:**
   - `--recover-verified-drafts` promoted execution-verified worker drafts whenever the reducer missed, lifting verified SQL training yield **`+58%`** (`78 -> 123` SQL rows + `23` replay = `146` SFT rows, `39` recovered from worker drafts).
   - Extracting `(verified_winner, lower_scoring_worker_draft)` pairs directly from `#3298`'s `"drafts"` array gave `118` natural on-policy preference pairs; 1 epoch of gentle DPO (`beta=0.25, lr=5e-6`) outperformed SFT on both `v4` and `v4.1` (`reasoning: 28.0 -> 29.6`, `valid_sql: 68% -> 72%`, `hidden_pass: 36% -> 40%`, `escalation: 32% -> 28%`, `31W/4L/15T` vs. `28W/4L/18T`) with `10/10` control preserved.
2. **Eliminating `max_seq_len=1024` truncation doubled pass rate (`9/50 -> 18/50`):**
   - Keeping all `146/146` SFT rows and `118/118` DPO pairs at `max_seq_len=2048` (`lora_r=16, lora_alpha=32`) lifted harder multi-CTE `eval-sql-21..50` passes from `1/30` to `4–5/30` while peaking at `3.63 GiB` (SFT) and `4.48 GiB` (DPO) VRAM.
3. **Automated held-out anti-regression gates are non-negotiable:**
   - Round `v2` proved SFT can silently degrade a strong skill (`sql: 8/15 -> 5/15`) while improving another (`jq: 0/15 -> 2/15`). Every `#2575` promotion pipeline should enforce pre-registered Go/No-Go gates: `reasoning_gain >= +8.0`, `strict_pass_gain >= +15.0 pp`, `control_delta >= 0.0 pp`, `grounding_delta <= 0.0 pp`.
4. **Qwen3 chat template & tied `lm_head.weight` export parity:**
   - `mesh-llm serve` disables Qwen3 `<think>` by default; matching `enable_thinking=False` during SFT/DPO avoids train/serve mismatch.
   - `PeftModel.merge_and_unload().save_pretrained()` omits tied `lm_head.weight` from SafeTensors; `fuse_and_export.py` materializes it before GGUF conversion so `output.weight` keeps `Q6_K` and exact tensor parity (`311` on `1.7B`, `399` on `4B`).
   - *Export note:* `fuse_and_export.py` supports `skippy-quantize` natively; for the v4.1 Colab-to-Orin runs above, BF16 GGUF conversion and `Q4_K_M` quantization ran via `llama.cpp` (`convert_hf_to_gguf.py` + `llama-quantize`) and the resulting GGUF was served directly through unmodified `mesh-llm serve`.

## Repository Layout

- `src/mesh_moa_distill/`: PyTorch/PEFT/TRL CUDA trainers and SafeTensors fusion helpers (`train_lora.py`, `train_dpo.py`, `fuse_and_export.py`). Capture preparation, execution grading, Go/No-Go gating, and Hugging Face staging live in the workspace Rust crates (`crates/distill-*`).
- `prompts/`: frozen benchmark suites (`tasks.jsonl` v1, `exec_tasks.jsonl` v2, `jq_exec_tasks.jsonl` v3, `fleet_sql_tasks.jsonl` v4/v4.1).
- `scripts/`: deterministic benchmark generators (`build_exec_tasks.py`, `build_jq_v3_tasks.py`, `build_fleet_sql_v4_tasks.py`).
- `tests/`: unit tests for the active Python CUDA/MLX workers and trainer helpers (`test_pipeline.py`, `test_mlx_worker.py`); full execution-verification, preparation, export, and promotion tests run in Rust (`cargo test --workspace` + `mesh-distill verify-suite`).

## Quickstart & Reproducibility

```bash
# 0. Run Rust benchmark suite verification and Python worker/trainer checks
mesh-distill verify-suite --tasks prompts/fleet_sql_tasks.jsonl
PYTHONPATH=src python3 -m unittest discover -s tests -v
ruff check src tests
ruff format --check src tests
pyright src tests
mypy --strict src

# 1. Start mesh-llm with #3298 opt-in MoA turn capture
MESH_MOA_CAPTURE_PATH=data/raw/moa-turns.jsonl \
  mesh-llm client --headless --auto --port 9337

# 2. Submit train + train_replay benchmark tasks (with system prompts) through the capturing endpoint
mesh-distill grade \
  --base-url http://127.0.0.1:9337/v1 \
  --model auto \
  --tasks prompts/fleet_sql_tasks.jsonl \
  --splits train,train_replay \
  --out results/teacher-train-capture.json

# 3. Execution-verify finals + recover verified #3298 worker drafts -> SFT + DPO datasets
mesh-distill prepare \
  --capture data/raw/moa-turns.jsonl \
  --tasks prompts/fleet_sql_tasks.jsonl \
  --out-dir data/prepared \
  --min-drafts 2 \
  --recover-verified-drafts

# 4. Stage 1 QLoRA SFT (install .[train])
PYTHONPATH=src python3 -m mesh_moa_distill.train_lora \
  --model Qwen/Qwen3-4B \
  --preset cloud-24gb \
  --max-seq-len 2048 \
  --lora-r 16 \
  --lora-alpha 32 \
  --learning-rate 7e-5 \
  --epochs 4 \
  --train-file data/prepared/train_sft.jsonl \
  --output-dir artifacts/v41-sft

# 5. Stage 2 bounded DPO on #3298 worker-draft preference pairs
PYTHONPATH=src python3 -m mesh_moa_distill.train_dpo \
  --base-model Qwen/Qwen3-4B \
  --sft-adapter-dir artifacts/v41-sft/adapter \
  --dpo-file data/prepared/train_dpo.jsonl \
  --output-dir artifacts/v41-dpo \
  --max-seq-len 2048 \
  --beta 0.25 \
  --learning-rate 5e-6 \
  --epochs 1

# 6. Fuse LoRA -> BF16 SafeTensors (tied lm_head materialized) -> Q4_K_M GGUF
PYTHONPATH=src python3 -m mesh_moa_distill.fuse_and_export \
  --base-model Qwen/Qwen3-4B \
  --adapter-dir artifacts/v41-dpo/adapter \
  --work-dir artifacts/v41-export \
  --quant-type Q4_K_M

# 7. Evaluate Base vs. Tuned vs. MoA Teacher through real mesh-llm serve & print Go/No-Go verdict
mesh-distill grade \
  --base-url http://127.0.0.1:9338/v1 \
  --model Qwen3-4B-v41-dpo \
  --tasks prompts/fleet_sql_tasks.jsonl \
  --splits eval,control \
  --out results/v41-tuned-dpo.json

mesh-distill compare results/base-4b.json results/v41-tuned-dpo.json \
  --teacher results/teacher-moa.json
```

## License

[Apache-2.0](../../LICENSE)
