# mesh-distill-plugin

Idle-GPU Mixture-of-Agents (MoA) distillation engine, deterministic execution verifier, anti-regression promotion gate, and [Mesh-LLM](https://github.com/Mesh-LLM/mesh-llm) v3 plugin (`model-trainer.v1`).

Distills verified network intelligence captured via `MESH_MOA_CAPTURE_PATH` ([Mesh-LLM/mesh-llm#3298](https://github.com/Mesh-LLM/mesh-llm/pull/3298), shipped in `mesh-llm v0.81.0+`) into small node-local `Q4_K_M` GGUF models for [Mesh-LLM/mesh-llm#2575](https://github.com/Mesh-LLM/mesh-llm/issues/2575) and [#1923](https://github.com/Mesh-LLM/mesh-llm/issues/1923), with **0 MB idle GPU VRAM**, instant **`local_inference_observation.v1` process-group preemption** when local inference arrives, deterministic execution verification (`rusqlite` read-only SQLite, sandboxed `jq`, CLI rubrics), `#3298` worker-draft DPO mining, and a mandatory pre-registered **`GO / NO-GO` promotion gate**.

## Gate 0 Empirical Result: **`GO`** (`4/4` Pre-Registered Gates Pass)

Evaluated end-to-end through **unmodified `mesh-llm serve`** (`Q4_K_M`, `2.53 GiB`, 399 tensors) on an **8 GB NVIDIA Jetson Orin Nano** against a **50-task strictly unseen 3-fixture SQLite fleet operations benchmark + 10 plain-text control tasks** ([benchmarks/gate0/](benchmarks/gate0/README.md)):

| Model (`mesh-llm serve` `Q4_K_M` on Orin Nano) | Strict Pass (`50`) | `01–20` / `21–50` | Style (`0–40`) | Reasoning (`0–60`) | Valid SQL | Hidden Pass | Escalation | Control (`10`) | Eval p50 | W/L/T vs Base | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Base `Qwen3-1.7B` | `0/50` (`0.0%`) | `0/20` / `0/30` | `39.2` | `0.0` | `0.0%` | `0.0%` | `100.0%` | `9/10` | `5.18 s` | - | - |
| `1.7B-v4-sft` (`1024, r=8`) | `1/50` (`2.0%`) | `1/20` / `0/30` | `35.2` | `5.6` (`+5.6`) | `22.0%` | `4.0%` | `78.0%` | `9/10` | `5.52 s` | - | `NO-GO` |
| **Base `Qwen3-4B`** | `1/50` (`2.0%`) | `1/20` / `0/30` | `40.0` | `7.6` | `30.0%` | `6.0%` | `70.0%` | `10/10` | `15.31 s` | - | - |
| `4B-v4-sft` (`1024, r=8, 118` rows) | `9/50` (`18.0%`) | `8/20` / `1/30` | `40.0` | `18.8` (`+11.2`) | `58.0%` | `18.0%` | `42.0%` | `10/10` | `14.18 s` | `25/8/17` | **`GO`** |
| `4B-v4-dpo` (`1024, 75` pairs) | `9/50` (`18.0%`) | `8/20` / `1/30` | `40.0` | `19.2` (`+11.6`) | `58.0%` | `20.0%` | `42.0%` | `10/10` | `14.98 s` | `24/8/18` | **`GO`** |
| **`4B-v4.1-sft`** (`2048, r=16, 146` rows) | **`18/50` (`36.0%`)** | `13/20` / **`5/30`** | `40.0` | `28.0` (`+20.4`) | `68.0%` | `36.0%` | `32.0%` | `10/10` | `15.57 s` | `28/4/18` | **`GO`** |
| **`4B-v4.1-dpo`** (`2048, 118` pairs) | **`18/50` (`36.0%`)** | **`14/20` (`70%`)** / `4/30` | **`40.0`** | **`29.6` (`+22.0`)** | **`72.0%`** | **`40.0%`** | **`28.0%`** | **`10/10`** | **`14.84 s`** | **`31/4/15`** | **`GO`** |
| **Live Public-Mesh MoA Teacher** | `29/50` (`58.0%`) | `16/20` / `13/30` | `35.2` | `42.4` | `84.0%` | `64.0%` | `20.0%` | `10/10` | `26.28 s` | - | - |

- **`18x` strict task success** (`1/50 -> 18/50`, `31W / 4L / 15T`, two-sided sign test `p < 4e-6`), closing **`63.2%`** of the reasoning gap to the live 27B/35B public-mesh MoA teacher at **`1.77x` lower p50 latency** (`14.84 s` vs. `26.28 s`) with **`10/10` control retention** and **`0.0%` grounding violations**.
- Full 4-round progression (including honest `NO-GO` bounds in `v1` CLI regex, `v2` 3-language regression proof, and `v3` cold-start `jq`): [benchmarks/gate0/README.md](benchmarks/gate0/README.md).
- *Capture provenance note:* Before [Mesh-LLM/mesh-llm#3316](https://github.com/Mesh-LLM/mesh-llm/pull/3316) shipped in `mesh-llm v0.81.0`, a public-mesh `first_answer_grace` early-cancellation quirk (`1500 ms` from dispatch canceling workers on all-big-tier committees) skipped synthesis on multi-second public turns, so v4/v4.1 training capture combined live public-mesh `#3298` turns with an unmodified `#3298` Rust private-gateway MoA pool over open-weight Qwen3 (`qwen3-14b`, `qwen3-32b`, `qwen3-235b-a22b-2507`). Held-out evaluation ran against the unmodified live public-mesh MoA teacher.

## Architecture (`layerstream` Coordinator Pattern)

- **Rust Control Plane & Verifier (~10–15 MiB idle RSS, 0 MB GPU memory):**
  - `crates/distill-core`: `#3298` `moa-turns.jsonl` ingestion (both benchmark-suite and `--open-traffic` modes), pure-Rust direct consented JSONL normalization (`ingest`: `chat`/`tools`/`completions`/`text` with train/val/test SHA-256s), deterministic credential/secret redaction (`--secret-policy redact|drop|off`, optional `--redact-emails`), writer-coordinated `capture inspect` / `capture prune`, typed recipes (`sft-lora`, `sft-dpo-lora`), `--recover-verified-drafts` (`+58%` verified yield in Gate 0), `#3298` worker-draft DPO preference mining, closed-world prompt leak guard, and atomic (`temp + fsync + rename`) restart-safe `JobStore`.
  - `crates/distill-verify`: In-memory read-only SQLite execution grader (`rusqlite`, `PRAGMA query_only = ON`), sandboxed `jq` runner, CLI regex & plain-text control graders, open-traffic JSON-Schema / `OpenAI` `tools` / multi-draft consensus verifier, and pre-registered `#2575` `GO / NO-GO` gate.
  - `crates/distill-export`: `skippy-quantize` and `llama.cpp` GGUF export plans, pure-Rust immutable `#1923` `bundle-manifest.json` assembly (model/tokenizer/data hashes, trainer versions, peak memory/temp/power telemetry, licenses), gate-enforced atomic `promote` / `rollback` / `slot status` SHA-256 inspection, and host-path-free Hugging Face Dataset/Model staging.
  - `crates/distill-plugin`: Dual-mode standalone `mesh-distill` CLI and native Mesh-LLM v3 plugin (`model-trainer.v1`) with optional post-training `ExportingGguf -> EvaluatingGate -> Promoted` automation, `job promote`, bounded per-job `job logs`, and pure-Rust thermal (`max_temp_celsius`), free-disk (`min_free_disk_gib`), board-power (`max_power_mw`), and wall-time (`max_wall_secs`) admission/watchdog guardrails.
- **Instant Inference Preemption, Idle Auto-Resume & Multi-Backend Workers (`CUDA` + Apple Silicon `MLX`):**
  - Subscribes to Mesh-LLM's `local_inference_observation.v1` stream.
  - Spawns GPU training (`workers/cuda-qlora/worker.py` on Linux/Windows CUDA, or `workers/mlx-lora/worker.py` on `macos-aarch64` Apple Silicon unified memory) inside a dedicated process group. The instant local inference begins, `TrainerSupervisor` terminates the worker group and reaps it synchronously so the OS kernel reclaims **100%** of VRAM / Metal unified memory (`JobPhase::Preempted`), then automatically resumes `Preempted` jobs once inference stays quiet for `auto_resume_idle_secs`.

## Usage with Mesh-LLM

Install the prebuilt release archive directly with `mesh-llm` (`v0.81.0+`):

```bash
mesh-llm plugins install kleinbem/mesh-distill-plugin
```

Bootstrap the isolated Python training venv (auto-detected by `mesh-distill`) and generate the `~/.mesh-llm/config.toml` stanza:

```bash
mesh-distill setup-worker      # installs CUDA (torch/peft/trl/bitsandbytes) or Apple Silicon mlx-lm
mesh-distill init-config       # prints [[plugin]] with allow_inference_observation = true & XDG jobs_dir
```

Example `~/.mesh-llm/config.toml` stanza (all `21` plugin operations — `status`, `check`, `prepare`, `ingest_dataset`, `capture_inspect`, `capture_prune`, `plan_job`, `job_status`, `list_jobs`, `run_job`, `cancel_job`, `job_logs`, `promote_job`, `compare`, `grade`, `export_plan`, `promote`, `rollback`, `slot_status`, `verify_bundle`, `distill` — are then callable via `mesh-llm plugins call mesh-distill <op>`, and live state including `job_counts`, `promoted_slot`, `board_temp_celsius`, and resource guardrails is published to `GET /api/status` via `plugin_status.v1`):

```toml
[[plugin]]
name = "mesh-distill"
enabled = true
allow_inference_observation = true

[plugin.settings]
jobs_dir = "/var/lib/mesh-llm/distill-jobs"
preempt_on_inference = true
auto_resume_idle_secs = 90
max_temp_celsius = 82
min_free_disk_gib = 8
max_wall_secs = 7200
```

> **Upgrading from `v0.1.x` / `v0.2.x`:** Default job and promotion state now lives under `$XDG_STATE_HOME/mesh-distill/{jobs,promoted}` (or OS equivalent) instead of `./.mesh-distill/{jobs,promoted}` so daemons with read-only working directories work out of the box. If you have existing jobs or promoted slots in `./.mesh-distill`, pass `--jobs-dir ./.mesh-distill/jobs` / `--slot-dir ./.mesh-distill/promoted` or move them to the XDG state path.

## Standalone CLI

```bash
# 1. Hardware, Jetson INA3221 power-rail, ML packages, and toolchain preflight
mesh-distill check

# 2. Execution-verify all reference solutions in the v4.1 SQLite benchmark suite
mesh-distill verify-suite --tasks benchmarks/gate0/prompts/fleet_sql_tasks.jsonl

# 3. Inspect/prune #3298 captures, then ingest with secret redaction -> SFT + DPO datasets
#    (pass --open-traffic for live JSON-Schema / OpenAI tool-call turns without a training tasks.jsonl)
mesh-distill capture inspect data/raw/moa-turns.jsonl
mesh-distill capture prune data/raw/moa-turns.jsonl --max-age-days 30 --drop-secrets --dry-run  # preview
mesh-distill capture prune data/raw/moa-turns.jsonl --max-age-days 30 --drop-secrets            # apply in place
mesh-distill prepare \
  --capture data/raw/moa-turns.jsonl \
  --tasks benchmarks/gate0/prompts/fleet_sql_tasks.jsonl \
  --out-dir data/prepared \
  --min-drafts 2 \
  --recover-verified-drafts \
  --secret-policy redact

# 4. Plan and run an isolated bounded QLoRA/MLX LoRA + #3298 DPO job
#    (or ingest direct consented chat/tools/completions/text JSONL with `mesh-distill ingest`)
mesh-distill job plan \
  --base-model Qwen/Qwen3-4B \
  --recipe sft-dpo-lora \
  --train-sft data/prepared/train_sft.jsonl \
  --train-dpo data/prepared/train_dpo.jsonl \
  --output-dir artifacts/v41 \
  --checkpoint-interval-steps 25 \
  --max-wall-secs 7200 \
  --export-gguf
mesh-distill job run <job-id>

# 5. Evaluate Base vs. Tuned through real mesh-llm serve & enforce Go/No-Go promotion
#    (first grade the unmodified baseline to results/base.json, and optionally teacher to results/teacher.json)
mesh-distill grade \
  --base-url http://127.0.0.1:9337/v1 \
  --model Qwen3-4B-base \
  --tasks benchmarks/gate0/prompts/fleet_sql_tasks.jsonl \
  --out results/base.json

mesh-distill grade \
  --base-url http://127.0.0.1:9338/v1 \
  --model Qwen3-4B-v41-dpo \
  --model-gguf artifacts/v41/export/gguf/Qwen3-4B-<job-id>-MoA-Distill-Q4_K_M.gguf \
  --tasks benchmarks/gate0/prompts/fleet_sql_tasks.jsonl \
  --out results/tuned.json

mesh-distill compare results/base.json results/tuned.json  # optional --min-slice-count N
mesh-distill job promote <job-id> \
  --base-report results/base.json \
  --tuned-report results/tuned.json
mesh-distill slot status
mesh-distill bundle verify artifacts/v41
mesh-distill job logs <job-id> --lines 100

# Or run the whole capture -> yield gate -> train -> export -> bundle verify loop in one command:
mesh-distill distill \
  --capture data/raw/moa-turns.jsonl \
  --tasks benchmarks/gate0/prompts/fleet_sql_tasks.jsonl \
  --work-dir distill-run \
  --recover-verified-drafts \
  --min-examples 10 \
  --export-gguf \
  --dry-run            # omit --dry-run to launch training and verify bundle-manifest.json
```

## Build & Verify

Requires a standard Rust stable toolchain (`cargo`), plus Python 3.11+ and `jq` on `PATH` for the execution-verified Python and `jq` benchmark graders (SQLite is compiled in via bundled `rusqlite`; Nix users can optionally enter `nix develop`):

```bash
cargo build --locked --release
cargo test --workspace --locked
cargo xtask preflight
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for local checks, conventions, and pull request guidelines.

## License

[Apache-2.0](LICENSE)
