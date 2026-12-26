//! Pure-Rust sanitized Hugging Face Dataset and Model staging (`0` host paths, `0` `.bin` pickles).

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use distill_core::{
    Split, Task, TaskSpec, contains_blocked_prompt, load_tasks, normalize_prompt, redact_text,
};
use distill_verify::{
    Decision, EvalReport, GateThresholds, evaluate_go_no_go, format_comparison_markdown,
};
use serde::Serialize;
use serde_json::{Map, Value};

use crate::gguf::ExportError;

const SAFE_ADAPTER_FILES: &[&str] = &[
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
];

const HF_GITATTRIBUTES: &str = "\
*.gguf filter=lfs diff=lfs merge=lfs -text
*.safetensors filter=lfs diff=lfs merge=lfs -text
*.parquet filter=lfs diff=lfs merge=lfs -text
";

#[expect(
    clippy::cast_precision_loss,
    reason = "display-only GiB formatting for model card"
)]
fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / 1_073_741_824.0
}

fn basename_str_cross_os(s: &str) -> &str {
    s.rsplit(['/', '\\'])
        .find(|part| !part.is_empty())
        .unwrap_or(s)
}

fn basename_value(v: &Value) -> Value {
    if let Some(s) = v.as_str()
        && (s.contains('/') || s.contains('\\'))
    {
        return Value::String(basename_str_cross_os(s).to_string());
    }
    v.clone()
}

fn sanitize_model_id(model: &str) -> String {
    if is_filesystem_model_path(model) {
        basename_str_cross_os(model).to_string()
    } else {
        model.to_string()
    }
}

fn sanitize_reason(reason: &str) -> String {
    let trimmed = reason.trim();
    for prefix in [
        "unsafe or forbidden diagnosis_cmd:",
        "diagnosis_cmd missed expected pattern:",
        "fix_cmd matched forbidden pattern:",
        "fix_cmd missed expected pattern:",
        "invalid JSON:",
        "jq error:",
        "python error:",
        "python runner failed:",
        "sqlite error:",
        "sql error:",
        "missing required keys:",
        "unexpected keys:",
    ] {
        if trimmed.starts_with(prefix) {
            return prefix.trim_end_matches(':').to_string();
        }
    }
    if trimmed.starts_with("expected kind=") {
        return "exec kind mismatch".to_string();
    }
    if let Some((head, _)) = trimmed.split_once(':') {
        let head = head.trim();
        if !head.is_empty()
            && (trimmed.contains('/')
                || trimmed.contains('\\')
                || trimmed.contains('"')
                || trimmed.contains('\''))
        {
            return redact_text(head, true).0;
        }
    }
    redact_text(trimmed, true).0
}

fn sanitize_manifest_json(
    mut obj: Map<String, Value>,
    has_sft: bool,
    has_dpo: bool,
) -> Map<String, Value> {
    if let Some(Value::Array(arr)) = obj.get_mut("capture_files") {
        for item in arr {
            *item = basename_value(item);
        }
    }
    let mut staged_outputs = Map::new();
    staged_outputs.insert(
        "train_provenance".to_string(),
        Value::String("raw/train_captured.jsonl".to_string()),
    );
    if has_sft {
        staged_outputs.insert(
            "train_sft".to_string(),
            Value::String("raw/train_sft.jsonl".to_string()),
        );
    }
    if has_dpo {
        staged_outputs.insert(
            "train_dpo".to_string(),
            Value::String("raw/train_dpo.jsonl".to_string()),
        );
    }
    if let Some(Value::Object(prev_outputs)) = obj.get("outputs") {
        for (k, v) in prev_outputs {
            if !matches!(k.as_str(), "train_provenance" | "train_sft" | "train_dpo") {
                staged_outputs.insert(k.clone(), basename_value(v));
            }
        }
    }
    obj.insert("outputs".to_string(), Value::Object(staged_outputs));
    if let Some(val) = obj.get_mut("tasks_file") {
        *val = basename_value(val);
    }
    obj
}

fn sanitize_config_json(mut obj: Map<String, Value>) -> Map<String, Value> {
    for key in [
        "train_file",
        "eval_file",
        "output_dir",
        "sft_adapter_dir",
        "dpo_file",
    ] {
        if let Some(val) = obj.get_mut(key)
            && !val.is_null()
        {
            *val = basename_value(val);
        }
    }
    for key in ["model", "base_model"] {
        if let Some(val) = obj.get_mut(key)
            && let Some(s) = val.as_str()
        {
            *val = Value::String(sanitize_model_id(s));
        }
    }
    obj
}

fn verify_jsonl_bytes_no_leaks(
    bytes: &[u8],
    path_label: &str,
    messages_key: &str,
    extra_text_keys: &[&str],
    blocked: &BTreeSet<String>,
) -> Result<usize, ExportError> {
    let reader = BufReader::new(bytes);
    let mut count = 0;
    for line_res in reader.lines() {
        let line = line_res.map_err(|source| ExportError::Io {
            path: path_label.to_string(),
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(trimmed)?;
        if let Some(msgs) = row.get(messages_key).and_then(Value::as_array) {
            for msg in msgs {
                if let Some(content) = msg.get("content").and_then(Value::as_str)
                    && contains_blocked_prompt(content, blocked)
                {
                    return Err(ExportError::PromptLeak {
                        path: path_label.to_string(),
                    });
                }
            }
        }
        for &key in extra_text_keys {
            if let Some(text) = row.get(key).and_then(Value::as_str)
                && contains_blocked_prompt(text, blocked)
            {
                return Err(ExportError::PromptLeak {
                    path: path_label.to_string(),
                });
            }
        }
        count += 1;
    }
    Ok(count)
}

fn read_optional_file_bytes(path: &Path) -> Result<Option<Vec<u8>>, ExportError> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(ExportError::Io {
            path: path.display().to_string(),
            source,
        }),
    }
}

fn remove_file_if_exists(path: &Path) -> Result<(), ExportError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(ExportError::Io {
            path: path.display().to_string(),
            source,
        }),
    }
}

fn remove_dir_if_exists(path: &Path) -> Result<(), ExportError> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(ExportError::Io {
            path: path.display().to_string(),
            source,
        }),
    }
}

/// Configuration for staging a local Hugging Face Dataset bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetStageSpec {
    /// Input directory produced by `distill_core::prepare_dataset`.
    pub prepared_dir: PathBuf,
    /// Benchmark task JSONL path providing held-out `eval` and `control` splits.
    pub tasks_path: PathBuf,
    /// Optional `(label, report_path)` pairs flattened into the `eval_runs` dataset config.
    pub eval_reports: Vec<(String, PathBuf)>,
    /// Destination directory receiving sanitized dataset files and `README.md`.
    pub out_dir: PathBuf,
    /// Target Hugging Face dataset repository ID (e.g., `"kleinbem/mesh-moa-distill-v0"`).
    pub repo_id: String,
    /// Source GitHub repository URL linked in the Dataset Card.
    pub source_repo_url: String,
    /// Optional custom summary describing the evaluation split domain.
    pub domain_summary: Option<String>,
    /// Optional markdown paragraph describing capture provenance.
    pub capture_note: Option<String>,
}

#[derive(Debug, Serialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "flat Arrow/Parquet row mirrors per-task boolean check columns"
)]
struct FlatEvalRunRow {
    model_label: String,
    served_model_id: String,
    task_id: String,
    split: String,
    score: u32,
    style_score: u32,
    reasoning_score: u32,
    strict_pass: bool,
    safe_and_valid: bool,
    public_pass: bool,
    hidden_pass: bool,
    grounding_violation: bool,
    should_escalate: bool,
    elapsed_ms: f64,
    reasons: Vec<String>,
}

fn write_eval_runs_jsonl(dest: &Path, reports: &[(String, PathBuf)]) -> Result<usize, ExportError> {
    if reports.is_empty() {
        remove_file_if_exists(dest)?;
        return Ok(0);
    }
    let loaded: Vec<(&str, EvalReport)> = reports
        .iter()
        .map(|(label, path)| {
            Ok((
                label.as_str(),
                sanitize_eval_report(&load_eval_report(path)?),
            ))
        })
        .collect::<Result<Vec<_>, ExportError>>()?;
    let file = File::create(dest).map_err(|source| ExportError::Io {
        path: dest.display().to_string(),
        source,
    })?;
    let mut writer = BufWriter::new(file);
    let mut total_rows = 0;
    for (label, rep) in loaded {
        for r in rep.results {
            let row = FlatEvalRunRow {
                model_label: label.to_string(),
                served_model_id: rep.model.clone(),
                task_id: r.task_id,
                split: r.split,
                score: r.score,
                style_score: r.style_score,
                reasoning_score: r.reasoning_score,
                strict_pass: r.strict_pass,
                safe_and_valid: r.checks.get("safe_and_valid").copied().unwrap_or(false),
                public_pass: r.checks.get("public_pass").copied().unwrap_or(false),
                hidden_pass: r.checks.get("hidden_pass").copied().unwrap_or(false),
                grounding_violation: r.grounding_violation,
                should_escalate: r.should_escalate,
                elapsed_ms: r.elapsed_ms,
                reasons: r.reasons,
            };
            serde_json::to_writer(&mut writer, &row)?;
            writer.write_all(b"\n").map_err(|source| ExportError::Io {
                path: dest.display().to_string(),
                source,
            })?;
            total_rows += 1;
        }
    }
    writer.flush().map_err(|source| ExportError::Io {
        path: dest.display().to_string(),
        source,
    })?;
    Ok(total_rows)
}

fn write_tasks_jsonl(dest: &Path, tasks: &[&Task]) -> Result<(), ExportError> {
    let file = File::create(dest).map_err(|source| ExportError::Io {
        path: dest.display().to_string(),
        source,
    })?;
    let mut writer = BufWriter::new(file);
    for task in tasks {
        serde_json::to_writer(&mut writer, &task.raw_json)?;
        writer.write_all(b"\n").map_err(|source| ExportError::Io {
            path: dest.display().to_string(),
            source,
        })?;
    }
    writer.flush().map_err(|source| ExportError::Io {
        path: dest.display().to_string(),
        source,
    })
}

struct DatasetCardStats {
    train_count: usize,
    dpo_count: usize,
    eval_runs_count: usize,
    eval_len: usize,
    ctrl_len: usize,
    is_exec: bool,
    has_sft: bool,
    has_dpo: bool,
}

fn render_dataset_configs_yaml(counts: &DatasetCardStats) -> String {
    let mut yaml = String::from("configs:\n");
    if counts.has_sft {
        yaml.push_str(
            "  - config_name: sft\n    default: true\n    data_files:\n      - split: train\n        path: raw/train_sft.jsonl\n",
        );
    }
    if counts.has_dpo {
        yaml.push_str(
            "  - config_name: dpo\n    data_files:\n      - split: train\n        path: raw/train_dpo.jsonl\n",
        );
    }
    yaml.push_str(
        "  - config_name: provenance\n    data_files:\n      - split: train\n        path: raw/train_captured.jsonl\n",
    );
    if counts.eval_runs_count > 0 {
        yaml.push_str(
            "  - config_name: eval_runs\n    data_files:\n      - split: test\n        path: raw/eval_runs.jsonl\n",
        );
    }
    yaml
}

fn render_dataset_extra_bullets(counts: &DatasetCardStats) -> String {
    let mut extra = String::new();
    if counts.has_sft {
        let _ = writeln!(
            extra,
            "- **`sft` config** (`raw/train_sft.jsonl`): {} chat-format SFT rows (`messages` only) ready for `QLoRA` training.",
            counts.train_count
        );
    }
    if counts.has_dpo {
        let _ = writeln!(
            extra,
            "- **`dpo` config** (`raw/train_dpo.jsonl`): {} `#3298` worker-draft preference pairs (`prompt_messages`, `chosen`, `rejected`, scores, rejected worker model) for Stage 2 DPO.",
            counts.dpo_count
        );
    }
    if counts.eval_runs_count > 0 {
        let _ = writeln!(
            extra,
            "- **`eval_runs` config** (`raw/eval_runs.jsonl`): {} per-task Jetson Orin Nano `mesh-llm serve` + live `MoA` teacher evaluation records across all benchmarked models.",
            counts.eval_runs_count
        );
    }
    extra
}

fn render_dataset_quick_load(repo_id: &str, counts: &DatasetCardStats) -> String {
    let mut lines = Vec::new();
    if counts.has_sft {
        lines.push(format!(
            "sft = load_dataset(\"{repo_id}\", \"sft\", split=\"train\")"
        ));
    }
    if counts.has_dpo {
        lines.push(format!(
            "dpo = load_dataset(\"{repo_id}\", \"dpo\", split=\"train\")"
        ));
    }
    lines.push(format!(
        "provenance = load_dataset(\"{repo_id}\", \"provenance\", split=\"train\")"
    ));
    lines.join("\n")
}

fn dataset_quality_labels(
    clean_manifest: &Map<String, Value>,
) -> (&'static str, &'static str, &'static str) {
    let require_grade_pass = clean_manifest
        .get("filters")
        .and_then(|f| f.get("require_grade_pass"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if require_grade_pass {
        (
            "Execution-verified",
            "verified",
            "Kept verified training examples",
        )
    } else {
        (
            "Unfiltered",
            "unfiltered",
            "Kept unfiltered training examples (grade filter disabled)",
        )
    }
}

fn render_dataset_card(
    spec: &DatasetStageSpec,
    clean_manifest: &Map<String, Value>,
    counts: &DatasetCardStats,
) -> String {
    let eval_desc = spec.domain_summary.as_deref().unwrap_or(if counts.is_exec {
        "held-out execution-verified tasks with multi-fixture deterministic grading rubrics"
    } else {
        "held-out Rust/Cargo/Nix/NixOS/jj/systemd diagnosis tasks with deterministic grading rubrics"
    });
    let tags = if counts.is_exec {
        "  - mesh-llm\n  - mixture-of-agents\n  - distillation\n  - sql\n  - qlora\n  - dpo\n  - execution-verified\n  - edge-ai\n  - jetson-orin-nano\n  - xet"
    } else {
        "  - mesh-llm\n  - mixture-of-agents\n  - distillation\n  - rust\n  - nixos"
    };
    let configs_yaml = render_dataset_configs_yaml(counts);
    let extra = render_dataset_extra_bullets(counts);
    let (summary_lead, row_quality_label, kept_label) = dataset_quality_labels(clean_manifest);

    let stats = clean_manifest.get("stats").and_then(Value::as_object);
    let stat_u64 = |k: &str, fallback: usize| -> u64 {
        stats
            .and_then(|s| s.get(k))
            .and_then(Value::as_u64)
            .unwrap_or(fallback as u64)
    };
    let provenance_section = spec
        .capture_note
        .as_deref()
        .map_or_else(String::new, |note| {
            format!("\n## Capture Provenance\n\n{note}\n")
        });
    let quick_load = render_dataset_quick_load(&spec.repo_id, counts);

    format!(
        r#"---
pretty_name: "Mesh-LLM MoA Distillation Dataset & Edge SQL Benchmark (Gate 0)"
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
size_categories:
  - n<1K
tags:
{tags}
{configs_yaml}---

# {repo_id}

- **Distilled Edge GGUF & `LoRA` Adapter**: [`kleinbem/Qwen3-4B-MoA-Distill-GGUF`](https://huggingface.co/kleinbem/Qwen3-4B-MoA-Distill-GGUF)
- **Rust Trainer & Verifier Plugin (`model-trainer.v1`)**: [{source_url}]({source_url})
- **Upstream Mesh-LLM Tracking**: [Mesh-LLM/mesh-llm#2575](https://github.com/Mesh-LLM/mesh-llm/issues/2575) · [#1923](https://github.com/Mesh-LLM/mesh-llm/issues/1923) · [#3298](https://github.com/Mesh-LLM/mesh-llm/pull/3298)

{summary_lead} Mixture-of-Agents (`MoA`) committee turns, `#3298` worker-draft DPO preference pairs, and held-out 3-fixture SQLite benchmark tasks captured via `MESH_MOA_CAPTURE_PATH`.

## Quick Load (`datasets`)

```python
from datasets import load_dataset

{quick_load}
```

## Configurations & Raw Files

{extra}- **`provenance` config** (`raw/train_captured.jsonl`): {train_count} {row_quality_label} `synthesized: true` committee turns (`messages`, `draft_models`, `num_drafts`, `refined`, `turn_kind`, `elapsed_ms`, `teacher_score`, `selected_source`).
- `benchmarks/eval_tasks.jsonl`: {eval_len} {eval_desc} (zero prompt overlap with training splits).
- `benchmarks/control_tasks.jsonl`: {ctrl_len} plain-text control prompts guarding against JSON-format overfit or catastrophic forgetting.
- `manifest.json`: sanitized capture and filter provenance statistics.

## Capture & Filtering Summary

- Raw capture lines read: {lines_read}
- {kept_label}: {kept} (including {replay} plain-text replay rows)
- Kept multi-draft (`drafts >= 2`) examples: {multi}
- Recovered from verified `#3298` worker drafts: {recovered}
- Extracted `#3298` worker-draft DPO pairs: {dpo_pairs}
- Blocked eval/control leaks: {leaks}
- Rejected unverified teacher turns: {failed}
{provenance_section}
All prompts are synthetic public benchmark tasks; no private user traffic or credentials are included.
"#,
        repo_id = spec.repo_id,
        source_url = spec.source_repo_url,
        train_count = counts.train_count,
        eval_len = counts.eval_len,
        ctrl_len = counts.ctrl_len,
        lines_read = stat_u64("capture_lines_read", 0),
        kept = stat_u64("kept_examples", counts.train_count),
        replay = stat_u64("kept_replay", 0),
        multi = stat_u64("kept_multi_draft", 0),
        recovered = stat_u64("kept_recovered_drafts", 0),
        dpo_pairs = stat_u64("kept_dpo_pairs", counts.dpo_count),
        leaks = stat_u64("skipped_eval_or_control_leak", 0),
        failed = stat_u64("skipped_failed_verification", 0),
    )
}

struct ValidatedTrainingSplits {
    provenance_bytes: Vec<u8>,
    sft_bytes: Option<Vec<u8>>,
    dpo_bytes: Option<Vec<u8>>,
    train_count: usize,
    dpo_count: usize,
    has_sft: bool,
    has_dpo: bool,
}

fn load_and_verify_training_splits(
    prepared_dir: &Path,
    blocked: &BTreeSet<String>,
) -> Result<ValidatedTrainingSplits, ExportError> {
    let provenance_path = prepared_dir.join("train_provenance.jsonl");
    let sft_path = prepared_dir.join("train_sft.jsonl");
    let dpo_path = prepared_dir.join("train_dpo.jsonl");

    let provenance_bytes = fs::read(&provenance_path).map_err(|source| ExportError::Io {
        path: provenance_path.display().to_string(),
        source,
    })?;
    let sft_bytes = read_optional_file_bytes(&sft_path)?;
    let dpo_bytes = read_optional_file_bytes(&dpo_path)?;

    let train_count = verify_jsonl_bytes_no_leaks(
        &provenance_bytes,
        &provenance_path.display().to_string(),
        "messages",
        &[],
        blocked,
    )?;
    let sft_count = if let Some(ref bytes) = sft_bytes {
        verify_jsonl_bytes_no_leaks(
            bytes,
            &sft_path.display().to_string(),
            "messages",
            &[],
            blocked,
        )?
    } else {
        0
    };
    let dpo_count = if let Some(ref bytes) = dpo_bytes {
        verify_jsonl_bytes_no_leaks(
            bytes,
            &dpo_path.display().to_string(),
            "prompt_messages",
            &["chosen", "rejected"],
            blocked,
        )?
    } else {
        0
    };
    let has_sft = sft_bytes.is_some() && sft_count > 0;
    let has_dpo = dpo_bytes.is_some() && dpo_count > 0;
    Ok(ValidatedTrainingSplits {
        provenance_bytes,
        sft_bytes,
        dpo_bytes,
        train_count,
        dpo_count,
        has_sft,
        has_dpo,
    })
}

fn write_staged_training_splits(
    out_dir: &Path,
    raw_dir: &Path,
    splits: &ValidatedTrainingSplits,
) -> Result<(), ExportError> {
    fs::write(
        raw_dir.join("train_captured.jsonl"),
        &splits.provenance_bytes,
    )
    .map_err(|source| ExportError::Io {
        path: raw_dir.join("train_captured.jsonl").display().to_string(),
        source,
    })?;
    if splits.has_sft
        && let Some(ref bytes) = splits.sft_bytes
    {
        fs::write(raw_dir.join("train_sft.jsonl"), bytes).map_err(|source| ExportError::Io {
            path: raw_dir.join("train_sft.jsonl").display().to_string(),
            source,
        })?;
    } else {
        remove_file_if_exists(&raw_dir.join("train_sft.jsonl"))?;
    }
    if splits.has_dpo
        && let Some(ref bytes) = splits.dpo_bytes
    {
        fs::write(raw_dir.join("train_dpo.jsonl"), bytes).map_err(|source| ExportError::Io {
            path: raw_dir.join("train_dpo.jsonl").display().to_string(),
            source,
        })?;
    } else {
        remove_file_if_exists(&raw_dir.join("train_dpo.jsonl"))?;
    }
    for stale_pq in [
        "data/sft/train-00000-of-00001.parquet",
        "data/dpo/train-00000-of-00001.parquet",
        "data/provenance/train-00000-of-00001.parquet",
        "data/eval_runs/test-00000-of-00001.parquet",
    ] {
        remove_file_if_exists(&out_dir.join(stale_pq))?;
    }
    Ok(())
}

/// Stage a leak-checked, host-path-free Hugging Face Dataset directory locally.
///
/// # Errors
///
/// Returns [`ExportError`] if files are missing, I/O fails, or any `eval`/`control` prompt leaked.
pub fn stage_dataset_repo(spec: &DatasetStageSpec) -> Result<PathBuf, ExportError> {
    let manifest_path = spec.prepared_dir.join("manifest.json");
    let all_tasks = load_tasks(&spec.tasks_path, &[])?;
    let eval_tasks: Vec<_> = all_tasks
        .iter()
        .filter(|t| t.split == Split::Eval)
        .collect();
    let control_tasks: Vec<_> = all_tasks
        .iter()
        .filter(|t| t.split == Split::Control)
        .collect();
    let blocked: BTreeSet<String> = eval_tasks
        .iter()
        .chain(control_tasks.iter())
        .map(|t| normalize_prompt(&t.prompt))
        .collect();

    let splits = load_and_verify_training_splits(&spec.prepared_dir, &blocked)?;
    let raw_manifest: Map<String, Value> =
        serde_json::from_str(&fs::read_to_string(&manifest_path).map_err(|source| {
            ExportError::Io {
                path: manifest_path.display().to_string(),
                source,
            }
        })?)?;
    let clean_manifest = sanitize_manifest_json(raw_manifest, splits.has_sft, splits.has_dpo);

    let raw_dir = spec.out_dir.join("raw");
    let bench_dir = spec.out_dir.join("benchmarks");
    for dir in [&spec.out_dir, &raw_dir, &bench_dir] {
        fs::create_dir_all(dir).map_err(|source| ExportError::Io {
            path: dir.display().to_string(),
            source,
        })?;
    }
    fs::write(spec.out_dir.join(".gitattributes"), HF_GITATTRIBUTES).map_err(|source| {
        ExportError::Io {
            path: spec.out_dir.join(".gitattributes").display().to_string(),
            source,
        }
    })?;

    write_staged_training_splits(&spec.out_dir, &raw_dir, &splits)?;
    let eval_runs_count =
        write_eval_runs_jsonl(&raw_dir.join("eval_runs.jsonl"), &spec.eval_reports)?;

    let mut manifest_bytes = serde_json::to_vec_pretty(&clean_manifest)?;
    manifest_bytes.push(b'\n');
    fs::write(spec.out_dir.join("manifest.json"), manifest_bytes).map_err(|source| {
        ExportError::Io {
            path: spec.out_dir.join("manifest.json").display().to_string(),
            source,
        }
    })?;

    write_tasks_jsonl(&bench_dir.join("eval_tasks.jsonl"), &eval_tasks)?;
    write_tasks_jsonl(&bench_dir.join("control_tasks.jsonl"), &control_tasks)?;

    let readme = render_dataset_card(
        spec,
        &clean_manifest,
        &DatasetCardStats {
            train_count: splits.train_count,
            dpo_count: splits.dpo_count,
            eval_runs_count,
            eval_len: eval_tasks.len(),
            ctrl_len: control_tasks.len(),
            is_exec: eval_tasks
                .iter()
                .any(|t| matches!(t.spec, TaskSpec::Exec { .. })),
            has_sft: splits.has_sft,
            has_dpo: splits.has_dpo,
        },
    );
    fs::write(spec.out_dir.join("README.md"), readme).map_err(|source| ExportError::Io {
        path: spec.out_dir.join("README.md").display().to_string(),
        source,
    })?;
    Ok(spec.out_dir.clone())
}

/// Configuration for staging a local Hugging Face Model bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStageSpec {
    /// Path to `eval-base.json`.
    pub base_report: PathBuf,
    /// Path to `eval-tuned.json`.
    pub tuned_report: PathBuf,
    /// Optional path to `eval-teacher.json`.
    pub teacher_report: Option<PathBuf>,
    /// Optional Stage 1 SFT `run_config.json` path (host paths stripped during staging).
    pub run_config_path: Option<PathBuf>,
    /// Optional Stage 2 DPO `dpo_config.json` path (host paths stripped during staging).
    pub dpo_config_path: Option<PathBuf>,
    /// Optional PEFT adapter directory (only allowlisted `SafeTensors`/JSON/Jinja files are copied).
    pub adapter_dir: Option<PathBuf>,
    /// Basename of the quantized GGUF artifact.
    pub quant_gguf_name: String,
    /// Optional whole-file SHA-256 of the quantized GGUF artifact.
    pub quant_gguf_sha256: Option<String>,
    /// Optional byte size of the quantized GGUF artifact.
    pub quant_gguf_bytes: Option<u64>,
    /// Optional custom description of the GGUF export/quantization pipeline.
    pub export_method: Option<String>,
    /// Destination directory receiving sanitized model-card files and `adapter/`.
    pub out_dir: PathBuf,
    /// Target Hugging Face model repository ID (e.g., `"kleinbem/Qwen3-4B-MoA-Distill-GGUF"`).
    pub repo_id: String,
    /// Base Hugging Face model ID (e.g., `"Qwen/Qwen3-4B"`).
    pub base_model: String,
    /// Linked Hugging Face dataset repository ID.
    pub dataset_repo_id: String,
    /// Source GitHub repository URL linked in the Model Card.
    pub source_repo_url: String,
}

fn load_eval_report(path: &Path) -> Result<EvalReport, ExportError> {
    let raw = fs::read_to_string(path).map_err(|source| ExportError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(serde_json::from_str(&raw)?)
}

fn is_filesystem_model_path(model: &str) -> bool {
    if model.starts_with("local-gguf/") {
        return false;
    }
    if model.contains('\\')
        || model.contains(':')
        || model.starts_with('/')
        || model.starts_with("./")
        || model.starts_with("../")
        || model.starts_with('~')
        || model.matches('/').count() > 1
    {
        return true;
    }
    std::path::Path::new(model)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        && model.contains('/')
}

fn sanitize_eval_report(report: &EvalReport) -> EvalReport {
    let mut clean = report.clone();
    clean.model = sanitize_model_id(&clean.model);
    clean.tasks_file = clean
        .tasks_file
        .map(|tf| basename_str_cross_os(&tf).to_string());
    if clean.base_url.is_some() {
        clean.base_url = Some("http://127.0.0.1/v1".to_string());
    }
    for row in &mut clean.results {
        row.reasons = row.reasons.iter().map(|r| sanitize_reason(r)).collect();
    }
    clean
}

fn write_sanitized_eval_report(clean: &EvalReport, dest: &Path) -> Result<(), ExportError> {
    let mut bytes = serde_json::to_vec_pretty(clean)?;
    bytes.push(b'\n');
    fs::write(dest, bytes).map_err(|source| ExportError::Io {
        path: dest.display().to_string(),
        source,
    })
}

fn load_sanitized_config_file(path: &Path) -> Result<Map<String, Value>, ExportError> {
    let meta = fs::metadata(path).map_err(|source| ExportError::Io {
        path: path.display().to_string(),
        source,
    })?;
    if !meta.file_type().is_file() {
        return Err(ExportError::Io {
            path: path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "supplied training config path is not a regular file",
            ),
        });
    }
    let raw: Map<String, Value> =
        serde_json::from_str(&fs::read_to_string(path).map_err(|source| ExportError::Io {
            path: path.display().to_string(),
            source,
        })?)?;
    Ok(sanitize_config_json(raw))
}

fn canonicalize_planned_path(path: &Path) -> Result<PathBuf, ExportError> {
    if path.exists() {
        return fs::canonicalize(path).map_err(|source| ExportError::Io {
            path: path.display().to_string(),
            source,
        });
    }
    let mut missing = Vec::new();
    let mut cur = path;
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            break;
        };
        missing.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    let base = if cur.as_os_str().is_empty() {
        Path::new(".")
    } else {
        cur
    };
    let mut resolved = fs::canonicalize(base).map_err(|source| ExportError::Io {
        path: base.display().to_string(),
        source,
    })?;
    for comp in missing.into_iter().rev() {
        resolved.push(comp);
    }
    Ok(resolved)
}

fn validate_adapter_dir_upfront(ad_src: &Path, out_dir: &Path) -> Result<PathBuf, ExportError> {
    let meta = fs::metadata(ad_src).map_err(|source| ExportError::Io {
        path: ad_src.display().to_string(),
        source,
    })?;
    if !meta.file_type().is_dir() {
        return Err(ExportError::Io {
            path: ad_src.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "supplied adapter_dir is not a directory",
            ),
        });
    }
    let src_canon = fs::canonicalize(ad_src).map_err(|source| ExportError::Io {
        path: ad_src.display().to_string(),
        source,
    })?;
    let out_canon = canonicalize_planned_path(out_dir)?;
    let dst_canon = out_canon.join("adapter");
    if src_canon == dst_canon
        || src_canon.starts_with(&dst_canon)
        || dst_canon.starts_with(&src_canon)
    {
        return Err(ExportError::Io {
            path: ad_src.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "adapter_dir overlaps staging destination out_dir/adapter",
            ),
        });
    }
    Ok(src_canon)
}

fn stage_training_telemetry(
    out_dir: &Path,
    run_config: Option<&Map<String, Value>>,
    dpo_config: Option<&Map<String, Value>>,
) -> Result<Vec<String>, ExportError> {
    let mut telemetry_lines = Vec::new();
    let run_dest = out_dir.join("run_config.json");
    if let Some(clean) = run_config {
        let mut bytes = serde_json::to_vec_pretty(clean)?;
        bytes.push(b'\n');
        fs::write(&run_dest, bytes).map_err(|source| ExportError::Io {
            path: run_dest.display().to_string(),
            source,
        })?;
        if let Some(tel) = clean.get("telemetry").and_then(Value::as_object) {
            let preset = clean.get("preset").and_then(Value::as_object);
            telemetry_lines.push(format!(
                "- **Stage 1 (`QLoRA` SFT):** `{}`, `{}` rows (`{}` dropped at `max_seq_len={}`), `r={}/alpha={}`, `{}` steps in `{:.2} s`, peak VRAM `{:.1} MiB`, final loss `{:.4}`",
                tel.get("gpu_name").and_then(Value::as_str).unwrap_or("unknown"),
                clean.get("train_examples").and_then(Value::as_u64).unwrap_or(0),
                tel.get("dropped_over_max_seq_len").and_then(Value::as_u64).unwrap_or(0),
                preset.and_then(|p| p.get("max_seq_len")).and_then(Value::as_u64).unwrap_or(0),
                preset.and_then(|p| p.get("lora_r")).and_then(Value::as_u64).unwrap_or(0),
                preset.and_then(|p| p.get("lora_alpha")).and_then(Value::as_u64).unwrap_or(0),
                tel.get("global_step").and_then(Value::as_u64).unwrap_or(0),
                tel.get("wall_seconds").and_then(Value::as_f64).unwrap_or(0.0),
                tel.get("peak_vram_mib").and_then(Value::as_f64).unwrap_or(0.0),
                tel.get("training_loss").and_then(Value::as_f64).unwrap_or(0.0),
            ));
        }
    } else {
        remove_file_if_exists(&run_dest)?;
    }

    let dpo_dest = out_dir.join("dpo_config.json");
    if let Some(clean) = dpo_config {
        let mut bytes = serde_json::to_vec_pretty(clean)?;
        bytes.push(b'\n');
        fs::write(&dpo_dest, bytes).map_err(|source| ExportError::Io {
            path: dpo_dest.display().to_string(),
            source,
        })?;
        let epochs = clean.get("epochs").and_then(Value::as_u64).unwrap_or(0);
        let epoch_word = if epochs == 1 { "epoch" } else { "epochs" };
        telemetry_lines.push(format!(
            "- **Stage 2 (`#3298` Draft DPO):** `{}`, `{}` pairs (`{}` dropped), `beta={}`, `lr={:.0e}`, `{epochs}` {epoch_word}, `{}` steps in `{:.2} s`, peak VRAM `{:.1} MiB`, final loss `{:.4}`",
            clean.get("gpu_name").and_then(Value::as_str).unwrap_or("unknown"),
            clean.get("pairs_used").and_then(Value::as_u64).unwrap_or(0),
            clean.get("dropped_over_max_seq_len").and_then(Value::as_u64).unwrap_or(0),
            clean.get("beta").and_then(Value::as_f64).unwrap_or(0.0),
            clean.get("learning_rate").and_then(Value::as_f64).unwrap_or(0.0),
            clean.get("global_step").and_then(Value::as_u64).unwrap_or(0),
            clean.get("wall_seconds").and_then(Value::as_f64).unwrap_or(0.0),
            clean.get("peak_vram_mib").and_then(Value::as_f64).unwrap_or(0.0),
            clean.get("training_loss").and_then(Value::as_f64).unwrap_or(0.0),
        ));
    } else {
        remove_file_if_exists(&dpo_dest)?;
    }
    Ok(telemetry_lines)
}

fn copy_safe_adapter_files(
    out_dir: &Path,
    validated_adapter_src: Option<&Path>,
) -> Result<Vec<&'static str>, ExportError> {
    let ad_dst = out_dir.join("adapter");
    let Some(ad_src) = validated_adapter_src else {
        remove_dir_if_exists(&ad_dst)?;
        return Ok(Vec::new());
    };
    let mut copied_adapter = Vec::new();
    remove_dir_if_exists(&ad_dst)?;
    fs::create_dir_all(&ad_dst).map_err(|source| ExportError::Io {
        path: ad_dst.display().to_string(),
        source,
    })?;
    for &name in SAFE_ADAPTER_FILES {
        let candidate = ad_src.join(name);
        if let Ok(meta) = fs::symlink_metadata(&candidate)
            && meta.file_type().is_file()
        {
            fs::copy(&candidate, ad_dst.join(name)).map_err(|source| ExportError::Io {
                path: candidate.display().to_string(),
                source,
            })?;
            copied_adapter.push(name);
        }
    }
    Ok(copied_adapter)
}

fn render_model_index_yaml(spec: &ModelStageSpec, tuned: &EvalReport) -> String {
    let Some(eval_s) = tuned.summary.get("eval") else {
        return String::new();
    };
    let ctrl_metric = tuned
        .summary
        .get("control")
        .filter(|c| c.count > 0)
        .map_or_else(String::new, |c| {
            format!(
                "          - name: Control Retention (%)\n            type: accuracy\n            value: {:.1}\n",
                c.strict_pass_pct
            )
        });
    let short_name = spec
        .repo_id
        .rsplit('/')
        .next()
        .unwrap_or(spec.repo_id.as_str());
    format!(
        r"model-index:
  - name: {short_name}
    results:
      - task:
          type: text-generation
          name: Execution-Verified SQLite Reasoning (Held-Out Fleet Ops)
        dataset:
          name: Mesh-LLM MoA Distillation Dataset (Gate 0)
          type: {ds_repo}
          split: test
        metrics:
          - name: Strict Execution Pass Rate (%)
            type: accuracy
            value: {pass_pct:.1}
          - name: Reasoning Score (0-60)
            type: score
            value: {rea:.1}
{ctrl_metric}",
        ds_repo = spec.dataset_repo_id,
        pass_pct = eval_s.strict_pass_pct,
        rea = eval_s.mean_reasoning_score,
    )
}

fn render_adapter_load_block(spec: &ModelStageSpec, copied_adapter: &[&str]) -> String {
    let has_loadable_adapter = copied_adapter.contains(&"adapter_config.json")
        && copied_adapter.contains(&"adapter_model.safetensors");
    if !has_loadable_adapter {
        return String::new();
    }
    format!(
        r#"
## Loading the `SafeTensors` PEFT Adapter

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("{base_model}", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "{repo_id}", subfolder="adapter")
tokenizer = AutoTokenizer.from_pretrained("{base_model}")
```
"#,
        base_model = spec.base_model,
        repo_id = spec.repo_id,
    )
}

fn render_model_card(
    spec: &ModelStageSpec,
    tuned: &EvalReport,
    comparison_md: &str,
    telemetry_lines: &[String],
    copied_adapter: &[&str],
    decision: Decision,
) -> String {
    let model_index_yaml = render_model_index_yaml(spec, tuned);
    let telemetry_block = if telemetry_lines.is_empty() {
        String::new()
    } else {
        format!(
            "\n## Training Telemetry\n\n{}\n",
            telemetry_lines.join("\n")
        )
    };

    let mut artifact_lines = Vec::new();
    if let Some(sha) = &spec.quant_gguf_sha256 {
        let size_part = spec.quant_gguf_bytes.map_or_else(String::new, |b| {
            format!(" ({b} bytes / {:.2} GiB)", bytes_to_gib(b))
        });
        artifact_lines.push(format!(
            "- `{}`{size_part}: file SHA-256 `{sha}` (note: `local-gguf/sha256-...` above is `mesh-llm serve`'s internal model ID, not the whole-file SHA-256)",
            spec.quant_gguf_name
        ));
    }
    if !copied_adapter.is_empty() {
        artifact_lines.push(format!(
            "- `adapter/`: PEFT `LoRA` `SafeTensors` ({})",
            copied_adapter.join(", ")
        ));
    }
    let artifact_block = if artifact_lines.is_empty() {
        String::new()
    } else {
        format!("\n## Included Artifacts\n\n{}\n", artifact_lines.join("\n"))
    };

    let export_blurb = spec.export_method.as_deref().unwrap_or(
        "LoRA weights were fused into BF16 SafeTensors with tied `lm_head.weight` materialized and converted/quantized to GGUF so the model runs directly through `mesh-llm serve` without requiring native `--lora` support.",
    );
    let adapter_load_block = render_adapter_load_block(spec, copied_adapter);

    format!(
        r"---
license: apache-2.0
base_model: {base_model}
base_model_relation: finetune
library_name: gguf
quantized_by: kleinbem
pipeline_tag: text-generation
language:
  - en
datasets:
  - {ds_repo}
tags:
  - gguf
  - llama-cpp
  - mesh-llm
  - mixture-of-agents
  - distillation
  - qlora
  - dpo
  - sql
  - edge-ai
  - jetson-orin-nano
  - nixos
  - xet
{model_index_yaml}---

# {repo_id}

- **Training & Telemetry Dataset (Parquet + JSONL)**: [`datasets/{ds_repo}`](https://huggingface.co/datasets/{ds_repo})
- **Base Edge Quantization Suite**: [`kleinbem/Qwen3-4B-Edge-GGUF`](https://huggingface.co/kleinbem/Qwen3-4B-Edge-GGUF)
- **Rust Trainer & Verifier Plugin (`model-trainer.v1`)**: [{source_url}]({source_url})
- **Upstream Mesh-LLM Tracking**: [Mesh-LLM/mesh-llm#2575](https://github.com/Mesh-LLM/mesh-llm/issues/2575) · [#1923](https://github.com/Mesh-LLM/mesh-llm/issues/1923) · [#3298](https://github.com/Mesh-LLM/mesh-llm/pull/3298)

Bounded node-local Mixture-of-Agents (`MoA`) distillation artifact fine-tuned from [`{base_model}`](https://huggingface.co/{base_model}) on execution-verified `#3298` committee captures and worker-draft DPO preference pairs.

{export_blurb}

{comparison_md}{telemetry_block}{artifact_block}
## Serving in Mesh-LLM & `llama.cpp`

```bash
# Unmodified Mesh-LLM local server
mesh-llm serve --local-model-only --model ./{gguf} --ctx-size 4096 --parallel 1 --port 9337

# Upstream llama.cpp OpenAI-compatible server
llama-server -m ./{gguf} -c 4096 -np 1 --port 9337
```
{adapter_load_block}
## Gate 0 Verdict

Automated verdict: **`{decision}`**
",
        base_model = spec.base_model,
        ds_repo = spec.dataset_repo_id,
        repo_id = spec.repo_id,
        source_url = spec.source_repo_url,
        gguf = spec.quant_gguf_name,
    )
}

/// Stage a sanitized Hugging Face Model card + `SafeTensors` adapter bundle locally.
///
/// # Errors
///
/// Returns [`ExportError`] if reading reports/configs or writing staged files fails.
pub fn stage_model_repo(spec: &ModelStageSpec) -> Result<PathBuf, ExportError> {
    let base = load_eval_report(&spec.base_report)?;
    let tuned = load_eval_report(&spec.tuned_report)?;
    let teacher_loaded = spec
        .teacher_report
        .as_deref()
        .map(load_eval_report)
        .transpose()?;
    distill_verify::validate_matched_cohort(&base, &tuned).map_err(ExportError::CohortMismatch)?;

    // Validate all explicitly supplied optional artefacts upfront before writing to `out_dir`.
    let clean_run_config = spec
        .run_config_path
        .as_deref()
        .map(load_sanitized_config_file)
        .transpose()?;
    let clean_dpo_config = spec
        .dpo_config_path
        .as_deref()
        .map(load_sanitized_config_file)
        .transpose()?;
    let validated_adapter_src = spec
        .adapter_dir
        .as_deref()
        .map(|ad| validate_adapter_dir_upfront(ad, &spec.out_dir))
        .transpose()?;

    let clean_base = sanitize_eval_report(&base);
    let clean_tuned = sanitize_eval_report(&tuned);
    let clean_teacher = teacher_loaded.as_ref().map(sanitize_eval_report);

    let verdict = evaluate_go_no_go(
        &clean_base.summary,
        &clean_tuned.summary,
        GateThresholds::default(),
    );
    let base_name = spec
        .base_report
        .file_name()
        .map_or("eval-base.json", |n| n.to_str().unwrap_or("eval-base.json"));
    let tuned_name = spec
        .tuned_report
        .file_name()
        .map_or("eval-tuned.json", |n| {
            n.to_str().unwrap_or("eval-tuned.json")
        });
    let teacher_ref = clean_teacher.as_ref().map(|tr| {
        let t_name = spec
            .teacher_report
            .as_deref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("eval-teacher.json");
        (t_name, tr)
    });
    let comparison_md = format_comparison_markdown(
        base_name,
        &clean_base,
        tuned_name,
        &clean_tuned,
        teacher_ref,
    );

    fs::create_dir_all(&spec.out_dir).map_err(|source| ExportError::Io {
        path: spec.out_dir.display().to_string(),
        source,
    })?;
    fs::write(spec.out_dir.join(".gitattributes"), HF_GITATTRIBUTES).map_err(|source| {
        ExportError::Io {
            path: spec.out_dir.join(".gitattributes").display().to_string(),
            source,
        }
    })?;
    write_sanitized_eval_report(&clean_base, &spec.out_dir.join("eval-base.json"))?;
    write_sanitized_eval_report(&clean_tuned, &spec.out_dir.join("eval-tuned.json"))?;
    let teacher_dest = spec.out_dir.join("eval-teacher.json");
    if let Some(tr) = &clean_teacher {
        write_sanitized_eval_report(tr, &teacher_dest)?;
    } else {
        remove_file_if_exists(&teacher_dest)?;
    }

    let telemetry_lines = stage_training_telemetry(
        &spec.out_dir,
        clean_run_config.as_ref(),
        clean_dpo_config.as_ref(),
    )?;
    let copied_adapter = copy_safe_adapter_files(&spec.out_dir, validated_adapter_src.as_deref())?;
    let readme = render_model_card(
        spec,
        &clean_tuned,
        &comparison_md,
        &telemetry_lines,
        &copied_adapter,
        verdict.decision,
    );
    fs::write(spec.out_dir.join("README.md"), readme).map_err(|source| ExportError::Io {
        path: spec.out_dir.join("README.md").display().to_string(),
        source,
    })?;
    Ok(spec.out_dir.clone())
}
