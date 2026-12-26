//! Integration tests for `distill-export`.

use std::fs;
use std::path::Path;

use distill_core::{BundleManifest, JobId, JobSpec};
use distill_export::{
    BundleAssemblyInput, BundleVerifyStatus, DatasetStageSpec, ExportBackend, ExportError,
    ModelStageSpec, assemble_and_write_bundle_manifest, build_export_plan, inspect_promoted_slot,
    promote_if_go, promote_verified_if_go, rollback_promotion, stage_dataset_repo,
    stage_model_repo, verify_bundle_manifest, verify_gguf_header,
};
use distill_verify::{Decision, GateCheckResults, GateStatus, GoNoGoVerdict};
use serde_json::json;
use tempfile::tempdir;

fn write_minimal_gguf_v3(path: &Path, payload_tag: &[u8]) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());

    let key = b"general.name";
    bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
    bytes.extend_from_slice(key);
    bytes.extend_from_slice(&8_u32.to_le_bytes());
    bytes.extend_from_slice(&(payload_tag.len() as u64).to_le_bytes());
    bytes.extend_from_slice(payload_tag);

    let tname = b"weight";
    bytes.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    bytes.extend_from_slice(tname);
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    bytes.extend_from_slice(&0_u64.to_le_bytes());

    while !bytes.len().is_multiple_of(32) {
        bytes.push(0);
    }
    bytes.extend_from_slice(&1.0_f32.to_le_bytes());
    fs::write(path, bytes).expect("write synthetic gguf");
}

fn dummy_verdict(decision: Decision) -> GoNoGoVerdict {
    let st = GateStatus::from(decision == Decision::Go);
    GoNoGoVerdict {
        decision,
        eval_reasoning_delta: 22.0,
        eval_style_delta: 0.0,
        eval_strict_pass_pp_delta: 34.0,
        eval_grounding_violation_pp_delta: 0.0,
        eval_escalation_pp_delta: -42.0,
        control_strict_pass_pp_delta: 0.0,
        gates: GateCheckResults {
            reasoning_gain: st,
            strict_pass_gain: st,
            no_control_regression: GateStatus::Pass,
            no_grounding_regression: GateStatus::Pass,
        },
    }
}

#[test]
fn promote_blocks_no_go_truncated_and_digest_mismatch_and_supports_atomic_rollback() {
    let dir = tempdir().expect("tempdir");
    let bad_gguf = dir.path().join("corrupt.gguf");
    fs::write(&bad_gguf, b"not-a-gguf").unwrap();

    let header_only_gguf = dir.path().join("header_only.gguf");
    let mut hdr_only = Vec::new();
    hdr_only.extend_from_slice(b"GGUF");
    hdr_only.extend_from_slice(&3_u32.to_le_bytes());
    hdr_only.extend_from_slice(&1_u64.to_le_bytes());
    hdr_only.extend_from_slice(&0_u64.to_le_bytes());
    fs::write(&header_only_gguf, hdr_only).unwrap();
    assert!(
        matches!(
            verify_gguf_header(&header_only_gguf),
            Err(ExportError::InvalidGguf { .. })
        ),
        "24-byte header-only truncated GGUF must be rejected"
    );

    let v1_gguf = dir.path().join("m1.gguf");
    let v2_gguf = dir.path().join("m2.gguf");
    write_minimal_gguf_v3(&v1_gguf, b"v1");
    write_minimal_gguf_v3(&v2_gguf, b"v2");
    let slot_dir = dir.path().join("slot");

    let hdr = verify_gguf_header(&v1_gguf).unwrap();
    assert_eq!(hdr.version, 3);
    assert_eq!(hdr.tensor_count, 1);

    let corrupt = promote_if_go(&bad_gguf, &dummy_verdict(Decision::Go), &slot_dir);
    assert!(matches!(corrupt, Err(ExportError::InvalidGguf { .. })));

    let rejected = promote_if_go(&v1_gguf, &dummy_verdict(Decision::NoGo), &slot_dir);
    assert!(matches!(rejected, Err(ExportError::GateRejected)));

    let canonical_v1 = fs::canonicalize(&v1_gguf).unwrap();
    let canonical_v2 = fs::canonicalize(&v2_gguf).unwrap();

    let first = promote_if_go(&v1_gguf, &dummy_verdict(Decision::Go), &slot_dir).unwrap();
    assert_eq!(first.active_gguf, canonical_v1);
    assert!(first.previous_gguf.is_none());

    let wrong_digest = promote_verified_if_go(
        &v2_gguf,
        &dummy_verdict(Decision::Go),
        Some(&first.active_sha256),
        &slot_dir,
    );
    assert!(matches!(
        wrong_digest,
        Err(ExportError::DigestMismatch { .. })
    ));

    let second = promote_if_go(&v2_gguf, &dummy_verdict(Decision::Go), &slot_dir).unwrap();
    assert_eq!(second.active_gguf, canonical_v2);
    assert_eq!(
        second.previous_gguf.as_deref(),
        Some(canonical_v1.as_path())
    );

    let repromoted = promote_if_go(&v2_gguf, &dummy_verdict(Decision::Go), &slot_dir).unwrap();
    assert_eq!(
        repromoted.previous_gguf.as_deref(),
        Some(canonical_v1.as_path()),
        "re-promoting the same path must preserve previous_gguf"
    );

    let rolled_back = rollback_promotion(&slot_dir).unwrap();
    assert_eq!(rolled_back.active_gguf, canonical_v1);

    // Truncated 2-element F32 tensor (needs 8 bytes, only 4 bytes written) must be rejected.
    let truncated_payload = dir.path().join("truncated_tensor.gguf");
    let mut trunc_bytes = Vec::new();
    trunc_bytes.extend_from_slice(b"GGUF");
    trunc_bytes.extend_from_slice(&3_u32.to_le_bytes());
    trunc_bytes.extend_from_slice(&1_u64.to_le_bytes());
    trunc_bytes.extend_from_slice(&0_u64.to_le_bytes());
    trunc_bytes.extend_from_slice(&1_u64.to_le_bytes());
    trunc_bytes.extend_from_slice(b"w");
    trunc_bytes.extend_from_slice(&1_u32.to_le_bytes());
    trunc_bytes.extend_from_slice(&2_u64.to_le_bytes()); // 2 F32 elements = 8 bytes required
    trunc_bytes.extend_from_slice(&0_u32.to_le_bytes());
    trunc_bytes.extend_from_slice(&0_u64.to_le_bytes());
    while !trunc_bytes.len().is_multiple_of(32) {
        trunc_bytes.push(0);
    }
    trunc_bytes.extend_from_slice(&1.0_f32.to_le_bytes()); // only 4 bytes!
    fs::write(&truncated_payload, &trunc_bytes).unwrap();
    assert!(matches!(
        verify_gguf_header(&truncated_payload),
        Err(ExportError::InvalidGguf { .. })
    ));

    // Retired GGML type ID 4 and unaligned rel_offset=4 must both be rejected.
    let retired_type = dir.path().join("retired_type.gguf");
    let mut ret_bytes = Vec::new();
    ret_bytes.extend_from_slice(b"GGUF");
    ret_bytes.extend_from_slice(&3_u32.to_le_bytes());
    ret_bytes.extend_from_slice(&1_u64.to_le_bytes());
    ret_bytes.extend_from_slice(&0_u64.to_le_bytes());
    ret_bytes.extend_from_slice(&1_u64.to_le_bytes());
    ret_bytes.extend_from_slice(b"w");
    ret_bytes.extend_from_slice(&1_u32.to_le_bytes());
    ret_bytes.extend_from_slice(&32_u64.to_le_bytes());
    ret_bytes.extend_from_slice(&4_u32.to_le_bytes()); // retired type 4
    ret_bytes.extend_from_slice(&0_u64.to_le_bytes());
    ret_bytes.resize(128, 0);
    fs::write(&retired_type, &ret_bytes).unwrap();
    assert!(matches!(
        verify_gguf_header(&retired_type),
        Err(ExportError::InvalidGguf { .. })
    ));
}

#[test]
fn stage_dataset_repo_sanitizes_host_paths_and_blocks_prompt_leaks() {
    let dir = tempdir().expect("tempdir");
    let tasks_path = dir.path().join("tasks.jsonl");
    fs::write(
        &tasks_path,
        concat!(
            r#"{"id":"t-1","split":"train","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Train query","public_cases":[{"setup_sql":"SELECT 1;","expected":[[1]]}],"hidden_cases":[]}"#,
            "\n",
            r#"{"id":"e-1","split":"eval","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Held-out secret eval query","public_cases":[{"setup_sql":"SELECT 1;","expected":[[1]]}],"hidden_cases":[]}"#,
            "\n",
            r#"{"id":"c-1","split":"control","prompt":"Plain control","answer_any":["ok"]}"#,
            "\n",
        ),
    )
    .unwrap();

    let prep = dir.path().join("prepared");
    fs::create_dir_all(&prep).unwrap();
    for name in ["train_provenance.jsonl", "train_sft.jsonl"] {
        fs::write(
            prep.join(name),
            r#"{"messages":[{"role":"user","content":"Train query"},{"role":"assistant","content":"ok"}]}"#,
        )
        .unwrap();
    }
    fs::write(
        prep.join("train_dpo.jsonl"),
        r#"{"prompt_messages":[{"role":"user","content":"Train query"}],"chosen":"a","rejected":"b"}"#,
    )
    .unwrap();
    fs::write(
        prep.join("manifest.json"),
        serde_json::to_string_pretty(&json!({
            "capture_files": [r"C:\Users\alice\secret\moa-turns.jsonl", "/home/bob/moa-2.jsonl"],
            "tasks_file": "/private/host/tasks.jsonl",
            "stats": {"kept_examples": 1, "kept_dpo_pairs": 1},
            "outputs": {"train_sft": "/private/train_sft.jsonl"}
        }))
        .unwrap(),
    )
    .unwrap();

    let base_rep = dir.path().join("base.json");
    fs::write(
        &base_rep,
        serde_json::to_string(&json!({
            "model": "Qwen3-4B-Base",
            "summary": {"eval": {"count": 1, "strict_pass_pct": 0.0}, "control": {"count": 1, "strict_pass_pct": 100.0}},
            "results": [{"task_id": "e-1", "split": "eval", "score": 20, "style_score": 20, "reasoning_score": 0, "strict_pass": false, "grounding_violation": false, "should_escalate": true, "elapsed_ms": 10.0, "checks": {}, "reasons": []}]
        }))
        .unwrap(),
    )
    .unwrap();

    let ds_out = stage_dataset_repo(&DatasetStageSpec {
        prepared_dir: prep.clone(),
        tasks_path: tasks_path.clone(),
        eval_reports: vec![("base".to_string(), base_rep)],
        out_dir: dir.path().join("hf-ds"),
        repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
        domain_summary: None,
        capture_note: Some("Synthetic test note.".to_string()),
    })
    .unwrap();
    let staged_manifest = fs::read_to_string(ds_out.join("manifest.json")).unwrap();
    assert!(!staged_manifest.contains("alice") && !staged_manifest.contains("bob"));
    assert!(ds_out.join("raw/eval_runs.jsonl").is_file());

    fs::write(
        prep.join("train_sft.jsonl"),
        r#"{"messages":[{"role":"user","content":"Held-out   secret\neval query"}]}"#,
    )
    .unwrap();
    let leak_res = stage_dataset_repo(&DatasetStageSpec {
        prepared_dir: prep,
        tasks_path,
        eval_reports: Vec::new(),
        out_dir: dir.path().join("hf-ds-leak"),
        repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
        domain_summary: None,
        capture_note: None,
    });
    assert!(matches!(leak_res, Err(ExportError::PromptLeak { .. })));
}

#[test]
fn stage_model_repo_scrubs_urls_and_excludes_pickle_files() {
    let dir = tempdir().expect("tempdir");
    let plan = build_export_plan(
        "Qwen/Qwen3-4B",
        Some("rev123".to_string()),
        &dir.path().join("adapter"),
        &dir.path().join("work"),
        "Q4_K_M",
        None,
        &ExportBackend::default(),
    )
    .unwrap();
    assert!(plan.convert_cmd.iter().any(|a| a == "convert"));
    assert!(plan.quantize_cmd.iter().any(|a| a == "skippy-abi"));

    let base_rep = dir.path().join("base.json");
    let tuned_rep = dir.path().join("tuned.json");
    fs::write(
        &base_rep,
        serde_json::to_string(&json!({
            "model": "/home/secret/models/Qwen3-4B-Base.gguf",
            "base_url": "http://192.168.1.50:9338/v1",
            "tasks_file": r"C:\secret\tasks.jsonl",
            "summary": {"eval": {"count": 1, "strict_pass_pct": 0.0, "mean_reasoning_score": 0.0}, "control": {"count": 1, "strict_pass_pct": 100.0}},
            "results": []
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        &tuned_rep,
        serde_json::to_string(&json!({
            "model": "Qwen3-4B-Distill",
            "base_url": "http://127.0.0.1:9338/v1?token=secret-query#frag",
            "tasks_file": "/secret/tasks.jsonl",
            "summary": {"eval": {"count": 1, "strict_pass_pct": 100.0, "mean_reasoning_score": 60.0}, "control": {"count": 1, "strict_pass_pct": 100.0}},
            "results": []
        }))
        .unwrap(),
    )
    .unwrap();

    let adapter_in = dir.path().join("adapter_in");
    fs::create_dir_all(&adapter_in).unwrap();
    fs::write(adapter_in.join("adapter_model.safetensors"), b"safe").unwrap();
    fs::write(adapter_in.join("pytorch_model.bin"), b"pickle").unwrap();
    let model_out = stage_model_repo(&ModelStageSpec {
        base_report: base_rep,
        tuned_report: tuned_rep,
        teacher_report: None,
        run_config_path: None,
        dpo_config_path: None,
        adapter_dir: Some(adapter_in),
        quant_gguf_name: "model-Q4_K_M.gguf".to_string(),
        quant_gguf_sha256: Some("deadbeef".to_string()),
        quant_gguf_bytes: Some(1024),
        export_method: None,
        out_dir: dir.path().join("hf-model"),
        repo_id: "kleinbem/test-model".to_string(),
        base_model: "Qwen/Qwen3-4B".to_string(),
        dataset_repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
    })
    .unwrap();
    assert!(
        model_out
            .join("adapter/adapter_model.safetensors")
            .is_file()
    );
    assert!(!model_out.join("adapter/pytorch_model.bin").exists());
    let clean_base = fs::read_to_string(model_out.join("eval-base.json")).unwrap();
    assert!(!clean_base.contains("192.168.1.50") && !clean_base.contains("/home/secret"));
    let clean_tuned = fs::read_to_string(model_out.join("eval-tuned.json")).unwrap();
    assert!(
        !clean_tuned.contains("secret-query") && !clean_tuned.contains("9338"),
        "loopback port/query/fragment must be scrubbed: {clean_tuned}"
    );
    assert_overlapping_adapter_and_cohort_guards(dir.path(), &model_out);
}

fn assert_overlapping_adapter_and_cohort_guards(root: &Path, model_out: &Path) {
    // Overlapping adapter_dir == out_dir/adapter must fail before remove_dir_all deletes inputs.
    let overlap_res = stage_model_repo(&ModelStageSpec {
        base_report: root.join("base.json"),
        tuned_report: root.join("tuned.json"),
        teacher_report: None,
        run_config_path: None,
        dpo_config_path: None,
        adapter_dir: Some(model_out.join("adapter")),
        quant_gguf_name: "model-Q4_K_M.gguf".to_string(),
        quant_gguf_sha256: None,
        quant_gguf_bytes: None,
        export_method: None,
        out_dir: model_out.to_path_buf(),
        repo_id: "kleinbem/test-model".to_string(),
        base_model: "Qwen/Qwen3-4B".to_string(),
        dataset_repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
    });
    assert!(overlap_res.is_err());
    assert!(
        model_out
            .join("adapter/adapter_model.safetensors")
            .is_file(),
        "overlapping adapter_dir guard must preserve existing adapter weights"
    );

    // Mismatched task cohorts between base and tuned reports must fail with CohortMismatch.
    let bad_tuned = root.join("tuned_mismatch.json");
    fs::write(
        &bad_tuned,
        serde_json::to_string(&json!({
            "model": "Qwen3-4B-Distill",
            "tasks_sha256": "deadbeef",
            "summary": {"eval": {"count": 2, "strict_pass_pct": 100.0}, "control": {"count": 1, "strict_pass_pct": 100.0}},
            "results": []
        }))
        .expect("serialize mismatched tuned report"),
    )
    .expect("write mismatched tuned report");
    let cohort_err = stage_model_repo(&ModelStageSpec {
        base_report: root.join("base.json"),
        tuned_report: bad_tuned,
        teacher_report: None,
        run_config_path: None,
        dpo_config_path: None,
        adapter_dir: None,
        quant_gguf_name: "model-Q4_K_M.gguf".to_string(),
        quant_gguf_sha256: None,
        quant_gguf_bytes: None,
        export_method: None,
        out_dir: root.join("hf-model-mismatch"),
        repo_id: "kleinbem/test-model".to_string(),
        base_model: "Qwen/Qwen3-4B".to_string(),
        dataset_repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
    });
    assert!(matches!(cohort_err, Err(ExportError::CohortMismatch(_))));
}

fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

#[test]
fn gguf_verifier_covers_metadata_types_alignment_arrays_and_quant_blocks() {
    let dir = tempdir().expect("tempdir");
    let rich_gguf = dir.path().join("rich.gguf");
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&2_u32.to_le_bytes()); // GGUF v2
    b.extend_from_slice(&1_u64.to_le_bytes()); // 1 tensor
    b.extend_from_slice(&7_u64.to_le_bytes()); // 7 metadata KVs

    // 1. general.alignment = 64 (u32, type 4)
    push_gguf_str(&mut b, "general.alignment");
    b.extend_from_slice(&4_u32.to_le_bytes());
    b.extend_from_slice(&64_u32.to_le_bytes());
    // 2. u8 (type 0)
    push_gguf_str(&mut b, "k.u8");
    b.extend_from_slice(&0_u32.to_le_bytes());
    b.push(7);
    // 3. u16 (type 2)
    push_gguf_str(&mut b, "k.u16");
    b.extend_from_slice(&2_u32.to_le_bytes());
    b.extend_from_slice(&512_u16.to_le_bytes());
    // 4. f32 (type 6)
    push_gguf_str(&mut b, "k.f32");
    b.extend_from_slice(&6_u32.to_le_bytes());
    b.extend_from_slice(&1.5_f32.to_le_bytes());
    // 5. bool (type 7)
    push_gguf_str(&mut b, "k.bool");
    b.extend_from_slice(&7_u32.to_le_bytes());
    b.push(1);
    // 6. u64 (type 10)
    push_gguf_str(&mut b, "k.u64");
    b.extend_from_slice(&10_u32.to_le_bytes());
    b.extend_from_slice(&99_u64.to_le_bytes());
    // 7. array of strings (type 9, elem_type 8, count 2)
    push_gguf_str(&mut b, "tokenizer.ggml.tokens");
    b.extend_from_slice(&9_u32.to_le_bytes());
    b.extend_from_slice(&8_u32.to_le_bytes());
    b.extend_from_slice(&2_u64.to_le_bytes());
    push_gguf_str(&mut b, "<s>");
    push_gguf_str(&mut b, "</s>");

    // Tensor: Q4_K (ggml_type 12: block_elems=256, type_bytes=144), dim0=256, rel_offset=64.
    push_gguf_str(&mut b, "blk.0.attn_q.weight");
    b.extend_from_slice(&1_u32.to_le_bytes());
    b.extend_from_slice(&256_u64.to_le_bytes());
    b.extend_from_slice(&12_u32.to_le_bytes());
    b.extend_from_slice(&64_u64.to_le_bytes());
    while !b.len().is_multiple_of(64) {
        b.push(0);
    }
    b.resize(b.len() + 64 + 144, 0);
    fs::write(&rich_gguf, &b).unwrap();
    let summary = verify_gguf_header(&rich_gguf).unwrap();
    assert_eq!(summary.version, 2);
    assert_eq!(summary.metadata_kv_count, 7);

    // Complete GGUF v3 fixture with one bool KV and one valid tensor: byte `1` must pass, `2` must fail.
    let make_bool_gguf = |flag_byte: u8| {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes());
        buf.extend_from_slice(&1_u64.to_le_bytes());
        buf.extend_from_slice(&1_u64.to_le_bytes());
        push_gguf_str(&mut buf, "flag");
        buf.extend_from_slice(&7_u32.to_le_bytes());
        buf.push(flag_byte);
        push_gguf_str(&mut buf, "w");
        buf.extend_from_slice(&1_u32.to_le_bytes());
        buf.extend_from_slice(&1_u64.to_le_bytes());
        buf.extend_from_slice(&0_u32.to_le_bytes());
        buf.extend_from_slice(&0_u64.to_le_bytes());
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.resize(buf.len() + 4, 0);
        buf
    };
    let good_bool_gguf = dir.path().join("good_bool.gguf");
    fs::write(&good_bool_gguf, make_bool_gguf(1)).unwrap();
    assert!(verify_gguf_header(&good_bool_gguf).is_ok());

    let bad_bool_gguf = dir.path().join("bad_bool.gguf");
    fs::write(&bad_bool_gguf, make_bool_gguf(2)).unwrap();
    assert!(matches!(
        verify_gguf_header(&bad_bool_gguf),
        Err(ExportError::InvalidGguf { .. })
    ));
}

#[cfg(unix)]
#[test]
fn execute_quantize_plan_writes_atomic_manifest_and_rejects_symlinks() {
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    use distill_export::execute_quantize_plan;

    let dir = tempdir().expect("tempdir");
    let adapter_dir = dir.path().join("adapter");
    let work_dir = dir.path().join("work");
    let fused_dir = work_dir.join("fused-safetensors");
    fs::create_dir_all(&adapter_dir).unwrap();
    fs::create_dir_all(&fused_dir).unwrap();
    fs::write(adapter_dir.join("adapter_config.json"), b"{}").unwrap();
    fs::write(fused_dir.join("model.safetensors"), b"weights").unwrap();

    let fake_tool = dir.path().join("fake_gguf_writer.sh");
    // Minimal shell helper using `/bin/sh` + `dd`/octal printf? Even simpler: use python3 or a tiny Rust-written template copy!
    let template_gguf = dir.path().join("template.gguf");
    write_minimal_gguf_v3(&template_gguf, b"exported");
    fs::write(
        &fake_tool,
        format!(
            "#!/bin/sh\nfor last; do true; done\n# handle --outfile <path> or positional output\nout=\"\"\nprev=\"\"\nfor a in \"$@\"; do\n  if [ \"$prev\" = \"--outfile\" ]; then out=\"$a\"; fi\n  prev=\"$a\"\ndone\nif [ -z \"$out\" ]; then out=\"$2\"; fi\ncp {:?} \"$out\"\n",
            template_gguf.display().to_string()
        ),
    )
    .unwrap();
    fs::set_permissions(&fake_tool, fs::Permissions::from_mode(0o755)).unwrap();

    let plan = build_export_plan(
        "Qwen/Qwen3-4B",
        None,
        &adapter_dir,
        &work_dir,
        "Q4_K_M",
        Some("CustomSlug"),
        &ExportBackend::LlamaCpp {
            python_bin: fake_tool.clone(),
            convert_script: PathBuf::from("convert.py"),
            quantize_bin: fake_tool,
        },
    )
    .unwrap();
    assert!(
        plan.quant_gguf
            .ends_with("CustomSlug-MoA-Distill-Q4_K_M.gguf")
    );
    let manifest = execute_quantize_plan(&plan).unwrap();
    assert!(manifest.bf16_gguf_sha256.is_some());
    assert!(manifest.quant_gguf_sha256.is_some());
    assert!(work_dir.join("artifact-manifest.json").is_file());

    std::os::unix::fs::symlink(&template_gguf, adapter_dir.join("sneaky.gguf")).unwrap();
    assert!(matches!(
        execute_quantize_plan(&plan),
        Err(ExportError::Io { .. })
    ));
}

#[test]
fn inspect_promoted_slot_reports_empty_verified_tampered_and_rollback_states() {
    let dir = tempdir().expect("tempdir");
    let slot_dir = dir.path().join("slot");

    let empty = inspect_promoted_slot(&slot_dir, true).unwrap();
    assert!(!empty.has_active);
    assert!(!empty.active_file_exists);
    assert_eq!(empty.active_sha256_verified, None);
    assert!(!empty.rollback_available);

    let go = dummy_verdict(Decision::Go);
    let g1 = dir.path().join("m1.gguf");
    let g2 = dir.path().join("m2.gguf");
    write_minimal_gguf_v3(&g1, b"v1");
    write_minimal_gguf_v3(&g2, b"v2");

    promote_if_go(&g1, &go, &slot_dir).unwrap();
    let after_first = inspect_promoted_slot(&slot_dir, true).unwrap();
    assert!(after_first.has_active);
    assert!(after_first.active_file_exists);
    assert!(after_first.active_file_bytes.is_some_and(|n| n > 0));
    assert_eq!(after_first.active_sha256_verified, Some(true));
    assert!(!after_first.rollback_available);

    promote_if_go(&g2, &go, &slot_dir).unwrap();
    let after_second = inspect_promoted_slot(&slot_dir, false).unwrap();
    assert!(after_second.has_active);
    assert!(after_second.rollback_available);
    assert_eq!(after_second.active_sha256_verified, None);

    // Tamper with active GGUF bytes and verify SHA-256 check catches it.
    let mut bytes = fs::read(&g2).unwrap();
    bytes.push(0xFF);
    fs::write(&g2, &bytes).unwrap();
    let tampered = inspect_promoted_slot(&slot_dir, true).unwrap();
    assert_eq!(tampered.active_sha256_verified, Some(false));
}

fn setup_valid_bundle(
    dir: &Path,
) -> (
    std::path::PathBuf,
    std::path::PathBuf,
    std::path::PathBuf,
    BundleManifest,
) {
    let sft = dir.join("train_sft.jsonl");
    let out_dir = dir.join("bundle");
    let adapter_dir = out_dir.join("sft").join("adapter");
    let fused_dir = out_dir.join("export").join("fused-safetensors");
    let gguf_dir = out_dir.join("export").join("gguf");
    fs::create_dir_all(&adapter_dir).expect("mkdir adapter");
    fs::create_dir_all(&fused_dir).expect("mkdir fused");
    fs::create_dir_all(&gguf_dir).expect("mkdir gguf");
    fs::write(&sft, "{\"messages\":[]}\n").expect("write sft");
    fs::write(adapter_dir.join("adapter_model.safetensors"), b"adapter-v1").expect("write adapter");
    fs::write(fused_dir.join("tokenizer_config.json"), b"{\"bos\":1}").expect("write tok");
    fs::write(fused_dir.join("model.safetensors"), b"fused-v1").expect("write fused");
    let gguf_path = gguf_dir.join("Qwen3-4B-Q4_K_M.gguf");
    write_minimal_gguf_v3(&gguf_path, b"bundle-v1");

    let spec = JobSpec::new("Qwen/Qwen3-4B".to_string(), sft, out_dir.clone());
    let id = JobId::try_new("job-verify-bundle").expect("job id");
    let assembled = assemble_and_write_bundle_manifest(&BundleAssemblyInput {
        job_id: &id,
        spec: &spec,
        adapter_dir: &adapter_dir,
        quant_gguf_path: Some(&gguf_path),
        quant_gguf_sha256: None,
        gate_decision: Some("GO"),
        promoted_slot_active: Some(true),
        supervisor_elapsed_secs: Some(15.0),
        peak_temp_celsius: Some(60),
        peak_power_mw: Some(11_000),
    })
    .expect("assemble bundle");
    (out_dir, adapter_dir, gguf_path, assembled)
}

#[test]
fn verify_bundle_manifest_detects_valid_tampered_and_missing_artifacts() {
    let dir = tempdir().expect("tempdir");
    let (out_dir, adapter_dir, gguf_path, _assembled) = setup_valid_bundle(dir.path());
    let manifest_path = out_dir.join("bundle-manifest.json");

    let by_dir = verify_bundle_manifest(&out_dir).unwrap();
    assert_eq!(by_dir.status, BundleVerifyStatus::Verified);
    assert_eq!(by_dir.errors, Vec::<String>::new());
    assert!(by_dir.checks.len() >= 5);

    let by_file = verify_bundle_manifest(&manifest_path).unwrap();
    assert_eq!(by_file.status, BundleVerifyStatus::Verified);

    // Modified adapter byte -> Tampered.
    fs::write(adapter_dir.join("adapter_model.safetensors"), b"adapter-XX").unwrap();
    let mod_adapter = verify_bundle_manifest(&out_dir).unwrap();
    assert_eq!(mod_adapter.status, BundleVerifyStatus::Tampered);
    assert!(
        mod_adapter
            .errors
            .iter()
            .any(|e| e.contains("adapter_files") && e.contains("modified"))
    );
    fs::write(adapter_dir.join("adapter_model.safetensors"), b"adapter-v1").unwrap();

    // Extra unexpected file in adapter dir -> Tampered.
    fs::write(adapter_dir.join("injected.bin"), b"rogue").unwrap();
    let extra_file = verify_bundle_manifest(&out_dir).unwrap();
    assert_eq!(extra_file.status, BundleVerifyStatus::Tampered);
    assert!(extra_file.errors.iter().any(|e| e.contains("unexpected")));
    fs::remove_file(adapter_dir.join("injected.bin")).unwrap();

    // Modified GGUF byte (same size, bad SHA-256) -> Tampered.
    let orig_gguf = fs::read(&gguf_path).unwrap();
    let mut flipped = orig_gguf.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0x01;
    fs::write(&gguf_path, &flipped).unwrap();
    let bad_gguf_sha = verify_bundle_manifest(&out_dir).unwrap();
    assert_eq!(bad_gguf_sha.status, BundleVerifyStatus::Tampered);
    assert!(
        bad_gguf_sha
            .errors
            .iter()
            .any(|e| e.contains("GGUF SHA-256 mismatch"))
    );
    fs::write(&gguf_path, &orig_gguf).unwrap();

    // Missing GGUF -> Incomplete.
    fs::remove_file(&gguf_path).unwrap();
    let missing_gguf = verify_bundle_manifest(&out_dir).unwrap();
    assert_eq!(missing_gguf.status, BundleVerifyStatus::Incomplete);
}

#[test]
fn verify_bundle_manifest_blocks_path_traversal_empty_manifests_and_symlinks() {
    let dir = tempdir().expect("tempdir");
    let (out_dir, _adapter_dir, _gguf_path, assembled) = setup_valid_bundle(dir.path());
    let manifest_path = out_dir.join("bundle-manifest.json");
    let orig_manifest_raw = fs::read_to_string(&manifest_path).unwrap();

    // Path traversal in quant_gguf_filename -> Tampered.
    let mut traversal = assembled.clone();
    traversal.quant_gguf_filename = "../../etc/passwd".to_string();
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&traversal).unwrap(),
    )
    .unwrap();
    let trav_rep = verify_bundle_manifest(&out_dir).unwrap();
    assert_eq!(trav_rep.status, BundleVerifyStatus::Tampered);
    assert!(
        trav_rep
            .errors
            .iter()
            .any(|e| e.contains("unsafe or empty quant_gguf_filename"))
    );

    // Empty manifest with zero verifiable artifacts -> Incomplete.
    let empty_manifest = BundleManifest {
        adapter_hashes: std::collections::BTreeMap::new(),
        fused_safetensors_hashes: std::collections::BTreeMap::new(),
        tokenizer_sha256: None,
        quant_gguf_filename: String::new(),
        quant_gguf_sha256: None,
        quant_gguf_bytes: None,
        ..assembled
    };
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&empty_manifest).unwrap(),
    )
    .unwrap();
    let empty_rep = verify_bundle_manifest(&out_dir).unwrap();
    assert_eq!(empty_rep.status, BundleVerifyStatus::Incomplete);
    fs::write(&manifest_path, &orig_manifest_raw).unwrap();

    // Symlinked bundle-manifest.json refused.
    #[cfg(unix)]
    {
        let link = dir.path().join("manifest-link.json");
        std::os::unix::fs::symlink(&manifest_path, &link).unwrap();
        assert!(matches!(
            verify_bundle_manifest(&link),
            Err(ExportError::Io { .. })
        ));
    }
}

#[test]
fn verify_bundle_manifest_uses_recorded_adapter_rel_dir_and_rejects_tree_symlinks() {
    let dir = tempdir().expect("tempdir");
    let sft = dir.path().join("train_sft.jsonl");
    let empty_dpo = dir.path().join("train_dpo.jsonl");
    let out_dir = dir.path().join("bundle-empty-dpo");
    let sft_adapter = out_dir.join("sft").join("adapter");
    fs::create_dir_all(&sft_adapter).unwrap();
    fs::write(&sft, "{\"messages\":[]}\n").unwrap();
    fs::write(&empty_dpo, "").unwrap();
    fs::write(sft_adapter.join("adapter_model.safetensors"), b"sft-ok").unwrap();
    fs::write(sft_adapter.join("tokenizer_config.json"), b"{\"bos\":1}").unwrap();

    // Empty DPO input configured (`sft-dpo-lora`), but SFT adapter was selected: must verify as Verified.
    let mut spec = JobSpec::new("Qwen/Qwen3-4B".to_string(), sft, out_dir.clone());
    spec.train_dpo_path = Some(empty_dpo);
    let id = JobId::try_new("job-empty-dpo").unwrap();
    let manifest = assemble_and_write_bundle_manifest(&BundleAssemblyInput {
        job_id: &id,
        spec: &spec,
        adapter_dir: &sft_adapter,
        quant_gguf_path: None,
        quant_gguf_sha256: None,
        gate_decision: Some("GO"),
        promoted_slot_active: None,
        supervisor_elapsed_secs: Some(3.0),
        peak_temp_celsius: None,
        peak_power_mw: None,
    })
    .unwrap();
    assert_eq!(manifest.adapter_rel_dir.as_deref(), Some("sft/adapter"));
    assert!(manifest.train_dpo_sha256.is_some());

    let ok_rep = verify_bundle_manifest(&out_dir).unwrap();
    assert_eq!(ok_rep.status, BundleVerifyStatus::Verified);

    // Symlink injected inside adapter directory must be rejected as Tampered even if regular files match.
    #[cfg(unix)]
    {
        let extra_target = dir.path().join("outside.txt");
        fs::write(&extra_target, b"secret").unwrap();
        let sym_in_adapter = sft_adapter.join("sneaky-link");
        std::os::unix::fs::symlink(&extra_target, &sym_in_adapter).unwrap();
        let sym_rep = verify_bundle_manifest(&out_dir).unwrap();
        assert_eq!(sym_rep.status, BundleVerifyStatus::Tampered);
        assert!(sym_rep.errors.iter().any(|e| e.contains("symlink")));
        fs::remove_file(&sym_in_adapter).unwrap();
    }

    // Genuinely missing trained DPO adapter (`adapter_rel_dir = Some("dpo/adapter")`) -> Incomplete.
    let mut dpo_manifest = manifest;
    dpo_manifest.adapter_rel_dir = Some("dpo/adapter".to_string());
    fs::write(
        out_dir.join("bundle-manifest.json"),
        serde_json::to_vec_pretty(&dpo_manifest).unwrap(),
    )
    .unwrap();
    let missing_dpo = verify_bundle_manifest(&out_dir).unwrap();
    assert_eq!(missing_dpo.status, BundleVerifyStatus::Incomplete);
}

#[test]
fn hf_staging_hardening_covers_sanitization_leaks_restage_and_adapter_card() {
    let dir = tempdir().expect("tempdir");
    let tasks_path = dir.path().join("tasks.jsonl");
    fs::write(
        &tasks_path,
        concat!(
            r#"{"id":"t-1","split":"train","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Train query","public_cases":[{"setup_sql":"SELECT 1;","expected":[[1]]}],"hidden_cases":[]}"#,
            "\n",
            r#"{"id":"e-1","split":"eval","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Held-out secret eval query","public_cases":[{"setup_sql":"SELECT 1;","expected":[[1]]}],"hidden_cases":[]}"#,
            "\n",
            r#"{"id":"c-1","split":"control","prompt":"Plain control","answer_any":["ok"]}"#,
            "\n",
        ),
    )
    .unwrap();

    let prep = dir.path().join("prepared");
    fs::create_dir_all(&prep).unwrap();
    let clean_row = json!({"messages": [{"role":"user","content":"Train query"}, {"role":"assistant","content":"ok"}]});
    fs::write(
        prep.join("train_provenance.jsonl"),
        format!("{clean_row}\n"),
    )
    .unwrap();
    fs::write(prep.join("train_sft.jsonl"), format!("{clean_row}\n")).unwrap();
    // #1131: 0-byte train_dpo.jsonl must NOT emit a dpo config or Quick Load snippet.
    fs::write(prep.join("train_dpo.jsonl"), "").unwrap();
    // #1128: unfiltered manifest must not claim rows are verified.
    fs::write(
        prep.join("manifest.json"),
        serde_json::to_string(&json!({
            "filters": {"require_grade_pass": false},
            "outputs": {"train_provenance": "train_provenance.jsonl", "train_sft": "train_sft.jsonl", "train_dpo": "train_dpo.jsonl"}
        }))
        .unwrap(),
    )
    .unwrap();

    let ds_out = dir.path().join("ds-out");
    // #1127: stale pre-existing Parquet file must not override freshly staged raw/*.jsonl.
    fs::create_dir_all(ds_out.join("data/sft")).unwrap();
    fs::write(
        ds_out.join("data/sft/train-00000-of-00001.parquet"),
        b"stale",
    )
    .unwrap();
    fs::create_dir_all(ds_out.join("raw")).unwrap();
    fs::write(ds_out.join("raw/eval_runs.jsonl"), b"stale\n").unwrap();

    stage_dataset_repo(&DatasetStageSpec {
        prepared_dir: prep,
        tasks_path,
        eval_reports: vec![],
        out_dir: ds_out.clone(),
        repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
        domain_summary: None,
        capture_note: None,
    })
    .unwrap();

    let ds_readme = fs::read_to_string(ds_out.join("README.md")).unwrap();
    assert!(!ds_readme.contains(".parquet"));
    assert!(!ds_readme.contains("config_name: dpo"));
    assert!(ds_readme.contains("Unfiltered Mixture-of-Agents"));
    assert!(!ds_out.join("raw/eval_runs.jsonl").exists());
    assert!(!ds_out.join("raw/train_dpo.jsonl").exists());
    let staged_man: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(ds_out.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(
        staged_man["outputs"]["train_provenance"],
        "raw/train_captured.jsonl"
    );
    assert_eq!(staged_man["outputs"]["train_sft"], "raw/train_sft.jsonl");
    assert!(staged_man["outputs"].get("train_dpo").is_none());
}

#[test]
fn hf_dataset_staging_blocks_embedded_and_dpo_answer_leaks() {
    let dir = tempdir().expect("tempdir");
    let tasks_path = dir.path().join("tasks.jsonl");
    fs::write(
        &tasks_path,
        concat!(
            r#"{"id":"t-1","split":"train","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Train query","public_cases":[{"setup_sql":"SELECT 1;","expected":[[1]]}],"hidden_cases":[]}"#,
            "\n",
            r#"{"id":"e-1","split":"eval","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Held-out secret eval query","public_cases":[{"setup_sql":"SELECT 1;","expected":[[1]]}],"hidden_cases":[]}"#,
            "\n",
            r#"{"id":"c-1","split":"control","prompt":"Plain control","answer_any":["ok"]}"#,
            "\n",
        ),
    )
    .unwrap();
    let prep = dir.path().join("prepared");
    fs::create_dir_all(&prep).unwrap();
    let clean_row = json!({"messages": [{"role":"user","content":"Train query"}, {"role":"assistant","content":"ok"}]});
    fs::write(
        prep.join("train_provenance.jsonl"),
        format!("{clean_row}\n"),
    )
    .unwrap();
    fs::write(prep.join("manifest.json"), "{}").unwrap();

    // #1123: embedded held-out prompt inside a larger message is blocked.
    fs::write(
        prep.join("train_sft.jsonl"),
        format!(
            "{}\n",
            json!({"messages": [{"role":"user","content":"Please answer: Held-out secret eval query right now"}]})
        ),
    )
    .unwrap();
    let emb_err = stage_dataset_repo(&DatasetStageSpec {
        prepared_dir: prep.clone(),
        tasks_path: tasks_path.clone(),
        eval_reports: vec![],
        out_dir: dir.path().join("ds-emb-leak"),
        repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
        domain_summary: None,
        capture_note: None,
    });
    assert!(matches!(emb_err, Err(ExportError::PromptLeak { .. })));
    fs::write(prep.join("train_sft.jsonl"), format!("{clean_row}\n")).unwrap();

    // #1129: DPO `rejected` containing a held-out prompt is blocked.
    fs::write(
        prep.join("train_dpo.jsonl"),
        format!(
            "{}\n",
            json!({"prompt_messages": [{"role":"user","content":"Train query"}], "chosen": "ok", "rejected": "See Plain control for details"})
        ),
    )
    .unwrap();
    let dpo_err = stage_dataset_repo(&DatasetStageSpec {
        prepared_dir: prep,
        tasks_path,
        eval_reports: vec![],
        out_dir: dir.path().join("ds-dpo-leak"),
        repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
        domain_summary: None,
        capture_note: None,
    });
    assert!(matches!(dpo_err, Err(ExportError::PromptLeak { .. })));
}

#[test]
fn hf_model_staging_sanitizes_configs_reasons_cards_and_validates_artefacts_upfront() {
    let dir = tempdir().expect("tempdir");
    // Model staging checks (#1122, #1124, #1125, #1126, #1133, #1135).
    let base_rep = dir.path().join("base.json");
    let tuned_rep = dir.path().join("tuned.json");
    let rep_json = |model: &str, reason: &str, score: u32, pct: f64| {
        json!({
            "model": model,
            "base_url": "http://192.168.1.50:9338/v1",
            "tasks_file": "/home/secret/prompts/fleet_sql_tasks.jsonl",
            "summary": {
                "eval": {"count": 1, "strict_pass_pct": pct, "mean_score": f64::from(score), "mean_style_score": 40.0, "mean_reasoning_score": f64::from(score.saturating_sub(40)), "grounding_violation_pct": 0.0, "escalation_rate_pct": 0.0, "p50_elapsed_ms": 10.0, "p95_elapsed_ms": 10.0},
                "control": {"count": 1, "strict_pass_pct": 100.0, "mean_score": 100.0, "mean_style_score": 40.0, "mean_reasoning_score": 60.0, "grounding_violation_pct": 0.0, "escalation_rate_pct": 0.0, "p50_elapsed_ms": 5.0, "p95_elapsed_ms": 5.0}
            },
            "results": [
                {"task_id": "e-1", "split": "eval", "score": score, "style_score": 40, "reasoning_score": score.saturating_sub(40), "strict_pass": score == 100, "grounding_violation": false, "should_escalate": false, "elapsed_ms": 10.0, "checks": {}, "reasons": [reason]},
                {"task_id": "c-1", "split": "control", "score": 100, "style_score": 40, "reasoning_score": 60, "strict_pass": true, "grounding_violation": false, "should_escalate": false, "elapsed_ms": 5.0, "checks": {}, "reasons": []}
            ]
        })
    };
    fs::write(
        &base_rep,
        serde_json::to_string(&rep_json(
            "/home/secret/models/Qwen3-4B-Base.gguf",
            "unsafe or forbidden diagnosis_cmd: \"rm -rf /home/secret/db\"",
            40,
            0.0,
        ))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        &tuned_rep,
        serde_json::to_string(&rep_json("Qwen/Qwen3-4B", "ok", 100, 100.0)).unwrap(),
    )
    .unwrap();

    // #1133: missing explicitly supplied run_config_path fails upfront without creating out_dir.
    let missing_out = dir.path().join("should-not-exist");
    let miss_res = stage_model_repo(&ModelStageSpec {
        base_report: base_rep.clone(),
        tuned_report: tuned_rep.clone(),
        teacher_report: None,
        run_config_path: Some(dir.path().join("does-not-exist.json")),
        dpo_config_path: None,
        adapter_dir: None,
        quant_gguf_name: "m.gguf".to_string(),
        quant_gguf_sha256: None,
        quant_gguf_bytes: None,
        export_method: None,
        out_dir: missing_out.clone(),
        repo_id: "kleinbem/test-model".to_string(),
        base_model: "Qwen/Qwen3-4B".to_string(),
        dataset_repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
    });
    assert!(matches!(miss_res, Err(ExportError::Io { .. })));
    assert!(!missing_out.exists());

    // #1122, #1125, #1126, #1135: sanitize config model/base_model, README model ID, reasons, omit PeftModel without adapter.
    let run_cfg = dir.path().join("run_config.json");
    fs::write(
        &run_cfg,
        serde_json::to_string(
            &json!({"model": "/home/secret/checkpoints/qwen3-4b", "base_model": "Qwen/Qwen3-4B"}),
        )
        .unwrap(),
    )
    .unwrap();
    let model_out = dir.path().join("model-out");
    stage_model_repo(&ModelStageSpec {
        base_report: base_rep,
        tuned_report: tuned_rep,
        teacher_report: None,
        run_config_path: Some(run_cfg),
        dpo_config_path: None,
        adapter_dir: None,
        quant_gguf_name: "m.gguf".to_string(),
        quant_gguf_sha256: None,
        quant_gguf_bytes: None,
        export_method: None,
        out_dir: model_out.clone(),
        repo_id: "kleinbem/test-model".to_string(),
        base_model: "Qwen/Qwen3-4B".to_string(),
        dataset_repo_id: "kleinbem/test-ds".to_string(),
        source_repo_url: "https://example.invalid/repo".to_string(),
    })
    .unwrap();

    let model_readme = fs::read_to_string(model_out.join("README.md")).unwrap();
    assert!(!model_readme.contains("/home/secret"));
    assert!(!model_readme.contains("PeftModel.from_pretrained"));
    let clean_base = fs::read_to_string(model_out.join("eval-base.json")).unwrap();
    assert!(!clean_base.contains("rm -rf /home/secret/db"));
    let clean_cfg = fs::read_to_string(model_out.join("run_config.json")).unwrap();
    assert!(!clean_cfg.contains("/home/secret/checkpoints"));
    assert!(clean_cfg.contains("Qwen/Qwen3-4B"));
}
