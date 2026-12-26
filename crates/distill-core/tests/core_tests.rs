//! Integration tests for `distill-core`.

use std::fs;

use distill_core::{
    DraftRecovery, GradeVerdict, JobError, JobPhase, JobSpec, JobStore, ParseJsonOutcome,
    PrepareOptions, VerificationMode, parse_strict_json_object, prepare_dataset,
};
use serde_json::json;
use tempfile::tempdir;

#[test]
fn strict_vs_fence_wrapped_json_is_distinguished() {
    let strict =
        parse_strict_json_object(r#"<think>plan</think> {"kind":"sql","solution":"SELECT 1"}"#);
    assert!(matches!(strict, ParseJsonOutcome::StrictObject(_)));

    let wrapped =
        parse_strict_json_object("```json\n{\"kind\":\"sql\",\"solution\":\"SELECT 1\"}\n```");
    assert!(matches!(wrapped, ParseJsonOutcome::WrappedObject { .. }));

    let prose_with_braces = parse_strict_json_object(
        "Inspect {host} and {role} fields:\n```json\n{\"kind\":\"jq\",\"plan\":\"p\",\"solution\":\".host\"}\n```\nDone.",
    );
    assert!(matches!(
        prose_with_braces,
        ParseJsonOutcome::WrappedObject { .. }
    ));
}

fn write_sample_fixture_files(tasks_path: &std::path::Path, capture_path: &std::path::Path) {
    let tasks = [
        json!({"id":"train-1","split":"train","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Count active nodes","public_cases":[],"hidden_cases":[]}),
        json!({"id":"eval-1","split":"eval","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Secret held-out eval query","public_cases":[],"hidden_cases":[]}),
    ];
    fs::write(
        tasks_path,
        tasks
            .iter()
            .map(|t| serde_json::to_string(t).expect("serialize fixture task"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .expect("write fixture tasks.jsonl");

    let captures = [
        json!({
            "synthesized": true,
            "messages": [{"role": "user", "content": "Count   active\nnodes"}],
            "drafts": [
                {"model": "qwen-14b", "text": "{\"kind\":\"sql\",\"plan\":\"p\",\"solution\":\"WRONG\"}"},
                {"model": "qwen-32b", "text": "```json\n{\"kind\":\"sql\",\"plan\":\"p\",\"solution\":\"SELECT COUNT(*) FROM nodes\"}\n```"}
            ],
            "final": {"role": "assistant", "content": "{\"kind\":\"sql\",\"plan\":\"p\",\"solution\":\"BAD\"}"}
        }),
        json!({
            "synthesized": true,
            "messages": [{"role": "user", "content": "Secret held-out eval query"}],
            "drafts": [{"model": "a", "text": "x"}, {"model": "b", "text": "y"}],
            "final": {"role": "assistant", "content": "{\"kind\":\"sql\",\"plan\":\"p\",\"solution\":\"SELECT COUNT(*) FROM nodes\"}"}
        }),
    ];
    fs::write(
        capture_path,
        captures
            .iter()
            .map(|c| serde_json::to_string(c).expect("serialize fixture capture"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .expect("write fixture captures.jsonl");
}

#[test]
fn prepare_recovers_verified_drafts_mines_dpo_and_blocks_leaks() {
    let dir = tempdir().expect("tempdir");
    let tasks_path = dir.path().join("tasks.jsonl");
    let capture_path = dir.path().join("secret-host-dir").join("moa-turns.jsonl");
    fs::create_dir_all(capture_path.parent().unwrap()).unwrap();
    write_sample_fixture_files(&tasks_path, &capture_path);

    let out_dir = dir.path().join("prepared");
    let opts = PrepareOptions {
        min_drafts: 2,
        verification: VerificationMode::RequireScore { min_score: 100 },
        draft_recovery: DraftRecovery::RecoverVerified,
    };

    let mut grader_calls = 0_usize;
    let manifest = prepare_dataset(
        &[capture_path],
        &tasks_path,
        &out_dir,
        &opts,
        |_task, raw| {
            grader_calls += 1;
            let parsed = parse_strict_json_object(raw);
            let (strict, obj_opt) = match parsed {
                ParseJsonOutcome::StrictObject(m) => (true, Some(m)),
                ParseJsonOutcome::WrappedObject { object, .. } => (false, Some(object)),
                ParseJsonOutcome::Invalid { .. } => (false, None),
            };
            let sol_ok = obj_opt
                .as_ref()
                .and_then(|m| m.get("solution"))
                .and_then(|v| v.as_str())
                == Some("SELECT COUNT(*) FROM nodes");
            let style = if strict { 20 } else { 0 } + if obj_opt.is_some() { 20 } else { 0 };
            let rea = if sol_ok { 60 } else { 20 };
            GradeVerdict {
                score: style + rea,
                style_score: style,
                reasoning_score: rea,
                strict_pass: style + rea == 100,
                schema_exact: obj_opt.is_some(),
                grounding_violation: false,
            }
        },
    )
    .unwrap();

    assert!(grader_calls >= 3, "expected stateful FnMut grader to run");
    assert_eq!(manifest.stats.kept_examples, 1);
    assert_eq!(manifest.stats.kept_recovered_drafts, 1);
    assert_eq!(manifest.stats.kept_dpo_pairs, 1);
    assert_eq!(manifest.stats.skipped_eval_or_control_leak, 1);
    assert_eq!(manifest.capture_files, vec!["moa-turns.jsonl"]);

    let dpo_jsonl = fs::read_to_string(out_dir.join("train_dpo.jsonl")).unwrap();
    let dpo_row: serde_json::Value = serde_json::from_str(dpo_jsonl.trim()).unwrap();
    assert_eq!(
        dpo_row["rejected_model"], "qwen-14b",
        "winning fenced draft must not be selected as its own DPO rejected pair"
    );
}

fn grade_select_sql(expected_sql: &str, raw: &str) -> GradeVerdict {
    let (strict, obj_opt) = match parse_strict_json_object(raw) {
        ParseJsonOutcome::StrictObject(m) => (true, Some(m)),
        ParseJsonOutcome::WrappedObject { object, .. } => (false, Some(object)),
        ParseJsonOutcome::Invalid { .. } => (false, None),
    };
    let sol_ok = obj_opt
        .as_ref()
        .and_then(|m| m.get("solution"))
        .and_then(|v| v.as_str())
        == Some(expected_sql);
    let style = if strict { 20 } else { 0 } + if obj_opt.is_some() { 20 } else { 0 };
    let rea = if sol_ok { 60 } else { 20 };
    GradeVerdict {
        score: style + rea,
        style_score: style,
        reasoning_score: rea,
        strict_pass: style + rea == 100,
        schema_exact: obj_opt.is_some(),
        grounding_violation: false,
    }
}

fn write_truncated_draft_fixtures(tasks_path: &std::path::Path, capture_path: &std::path::Path) {
    let tasks = [
        json!({"id":"t-blocked","split":"train","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Blocked truncated rescue","public_cases":[],"hidden_cases":[]}),
        json!({"id":"t-dpo","split":"train","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Skip truncated DPO","public_cases":[],"hidden_cases":[]}),
        json!({"id":"t-null","split":"train","task_type":"exec","exec_kind":"sql","schema_mode":"plan_first","prompt":"Null truncated legacy row","public_cases":[],"hidden_cases":[]}),
    ];
    fs::write(
        tasks_path,
        tasks
            .iter()
            .map(|t| serde_json::to_string(t).expect("serialize task"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .expect("write tasks");

    let good_sql = r#"{"kind":"sql","plan":"p","solution":"SELECT 1"}"#;
    let strict_wrong_sql = r#"{"kind":"sql","plan":"p","solution":"SELECT 0"}"#;
    let fenced_wrong_sql =
        "```json\n{\"kind\":\"sql\",\"plan\":\"p\",\"solution\":\"SELECT 2\"}\n```";
    let captures = [
        json!({
            "synthesized": true,
            "messages": [{"role": "user", "content": "Blocked truncated rescue"}],
            "drafts": [
                {"model": "cut-32b", "truncated": true, "text": good_sql},
                {"model": "complete-14b", "truncated": false, "text": strict_wrong_sql}
            ],
            "final": {"role": "assistant", "content": strict_wrong_sql}
        }),
        json!({
            "synthesized": true,
            "messages": [{"role": "user", "content": "Skip truncated DPO"}],
            "drafts": [
                {"model": "cut-32b", "truncated": true, "text": strict_wrong_sql},
                {"model": "complete-14b", "truncated": false, "text": fenced_wrong_sql}
            ],
            "final": {"role": "assistant", "content": good_sql}
        }),
        json!({
            "synthesized": true,
            "messages": [{"role": "user", "content": "Null truncated legacy row"}],
            "drafts": [
                {"model": "legacy-32b", "truncated": null, "text": good_sql},
                {"model": "cut-14b", "truncated": true, "text": strict_wrong_sql}
            ],
            "final": {"role": "assistant", "content": strict_wrong_sql}
        }),
    ];
    fs::write(
        capture_path,
        captures
            .iter()
            .map(|c| serde_json::to_string(c).expect("serialize capture"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .expect("write captures");
}

#[test]
fn prepare_skips_truncated_worker_drafts_in_rescue_and_dpo() {
    let dir = tempdir().expect("tempdir");
    let tasks_path = dir.path().join("tasks.jsonl");
    let capture_path = dir.path().join("moa-turns.jsonl");
    write_truncated_draft_fixtures(&tasks_path, &capture_path);

    let out_dir = dir.path().join("prepared");
    let opts = PrepareOptions {
        min_drafts: 2,
        verification: VerificationMode::RequireScore { min_score: 100 },
        draft_recovery: DraftRecovery::RecoverVerified,
    };
    let manifest = prepare_dataset(&[capture_path], &tasks_path, &out_dir, &opts, |_t, raw| {
        grade_select_sql("SELECT 1", raw)
    })
    .expect("prepare_dataset");

    assert_eq!(manifest.stats.skipped_failed_verification, 1);
    assert_eq!(manifest.stats.kept_examples, 2);
    assert_eq!(manifest.stats.kept_recovered_drafts, 1);
    assert_eq!(manifest.stats.kept_dpo_pairs, 1);

    let dpo_jsonl = fs::read_to_string(out_dir.join("train_dpo.jsonl")).expect("read dpo");
    let dpo_rows: Vec<serde_json::Value> = dpo_jsonl
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse dpo row"))
        .collect();
    assert_eq!(dpo_rows.len(), 1);
    assert_eq!(dpo_rows[0]["task_id"], "t-dpo");
    assert_eq!(dpo_rows[0]["rejected_model"], "complete-14b");
    assert_eq!(dpo_rows[0]["rejected_score"], 40);
}

#[test]
fn job_store_persists_atomically_and_blocks_terminal_reentry() {
    let dir = tempdir().expect("tempdir");
    let store = JobStore::open(dir.path().join("jobs")).unwrap();
    let rec = store
        .plan(JobSpec::new(
            "Qwen/Qwen3-4B".to_string(),
            dir.path().join("train_sft.jsonl"),
            dir.path().join("out"),
        ))
        .unwrap();

    let preempted = store
        .transition(
            &rec.id,
            JobPhase::Preempted,
            Some("incoming inference".into()),
        )
        .unwrap();
    assert_eq!(preempted.preempt_count, 1);

    store
        .transition(&rec.id, JobPhase::Succeeded, Some("done".into()))
        .unwrap();
    let err = store
        .transition(&rec.id, JobPhase::RunningSft, None)
        .unwrap_err();
    assert!(matches!(err, JobError::InvalidTransition { .. }));

    assert!(
        serde_json::from_str::<distill_core::JobId>(r#""../../escape""#).is_err(),
        "JobId serde deserialization must reject path traversal"
    );

    let mut nan_spec = JobSpec::new(
        "Qwen/Qwen3-4B".to_string(),
        dir.path().join("train_sft.jsonl"),
        dir.path().join("out"),
    );
    nan_spec.learning_rate = f64::NAN;
    assert!(matches!(
        store.plan(nan_spec),
        Err(JobError::InvalidSpec(_))
    ));
}

#[cfg(unix)]
#[test]
fn hash_directory_skips_symlinks_and_avoids_cycles() {
    let dir = tempdir().expect("tempdir");
    let root = dir.path().join("bundle");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("real.txt"), b"hello").unwrap();
    let secret = dir.path().join("outside.txt");
    fs::write(&secret, b"secret").unwrap();
    std::os::unix::fs::symlink(&secret, root.join("leak.txt")).unwrap();
    std::os::unix::fs::symlink(&root, root.join("loop")).unwrap();

    let hashes = distill_core::hash_directory(&root).unwrap();
    assert_eq!(hashes.len(), 1);
    assert!(hashes.contains_key("real.txt"));
}

#[test]
fn load_tasks_rejects_invalid_rubric_regex_and_duplicate_task_ids() {
    let dir = tempdir().expect("tempdir");
    let bad_regex_path = dir.path().join("bad_regex.jsonl");
    fs::write(
        &bad_regex_path,
        r#"{"id":"c-1","split":"control","prompt":"Hello","answer_any":["[unclosed"]}"#,
    )
    .unwrap();
    assert!(distill_core::load_tasks(&bad_regex_path, &[]).is_err());

    let dup_id_path = dir.path().join("dup.jsonl");
    fs::write(
        &dup_id_path,
        concat!(
            r#"{"id":"dup-1","split":"train","task_type":"exec","exec_kind":"jq","prompt":"A"}"#,
            "\n",
            r#"{"id":"dup-1","split":"eval","task_type":"exec","exec_kind":"jq","prompt":"B"}"#,
        ),
    )
    .unwrap();
    assert!(distill_core::load_tasks(&dup_id_path, &[]).is_err());
}
