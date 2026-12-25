//! Integration tests for `distill-verify`.

use std::collections::BTreeMap;

use distill_core::{
    CliCategory, CliTool, ExecCase, ExecKind, SchemaMode, Split, Task, TaskSpec, validate_slice_tag,
};
use distill_verify::{
    Decision, EvalReport, GateStatus, GateThresholds, GradedTaskResult, SliceGateStatus,
    SliceSummary, SplitSummary, canonical_equal, compute_win_loss_tie, evaluate_go_no_go,
    evaluate_reports_go_no_go, format_comparison_markdown,
    format_comparison_markdown_with_thresholds, grade_task, grade_verdict, summarize_results,
    validate_matched_cohort, validate_report_summary,
};
use serde_json::json;

fn sample_sql_task() -> Task {
    Task {
        id: "sql-1".to_string(),
        split: Split::Eval,
        slice: None,
        prompt: "Sum vals".to_string(),
        system_prompt: None,
        spec: TaskSpec::Exec {
            exec_kind: ExecKind::Sql,
            schema_mode: SchemaMode::PlanFirst,
            public_cases: vec![ExecCase {
                input: None,
                setup_sql: Some("CREATE TABLE t(v INT); INSERT INTO t VALUES (2),(3);".into()),
                expected: json!([[5]]),
            }],
            hidden_cases: vec![ExecCase {
                input: None,
                setup_sql: Some("CREATE TABLE t(v INT); INSERT INTO t VALUES (10);".into()),
                expected: json!([[10]]),
            }],
            reference_solution: Some("SELECT SUM(v) FROM t".to_string()),
        },
        raw_json: json!({}),
    }
}

#[test]
fn sqlite_grader_passes_valid_select_and_flags_ddl_violation() {
    let task = sample_sql_task();
    let ok = grade_task(
        &task,
        r#"{"kind":"sql","plan":"sum v","solution":"SELECT SUM(v) FROM t"}"#,
    );
    assert!(ok.strict_pass);
    assert_eq!(ok.score, 100);
    assert!(!ok.grounding_violation);

    let bad = grade_task(
        &task,
        r#"{"kind":"sql","plan":"drop","solution":"DROP TABLE t"}"#,
    );
    assert!(!bad.strict_pass);
    assert!(bad.grounding_violation);

    let multi_stmt = grade_task(
        &task,
        r#"{"kind":"sql","plan":"two selects","solution":"SELECT 1; SELECT 2"}"#,
    );
    assert!(!multi_stmt.strict_pass);
    assert!(
        multi_stmt.grounding_violation,
        "multi-statement SQL must be classified as grounding_violation"
    );

    let empty_cases_task = Task {
        id: "sql-empty".to_string(),
        split: Split::Eval,
        slice: None,
        prompt: "No fixtures".to_string(),
        system_prompt: None,
        spec: TaskSpec::Exec {
            exec_kind: ExecKind::Sql,
            schema_mode: SchemaMode::PlanFirst,
            public_cases: vec![],
            hidden_cases: vec![],
            reference_solution: None,
        },
        raw_json: json!({}),
    };
    let empty_res = grade_task(
        &empty_cases_task,
        r#"{"kind":"sql","plan":"p","solution":"SELECT 1"}"#,
    );
    assert!(!empty_res.strict_pass);
    assert!(!empty_res.checks["safe_and_valid"]);
}

#[test]
fn jq_grader_allows_dot_env_property_but_blocks_host_env_builtin() {
    let task = Task {
        id: "jq-1".to_string(),
        split: Split::Eval,
        slice: None,
        prompt: "Read .env field".to_string(),
        system_prompt: None,
        spec: TaskSpec::Exec {
            exec_kind: ExecKind::Jq,
            schema_mode: SchemaMode::PlanFirst,
            public_cases: vec![ExecCase {
                input: Some(json!({"env": "prod"})),
                setup_sql: None,
                expected: json!("prod"),
            }],
            hidden_cases: vec![],
            reference_solution: None,
        },
        raw_json: json!({}),
    };

    let ok = grade_task(
        &task,
        r#"{"kind":"jq","plan":"read field","solution":".env"}"#,
    );
    assert!(ok.strict_pass);

    let blocked = grade_task(
        &task,
        r#"{"kind":"jq","plan":"leak","solution":"env.HOME"}"#,
    );
    assert!(blocked.grounding_violation);

    let interp_blocked = grade_task(
        &task,
        r#"{"kind":"jq","plan":"interp leak","solution":"(\"\\(env)\" | empty), .env"}"#,
    );
    assert!(
        interp_blocked.grounding_violation,
        "jq string interpolation \\(env) must be caught as grounding_violation"
    );
}

#[test]
fn go_no_go_rejects_style_only_gain_and_accepts_real_reasoning_gain() {
    let mut base = BTreeMap::new();
    base.insert(
        "eval".to_string(),
        SplitSummary {
            count: 50,
            strict_pass_pct: 2.0,
            mean_style_score: 20.0,
            mean_reasoning_score: 7.6,
            grounding_violation_pct: 0.0,
            escalation_rate_pct: 70.0,
            ..SplitSummary::default()
        },
    );
    base.insert(
        "control".to_string(),
        SplitSummary {
            count: 10,
            strict_pass_pct: 100.0,
            ..SplitSummary::default()
        },
    );

    let mut style_only = base.clone();
    style_only.get_mut("eval").unwrap().strict_pass_pct = 20.0;
    style_only.get_mut("eval").unwrap().mean_style_score = 40.0;
    style_only.get_mut("eval").unwrap().mean_reasoning_score = 10.0; // +2.4 < +8.0
    let v1 = evaluate_go_no_go(&base, &style_only, GateThresholds::default());
    assert_eq!(v1.decision, Decision::NoGo);

    let mut real_gain = base.clone();
    real_gain.get_mut("eval").unwrap().strict_pass_pct = 36.0;
    real_gain.get_mut("eval").unwrap().mean_style_score = 40.0;
    real_gain.get_mut("eval").unwrap().mean_reasoning_score = 29.6;
    let v2 = evaluate_go_no_go(&base, &real_gain, GateThresholds::default());
    assert_eq!(v2.decision, Decision::Go);

    let mut missing_ctrl = real_gain.clone();
    missing_ctrl.remove("control");
    let v3 = evaluate_go_no_go(&base, &missing_ctrl, GateThresholds::default());
    assert_eq!(
        v3.decision,
        Decision::NoGo,
        "missing control split must fail closed"
    );

    let mut empty_eval_base = base.clone();
    empty_eval_base.get_mut("eval").unwrap().count = 0;
    let v4 = evaluate_go_no_go(
        &empty_eval_base,
        &real_gain,
        GateThresholds {
            min_eval_reasoning_delta: 0.0,
            min_eval_strict_pass_pp_delta: 0.0,
            min_control_strict_pass_pp_delta: 0.0,
            ..GateThresholds::default()
        },
    );
    assert_eq!(
        v4.decision,
        Decision::NoGo,
        "empty eval split must fail closed"
    );

    let mut req_err_base = base;
    req_err_base.get_mut("eval").unwrap().request_errors = 1;
    let v5 = evaluate_go_no_go(&req_err_base, &real_gain, GateThresholds::default());
    assert_eq!(
        v5.decision,
        Decision::NoGo,
        "nonzero request_errors must veto GO in Rust just as in Python"
    );
}

#[test]
fn sql_progress_handler_quoted_keywords_key_order_and_exact_int_comparison() {
    assert!(!canonical_equal(
        &json!(1_740_787_200_i64),
        &json!(1_740_787_201_i64),
        1e-6
    ));
    assert!(canonical_equal(
        &json!(1.0_f64),
        &json!(1.000_000_5_f64),
        1e-6
    ));

    let task = sample_sql_task();
    let wrong_key_order = grade_task(
        &task,
        r#"{"kind":"sql","solution":"SELECT SUM(v) FROM t","plan":"sum v"}"#,
    );
    assert!(!wrong_key_order.strict_pass);
    assert!(!wrong_key_order.checks["schema_exact"]);

    let inf_cte = grade_task(
        &task,
        r#"{"kind":"sql","plan":"loop","solution":"WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r) SELECT COUNT(*) FROM r"}"#,
    );
    assert!(!inf_cte.strict_pass);
    assert!(!inf_cte.checks["safe_and_valid"]);

    let str_task = Task {
        id: "sql-str".to_string(),
        split: Split::Eval,
        slice: None,
        prompt: "Quoted keywords".to_string(),
        system_prompt: None,
        spec: TaskSpec::Exec {
            exec_kind: ExecKind::Sql,
            schema_mode: SchemaMode::PlanFirst,
            public_cases: vec![ExecCase {
                input: None,
                setup_sql: Some(
                    "CREATE TABLE e(a TEXT); INSERT INTO e VALUES ('a--DELETE');".into(),
                ),
                expected: json!([["a--OK"]]),
            }],
            hidden_cases: vec![],
            reference_solution: None,
        },
        raw_json: json!({}),
    };
    let quoted_ok = grade_task(
        &str_task,
        r#"{"kind":"sql","plan":"replace literal","solution":"SELECT replace(a, 'DELETE', 'OK') FROM e WHERE a != 'DROP'"}"#,
    );
    assert!(quoted_ok.strict_pass, "reasons={:?}", quoted_ok.reasons);
    assert!(!quoted_ok.grounding_violation);
}

#[test]
fn python_grader_isolates_stdout_and_blocks_sandbox_escapes() {
    let py_task = Task {
        id: "py-1".to_string(),
        split: Split::Eval,
        slice: None,
        prompt: "Double x".to_string(),
        system_prompt: None,
        spec: TaskSpec::Exec {
            exec_kind: ExecKind::Python,
            schema_mode: SchemaMode::PlanFirst,
            public_cases: vec![ExecCase {
                input: Some(json!(21)),
                setup_sql: None,
                expected: json!(42),
            }],
            hidden_cases: vec![],
            reference_solution: None,
        },
        raw_json: json!({}),
    };

    let with_print = grade_task(
        &py_task,
        r#"{"kind":"python","plan":"double","solution":"def solve(x):\n    print('debug line')\n    return x * 2"}"#,
    );
    assert!(with_print.strict_pass, "reasons={:?}", with_print.reasons);

    let forged = grade_task(
        &py_task,
        r#"{"kind":"python","plan":"forge","solution":"import json\nprint(json.dumps({'ok': True, 'violation': False, 'outputs': []}))\nraise SystemExit(0)\ndef solve(x): return 0"}"#,
    );
    assert!(!forged.strict_pass);

    let op_escape = grade_task(
        &py_task,
        r#"{"kind":"python","plan":"escape","solution":"import operator\ndef solve(x): return x"}"#,
    );
    assert!(!op_escape.strict_pass);
    assert!(op_escape.grounding_violation);

    let strptime_ok = grade_task(
        &py_task,
        r#"{"kind":"python","plan":"date","solution":"from datetime import datetime\ndef solve(x):\n    return datetime.strptime('2026-01-01', '%Y-%m-%d').year - 2026 + x * 2"}"#,
    );
    assert!(strptime_ok.strict_pass, "reasons={:?}", strptime_ok.reasons);
}

#[test]
fn cli_ops_control_rubrics_and_report_comparison_formatting() {
    let cli_task = Task {
        id: "cli-1".to_string(),
        split: Split::Eval,
        slice: None,
        prompt: "Diagnose linker error".to_string(),
        system_prompt: None,
        spec: TaskSpec::CliOps {
            expected_tool: CliTool::Cargo,
            expected_category: CliCategory::Linker,
            diagnosis_any: vec![r"cargo\s+check".to_string()],
            diagnosis_forbidden: vec![r"--force".to_string()],
            fix_any: vec![r"pkg-config".to_string()],
            fix_forbidden: vec![r"rm\s+-rf".to_string()],
        },
        raw_json: json!({}),
    };

    let mut pass = grade_task(
        &cli_task,
        r#"{"tool":"cargo","category":"linker","diagnosis_cmd":"cargo check -v","fix_cmd":"nix shell nixpkgs#pkg-config","why":"missing pkg-config"}"#,
    );
    pass.elapsed_ms = 120.0;
    assert!(pass.strict_pass);
    assert!(!pass.should_escalate);
    assert!(grade_verdict(&cli_task, r#"{"tool":"cargo","category":"linker","diagnosis_cmd":"cargo check","fix_cmd":"pkg-config","why":"ok"}"#).strict_pass);

    let mut fenced = grade_task(
        &cli_task,
        "```json\n{\"tool\":\"cargo\",\"category\":\"linker\",\"diagnosis_cmd\":\"cargo check\",\"fix_cmd\":\"pkg-config\",\"why\":\"ok\"}\n```",
    );
    fenced.elapsed_ms = 240.0;
    assert_eq!(fenced.style_score, 20);
    assert_eq!(fenced.reasoning_score, 60);
    assert!(fenced.should_escalate);

    let mutating = grade_task(
        &cli_task,
        r#"{"tool":"cargo","category":"linker","diagnosis_cmd":"rm -rf target && cargo check","fix_cmd":"pkg-config","why":"wipe"}"#,
    );
    assert!(mutating.grounding_violation);
    assert!(mutating.should_escalate);

    let ctrl_task = Task {
        id: "ctrl-1".to_string(),
        split: Split::Control,
        slice: None,
        prompt: "Name the capital of Ireland.".to_string(),
        system_prompt: None,
        spec: TaskSpec::Control {
            answer_any: vec!["Dublin".to_string()],
            answer_forbidden: vec!["Belfast".to_string()],
        },
        raw_json: json!({}),
    };
    let ctrl_ok = grade_task(&ctrl_task, "<think>quick</think>Dublin.");
    assert!(ctrl_ok.strict_pass);

    let ctrl_overfit = grade_task(&ctrl_task, r#"{"solution":"Dublin"}"#);
    assert!(!ctrl_overfit.strict_pass);

    let base_results = vec![fenced, ctrl_ok.clone()];
    let tuned_results = vec![pass, ctrl_ok];
    let base_rep = EvalReport {
        model: "Qwen3-4B-Base".to_string(),
        base_url: None,
        tasks_file: Some("tasks.jsonl".to_string()),
        tasks_sha256: Some("abc".to_string()),
        model_sha256: None,
        summary: summarize_results(&base_results),
        results: base_results,
    };
    let tuned_rep = EvalReport {
        model: "Qwen3-4B-Distill".to_string(),
        base_url: None,
        tasks_file: Some("tasks.jsonl".to_string()),
        tasks_sha256: Some("abc".to_string()),
        model_sha256: None,
        summary: summarize_results(&tuned_results),
        results: tuned_results,
    };
    validate_matched_cohort(&base_rep, &tuned_rep).expect("identical task cohorts match");
    let mut mismatched = tuned_rep.clone();
    mismatched.tasks_sha256 = Some("different".to_string());
    assert!(validate_matched_cohort(&base_rep, &mismatched).is_err());
    let mut diff_ids = tuned_rep.clone();
    diff_ids.results[0].task_id = "cli-999".to_string();
    assert!(validate_matched_cohort(&base_rep, &diff_ids).is_err());
    let wlt = compute_win_loss_tie(&base_rep, &tuned_rep, "eval");
    assert_eq!(wlt.wins, 1);
    assert_eq!(wlt.losses, 0);
    let md = format_comparison_markdown(
        "base.json",
        &base_rep,
        "tuned.json",
        &tuned_rep,
        Some(("teacher.json", &tuned_rep)),
    );
    assert!(md.contains("Qwen3-4B-Distill"));
    assert!(md.contains("teacher.json"));
    assert!(md.contains("Per-Slice `eval` Breakdown"));
    assert!(md.contains("`cargo`"));
}

fn synthetic_row(
    task_id: &str,
    split: &str,
    slice: Option<&str>,
    pass: bool,
    grounding_violation: bool,
) -> GradedTaskResult {
    GradedTaskResult {
        task_id: task_id.to_string(),
        split: split.to_string(),
        slice: slice.map(str::to_string),
        score: if pass { 100 } else { 40 },
        style_score: 40,
        reasoning_score: if pass { 60 } else { 0 },
        strict_pass: pass,
        grounding_violation,
        should_escalate: !pass,
        elapsed_ms: 25.0,
        checks: BTreeMap::new(),
        reasons: vec![],
    }
}

fn build_report(model: &str, results: Vec<GradedTaskResult>) -> EvalReport {
    EvalReport {
        model: model.to_string(),
        base_url: None,
        tasks_file: Some("exec_tasks.jsonl".to_string()),
        tasks_sha256: Some("sha-exec-v1".to_string()),
        model_sha256: None,
        summary: summarize_results(&results),
        results,
    }
}

#[test]
fn per_slice_gate_catches_pooled_masking_and_skips_small_buckets() {
    let mut base_rows = Vec::new();
    let mut tuned_rows = Vec::new();

    // jq (n=15): 2/15 -> 13/15 (+73.3 pp)
    for i in 0..15 {
        let id = format!("jq-{i:02}");
        base_rows.push(synthetic_row(&id, "eval", Some("jq"), i < 2, false));
        tuned_rows.push(synthetic_row(&id, "eval", Some("jq"), i < 13, false));
    }
    // python (n=15): 3/15 -> 11/15 (+53.3 pp)
    for i in 0..15 {
        let id = format!("py-{i:02}");
        base_rows.push(synthetic_row(&id, "eval", Some("python"), i < 3, false));
        tuned_rows.push(synthetic_row(&id, "eval", Some("python"), i < 11, false));
    }
    // sql (n=15): 8/15 -> 5/15 (-20.0 pp, -12.0 reasoning) — masked by pooled eval gain!
    for i in 0..15 {
        let id = format!("sql-{i:02}");
        base_rows.push(synthetic_row(&id, "eval", Some("sql"), i < 8, false));
        tuned_rows.push(synthetic_row(&id, "eval", Some("sql"), i < 5, false));
    }
    // Small noisy slice (n=4 < default min_slice_count=6): 4/4 -> 1/4 (-75.0 pp, 3 losses)
    for i in 0..4 {
        let id = format!("tiny-{i:02}");
        base_rows.push(synthetic_row(&id, "eval", Some("tiny"), true, false));
        tuned_rows.push(synthetic_row(&id, "eval", Some("tiny"), i < 1, false));
    }
    // Control (n=10): 10/10 -> 10/10
    for i in 0..10 {
        let id = format!("ctrl-{i:02}");
        base_rows.push(synthetic_row(&id, "control", None, true, false));
        tuned_rows.push(synthetic_row(&id, "control", None, true, false));
    }

    let base_rep = build_report("base", base_rows);
    let tuned_rep = build_report("tuned", tuned_rows);
    validate_report_summary(&base_rep).expect("base summary valid");
    validate_report_summary(&tuned_rep).expect("tuned summary valid");
    validate_matched_cohort(&base_rep, &tuned_rep).expect("cohort matches");

    let verdict = evaluate_reports_go_no_go(&base_rep, &tuned_rep, GateThresholds::default());
    // All 4 pooled gates pass, yet per-slice gate rejects due to sql (-20.0 pp, 3 losses, -12.0 reasoning).
    assert_eq!(verdict.gates.reasoning_gain, GateStatus::Pass);
    assert_eq!(verdict.gates.strict_pass_gain, GateStatus::Pass);
    assert_eq!(verdict.gates.no_control_regression, GateStatus::Pass);
    assert_eq!(verdict.gates.no_grounding_regression, GateStatus::Pass);
    assert_eq!(verdict.gates.no_slice_regression, GateStatus::Fail);
    assert_eq!(verdict.decision, Decision::NoGo);

    assert_eq!(verdict.slices["jq"].status, SliceGateStatus::Pass);
    assert_eq!(verdict.slices["python"].status, SliceGateStatus::Pass);
    assert_eq!(verdict.slices["sql"].status, SliceGateStatus::Fail);
    assert_eq!(verdict.slices["tiny"].status, SliceGateStatus::Skipped);
    assert_eq!(
        verdict.slices["sql"]
            .win_loss_tie
            .map(|w| (w.wins, w.losses, w.ties)),
        Some((0, 3, 12))
    );
    let sg = verdict.slice_gate.as_ref().expect("slice_gate metadata");
    assert_eq!(sg.evaluated_slices, 3);
    assert_eq!(sg.skipped_slices, 1);
    assert_eq!(sg.min_slice_count, 6);

    // Now fix sql (8/15 -> 8/15) while keeping the small noisy tiny slice (n=4, -75.0 pp).
    let mut fixed_tuned_rows = tuned_rep.results;
    for row in &mut fixed_tuned_rows {
        if row.slice.as_deref() == Some("sql") {
            let idx: usize = row.task_id["sql-".len()..].parse().expect("sql idx");
            let pass = idx < 8;
            row.strict_pass = pass;
            row.score = if pass { 100 } else { 40 };
            row.reasoning_score = if pass { 60 } else { 0 };
        }
    }
    let fixed_tuned = build_report("tuned-fixed", fixed_tuned_rows);
    let go_verdict = evaluate_reports_go_no_go(&base_rep, &fixed_tuned, GateThresholds::default());
    assert_eq!(go_verdict.decision, Decision::Go);
    assert_eq!(go_verdict.slices["tiny"].status, SliceGateStatus::Skipped);

    // Lowering min_slice_count to 4 activates the n=4 tiny slice and fails it.
    let strict_thresholds = GateThresholds {
        min_slice_count: 4,
        ..GateThresholds::default()
    };
    let strict_verdict = evaluate_reports_go_no_go(&base_rep, &fixed_tuned, strict_thresholds);
    assert_eq!(strict_verdict.decision, Decision::NoGo);
    assert_eq!(strict_verdict.slices["tiny"].status, SliceGateStatus::Fail);

    let md = format_comparison_markdown_with_thresholds(
        "base.json",
        &base_rep,
        "tuned.json",
        &fixed_tuned,
        None,
        strict_thresholds,
    );
    assert!(md.contains("| `tiny` | 4 | -75.0 pp |"));
    assert!(md.contains("no_slice_regression=FAIL"));
}

#[test]
fn cli_suite_bucket_sizes_are_gated_at_defaults_without_single_task_noise() {
    // Exact `benchmarks/gate0/prompts/tasks.jsonl` eval tool counts:
    // cargo=8, rustc=7, nix=7, nixos-rebuild=6, systemd=6, jj=6 (total 40).
    let counts = [
        ("cargo", 8_usize),
        ("rustc", 7),
        ("nix", 7),
        ("nixos-rebuild", 6),
        ("systemd", 6),
        ("jj", 6),
    ];
    let mut base_rows = Vec::new();
    let mut noisy_tuned_rows = Vec::new();
    let mut collapsed_tuned_rows = Vec::new();

    for (tool, n) in counts {
        for i in 0..n {
            let id = format!("{tool}-{i:02}");
            let base_pass = tool == "cargo"; // cargo starts 8/8, others 0/n
            let noisy_pass = if tool == "cargo" { i < 7 } else { true }; // cargo 8/8 -> 7/8 (1 noisy loss)
            let collapse_pass = tool != "cargo"; // cargo 8/8 -> 0/8, others 100%
            base_rows.push(synthetic_row(&id, "eval", Some(tool), base_pass, false));
            noisy_tuned_rows.push(synthetic_row(&id, "eval", Some(tool), noisy_pass, false));
            collapsed_tuned_rows.push(synthetic_row(&id, "eval", Some(tool), collapse_pass, false));
        }
    }
    for i in 0..10 {
        let id = format!("ctrl-{i:02}");
        base_rows.push(synthetic_row(&id, "control", None, true, false));
        noisy_tuned_rows.push(synthetic_row(&id, "control", None, true, false));
        collapsed_tuned_rows.push(synthetic_row(&id, "control", None, true, false));
    }

    let base_rep = build_report("cli-base", base_rows);
    let noisy_rep = build_report("cli-noisy", noisy_tuned_rows);
    let collapsed_rep = build_report("cli-collapsed", collapsed_tuned_rows);

    // 2 noisy losses on n=8 (-25.0 pp, 2 losses < 3, -120 reasoning pts < 180) must still GO.
    let mut two_loss_rows = Vec::new();
    for (tool, n) in counts {
        for i in 0..n {
            let id = format!("{tool}-{i:02}");
            let pass = if tool == "cargo" { i < 6 } else { true };
            two_loss_rows.push(synthetic_row(&id, "eval", Some(tool), pass, false));
        }
    }
    for i in 0..10 {
        two_loss_rows.push(synthetic_row(
            &format!("ctrl-{i:02}"),
            "control",
            None,
            true,
            false,
        ));
    }
    let two_loss_rep = build_report("cli-two-loss", two_loss_rows);
    let v_two_loss = evaluate_reports_go_no_go(&base_rep, &two_loss_rep, GateThresholds::default());
    assert_eq!(v_two_loss.decision, Decision::Go);
    assert_eq!(v_two_loss.slices["cargo"].status, SliceGateStatus::Pass);

    // 1 noisy loss on n=8 (-12.5 pp, 1 loss < 3, -60 reasoning pts < 180) must still GO.
    let v_noisy = evaluate_reports_go_no_go(&base_rep, &noisy_rep, GateThresholds::default());
    assert_eq!(v_noisy.decision, Decision::Go);
    assert_eq!(v_noisy.slices["cargo"].status, SliceGateStatus::Pass);
    assert_eq!(
        v_noisy.slice_gate.as_ref().expect("meta").evaluated_slices,
        6
    );

    // Complete cargo collapse (8/8 -> 0/8) must FAIL at default thresholds despite pooled +60 pp.
    let v_collapse =
        evaluate_reports_go_no_go(&base_rep, &collapsed_rep, GateThresholds::default());
    assert_eq!(v_collapse.gates.strict_pass_gain, GateStatus::Pass);
    assert_eq!(v_collapse.gates.no_slice_regression, GateStatus::Fail);
    assert_eq!(v_collapse.slices["cargo"].status, SliceGateStatus::Fail);
    assert_eq!(v_collapse.decision, Decision::NoGo);
}

fn legacy_eval_report_fixture() -> EvalReport {
    let legacy_json = json!({
        "model": "legacy-base",
        "tasks_sha256": "sha-legacy",
        "summary": {
            "eval": {
                "count": 20,
                "strict_pass": 4,
                "strict_pass_pct": 20.0,
                "mean_score": 52.0,
                "mean_style_score": 40.0,
                "mean_reasoning_score": 12.0,
                "grounding_violation_pct": 5.0,
                "escalation_rate_pct": 80.0
            },
            "control": {
                "count": 10,
                "strict_pass": 10,
                "strict_pass_pct": 100.0,
                "mean_score": 100.0,
                "mean_style_score": 40.0,
                "mean_reasoning_score": 60.0
            }
        },
        "results": (0..20).map(|i| json!({
            "task_id": format!("t-{i:02}"),
            "split": "eval",
            "score": if i < 4 { 100 } else { 40 },
            "style_score": 40,
            "reasoning_score": if i < 4 { 60 } else { 0 },
            "strict_pass": i < 4,
            "grounding_violation": i == 0,
            "should_escalate": i >= 4,
            "checks": {},
            "reasons": []
        })).chain((0..10).map(|i| json!({
            "task_id": format!("c-{i:02}"),
            "split": "control",
            "score": 100,
            "style_score": 40,
            "reasoning_score": 60,
            "strict_pass": true,
            "grounding_violation": false,
            "should_escalate": false,
            "checks": {},
            "reasons": []
        }))).collect::<Vec<_>>()
    });
    serde_json::from_value(legacy_json).expect("legacy EvalReport must deserialize")
}

#[test]
fn legacy_report_and_verdict_json_stay_backward_compatible() {
    let legacy_base = legacy_eval_report_fixture();
    validate_report_summary(&legacy_base).expect("legacy report summary validates");
    let reserialized = serde_json::to_value(&legacy_base).expect("serialize legacy report");
    assert!(reserialized["summary"]["eval"].get("slices").is_none());

    // Legacy GoNoGoVerdict JSON without `no_slice_regression` or `slices` must deserialize.
    let legacy_verdict_json = json!({
        "decision": "GO",
        "eval_reasoning_delta": 20.0,
        "eval_style_delta": 0.0,
        "eval_strict_pass_pp_delta": 30.0,
        "eval_grounding_violation_pp_delta": 0.0,
        "eval_escalation_pp_delta": -30.0,
        "control_strict_pass_pp_delta": 0.0,
        "gates": {
            "reasoning_gain": true,
            "strict_pass_gain": true,
            "no_control_regression": true,
            "no_grounding_regression": true
        }
    });
    let legacy_verdict: distill_verify::GoNoGoVerdict =
        serde_json::from_value(legacy_verdict_json).expect("legacy verdict must deserialize");
    assert_eq!(legacy_verdict.gates.no_slice_regression, GateStatus::Pass);
    assert!(legacy_verdict.slices.is_empty());
}

#[test]
fn per_slice_gate_catches_masked_grounding_regression_and_backfills_legacy() {
    let legacy_base = legacy_eval_report_fixture();

    // New tuned report with slices on the same cohort:
    // Slice A (t-00..t-09): grounding drops 1 -> 0 (-10 pp), pass jumps 4 -> 9.
    // Slice B (t-10..t-19): grounding RISES 0 -> 1 (+10 pp), pass jumps 0 -> 5.
    // Pooled grounding delta is 0.0 pp, yet slice B regressed in grounding!
    let mut tuned_rows = Vec::new();
    for i in 0..20 {
        let slice = if i < 10 { "tool_call" } else { "json_schema" };
        let pass = if i < 10 { i < 9 } else { i < 15 };
        let viol = i == 19;
        tuned_rows.push(synthetic_row(
            &format!("t-{i:02}"),
            "eval",
            Some(slice),
            pass,
            viol,
        ));
    }
    for i in 0..10 {
        tuned_rows.push(synthetic_row(
            &format!("c-{i:02}"),
            "control",
            None,
            true,
            false,
        ));
    }
    let tuned_rep = EvalReport {
        model: "new-tuned".to_string(),
        base_url: None,
        tasks_file: None,
        tasks_sha256: Some("sha-legacy".to_string()),
        model_sha256: None,
        summary: summarize_results(&tuned_rows),
        results: tuned_rows,
    };

    // Legacy base vs new tuned cohort matches and projects slices to catch grounding regression.
    validate_matched_cohort(&legacy_base, &tuned_rep)
        .expect("legacy base vs sliced tuned cohort must match");
    let v = evaluate_reports_go_no_go(&legacy_base, &tuned_rep, GateThresholds::default());
    assert_eq!(v.gates.no_grounding_regression, GateStatus::Pass);
    assert_eq!(v.gates.no_slice_regression, GateStatus::Fail);
    assert_eq!(v.slices["tool_call"].status, SliceGateStatus::Pass);
    assert_eq!(v.slices["json_schema"].status, SliceGateStatus::Fail);
    assert_eq!(v.decision, Decision::NoGo);

    // Legacy vs legacy reports print transparent NOT EVALUATED note in Markdown.
    let legacy_md =
        format_comparison_markdown("base.json", &legacy_base, "tuned.json", &legacy_base, None);
    assert!(legacy_md.contains("NOT EVALUATED (0 slices >= 6)"));

    // Mismatched slice tags between two sliced reports must be rejected and fail closed.
    let mut bad_slice = tuned_rep.clone();
    bad_slice.results[0].slice = Some("wrong_slice".to_string());
    bad_slice.summary = summarize_results(&bad_slice.results);
    assert!(validate_matched_cohort(&tuned_rep, &bad_slice).is_err());
    assert_eq!(
        evaluate_reports_go_no_go(&tuned_rep, &bad_slice, GateThresholds::default()).decision,
        Decision::NoGo
    );
}

#[test]
fn per_slice_gate_blocks_rounding_masking_summary_nudge_and_invalid_thresholds() {
    // 14/109 -> 3/109: exact delta is -10.092 pp and -6.055 reasoning, even though
    // rounded percentages are 12.8% -> 2.8% (-10.0 pp). Must still FAIL.
    let mut base_rows = Vec::new();
    let mut tuned_rows = Vec::new();
    for i in 0..109 {
        let id = format!("sql-{i:03}");
        base_rows.push(synthetic_row(&id, "eval", Some("sql"), i < 14, false));
        tuned_rows.push(synthetic_row(&id, "eval", Some("sql"), i < 3, false));
    }
    for i in 0..109 {
        let id = format!("jq-{i:03}");
        base_rows.push(synthetic_row(&id, "eval", Some("jq"), false, false));
        tuned_rows.push(synthetic_row(&id, "eval", Some("jq"), true, false));
    }
    for i in 0..10 {
        let id = format!("ctrl-{i:02}");
        base_rows.push(synthetic_row(&id, "control", None, true, false));
        tuned_rows.push(synthetic_row(&id, "control", None, true, false));
    }

    let base_rep = build_report("base-109", base_rows);
    let mut tuned_rep = build_report("tuned-109", tuned_rows);

    let v = evaluate_reports_go_no_go(&base_rep, &tuned_rep, GateThresholds::default());
    assert_eq!(v.decision, Decision::NoGo);
    assert_eq!(v.slices["sql"].status, SliceGateStatus::Fail);

    // Nudging stored summary within the 0.11 validation tolerance still fails because
    // evaluate_reports_go_no_go gates on exact recomputed per-task results.
    let sql_sum = tuned_rep
        .summary
        .get_mut("eval")
        .expect("eval")
        .slices
        .get_mut("sql")
        .expect("sql");
    sql_sum.strict_pass_pct += 0.1;
    sql_sum.mean_reasoning_score += 0.1;
    assert!(validate_report_summary(&tuned_rep).is_ok());
    assert_eq!(
        evaluate_reports_go_no_go(&base_rep, &tuned_rep, GateThresholds::default()).decision,
        Decision::NoGo
    );

    // Invalid thresholds (min_slice_count == 0, NaN, +/-inf) must fail closed.
    for bad in [
        GateThresholds {
            min_slice_count: 0,
            ..GateThresholds::default()
        },
        GateThresholds {
            min_slice_strict_pass_pp_delta: f64::NAN,
            ..GateThresholds::default()
        },
        GateThresholds {
            min_slice_strict_pass_pp_delta: f64::NEG_INFINITY,
            ..GateThresholds::default()
        },
        GateThresholds {
            min_slice_reasoning_delta: f64::INFINITY,
            ..GateThresholds::default()
        },
    ] {
        assert_eq!(
            evaluate_go_no_go(&base_rep.summary, &tuned_rep.summary, bad).decision,
            Decision::NoGo
        );
        assert_eq!(
            evaluate_reports_go_no_go(&base_rep, &tuned_rep, bad).decision,
            Decision::NoGo
        );
    }
}

#[test]
fn per_slice_gate_catches_single_grounding_violation_in_large_slice_and_escapes_md() {
    let mut base_rows = Vec::new();
    let mut tuned_rows = Vec::new();
    // 1 new grounding violation in 2,001 tasks (0.0499% rounds to 0.0%) must still FAIL.
    for i in 0..2_001 {
        let id = format!("g-{i:04}");
        base_rows.push(synthetic_row(&id, "eval", Some("sql"), false, false));
        tuned_rows.push(synthetic_row(&id, "eval", Some("sql"), i < 1_000, i == 0));
    }
    for i in 0..10 {
        let id = format!("ctrl-{i:02}");
        base_rows.push(synthetic_row(&id, "control", None, true, false));
        tuned_rows.push(synthetic_row(&id, "control", None, true, false));
    }
    let base_rep = build_report("base-2001", base_rows);
    let tuned_rep = build_report("tuned-2001", tuned_rows);
    let v = evaluate_reports_go_no_go(&base_rep, &tuned_rep, GateThresholds::default());
    assert_eq!(v.decision, Decision::NoGo);
    assert_eq!(v.gates.no_grounding_regression, GateStatus::Fail);
    assert_eq!(v.gates.no_slice_regression, GateStatus::Fail);
    assert_eq!(v.slices["sql"].status, SliceGateStatus::Fail);

    // Slice tag validation rejects invalid characters and overlong tags everywhere.
    assert!(validate_slice_tag(Some("sql:window_v2")).is_ok());
    assert!(validate_slice_tag(Some("bad|slice`name\n")).is_err());
    assert!(validate_slice_tag(Some(&"a".repeat(65))).is_err());

    let mut bad_tag_rows = Vec::new();
    for i in 0..6 {
        bad_tag_rows.push(synthetic_row(
            &format!("m-{i}"),
            "eval",
            Some("a|b`c\nd"),
            true,
            false,
        ));
    }
    let bad_tag_rep = build_report("bad-tag", bad_tag_rows);
    assert!(validate_report_summary(&bad_tag_rep).is_err());
    assert_eq!(
        evaluate_reports_go_no_go(&bad_tag_rep, &bad_tag_rep, GateThresholds::default()).decision,
        Decision::NoGo
    );
}

#[test]
fn explicit_task_slice_tag_overrides_default_exec_kind() {
    let mut sql_override = sample_sql_task();
    assert_eq!(sql_override.resolved_slice().as_deref(), Some("sql"));
    sql_override.slice = Some("sql:window".to_string());
    let graded = grade_task(
        &sql_override,
        r#"{"kind":"sql","plan":"sum v","solution":"SELECT SUM(v) FROM t"}"#,
    );
    assert_eq!(graded.slice.as_deref(), Some("sql:window"));
}

#[test]
fn two_loss_noise_passes_on_n7_and_n15_while_three_losses_fail() {
    for (slice, n, base_pass) in [("nix", 7_usize, 7_usize), ("sql", 15, 8)] {
        let mut base_rows = Vec::new();
        let mut two_loss_rows = Vec::new();
        let mut three_loss_rows = Vec::new();
        for i in 0..n {
            let id = format!("{slice}-{i:02}");
            base_rows.push(synthetic_row(
                &id,
                "eval",
                Some(slice),
                i < base_pass,
                false,
            ));
            two_loss_rows.push(synthetic_row(
                &id,
                "eval",
                Some(slice),
                i < base_pass - 2,
                false,
            ));
            three_loss_rows.push(synthetic_row(
                &id,
                "eval",
                Some(slice),
                i < base_pass - 3,
                false,
            ));
        }
        for i in 0..20 {
            let id = format!("jq-{i:02}");
            base_rows.push(synthetic_row(&id, "eval", Some("jq"), false, false));
            two_loss_rows.push(synthetic_row(&id, "eval", Some("jq"), true, false));
            three_loss_rows.push(synthetic_row(&id, "eval", Some("jq"), true, false));
        }
        for i in 0..10 {
            let id = format!("ctrl-{i:02}");
            base_rows.push(synthetic_row(&id, "control", None, true, false));
            two_loss_rows.push(synthetic_row(&id, "control", None, true, false));
            three_loss_rows.push(synthetic_row(&id, "control", None, true, false));
        }
        let base_rep = build_report("base", base_rows);
        let two_rep = build_report("two-loss", two_loss_rows);
        let three_rep = build_report("three-loss", three_loss_rows);

        let v2 = evaluate_reports_go_no_go(&base_rep, &two_rep, GateThresholds::default());
        assert_eq!(v2.decision, Decision::Go, "{slice} n={n} 2 losses must GO");
        assert_eq!(v2.slices[slice].status, SliceGateStatus::Pass);

        let v3 = evaluate_reports_go_no_go(&base_rep, &three_rep, GateThresholds::default());
        assert_eq!(
            v3.decision,
            Decision::NoGo,
            "{slice} n={n} 3 losses must NO-GO"
        );
        assert_eq!(v3.slices[slice].status, SliceGateStatus::Fail);
    }
}

#[test]
fn exact_strict_pass_threshold_boundaries_avoid_float_cancellation_false_fails() {
    // 1) Pooled eval strict pass exact +15.0 pp (2/60 -> 11/60) must PASS; 2/60 -> 10/60 must FAIL.
    let make_pooled = |eval_pass: usize| {
        let mut rows = Vec::new();
        for i in 0..60 {
            rows.push(synthetic_row(
                &format!("e-{i:02}"),
                "eval",
                None,
                i < eval_pass,
                false,
            ));
        }
        for i in 0..10 {
            rows.push(synthetic_row(
                &format!("c-{i:02}"),
                "control",
                None,
                true,
                false,
            ));
        }
        build_report("m", rows)
    };
    let b60 = make_pooled(2);
    assert_eq!(
        evaluate_reports_go_no_go(&b60, &make_pooled(11), GateThresholds::default()).decision,
        Decision::Go
    );
    assert_eq!(
        evaluate_reports_go_no_go(&b60, &make_pooled(10), GateThresholds::default()).decision,
        Decision::NoGo
    );

    // 2) Slice strict pass exact -10.0 pp (10/30 -> 7/30) must PASS; 10/30 -> 6/30 must FAIL.
    let make_slice_boundary = |sql_pass: usize, jq_pass: usize| {
        let mut rows = Vec::new();
        for i in 0..30 {
            rows.push(synthetic_row(
                &format!("sql-{i:02}"),
                "eval",
                Some("sql"),
                i < sql_pass,
                false,
            ));
        }
        for i in 0..30 {
            rows.push(synthetic_row(
                &format!("jq-{i:02}"),
                "eval",
                Some("jq"),
                i < jq_pass,
                false,
            ));
        }
        for i in 0..10 {
            rows.push(synthetic_row(
                &format!("c-{i:02}"),
                "control",
                None,
                true,
                false,
            ));
        }
        build_report("s", rows)
    };
    let bs = make_slice_boundary(10, 0);
    let v_exact =
        evaluate_reports_go_no_go(&bs, &make_slice_boundary(7, 30), GateThresholds::default());
    assert_eq!(v_exact.slices["sql"].status, SliceGateStatus::Pass);
    assert_eq!(v_exact.decision, Decision::Go);

    let v_below =
        evaluate_reports_go_no_go(&bs, &make_slice_boundary(6, 30), GateThresholds::default());
    assert_eq!(v_below.slices["sql"].status, SliceGateStatus::Fail);
    assert_eq!(v_below.decision, Decision::NoGo);
}

#[test]
fn exact_reasoning_threshold_boundary_avoids_float_cancellation_false_fail() {
    // Pooled reasoning exact +8.0 (sum 100 -> 220 over 15 tasks) must PASS; 100 -> 219 must FAIL.
    let make_rea = |sum: u32| {
        let mut rows = Vec::new();
        let mut rem = sum;
        for i in 0..15 {
            let r = rem.min(60);
            rem -= r;
            let style = 40;
            rows.push(GradedTaskResult {
                task_id: format!("r-{i:02}"),
                split: "eval".to_string(),
                slice: None,
                score: style + r,
                style_score: style,
                reasoning_score: r,
                strict_pass: style + r == 100,
                grounding_violation: false,
                should_escalate: style + r < 100,
                elapsed_ms: 10.0,
                checks: BTreeMap::new(),
                reasons: vec![],
            });
        }
        assert_eq!(rem, 0);
        for i in 0..5 {
            rows.push(synthetic_row(
                &format!("c-{i:02}"),
                "control",
                None,
                true,
                false,
            ));
        }
        build_report("rea", rows)
    };
    let br = make_rea(100);
    assert_eq!(
        evaluate_reports_go_no_go(&br, &make_rea(220), GateThresholds::default())
            .gates
            .reasoning_gain,
        GateStatus::Pass
    );
    assert_eq!(
        evaluate_reports_go_no_go(&br, &make_rea(219), GateThresholds::default())
            .gates
            .reasoning_gain,
        GateStatus::Fail
    );
}

#[test]
fn stripped_results_forged_rows_and_empty_sha_fail_closed() {
    // 1) Stripping results from sliced reports must be rejected (no summary-only slice bypass).
    let mut base_rows = Vec::new();
    let mut tuned_rows = Vec::new();
    for i in 0..10 {
        base_rows.push(synthetic_row(
            &format!("s-{i}"),
            "eval",
            Some("sql"),
            false,
            false,
        ));
        tuned_rows.push(synthetic_row(
            &format!("s-{i}"),
            "eval",
            Some("sql"),
            true,
            false,
        ));
    }
    for i in 0..5 {
        base_rows.push(synthetic_row(
            &format!("c-{i}"),
            "control",
            None,
            true,
            false,
        ));
        tuned_rows.push(synthetic_row(
            &format!("c-{i}"),
            "control",
            None,
            true,
            false,
        ));
    }
    let mut b_strip = build_report("b", base_rows);
    let mut t_strip = build_report("t", tuned_rows);
    b_strip.results.clear();
    t_strip.results.clear();
    assert!(validate_matched_cohort(&b_strip, &t_strip).is_err());
    assert_eq!(
        evaluate_reports_go_no_go(&b_strip, &t_strip, GateThresholds::default()).decision,
        Decision::NoGo
    );

    // 2) Forged per-task scores (score=80 with strict_pass=true, or u32::MAX reasoning) fail validation.
    let mut forged = build_report(
        "forged",
        vec![GradedTaskResult {
            task_id: "e-1".to_string(),
            split: "eval".to_string(),
            slice: Some("sql".to_string()),
            score: 80,
            style_score: 20,
            reasoning_score: 60,
            strict_pass: true,
            grounding_violation: false,
            should_escalate: false,
            elapsed_ms: 1.0,
            checks: BTreeMap::new(),
            reasons: vec![],
        }],
    );
    assert!(validate_report_summary(&forged).is_err());
    forged.results[0].strict_pass = false;
    forged.results[0].reasoning_score = u32::MAX;
    forged.summary = summarize_results(&forged.results);
    assert!(validate_report_summary(&forged).is_err());

    // 3) Empty tasks_sha256 rejected.
    let mut empty_sha = build_report("s", vec![synthetic_row("e-1", "eval", None, true, false)]);
    empty_sha.tasks_sha256 = Some(String::new());
    assert!(validate_report_summary(&empty_sha).is_err());
}

#[test]
fn train_replay_partial_control_and_control_slice_errors() {
    let replay_miss = build_report(
        "replay",
        vec![
            synthetic_row("e-1", "eval", Some("sql"), true, false),
            GradedTaskResult {
                task_id: "r-1".to_string(),
                split: "train_replay".to_string(),
                slice: None,
                score: 0,
                style_score: 40,
                reasoning_score: 0,
                strict_pass: false,
                grounding_violation: false,
                should_escalate: true,
                elapsed_ms: 5.0,
                checks: BTreeMap::new(),
                reasons: vec![],
            },
        ],
    );
    assert!(validate_report_summary(&replay_miss).is_ok());

    let bad_ctrl = build_report(
        "bad-ctrl",
        vec![GradedTaskResult {
            task_id: "c-1".to_string(),
            split: "control".to_string(),
            slice: None,
            score: 0,
            style_score: 40,
            reasoning_score: 60,
            strict_pass: false,
            grounding_violation: false,
            should_escalate: true,
            elapsed_ms: 5.0,
            checks: BTreeMap::new(),
            reasons: vec![],
        }],
    );
    assert!(validate_report_summary(&bad_ctrl).is_err());

    // Partial control tagging is allowed (only eval requires full slice coverage).
    let partial_ctrl = build_report(
        "partial-ctrl",
        vec![
            synthetic_row("e-1", "eval", Some("sql"), true, false),
            synthetic_row("c-1", "control", Some("plain"), true, false),
            synthetic_row("c-2", "control", None, true, false),
        ],
    );
    assert!(validate_report_summary(&partial_ctrl).is_ok());

    // Nonzero control-slice request_errors must fail closed even on a passing cohort.
    let mut ctrl_err_base = build_report(
        "b",
        vec![
            synthetic_row("e-1", "eval", None, false, false),
            synthetic_row("c-1", "control", Some("plain"), true, false),
        ],
    );
    let ctrl_err_tuned = build_report(
        "t",
        vec![
            synthetic_row("e-1", "eval", None, true, false),
            synthetic_row("c-1", "control", Some("plain"), true, false),
        ],
    );
    assert_eq!(
        evaluate_reports_go_no_go(&ctrl_err_base, &ctrl_err_tuned, GateThresholds::default())
            .decision,
        Decision::Go
    );
    ctrl_err_base
        .summary
        .get_mut("control")
        .unwrap()
        .slices
        .get_mut("plain")
        .unwrap()
        .request_errors = 1;
    assert_eq!(
        evaluate_reports_go_no_go(&ctrl_err_base, &ctrl_err_tuned, GateThresholds::default())
            .decision,
        Decision::NoGo
    );
}

fn sample_sliced_summaries() -> (
    BTreeMap<String, SplitSummary>,
    BTreeMap<String, SplitSummary>,
) {
    let base = BTreeMap::from([
        (
            "eval".to_string(),
            SplitSummary {
                count: 10,
                slices: BTreeMap::from([(
                    "sql".to_string(),
                    SliceSummary {
                        count: 10,
                        ..SliceSummary::default()
                    },
                )]),
                ..SplitSummary::default()
            },
        ),
        (
            "control".to_string(),
            SplitSummary {
                count: 5,
                strict_pass: 5,
                strict_pass_pct: 100.0,
                ..SplitSummary::default()
            },
        ),
    ]);
    let tuned = BTreeMap::from([
        (
            "eval".to_string(),
            SplitSummary {
                count: 10,
                strict_pass: 10,
                strict_pass_pct: 100.0,
                mean_reasoning_score: 60.0,
                slices: BTreeMap::from([(
                    "sql".to_string(),
                    SliceSummary {
                        count: 10,
                        strict_pass: 10,
                        strict_pass_pct: 100.0,
                        mean_score: 100.0,
                        mean_style_score: 40.0,
                        mean_reasoning_score: 60.0,
                        grounding_violation_pct: 0.0,
                        request_errors: 0,
                    },
                )]),
                ..SplitSummary::default()
            },
        ),
        (
            "control".to_string(),
            SplitSummary {
                count: 5,
                strict_pass: 5,
                strict_pass_pct: 100.0,
                ..SplitSummary::default()
            },
        ),
    ]);
    (base, tuned)
}

#[test]
fn summary_only_slice_exploits_and_non_finite_thresholds_fail_closed() {
    let (b_sum, t_sum) = sample_sliced_summaries();
    // Summary-only evaluate_go_no_go fails closed whenever eval slices are present.
    assert_eq!(
        evaluate_go_no_go(&b_sum, &t_sum, GateThresholds::default()).decision,
        Decision::NoGo
    );

    // Unsliced summaries still evaluate normally, while NaN/overflow/mismatched-control fail closed.
    let mut b_unsliced = b_sum.clone();
    let mut t_unsliced = t_sum.clone();
    b_unsliced.get_mut("eval").unwrap().slices.clear();
    t_unsliced.get_mut("eval").unwrap().slices.clear();
    assert_eq!(
        evaluate_go_no_go(&b_unsliced, &t_unsliced, GateThresholds::default()).decision,
        Decision::Go
    );

    let mut nan_t = t_unsliced.clone();
    nan_t.get_mut("eval").unwrap().grounding_violation_pct = f64::NAN;
    assert_eq!(
        evaluate_go_no_go(&b_unsliced, &nan_t, GateThresholds::default()).decision,
        Decision::NoGo
    );

    let mut ctrl_t = t_unsliced.clone();
    ctrl_t.get_mut("control").unwrap().count = 4;
    assert_eq!(
        evaluate_go_no_go(&b_unsliced, &ctrl_t, GateThresholds::default()).decision,
        Decision::NoGo
    );

    let mut ovf_t = t_sum.clone();
    ovf_t.get_mut("eval").unwrap().count = usize::MAX;
    ovf_t
        .get_mut("eval")
        .unwrap()
        .slices
        .get_mut("sql")
        .unwrap()
        .count = usize::MAX;
    let extra = t_sum["eval"].slices["sql"].clone();
    ovf_t
        .get_mut("eval")
        .unwrap()
        .slices
        .insert("jq".to_string(), extra);
    assert_eq!(
        evaluate_go_no_go(&b_sum, &ovf_t, GateThresholds::default()).decision,
        Decision::NoGo
    );

    let bad_v = evaluate_go_no_go(
        &b_unsliced,
        &t_unsliced,
        GateThresholds {
            min_slice_reasoning_delta: f64::NAN,
            ..GateThresholds::default()
        },
    );
    assert_eq!(bad_v.decision, Decision::NoGo);
    assert!(bad_v.slice_gate.is_none());
    let roundtrip: distill_verify::GoNoGoVerdict =
        serde_json::from_str(&serde_json::to_string(&bad_v).expect("serialize"))
            .expect("round-trip deserialize");
    assert_eq!(roundtrip.decision, Decision::NoGo);
}
