//! Integration tests for open-traffic JSON-Schema, tool-call, and draft-consensus verification.

use std::fs;

use distill_core::{DraftRecovery, PrepareOptions, VerificationMode, prepare_open_traffic_dataset};
use distill_verify::{
    ToolChoicePolicy, extract_tool_calls_from_text, format_openai_tool_calls,
    grade_open_traffic_candidate, infer_open_traffic_spec, validate_json_schema,
};
use serde_json::{Value, json};
use tempfile::tempdir;

#[test]
fn json_schema_validator_handles_refs_combinators_tuples_patterns_and_recursion_cap() {
    let schema = json!({
        "$defs": {
            "Port": {
                "type": "integer",
                "minimum": 1,
                "maximum": 65535
            }
        },
        "type": "object",
        "required": ["host", "port", "tags"],
        "additionalProperties": false,
        "properties": {
            "host": { "type": "string", "minLength": 3, "pattern": "^[a-z0-9.-]+$" },
            "port": { "$ref": "#/$defs/Port" },
            "note": { "type": ["string", "null"], "maxLength": 10 },
            "tags": {
                "type": "array",
                "minItems": 2,
                "uniqueItems": true,
                "prefixItems": [{ "const": "mesh" }],
                "items": { "type": "string" }
            },
            "mode": {
                "oneOf": [
                    { "enum": ["fast", "strict"] },
                    { "type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 10 }
                ]
            }
        }
    });

    let valid = json!({
        "host": "nixos-nvme.local",
        "port": 9337,
        "note": null,
        "tags": ["mesh", "moa"],
        "mode": "strict"
    });
    assert!(validate_json_schema(&valid, &schema).is_ok());

    for invalid in [
        json!({"host": "UPPER", "port": 9337, "tags": ["mesh", "moa"]}),
        json!({"host": "ok.local", "port": 70000, "tags": ["mesh", "moa"]}),
        json!({"host": "ok.local", "port": true, "tags": ["mesh", "moa"]}),
        json!({"host": "ok.local", "port": 9337, "tags": ["mesh", "mesh"]}),
        json!({"host": "ok.local", "port": 9337, "tags": ["wrong", "moa"]}),
        json!({"host": "ok.local", "port": 9337, "tags": ["mesh", "moa"], "extra": 1}),
        json!({"host": "ok.local", "port": 9337, "tags": ["mesh", "moa"], "mode": 10}),
    ] {
        assert!(
            validate_json_schema(&invalid, &schema).is_err(),
            "expected schema failure for {invalid}"
        );
    }

    let cyclic = json!({ "$ref": "#" });
    let err = validate_json_schema(&json!(1), &cyclic).expect_err("cyclic $ref must fail safely");
    assert!(err.contains("recursion depth"));
    for wrapped_cyclic in [
        json!({ "not": { "$ref": "#" } }),
        json!({ "anyOf": [{ "$ref": "#" }, { "type": "integer" }] }),
        json!({ "oneOf": [{ "$ref": "#" }, { "type": "integer" }] }),
    ] {
        assert!(
            validate_json_schema(&json!(1), &wrapped_cyclic).is_err(),
            "combinator must propagate schema eval error: {wrapped_cyclic}"
        );
    }

    let draft7_tuple = json!({
        "type": "array",
        "items": [{ "type": "string" }, { "type": "integer", "maximum": 9_007_199_254_740_992_i64 }],
        "additionalItems": false
    });
    assert!(validate_json_schema(&json!(["ok", 9_007_199_254_740_992_i64]), &draft7_tuple).is_ok());
    assert!(
        validate_json_schema(&json!(["ok", 9_007_199_254_740_993_i64]), &draft7_tuple).is_err()
    );
    assert!(validate_json_schema(&json!(["ok", 1, "extra"]), &draft7_tuple).is_err());
}

#[test]
fn open_traffic_grades_openai_tool_calls_response_schemas_and_draft_consensus() {
    let tool_turn = json!({
        "tools": [{
            "type": "function",
            "function": {
                "name": "query_nodes",
                "parameters": {
                    "type": "object",
                    "required": ["role", "limit"],
                    "additionalProperties": false,
                    "properties": {
                        "role": { "enum": ["worker", "reducer"] },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 50 }
                    }
                }
            }
        }],
        "tool_choice": "required"
    });
    let spec = infer_open_traffic_spec(tool_turn.as_object().expect("tool turn map"));
    assert_eq!(spec.tool_choice, ToolChoicePolicy::Required);

    let formatted = format_openai_tool_calls(&[json!({
        "type": "function",
        "function": { "name": "query_nodes", "arguments": "{\"role\":\"worker\",\"limit\":5}" }
    })])
    .expect("format tool calls");
    assert_eq!(
        extract_tool_calls_from_text(&formatted)
            .expect("extract calls")
            .len(),
        1
    );
    assert_eq!(grade_open_traffic_candidate(&spec, &formatted).score, 100);
    assert_eq!(
        grade_open_traffic_candidate(&spec, "Plain prose without required tool").score,
        0
    );
    assert_eq!(
        grade_open_traffic_candidate(
            &spec,
            "<tool_call>{\"name\":\"query_nodes\",\"arguments\":{\"role\":\"bad\",\"limit\":5}}</tool_call>"
        )
        .score,
        40
    );
    assert_eq!(
        grade_open_traffic_candidate(&spec, "<tool_call>{broken").score,
        20
    );

    let consensus_turn = json!({
        "drafts": [
            {"model": "a", "text": "{\"diagnosis\":\"oom\",\"fix\":\"raise swap\"}"},
            {"model": "b", "text": "```json\n{\"diagnosis\":\"oom\",\"fix\":\"drop batch\"}\n```"}
        ]
    });
    let c_spec = infer_open_traffic_spec(consensus_turn.as_object().expect("consensus map"));
    assert!(c_spec.require_json_object);
    assert_eq!(
        grade_open_traffic_candidate(&c_spec, "{\"diagnosis\":\"oom\",\"fix\":\"ok\"}").score,
        100
    );
    assert_eq!(
        grade_open_traffic_candidate(&c_spec, "{\"diagnosis\":\"oom\"}").score,
        60
    );
    assert_eq!(
        grade_open_traffic_candidate(&c_spec, "<think>unclosed thought").score,
        0
    );
    assert_open_traffic_edge_contracts(&tool_turn);
}

fn assert_open_traffic_edge_contracts(tool_turn: &Value) {
    let explicit_obj_turn = json!({ "response_format": { "type": "json_object" } });
    let explicit_obj_spec =
        infer_open_traffic_spec(explicit_obj_turn.as_object().expect("json_object map"));
    assert_eq!(
        grade_open_traffic_candidate(&explicit_obj_spec, "{}").score,
        100
    );

    let literal_close_in_arg =
        "<tool_call>{\"name\":\"echo\",\"arguments\":{\"xml\":\"</tool_call>\"}}</tool_call>";
    assert_eq!(
        extract_tool_calls_from_text(literal_close_in_arg)
            .expect("delimiter inside JSON string")
            .len(),
        1
    );

    let schema_with_name_args = json!({
        "tools": tool_turn["tools"],
        "tool_choice": "auto",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "type": "object",
                    "required": ["name", "arguments"],
                    "properties": {
                        "name": { "type": "string" },
                        "arguments": { "type": "array" }
                    }
                }
            }
        }
    });
    let name_args_spec =
        infer_open_traffic_spec(schema_with_name_args.as_object().expect("name_args map"));
    assert_eq!(
        grade_open_traffic_candidate(
            &name_args_spec,
            "<think>plan</think>{\"name\":\"<think>Ada</think>\",\"arguments\":[]}"
        )
        .score,
        100
    );

    let pinned_no_tools = json!({
        "tool_choice": { "type": "function", "function": { "name": "lookup_weather" } }
    });
    let pinned_spec =
        infer_open_traffic_spec(pinned_no_tools.as_object().expect("pinned_no_tools"));
    assert_eq!(
        grade_open_traffic_candidate(
            &pinned_spec,
            "<tool_call>{\"name\":\"wrong_fn\",\"arguments\":{\"city\":\"Dublin\"}}</tool_call>"
        )
        .score,
        40
    );
    let unverified_match = grade_open_traffic_candidate(
        &pinned_spec,
        "<tool_call>{\"name\":\"lookup_weather\",\"arguments\":{\"city\":\"Dublin\"}}</tool_call>",
    );
    assert_eq!(unverified_match.score, 70);
    assert!(!unverified_match.strict_pass);
}

fn sample_open_traffic_rows() -> Vec<Value> {
    vec![
        json!({
            "synthesized": true,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "restart_unit",
                    "parameters": {
                        "type": "object",
                        "required": ["unit"],
                        "additionalProperties": false,
                        "properties": { "unit": { "type": "string", "minLength": 3 } }
                    }
                }
            }],
            "tool_choice": "required",
            "messages": [{"role": "user", "content": "Restart the mesh daemon"}],
            "drafts": [
                {"model": "w1", "text": "<tool_call>{\"name\":\"restart_unit\",\"arguments\":{\"unit\":\"mesh-llm.service\"}}</tool_call>"},
                {"model": "w2", "text": "<tool_call>{\"name\":\"restart_unit\",\"arguments\":{\"wrong\":1}}</tool_call>"}
            ],
            "final": {
                "role": "assistant",
                "content": "<think>checking systemd</think>Restarting the unit now.",
                "tool_calls": [{
                    "type": "function",
                    "function": { "name": "restart_unit", "arguments": "{\"unit\":\"mesh-llm.service\"}" }
                }]
            }
        }),
        json!({
            "synthesized": true,
            "finish_reason": "length",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "schema": {
                        "type": "object",
                        "required": ["verdict", "note"],
                        "additionalProperties": false,
                        "properties": {
                            "verdict": { "enum": ["GO", "NO-GO"] },
                            "note": { "type": "string" }
                        }
                    }
                }
            },
            "messages": [
                {"role": "system", "content": "Context A"},
                {"role": "user", "content": "Return the gate verdict"}
            ],
            "drafts": [
                {"model": "w-good", "truncated": false, "text": "<think>drafting</think>```json\n{\"verdict\":\"GO\",\"note\":\"<think>literal</think>\"}\n```"},
                {"model": "w-bad", "truncated": false, "text": "{\"verdict\":\"MAYBE\",\"note\":\"x\"}"}
            ],
            "final": {"role": "assistant", "content": "{\"verdict\":\"GO\""}
        }),
        json!({
            "synthesized": true,
            "messages": [
                {"role": "system", "content": "Context B"},
                {"role": "user", "content": "Return the gate verdict"}
            ],
            "drafts": [
                {"model": "w1", "text": "Gate passed cleanly."},
                {"model": "w2", "text": "```broken fence"}
            ],
            "final": {"role": "assistant", "content": "Gate passed cleanly."}
        }),
        json!({
            "synthesized": true,
            "messages": [{"role": "user", "content": "Held-out eval prompt"}],
            "drafts": [{"model": "a", "text": "x"}, {"model": "b", "text": "y"}],
            "final": {"role": "assistant", "content": "leaked"}
        }),
    ]
}

#[test]
fn prepare_open_traffic_dataset_rescues_verified_drafts_mines_dpo_and_blocks_holdout_leaks() {
    let dir = tempdir().expect("tempdir");
    let holdout_path = dir.path().join("holdout.jsonl");
    fs::write(
        &holdout_path,
        r#"{"id":"e-1","split":"eval","task_type":"exec","exec_kind":"jq","prompt":"Held-out eval prompt","public_cases":[{"input":1,"expected":1}]}"#,
    )
    .expect("write holdout");

    let capture_path = dir.path().join("live-moa.jsonl");
    let rows = sample_open_traffic_rows();
    fs::write(
        &capture_path,
        rows.iter()
            .map(|r| serde_json::to_string(r).expect("serialize row"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .expect("write capture");

    let out_dir = dir.path().join("prepared-open");
    let opts = PrepareOptions {
        min_drafts: 2,
        verification: VerificationMode::RequireScore { min_score: 100 },
        draft_recovery: DraftRecovery::RecoverVerified,
        ..PrepareOptions::default()
    };
    let manifest = prepare_open_traffic_dataset(
        &[capture_path],
        Some(&holdout_path),
        &out_dir,
        &opts,
        |rec, raw| {
            let spec = infer_open_traffic_spec(rec);
            grade_open_traffic_candidate(&spec, raw)
        },
    )
    .expect("prepare open traffic");

    assert_eq!(manifest.stats.kept_examples, 3);
    assert_eq!(manifest.stats.kept_recovered_drafts, 1);
    assert_eq!(manifest.stats.kept_dpo_pairs, 3);
    assert_eq!(manifest.stats.skipped_eval_or_control_leak, 1);

    let sft_lines = fs::read_to_string(out_dir.join("train_sft.jsonl")).expect("read sft");
    let parsed_sft: Vec<Value> = sft_lines
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse sft"))
        .collect();
    let first_assistant = parsed_sft[0]["messages"][1]["content"]
        .as_str()
        .expect("tool content");
    assert!(first_assistant.contains("Restarting the unit now."));
    assert!(first_assistant.contains("<tool_call>"));
    assert_eq!(
        parsed_sft[1]["messages"][2]["content"],
        "{\"verdict\":\"GO\",\"note\":\"<think>literal</think>\"}"
    );
}

#[test]
fn json_schema_numeric_equality_exact_bounds_refs_types_keywords_and_budget() {
    // Numeric equality across int/float for const, enum, and uniqueItems (1395)
    assert!(validate_json_schema(&json!(1.0), &json!({"const": 1})).is_ok());
    assert!(validate_json_schema(&json!(1.0), &json!({"enum": [1]})).is_ok());
    assert!(validate_json_schema(&json!([1, 1.0]), &json!({"uniqueItems": true})).is_err());
    assert!(
        validate_json_schema(
            &json!([{"a": 1}, {"a": 1.0}]),
            &json!({"uniqueItems": true})
        )
        .is_err()
    );
    assert!(
        validate_json_schema(
            &json!(9_007_199_254_740_993_i64),
            &json!({"const": 9_007_199_254_740_992.0_f64})
        )
        .is_err()
    );

    // Exact integral float bounds above 2^53 (1399)
    let float_bound = json!({"type": "integer", "maximum": 9_007_199_254_740_992.0_f64});
    assert!(validate_json_schema(&json!(9_007_199_254_740_992_i64), &float_bound).is_ok());
    assert!(validate_json_schema(&json!(9_007_199_254_740_993_i64), &float_bound).is_err());

    // Unsupported assertion keywords fail closed, including under `not` (1396)
    for schema in [
        json!({"type": "object", "properties": {"n": {"type": "integer", "multipleOf": 2}}}),
        json!({"not": {"type": "integer", "multipleOf": 2}}),
        json!({"type": "array", "contains": {"type": "string"}}),
        json!({"if": {"type": "integer"}, "then": {"minimum": 0}}),
    ] {
        let err = validate_json_schema(&json!({"n": 3}), &schema)
            .expect_err("unsupported assertion keyword must fail closed");
        assert!(
            err.contains("unsupported JSON Schema keyword"),
            "unexpected error: {err}"
        );
    }
    let annotated = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Port",
        "description": "TCP port",
        "type": "integer",
        "minimum": 1
    });
    assert!(validate_json_schema(&json!(80), &annotated).is_ok());

    // Local $ref array traversal (1397)
    let array_ref = json!({
        "$defs": { "x": { "allOf": [{ "type": "integer" }] } },
        "$ref": "#/$defs/x/allOf/0"
    });
    assert!(validate_json_schema(&json!(1), &array_ref).is_ok());
    assert!(validate_json_schema(&json!("nope"), &array_ref).is_err());

    // Unknown type names fail as EvalError, not Mismatch (1398)
    for bad_type in [
        json!({"not": {"type": "int"}}),
        json!({"type": ["int", "integer"]}),
    ] {
        let err = validate_json_schema(&json!(1), &bad_type)
            .expect_err("unknown type name must fail closed");
        assert!(
            err.contains("unknown JSON Schema type"),
            "unexpected error: {err}"
        );
    }

    // uniqueItems is bounded by EvalBudget (1401)
    let big_arr: Vec<Value> = (0..5_000).map(|i| json!(format!("item-{i}"))).collect();
    let err = validate_json_schema(&Value::Array(big_arr), &json!({"uniqueItems": true}))
        .expect_err("oversized uniqueItems array must hit budget");
    assert!(
        err.contains("evaluation budget exceeded"),
        "unexpected error: {err}"
    );
}

#[test]
fn open_traffic_handles_json_string_delimiters_and_non_tool_tool_calls_array() {
    // Delimiters inside JSON string values are not tool-call markup (1402)
    let text_schema_turn = json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "type": "object",
                    "required": ["text"],
                    "properties": { "text": { "type": "string" } }
                }
            }
        }
    });
    let text_spec = infer_open_traffic_spec(text_schema_turn.as_object().expect("text map"));
    assert_eq!(
        grade_open_traffic_candidate(&text_spec, r#"{"text":"</tool_call>"}"#).score,
        100
    );
    assert_eq!(
        grade_open_traffic_candidate(&text_spec, r#"{"text":"<tool_call>"}"#).score,
        100
    );
    assert_eq!(
        grade_open_traffic_candidate(&text_spec, "unmatched </tool_call>").score,
        20
    );

    // Lenient tool_calls envelope under Auto + explicit JSON response (1403)
    let auto_schema_turn = json!({
        "tools": [{
            "type": "function",
            "function": {
                "name": "query_nodes",
                "parameters": {
                    "type": "object",
                    "required": ["limit"],
                    "properties": { "limit": { "type": "integer" } }
                }
            }
        }],
        "tool_choice": "auto",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "type": "object",
                    "required": ["tool_calls"],
                    "properties": {
                        "tool_calls": { "type": "array", "items": { "type": "string" } }
                    }
                }
            }
        }
    });
    let auto_spec = infer_open_traffic_spec(auto_schema_turn.as_object().expect("auto map"));
    assert_eq!(
        grade_open_traffic_candidate(&auto_spec, r#"{"tool_calls":["summary"]}"#).score,
        100
    );
    assert_eq!(
        grade_open_traffic_candidate(
            &auto_spec,
            r#"{"tool_calls":[{"name":"query_nodes","arguments":{"limit":5}}]}"#
        )
        .score,
        100
    );

    let mut req_spec = auto_spec;
    req_spec.tool_choice = ToolChoicePolicy::Required;
    assert_eq!(
        grade_open_traffic_candidate(&req_spec, r#"{"tool_calls":["summary"]}"#).score,
        20
    );

    // Malformed tool-call-shaped entries under Auto + explicit JSON response still score 20.
    let auto_json_obj_turn = json!({
        "tools": [{
            "type": "function",
            "function": {
                "name": "query_nodes",
                "parameters": {"type": "object"}
            }
        }],
        "tool_choice": "auto",
        "response_format": {"type": "json_object"}
    });
    let json_obj_spec =
        infer_open_traffic_spec(auto_json_obj_turn.as_object().expect("json_object map"));
    assert_eq!(
        grade_open_traffic_candidate(
            &json_obj_spec,
            r#"{"tool_calls":[{"function":{"name":"query_nodes","arguments":"{bad"}}]}"#
        )
        .score,
        20
    );
    assert_eq!(
        grade_open_traffic_candidate(
            &json_obj_spec,
            r#"{"tool_calls":[{"name":"query_nodes","arguments":{}},"bad"]}"#
        )
        .score,
        20
    );
}

#[test]
fn json_schema_syntax_prevalidation_rejects_unreached_unsupported_keywords_and_bad_types() {
    assert!(
        validate_json_schema(&json!(3), &json!({"anyOf": [true, {"multipleOf": 2}]}))
            .expect_err("short-circuited unsupported keyword must fail")
            .contains("multipleOf")
    );
    assert!(
        validate_json_schema(
            &json!(3),
            &json!({"not": {"allOf": [{"type": "string"}, {"multipleOf": 2}]}})
        )
        .expect_err("unsupported keyword after mismatch inside not/allOf must fail")
        .contains("multipleOf")
    );
    assert!(
        validate_json_schema(
            &json!({}),
            &json!({"type": "object", "properties": {"b": {"multipleOf": 2}}})
        )
        .expect_err("absent property with unsupported keyword must fail")
        .contains("multipleOf")
    );
    assert!(
        validate_json_schema(
            &json!({}),
            &json!({
                "$defs": {"x": {"allOf": [false]}},
                "not": {"$ref": "#/$defs/x/allOf/0", "type": "int"}
            })
        )
        .expect_err("unknown type alongside failing ref inside not must fail")
        .contains("unknown JSON Schema type")
    );
    // Annotation/const payloads containing keyword names must not be treated as schemas.
    assert!(
        validate_json_schema(
            &json!({"multipleOf": 2}),
            &json!({"const": {"multipleOf": 2}, "description": "multipleOf"})
        )
        .is_ok()
    );
}

#[test]
fn open_traffic_reports_schema_error_preserves_json_think_strings_and_gates_unsolicited_tool_envelopes()
 {
    use distill_core::SchemaEvalStatus;
    use distill_verify::OpenTrafficTurnSpec;

    // #1400: unsupported regex pattern or unsupported keyword reports SchemaError distinct from Mismatch.
    let bad_pat_spec = OpenTrafficTurnSpec {
        response_schema: Some(json!({"type": "string", "pattern": "(?=foo)bar"})),
        ..OpenTrafficTurnSpec::default()
    };
    let pat_v = grade_open_traffic_candidate(&bad_pat_spec, r#""foobar""#);
    assert!(!pat_v.strict_pass);
    assert_eq!(pat_v.schema_eval_status, SchemaEvalStatus::SchemaError);

    let mismatch_spec = OpenTrafficTurnSpec {
        response_schema: Some(json!({"type": "string", "pattern": "^ok$"})),
        ..OpenTrafficTurnSpec::default()
    };
    let mismatch_v = grade_open_traffic_candidate(&mismatch_spec, r#""bad""#);
    assert!(!mismatch_v.strict_pass);
    assert_eq!(mismatch_v.schema_eval_status, SchemaEvalStatus::Evaluated);

    // #1404: top-level JSON string containing literal <think> tags is preserved.
    let str_schema = OpenTrafficTurnSpec {
        response_schema: Some(json!({"type": "string", "minLength": 1})),
        ..OpenTrafficTurnSpec::default()
    };
    let think_str_v = grade_open_traffic_candidate(&str_schema, r#""<think>x</think>""#);
    assert_eq!(think_str_v.score, 100);
    let unclosed_str_v = grade_open_traffic_candidate(&str_schema, r#""<think>unclosed""#);
    assert_eq!(unclosed_str_v.score, 100);

    // #1405: JSON tool_calls envelope without declared tools scores 70 (unverified), not prose 100.
    let plain_spec = OpenTrafficTurnSpec::default();
    let json_tc_v = grade_open_traffic_candidate(
        &plain_spec,
        r#"{"tool_calls":[{"function":{"name":"missing","arguments":"{}"}}]}"#,
    );
    assert_eq!(json_tc_v.score, 70);
    assert!(!json_tc_v.strict_pass);
}
