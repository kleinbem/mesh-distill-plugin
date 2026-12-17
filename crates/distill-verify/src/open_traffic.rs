//! Deterministic open-traffic JSON-Schema, `OpenAI` tool-call, and multi-draft consensus verifier.
//!
//! Allows `mesh-distill prepare --open-traffic` to verify live `#3298` `MESH_MOA_CAPTURE_PATH`
//! turns without a pre-authored `tasks.jsonl` suite.

use std::collections::{BTreeMap, BTreeSet};

use distill_core::{GradeVerdict, ParseJsonOutcome, parse_strict_json_object, strip_thinking};
use regex::Regex;
use serde_json::{Map, Value};

const MAX_SCHEMA_DEPTH: usize = 32;

/// Tool invocation constraint declared on a captured chat completion request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ToolChoicePolicy {
    /// Model may reply with prose or one or more valid tool calls (`"auto"`).
    #[default]
    Auto,
    /// Model must not emit any tool calls (`"none"`).
    None,
    /// Model must emit at least one valid declared tool call (`"required"`).
    Required,
    /// Model must invoke the specific named function.
    Function(String),
}

/// Structural verification contract inferred or extracted from a captured `#3298` turn.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OpenTrafficTurnSpec {
    /// Declared `OpenAI` function tools mapped from function name to JSON Schema `parameters`.
    pub tools: BTreeMap<String, Value>,
    /// Tool selection policy (`"auto"`, `"none"`, `"required"`, or pinned function).
    pub tool_choice: ToolChoicePolicy,
    /// Explicit JSON Schema from `response_format.type == "json_schema"`.
    pub response_schema: Option<Value>,
    /// Whether the turn requires a strict JSON object (`response_format.type == "json_object"` or draft consensus).
    pub require_json_object: bool,
    /// Shared top-level JSON keys inferred when multiple non-truncated worker drafts independently agree on structure.
    pub consensus_keys: Option<BTreeSet<String>>,
}

/// Validate a JSON value against a deterministic subset of JSON Schema (Draft 7 / 2020-12).
///
/// Supports boolean schemas, `type` (string or union array), `enum`, `const`, `properties`,
/// `required`, `additionalProperties`, `minProperties`, `maxProperties`, `items`, `prefixItems`,
/// `minItems`, `maxItems`, `uniqueItems`, `minLength`, `maxLength`, `pattern`, numeric bounds,
/// `allOf`, `anyOf`, `oneOf`, `not`, and local `#/$defs/...` or `#/definitions/...` `$ref`s.
///
/// # Errors
///
/// Returns a human-readable validation failure description when `instance` violates `schema`
/// or when `$ref` recursion exceeds `32` levels.
pub fn validate_json_schema(instance: &Value, schema: &Value) -> Result<(), String> {
    validate_schema_node(instance, schema, schema, 0)
}

fn validate_schema_node(
    instance: &Value,
    schema: &Value,
    root: &Value,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err("JSON Schema recursion depth exceeded 32".to_string());
    }
    match schema {
        Value::Bool(true) => return Ok(()),
        Value::Bool(false) => return Err("rejected by `false` JSON Schema".to_string()),
        Value::Object(_) => {}
        _ => return Err("JSON Schema node must be a boolean or object".to_string()),
    }
    let Some(schema_obj) = schema.as_object() else {
        return Err("JSON Schema node must be an object".to_string());
    };

    if let Some(ref_str) = schema_obj.get("$ref").and_then(Value::as_str) {
        let target = resolve_local_ref(ref_str, root)?;
        validate_schema_node(instance, target, root, depth + 1)?;
    }
    if let Some(type_val) = schema_obj.get("type") {
        validate_type_keyword(instance, type_val)?;
    }
    if let Some(const_val) = schema_obj.get("const")
        && instance != const_val
    {
        return Err(format!("value did not match `const` {const_val}"));
    }
    if let Some(enum_arr) = schema_obj.get("enum").and_then(Value::as_array)
        && !enum_arr.iter().any(|candidate| candidate == instance)
    {
        return Err("value did not match any `enum` variant".to_string());
    }

    validate_scalar_keywords(instance, schema_obj)?;
    if let Some(map) = instance.as_object() {
        validate_object_keywords(map, schema_obj, root, depth)?;
    }
    if let Some(arr) = instance.as_array() {
        validate_array_keywords(arr, schema_obj, root, depth)?;
    }
    validate_combinators(instance, schema_obj, root, depth)
}

fn resolve_local_ref<'a>(ref_str: &str, root: &'a Value) -> Result<&'a Value, String> {
    if ref_str == "#" {
        return Ok(root);
    }
    let Some(pointer) = ref_str.strip_prefix("#/") else {
        return Err(format!("unsupported external JSON Schema $ref: {ref_str}"));
    };
    let mut current = root;
    for raw_seg in pointer.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        let Some(next) = current.as_object().and_then(|o| o.get(&seg)) else {
            return Err(format!("unresolved JSON Schema $ref: {ref_str}"));
        };
        current = next;
    }
    Ok(current)
}

fn validate_type_keyword(instance: &Value, type_val: &Value) -> Result<(), String> {
    if let Some(single) = type_val.as_str() {
        if matches_primitive_type(instance, single) {
            return Ok(());
        }
        return Err(format!("expected JSON type `{single}`"));
    }
    if let Some(union_types) = type_val.as_array() {
        let matched = union_types
            .iter()
            .filter_map(Value::as_str)
            .any(|t| matches_primitive_type(instance, t));
        if matched {
            return Ok(());
        }
        return Err(format!("value did not match type union {type_val}"));
    }
    Err("invalid `type` keyword in JSON Schema".to_string())
}

fn matches_primitive_type(instance: &Value, kind: &str) -> bool {
    match kind {
        "null" => instance.is_null(),
        "boolean" => instance.is_boolean(),
        "string" => instance.is_string(),
        "array" => instance.is_array(),
        "object" => instance.is_object(),
        "integer" => {
            instance.as_i64().is_some()
                || instance.as_u64().is_some()
                || instance
                    .as_f64()
                    .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
        }
        "number" => instance.as_f64().is_some_and(f64::is_finite),
        _ => false,
    }
}

fn validate_scalar_keywords(
    instance: &Value,
    schema_obj: &Map<String, Value>,
) -> Result<(), String> {
    if let Some(s) = instance.as_str() {
        let char_len = s.chars().count();
        if let Some(min_len) = schema_obj
            .get("minLength")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            && char_len < min_len
        {
            return Err(format!("string length {char_len} < minLength {min_len}"));
        }
        if let Some(max_len) = schema_obj
            .get("maxLength")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            && char_len > max_len
        {
            return Err(format!("string length {char_len} > maxLength {max_len}"));
        }
        if let Some(pat) = schema_obj.get("pattern").and_then(Value::as_str) {
            let re = Regex::new(pat).map_err(|e| format!("invalid schema regex `{pat}`: {e}"))?;
            if !re.is_match(s) {
                return Err(format!("string did not match pattern `{pat}`"));
            }
        }
    }
    if let Some(num) = instance.as_f64() {
        if let Some(min) = schema_obj.get("minimum").and_then(Value::as_f64)
            && num < min
        {
            return Err(format!("number {num} < minimum {min}"));
        }
        if let Some(max) = schema_obj.get("maximum").and_then(Value::as_f64)
            && num > max
        {
            return Err(format!("number {num} > maximum {max}"));
        }
        if let Some(ex_min) = schema_obj.get("exclusiveMinimum").and_then(Value::as_f64)
            && num <= ex_min
        {
            return Err(format!("number {num} <= exclusiveMinimum {ex_min}"));
        }
        if let Some(ex_max) = schema_obj.get("exclusiveMaximum").and_then(Value::as_f64)
            && num >= ex_max
        {
            return Err(format!("number {num} >= exclusiveMaximum {ex_max}"));
        }
    }
    Ok(())
}

fn validate_object_keywords(
    map: &Map<String, Value>,
    schema_obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
) -> Result<(), String> {
    if let Some(req_arr) = schema_obj.get("required").and_then(Value::as_array) {
        for req_key in req_arr.iter().filter_map(Value::as_str) {
            if !map.contains_key(req_key) {
                return Err(format!("missing required property `{req_key}`"));
            }
        }
    }
    if let Some(min_p) = schema_obj
        .get("minProperties")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        && map.len() < min_p
    {
        return Err(format!("object has {} < {min_p} properties", map.len()));
    }
    if let Some(max_p) = schema_obj
        .get("maxProperties")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        && map.len() > max_p
    {
        return Err(format!("object has {} > {max_p} properties", map.len()));
    }

    let props = schema_obj.get("properties").and_then(Value::as_object);
    let additional = schema_obj.get("additionalProperties");
    for (k, v) in map {
        if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
            validate_schema_node(v, prop_schema, root, depth + 1)
                .map_err(|e| format!("property `{k}`: {e}"))?;
        } else if let Some(add_schema) = additional {
            match add_schema {
                Value::Bool(true) => {}
                Value::Bool(false) => {
                    return Err(format!("unexpected additional property `{k}`"));
                }
                other => {
                    validate_schema_node(v, other, root, depth + 1)
                        .map_err(|e| format!("additionalProperty `{k}`: {e}"))?;
                }
            }
        }
    }
    Ok(())
}

fn validate_array_keywords(
    arr: &[Value],
    schema_obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
) -> Result<(), String> {
    if let Some(min_i) = schema_obj
        .get("minItems")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        && arr.len() < min_i
    {
        return Err(format!("array length {} < minItems {min_i}", arr.len()));
    }
    if let Some(max_i) = schema_obj
        .get("maxItems")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        && arr.len() > max_i
    {
        return Err(format!("array length {} > maxItems {max_i}", arr.len()));
    }
    if schema_obj.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
        for (i, item) in arr.iter().enumerate() {
            if arr[i + 1..].contains(item) {
                return Err("array violated `uniqueItems`".to_string());
            }
        }
    }
    let prefix_len = if let Some(prefix) = schema_obj.get("prefixItems").and_then(Value::as_array) {
        for (idx, (item, sub)) in arr.iter().zip(prefix.iter()).enumerate() {
            validate_schema_node(item, sub, root, depth + 1)
                .map_err(|e| format!("item[{idx}]: {e}"))?;
        }
        prefix.len()
    } else {
        0
    };
    if let Some(items_schema) = schema_obj.get("items") {
        for (offset, item) in arr.iter().skip(prefix_len).enumerate() {
            let idx = prefix_len + offset;
            validate_schema_node(item, items_schema, root, depth + 1)
                .map_err(|e| format!("item[{idx}]: {e}"))?;
        }
    }
    Ok(())
}

fn validate_combinators(
    instance: &Value,
    schema_obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
) -> Result<(), String> {
    if let Some(all_of) = schema_obj.get("allOf").and_then(Value::as_array) {
        for sub in all_of {
            validate_schema_node(instance, sub, root, depth + 1)?;
        }
    }
    if let Some(any_of) = schema_obj.get("anyOf").and_then(Value::as_array)
        && !any_of
            .iter()
            .any(|sub| validate_schema_node(instance, sub, root, depth + 1).is_ok())
    {
        return Err("value did not match any `anyOf` branch".to_string());
    }
    if let Some(one_of) = schema_obj.get("oneOf").and_then(Value::as_array) {
        let matches = one_of
            .iter()
            .filter(|sub| validate_schema_node(instance, sub, root, depth + 1).is_ok())
            .count();
        if matches != 1 {
            return Err(format!("expected 1 `oneOf` match, got {matches}"));
        }
    }
    if let Some(not_schema) = schema_obj.get("not")
        && validate_schema_node(instance, not_schema, root, depth + 1).is_ok()
    {
        return Err("value matched forbidden `not` schema".to_string());
    }
    Ok(())
}

/// Format an `OpenAI` `message.tool_calls` array into canonical `<tool_call>` XML blocks.
#[must_use]
pub fn format_openai_tool_calls(tool_calls: &[Value]) -> Option<String> {
    if tool_calls.is_empty() {
        return None;
    }
    let mut blocks = Vec::with_capacity(tool_calls.len());
    for tc in tool_calls {
        let obj = tc.as_object()?;
        let func = obj
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        let name = func.get("name").and_then(Value::as_str)?.trim();
        if name.is_empty() {
            return None;
        }
        let raw_args = func.get("arguments")?;
        let args_val = if let Some(s) = raw_args.as_str() {
            serde_json::from_str::<Value>(s).ok()?
        } else {
            raw_args.clone()
        };
        let payload = serde_json::json!({
            "name": name,
            "arguments": args_val,
        });
        let serialized = serde_json::to_string(&payload).ok()?;
        blocks.push(format!("<tool_call>\n{serialized}\n</tool_call>"));
    }
    Some(blocks.join("\n"))
}

/// Extract `(tool_name, arguments_json)` pairs from `<tool_call>` blocks or JSON tool-call envelopes.
///
/// # Errors
///
/// Returns an error string if `<tool_call>` tags are unbalanced or contain invalid JSON.
pub fn extract_tool_calls_from_text(raw: &str) -> Result<Vec<(String, Value)>, String> {
    let open_count = raw.matches("<tool_call>").count();
    let close_count = raw.matches("</tool_call>").count();
    if open_count != close_count {
        return Err("unbalanced <tool_call> tags".to_string());
    }
    if open_count > 0 {
        let mut calls = Vec::with_capacity(open_count);
        let mut rest = raw;
        while let Some(start) = rest.find("<tool_call>") {
            let after_open = &rest[start + "<tool_call>".len()..];
            let Some(end) = after_open.find("</tool_call>") else {
                return Err("unclosed <tool_call> block".to_string());
            };
            let body = after_open[..end].trim();
            let parsed: Value = serde_json::from_str(body)
                .map_err(|e| format!("invalid JSON inside <tool_call>: {e}"))?;
            calls.push(parse_single_tool_call_value(&parsed)?);
            rest = &after_open[end + "</tool_call>".len()..];
        }
        return Ok(calls);
    }

    let trimmed = raw.trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed)
        && let Some(obj) = val.as_object()
    {
        if let Some(arr) = obj.get("tool_calls").and_then(Value::as_array) {
            return arr.iter().map(parse_single_tool_call_value).collect();
        }
        if obj.contains_key("name") && obj.contains_key("arguments") {
            return Ok(vec![parse_single_tool_call_value(&val)?]);
        }
    }
    Ok(Vec::new())
}

fn parse_single_tool_call_value(val: &Value) -> Result<(String, Value), String> {
    let Some(obj) = val.as_object() else {
        return Err("tool call entry must be a JSON object".to_string());
    };
    let func = obj
        .get("function")
        .and_then(Value::as_object)
        .unwrap_or(obj);
    let Some(name) = func
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    else {
        return Err("tool call missing non-empty `name`".to_string());
    };
    let Some(raw_args) = func.get("arguments") else {
        return Err(format!("tool call `{name}` missing `arguments`"));
    };
    let args = if let Some(s) = raw_args.as_str() {
        serde_json::from_str::<Value>(s)
            .map_err(|e| format!("tool call `{name}` arguments invalid JSON: {e}"))?
    } else {
        raw_args.clone()
    };
    Ok((name.to_string(), args))
}

/// Infer an [`OpenTrafficTurnSpec`] from a captured `#3298` JSON object (`tools`, `tool_choice`,
/// `response_format`, or multi-draft JSON structure consensus).
#[must_use]
pub fn infer_open_traffic_spec(rec: &Map<String, Value>) -> OpenTrafficTurnSpec {
    let mut tools = BTreeMap::new();
    if let Some(tool_arr) = rec.get("tools").and_then(Value::as_array) {
        for entry in tool_arr {
            let Some(obj) = entry.as_object() else {
                continue;
            };
            let func = obj
                .get("function")
                .and_then(Value::as_object)
                .unwrap_or(obj);
            let Some(name) = func
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let params = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type": "object"}));
            tools.insert(name.to_string(), params);
        }
    }

    let tool_choice = parse_tool_choice(rec.get("tool_choice"));
    let (response_schema, mut require_json_object) =
        parse_response_format(rec.get("response_format"));

    let mut consensus_keys = None;
    if tools.is_empty()
        && response_schema.is_none()
        && !require_json_object
        && let Some(inferred_keys) = infer_draft_json_consensus(rec)
    {
        require_json_object = true;
        consensus_keys = Some(inferred_keys);
    }

    OpenTrafficTurnSpec {
        tools,
        tool_choice,
        response_schema,
        require_json_object,
        consensus_keys,
    }
}

fn parse_tool_choice(val: Option<&Value>) -> ToolChoicePolicy {
    let Some(v) = val else {
        return ToolChoicePolicy::Auto;
    };
    if let Some(s) = v.as_str() {
        return match s {
            "none" => ToolChoicePolicy::None,
            "required" | "any" => ToolChoicePolicy::Required,
            _ => ToolChoicePolicy::Auto,
        };
    }
    if let Some(name) = v
        .as_object()
        .and_then(|o| o.get("function").and_then(Value::as_object).or(Some(o)))
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return ToolChoicePolicy::Function(name.to_string());
    }
    ToolChoicePolicy::Auto
}

fn parse_response_format(val: Option<&Value>) -> (Option<Value>, bool) {
    let Some(obj) = val.and_then(Value::as_object) else {
        return (None, false);
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("json_schema") => {
            let schema = obj
                .get("json_schema")
                .and_then(Value::as_object)
                .and_then(|js| js.get("schema"))
                .or_else(|| obj.get("schema"))
                .cloned();
            let fallback_obj = schema.is_none();
            (schema, fallback_obj)
        }
        Some("json_object") => (None, true),
        _ => (None, false),
    }
}

fn infer_draft_json_consensus(rec: &Map<String, Value>) -> Option<BTreeSet<String>> {
    let drafts = rec.get("drafts").and_then(Value::as_array)?;
    let mut key_counts: BTreeMap<BTreeSet<String>, usize> = BTreeMap::new();
    let mut non_truncated = 0_usize;
    for draft in drafts.iter().filter_map(Value::as_object) {
        if matches!(draft.get("truncated"), Some(Value::Bool(true))) {
            continue;
        }
        let Some(text) = draft.get("text").and_then(Value::as_str) else {
            continue;
        };
        if text.trim().is_empty() {
            continue;
        }
        non_truncated += 1;
        let obj_opt = match parse_strict_json_object(text) {
            ParseJsonOutcome::StrictObject(m) => Some(m),
            ParseJsonOutcome::WrappedObject { object, .. } => Some(object),
            ParseJsonOutcome::Invalid { .. } => None,
        };
        if let Some(map) = obj_opt
            && !map.is_empty()
        {
            let keys: BTreeSet<String> = map.keys().cloned().collect();
            *key_counts.entry(keys).or_insert(0) += 1;
        }
    }
    if non_truncated < 2 {
        return None;
    }
    key_counts
        .into_iter()
        .find(|(_, count)| *count >= 2 && *count * 2 >= non_truncated)
        .map(|(keys, _)| keys)
}

/// Deterministically grade an assistant completion (reducer `final` or worker draft) against an
/// [`OpenTrafficTurnSpec`].
#[must_use]
pub fn grade_open_traffic_candidate(spec: &OpenTrafficTurnSpec, raw_text: &str) -> GradeVerdict {
    if has_unbalanced_think_tags(raw_text) {
        return GradeVerdict::default();
    }
    let cleaned = strip_thinking(raw_text);
    if cleaned.is_empty() {
        return GradeVerdict::default();
    }

    let tool_policy_active = !spec.tools.is_empty()
        || !matches!(spec.tool_choice, ToolChoicePolicy::Auto)
        || cleaned.contains("<tool_call>")
        || cleaned.contains("</tool_call>");

    if tool_policy_active && let Some(verdict) = grade_tool_candidate(spec, &cleaned) {
        return verdict;
    }
    if let Some(schema) = &spec.response_schema {
        return grade_json_schema_candidate(schema, &cleaned);
    }
    if spec.require_json_object {
        return grade_json_object_candidate(spec.consensus_keys.as_ref(), &cleaned);
    }
    grade_prose_candidate(&cleaned)
}

fn has_unbalanced_think_tags(raw: &str) -> bool {
    let opens = raw.matches("<think>").count();
    let closes = raw.matches("</think>").count();
    if opens != closes {
        return true;
    }
    let stripped = strip_thinking(raw);
    stripped.contains("<think>") || stripped.contains("</think>")
}

fn grade_tool_candidate(spec: &OpenTrafficTurnSpec, cleaned: &str) -> Option<GradeVerdict> {
    let Ok(calls) = extract_tool_calls_from_text(cleaned) else {
        return Some(GradeVerdict {
            score: 20,
            style_score: 20,
            ..GradeVerdict::default()
        });
    };

    if matches!(spec.tool_choice, ToolChoicePolicy::None) {
        if calls.is_empty() {
            return None;
        }
        return Some(GradeVerdict::default());
    }

    if calls.is_empty() {
        return match spec.tool_choice {
            ToolChoicePolicy::Required | ToolChoicePolicy::Function(_) => {
                Some(GradeVerdict::default())
            }
            ToolChoicePolicy::Auto | ToolChoicePolicy::None => None,
        };
    }

    if spec.tools.is_empty() {
        // Spontaneous `<tool_call>` with well-formed JSON object arguments when request tools were not logged.
        let all_obj = calls.iter().all(|(_, args)| args.is_object());
        let rea = if all_obj { 60 } else { 0 };
        return Some(GradeVerdict {
            score: 40 + rea,
            style_score: 40,
            reasoning_score: rea,
            strict_pass: all_obj,
            schema_exact: all_obj,
            grounding_violation: false,
        });
    }

    for (name, args) in &calls {
        if let ToolChoicePolicy::Function(expected) = &spec.tool_choice
            && name != expected
        {
            return Some(GradeVerdict {
                score: 40,
                style_score: 40,
                ..GradeVerdict::default()
            });
        }
        let Some(param_schema) = spec.tools.get(name) else {
            return Some(GradeVerdict {
                score: 40,
                style_score: 40,
                ..GradeVerdict::default()
            });
        };
        if validate_json_schema(args, param_schema).is_err() {
            return Some(GradeVerdict {
                score: 40,
                style_score: 40,
                ..GradeVerdict::default()
            });
        }
    }

    Some(GradeVerdict {
        score: 100,
        style_score: 40,
        reasoning_score: 60,
        strict_pass: true,
        schema_exact: true,
        grounding_violation: false,
    })
}

fn extract_fenced_json_value(cleaned: &str) -> Option<Value> {
    let start = cleaned.find("```")?;
    let after_open = &cleaned[start + 3..];
    let nl = after_open.find('\n')?;
    let body_and_rest = &after_open[nl + 1..];
    let end = body_and_rest.find("```")?;
    serde_json::from_str::<Value>(body_and_rest[..end].trim()).ok()
}

fn grade_json_schema_candidate(schema: &Value, cleaned: &str) -> GradeVerdict {
    let (style, parsed_val) = if let Ok(strict_val) = serde_json::from_str::<Value>(cleaned.trim())
    {
        (40_u32, Some(strict_val))
    } else if let Some(fenced_val) = extract_fenced_json_value(cleaned) {
        (20_u32, Some(fenced_val))
    } else if let ParseJsonOutcome::WrappedObject { object, .. } = parse_strict_json_object(cleaned)
    {
        (20_u32, Some(Value::Object(object)))
    } else {
        (0_u32, None)
    };

    let Some(val) = parsed_val else {
        return GradeVerdict::default();
    };
    let schema_ok = validate_json_schema(&val, schema).is_ok();
    let rea = if schema_ok { 60 } else { 0 };
    let score = style + rea;
    GradeVerdict {
        score,
        style_score: style,
        reasoning_score: rea,
        strict_pass: score == 100,
        schema_exact: schema_ok,
        grounding_violation: false,
    }
}

fn grade_json_object_candidate(
    consensus_keys: Option<&BTreeSet<String>>,
    cleaned: &str,
) -> GradeVerdict {
    let (style, obj) = match parse_strict_json_object(cleaned) {
        ParseJsonOutcome::StrictObject(m) => (40_u32, m),
        ParseJsonOutcome::WrappedObject { object, .. } => (20_u32, object),
        ParseJsonOutcome::Invalid { .. } => return GradeVerdict::default(),
    };
    if obj.is_empty() {
        return GradeVerdict {
            score: style,
            style_score: style,
            ..GradeVerdict::default()
        };
    }
    let keys_ok = consensus_keys.is_none_or(|req| req.iter().all(|k| obj.contains_key(k)));
    let rea = if keys_ok { 60 } else { 20 };
    let score = style + rea;
    GradeVerdict {
        score,
        style_score: style,
        reasoning_score: rea,
        strict_pass: score == 100,
        schema_exact: keys_ok,
        grounding_violation: false,
    }
}

fn grade_prose_candidate(cleaned: &str) -> GradeVerdict {
    let fence_count = cleaned.matches("```").count();
    if !fence_count.is_multiple_of(2) {
        return GradeVerdict {
            score: 60,
            style_score: 20,
            reasoning_score: 40,
            strict_pass: false,
            schema_exact: false,
            grounding_violation: false,
        };
    }
    GradeVerdict {
        score: 100,
        style_score: 40,
        reasoning_score: 60,
        strict_pass: true,
        schema_exact: true,
        grounding_violation: false,
    }
}
