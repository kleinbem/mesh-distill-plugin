//! Deterministic open-traffic JSON-Schema, `OpenAI` tool-call, and multi-draft consensus verifier.
//!
//! Allows `mesh-distill prepare --open-traffic` to verify live `#3298` `MESH_MOA_CAPTURE_PATH`
//! turns without a pre-authored `tasks.jsonl` suite.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use distill_core::{
    GradeVerdict, ParseJsonOutcome, SchemaEvalStatus, normalize_outer_thinking,
    parse_strict_json_object,
};
use regex::Regex;
use serde_json::{Map, Value};

const MAX_SCHEMA_DEPTH: usize = 32;
const MAX_SCHEMA_VISITS: usize = 4_096;

const UNSUPPORTED_ASSERTION_KEYWORDS: &[&str] = &[
    "multipleOf",
    "patternProperties",
    "propertyNames",
    "dependencies",
    "dependentRequired",
    "dependentSchemas",
    "contains",
    "minContains",
    "maxContains",
    "if",
    "then",
    "else",
    "unevaluatedProperties",
    "unevaluatedItems",
    "$dynamicRef",
    "$recursiveRef",
    "contentSchema",
];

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

#[derive(Debug)]
enum SchemaFail {
    Mismatch(String),
    EvalError(String),
}

impl SchemaFail {
    fn into_message(self) -> String {
        match self {
            Self::Mismatch(msg) | Self::EvalError(msg) => msg,
        }
    }

    fn prefix(self, ctx: &str) -> Self {
        match self {
            Self::Mismatch(msg) => Self::Mismatch(format!("{ctx}: {msg}")),
            Self::EvalError(msg) => Self::EvalError(format!("{ctx}: {msg}")),
        }
    }
}

struct EvalBudget {
    visits: usize,
}

impl EvalBudget {
    fn consume(&mut self) -> Result<(), SchemaFail> {
        self.visits += 1;
        if self.visits > MAX_SCHEMA_VISITS {
            return Err(SchemaFail::EvalError(format!(
                "JSON Schema evaluation budget exceeded {MAX_SCHEMA_VISITS} nodes"
            )));
        }
        Ok(())
    }
}

/// Validate a JSON value against a deterministic subset of JSON Schema (Draft 7 / 2020-12).
///
/// Supports boolean schemas, `type` (string or union array), `enum`, `const`, `properties`,
/// `required`, `additionalProperties`, `minProperties`, `maxProperties`, `items` (single schema or
/// Draft 7 tuple array with `additionalItems`), `prefixItems`, `minItems`, `maxItems`,
/// `uniqueItems`, `minLength`, `maxLength`, `pattern`, exact integer and float bounds, `allOf`,
/// `anyOf`, `oneOf`, `not`, and local `#/$defs/...` or `#/definitions/...` `$ref`s.
///
/// `pattern` uses Rust `regex` syntax rather than ECMA-262: lookaround and backreferences are
/// rejected as schema evaluation errors, and `\d`/`\w` are Unicode-aware. Unsupported JSON Schema
/// assertion/applicator keywords (such as `multipleOf`, `contains`, `if`/`then`/`else`,
/// `patternProperties`, `propertyNames`, `dependentRequired`, `dependentSchemas`, `dependencies`,
/// `unevaluatedProperties`, `unevaluatedItems`, `$dynamicRef`, `$recursiveRef`, and
/// `contentSchema`) are rejected as evaluation errors; annotation and metadata keywords are ignored.
///
/// # Errors
///
/// Returns a human-readable validation failure description when `instance` violates `schema`,
/// when `schema` uses an unsupported keyword or invalid regex/type, or when `$ref` recursion /
/// node evaluation exceeds safety bounds.
pub fn validate_json_schema(instance: &Value, schema: &Value) -> Result<(), String> {
    validate_json_schema_detailed(instance, schema).map_err(SchemaFail::into_message)
}

fn validate_json_schema_detailed(instance: &Value, schema: &Value) -> Result<(), SchemaFail> {
    let mut budget = EvalBudget { visits: 0 };
    let mut active_refs = BTreeSet::new();
    validate_schema_syntax(schema, schema, 0, &mut active_refs, &mut budget)?;
    validate_schema_node(instance, schema, schema, 0, &mut budget)
}

fn validate_schema_type_syntax(type_val: &Value) -> Result<(), SchemaFail> {
    if let Some(single) = type_val.as_str() {
        if !is_known_primitive_type(single) {
            return Err(SchemaFail::EvalError(format!(
                "unknown JSON Schema type `{single}`"
            )));
        }
        return Ok(());
    }
    if let Some(union_types) = type_val.as_array() {
        if union_types.is_empty() || union_types.iter().any(|v| !v.is_string()) {
            return Err(SchemaFail::EvalError(
                "invalid `type` union in JSON Schema".to_string(),
            ));
        }
        for kind in union_types.iter().filter_map(Value::as_str) {
            if !is_known_primitive_type(kind) {
                return Err(SchemaFail::EvalError(format!(
                    "unknown JSON Schema type `{kind}`"
                )));
            }
        }
        return Ok(());
    }
    Err(SchemaFail::EvalError(
        "invalid `type` keyword in JSON Schema".to_string(),
    ))
}

fn validate_schema_syntax<'a>(
    schema: &'a Value,
    root: &'a Value,
    depth: usize,
    active_refs: &mut BTreeSet<&'a str>,
    budget: &mut EvalBudget,
) -> Result<(), SchemaFail> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(SchemaFail::EvalError(
            "JSON Schema recursion depth exceeded 32".to_string(),
        ));
    }
    budget.consume()?;
    let schema_obj = match schema {
        Value::Bool(_) => return Ok(()),
        Value::Object(obj) => obj,
        _ => {
            return Err(SchemaFail::EvalError(
                "JSON Schema node must be a boolean or object".to_string(),
            ));
        }
    };
    for key in schema_obj.keys() {
        if UNSUPPORTED_ASSERTION_KEYWORDS.contains(&key.as_str()) {
            return Err(SchemaFail::EvalError(format!(
                "unsupported JSON Schema keyword `{key}`"
            )));
        }
    }
    if let Some(type_val) = schema_obj.get("type") {
        validate_schema_type_syntax(type_val)?;
    }
    if let Some(pat_val) = schema_obj.get("pattern") {
        let Some(pat) = pat_val.as_str() else {
            return Err(SchemaFail::EvalError(
                "invalid `pattern` keyword in JSON Schema".to_string(),
            ));
        };
        Regex::new(pat)
            .map_err(|e| SchemaFail::EvalError(format!("invalid regex pattern `{pat}`: {e}")))?;
    }
    if let Some(ref_str) = schema_obj.get("$ref").and_then(Value::as_str) {
        let target = resolve_local_ref(ref_str, root)?;
        if active_refs.insert(ref_str) {
            let res = validate_schema_syntax(target, root, depth + 1, active_refs, budget);
            active_refs.remove(ref_str);
            res?;
        }
    }
    validate_schema_children_syntax(schema_obj, root, depth, active_refs, budget)
}

fn validate_schema_children_syntax<'a>(
    schema_obj: &'a Map<String, Value>,
    root: &'a Value,
    depth: usize,
    active_refs: &mut BTreeSet<&'a str>,
    budget: &mut EvalBudget,
) -> Result<(), SchemaFail> {
    if let Some(props) = schema_obj.get("properties").and_then(Value::as_object) {
        for sub in props.values() {
            validate_schema_syntax(sub, root, depth + 1, active_refs, budget)?;
        }
    }
    for key in ["additionalProperties", "additionalItems", "not"] {
        if let Some(sub) = schema_obj.get(key) {
            validate_schema_syntax(sub, root, depth + 1, active_refs, budget)?;
        }
    }
    if let Some(items) = schema_obj.get("items") {
        match items {
            Value::Array(arr) => {
                for sub in arr {
                    validate_schema_syntax(sub, root, depth + 1, active_refs, budget)?;
                }
            }
            other => validate_schema_syntax(other, root, depth + 1, active_refs, budget)?,
        }
    }
    for comb in ["prefixItems", "allOf", "anyOf", "oneOf"] {
        if let Some(arr) = schema_obj.get(comb).and_then(Value::as_array) {
            for sub in arr {
                validate_schema_syntax(sub, root, depth + 1, active_refs, budget)?;
            }
        }
    }
    Ok(())
}

fn validate_schema_node(
    instance: &Value,
    schema: &Value,
    root: &Value,
    depth: usize,
    budget: &mut EvalBudget,
) -> Result<(), SchemaFail> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(SchemaFail::EvalError(
            "JSON Schema recursion depth exceeded 32".to_string(),
        ));
    }
    budget.consume()?;
    match schema {
        Value::Bool(true) => return Ok(()),
        Value::Bool(false) => {
            return Err(SchemaFail::Mismatch(
                "rejected by `false` JSON Schema".to_string(),
            ));
        }
        Value::Object(_) => {}
        _ => {
            return Err(SchemaFail::EvalError(
                "JSON Schema node must be a boolean or object".to_string(),
            ));
        }
    }
    let Some(schema_obj) = schema.as_object() else {
        return Err(SchemaFail::EvalError(
            "JSON Schema node must be an object".to_string(),
        ));
    };

    for key in schema_obj.keys() {
        if UNSUPPORTED_ASSERTION_KEYWORDS.contains(&key.as_str()) {
            return Err(SchemaFail::EvalError(format!(
                "unsupported JSON Schema keyword `{key}`"
            )));
        }
    }

    if let Some(ref_str) = schema_obj.get("$ref").and_then(Value::as_str) {
        let target = resolve_local_ref(ref_str, root)?;
        validate_schema_node(instance, target, root, depth + 1, budget)?;
    }
    if let Some(type_val) = schema_obj.get("type") {
        validate_type_keyword(instance, type_val)?;
    }
    if let Some(const_val) = schema_obj.get("const")
        && !json_schema_equal(instance, const_val)
    {
        return Err(SchemaFail::Mismatch(format!(
            "value did not match `const` {const_val}"
        )));
    }
    if let Some(enum_arr) = schema_obj.get("enum").and_then(Value::as_array)
        && !enum_arr
            .iter()
            .any(|candidate| json_schema_equal(candidate, instance))
    {
        return Err(SchemaFail::Mismatch(
            "value did not match any `enum` variant".to_string(),
        ));
    }

    validate_scalar_keywords(instance, schema_obj)?;
    if let Some(map) = instance.as_object() {
        validate_object_keywords(map, schema_obj, root, depth, budget)?;
    }
    if let Some(arr) = instance.as_array() {
        validate_array_keywords(arr, schema_obj, root, depth, budget)?;
    }
    validate_combinators(instance, schema_obj, root, depth, budget)
}

fn resolve_local_ref<'a>(ref_str: &str, root: &'a Value) -> Result<&'a Value, SchemaFail> {
    if ref_str == "#" {
        return Ok(root);
    }
    let Some(pointer) = ref_str.strip_prefix('#').filter(|p| p.starts_with('/')) else {
        return Err(SchemaFail::EvalError(format!(
            "unsupported external JSON Schema $ref: {ref_str}"
        )));
    };
    root.pointer(pointer)
        .ok_or_else(|| SchemaFail::EvalError(format!("unresolved JSON Schema $ref: {ref_str}")))
}

fn is_known_primitive_type(kind: &str) -> bool {
    matches!(
        kind,
        "null" | "boolean" | "string" | "array" | "object" | "integer" | "number"
    )
}

fn validate_type_keyword(instance: &Value, type_val: &Value) -> Result<(), SchemaFail> {
    if let Some(single) = type_val.as_str() {
        if !is_known_primitive_type(single) {
            return Err(SchemaFail::EvalError(format!(
                "unknown JSON Schema type `{single}`"
            )));
        }
        if matches_primitive_type(instance, single) {
            return Ok(());
        }
        return Err(SchemaFail::Mismatch(format!(
            "expected JSON type `{single}`"
        )));
    }
    if let Some(union_types) = type_val.as_array() {
        if union_types.is_empty() || union_types.iter().any(|v| !v.is_string()) {
            return Err(SchemaFail::EvalError(
                "invalid `type` union in JSON Schema".to_string(),
            ));
        }
        for kind in union_types.iter().filter_map(Value::as_str) {
            if !is_known_primitive_type(kind) {
                return Err(SchemaFail::EvalError(format!(
                    "unknown JSON Schema type `{kind}`"
                )));
            }
        }
        let matched = union_types
            .iter()
            .filter_map(Value::as_str)
            .any(|t| matches_primitive_type(instance, t));
        if matched {
            return Ok(());
        }
        return Err(SchemaFail::Mismatch(format!(
            "value did not match type union {type_val}"
        )));
    }
    Err(SchemaFail::EvalError(
        "invalid `type` keyword in JSON Schema".to_string(),
    ))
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

fn as_exact_i128(val: &Value) -> Option<i128> {
    if let Some(i) = val.as_i64() {
        return Some(i128::from(i));
    }
    if let Some(u) = val.as_u64() {
        return Some(i128::from(u));
    }
    let f = val.as_f64()?;
    if f.is_finite() && f.fract() == 0.0 && (-1.0e38..1.0e38).contains(&f) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "finite integral f64 strictly within (-1e38..1e38) fits in i128"
        )]
        return Some(f as i128);
    }
    None
}

fn compare_json_numbers(lhs: &Value, rhs: &Value) -> Option<Ordering> {
    if let (Some(li), Some(ri)) = (as_exact_i128(lhs), as_exact_i128(rhs)) {
        return Some(li.cmp(&ri));
    }
    let lf = lhs.as_f64().filter(|f| f.is_finite())?;
    let rf = rhs.as_f64().filter(|f| f.is_finite())?;
    lf.partial_cmp(&rf)
}

fn json_schema_equal(lhs: &Value, rhs: &Value) -> bool {
    match (lhs, rhs) {
        (Value::Number(_), Value::Number(_)) => {
            compare_json_numbers(lhs, rhs) == Some(Ordering::Equal)
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| json_schema_equal(x, y))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|w| json_schema_equal(v, w)))
        }
        _ => lhs == rhs,
    }
}

#[derive(PartialEq, Eq, Hash)]
enum CanonicalValue<'a> {
    Null,
    Bool(bool),
    Int(i128),
    Float(u64),
    Str(&'a str),
    Array(Vec<Self>),
    Object(Vec<(&'a str, Self)>),
}

impl<'a> CanonicalValue<'a> {
    fn from_value(val: &'a Value, budget: &mut EvalBudget) -> Result<Self, SchemaFail> {
        budget.consume()?;
        Ok(match val {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(*b),
            Value::Number(_) => {
                if let Some(i) = as_exact_i128(val) {
                    Self::Int(i)
                } else {
                    let f = val.as_f64().unwrap_or(0.0);
                    Self::Float(if f == 0.0 {
                        0.0_f64.to_bits()
                    } else {
                        f.to_bits()
                    })
                }
            }
            Value::String(s) => Self::Str(s.as_str()),
            Value::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len().min(MAX_SCHEMA_VISITS));
                for item in arr {
                    out.push(Self::from_value(item, budget)?);
                }
                Self::Array(out)
            }
            Value::Object(map) => {
                let mut entries = Vec::with_capacity(map.len().min(MAX_SCHEMA_VISITS));
                for (k, v) in map {
                    entries.push((k.as_str(), Self::from_value(v, budget)?));
                }
                entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
                Self::Object(entries)
            }
        })
    }
}

fn validate_scalar_keywords(
    instance: &Value,
    schema_obj: &Map<String, Value>,
) -> Result<(), SchemaFail> {
    if let Some(s) = instance.as_str() {
        let char_len = s.chars().count();
        if let Some(min_len) = schema_obj
            .get("minLength")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            && char_len < min_len
        {
            return Err(SchemaFail::Mismatch(format!(
                "string length {char_len} < minLength {min_len}"
            )));
        }
        if let Some(max_len) = schema_obj
            .get("maxLength")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            && char_len > max_len
        {
            return Err(SchemaFail::Mismatch(format!(
                "string length {char_len} > maxLength {max_len}"
            )));
        }
        if let Some(pat) = schema_obj.get("pattern").and_then(Value::as_str) {
            let re = Regex::new(pat)
                .map_err(|e| SchemaFail::EvalError(format!("invalid schema regex `{pat}`: {e}")))?;
            if !re.is_match(s) {
                return Err(SchemaFail::Mismatch(format!(
                    "string did not match pattern `{pat}`"
                )));
            }
        }
    }
    if instance.is_number() {
        if let Some(min_val) = schema_obj.get("minimum")
            && compare_json_numbers(instance, min_val) == Some(Ordering::Less)
        {
            return Err(SchemaFail::Mismatch(format!(
                "number {instance} < minimum {min_val}"
            )));
        }
        if let Some(max_val) = schema_obj.get("maximum")
            && compare_json_numbers(instance, max_val) == Some(Ordering::Greater)
        {
            return Err(SchemaFail::Mismatch(format!(
                "number {instance} > maximum {max_val}"
            )));
        }
        if let Some(ex_min) = schema_obj.get("exclusiveMinimum")
            && matches!(
                compare_json_numbers(instance, ex_min),
                Some(Ordering::Less | Ordering::Equal)
            )
        {
            return Err(SchemaFail::Mismatch(format!(
                "number {instance} <= exclusiveMinimum {ex_min}"
            )));
        }
        if let Some(ex_max) = schema_obj.get("exclusiveMaximum")
            && matches!(
                compare_json_numbers(instance, ex_max),
                Some(Ordering::Greater | Ordering::Equal)
            )
        {
            return Err(SchemaFail::Mismatch(format!(
                "number {instance} >= exclusiveMaximum {ex_max}"
            )));
        }
    }
    Ok(())
}

fn validate_object_keywords(
    map: &Map<String, Value>,
    schema_obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
    budget: &mut EvalBudget,
) -> Result<(), SchemaFail> {
    if let Some(req_arr) = schema_obj.get("required").and_then(Value::as_array) {
        for req_key in req_arr.iter().filter_map(Value::as_str) {
            if !map.contains_key(req_key) {
                return Err(SchemaFail::Mismatch(format!(
                    "missing required property `{req_key}`"
                )));
            }
        }
    }
    if let Some(min_p) = schema_obj
        .get("minProperties")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        && map.len() < min_p
    {
        return Err(SchemaFail::Mismatch(format!(
            "object has {} < {min_p} properties",
            map.len()
        )));
    }
    if let Some(max_p) = schema_obj
        .get("maxProperties")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        && map.len() > max_p
    {
        return Err(SchemaFail::Mismatch(format!(
            "object has {} > {max_p} properties",
            map.len()
        )));
    }

    let props = schema_obj.get("properties").and_then(Value::as_object);
    let additional = schema_obj.get("additionalProperties");
    for (k, v) in map {
        if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
            validate_schema_node(v, prop_schema, root, depth + 1, budget)
                .map_err(|e| e.prefix(&format!("property `{k}`")))?;
        } else if let Some(add_schema) = additional {
            match add_schema {
                Value::Bool(true) => {}
                Value::Bool(false) => {
                    return Err(SchemaFail::Mismatch(format!(
                        "unexpected additional property `{k}`"
                    )));
                }
                other => {
                    validate_schema_node(v, other, root, depth + 1, budget)
                        .map_err(|e| e.prefix(&format!("additionalProperty `{k}`")))?;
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
    budget: &mut EvalBudget,
) -> Result<(), SchemaFail> {
    if let Some(min_i) = schema_obj
        .get("minItems")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        && arr.len() < min_i
    {
        return Err(SchemaFail::Mismatch(format!(
            "array length {} < minItems {min_i}",
            arr.len()
        )));
    }
    if let Some(max_i) = schema_obj
        .get("maxItems")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        && arr.len() > max_i
    {
        return Err(SchemaFail::Mismatch(format!(
            "array length {} > maxItems {max_i}",
            arr.len()
        )));
    }
    if schema_obj.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
        let mut seen = HashSet::with_capacity(arr.len().min(MAX_SCHEMA_VISITS));
        for item in arr {
            let key = CanonicalValue::from_value(item, budget)?;
            if !seen.insert(key) {
                return Err(SchemaFail::Mismatch(
                    "array violated `uniqueItems`".to_string(),
                ));
            }
        }
    }
    validate_array_items(arr, schema_obj, root, depth, budget)
}

fn validate_array_items(
    arr: &[Value],
    schema_obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
    budget: &mut EvalBudget,
) -> Result<(), SchemaFail> {
    if let Some(tuple_schemas) = schema_obj.get("items").and_then(Value::as_array) {
        for (idx, (item, sub)) in arr.iter().zip(tuple_schemas.iter()).enumerate() {
            validate_schema_node(item, sub, root, depth + 1, budget)
                .map_err(|e| e.prefix(&format!("item[{idx}]")))?;
        }
        if arr.len() > tuple_schemas.len()
            && let Some(add_items) = schema_obj.get("additionalItems")
        {
            match add_items {
                Value::Bool(true) => {}
                Value::Bool(false) => {
                    return Err(SchemaFail::Mismatch(format!(
                        "tuple length {} exceeds Draft 7 `items` length {}",
                        arr.len(),
                        tuple_schemas.len()
                    )));
                }
                other => {
                    for (offset, item) in arr.iter().skip(tuple_schemas.len()).enumerate() {
                        let idx = tuple_schemas.len() + offset;
                        validate_schema_node(item, other, root, depth + 1, budget)
                            .map_err(|e| e.prefix(&format!("item[{idx}]")))?;
                    }
                }
            }
        }
        return Ok(());
    }

    let prefix_len = if let Some(prefix) = schema_obj.get("prefixItems").and_then(Value::as_array) {
        for (idx, (item, sub)) in arr.iter().zip(prefix.iter()).enumerate() {
            validate_schema_node(item, sub, root, depth + 1, budget)
                .map_err(|e| e.prefix(&format!("item[{idx}]")))?;
        }
        prefix.len()
    } else {
        0
    };
    if let Some(items_schema) = schema_obj.get("items") {
        match items_schema {
            Value::Bool(false) if arr.len() > prefix_len => {
                return Err(SchemaFail::Mismatch(format!(
                    "array length {} exceeds `prefixItems` length {prefix_len}",
                    arr.len()
                )));
            }
            Value::Bool(_) => {}
            other => {
                for (offset, item) in arr.iter().skip(prefix_len).enumerate() {
                    let idx = prefix_len + offset;
                    validate_schema_node(item, other, root, depth + 1, budget)
                        .map_err(|e| e.prefix(&format!("item[{idx}]")))?;
                }
            }
        }
    }
    Ok(())
}

fn validate_combinators(
    instance: &Value,
    schema_obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
    budget: &mut EvalBudget,
) -> Result<(), SchemaFail> {
    if let Some(all_of) = schema_obj.get("allOf").and_then(Value::as_array) {
        for sub in all_of {
            validate_schema_node(instance, sub, root, depth + 1, budget)?;
        }
    }
    if let Some(any_of) = schema_obj.get("anyOf").and_then(Value::as_array) {
        let mut matched = false;
        for sub in any_of {
            match validate_schema_node(instance, sub, root, depth + 1, budget) {
                Ok(()) => {
                    matched = true;
                    break;
                }
                Err(SchemaFail::Mismatch(_)) => {}
                Err(err @ SchemaFail::EvalError(_)) => return Err(err),
            }
        }
        if !matched {
            return Err(SchemaFail::Mismatch(
                "value did not match any `anyOf` branch".to_string(),
            ));
        }
    }
    if let Some(one_of) = schema_obj.get("oneOf").and_then(Value::as_array) {
        let mut matches = 0_usize;
        for sub in one_of {
            match validate_schema_node(instance, sub, root, depth + 1, budget) {
                Ok(()) => matches += 1,
                Err(SchemaFail::Mismatch(_)) => {}
                Err(err @ SchemaFail::EvalError(_)) => return Err(err),
            }
        }
        if matches != 1 {
            return Err(SchemaFail::Mismatch(format!(
                "expected 1 `oneOf` match, got {matches}"
            )));
        }
    }
    if let Some(not_schema) = schema_obj.get("not") {
        match validate_schema_node(instance, not_schema, root, depth + 1, budget) {
            Ok(()) => {
                return Err(SchemaFail::Mismatch(
                    "value matched forbidden `not` schema".to_string(),
                ));
            }
            Err(SchemaFail::Mismatch(_)) => {}
            Err(err @ SchemaFail::EvalError(_)) => return Err(err),
        }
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
    extract_tool_calls_with_mode(raw, true)
}

fn looks_like_tool_call_entry(val: &Value) -> bool {
    val.as_object()
        .is_some_and(|o| o.contains_key("function") || o.contains_key("name"))
}

fn parse_top_level_or_single_fenced_json(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        return Some(val);
    }
    if let Some(after_open) = trimmed.strip_prefix("```")
        && let Some(nl) = after_open.find('\n')
        && let Some(body) = after_open[nl + 1..].strip_suffix("```")
        && !body.contains("```")
        && let Ok(val) = serde_json::from_str::<Value>(body.trim())
    {
        return Some(val);
    }
    None
}

fn extract_tool_calls_from_json_value(
    val: &Value,
    allow_shorthand_object: bool,
) -> Result<Vec<(String, Value)>, String> {
    let Some(obj) = val.as_object() else {
        return Ok(Vec::new());
    };
    if let Some(arr) = obj.get("tool_calls").and_then(Value::as_array) {
        let parsed: Result<Vec<(String, Value)>, String> =
            arr.iter().map(parse_single_tool_call_value).collect();
        if allow_shorthand_object || arr.iter().any(looks_like_tool_call_entry) {
            return parsed;
        }
        // Under an explicit JSON response, a non-tool `tool_calls` array is payload.
        return Ok(parsed.unwrap_or_default());
    }
    if allow_shorthand_object && obj.contains_key("name") && obj.contains_key("arguments") {
        return Ok(vec![parse_single_tool_call_value(val)?]);
    }
    Ok(Vec::new())
}

fn has_json_tool_call_envelope(cleaned: &str, allow_shorthand_object: bool) -> bool {
    let Some(val) = parse_top_level_or_single_fenced_json(cleaned) else {
        return false;
    };
    let Some(obj) = val.as_object() else {
        return false;
    };
    if let Some(arr) = obj.get("tool_calls").and_then(Value::as_array) {
        return allow_shorthand_object || arr.iter().any(looks_like_tool_call_entry);
    }
    allow_shorthand_object
        && obj.contains_key("name")
        && obj.contains_key("arguments")
        && parse_single_tool_call_value(&val).is_ok()
}

fn extract_tool_calls_with_mode(
    raw: &str,
    allow_shorthand_object: bool,
) -> Result<Vec<(String, Value)>, String> {
    if let Some(val) = parse_top_level_or_single_fenced_json(raw) {
        return extract_tool_calls_from_json_value(&val, allow_shorthand_object);
    }

    if let Some(first_open) = raw.find("<tool_call>") {
        if raw[..first_open].contains("</tool_call>") {
            return Err("unmatched </tool_call> before <tool_call>".to_string());
        }
        let mut calls = Vec::new();
        let mut cur = &raw[first_open..];
        while !cur.trim().is_empty() {
            let trimmed = cur.trim_start();
            let Some(after_open) = trimmed.strip_prefix("<tool_call>") else {
                return Err("unexpected content after </tool_call> block".to_string());
            };
            let json_start = after_open.trim_start();
            let mut stream = serde_json::Deserializer::from_str(json_start).into_iter::<Value>();
            let Some(parsed_res) = stream.next() else {
                return Err("empty <tool_call> block".to_string());
            };
            let parsed = parsed_res.map_err(|e| format!("invalid JSON inside <tool_call>: {e}"))?;
            let consumed = stream.byte_offset();
            let after_json = json_start[consumed..].trim_start();
            let Some(rem) = after_json.strip_prefix("</tool_call>") else {
                return Err("unclosed <tool_call> block".to_string());
            };
            calls.push(parse_single_tool_call_value(&parsed)?);
            cur = rem;
        }
        return Ok(calls);
    }

    if raw.contains("</tool_call>") {
        return Err("unmatched </tool_call> tag".to_string());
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
        .map(str::trim)
        .filter(|s| !s.is_empty())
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
        let Some(raw_text) = draft.get("text").and_then(Value::as_str) else {
            continue;
        };
        let Ok(text) = normalize_outer_thinking(raw_text) else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        non_truncated += 1;
        let obj_opt = match parse_strict_json_object(&text) {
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
    let Ok(cleaned) = normalize_outer_thinking(raw_text) else {
        return GradeVerdict::default();
    };
    if cleaned.is_empty() {
        return GradeVerdict::default();
    }

    let allow_unsolicited_shorthand = spec.response_schema.is_none() && !spec.require_json_object;
    let tool_policy_active = !spec.tools.is_empty()
        || !matches!(spec.tool_choice, ToolChoicePolicy::Auto)
        || cleaned.contains("<tool_call>")
        || cleaned.contains("</tool_call>")
        || has_json_tool_call_envelope(&cleaned, allow_unsolicited_shorthand);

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

fn grade_tool_candidate(spec: &OpenTrafficTurnSpec, cleaned: &str) -> Option<GradeVerdict> {
    let explicit_json_response = spec.response_schema.is_some()
        || (spec.require_json_object && spec.consensus_keys.is_none());
    let allow_shorthand = !explicit_json_response
        || matches!(
            spec.tool_choice,
            ToolChoicePolicy::Required | ToolChoicePolicy::Function(_)
        );

    let Ok(calls) = extract_tool_calls_with_mode(cleaned, allow_shorthand) else {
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

    if let ToolChoicePolicy::Function(expected) = &spec.tool_choice
        && calls.iter().any(|(name, _)| name != expected)
    {
        return Some(GradeVerdict {
            score: 40,
            style_score: 40,
            ..GradeVerdict::default()
        });
    }

    if spec.tools.is_empty() {
        let all_obj = calls.iter().all(|(_, args)| args.is_object());
        let rea = if all_obj { 30 } else { 0 };
        return Some(GradeVerdict {
            score: 40 + rea,
            style_score: 40,
            reasoning_score: rea,
            strict_pass: false,
            schema_exact: false,
            grounding_violation: false,
            ..GradeVerdict::default()
        });
    }

    for (name, args) in &calls {
        let Some(param_schema) = spec.tools.get(name) else {
            return Some(GradeVerdict {
                score: 40,
                style_score: 40,
                ..GradeVerdict::default()
            });
        };
        match validate_json_schema_detailed(args, param_schema) {
            Ok(()) => {}
            Err(SchemaFail::Mismatch(_)) => {
                return Some(GradeVerdict {
                    score: 40,
                    style_score: 40,
                    ..GradeVerdict::default()
                });
            }
            Err(SchemaFail::EvalError(_)) => {
                return Some(GradeVerdict {
                    score: 40,
                    style_score: 40,
                    schema_eval_status: SchemaEvalStatus::SchemaError,
                    ..GradeVerdict::default()
                });
            }
        }
    }

    Some(GradeVerdict {
        score: 100,
        style_score: 40,
        reasoning_score: 60,
        strict_pass: true,
        schema_exact: true,
        grounding_violation: false,
        ..GradeVerdict::default()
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
    let (schema_ok, schema_eval_status) = match validate_json_schema_detailed(&val, schema) {
        Ok(()) => (true, SchemaEvalStatus::Evaluated),
        Err(SchemaFail::Mismatch(_)) => (false, SchemaEvalStatus::Evaluated),
        Err(SchemaFail::EvalError(_)) => (false, SchemaEvalStatus::SchemaError),
    };
    let rea = if schema_ok { 60 } else { 0 };
    let score = style + rea;
    GradeVerdict {
        score,
        style_score: style,
        reasoning_score: rea,
        strict_pass: score == 100,
        schema_exact: schema_ok,
        grounding_violation: false,
        schema_eval_status,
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
        ..GradeVerdict::default()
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
            ..GradeVerdict::default()
        };
    }
    GradeVerdict {
        score: 100,
        style_score: 40,
        reasoning_score: 60,
        strict_pass: true,
        schema_exact: true,
        grounding_violation: false,
        ..GradeVerdict::default()
    }
}
