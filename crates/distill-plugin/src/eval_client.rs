//! `OpenAI`-compatible live endpoint evaluator (`mesh-distill grade`).

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use distill_core::{SchemaError, Split, build_task_messages, load_tasks_with_sha256};
use distill_verify::{EvalReport, grade_task, summarize_results};
use serde_json::{Value, json};
use thiserror::Error;
use uuid::Uuid;

/// Errors produced while evaluating a live `OpenAI`-compatible HTTP endpoint.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EvalClientError {
    /// Base URL did not start with `http://` or `https://`.
    #[error("unsupported base URL (expected http:// or https://): {0}")]
    InvalidUrl(String),
    /// Refused to transmit a bearer API key over cleartext `http://` to a non-loopback host.
    #[error("refusing to send bearer API key over cleartext http:// to non-loopback URL: {0}")]
    InsecureApiKeyUrl(String),
    /// Endpoint returned a 200 payload missing `choices[0].message.content`.
    #[error("malformed chat completion response from {endpoint} for task {task_id}: {detail}")]
    MalformedResponse {
        /// Target `/chat/completions` URL.
        endpoint: String,
        /// Benchmark task ID being evaluated.
        task_id: String,
        /// Diagnostic detail.
        detail: String,
    },
    /// Task suite failed to load or parse.
    #[error("failed to load tasks: {0}")]
    Schema(#[from] SchemaError),
    /// Requested split filter matched zero benchmark tasks.
    #[error("no tasks matched requested splits in {0}")]
    NoMatchingTasks(String),
    /// HTTP request or body read failed for a task.
    #[error("HTTP request to {endpoint} failed for task {task_id}: {source}")]
    Http {
        /// Target `/chat/completions` URL.
        endpoint: String,
        /// Benchmark task ID being evaluated.
        task_id: String,
        /// Underlying `ureq` transport or status error.
        #[source]
        source: Box<ureq::Error>,
    },
    /// HTTP endpoint returned a non-2xx status code along with a diagnostic response body.
    #[error("HTTP {status} from {endpoint} for task {task_id}: {body}")]
    HttpStatus {
        /// Target endpoint URL.
        endpoint: String,
        /// Benchmark task ID being evaluated.
        task_id: String,
        /// HTTP status code.
        status: u16,
        /// Truncated diagnostic response body (up to 512 bytes).
        body: String,
    },
    /// JSON serialization or response decoding failed.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Writing the evaluation report to disk failed.
    #[error("failed I/O on {path}: {source}")]
    Io {
        /// Destination report path.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// Local `--model-gguf` file changed while evaluation requests were in flight.
    #[error("model GGUF at {path} changed during evaluation; refusing to bind mismatched digest")]
    ModelChangedDuringEval {
        /// Mutated GGUF path.
        path: String,
    },
    /// Evaluation was cancelled by the operator or supervisor shutdown.
    #[error("live endpoint evaluation cancelled")]
    Cancelled,
    /// Serving endpoint could not prove it loaded the candidate GGUF being promoted.
    #[error("live endpoint identity mismatch: {detail}")]
    EndpointIdentityMismatch {
        /// Reason the endpoint failed candidate GGUF verification.
        detail: String,
    },
}

/// Options for evaluating an `OpenAI`-compatible `/v1/chat/completions` endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradeEndpointOptions<'a> {
    /// Base `/v1` HTTP(S) URL.
    pub base_url: &'a str,
    /// Model identifier sent in completion requests.
    pub model: &'a str,
    /// Optional local GGUF path served by the endpoint (hashed into `EvalReport::model_sha256`).
    pub model_gguf: Option<&'a Path>,
    /// Path to benchmark task JSONL suite.
    pub tasks_path: &'a Path,
    /// Splits to include (`&[]` evaluates all splits).
    pub splits: &'a [Split],
    /// Maximum completion tokens per prompt.
    pub max_tokens: u32,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
    /// Optional `Bearer` authorization key.
    pub api_key: Option<&'a str>,
}

/// Check whether `url` is an `http://` URL pointing strictly to a loopback host (`localhost`, `127.0.0.1`, `[::1]`).
#[must_use]
pub fn is_loopback_http(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("http://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let host = if let Some(after_bracket) = authority.strip_prefix("[::1]") {
        if after_bracket.is_empty()
            || after_bracket
                .strip_prefix(':')
                .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        {
            "[::1]"
        } else {
            return false;
        }
    } else if let Some((h, port)) = authority.rsplit_once(':') {
        if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        h
    } else {
        authority
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "[::1]"
}

fn validate_http_url(url: &str, has_api_key: bool) -> Result<String, EvalClientError> {
    let trimmed = url.trim().trim_end_matches('/');
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Err(EvalClientError::InvalidUrl(url.to_string()));
    }
    if has_api_key && trimmed.starts_with("http://") && !is_loopback_http(trimmed) {
        return Err(EvalClientError::InsecureApiKeyUrl(trimmed.to_string()));
    }
    Ok(trimmed.to_string())
}

fn build_ureq_agent(timeout_secs: u64) -> ureq::Agent {
    #[expect(
        deprecated,
        reason = "ring avoids aws-lc-sys CMake/NASM build requirements across Windows ARM64 and 5-OS CI"
    )]
    let ring_provider = rustls::crypto::ring::default_provider();
    let tls_cfg = ureq::tls::TlsConfig::builder()
        .unversioned_rustls_crypto_provider(std::sync::Arc::new(ring_provider))
        .build();
    let agent_cfg = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .max_redirects(0)
        .http_status_as_error(false)
        .tls_config(tls_cfg)
        .build();
    agent_cfg.into()
}

fn summarize_error_body(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "empty response body".to_string();
    }
    // Extract standard OpenAI `{"error":{"message": ...}}` payload cleanly when present.
    if let Ok(val) = serde_json::from_str::<Value>(trimmed)
        && let Some(msg) = val
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        return msg.chars().take(512).collect();
    }
    trimmed.chars().take(512).collect()
}

fn verify_candidate_on_models_endpoint(
    agent: &ureq::Agent,
    base: &str,
    api_key: Option<&str>,
    candidate_stem: &str,
    candidate_path: &Path,
    expected_sha256: &str,
) -> Result<String, EvalClientError> {
    let models_url = format!("{base}/models");
    let mut req = agent.get(&models_url);
    if let Some(key) = api_key {
        req = req.header("Authorization", &format!("Bearer {key}"));
    }
    let mut resp = req.call().map_err(|err| EvalClientError::Http {
        endpoint: models_url.clone(),
        task_id: "verify_models".to_string(),
        source: Box::new(err),
    })?;
    let status = resp.status().as_u16();
    let raw_body = resp
        .body_mut()
        .read_to_string()
        .map_err(|err| EvalClientError::Http {
            endpoint: models_url.clone(),
            task_id: "verify_models".to_string(),
            source: Box::new(err),
        })?;
    if !(200..300).contains(&status) {
        return Err(EvalClientError::HttpStatus {
            endpoint: models_url,
            task_id: "verify_models".to_string(),
            status,
            body: summarize_error_body(&raw_body),
        });
    }
    let parsed: Value = serde_json::from_str(&raw_body)?;
    let Some(entries) = parsed.get("data").and_then(Value::as_array) else {
        return Err(EvalClientError::EndpointIdentityMismatch {
            detail: format!("{models_url} did not return a `data` models array"),
        });
    };
    let path_str = candidate_path.display().to_string();
    let file_name = candidate_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(candidate_stem);
    let mut filename_only_match: Option<String> = None;
    for entry in entries.iter().filter_map(Value::as_object) {
        let entry_id = entry.get("id").and_then(Value::as_str).unwrap_or_default();
        let entry_sha = entry
            .get("model_sha256")
            .or_else(|| entry.get("sha256"))
            .and_then(Value::as_str);
        let id_matches_digest = entry_id
            .strip_prefix("local-gguf/sha256-")
            .is_some_and(|id_sha| id_sha.eq_ignore_ascii_case(expected_sha256));
        let id_matches_name =
            entry_id == candidate_stem || entry_id == file_name || entry_id == path_str;
        if let Some(sha) = entry_sha {
            if !sha.eq_ignore_ascii_case(expected_sha256) {
                if id_matches_digest || id_matches_name {
                    return Err(EvalClientError::EndpointIdentityMismatch {
                        detail: format!(
                            "{models_url} reported sha256 {sha} for {entry_id}, expected {expected_sha256}"
                        ),
                    });
                }
                continue;
            }
            if !entry_id.is_empty() {
                return Ok(entry_id.to_string());
            }
        } else if id_matches_digest {
            // Real `mesh-llm serve --gguf` embeds the full 64-hex SHA-256 directly in the model ID.
            return Ok(entry_id.to_string());
        } else if id_matches_name && filename_only_match.is_none() {
            filename_only_match = Some(entry_id.to_string());
        }
    }
    if let Some(entry_id) = filename_only_match {
        return Err(EvalClientError::EndpointIdentityMismatch {
            detail: format!(
                "{models_url} matched `{entry_id}` by filename only without digest proof (expected sha256 {expected_sha256}; use --promote-auto-serve or an endpoint exposing model_sha256 / local-gguf/sha256-<sha256>)"
            ),
        });
    }
    Err(EvalClientError::EndpointIdentityMismatch {
        detail: format!(
            "{models_url} did not advertise verified candidate GGUF `{candidate_stem}` (sha256 {expected_sha256})"
        ),
    })
}

/// Evaluate all tasks matching `opts.splits` against `opts.base_url` and return an [`EvalReport`].
///
/// # Errors
///
/// Returns [`EvalClientError`] if the URL is invalid, tasks cannot be loaded, or an HTTP call fails.
pub fn evaluate_endpoint(opts: &GradeEndpointOptions<'_>) -> Result<EvalReport, EvalClientError> {
    evaluate_endpoint_internal(opts, None, None, None)
}

/// Verify via `GET {base_url}/models` and per-response metadata that the live server is serving the
/// specific candidate GGUF (`candidate_stem` / `expected_sha256`), then grade `opts.splits` with
/// cooperative cancellation between requests.
///
/// # Errors
///
/// Returns [`EvalClientError`] if the server does not confirm the candidate GGUF identity, is
/// cancelled, or fails an evaluation request.
pub fn evaluate_verified_candidate_endpoint(
    opts: &GradeEndpointOptions<'_>,
    candidate_stem: &str,
    candidate_gguf: &Path,
    expected_sha256: &str,
    cancel_flag: &AtomicBool,
) -> Result<EvalReport, EvalClientError> {
    evaluate_verified_candidate_endpoint_with_progress(
        opts,
        candidate_stem,
        candidate_gguf,
        expected_sha256,
        cancel_flag,
        None,
    )
}

/// Progress callback invoked after each graded evaluation task with `(completed, total, task_id)`.
pub type EvalProgressCallback<'a> = &'a mut dyn FnMut(usize, usize, &str);

/// Variant of [`evaluate_verified_candidate_endpoint`] reporting `(completed, total, task_id)`
/// after each graded task.
///
/// # Errors
///
/// Returns [`EvalClientError`] if endpoint verification fails, evaluation is cancelled, or an HTTP
/// request fails.
pub fn evaluate_verified_candidate_endpoint_with_progress(
    opts: &GradeEndpointOptions<'_>,
    candidate_stem: &str,
    candidate_gguf: &Path,
    expected_sha256: &str,
    cancel_flag: &AtomicBool,
    on_progress: Option<EvalProgressCallback<'_>>,
) -> Result<EvalReport, EvalClientError> {
    if cancel_flag.load(Ordering::Relaxed) {
        return Err(EvalClientError::Cancelled);
    }
    let base = validate_http_url(opts.base_url, opts.api_key.is_some())?;
    let agent = build_ureq_agent(opts.timeout_secs);
    let verified_model_id = verify_candidate_on_models_endpoint(
        &agent,
        &base,
        opts.api_key,
        candidate_stem,
        candidate_gguf,
        expected_sha256,
    )?;
    let pinned_opts = GradeEndpointOptions {
        model: &verified_model_id,
        model_gguf: Some(candidate_gguf),
        ..*opts
    };
    evaluate_endpoint_internal(
        &pinned_opts,
        Some((&verified_model_id, expected_sha256)),
        Some(cancel_flag),
        on_progress,
    )
}

/// Grade an ephemeral `mesh-llm serve --local-model-only --gguf <candidate_gguf>` instance spawned
/// directly by `mesh-distill` on a private loopback port.
///
/// `mesh-llm` `--local-model-only --gguf` advertises an opaque local handle (e.g.
/// `local-gguf/sha256-<16-hex>`), so caller-owned process provenance establishes which file was
/// loaded while this function verifies `candidate_gguf`'s SHA-256 against `expected_sha256` before
/// and after grading and checks every completion response stays on `served_model_id`.
///
/// # Errors
///
/// Returns [`EvalClientError`] if `candidate_gguf` does not match `expected_sha256`, changes during
/// evaluation, responds from a different model ID, is cancelled, or fails an HTTP request.
pub fn evaluate_ephemeral_candidate_endpoint(
    opts: &GradeEndpointOptions<'_>,
    served_model_id: &str,
    candidate_gguf: &Path,
    expected_sha256: &str,
    cancel_flag: &AtomicBool,
) -> Result<EvalReport, EvalClientError> {
    evaluate_ephemeral_candidate_endpoint_with_progress(
        opts,
        served_model_id,
        candidate_gguf,
        expected_sha256,
        cancel_flag,
        None,
    )
}

/// Variant of [`evaluate_ephemeral_candidate_endpoint`] reporting `(completed, total, task_id)`
/// after each graded task.
///
/// # Errors
///
/// Returns [`EvalClientError`] if digest verification fails, evaluation is cancelled, or an HTTP
/// request fails.
pub fn evaluate_ephemeral_candidate_endpoint_with_progress(
    opts: &GradeEndpointOptions<'_>,
    served_model_id: &str,
    candidate_gguf: &Path,
    expected_sha256: &str,
    cancel_flag: &AtomicBool,
    on_progress: Option<EvalProgressCallback<'_>>,
) -> Result<EvalReport, EvalClientError> {
    if cancel_flag.load(Ordering::Relaxed) {
        return Err(EvalClientError::Cancelled);
    }
    let actual_sha =
        distill_core::sha256_file(candidate_gguf).map_err(|source| EvalClientError::Io {
            path: candidate_gguf.display().to_string(),
            source,
        })?;
    if !actual_sha.eq_ignore_ascii_case(expected_sha256) {
        return Err(EvalClientError::EndpointIdentityMismatch {
            detail: format!(
                "candidate GGUF {} has sha256 {actual_sha}, expected {expected_sha256}",
                candidate_gguf.display()
            ),
        });
    }
    let pinned_opts = GradeEndpointOptions {
        model: served_model_id,
        model_gguf: Some(candidate_gguf),
        ..*opts
    };
    evaluate_endpoint_internal(
        &pinned_opts,
        Some((served_model_id, expected_sha256)),
        Some(cancel_flag),
        on_progress,
    )
}

fn verify_completion_identity(
    task_id: &str,
    task_model: Option<&str>,
    task_sha: Option<&str>,
    exp_model: &str,
    exp_sha: &str,
) -> Result<(), EvalClientError> {
    if task_model.is_none() && task_sha.is_none() {
        return Err(EvalClientError::EndpointIdentityMismatch {
            detail: format!(
                "completion response for {task_id} omitted both `model` and `model_sha256` identity fields"
            ),
        });
    }
    if let Some(actual_sha) = task_sha
        && !actual_sha.eq_ignore_ascii_case(exp_sha)
    {
        return Err(EvalClientError::EndpointIdentityMismatch {
            detail: format!(
                "completion response for {task_id} reported model_sha256 {actual_sha}, expected {exp_sha}"
            ),
        });
    }
    if let Some(actual_model) = task_model
        && actual_model != exp_model
        && task_sha.is_none_or(|s| !s.eq_ignore_ascii_case(exp_sha))
    {
        return Err(EvalClientError::EndpointIdentityMismatch {
            detail: format!(
                "completion response for {task_id} answered from model `{actual_model}`, expected `{exp_model}`"
            ),
        });
    }
    Ok(())
}

fn evaluate_endpoint_internal(
    opts: &GradeEndpointOptions<'_>,
    expected_identity: Option<(&str, &str)>,
    cancel_flag: Option<&AtomicBool>,
    mut on_progress: Option<EvalProgressCallback<'_>>,
) -> Result<EvalReport, EvalClientError> {
    let base = validate_http_url(opts.base_url, opts.api_key.is_some())?;
    let endpoint = format!("{base}/chat/completions");
    let (tasks, tasks_digest) = load_tasks_with_sha256(opts.tasks_path, opts.splits)?;
    if tasks.is_empty() {
        return Err(EvalClientError::NoMatchingTasks(
            opts.tasks_path.display().to_string(),
        ));
    }
    let tasks_sha256 = Some(tasks_digest);
    let pre_model_sha256 =
        match opts.model_gguf {
            Some(gguf_path) => Some(distill_core::sha256_file(gguf_path).map_err(|source| {
                EvalClientError::Io {
                    path: gguf_path.display().to_string(),
                    source,
                }
            })?),
            None => None,
        };
    if let (Some((_, exp_sha)), Some(pre_sha)) = (expected_identity, pre_model_sha256.as_deref())
        && !pre_sha.eq_ignore_ascii_case(exp_sha)
    {
        return Err(EvalClientError::EndpointIdentityMismatch {
            detail: format!(
                "local candidate GGUF pre-hash {pre_sha} does not match expected digest {exp_sha}"
            ),
        });
    }

    let agent = build_ureq_agent(opts.timeout_secs);

    let total_tasks = tasks.len();
    let mut results = Vec::with_capacity(total_tasks);
    let mut reported_model: Option<String> = None;
    for (idx, task) in tasks.iter().enumerate() {
        if cancel_flag.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(EvalClientError::Cancelled);
        }
        let (task_model, task_sha, graded) = evaluate_single_task(&agent, &endpoint, opts, task)?;
        if let Some((exp_model, exp_sha)) = expected_identity {
            verify_completion_identity(
                &task.id,
                task_model.as_deref(),
                task_sha.as_deref(),
                exp_model,
                exp_sha,
            )?;
        }
        if reported_model.is_none() {
            reported_model = task_model;
        }
        results.push(graded);
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(idx + 1, total_tasks, &task.id);
        }
    }

    if cancel_flag.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(EvalClientError::Cancelled);
    }

    let model_sha256 = match (opts.model_gguf, pre_model_sha256) {
        (Some(gguf_path), Some(pre_sha)) => {
            let post_sha =
                distill_core::sha256_file(gguf_path).map_err(|source| EvalClientError::Io {
                    path: gguf_path.display().to_string(),
                    source,
                })?;
            if post_sha != pre_sha {
                return Err(EvalClientError::ModelChangedDuringEval {
                    path: gguf_path.display().to_string(),
                });
            }
            Some(post_sha)
        }
        _ => None,
    };
    let summary = summarize_results(&results);
    Ok(EvalReport {
        model: reported_model.unwrap_or_else(|| opts.model.to_string()),
        base_url: Some(base),
        tasks_file: Some(opts.tasks_path.display().to_string()),
        tasks_sha256,
        model_sha256,
        summary,
        results,
    })
}

fn evaluate_single_task(
    agent: &ureq::Agent,
    endpoint: &str,
    opts: &GradeEndpointOptions<'_>,
    task: &distill_core::Task,
) -> Result<
    (
        Option<String>,
        Option<String>,
        distill_verify::GradedTaskResult,
    ),
    EvalClientError,
> {
    let messages = build_task_messages(task);
    let payload = json!({
        "model": opts.model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": opts.max_tokens,
    });
    let payload_bytes = serde_json::to_vec(&payload)?;
    let t0 = Instant::now();
    let mut req = agent
        .post(endpoint)
        .header("Content-Type", "application/json");
    if let Some(key) = opts.api_key {
        req = req.header("Authorization", &format!("Bearer {key}"));
    }
    let mut resp = req
        .send(payload_bytes.as_slice())
        .map_err(|err| EvalClientError::Http {
            endpoint: endpoint.to_string(),
            task_id: task.id.clone(),
            source: Box::new(err),
        })?;
    let status = resp.status().as_u16();
    let raw_body = resp
        .body_mut()
        .read_to_string()
        .map_err(|err| EvalClientError::Http {
            endpoint: endpoint.to_string(),
            task_id: task.id.clone(),
            source: Box::new(err),
        })?;
    if !(200..300).contains(&status) {
        return Err(EvalClientError::HttpStatus {
            endpoint: endpoint.to_string(),
            task_id: task.id.clone(),
            status,
            body: summarize_error_body(&raw_body),
        });
    }
    let body: Value = serde_json::from_str(&raw_body)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let reported_model = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let reported_sha = body
        .get("model_sha256")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let Some(content) = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c0| c0.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
    else {
        return Err(EvalClientError::MalformedResponse {
            endpoint: endpoint.to_string(),
            task_id: task.id.clone(),
            detail: "missing string choices[0].message.content".to_string(),
        });
    };
    let mut graded = grade_task(task, content);
    graded.elapsed_ms = (elapsed_ms * 10.0).round() / 10.0;
    Ok((reported_model, reported_sha, graded))
}

/// Write `report` as pretty JSON to `out_path`.
///
/// # Errors
///
/// Returns [`EvalClientError`] if creating parent directories or writing fails.
pub fn write_eval_report(
    report: &EvalReport,
    out_path: impl AsRef<Path>,
) -> Result<(), EvalClientError> {
    let out_path = out_path.as_ref();
    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| EvalClientError::Io {
        path: parent.display().to_string(),
        source,
    })?;
    let tmp_path = parent.join(format!(
        ".{}.{}.tmp",
        out_path.file_name().map_or_else(
            || "report.json".to_string(),
            |n| n.to_string_lossy().into_owned()
        ),
        Uuid::new_v4()
    ));
    let mut bytes = serde_json::to_vec_pretty(report)?;
    bytes.push(b'\n');

    let write_and_sync = || -> Result<(), std::io::Error> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        Ok(())
    };
    if let Err(source) = write_and_sync() {
        let _ = fs::remove_file(&tmp_path);
        return Err(EvalClientError::Io {
            path: tmp_path.display().to_string(),
            source,
        });
    }
    fs::rename(&tmp_path, out_path).map_err(|source| {
        let _ = fs::remove_file(&tmp_path);
        EvalClientError::Io {
            path: out_path.display().to_string(),
            source,
        }
    })?;
    #[cfg(unix)]
    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn spawn_one_shot_http(status_line: &'static str, body: String) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        std::thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                // Drain full HTTP headers + Content-Length body before replying so Windows TCP
                // does not emit RST (10053) on close with unread request bytes.
                let mut raw = Vec::with_capacity(4096);
                let mut tmp = [0_u8; 1024];
                let mut expected_total: Option<usize> = None;
                loop {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if expected_total.is_none()
                        && let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let headers = String::from_utf8_lossy(&raw[..hdr_end]);
                        let content_len = headers
                            .lines()
                            .find_map(|line| {
                                let (k, v) = line.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        expected_total = Some(hdr_end + 4 + content_len);
                    }
                    if expected_total.is_some_and(|need| raw.len() >= need) {
                        break;
                    }
                }
                let resp = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Write);
            }
        });
        format!("http://{addr}/v1")
    }

    #[test]
    fn verified_endpoint_rejects_filename_only_and_surfaces_http_error_body() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gguf = dir.path().join("cand.gguf");
        fs::write(&gguf, b"gguf-bytes").expect("write gguf");
        let sha = distill_core::sha256_file(&gguf).expect("sha");
        let tasks = dir.path().join("tasks.jsonl");
        fs::write(
            &tasks,
            r#"{"id":"c1","split":"control","prompt":"Say hi","answer_any":["hi"]}"#,
        )
        .expect("write tasks");

        // 1. Filename-only /v1/models without digest proof must be rejected (#1369).
        let name_only_url = spawn_one_shot_http(
            "200 OK",
            json!({"object": "list", "data": [{"id": "cand", "object": "model"}]}).to_string(),
        );
        let err = evaluate_verified_candidate_endpoint(
            &GradeEndpointOptions {
                base_url: &name_only_url,
                model: "cand",
                model_gguf: Some(&gguf),
                tasks_path: &tasks,
                splits: &[Split::Control],
                max_tokens: 32,
                timeout_secs: 5,
                api_key: None,
            },
            "cand",
            &gguf,
            &sha,
            &AtomicBool::new(false),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EvalClientError::EndpointIdentityMismatch { .. }
        ));

        // 2. Explicit conflicting digest overrides digest-bearing model ID (#1368).
        let bad_sha_url = spawn_one_shot_http(
            "200 OK",
            json!({
                "object": "list",
                "data": [{
                    "id": format!("local-gguf/sha256-{sha}"),
                    "model_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
                }]
            })
            .to_string(),
        );
        let err = evaluate_verified_candidate_endpoint(
            &GradeEndpointOptions {
                base_url: &bad_sha_url,
                model: "cand",
                model_gguf: Some(&gguf),
                tasks_path: &tasks,
                splits: &[Split::Control],
                max_tokens: 32,
                timeout_secs: 5,
                api_key: None,
            },
            "cand",
            &gguf,
            &sha,
            &AtomicBool::new(false),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EvalClientError::EndpointIdentityMismatch { .. }
        ));

        // 3. Verified completion omitting both model and model_sha256 must be rejected (#1372).
        let no_id_url = spawn_one_shot_http(
            "200 OK",
            json!({"choices": [{"message": {"role": "assistant", "content": "hi"}}]}).to_string(),
        );
        let err = evaluate_ephemeral_candidate_endpoint(
            &GradeEndpointOptions {
                base_url: &no_id_url,
                model: "local-gguf/sha256-deadbeef",
                model_gguf: Some(&gguf),
                tasks_path: &tasks,
                splits: &[Split::Control],
                max_tokens: 32,
                timeout_secs: 5,
                api_key: None,
            },
            "local-gguf/sha256-deadbeef",
            &gguf,
            &sha,
            &AtomicBool::new(false),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EvalClientError::EndpointIdentityMismatch { .. }
        ));
    }

    #[test]
    fn eval_client_surfaces_http_error_body() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tasks = dir.path().join("tasks.jsonl");
        fs::write(
            &tasks,
            r#"{"id":"c1","split":"control","prompt":"Say hi","answer_any":["hi"]}"#,
        )
        .expect("write tasks");

        // Non-2xx HTTP status surfaces server error message body cleanly.
        let err_502_url = spawn_one_shot_http(
            "502 Bad Gateway",
            json!({"error": {"message": "RuntimeError: failed to allocate compute pp buffers"}})
                .to_string(),
        );
        let err = evaluate_endpoint(&GradeEndpointOptions {
            base_url: &err_502_url,
            model: "cand",
            model_gguf: None,
            tasks_path: &tasks,
            splits: &[Split::Control],
            max_tokens: 32,
            timeout_secs: 5,
            api_key: None,
        })
        .unwrap_err();
        assert!(
            matches!(err, EvalClientError::HttpStatus { status: 502, ref body, .. } if body.contains("compute pp buffers")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn verify_loaded_model_accepts_digest_entry_after_filename_alias() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gguf = dir.path().join("cand.gguf");
        fs::write(&gguf, b"gguf-bytes").expect("write gguf");
        let sha = distill_core::sha256_file(&gguf).expect("sha");
        let expected_id = format!("local-gguf/sha256-{sha}");

        let url = spawn_one_shot_http(
            "200 OK",
            json!({
                "object": "list",
                "data": [
                    {"id": "cand", "object": "model"},
                    {"id": expected_id, "object": "model"}
                ]
            })
            .to_string(),
        );
        let agent = ureq::Agent::new_with_defaults();
        let resolved = verify_candidate_on_models_endpoint(&agent, &url, None, "cand", &gguf, &sha)
            .expect("digest-verified entry after filename alias must succeed");
        assert_eq!(resolved, expected_id);
    }
}
