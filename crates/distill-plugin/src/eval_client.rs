//! `OpenAI`-compatible live endpoint evaluator (`mesh-distill grade`).

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use distill_core::{SchemaError, Split, build_task_messages, load_tasks};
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

/// Evaluate all tasks matching `opts.splits` against `opts.base_url` and return an [`EvalReport`].
///
/// # Errors
///
/// Returns [`EvalClientError`] if the URL is invalid, tasks cannot be loaded, or an HTTP call fails.
pub fn evaluate_endpoint(opts: &GradeEndpointOptions<'_>) -> Result<EvalReport, EvalClientError> {
    let base = validate_http_url(opts.base_url, opts.api_key.is_some())?;
    let endpoint = format!("{base}/chat/completions");
    let tasks = load_tasks(opts.tasks_path, opts.splits)?;
    if tasks.is_empty() {
        return Err(EvalClientError::NoMatchingTasks(
            opts.tasks_path.display().to_string(),
        ));
    }
    let tasks_sha256 = Some(
        distill_core::sha256_file(opts.tasks_path).map_err(|source| EvalClientError::Io {
            path: opts.tasks_path.display().to_string(),
            source,
        })?,
    );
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

    #[expect(
        deprecated,
        reason = "ring avoids aws-lc-sys CMake/NASM build requirements across Windows ARM64 and 5-OS CI"
    )]
    let ring_provider = rustls::crypto::ring::default_provider();
    let tls_cfg = ureq::tls::TlsConfig::builder()
        .unversioned_rustls_crypto_provider(std::sync::Arc::new(ring_provider))
        .build();
    let agent_cfg = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(opts.timeout_secs)))
        .tls_config(tls_cfg)
        .build();
    let agent: ureq::Agent = agent_cfg.into();

    let mut results = Vec::with_capacity(tasks.len());
    let mut reported_model: Option<String> = None;
    for task in &tasks {
        let (task_model, graded) = evaluate_single_task(&agent, &endpoint, opts, task)?;
        if reported_model.is_none() {
            reported_model = task_model;
        }
        results.push(graded);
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
) -> Result<(Option<String>, distill_verify::GradedTaskResult), EvalClientError> {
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
    let raw_body = resp
        .body_mut()
        .read_to_string()
        .map_err(|err| EvalClientError::Http {
            endpoint: endpoint.to_string(),
            task_id: task.id.clone(),
            source: Box::new(err),
        })?;
    let body: Value = serde_json::from_str(&raw_body)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let reported_model = body
        .get("model")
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
    Ok((reported_model, graded))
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
