//! Pure-Rust direct consented JSONL dataset normalizer (`chat`, `tools`, `completions`, `text`)
//! with deterministic secret redaction and split SHA-256 manifest generation (`#1923`).

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::capture::{CapturePrepError, PreparedSftRow};
use crate::manifest::sha256_bytes;
use crate::redact::{SecretPolicy, messages_have_secrets, redact_messages};
use crate::schema::ChatMessage;

/// Input JSONL schema accepted by [`normalize_consented_dataset`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetFormat {
    /// Detect per-row schema automatically (`messages`, `prompt`+`completion`, or `text`).
    #[default]
    Auto,
    /// Standard chat format (`{"messages": [{"role": ..., "content": ...}]}`).
    Chat,
    /// Tool-calling chat format (`{"messages": [...], "tools": [...]}`).
    Tools,
    /// Prompt/completion pairs (`{"prompt": "...", "completion": "..."}`).
    Completions,
    /// Raw document text (`{"text": "..."}`), wrapped as an assistant continuation row.
    Text,
}

impl DatasetFormat {
    /// Canonical `snake_case` format name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Chat => "chat",
            Self::Tools => "tools",
            Self::Completions => "completions",
            Self::Text => "text",
        }
    }
}

impl fmt::Display for DatasetFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DatasetFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "chat" => Ok(Self::Chat),
            "tools" => Ok(Self::Tools),
            "completions" => Ok(Self::Completions),
            "text" => Ok(Self::Text),
            other => Err(format!(
                "invalid dataset format {other:?} (expected 'auto', 'chat', 'tools', 'completions', or 'text')"
            )),
        }
    }
}

/// Options controlling [`normalize_consented_dataset`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestOptions {
    /// Expected input JSONL format (`Auto` detects per line).
    pub format: DatasetFormat,
    /// Credential/secret handling policy (defaults to [`SecretPolicy::Redact`]).
    pub secret_policy: SecretPolicy,
    /// Also scrub/drop email addresses when `secret_policy != SecretPolicy::Off`.
    pub redact_emails: bool,
    /// Optional explicit held-out validation JSONL split to normalize and hash as `val_sft.jsonl`.
    pub val_path: Option<PathBuf>,
    /// Optional explicit held-out test JSONL split to hash (never written into training files).
    pub test_path: Option<PathBuf>,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self {
            format: DatasetFormat::Auto,
            secret_policy: SecretPolicy::Redact,
            redact_emails: false,
            val_path: None,
            test_path: None,
        }
    }
}

/// Sanitized manifest written by [`normalize_consented_dataset`] (`manifest.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestManifest {
    /// Requested input schema format.
    pub format: DatasetFormat,
    /// Basenames of ingested training JSONL files.
    pub input_files: Vec<String>,
    /// Applied credential/secret policy.
    pub secret_policy: SecretPolicy,
    /// Whether emails were scrubbed/dropped.
    pub redact_emails: bool,
    /// Total valid training examples written to `train_sft.jsonl`.
    pub kept_examples: usize,
    /// Total valid validation examples written to `val_sft.jsonl` (0 if no `val_path`).
    pub kept_val_examples: usize,
    /// Lines skipped due to invalid JSON or missing required fields.
    pub skipped_invalid: usize,
    /// Lines dropped by `SecretPolicy::Drop`.
    pub skipped_secret_turns: usize,
    /// Kept rows modified by `SecretPolicy::Redact`.
    pub redacted_turns: usize,
    /// SHA-256 of written `train_sft.jsonl`.
    pub train_sft_sha256: String,
    /// SHA-256 of written `val_sft.jsonl`, if `val_path` was supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_sft_sha256: Option<String>,
    /// SHA-256 of supplied `test_path`, if provided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_sha256: Option<String>,
}

fn open_regular_input(path: &Path) -> Result<File, CapturePrepError> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(CapturePrepError::Io {
            path: path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing symlinked dataset input",
            ),
        });
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = opts.open(path).map_err(|source| CapturePrepError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let meta = file.metadata().map_err(|source| CapturePrepError::Io {
        path: path.display().to_string(),
        source,
    })?;
    if !meta.file_type().is_file() {
        return Err(CapturePrepError::Io {
            path: path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing non-regular dataset input",
            ),
        });
    }
    Ok(file)
}

fn parse_chat_messages(obj: &Map<String, Value>, include_tools: bool) -> Option<Vec<ChatMessage>> {
    let raw_msgs = obj.get("messages")?.as_array()?;
    let tools_block = if include_tools
        && let Some(tools) = obj.get("tools").and_then(Value::as_array)
        && !tools.is_empty()
        && let Ok(tools_json) = serde_json::to_string(tools)
    {
        Some(format!("Available tools JSON:\n{tools_json}"))
    } else {
        None
    };
    let mut out = Vec::with_capacity(raw_msgs.len() + 1);
    for m in raw_msgs {
        let role = m.get("role").and_then(Value::as_str)?.trim();
        let content = match m.get("content") {
            None | Some(Value::Null) => "",
            Some(Value::String(s)) => s.as_str(),
            Some(_) => return None,
        };
        if role.is_empty() {
            return None;
        }
        let formatted_content = if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array)
            && !tcs.is_empty()
            && let Ok(tc_json) = serde_json::to_string(tcs)
        {
            if content.trim().is_empty() {
                format!("<tool_calls>\n{tc_json}\n</tool_calls>")
            } else {
                format!("{content}\n<tool_calls>\n{tc_json}\n</tool_calls>")
            }
        } else {
            content.to_string()
        };
        if formatted_content.trim().is_empty() {
            return None;
        }
        out.push(ChatMessage {
            role: role.to_string(),
            content: formatted_content,
        });
    }
    if let Some(block) = tools_block {
        if let Some(first) = out.first_mut()
            && first.role == "system"
        {
            first.content = format!("{}\n\n{block}", first.content);
        } else {
            out.insert(
                0,
                ChatMessage {
                    role: "system".to_string(),
                    content: block,
                },
            );
        }
    }
    let ends_with_assistant = out.last().is_some_and(|m| m.role == "assistant");
    (out.len() >= 2 && ends_with_assistant).then_some(out)
}

fn parse_completions_row(obj: &Map<String, Value>) -> Option<Vec<ChatMessage>> {
    let prompt = obj.get("prompt").and_then(Value::as_str)?.trim();
    let completion = obj.get("completion").and_then(Value::as_str)?.trim();
    if prompt.is_empty() || completion.is_empty() {
        return None;
    }
    let mut msgs = Vec::with_capacity(3);
    if let Some(sys) = obj
        .get("system")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        msgs.push(ChatMessage {
            role: "system".to_string(),
            content: sys.to_string(),
        });
    }
    msgs.push(ChatMessage {
        role: "user".to_string(),
        content: prompt.to_string(),
    });
    msgs.push(ChatMessage {
        role: "assistant".to_string(),
        content: completion.to_string(),
    });
    Some(msgs)
}

fn parse_text_row(obj: &Map<String, Value>) -> Option<Vec<ChatMessage>> {
    let text = obj.get("text").and_then(Value::as_str)?.trim();
    if text.is_empty() {
        return None;
    }
    Some(vec![
        ChatMessage {
            role: "user".to_string(),
            content: "Continue or summarize the following document.".to_string(),
        },
        ChatMessage {
            role: "assistant".to_string(),
            content: text.to_string(),
        },
    ])
}

fn parse_row_messages(obj: &Map<String, Value>, format: DatasetFormat) -> Option<Vec<ChatMessage>> {
    match format {
        DatasetFormat::Chat => parse_chat_messages(obj, false),
        DatasetFormat::Tools => parse_chat_messages(obj, true),
        DatasetFormat::Completions => parse_completions_row(obj),
        DatasetFormat::Text => parse_text_row(obj),
        DatasetFormat::Auto => {
            if obj.contains_key("messages") {
                parse_chat_messages(obj, obj.contains_key("tools"))
            } else if obj.contains_key("prompt") && obj.contains_key("completion") {
                parse_completions_row(obj)
            } else if obj.contains_key("text") {
                parse_text_row(obj)
            } else {
                None
            }
        }
    }
}

#[derive(Default)]
struct SplitStats {
    skipped_invalid: usize,
    skipped_secret_turns: usize,
    redacted_turns: usize,
}

fn ingest_jsonl_split(
    paths: &[PathBuf],
    format: DatasetFormat,
    secret_policy: SecretPolicy,
    redact_emails: bool,
) -> Result<(Vec<PreparedSftRow>, SplitStats), CapturePrepError> {
    let mut rows = Vec::new();
    let mut stats = SplitStats::default();
    for path in paths {
        let file = open_regular_input(path)?;
        let mut reader = BufReader::new(file);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let n = reader
                .read_until(b'\n', &mut buf)
                .map_err(|source| CapturePrepError::Io {
                    path: path.display().to_string(),
                    source,
                })?;
            if n == 0 {
                break;
            }
            let Ok(raw) = std::str::from_utf8(&buf) else {
                stats.skipped_invalid += 1;
                continue;
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) else {
                stats.skipped_invalid += 1;
                continue;
            };
            let Some(mut messages) = parse_row_messages(&obj, format) else {
                stats.skipped_invalid += 1;
                continue;
            };
            match secret_policy {
                SecretPolicy::Off => {}
                SecretPolicy::Drop => {
                    if messages_have_secrets(&messages, redact_emails) {
                        stats.skipped_secret_turns += 1;
                        continue;
                    }
                }
                SecretPolicy::Redact => {
                    if redact_messages(&mut messages, redact_emails) > 0 {
                        stats.redacted_turns += 1;
                    }
                }
            }
            rows.push(PreparedSftRow { messages });
        }
    }
    Ok((rows, stats))
}

fn write_bytes_atomic(path: &Path, payload: &[u8]) -> Result<(), CapturePrepError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let tmp = parent.join(format!(
        ".{}.{}.tmp",
        path.file_name().map_or_else(
            || "dataset".to_string(),
            |n| n.to_string_lossy().into_owned()
        ),
        Uuid::new_v4()
    ));
    let write_res = || -> Result<(), std::io::Error> {
        let mut opts = fs::OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(payload)?;
        f.sync_all()?;
        Ok(())
    };
    if let Err(source) = write_res() {
        let _ = fs::remove_file(&tmp);
        return Err(CapturePrepError::Io {
            path: tmp.display().to_string(),
            source,
        });
    }
    fs::rename(&tmp, path).map_err(|source| {
        let _ = fs::remove_file(&tmp);
        CapturePrepError::Io {
            path: path.display().to_string(),
            source,
        }
    })
}

fn write_sft_jsonl(path: &Path, rows: &[PreparedSftRow]) -> Result<String, CapturePrepError> {
    let mut buf = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut buf, row)?;
        buf.push(b'\n');
    }
    write_bytes_atomic(path, &buf)?;
    Ok(sha256_bytes(&buf))
}

#[derive(Clone, Debug)]
struct FileIdentity {
    canonical: Option<PathBuf>,
    #[cfg(unix)]
    dev_ino: Option<(u64, u64)>,
}

impl FileIdentity {
    fn from_path(path: &Path) -> Self {
        let canonical = fs::canonicalize(path).ok();
        #[cfg(unix)]
        let dev_ino = {
            use std::os::unix::fs::MetadataExt;
            fs::metadata(path).ok().map(|m| (m.dev(), m.ino()))
        };
        Self {
            canonical,
            #[cfg(unix)]
            dev_ino,
        }
    }

    fn matches(&self, other: &Self) -> bool {
        if let (Some(a), Some(b)) = (&self.canonical, &other.canonical)
            && a == b
        {
            return true;
        }
        #[cfg(unix)]
        if let (Some(a), Some(b)) = (self.dev_ino, other.dev_ino)
            && a == b
        {
            return true;
        }
        false
    }
}

fn check_split_path_overlap(
    inputs: &[PathBuf],
    val_path: Option<&Path>,
    test_path: Option<&Path>,
    out_dir: &Path,
) -> Result<(), CapturePrepError> {
    let invalid = |path: &Path, msg: &str| CapturePrepError::Io {
        path: path.display().to_string(),
        source: std::io::Error::new(std::io::ErrorKind::InvalidInput, msg),
    };
    let train_ids: Vec<(&PathBuf, FileIdentity)> = inputs
        .iter()
        .map(|p| (p, FileIdentity::from_path(p)))
        .collect();
    let val_id = val_path.map(|p| (p, FileIdentity::from_path(p)));
    let test_id = test_path.map(|p| (p, FileIdentity::from_path(p)));

    if let Some((vp, vid)) = &val_id
        && train_ids.iter().any(|(_, tid)| tid.matches(vid))
    {
        return Err(invalid(
            vp,
            "validation split overlaps with training input file",
        ));
    }
    if let Some((tp, tid)) = &test_id {
        if train_ids.iter().any(|(_, tr)| tr.matches(tid)) {
            return Err(invalid(tp, "test split overlaps with training input file"));
        }
        if let Some((_, vid)) = &val_id
            && vid.matches(tid)
        {
            return Err(invalid(
                tp,
                "test split overlaps with validation split file",
            ));
        }
    }

    let out_canon = fs::canonicalize(out_dir).unwrap_or_else(|_| out_dir.to_path_buf());
    let reserved_names = [
        "train_sft.jsonl",
        "val_sft.jsonl",
        "manifest.json",
        ".ingest.lock",
    ];
    let reserved: Vec<(PathBuf, FileIdentity)> = reserved_names
        .iter()
        .map(|name| {
            let p = out_dir.join(name);
            let mut id = FileIdentity::from_path(&p);
            if id.canonical.is_none() {
                id.canonical = Some(out_canon.join(name));
            }
            (p, id)
        })
        .collect();
    let all_inputs = train_ids
        .iter()
        .map(|(p, id)| (p.as_path(), id))
        .chain(val_id.as_ref().map(|(p, id)| (*p, id)))
        .chain(test_id.as_ref().map(|(p, id)| (*p, id)));
    for (in_path, in_id) in all_inputs {
        if reserved.iter().any(|(_, rid)| rid.matches(in_id)) {
            return Err(invalid(
                in_path,
                "input split collides with reserved ingest output file in out_dir",
            ));
        }
    }
    Ok(())
}

fn lock_ingest_dir(out_dir: &Path) -> Result<File, CapturePrepError> {
    let lock_path = out_dir.join(".ingest.lock");
    let mut opts = fs::OpenOptions::new();
    opts.create(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let file = opts
        .open(&lock_path)
        .map_err(|source| CapturePrepError::Io {
            path: lock_path.display().to_string(),
            source,
        })?;
    file.lock().map_err(|source| CapturePrepError::Io {
        path: lock_path.display().to_string(),
        source,
    })?;
    Ok(file)
}

fn remove_if_exists(path: &Path) -> Result<(), CapturePrepError> {
    if let Err(err) = fs::remove_file(path)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        return Err(CapturePrepError::Io {
            path: path.display().to_string(),
            source: err,
        });
    }
    Ok(())
}

/// Normalize explicit consented `chat`, `tools`, `completions`, or `text` JSONL inputs into
/// canonical `train_sft.jsonl` (+ optional `val_sft.jsonl`) and a split-hashed `manifest.json`.
///
/// # Errors
///
/// Returns [`CapturePrepError`] if any input is missing, symlinked, or cannot be written.
pub fn normalize_consented_dataset<P: AsRef<Path>>(
    input_paths: &[P],
    out_dir: impl AsRef<Path>,
    opts: &IngestOptions,
) -> Result<IngestManifest, CapturePrepError> {
    let out_dir = out_dir.as_ref();
    let inputs: Vec<PathBuf> = input_paths
        .iter()
        .map(|p| p.as_ref().to_path_buf())
        .collect();
    if inputs.is_empty() {
        return Err(CapturePrepError::Io {
            path: out_dir.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "at least one input JSONL file is required",
            ),
        });
    }
    check_split_path_overlap(
        &inputs,
        opts.val_path.as_deref(),
        opts.test_path.as_deref(),
        out_dir,
    )?;
    let (train_rows, mut stats) =
        ingest_jsonl_split(&inputs, opts.format, opts.secret_policy, opts.redact_emails)?;
    let val_rows = if let Some(val_path) = &opts.val_path {
        let (rows, vstats) = ingest_jsonl_split(
            std::slice::from_ref(val_path),
            opts.format,
            opts.secret_policy,
            opts.redact_emails,
        )?;
        stats.skipped_invalid += vstats.skipped_invalid;
        stats.skipped_secret_turns += vstats.skipped_secret_turns;
        stats.redacted_turns += vstats.redacted_turns;
        Some(rows)
    } else {
        None
    };
    let test_sha256 = if let Some(test_path) = &opts.test_path {
        let mut f = open_regular_input(test_path)?;
        Some(
            crate::manifest::sha256_reader(&mut f).map_err(|source| CapturePrepError::Io {
                path: test_path.display().to_string(),
                source,
            })?,
        )
    } else {
        None
    };

    fs::create_dir_all(out_dir).map_err(|source| CapturePrepError::Io {
        path: out_dir.display().to_string(),
        source,
    })?;
    let _dir_lock = lock_ingest_dir(out_dir)?;
    let manifest_path = out_dir.join("manifest.json");
    remove_if_exists(&manifest_path)?;

    let train_sft_sha256 = write_sft_jsonl(&out_dir.join("train_sft.jsonl"), &train_rows)?;
    let val_out = out_dir.join("val_sft.jsonl");
    let (kept_val_examples, val_sft_sha256) = if let Some(vrows) = &val_rows {
        let hash = write_sft_jsonl(&val_out, vrows)?;
        (vrows.len(), Some(hash))
    } else {
        remove_if_exists(&val_out)?;
        (0, None)
    };

    let manifest = IngestManifest {
        format: opts.format,
        input_files: inputs
            .iter()
            .map(|p| {
                p.file_name().map_or_else(
                    || p.display().to_string(),
                    |n| n.to_string_lossy().into_owned(),
                )
            })
            .collect(),
        secret_policy: opts.secret_policy,
        redact_emails: opts.redact_emails,
        kept_examples: train_rows.len(),
        kept_val_examples,
        skipped_invalid: stats.skipped_invalid,
        skipped_secret_turns: stats.skipped_secret_turns,
        redacted_turns: stats.redacted_turns,
        train_sft_sha256,
        val_sft_sha256,
        test_sha256,
    };
    let mut bytes = serde_json::to_vec_pretty(&manifest)?;
    bytes.push(b'\n');
    write_bytes_atomic(&manifest_path, &bytes)?;
    #[cfg(unix)]
    if let Ok(d) = File::open(out_dir) {
        let _ = d.sync_all();
    }
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_chat_tools_completions_and_text_with_secret_redaction_and_split_hashes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let train_in = dir.path().join("raw_train.jsonl");
        let val_in = dir.path().join("raw_val.jsonl");
        let test_in = dir.path().join("raw_test.jsonl");
        fs::write(
            &train_in,
            concat!(
                r#"{"messages":[{"role":"user","content":"use key sk-live-1234567890abcdefghij"},{"role":"assistant","content":"done"}]}"#,
                "\n",
                r#"{"tools":[{"type":"function","function":{"name":"lookup"}}],"messages":[{"role":"user","content":"check"},{"role":"assistant","content":"","tool_calls":[{"name":"lookup","arguments":"{}"}]}]}"#,
                "\n",
                r#"{"prompt":"Explain rust","completion":"Memory safe systems language."}"#,
                "\n",
                r#"{"text":"Runbook procedure alpha."}"#,
                "\n",
                "not-json\n",
            ),
        )
        .expect("write train");
        fs::write(&val_in, r#"{"prompt":"val q","completion":"val a"}"#).expect("write val");
        fs::write(&test_in, r#"{"prompt":"test q","completion":"test a"}"#).expect("write test");

        let out_dir = dir.path().join("out");
        let manifest = normalize_consented_dataset(
            &[train_in],
            &out_dir,
            &IngestOptions {
                format: DatasetFormat::Auto,
                secret_policy: SecretPolicy::Redact,
                redact_emails: false,
                val_path: Some(val_in),
                test_path: Some(test_in),
            },
        )
        .expect("normalize");
        assert_eq!(manifest.kept_examples, 4);
        assert_eq!(manifest.kept_val_examples, 1);
        assert_eq!(manifest.skipped_invalid, 1);
        assert_eq!(manifest.redacted_turns, 1);
        assert!(manifest.val_sft_sha256.is_some());
        assert!(manifest.test_sha256.is_some());
        let train_out = fs::read_to_string(out_dir.join("train_sft.jsonl")).expect("read train");
        assert!(!train_out.contains("sk-live-1234567890"));
        assert!(train_out.contains("[REDACTED_SECRET]"));
        assert!(train_out.contains("Available tools JSON:"));
    }
}
