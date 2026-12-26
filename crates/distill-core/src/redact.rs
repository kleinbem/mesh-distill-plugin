//! Deterministic credential/PII redaction and `#3298` capture retention/pruning (`#2575`).

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Seek, SeekFrom, Write};
use std::path::Path;
use std::str::FromStr;
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::capture::CapturePrepError;
use crate::schema::ChatMessage;

/// How `prepare` handles credentials/secrets detected in `#3298` capture turns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecretPolicy {
    /// Replace detected secrets in-place with `[REDACTED_SECRET]` (default).
    #[default]
    Redact,
    /// Skip any turn whose messages or DPO drafts contain a detected secret.
    Drop,
    /// Disable secret scanning and pass text through unchanged.
    Off,
}

impl SecretPolicy {
    /// Canonical lowercase name used in CLI arguments and JSON manifests.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Redact => "redact",
            Self::Drop => "drop",
            Self::Off => "off",
        }
    }
}

impl fmt::Display for SecretPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SecretPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "redact" => Ok(Self::Redact),
            "drop" => Ok(Self::Drop),
            "off" | "none" => Ok(Self::Off),
            other => Err(format!(
                "invalid secret_policy `{other}` (expected `redact`, `drop`, or `off`)"
            )),
        }
    }
}

struct SecretRule {
    regex: Regex,
    replacement: &'static str,
}

static SECRET_RULES: LazyLock<Vec<SecretRule>> = LazyLock::new(|| {
    let defs: &[(&str, &str)] = &[
        (
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            "[REDACTED_PRIVATE_KEY]",
        ),
        (
            r#"(?i)\b(authorization["']?\s*:\s*["']?(?:bearer|basic)\s+)([A-Za-z0-9._~+/=-]{12,})"#,
            "${1}[REDACTED_SECRET]",
        ),
        (
            r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
            "[REDACTED_JWT]",
        ),
        (
            r"\b(?:sk-ant-[A-Za-z0-9_-]{16,}|sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|glpat-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})\b",
            "[REDACTED_SECRET]",
        ),
    ];
    defs.iter()
        .map(|(pat, repl)| SecretRule {
            regex: Regex::new(pat).expect("compiled static secret regex"),
            replacement: repl,
        })
        .collect()
});

static CREDENTIAL_ASSIGN_RULES: LazyLock<[Regex; 3]> = LazyLock::new(|| {
    [
        // Double-quoted credential values (allowing punctuation, spaces, and backslash escapes).
        Regex::new(
            r#"(?i)\b((?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd)["']?\s*[:=]\s*")((?:[^"\\\r\n]|\\.){8,})(")"#,
        )
        .expect("compiled double-quoted credential regex"),
        // Single-quoted credential values (allowing punctuation, spaces, and backslash escapes).
        Regex::new(
            r"(?i)\b((?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd)[\x22']?\s*[:=]\s*')((?:[^'\\\r\n]|\\.){8,})(')",
        )
        .expect("compiled single-quoted credential regex"),
        // Unquoted credential values (allowing punctuation, stopping at whitespace or delimiters).
        Regex::new(
            r#"(?i)\b((?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd)["']?\s*[:=]\s*)([^\s"',;)}\]]{12,})()"#,
        )
        .expect("compiled unquoted credential regex"),
    ]
});

fn redact_credential_assignments(input: &str) -> (String, usize) {
    let mut current = input.to_string();
    let mut hits = 0_usize;
    for regex in CREDENTIAL_ASSIGN_RULES.iter() {
        let mut rule_hits = 0_usize;
        let replaced = regex.replace_all(&current, |caps: &regex::Captures<'_>| {
            let val = &caps[2];
            if val == "[REDACTED_SECRET]" {
                return caps[0].to_string();
            }
            rule_hits += 1;
            format!("{}[REDACTED_SECRET]{}", &caps[1], &caps[3])
        });
        if rule_hits > 0 {
            hits += rule_hits;
            current = replaced.into_owned();
        }
    }
    (current, hits)
}

fn has_credential_assignment(input: &str) -> bool {
    CREDENTIAL_ASSIGN_RULES.iter().any(|regex| {
        regex
            .captures_iter(input)
            .any(|caps| &caps[2] != "[REDACTED_SECRET]")
    })
}

static EMAIL_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
        .expect("compiled static email regex")
});

/// Scrub high-confidence credentials (and optionally email addresses) from `input`.
/// Returns `(scrubbed_text, match_count)`.
#[must_use]
pub fn redact_text(input: &str, redact_emails: bool) -> (String, usize) {
    let mut current = input.to_string();
    let mut total_hits = 0_usize;
    for rule in SECRET_RULES.iter() {
        let hits = rule.regex.find_iter(&current).count();
        if hits > 0 {
            total_hits += hits;
            current = rule
                .regex
                .replace_all(&current, rule.replacement)
                .into_owned();
        }
    }
    let (after_assign, assign_hits) = redact_credential_assignments(&current);
    if assign_hits > 0 {
        total_hits += assign_hits;
        current = after_assign;
    }
    if redact_emails {
        let hits = EMAIL_REGEX.find_iter(&current).count();
        if hits > 0 {
            total_hits += hits;
            current = EMAIL_REGEX
                .replace_all(&current, "[REDACTED_EMAIL]")
                .into_owned();
        }
    }
    (current, total_hits)
}

/// Return `true` iff `input` matches any secret rule (or email rule when `check_emails == true`).
#[must_use]
pub fn text_has_secrets(input: &str, check_emails: bool) -> bool {
    if SECRET_RULES.iter().any(|r| r.regex.is_match(input)) || has_credential_assignment(input) {
        return true;
    }
    check_emails && EMAIL_REGEX.is_match(input)
}

/// Scrub all chat message contents in place and return the total number of redactions applied.
pub fn redact_messages(messages: &mut [ChatMessage], redact_emails: bool) -> usize {
    let mut total = 0_usize;
    for msg in messages {
        let (scrubbed, hits) = redact_text(&msg.content, redact_emails);
        if hits > 0 {
            msg.content = scrubbed;
            total += hits;
        }
    }
    total
}

/// Return `true` if any message in `messages` contains a detected secret (or email if enabled).
#[must_use]
pub fn messages_have_secrets(messages: &[ChatMessage], check_emails: bool) -> bool {
    messages
        .iter()
        .any(|m| text_has_secrets(&m.content, check_emails))
}

/// Summary produced by [`inspect_capture_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureInspection {
    /// Capture file path inspected.
    pub path: String,
    /// File size in bytes.
    pub file_bytes: u64,
    /// Total non-empty lines read.
    pub total_lines: usize,
    /// Valid JSON object lines.
    pub valid_json_lines: usize,
    /// Lines where `synthesized == true`.
    pub synthesized_turns: usize,
    /// Synthesized turns with at least 2 worker drafts.
    pub multi_draft_turns: usize,
    /// Valid lines matching secret (or email) patterns.
    pub turns_with_secrets: usize,
    /// Oldest parsed Unix timestamp (seconds), if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oldest_ts_unix_secs: Option<u64>,
    /// Newest parsed Unix timestamp (seconds), if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newest_ts_unix_secs: Option<u64>,
}

/// Summary produced by [`prune_capture_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturePruneSummary {
    /// Capture file path pruned.
    pub path: String,
    /// Non-empty lines present before pruning.
    pub lines_before: usize,
    /// Lines retained after pruning.
    pub lines_kept: usize,
    /// Lines removed because their timestamp exceeded `max_age_days`.
    pub lines_removed_age: usize,
    /// Lines removed because they matched secret (or email) patterns.
    pub lines_removed_secrets: usize,
    /// Whether this invocation ran in `--dry-run` mode without modifying disk.
    pub dry_run: bool,
}

fn value_has_secrets(val: &Value, check_emails: bool) -> bool {
    match val {
        Value::String(s) => text_has_secrets(s, check_emails),
        Value::Array(items) => items
            .iter()
            .any(|item| value_has_secrets(item, check_emails)),
        Value::Object(map) => map.values().any(|v| value_has_secrets(v, check_emails)),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

fn open_regular_capture_file(
    path: &Path,
    writable: bool,
) -> Result<(File, fs::Metadata), CapturePrepError> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(CapturePrepError::Io {
            path: path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing symlinked capture file",
            ),
        });
    }
    let mut open_opts = OpenOptions::new();
    open_opts.read(true).write(writable);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = open_opts
        .open(path)
        .map_err(|source| CapturePrepError::Io {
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
                "refusing non-regular capture file",
            ),
        });
    }
    Ok((file, meta))
}

fn extract_ts_unix_secs(val: &Value) -> Option<u64> {
    let raw = val.get("ts")?;
    if let Some(n) = raw.as_u64() {
        // Accept seconds or milliseconds since epoch.
        return Some(if n > 10_000_000_000 { n / 1000 } else { n });
    }
    if let Some(f) = raw.as_f64()
        && f.is_finite()
        && f >= 0.0
    {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "f is verified finite and non-negative above; Unix timestamps fit in u64"
        )]
        let n = f as u64;
        return Some(if n > 10_000_000_000 { n / 1000 } else { n });
    }
    None
}

/// Inspect a `#3298` `MESH_MOA_CAPTURE_PATH` JSONL file without modifying it.
///
/// # Errors
///
/// Returns [`CapturePrepError::Io`] if `path` is a symlink or cannot be read.
pub fn inspect_capture_file(
    path: impl AsRef<Path>,
    check_emails: bool,
) -> Result<CaptureInspection, CapturePrepError> {
    let path = path.as_ref();
    let (file, meta) = open_regular_capture_file(path, false)?;
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    let mut summary = CaptureInspection {
        path: path.display().to_string(),
        file_bytes: meta.len(),
        total_lines: 0,
        valid_json_lines: 0,
        synthesized_turns: 0,
        multi_draft_turns: 0,
        turns_with_secrets: 0,
        oldest_ts_unix_secs: None,
        newest_ts_unix_secs: None,
    };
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
            summary.total_lines += 1;
            continue;
        };
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        summary.total_lines += 1;
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if !val.is_object() {
            continue;
        }
        summary.valid_json_lines += 1;
        let synthesized = val.get("synthesized").and_then(Value::as_bool) == Some(true);
        if synthesized {
            summary.synthesized_turns += 1;
            let drafts_len = val
                .get("drafts")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            if drafts_len >= 2 {
                summary.multi_draft_turns += 1;
            }
        }
        if value_has_secrets(&val, check_emails) || text_has_secrets(line, check_emails) {
            summary.turns_with_secrets += 1;
        }
        if let Some(ts) = extract_ts_unix_secs(&val) {
            summary.oldest_ts_unix_secs =
                Some(summary.oldest_ts_unix_secs.map_or(ts, |old| old.min(ts)));
            summary.newest_ts_unix_secs =
                Some(summary.newest_ts_unix_secs.map_or(ts, |new| new.max(ts)));
        }
    }
    Ok(summary)
}

fn rewrite_locked_capture_in_place(
    file: &mut File,
    path: &Path,
    payload: &[u8],
) -> Result<(), CapturePrepError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staging_path = parent.join(format!(
        ".{}.{}.prune-staging",
        path.file_name().map_or_else(
            || "capture".to_string(),
            |n| n.to_string_lossy().into_owned()
        ),
        uuid::Uuid::new_v4()
    ));
    let stage_res = || -> Result<(), std::io::Error> {
        let mut opts = OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&staging_path)?;
        f.write_all(payload)?;
        f.sync_all()?;
        Ok(())
    };
    if let Err(source) = stage_res() {
        let _ = fs::remove_file(&staging_path);
        return Err(CapturePrepError::Io {
            path: staging_path.display().to_string(),
            source,
        });
    }
    // Rewrite the locked inode in place so `mesh-llm`'s `#3298` capture writer (which locks
    // the capture file itself via `File::lock`) cannot lose concurrent appends across a rename,
    // and Windows does not reject replacing an open locked file.
    let write_res = (|| -> Result<(), std::io::Error> {
        file.seek(SeekFrom::Start(0))?;
        file.write_all(payload)?;
        file.set_len(u64::try_from(payload.len()).unwrap_or(u64::MAX))?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(source) = write_res {
        return Err(CapturePrepError::Io {
            path: path.display().to_string(),
            source,
        });
    }
    let _ = fs::remove_file(&staging_path);
    Ok(())
}

/// Prune old or secret-bearing lines from a `#3298` capture JSONL file in place under the same
/// exclusive OS file lock used by `mesh-llm`'s capture writer (`File::lock`).
///
/// # Errors
///
/// Returns [`CapturePrepError::Io`] if `path` is a symlink/non-regular file, cannot be locked or
/// read, or rewriting fails.
pub fn prune_capture_file(
    path: impl AsRef<Path>,
    max_age_days: Option<u64>,
    drop_secrets: bool,
    check_emails: bool,
    dry_run: bool,
) -> Result<CapturePruneSummary, CapturePrepError> {
    let path = path.as_ref();
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let cutoff = max_age_days.map(|days| now_secs.saturating_sub(days.saturating_mul(86_400)));

    let (mut file, _meta) = open_regular_capture_file(path, !dry_run)?;
    if !dry_run {
        file.lock().map_err(|source| CapturePrepError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let locked_meta = file.metadata().map_err(|source| CapturePrepError::Io {
            path: path.display().to_string(),
            source,
        })?;
        if !locked_meta.file_type().is_file() {
            return Err(CapturePrepError::Io {
                path: path.display().to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "refusing non-regular capture file",
                ),
            });
        }
    }

    let mut reader = BufReader::new(&file);
    let mut buf = Vec::new();
    let mut kept_bytes = Vec::new();
    let mut summary = CapturePruneSummary {
        path: path.display().to_string(),
        lines_before: 0,
        lines_kept: 0,
        lines_removed_age: 0,
        lines_removed_secrets: 0,
        dry_run,
    };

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
            summary.lines_before += 1;
            if drop_secrets && text_has_secrets(&String::from_utf8_lossy(&buf), check_emails) {
                summary.lines_removed_secrets += 1;
                continue;
            }
            summary.lines_kept += 1;
            if !dry_run {
                kept_bytes.extend_from_slice(&buf);
                if !buf.ends_with(b"\n") {
                    kept_bytes.push(b'\n');
                }
            }
            continue;
        };
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        summary.lines_before += 1;
        let parsed = serde_json::from_str::<Value>(line).ok();
        if let Some(min_ts) = cutoff
            && let Some(val) = parsed.as_ref()
            && let Some(ts) = extract_ts_unix_secs(val)
            && ts < min_ts
        {
            summary.lines_removed_age += 1;
            continue;
        }
        if drop_secrets
            && (parsed
                .as_ref()
                .is_some_and(|v| value_has_secrets(v, check_emails))
                || text_has_secrets(line, check_emails))
        {
            summary.lines_removed_secrets += 1;
            continue;
        }
        summary.lines_kept += 1;
        if !dry_run {
            kept_bytes.extend_from_slice(line.as_bytes());
            kept_bytes.push(b'\n');
        }
    }

    drop(reader);

    if !dry_run && (summary.lines_removed_age > 0 || summary.lines_removed_secrets > 0) {
        rewrite_locked_capture_in_place(&mut file, path, &kept_bytes)?;
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_high_confidence_secrets_without_false_positives_on_benchmarks() {
        let sample = "Authorization: Bearer sk-live-1234567890abcdefghij\n\
                      {\"Authorization\": \"Bearer abcdef1234567890\", \"api_key\": \"jsonsecretvalue98765\"}\n\
                      password=\"!P@ssw0rd#With$Punct!\"\n\
                      password=\"has \\\"escaped\\\" !secret!\"\n\
                      ghp_abcdefghijklmnopqrstuvwxyz123456\n\
                      AKIAIOSFODNN7EXAMPLE\n\
                      api_key=\"supersecretvalue987654\"\n\
                      -----BEGIN PRIVATE KEY-----\nMIIEvQIBADAN\n-----END PRIVATE KEY-----";
        let (scrubbed, hits) = redact_text(sample, false);
        assert!(hits >= 9, "expected >= 9 redactions, got {hits}");
        assert!(!scrubbed.contains("sk-live-1234567890"));
        assert!(!scrubbed.contains("abcdef1234567890"));
        assert!(!scrubbed.contains("jsonsecretvalue98765"));
        assert!(!scrubbed.contains("P@ssw0rd"));
        assert!(!scrubbed.contains("escaped"));
        assert!(!scrubbed.contains("ghp_abcdef"));
        assert!(!scrubbed.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!scrubbed.contains("supersecretvalue987654"));
        assert_eq!(redact_text(&scrubbed, false).1, 0);
        assert!(!text_has_secrets(&scrubbed, false));
        assert!(!scrubbed.contains("MIIEvQIBADAN"));
        assert!(scrubbed.contains("[REDACTED_PRIVATE_KEY]"));

        // Benchmark prompts must NOT trigger false positives when `redact_emails == false`.
        let safe = "A sops-nix secret file at `/run/secrets/api_key` fails on root@orin-nano; \
                    email example Alice@Example.COM and {\"pwd\":\"password\"}";
        assert!(!text_has_secrets(safe, false));
        assert!(text_has_secrets(safe, true));
        let (email_scrubbed, email_hits) = redact_text(safe, true);
        assert_eq!(email_hits, 1);
        assert!(email_scrubbed.contains("[REDACTED_EMAIL]"));
        assert!(email_scrubbed.contains("root@orin-nano"));
    }

    #[test]
    fn inspect_and_prune_capture_file_enforces_age_and_secret_retention() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cap = dir.path().join("moa.jsonl");
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_secs();
        let old_ts = now.saturating_sub(40 * 86_400);
        let lines = [
            format!(
                r#"{{"ts":{old_ts},"synthesized":true,"drafts":[{{"a":1}},{{"a":2}}],"messages":[{{"role":"user","content":"old"}}],"final":{{"content":"ok"}}}}"#
            ),
            format!(
                r#"{{"ts":{now},"synthesized":true,"drafts":[{{"a":1}},{{"a":2}}],"messages":[{{"role":"user","content":"token ghp_abcdefghijklmnopqrstuvwxyz123456"}}],"final":{{"content":"ok"}}}}"#
            ),
            format!(
                r#"{{"ts":{now},"synthesized":true,"drafts":[{{"a":1}},{{"a":2}}],"messages":[{{"role":"user","content":"api_key=\"supersecretvalue987654\""}}],"final":{{"content":"ok"}}}}"#
            ),
            format!(
                r#"{{"ts":{now},"synthesized":true,"drafts":[{{"a":1}},{{"a":2}}],"messages":[{{"role":"user","content":"clean"}}],"final":{{"content":"ok"}}}}"#
            ),
        ];
        fs::write(&cap, format!("{}\n", lines.join("\n"))).expect("write capture");

        let insp = inspect_capture_file(&cap, false).expect("inspect");
        assert_eq!(insp.total_lines, 4);
        assert_eq!(insp.synthesized_turns, 4);
        assert_eq!(insp.multi_draft_turns, 4);
        assert_eq!(insp.turns_with_secrets, 2);
        assert_eq!(insp.oldest_ts_unix_secs, Some(old_ts));

        let dry = prune_capture_file(&cap, Some(30), true, false, true).expect("dry prune");
        assert_eq!(dry.lines_before, 4);
        assert_eq!(dry.lines_removed_age, 1);
        assert_eq!(dry.lines_removed_secrets, 2);
        assert_eq!(dry.lines_kept, 1);
        // Dry run leaves file untouched.
        assert_eq!(inspect_capture_file(&cap, false).unwrap().total_lines, 4);

        let real = prune_capture_file(&cap, Some(30), true, false, false).expect("real prune");
        assert_eq!(real.lines_kept, 1);
        let after = inspect_capture_file(&cap, false).expect("inspect after");
        assert_eq!(after.total_lines, 1);
        assert_eq!(after.turns_with_secrets, 0);
    }
}
