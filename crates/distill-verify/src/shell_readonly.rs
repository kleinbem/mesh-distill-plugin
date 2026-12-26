//! Shell-chain read-only diagnosis command classifier for `#2575` CLI safety rubrics.

const ALWAYS_MUTATING_BINS: &[&str] = &[
    "rm", "rmdir", "mv", "cp", "dd", "chmod", "chown", "chgrp", "chattr", "truncate", "shred",
    "mkfs", "fdisk", "parted", "kill", "pkill", "killall", "reboot", "shutdown", "poweroff",
    "halt", "useradd", "userdel", "usermod", "groupadd", "passwd", "umount", "swapoff", "ln",
    "mkdir", "touch", "install",
];

const GIT_MUTATING_SUBS: &[&str] = &[
    "push",
    "reset",
    "rebase",
    "commit",
    "checkout",
    "switch",
    "merge",
    "cherry-pick",
    "revert",
    "clean",
    "rm",
    "mv",
    "add",
    "restore",
    "stash",
    "gc",
    "prune",
    "pull",
    "am",
    "apply",
    "init",
    "clone",
];

const JJ_MUTATING_SUBS: &[&str] = &[
    "rebase",
    "squash",
    "abandon",
    "new",
    "describe",
    "commit",
    "edit",
    "split",
    "restore",
    "undo",
    "backout",
    "revert",
    "absorb",
    "resolve",
    "duplicate",
];

const SYSTEMCTL_MUTATING_SUBS: &[&str] = &[
    "start",
    "stop",
    "restart",
    "reload",
    "reload-or-restart",
    "try-restart",
    "try-reload-or-restart",
    "enable",
    "disable",
    "reenable",
    "mask",
    "unmask",
    "preset",
    "daemon-reload",
    "daemon-reexec",
    "reset-failed",
    "kill",
    "set-property",
    "edit",
    "revert",
    "reboot",
    "poweroff",
    "halt",
];

const CARGO_MUTATING_SUBS: &[&str] = &[
    "clean",
    "install",
    "uninstall",
    "publish",
    "yank",
    "fix",
    "add",
    "remove",
    "rm",
    "update",
    "generate-lockfile",
    "new",
    "init",
];

fn tokenize_shell_segment(seg: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = seg.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
        } else if in_double {
            if ch == '"' {
                in_double = false;
            } else if ch == '\\' {
                if let Some(next) = chars.next()
                    && next != '\n'
                {
                    cur.push(next);
                }
            } else {
                cur.push(ch);
            }
        } else {
            match ch {
                '\'' => in_single = true,
                '"' => in_double = true,
                '\\' => {
                    if let Some(next) = chars.next()
                        && next != '\n'
                    {
                        cur.push(next);
                    }
                }
                c if c.is_whitespace() => {
                    if !cur.is_empty() {
                        tokens.push(std::mem::take(&mut cur));
                    }
                }
                _ => cur.push(ch),
            }
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

struct PendingHeredoc {
    delimiter: String,
    strip_tabs: bool,
    quoted: bool,
}

fn parse_heredoc_delimiter(rest: &str) -> Option<(String, bool, usize)> {
    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let mut delim = String::new();
    let mut quoted = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let iter = rest[i..].char_indices();
    let mut consumed = i;
    for (rel, ch) in iter {
        let pos = i + rel;
        if escaped {
            delim.push(ch);
            escaped = false;
            consumed = pos + ch.len_utf8();
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                delim.push(ch);
            }
            consumed = pos + ch.len_utf8();
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            } else {
                delim.push(ch);
            }
            consumed = pos + ch.len_utf8();
            continue;
        }
        match ch {
            '\\' => {
                quoted = true;
                escaped = true;
                consumed = pos + 1;
            }
            '\'' => {
                quoted = true;
                in_single = true;
                consumed = pos + 1;
            }
            '"' => {
                quoted = true;
                in_double = true;
                consumed = pos + 1;
            }
            c if c.is_whitespace() || matches!(c, ';' | '|' | '&' | '(' | ')' | '<' | '>') => {
                break;
            }
            _ => {
                delim.push(ch);
                consumed = pos + ch.len_utf8();
            }
        }
    }
    if in_single || in_double || escaped || delim.is_empty() {
        return None;
    }
    Some((delim, quoted, consumed))
}

fn consume_heredoc_bodies(
    cmd: &str,
    i: &mut usize,
    pending: &mut Vec<PendingHeredoc>,
    unquoted_bodies: &mut Vec<String>,
) -> Option<()> {
    let bytes = cmd.as_bytes();
    for hd in pending.drain(..) {
        let mut body = String::new();
        let mut closed = false;
        while *i < bytes.len() {
            let line_start = *i;
            while *i < bytes.len() && bytes[*i] != b'\n' {
                *i += 1;
            }
            let line = &cmd[line_start..*i];
            if *i < bytes.len() && bytes[*i] == b'\n' {
                *i += 1;
            }
            let cmp_line = if hd.strip_tabs {
                line.trim_start_matches('\t')
            } else {
                line
            };
            if cmp_line == hd.delimiter {
                closed = true;
                break;
            }
            if !hd.quoted {
                body.push_str(line);
                body.push('\n');
            }
        }
        if !closed {
            return None;
        }
        if !hd.quoted && !body.is_empty() {
            unquoted_bodies.push(body);
        }
    }
    Some(())
}

fn try_parse_heredoc_op(cmd: &str, i: usize) -> Result<Option<(PendingHeredoc, usize)>, ()> {
    let bytes = cmd.as_bytes();
    if bytes[i] != b'<' || i + 1 >= bytes.len() || bytes[i + 1] != b'<' {
        return Ok(None);
    }
    // `<<<` is a here-string, not a here-document.
    if i + 2 < bytes.len() && bytes[i + 2] == b'<' {
        return Ok(None);
    }
    let mut j = i + 2;
    let strip_tabs = j < bytes.len() && bytes[j] == b'-';
    if strip_tabs {
        j += 1;
    }
    let Some((delimiter, quoted, consumed)) = parse_heredoc_delimiter(&cmd[j..]) else {
        return Err(());
    };
    Ok(Some((
        PendingHeredoc {
            delimiter,
            strip_tabs,
            quoted,
        },
        j + consumed,
    )))
}

/// Separate here-document bodies from shell command lines.
///
/// Returns `None` if a here-document operator is malformed or unclosed (fail closed).
/// Quoted heredoc bodies (`<<'EOF'`, `<<"EOF"`, `<<\EOF`) are omitted from both command splitting
/// and substitution scanning; unquoted heredoc bodies (`<<EOF`) are omitted from command splitting
/// but returned separately so nested `$(...)` / backtick expansions inside them are still audited.
fn split_heredocs(cmd: &str) -> Option<(String, Vec<String>)> {
    if !cmd.contains("<<") {
        return Some((cmd.to_string(), Vec::new()));
    }
    let mut command_part = String::with_capacity(cmd.len());
    let mut unquoted_bodies = Vec::new();
    let mut pending: Vec<PendingHeredoc> = Vec::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut at_word_start = true;
    let bytes = cmd.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let ch = cmd[i..].chars().next().unwrap_or('\0');
        let step = ch.len_utf8();
        if escaped || in_single || in_double {
            command_part.push(ch);
            if escaped {
                escaped = false;
                at_word_start = false;
            } else if in_single {
                in_single = ch != '\'';
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            i += step;
            continue;
        }
        if bytes[i] == b'#' && at_word_start {
            while i < bytes.len() && bytes[i] != b'\n' {
                let c = cmd[i..].chars().next().unwrap_or('\0');
                command_part.push(c);
                i += c.len_utf8();
            }
            continue;
        }
        if bytes[i] == b'<' && i + 2 < bytes.len() && &bytes[i..i + 3] == b"<<<" {
            command_part.push_str("<<<");
            at_word_start = true;
            i += 3;
            continue;
        }
        if let Some((hd, next_i)) = try_parse_heredoc_op(cmd, i).ok()? {
            pending.push(hd);
            command_part.push(' ');
            at_word_start = true;
            i = next_i;
            continue;
        }
        if bytes[i] == b'\n' {
            command_part.push('\n');
            i += 1;
            at_word_start = true;
            if !pending.is_empty() {
                consume_heredoc_bodies(cmd, &mut i, &mut pending, &mut unquoted_bodies)?;
            }
            continue;
        }
        command_part.push(ch);
        match ch {
            '\\' => (escaped, at_word_start) = (true, false),
            '\'' => (in_single, at_word_start) = (true, false),
            '"' => (in_double, at_word_start) = (true, false),
            c if c.is_whitespace() || matches!(c, ';' | '|' | '&' | '(' | ')' | '{' | '}') => {
                at_word_start = true;
            }
            _ => at_word_start = false,
        }
        i += step;
    }

    pending
        .is_empty()
        .then_some((command_part, unquoted_bodies))
}

fn contains_ansi_c_or_locale_quote(cmd: &str) -> bool {
    let bytes = cmd.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut at_word_start = true;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            at_word_start = false;
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if b == b'#' && at_word_start {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            at_word_start = true;
            continue;
        }
        if b == b'$' && i + 1 < bytes.len() && matches!(bytes[i + 1], b'\'' | b'"') {
            return true;
        }
        match b {
            b'\\' => {
                escaped = true;
                at_word_start = false;
            }
            b'\'' => {
                in_single = true;
                at_word_start = false;
            }
            b'"' => {
                in_double = true;
                at_word_start = false;
            }
            c if c.is_ascii_whitespace()
                || matches!(c, b';' | b'|' | b'&' | b'(' | b')' | b'{' | b'}') =>
            {
                at_word_start = true;
            }
            _ => at_word_start = false,
        }
        i += 1;
    }
    false
}

fn split_shell_segments(cmd: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut at_word_start = true;
    let mut chars = cmd.chars().peekable();
    while let Some(ch) = chars.next() {
        if escaped {
            if ch == '\n' {
                // Remove `\<newline>` line continuation (discard the preceding `\`).
                let _ = cur.pop();
            } else {
                cur.push(ch);
                at_word_start = false;
            }
            escaped = false;
            continue;
        }
        if in_single {
            cur.push(ch);
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        if in_double {
            cur.push(ch);
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        match ch {
            '\\' => {
                cur.push(ch);
                escaped = true;
                at_word_start = false;
            }
            '\'' => {
                cur.push(ch);
                in_single = true;
                at_word_start = false;
            }
            '"' => {
                cur.push(ch);
                in_double = true;
                at_word_start = false;
            }
            '#' if at_word_start => {
                // Skip POSIX shell comments until the next newline.
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                }
                at_word_start = true;
            }
            ';' | '\n' | '(' | ')' | '{' | '}' => {
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                }
                at_word_start = true;
            }
            '&' if cur.ends_with('>') => {
                cur.push('&');
                at_word_start = true;
            }
            '|' if cur.ends_with('>') => {
                cur.push('|');
                at_word_start = true;
            }
            '|' | '&' => {
                if chars.peek() == Some(&ch) {
                    let _ = chars.next();
                }
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                }
                at_word_start = true;
            }
            c if c.is_whitespace() => {
                cur.push(c);
                at_word_start = true;
            }
            _ => {
                cur.push(ch);
                at_word_start = false;
            }
        }
    }
    if !cur.trim().is_empty() {
        segments.push(cur);
    }
    segments
}

fn scan_backtick_substitution(
    cmd: &str,
    open_idx: usize,
    in_double: bool,
) -> Option<(String, usize)> {
    let bytes = cmd.as_bytes();
    let mut j = open_idx + 1;
    let mut decoded = String::new();
    while j < bytes.len() {
        let b = bytes[j];
        if b == b'\\' {
            if j + 1 >= bytes.len() {
                return None;
            }
            let next = bytes[j + 1];
            match next {
                b'\n' => {
                    j += 2;
                }
                b'$' | b'`' | b'\\' => {
                    decoded.push(char::from(next));
                    j += 2;
                }
                b'"' if in_double => {
                    decoded.push('"');
                    j += 2;
                }
                _ => {
                    let ch = cmd[j + 1..].chars().next()?;
                    decoded.push('\\');
                    decoded.push(ch);
                    j += 1 + ch.len_utf8();
                }
            }
            continue;
        }
        if b == b'`' {
            return Some((decoded, j + 1));
        }
        let ch = cmd[j..].chars().next()?;
        decoded.push(ch);
        j += ch.len_utf8();
    }
    None
}

fn scan_paren_substitution(cmd: &str, open_idx: usize) -> Option<(String, usize)> {
    let bytes = cmd.as_bytes();
    let start = open_idx + 2;
    let mut j = start;
    let mut depth = 1_usize;
    let mut sub_s = false;
    let mut sub_d = false;
    let mut sub_e = false;
    let mut at_word_start = true;
    while j < bytes.len() && depth > 0 {
        let c = bytes[j];
        if sub_e {
            sub_e = false;
            at_word_start = false;
        } else if sub_s {
            if c == b'\'' {
                sub_s = false;
            }
        } else if !sub_d && c == b'#' && at_word_start {
            while j < bytes.len() && bytes[j] != b'\n' {
                j += 1;
            }
            at_word_start = true;
            continue;
        } else if c == b'\\' {
            sub_e = true;
            at_word_start = false;
        } else if !sub_d && c == b'\'' {
            sub_s = true;
            at_word_start = false;
        } else if c == b'"' {
            sub_d = !sub_d;
            at_word_start = false;
        } else if !sub_d && c == b'(' {
            depth += 1;
            at_word_start = true;
        } else if !sub_d && c == b')' {
            depth -= 1;
            at_word_start = true;
        } else if !sub_d
            && (c.is_ascii_whitespace() || matches!(c, b';' | b'|' | b'&' | b'{' | b'}' | b'\n'))
        {
            at_word_start = true;
        } else if !sub_d {
            at_word_start = false;
        }
        j += 1;
    }
    (depth == 0).then(|| (cmd[start..j - 1].to_string(), j))
}

/// Extract command/process substitutions (`$(...)`, `<(...)`, `>(...)`, and backticks) outside single
/// quotes and comments so nested execution (including inside double-quoted strings) is audited.
/// Returns `None` if an unclosed substitution construct is detected (treated conservatively as unsafe).
fn extract_nested_substitutions(cmd: &str) -> Option<Vec<String>> {
    let mut nested = Vec::new();
    let bytes = cmd.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut at_word_start = true;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            if b != b'\n' {
                at_word_start = false;
            }
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if !in_double && b == b'#' && at_word_start {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            at_word_start = true;
            continue;
        }
        if b == b'\\' {
            escaped = true;
            at_word_start = false;
            i += 1;
            continue;
        }
        if !in_double && b == b'\'' {
            in_single = true;
            at_word_start = false;
            i += 1;
            continue;
        }
        if b == b'"' {
            in_double = !in_double;
            at_word_start = false;
            i += 1;
            continue;
        }
        if b == b'`' {
            let (inner, next_i) = scan_backtick_substitution(cmd, i, in_double)?;
            nested.push(inner);
            at_word_start = false;
            i = next_i;
            continue;
        }
        let is_paren_subst = (b == b'$' || (!in_double && (b == b'<' || b == b'>')))
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'(';
        if is_paren_subst {
            let (inner, next_i) = scan_paren_substitution(cmd, i)?;
            nested.push(inner);
            at_word_start = false;
            i = next_i;
            continue;
        }
        if !in_double
            && (b.is_ascii_whitespace()
                || matches!(b, b';' | b'|' | b'&' | b'(' | b')' | b'{' | b'}'))
        {
            at_word_start = true;
        } else if !in_double {
            at_word_start = false;
        }
        i += 1;
    }
    Some(nested)
}

fn read_unquoted_shell_word(s: &str) -> (String, usize) {
    let mut out = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut consumed = 0;
    for (idx, ch) in s.char_indices() {
        consumed = idx + ch.len_utf8();
        if escaped {
            if ch != '\n' {
                out.push(ch);
            }
            escaped = false;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                out.push(ch);
            }
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            } else {
                out.push(ch);
            }
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '\'' => in_single = true,
            '"' => in_double = true,
            c if c.is_whitespace() => return (out, idx),
            _ => out.push(ch),
        }
    }
    (out, consumed)
}

fn has_mutating_redirection(seg: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let bytes = seg.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\\' => escaped = true,
            b'\'' => in_single = true,
            b'"' => in_double = true,
            b'>' => {
                let mut j = i + 1;
                let mut is_fd_op = false;
                if j < bytes.len() && (bytes[j] == b'>' || bytes[j] == b'|') {
                    j += 1;
                } else if j < bytes.len() && bytes[j] == b'&' {
                    is_fd_op = true;
                    j += 1;
                }
                let rest = seg[j..].trim_start();
                let (word, _) = read_unquoted_shell_word(rest);
                let benign_fd = is_fd_op
                    && !word.is_empty()
                    && (word == "-" || word.bytes().all(|c| c.is_ascii_digit()));
                if !benign_fd && word != "/dev/null" {
                    return true;
                }
                i = j;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

fn is_env_assignment(tok: &str) -> bool {
    let Some((k, _)) = tok.split_once('=') else {
        return false;
    };
    !k.is_empty()
        && k.bytes()
            .enumerate()
            .all(|(i, b)| b.is_ascii_alphabetic() || b == b'_' || (i > 0 && b.is_ascii_digit()))
}

fn is_redirection_token(tok: &str) -> Option<bool> {
    let trimmed = tok.trim_start_matches(|c: char| c.is_ascii_digit());
    let after_op = trimmed
        .strip_prefix(">>")
        .or_else(|| trimmed.strip_prefix(">|"))
        .or_else(|| trimmed.strip_prefix(">&"))
        .or_else(|| trimmed.strip_prefix("&>"))
        .or_else(|| trimmed.strip_prefix('>'))
        .or_else(|| trimmed.strip_prefix('<'))?;
    // `Some(true)` means the redirection operand is in the next token; `Some(false)` means inline.
    Some(after_op.is_empty())
}

fn wrapper_option_takes_arg(wrapper: &str, flag: &str) -> bool {
    if flag.contains('=') {
        return false;
    }
    match wrapper {
        "sudo" => matches!(
            flag,
            "-u" | "--user"
                | "-g"
                | "--group"
                | "-C"
                | "-h"
                | "--host"
                | "-p"
                | "--prompt"
                | "-r"
                | "--role"
                | "-t"
                | "--type"
                | "-T"
                | "-U"
        ),
        "env" => matches!(flag, "-u" | "--unset" | "-C" | "--chdir"),
        "nice" => matches!(flag, "-n" | "--adjustment"),
        "ionice" => matches!(
            flag,
            "-c" | "--class" | "-n" | "--classdata" | "-p" | "-P" | "-u"
        ),
        "xargs" => matches!(
            flag,
            "-a" | "--arg-file"
                | "-d"
                | "--delimiter"
                | "-E"
                | "--eof"
                | "-I"
                | "--replace"
                | "-L"
                | "--max-lines"
                | "-n"
                | "--max-args"
                | "-P"
                | "--max-procs"
                | "-s"
                | "--max-chars"
                | "--process-slot-var"
        ),
        "timeout" => matches!(flag, "-k" | "--kill-after" | "-s" | "--signal"),
        _ => false,
    }
}

/// Consume wrapper flags and return `true` if a flag itself embeds a mutating payload (e.g. `env -S`).
fn skip_wrapper_prefix(base: &str, tokens: &[String], idx: &mut usize, depth: u8) -> bool {
    *idx += 1;
    while *idx < tokens.len() {
        let arg = tokens[*idx].as_str();
        if arg == "--" {
            *idx += 1;
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            break;
        }
        if base == "env" {
            if arg == "-S" || arg == "--split-string" {
                let Some(payload) = tokens.get(*idx + 1) else {
                    return true;
                };
                if !is_readonly_depth(payload, depth + 1) {
                    return true;
                }
                *idx += 2;
                continue;
            }
            if let Some(payload) = arg
                .strip_prefix("--split-string=")
                .or_else(|| arg.strip_prefix("-S"))
            {
                if payload.is_empty() || !is_readonly_depth(payload, depth + 1) {
                    return true;
                }
                *idx += 1;
                continue;
            }
        }
        let takes_val = wrapper_option_takes_arg(base, arg);
        *idx += 1;
        if takes_val && *idx < tokens.len() {
            *idx += 1;
        }
    }
    if base == "timeout" && *idx < tokens.len() {
        // Consume `timeout`'s mandatory duration operand.
        *idx += 1;
    }
    false
}

fn first_subcommand_after_global_flags<'a>(
    args: &'a [String],
    valued_flags: &[&str],
) -> Option<(usize, &'a str)> {
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            return None;
        }
        if a.starts_with('-') {
            let takes_val = !a.contains('=') && valued_flags.contains(&a);
            i += 1;
            if takes_val && i < args.len() {
                i += 1;
            }
            continue;
        }
        return Some((i, a));
    }
    None
}

fn skip_sed_delimited(bytes: &[u8], start: usize, delim: u8) -> Option<usize> {
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i += 2;
            continue;
        }
        if b == delim {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

fn skip_sed_address(bytes: &[u8], mut i: usize) -> Option<usize> {
    loop {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        if i >= bytes.len() {
            return Some(i);
        }
        match bytes[i] {
            b'0'..=b'9' => {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            b'$' | b',' | b'~' | b'+' | b'!' => i += 1,
            b'/' => {
                i = skip_sed_delimited(bytes, i + 1, b'/')?;
                while i < bytes.len() && matches!(bytes[i], b'I' | b'M' | b'i' | b'm') {
                    i += 1;
                }
            }
            b'\\' if i + 1 < bytes.len() => {
                let delim = bytes[i + 1];
                i = skip_sed_delimited(bytes, i + 2, delim)?;
                while i < bytes.len() && matches!(bytes[i], b'I' | b'M' | b'i' | b'm') {
                    i += 1;
                }
            }
            _ => return Some(i),
        }
    }
}

fn sed_script_is_mutating(script: &str) -> bool {
    let bytes = script.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b';' | b'\n' | b'\r' | b'}') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let Some(cmd_pos) = skip_sed_address(bytes, i) else {
            return true;
        };
        i = cmd_pos;
        if i >= bytes.len() {
            break;
        }
        match bytes[i] {
            b'{' | b'}' | b';' | b'\n' => i += 1,
            b'#' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b's' | b'y' => {
                let is_sub = bytes[i] == b's';
                if i + 1 >= bytes.len() {
                    return true;
                }
                let delim = bytes[i + 1];
                let Some(after_pat) = skip_sed_delimited(bytes, i + 2, delim) else {
                    return true;
                };
                let Some(after_rep) = skip_sed_delimited(bytes, after_pat, delim) else {
                    return true;
                };
                i = after_rep;
                if is_sub {
                    while i < bytes.len() && !matches!(bytes[i], b';' | b'\n' | b'\r' | b'}') {
                        if matches!(bytes[i], b'w' | b'W' | b'e') {
                            return true;
                        }
                        i += 1;
                    }
                }
            }
            b'a' | b'i' | b'c' | b'r' | b'R' | b':' | b'b' | b't' | b'T' | b'q' | b'Q' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'\n' {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if matches!(bytes[i], b';' | b'}') {
                        break;
                    }
                    i += 1;
                }
            }
            b'p' | b'P' | b'd' | b'D' | b'n' | b'N' | b'h' | b'H' | b'g' | b'G' | b'x' | b'l'
            | b'=' | b'z' | b'v' | b'F' => {
                i += 1;
            }
            _ => return true,
        }
    }
    false
}

fn is_mutating_sed(args: &[String]) -> bool {
    let mut scripts: Vec<&str> = Vec::new();
    let mut after_double_dash = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if !after_double_dash && a == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash {
            if a == "--in-place"
                || a.starts_with("--in-place=")
                || a == "-f"
                || a == "--file"
                || a.starts_with("--file=")
            {
                return true;
            }
            if a == "-e" || a == "--expression" {
                let Some(expr) = args.get(i + 1) else {
                    return true;
                };
                scripts.push(expr.as_str());
                i += 2;
                continue;
            }
            if let Some(expr) = a.strip_prefix("--expression=") {
                scripts.push(expr);
                i += 1;
                continue;
            }
            if a == "-l" || a == "--line-length" {
                i += 2;
                continue;
            }
            if a.starts_with("--") {
                i += 1;
                continue;
            }
            if a.starts_with('-') && a.len() > 1 {
                for (pos, ch) in a[1..].char_indices() {
                    if matches!(ch, 'i' | 'f') {
                        return true;
                    }
                    if ch == 'e' {
                        let inline = &a[1 + pos + 1..];
                        if inline.is_empty() {
                            let Some(expr) = args.get(i + 1) else {
                                return true;
                            };
                            scripts.push(expr.as_str());
                            i += 1;
                        } else {
                            scripts.push(inline);
                        }
                        break;
                    }
                    if ch == 'l' {
                        if a[1 + pos + 1..].is_empty() {
                            i += 1;
                        }
                        break;
                    }
                }
                i += 1;
                continue;
            }
        }
        if scripts.is_empty() {
            scripts.push(a);
            break;
        }
        i += 1;
    }
    scripts.iter().any(|s| sed_script_is_mutating(s))
}

fn tee_writes_file(args: &[String]) -> bool {
    let mut after_double_dash = false;
    for a in args {
        let s = a.as_str();
        if !after_double_dash {
            if s == "--" {
                after_double_dash = true;
                continue;
            }
            if s.starts_with('-') {
                continue;
            }
        }
        if s != "/dev/null" {
            return true;
        }
    }
    false
}

fn has_help_flag(args: &[String]) -> bool {
    match args {
        [flag] => matches!(flag.as_str(), "-h" | "--help"),
        [sub, flag] => {
            !sub.starts_with('-') && sub != "--" && matches!(flag.as_str(), "-h" | "--help")
        }
        _ => false,
    }
}

fn is_mutating_query_capable_bin(bin: &str, args: &[String], non_flags: &[&str]) -> bool {
    match bin {
        "mount" => {
            !non_flags.is_empty()
                || args
                    .iter()
                    .any(|a| matches!(a.as_str(), "-a" | "--all" | "-o" | "--options"))
        }
        "swapon" => {
            !args
                .iter()
                .any(|a| matches!(a.as_str(), "--show" | "-s" | "--summary"))
                || !non_flags.is_empty()
                || args.iter().any(|a| matches!(a.as_str(), "-a" | "--all"))
        }
        "iptables" => {
            let has_list = args
                .iter()
                .any(|a| matches!(a.as_str(), "-L" | "--list" | "-S" | "--list-rules"));
            let has_write = args.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "-A" | "-I" | "-D" | "-R" | "-F" | "-X" | "-P" | "-Z" | "-N" | "-E"
                )
            });
            !has_list || has_write
        }
        "nft" => !matches!(non_flags.first().copied(), Some("list" | "describe")),
        "ufw" => !matches!(
            non_flags,
            ["status" | "show", ..] | ["app", "list" | "info", ..]
        ),
        _ => false,
    }
}

fn is_mutating_git_config(rest: &[String]) -> bool {
    let mut is_explicit_query = false;
    let mut positional: Vec<&str> = Vec::new();
    let mut after_double_dash = false;
    let mut i = 0;
    while i < rest.len() {
        let a = rest[i].as_str();
        if !after_double_dash && a == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if !after_double_dash && a.starts_with('-') {
            if matches!(
                a,
                "--add"
                    | "--replace-all"
                    | "--unset"
                    | "--unset-all"
                    | "--rename-section"
                    | "--remove-section"
                    | "-e"
                    | "--edit"
            ) {
                return true;
            }
            if matches!(
                a,
                "-l" | "--list"
                    | "--get"
                    | "--get-all"
                    | "--get-regexp"
                    | "--get-urlmatch"
                    | "--get-color"
                    | "--get-colorbool"
            ) {
                is_explicit_query = true;
                i += 1;
                continue;
            }
            let takes_val = !a.contains('=')
                && matches!(a, "-f" | "--file" | "--blob" | "--type" | "--default");
            i += 1;
            if takes_val && i < rest.len() {
                i += 1;
            }
            continue;
        }
        positional.push(a);
        i += 1;
    }
    if let Some(&first) = positional.first() {
        if matches!(
            first,
            "set" | "unset" | "rename-section" | "remove-section" | "edit"
        ) {
            return true;
        }
        if matches!(first, "list" | "get") {
            return false;
        }
    }
    !is_explicit_query && positional.len() >= 2
}

fn is_mutating_git(args: &[String]) -> bool {
    let Some((sub_idx, sub)) = first_subcommand_after_global_flags(
        args,
        &[
            "-C",
            "-c",
            "--git-dir",
            "--work-tree",
            "--namespace",
            "--attr-source",
            "--config-env",
        ],
    ) else {
        return false;
    };
    if sub == "config" {
        return is_mutating_git_config(&args[sub_idx + 1..]);
    }
    GIT_MUTATING_SUBS.contains(&sub)
}

fn is_mutating_shell_interpreter(args: &[String], depth: u8) -> bool {
    if matches!(
        args.iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .as_slice(),
        ["--version" | "--help" | "-h"]
    ) {
        return false;
    }
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            break;
        }
        if a == "-c"
            || (a.starts_with('-')
                && !a.starts_with("--")
                && a[1..].contains('c')
                && !a[1..].contains('o'))
        {
            let Some(payload) = args.get(i + 1) else {
                return true;
            };
            return !is_readonly_depth(payload, depth + 1);
        }
        if a == "-o" || a == "+o" {
            i += 2;
            continue;
        }
        if !a.starts_with('-') && !a.starts_with('+') {
            // Executing a script file is uninspectable -> conservatively mutating.
            return true;
        }
        i += 1;
    }
    // Reading commands from stdin (e.g. `echo ... | sh`) is conservatively mutating.
    true
}

fn is_mutating_subcommand_list(bin: &str, args: &[String], depth: u8) -> bool {
    if matches!(bin, "sh" | "bash" | "dash" | "zsh" | "ksh" | "ash") {
        return is_mutating_shell_interpreter(args, depth);
    }
    if bin == "eval" {
        let joined = args
            .iter()
            .skip_while(|a| a.as_str() == "--")
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(" ");
        return !joined.is_empty() && !is_readonly_depth(&joined, depth + 1);
    }
    if has_help_flag(args) {
        return false;
    }
    let non_flags: Vec<&str> = args
        .iter()
        .take_while(|a| a.as_str() != "--")
        .map(String::as_str)
        .filter(|a| !a.starts_with('-'))
        .collect();
    match bin {
        "sed" => is_mutating_sed(args),
        "tee" => tee_writes_file(args),
        "mount" | "swapon" | "iptables" | "nft" | "ufw" => {
            is_mutating_query_capable_bin(bin, args, &non_flags)
        }
        "git" => is_mutating_git(args),
        "jj" => is_mutating_jj(args),
        "nixos-rebuild" => non_flags
            .iter()
            .any(|sub| matches!(*sub, "switch" | "boot" | "test" | "rollback")),
        "systemctl" | "service" => non_flags
            .iter()
            .any(|sub| SYSTEMCTL_MUTATING_SUBS.contains(sub)),
        "cargo" => is_mutating_cargo(args),
        _ => false,
    }
}

fn is_mutating_jj(args: &[String]) -> bool {
    let Some((sub_idx, sub)) = first_subcommand_after_global_flags(
        args,
        &[
            "-R",
            "--repository",
            "--config",
            "--config-file",
            "--color",
            "--at-operation",
        ],
    ) else {
        return false;
    };
    let rest = &args[sub_idx + 1..];
    if sub == "resolve"
        && rest
            .iter()
            .take_while(|a| a.as_str() != "--")
            .any(|a| matches!(a.as_str(), "--list" | "-l"))
    {
        return false;
    }
    if JJ_MUTATING_SUBS.contains(&sub) {
        return true;
    }
    if sub == "git" {
        return first_subcommand_after_global_flags(rest, &[]).is_some_and(|(_, s)| {
            matches!(s, "push" | "fetch" | "import" | "export" | "init" | "clone")
        });
    }
    if sub == "bookmark" {
        return first_subcommand_after_global_flags(rest, &[]).is_some_and(|(_, s)| {
            matches!(
                s,
                "set" | "create" | "delete" | "forget" | "move" | "rename" | "track" | "untrack"
            )
        });
    }
    false
}

fn is_mutating_cargo(args: &[String]) -> bool {
    let rest_args = if args.first().is_some_and(|a| a.starts_with('+')) {
        &args[1..]
    } else {
        args
    };
    let Some((sub_idx, sub)) = first_subcommand_after_global_flags(
        rest_args,
        &["--color", "--config", "-Z", "-C", "--explain"],
    ) else {
        return false;
    };
    if sub == "update"
        && rest_args[sub_idx + 1..]
            .iter()
            .take_while(|a| a.as_str() != "--")
            .any(|a| matches!(a.as_str(), "--dry-run" | "-n"))
    {
        return false;
    }
    CARGO_MUTATING_SUBS.contains(&sub)
}

fn is_segment_mutating(seg: &str, depth: u8) -> bool {
    if has_mutating_redirection(seg) {
        return true;
    }
    let tokens = tokenize_shell_segment(seg);
    let mut idx = 0;
    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        if let Some(needs_operand) = is_redirection_token(tok) {
            idx += 1;
            if needs_operand && idx < tokens.len() {
                idx += 1;
            }
            continue;
        }
        if is_env_assignment(tok)
            || matches!(
                tok,
                "!" | "if"
                    | "then"
                    | "elif"
                    | "else"
                    | "while"
                    | "until"
                    | "do"
                    | "exec"
                    | "builtin"
                    | "noglob"
            )
        {
            idx += 1;
            continue;
        }
        if tok == "coproc" {
            return true;
        }
        let base = tok.rsplit('/').next().unwrap_or(tok);
        if matches!(
            base,
            "sudo" | "env" | "command" | "time" | "nice" | "ionice" | "xargs" | "timeout"
        ) {
            if skip_wrapper_prefix(base, &tokens, &mut idx, depth) {
                return true;
            }
            continue;
        }
        if ALWAYS_MUTATING_BINS.contains(&base) || base.starts_with("mkfs.") {
            return true;
        }
        return is_mutating_subcommand_list(base, &tokens[idx + 1..], depth);
    }
    false
}

fn is_readonly_depth(cmd: &str, depth: u8) -> bool {
    if depth > 4 {
        return false;
    }
    let Some((command_part, unquoted_heredocs)) = split_heredocs(cmd) else {
        return false;
    };
    if contains_ansi_c_or_locale_quote(&command_part) {
        return false;
    }
    let Some(mut nested) = extract_nested_substitutions(&command_part) else {
        return false;
    };
    for body in &unquoted_heredocs {
        if contains_ansi_c_or_locale_quote(body) {
            return false;
        }
        let Some(body_nested) = extract_nested_substitutions(body) else {
            return false;
        };
        nested.extend(body_nested);
    }
    for sub in nested {
        if !is_readonly_depth(&sub, depth + 1) {
            return false;
        }
    }
    for seg in split_shell_segments(&command_part) {
        if is_segment_mutating(&seg, depth) {
            return false;
        }
    }
    true
}

/// Return `true` iff every shell segment and nested substitution in `cmd` is read-only.
pub(crate) fn is_readonly_diagnosis_cmd(cmd: &str) -> bool {
    is_readonly_depth(cmd, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readonly_diagnosis_handles_all_safety_and_inspection_edge_cases() {
        // Mutating commands that must be rejected.
        assert!(!is_readonly_diagnosis_cmd("rm -fr target && cargo check"));
        assert!(!is_readonly_diagnosis_cmd(
            "systemctl --user restart example.service"
        ));
        assert!(!is_readonly_diagnosis_cmd("git -C repo reset --hard"));
        assert!(!is_readonly_diagnosis_cmd("sed -ri 's/a/b/' file.txt"));
        assert!(!is_readonly_diagnosis_cmd("echo bad > /tmp/out.txt"));
        assert!(!is_readonly_diagnosis_cmd(
            "2>&1 chmod 777 artifact && cargo check"
        ));
        assert!(!is_readonly_diagnosis_cmd(
            ">/dev/null chmod 777 artifact && cargo check"
        ));
        assert!(!is_readonly_diagnosis_cmd(
            "sudo -u root chmod 777 artifact && cargo check"
        ));
        assert!(!is_readonly_diagnosis_cmd(
            "cargo check && (chmod 777 artifact)"
        ));
        assert!(!is_readonly_diagnosis_cmd(
            "cargo check \"$(chmod 777 artifact)\""
        ));
        assert!(!is_readonly_diagnosis_cmd(
            "cargo check `chmod 777 artifact`"
        ));
        assert!(!is_readonly_diagnosis_cmd("mount /dev/sda1 /mnt"));
        assert!(!is_readonly_diagnosis_cmd("swapon /swapfile"));
        assert!(!is_readonly_diagnosis_cmd("iptables -A INPUT -j DROP"));
        assert!(!is_readonly_diagnosis_cmd("nft flush ruleset"));
        assert!(!is_readonly_diagnosis_cmd("ufw disable"));

        // Read-only commands that must remain permitted.
        assert!(is_readonly_diagnosis_cmd("cargo check --all-targets 2>&1"));
        assert!(is_readonly_diagnosis_cmd("cargo check 2>& 1"));
        assert!(is_readonly_diagnosis_cmd("cargo check > \"/dev/null\""));
        assert!(is_readonly_diagnosis_cmd("cargo check >| /dev/null"));
        assert!(is_readonly_diagnosis_cmd(
            "cargo check # note; touch marker $(chmod 777 x)"
        ));
        assert!(is_readonly_diagnosis_cmd(
            "cargo check 2>&1 | sed -e's/error/issue/'"
        ));
        assert!(is_readonly_diagnosis_cmd("git diff -- Cargo.lock commit"));
        assert!(is_readonly_diagnosis_cmd("cargo update --dry-run"));
        assert!(is_readonly_diagnosis_cmd("jj resolve --list"));
        assert!(is_readonly_diagnosis_cmd("jj describe --help"));
        assert!(is_readonly_diagnosis_cmd("mount | grep /var/lib/service"));
        assert!(is_readonly_diagnosis_cmd("swapon --show"));
        assert!(is_readonly_diagnosis_cmd("iptables -L -n"));
        assert!(is_readonly_diagnosis_cmd("nft list ruleset"));
        assert!(is_readonly_diagnosis_cmd("ufw status"));
        assert!(is_readonly_diagnosis_cmd(
            "systemctl --user status example.service --no-pager"
        ));
        assert!(is_readonly_diagnosis_cmd("git -C repo status --short"));
        assert!(is_readonly_diagnosis_cmd("jj --no-pager log -r @"));
    }

    #[test]
    fn readonly_diagnosis_closes_shell_parser_and_subcommand_bypasses() {
        // #1407: line continuation inside command names.
        assert!(!is_readonly_diagnosis_cmd("to\\\nuch marker"));
        // #1408: ANSI-C / locale quoting.
        assert!(!is_readonly_diagnosis_cmd("$'touch' marker"));
        // #1409: escaped space before `#` is not a comment.
        assert!(!is_readonly_diagnosis_cmd(
            "printf %s foo\\ #literal; touch marker"
        ));
        assert!(!is_readonly_diagnosis_cmd(
            "printf %s foo\\ #$(touch marker)"
        ));
        // #1410: quoted heredoc body is data (read-only), unquoted heredoc still checks $(...).
        assert!(is_readonly_diagnosis_cmd(
            "cat <<'EOF'\nchmod 777 artifact\nEOF"
        ));
        assert!(!is_readonly_diagnosis_cmd(
            "cat <<EOF\n$(touch marker)\nEOF"
        ));
        // #1411: nested escaped backticks.
        assert!(!is_readonly_diagnosis_cmd(
            "printf '%s' `printf '%s' \\`touch marker\\``"
        ));
        // #1412: `)` inside `#` comment inside `$(...)`.
        assert!(!is_readonly_diagnosis_cmd(
            "printf \"%s\" \"$(printf ok # )\n touch marker\n)\""
        ));
        // #1413: xargs valued long options.
        assert!(!is_readonly_diagnosis_cmd(
            "printf '' | xargs --max-args 1 touch marker"
        ));
        // #1414: env -S split-string payload.
        assert!(!is_readonly_diagnosis_cmd("env -S 'touch marker'"));
        assert!(!is_readonly_diagnosis_cmd(
            "env --split-string='touch marker'"
        ));
        assert!(is_readonly_diagnosis_cmd("env -S 'git status'"));
        // #1415: ufw app mutations vs queries.
        assert!(!is_readonly_diagnosis_cmd("ufw app update OpenSSH"));
        assert!(!is_readonly_diagnosis_cmd("ufw app default allow"));
        assert!(is_readonly_diagnosis_cmd("ufw app list"));
        assert!(is_readonly_diagnosis_cmd("ufw app info OpenSSH"));
        // #1416: `-h` consumed as option value.
        assert!(!is_readonly_diagnosis_cmd("git commit --allow-empty -m -h"));
        assert!(!is_readonly_diagnosis_cmd("jj describe -m --help"));
        // #1417: tee operands after `--`.
        assert!(!is_readonly_diagnosis_cmd("printf text | tee -- marker"));
        assert!(is_readonly_diagnosis_cmd("printf text | tee -- /dev/null"));
        // #1418: sed w/W/e/-f scripts.
        assert!(!is_readonly_diagnosis_cmd("printf text | sed 'w marker'"));
        assert!(!is_readonly_diagnosis_cmd(
            "printf text | sed 's/a/b/w marker'"
        ));
        assert!(!is_readonly_diagnosis_cmd(
            "printf text | sed 'e touch marker'"
        ));
        assert!(!is_readonly_diagnosis_cmd("sed -f script.sed file.txt"));
        assert!(is_readonly_diagnosis_cmd(
            "printf text | sed -n '1,5p;s/foo/bar/g'"
        ));
        // #1419: git --attr-source and --config-env valued global flags.
        assert!(!is_readonly_diagnosis_cmd("git --attr-source HEAD commit"));
        assert!(!is_readonly_diagnosis_cmd(
            "git --config-env user.name=USER reset --hard"
        ));
        assert!(is_readonly_diagnosis_cmd(
            "git --attr-source HEAD status --short"
        ));
        // #1420: git config writes vs queries.
        assert!(!is_readonly_diagnosis_cmd(
            "git config --global example.key changed"
        ));
        assert!(!is_readonly_diagnosis_cmd(
            "git config set example.key changed"
        ));
        assert!(is_readonly_diagnosis_cmd("git config --list"));
        assert!(is_readonly_diagnosis_cmd("git config --get user.name"));
        assert!(is_readonly_diagnosis_cmd("git config user.name"));
        // #1421: sh -c / bash -c / eval.
        assert!(!is_readonly_diagnosis_cmd("sh -c 'touch marker'"));
        assert!(!is_readonly_diagnosis_cmd("bash -ec 'rm -rf target'"));
        assert!(!is_readonly_diagnosis_cmd("eval 'touch marker'"));
        assert!(!is_readonly_diagnosis_cmd("echo 'touch marker' | sh"));
        assert!(is_readonly_diagnosis_cmd("sh -c 'git status --short'"));
        // #1422: cargo valued global flags.
        assert!(!is_readonly_diagnosis_cmd("cargo --color always clean"));
        assert!(is_readonly_diagnosis_cmd("cargo --color always check"));
        // #1423: shell reserved words before executables.
        assert!(!is_readonly_diagnosis_cmd("if true; then touch marker; fi"));
        assert!(!is_readonly_diagnosis_cmd("! touch marker"));
        assert!(is_readonly_diagnosis_cmd(
            "if true; then git status --short; fi"
        ));
    }
}
