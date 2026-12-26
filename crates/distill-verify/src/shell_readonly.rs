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
                if let Some(next) = chars.next() {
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
                    if let Some(next) = chars.next() {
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

fn split_shell_segments(cmd: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut chars = cmd.chars().peekable();
    while let Some(ch) = chars.next() {
        if escaped {
            cur.push(ch);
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
            }
            '\'' => {
                cur.push(ch);
                in_single = true;
            }
            '"' => {
                cur.push(ch);
                in_double = true;
            }
            '#' if cur.is_empty() || cur.chars().last().is_some_and(char::is_whitespace) => {
                // Skip POSIX shell comments until the next newline.
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                }
            }
            ';' | '\n' | '(' | ')' | '{' | '}' => {
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                }
            }
            '&' if cur.ends_with('>') => cur.push('&'),
            '|' if cur.ends_with('>') => cur.push('|'),
            '|' | '&' => {
                if chars.peek() == Some(&ch) {
                    let _ = chars.next();
                }
                if !cur.trim().is_empty() {
                    segments.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        segments.push(cur);
    }
    segments
}

fn scan_backtick_substitution(cmd: &str, open_idx: usize) -> Option<(String, usize)> {
    let bytes = cmd.as_bytes();
    let start = open_idx + 1;
    let mut j = start;
    let mut esc = false;
    while j < bytes.len() {
        if esc {
            esc = false;
        } else if bytes[j] == b'\\' {
            esc = true;
        } else if bytes[j] == b'`' {
            return Some((cmd[start..j].to_string(), j + 1));
        }
        j += 1;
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
    while j < bytes.len() && depth > 0 {
        let c = bytes[j];
        if sub_e {
            sub_e = false;
        } else if sub_s {
            if c == b'\'' {
                sub_s = false;
            }
        } else if c == b'\\' {
            sub_e = true;
        } else if !sub_d && c == b'\'' {
            sub_s = true;
        } else if c == b'"' {
            sub_d = !sub_d;
        } else if !sub_d && c == b'(' {
            depth += 1;
        } else if !sub_d && c == b')' {
            depth -= 1;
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
        if !in_double && b == b'#' && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'\\' {
            escaped = true;
            i += 1;
            continue;
        }
        if !in_double && b == b'\'' {
            in_single = true;
            i += 1;
            continue;
        }
        if b == b'"' {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if b == b'`' {
            let (inner, next_i) = scan_backtick_substitution(cmd, i)?;
            nested.push(inner);
            i = next_i;
            continue;
        }
        let is_paren_subst = (b == b'$' || (!in_double && (b == b'<' || b == b'>')))
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'(';
        if is_paren_subst {
            let (inner, next_i) = scan_paren_substitution(cmd, i)?;
            nested.push(inner);
            i = next_i;
            continue;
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
            out.push(ch);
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
        "env" => matches!(flag, "-u" | "--unset" | "-C" | "--chdir" | "-S"),
        "nice" => matches!(flag, "-n" | "--adjustment"),
        "ionice" => matches!(
            flag,
            "-c" | "--class" | "-n" | "--classdata" | "-p" | "-P" | "-u"
        ),
        "xargs" => matches!(flag, "-a" | "-d" | "-E" | "-I" | "-L" | "-n" | "-P" | "-s"),
        "timeout" => matches!(flag, "-k" | "--kill-after" | "-s" | "--signal"),
        _ => false,
    }
}

fn skip_wrapper_prefix(base: &str, tokens: &[String], idx: &mut usize) {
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

fn sed_has_in_place_flag(args: &[String]) -> bool {
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            break;
        }
        if a == "--in-place" || a.starts_with("--in-place=") {
            return true;
        }
        if a == "-e" || a == "-f" || a == "-l" {
            i += 2;
            continue;
        }
        if a.starts_with('-') && !a.starts_with("--") {
            for ch in a[1..].chars() {
                if ch == 'i' {
                    return true;
                }
                // `-e`, `-f`, `-l` consume the remainder of the short-option cluster as their argument.
                if matches!(ch, 'e' | 'f' | 'l') {
                    break;
                }
            }
        }
        i += 1;
    }
    false
}

fn has_help_flag(args: &[String]) -> bool {
    args.iter()
        .take_while(|a| a.as_str() != "--")
        .any(|a| matches!(a.as_str(), "-h" | "--help"))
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
        "ufw" => !matches!(non_flags.first().copied(), Some("status" | "show" | "app")),
        _ => false,
    }
}

fn is_mutating_subcommand_list(bin: &str, args: &[String]) -> bool {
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
        "sed" => sed_has_in_place_flag(args),
        "tee" => non_flags.iter().any(|p| *p != "/dev/null"),
        "mount" | "swapon" | "iptables" | "nft" | "ufw" => {
            is_mutating_query_capable_bin(bin, args, &non_flags)
        }
        "git" => first_subcommand_after_global_flags(
            args,
            &["-C", "-c", "--git-dir", "--work-tree", "--namespace"],
        )
        .is_some_and(|(_, sub)| GIT_MUTATING_SUBS.contains(&sub)),
        "jj" => is_mutating_jj(args),
        "nixos-rebuild" => non_flags
            .iter()
            .any(|sub| matches!(*sub, "switch" | "boot" | "test" | "rollback")),
        "systemctl" | "service" => non_flags
            .iter()
            .any(|sub| SYSTEMCTL_MUTATING_SUBS.contains(sub)),
        "cargo" => is_mutating_cargo(args, &non_flags),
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

fn is_mutating_cargo(args: &[String], non_flags: &[&str]) -> bool {
    let Some(&sub) = non_flags.first() else {
        return false;
    };
    if sub == "update"
        && args
            .iter()
            .take_while(|a| a.as_str() != "--")
            .any(|a| matches!(a.as_str(), "--dry-run" | "-n"))
    {
        return false;
    }
    CARGO_MUTATING_SUBS.contains(&sub)
}

fn is_segment_mutating(seg: &str) -> bool {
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
        if is_env_assignment(tok) {
            idx += 1;
            continue;
        }
        let base = tok.rsplit('/').next().unwrap_or(tok);
        if matches!(
            base,
            "sudo" | "env" | "command" | "time" | "nice" | "ionice" | "xargs" | "timeout"
        ) {
            skip_wrapper_prefix(base, &tokens, &mut idx);
            continue;
        }
        if ALWAYS_MUTATING_BINS.contains(&base) || base.starts_with("mkfs.") {
            return true;
        }
        return is_mutating_subcommand_list(base, &tokens[idx + 1..]);
    }
    false
}

fn is_readonly_depth(cmd: &str, depth: u8) -> bool {
    if depth > 4 {
        return false;
    }
    let Some(nested) = extract_nested_substitutions(cmd) else {
        return false;
    };
    for sub in nested {
        if !is_readonly_depth(&sub, depth + 1) {
            return false;
        }
    }
    for seg in split_shell_segments(cmd) {
        if is_segment_mutating(&seg) {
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
}
