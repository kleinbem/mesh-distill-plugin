//! Pure-Rust cryptographic verifier for `#1923` `bundle-manifest.json` artifacts.
//!
//! Validates manifest schema, SHA-256 hex well-formedness, anchored non-symlink directory
//! traversal (`openat(..., O_NOFOLLOW | O_DIRECTORY)` on Unix), adapter and fused `SafeTensors`
//! trees (rejecting symlinks and special entries), composite tokenizer fingerprint, and quantized
//! GGUF byte size, whole-file SHA-256, and binary header integrity on the same opened handle.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use distill_core::{BundleManifest, sha256_bytes, sha256_reader};
use serde::{Deserialize, Serialize};

use crate::bundle::TOKENIZER_FILES;
use crate::gguf::{ExportError, verify_gguf_header_on_file};

const MAX_BUNDLE_MANIFEST_BYTES: u64 = 1024 * 1024;

/// High-level integrity verdict returned by [`verify_bundle_manifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleVerifyStatus {
    /// Every recorded artifact exists on disk and matches its SHA-256 and structural checks.
    Verified,
    /// One or more artifacts failed SHA-256, byte-size, path-safety, or GGUF header verification.
    Tampered,
    /// No cryptographic mismatch was found, but recorded artifacts are missing or empty.
    Incomplete,
}

/// Result of a single named check inside [`BundleVerificationReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleCheckEntry {
    /// Stable check identifier (e.g., `"manifest_schema"`, `"adapter_files"`, `"quant_gguf"`).
    pub name: String,
    /// Whether this check passed.
    pub passed: bool,
    /// Human-readable summary or mismatch diagnostic.
    pub detail: String,
}

/// Structured integrity report produced by [`verify_bundle_manifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleVerificationReport {
    /// Overall integrity verdict (`verified`, `tampered`, or `incomplete`).
    pub status: BundleVerifyStatus,
    /// Path of the verified `bundle-manifest.json` file.
    pub manifest_path: PathBuf,
    /// Root bundle directory containing `sft/`, `dpo/`, and `export/`.
    pub bundle_dir: PathBuf,
    /// Manifest schema version read from `bundle-manifest.json`.
    pub schema_version: u32,
    /// Optional owning job identifier from the manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// Base Hugging Face model ID declared in the manifest.
    pub base_model: String,
    /// Optional recipe declared in the manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// Optional `#2575` Go/No-Go gate decision recorded in the manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_decision: Option<String>,
    /// Individual integrity checks executed against the bundle.
    pub checks: Vec<BundleCheckEntry>,
    /// Detailed error messages for every failed check.
    pub errors: Vec<String>,
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_safe_single_filename(name: &str) -> bool {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains('\0') {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn is_safe_relative_manifest_path(rel: &str) -> bool {
    if rel.is_empty() || rel.contains('\\') || rel.contains('\0') || rel.starts_with('/') {
        return false;
    }
    let mut has_component = false;
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(_) => has_component = true,
            _ => return false,
        }
    }
    has_component
}

#[cfg(unix)]
mod anchored {
    use std::collections::BTreeMap;
    use std::ffi::{CStr, CString};
    use std::fs::{File, Metadata};
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};

    use distill_core::sha256_reader;

    use super::{is_safe_single_filename, map_symlink_io_err};

    struct DirStream(*mut libc::DIR);

    impl Drop for DirStream {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was returned by `libc::fdopendir` and has not been closed.
                unsafe {
                    libc::closedir(self.0);
                }
            }
        }
    }

    pub(super) struct CheckedDir {
        fd: OwnedFd,
        path: PathBuf,
    }

    fn path_to_cstring(path: &Path) -> io::Result<CString> {
        CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"))
    }

    fn seg_to_cstring(seg: &str) -> io::Result<CString> {
        if !is_safe_single_filename(seg) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unsafe path segment {seg:?}"),
            ));
        }
        CString::new(seg.as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "segment contains NUL byte"))
    }

    impl CheckedDir {
        pub(super) fn open_root(path: &Path) -> io::Result<Self> {
            let cpath = path_to_cstring(path)?;
            let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
            // SAFETY: `cpath` is a valid NUL-terminated path string and `flags` requires no mode.
            let raw = unsafe { libc::open(cpath.as_ptr(), flags) };
            if raw < 0 {
                return Err(map_symlink_io_err(io::Error::last_os_error(), path));
            }
            // SAFETY: `raw` is a valid newly opened file descriptor.
            let fd = unsafe { OwnedFd::from_raw_fd(raw) };
            Ok(Self {
                fd,
                path: path.to_path_buf(),
            })
        }

        pub(super) fn path(&self) -> &Path {
            &self.path
        }

        pub(super) fn open_subdir(&self, seg: &str) -> io::Result<Self> {
            let cseg = seg_to_cstring(seg)?;
            let child_path = self.path.join(seg);
            let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
            // SAFETY: `self.fd` is a valid directory FD and `cseg` is NUL-terminated.
            let raw = unsafe { libc::openat(self.fd.as_raw_fd(), cseg.as_ptr(), flags) };
            if raw < 0 {
                return Err(map_symlink_io_err(io::Error::last_os_error(), &child_path));
            }
            // SAFETY: `raw` is a valid newly opened file descriptor.
            let fd = unsafe { OwnedFd::from_raw_fd(raw) };
            Ok(Self {
                fd,
                path: child_path,
            })
        }

        pub(super) fn open_subpath(&self, segs: &[&str]) -> io::Result<Self> {
            let Some((first, rest)) = segs.split_first() else {
                let dup_raw = {
                    // SAFETY: `self.fd` is an open directory FD.
                    unsafe { libc::fcntl(self.fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) }
                };
                if dup_raw < 0 {
                    return Err(io::Error::last_os_error());
                }
                // SAFETY: `dup_raw` is a valid newly duplicated file descriptor.
                let fd = unsafe { OwnedFd::from_raw_fd(dup_raw) };
                return Ok(Self {
                    fd,
                    path: self.path.clone(),
                });
            };
            let mut cur = self.open_subdir(first)?;
            for seg in rest {
                cur = cur.open_subdir(seg)?;
            }
            Ok(cur)
        }

        pub(super) fn open_file(&self, name: &str) -> io::Result<(File, Metadata)> {
            let cname = seg_to_cstring(name)?;
            let child_path = self.path.join(name);
            let flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
            // SAFETY: `self.fd` is a valid directory FD and `cname` is NUL-terminated.
            let raw = unsafe { libc::openat(self.fd.as_raw_fd(), cname.as_ptr(), flags) };
            if raw < 0 {
                return Err(map_symlink_io_err(io::Error::last_os_error(), &child_path));
            }
            // SAFETY: `raw` is a valid newly opened file descriptor.
            let file = unsafe { File::from_raw_fd(raw) };
            let meta = file.metadata()?;
            if !meta.file_type().is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing non-regular file at {}", child_path.display()),
                ));
            }
            Ok((file, meta))
        }

        pub(super) fn hash_tree_strict(&self) -> io::Result<BTreeMap<String, String>> {
            let mut out = BTreeMap::new();
            self.walk_strict("", &mut out)?;
            Ok(out)
        }

        fn list_entry_names(&self) -> io::Result<Vec<String>> {
            // SAFETY: `self.fd` is an open directory FD.
            let dup_raw = unsafe { libc::fcntl(self.fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
            if dup_raw < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `dup_raw` is a valid directory FD; `fdopendir` takes ownership on success.
            let dirp = unsafe { libc::fdopendir(dup_raw) };
            if dirp.is_null() {
                let err = io::Error::last_os_error();
                // SAFETY: `fdopendir` failed, so `dup_raw` must be closed manually.
                unsafe {
                    libc::close(dup_raw);
                }
                return Err(err);
            }
            let stream = DirStream(dirp);
            // SAFETY: `stream.0` is a valid open `DIR*` handle.
            unsafe {
                libc::rewinddir(stream.0);
            }
            let mut names = Vec::new();
            loop {
                let entry = {
                    // SAFETY: `stream.0` is a valid open `DIR*` handle.
                    unsafe { libc::readdir(stream.0) }
                };
                if entry.is_null() {
                    break;
                }
                // SAFETY: `entry` is non-null and points to a valid `libc::dirent` for this iteration.
                let name_ptr = unsafe { (&raw const (*entry).d_name).cast::<libc::c_char>() };
                // SAFETY: `d_name` is a NUL-terminated C string valid until the next `readdir`/`closedir`.
                let name_cstr = unsafe { CStr::from_ptr(name_ptr) };
                let bytes = name_cstr.to_bytes();
                if bytes == b"." || bytes == b".." {
                    continue;
                }
                let name = std::str::from_utf8(bytes).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("non-UTF-8 entry inside {}", self.path.display()),
                    )
                })?;
                if !is_safe_single_filename(name) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("ambiguous filename {name:?} inside {}", self.path.display()),
                    ));
                }
                names.push(name.to_string());
            }
            names.sort();
            Ok(names)
        }

        fn stat_entry_nofollow(&self, name: &str) -> io::Result<libc::mode_t> {
            let cname = seg_to_cstring(name)?;
            let mut st: libc::stat = {
                // SAFETY: `libc::stat` is a plain C struct initialized by `fstatat` below.
                unsafe { std::mem::zeroed() }
            };
            // SAFETY: `self.fd` is valid, `cname` is NUL-terminated, and `st` is writable.
            let rc = unsafe {
                libc::fstatat(
                    self.fd.as_raw_fd(),
                    cname.as_ptr(),
                    &raw mut st,
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            };
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(st.st_mode & libc::S_IFMT)
        }

        fn walk_strict(&self, prefix: &str, out: &mut BTreeMap<String, String>) -> io::Result<()> {
            for name in self.list_entry_names()? {
                let rel = if prefix.is_empty() {
                    name.clone()
                } else {
                    format!("{prefix}/{name}")
                };
                match self.stat_entry_nofollow(&name)? {
                    libc::S_IFDIR => {
                        let child = self.open_subdir(&name)?;
                        child.walk_strict(&rel, out)?;
                    }
                    libc::S_IFREG => {
                        let (mut file, _) = self.open_file(&name)?;
                        let digest = sha256_reader(&mut file)?;
                        if out.insert(rel.clone(), digest).is_some() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                format!("duplicate normalized manifest path: {rel}"),
                            ));
                        }
                    }
                    libc::S_IFLNK => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("refusing symlink inside artifact tree: {rel}"),
                        ));
                    }
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("refusing unsupported non-regular entry inside tree: {rel}"),
                        ));
                    }
                }
            }
            Ok(())
        }
    }
}

#[cfg(not(unix))]
mod anchored {
    use std::collections::BTreeMap;
    use std::fs::{self, File, Metadata};
    use std::io;
    use std::path::{Path, PathBuf};

    use distill_core::sha256_reader;

    use super::is_safe_single_filename;
    use crate::gguf::{ExportError, open_regular_readonly_nofollow};

    pub(super) struct CheckedDir {
        path: PathBuf,
    }

    impl CheckedDir {
        pub(super) fn open_root(path: &Path) -> io::Result<Self> {
            let meta = fs::symlink_metadata(path)?;
            if !meta.file_type().is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing symlink or non-directory at {}", path.display()),
                ));
            }
            Ok(Self {
                path: path.to_path_buf(),
            })
        }

        pub(super) fn path(&self) -> &Path {
            &self.path
        }

        pub(super) fn open_subdir(&self, seg: &str) -> io::Result<Self> {
            if !is_safe_single_filename(seg) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unsafe path segment {seg:?}"),
                ));
            }
            Self::open_root(&self.path.join(seg))
        }

        pub(super) fn open_subpath(&self, segs: &[&str]) -> io::Result<Self> {
            let mut cur = Self {
                path: self.path.clone(),
            };
            for seg in segs {
                cur = cur.open_subdir(seg)?;
            }
            Ok(cur)
        }

        pub(super) fn open_file(&self, name: &str) -> io::Result<(File, Metadata)> {
            if !is_safe_single_filename(name) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unsafe filename {name:?}"),
                ));
            }
            let child = self.path.join(name);
            open_regular_readonly_nofollow(&child).map_err(|err| match err {
                ExportError::Io { source, .. } => source,
                other => io::Error::other(other.to_string()),
            })
        }

        pub(super) fn hash_tree_strict(&self) -> io::Result<BTreeMap<String, String>> {
            let mut out = BTreeMap::new();
            self.walk_strict("", &mut out)?;
            Ok(out)
        }

        fn walk_strict(&self, prefix: &str, out: &mut BTreeMap<String, String>) -> io::Result<()> {
            let mut entries: Vec<_> = fs::read_dir(&self.path)?.collect::<Result<Vec<_>, _>>()?;
            entries.sort_by_key(fs::DirEntry::file_name);
            for entry in entries {
                let raw_name = entry.file_name();
                let name = raw_name.to_str().ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("non-UTF-8 entry inside {}", self.path.display()),
                    )
                })?;
                if !is_safe_single_filename(name) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("ambiguous filename {name:?} inside {}", self.path.display()),
                    ));
                }
                let rel = if prefix.is_empty() {
                    name.to_string()
                } else {
                    format!("{prefix}/{name}")
                };
                let ft = entry.file_type()?;
                if ft.is_symlink() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("refusing symlink inside artifact tree: {rel}"),
                    ));
                }
                if ft.is_dir() {
                    let child = self.open_subdir(name)?;
                    child.walk_strict(&rel, out)?;
                } else if ft.is_file() {
                    let (mut file, _) = self.open_file(name)?;
                    let digest = sha256_reader(&mut file)?;
                    if out.insert(rel.clone(), digest).is_some() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("duplicate normalized manifest path: {rel}"),
                        ));
                    }
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("refusing unsupported non-regular entry inside tree: {rel}"),
                    ));
                }
            }
            Ok(())
        }
    }
}

use anchored::CheckedDir;

#[cfg(unix)]
fn map_symlink_io_err(err: std::io::Error, path: &Path) -> std::io::Error {
    if err.raw_os_error() == Some(libc::ELOOP) || err.raw_os_error() == Some(libc::ENOTDIR) {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("refusing symlink or non-directory at {}", path.display()),
        )
    } else {
        err
    }
}

fn open_bundle_root_and_manifest(
    path: &Path,
) -> Result<(CheckedDir, PathBuf, BundleManifest), ExportError> {
    let meta = fs::symlink_metadata(path).map_err(|source| ExportError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let ft = meta.file_type();
    let (bundle_dir, manifest_name, manifest_path) = if ft.is_dir() {
        let root = CheckedDir::open_root(path).map_err(|source| ExportError::Io {
            path: path.display().to_string(),
            source,
        })?;
        (
            root,
            "bundle-manifest.json".to_string(),
            path.join("bundle-manifest.json"),
        )
    } else if ft.is_file() {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let leaf = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| ExportError::Io {
                path: path.display().to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "invalid manifest filename",
                ),
            })?
            .to_string();
        let root = CheckedDir::open_root(parent).map_err(|source| ExportError::Io {
            path: parent.display().to_string(),
            source,
        })?;
        (root, leaf, path.to_path_buf())
    } else {
        return Err(ExportError::Io {
            path: path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing symlink or non-regular bundle path",
            ),
        });
    };

    let (file, _) = bundle_dir
        .open_file(&manifest_name)
        .map_err(|source| ExportError::Io {
            path: manifest_path.display().to_string(),
            source,
        })?;
    let mut raw = String::new();
    let mut limited = file.take(MAX_BUNDLE_MANIFEST_BYTES.saturating_add(1));
    limited
        .read_to_string(&mut raw)
        .map_err(|source| ExportError::Io {
            path: manifest_path.display().to_string(),
            source,
        })?;
    if raw.len() as u64 > MAX_BUNDLE_MANIFEST_BYTES {
        return Err(ExportError::Io {
            path: manifest_path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("bundle-manifest.json exceeds {MAX_BUNDLE_MANIFEST_BYTES} bytes"),
            ),
        });
    }
    let manifest: BundleManifest = serde_json::from_str(&raw)?;
    Ok((bundle_dir, manifest_path, manifest))
}

fn resolve_adapter_segments<'a>(
    bundle_root: &CheckedDir,
    manifest: &'a BundleManifest,
) -> Option<Vec<&'a str>> {
    if let Some(rel) = manifest.adapter_rel_dir.as_deref() {
        return is_safe_relative_manifest_path(rel).then(|| rel.split('/').collect());
    }
    // Legacy manifests without `adapter_rel_dir`: probe `dpo/adapter` safely via anchored handle.
    match manifest.recipe.as_deref() {
        Some("sft-lora") => Some(vec!["sft", "adapter"]),
        _ => {
            if bundle_root.open_subpath(&["dpo", "adapter"]).is_ok() {
                Some(vec!["dpo", "adapter"])
            } else {
                Some(vec!["sft", "adapter"])
            }
        }
    }
}

struct VerifyAcc {
    checks: Vec<BundleCheckEntry>,
    errors: Vec<String>,
    tampered: bool,
    incomplete: bool,
    verified_artifacts: usize,
}

impl VerifyAcc {
    fn new() -> Self {
        Self {
            checks: Vec::new(),
            errors: Vec::new(),
            tampered: false,
            incomplete: false,
            verified_artifacts: 0,
        }
    }

    fn pass(&mut self, name: &str, detail: impl Into<String>, counts_as_artifact: bool) {
        self.checks.push(BundleCheckEntry {
            name: name.to_string(),
            passed: true,
            detail: detail.into(),
        });
        if counts_as_artifact {
            self.verified_artifacts += 1;
        }
    }

    fn fail_tampered(&mut self, name: &str, detail: impl Into<String>) {
        let msg = detail.into();
        self.tampered = true;
        self.errors.push(format!("{name}: {msg}"));
        self.checks.push(BundleCheckEntry {
            name: name.to_string(),
            passed: false,
            detail: msg,
        });
    }

    fn fail_incomplete(&mut self, name: &str, detail: impl Into<String>) {
        let msg = detail.into();
        self.incomplete = true;
        self.errors.push(format!("{name}: {msg}"));
        self.checks.push(BundleCheckEntry {
            name: name.to_string(),
            passed: false,
            detail: msg,
        });
    }
}

fn validate_manifest_schema(manifest: &BundleManifest, acc: &mut VerifyAcc) {
    let mut issues = Vec::new();
    if manifest.schema_version != 2 {
        issues.push(format!(
            "unsupported schema_version {} (expected 2)",
            manifest.schema_version
        ));
    }
    if manifest.base_model.trim().is_empty() {
        issues.push("base_model must be non-empty".to_string());
    }
    if let Some(rel) = manifest.adapter_rel_dir.as_deref()
        && !is_safe_relative_manifest_path(rel)
    {
        issues.push(format!("unsafe adapter_rel_dir {rel:?}"));
    }
    for (field, opt) in [
        ("tokenizer_sha256", manifest.tokenizer_sha256.as_deref()),
        ("train_sft_sha256", manifest.train_sft_sha256.as_deref()),
        ("val_sft_sha256", manifest.val_sft_sha256.as_deref()),
        ("train_dpo_sha256", manifest.train_dpo_sha256.as_deref()),
        ("quant_gguf_sha256", manifest.quant_gguf_sha256.as_deref()),
    ] {
        if let Some(digest) = opt
            && !is_valid_sha256_hex(digest)
        {
            issues.push(format!("invalid lowercase SHA-256 in {field}"));
        }
    }
    for (map_name, map) in [
        ("adapter_hashes", &manifest.adapter_hashes),
        (
            "fused_safetensors_hashes",
            &manifest.fused_safetensors_hashes,
        ),
    ] {
        for (rel, digest) in map {
            if !is_safe_relative_manifest_path(rel) {
                issues.push(format!("unsafe relative path {rel:?} in {map_name}"));
            }
            if !is_valid_sha256_hex(digest) {
                issues.push(format!(
                    "invalid lowercase SHA-256 for {rel:?} in {map_name}"
                ));
            }
        }
    }
    if issues.is_empty() {
        acc.pass(
            "manifest_schema",
            "schema_version=2 and SHA-256 fields valid",
            false,
        );
    } else {
        acc.fail_tampered("manifest_schema", issues.join("; "));
    }
}

fn verify_directory_hashes(
    check_name: &str,
    bundle_root: &CheckedDir,
    segs: &[&str],
    expected: &BTreeMap<String, String>,
    acc: &mut VerifyAcc,
) {
    let dir = match bundle_root.open_subpath(segs) {
        Ok(d) => d,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            acc.fail_incomplete(check_name, format!("directory missing: {}", segs.join("/")));
            return;
        }
        Err(err) => {
            acc.fail_tampered(
                check_name,
                format!("failed opening {}: {err}", segs.join("/")),
            );
            return;
        }
    };
    let actual = match dir.hash_tree_strict() {
        Ok(map) => map,
        Err(err) => {
            acc.fail_tampered(
                check_name,
                format!("failed hashing {}: {err}", dir.path().display()),
            );
            return;
        }
    };
    let mut missing = Vec::new();
    let mut modified = Vec::new();
    let mut extra = Vec::new();
    for (rel, exp_sha) in expected {
        match actual.get(rel) {
            None => missing.push(rel.as_str()),
            Some(act_sha) if act_sha != exp_sha => modified.push(rel.as_str()),
            Some(_) => {}
        }
    }
    for rel in actual.keys() {
        if !expected.contains_key(rel) {
            extra.push(rel.as_str());
        }
    }
    if missing.is_empty() && modified.is_empty() && extra.is_empty() {
        acc.pass(
            check_name,
            format!(
                "verified {} file(s) under {}",
                expected.len(),
                dir.path().display()
            ),
            true,
        );
    } else if modified.is_empty() && extra.is_empty() {
        acc.fail_incomplete(
            check_name,
            format!("missing file(s): {}", missing.join(", ")),
        );
    } else {
        let mut parts = Vec::new();
        if !modified.is_empty() {
            parts.push(format!("modified: {}", modified.join(", ")));
        }
        if !extra.is_empty() {
            parts.push(format!("unexpected: {}", extra.join(", ")));
        }
        if !missing.is_empty() {
            parts.push(format!("missing: {}", missing.join(", ")));
        }
        acc.fail_tampered(check_name, parts.join("; "));
    }
}

enum TokenizerProbe {
    Digest(String),
    Missing,
    Tampered(String),
}

fn probe_tokenizer_in_checked_dir(bundle_root: &CheckedDir, segs: &[&str]) -> TokenizerProbe {
    let dir = match bundle_root.open_subpath(segs) {
        Ok(d) => d,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return TokenizerProbe::Missing,
        Err(err) => {
            return TokenizerProbe::Tampered(format!(
                "refusing invalid tokenizer directory {}: {err}",
                segs.join("/")
            ));
        }
    };
    let mut parts = Vec::new();
    for name in TOKENIZER_FILES {
        match dir.open_file(name) {
            Ok((mut file, _)) => match sha256_reader(&mut file) {
                Ok(digest) => parts.push(format!("{name}:{digest}\n")),
                Err(err) => {
                    return TokenizerProbe::Tampered(format!(
                        "failed hashing tokenizer file {name}: {err}"
                    ));
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return TokenizerProbe::Tampered(format!(
                    "refusing invalid tokenizer file {name} in {}: {err}",
                    segs.join("/")
                ));
            }
        }
    }
    if parts.is_empty() {
        TokenizerProbe::Missing
    } else {
        let combined = parts.concat();
        TokenizerProbe::Digest(sha256_bytes(combined.as_bytes()))
    }
}

fn verify_tokenizer(
    bundle_root: &CheckedDir,
    adapter_segs: Option<&[&str]>,
    expected_sha: &str,
    acc: &mut VerifyAcc,
) {
    let result = match probe_tokenizer_in_checked_dir(bundle_root, &["export", "fused-safetensors"])
    {
        TokenizerProbe::Missing => match adapter_segs {
            Some(segs) => probe_tokenizer_in_checked_dir(bundle_root, segs),
            None => TokenizerProbe::Tampered("unsafe adapter_rel_dir for tokenizer lookup".into()),
        },
        other => other,
    };
    match result {
        TokenizerProbe::Digest(actual) if actual == expected_sha => {
            acc.pass("tokenizer", "tokenizer_sha256 matches", true);
        }
        TokenizerProbe::Digest(actual) => {
            acc.fail_tampered(
                "tokenizer",
                format!("tokenizer_sha256 mismatch: expected {expected_sha}, got {actual}"),
            );
        }
        TokenizerProbe::Missing => {
            acc.fail_incomplete(
                "tokenizer",
                "no canonical tokenizer files found under export/fused-safetensors or adapter dir",
            );
        }
        TokenizerProbe::Tampered(msg) => {
            acc.fail_tampered("tokenizer", msg);
        }
    }
}

fn verify_quant_gguf(bundle_root: &CheckedDir, manifest: &BundleManifest, acc: &mut VerifyAcc) {
    let fname = manifest.quant_gguf_filename.as_str();
    if !is_safe_single_filename(fname) {
        acc.fail_tampered(
            "quant_gguf",
            format!("unsafe or empty quant_gguf_filename: {fname:?}"),
        );
        return;
    }
    let Some(expected_sha) = manifest.quant_gguf_sha256.as_deref() else {
        acc.fail_incomplete(
            "quant_gguf",
            "quant_gguf_sha256 missing for recorded GGUF artifact",
        );
        return;
    };
    let gguf_dir = match bundle_root.open_subpath(&["export", "gguf"]) {
        Ok(d) => d,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            acc.fail_incomplete(
                "quant_gguf",
                format!("quantized GGUF missing: export/gguf/{fname}"),
            );
            return;
        }
        Err(err) => {
            acc.fail_tampered("quant_gguf", format!("failed opening export/gguf: {err}"));
            return;
        }
    };
    let (mut file, meta) = match gguf_dir.open_file(fname) {
        Ok(pair) => pair,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            acc.fail_incomplete(
                "quant_gguf",
                format!(
                    "quantized GGUF missing: {}",
                    gguf_dir.path().join(fname).display()
                ),
            );
            return;
        }
        Err(err) => {
            acc.fail_tampered("quant_gguf", format!("failed opening GGUF: {err}"));
            return;
        }
    };
    if let Some(expected_bytes) = manifest.quant_gguf_bytes
        && meta.len() != expected_bytes
    {
        acc.fail_tampered(
            "quant_gguf",
            format!(
                "GGUF byte length mismatch: expected {expected_bytes}, got {}",
                meta.len()
            ),
        );
        return;
    }
    match sha256_reader(&mut file) {
        Ok(actual_sha) if actual_sha == expected_sha => {}
        Ok(actual_sha) => {
            acc.fail_tampered(
                "quant_gguf",
                format!("GGUF SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"),
            );
            return;
        }
        Err(err) => {
            acc.fail_tampered("quant_gguf", format!("failed hashing GGUF: {err}"));
            return;
        }
    }
    if let Err(err) = file.seek(SeekFrom::Start(0)) {
        acc.fail_tampered("quant_gguf", format!("failed rewinding GGUF handle: {err}"));
        return;
    }
    let gguf_path_str = gguf_dir.path().join(fname).display().to_string();
    match verify_gguf_header_on_file(file, meta.len(), &gguf_path_str) {
        Ok(summary) => {
            acc.pass(
                "quant_gguf",
                format!(
                    "GGUF v{} ({} tensors, {} bytes) verified",
                    summary.version,
                    summary.tensor_count,
                    meta.len()
                ),
                true,
            );
        }
        Err(err) => {
            acc.fail_tampered(
                "quant_gguf",
                format!("GGUF header/structure invalid: {err}"),
            );
        }
    }
}

/// Cryptographically verify a `#1923` `bundle-manifest.json` against its artifacts on disk.
///
/// Accepts either a bundle output directory (containing `bundle-manifest.json`) or an explicit
/// `bundle-manifest.json` file path. Anchors all artifact reads to checked directory handles
/// (`openat(..., O_NOFOLLOW | O_DIRECTORY)` on Unix) and refuses symlinks, path traversal,
/// oversized manifests, modified or unexpected files, and corrupt GGUF binaries.
///
/// # Errors
///
/// Returns [`ExportError`] if `path` cannot be opened safely (e.g. symlink, missing manifest,
/// oversized file) or if `bundle-manifest.json` is not valid JSON.
pub fn verify_bundle_manifest(path: &Path) -> Result<BundleVerificationReport, ExportError> {
    let (bundle_root, manifest_path, manifest) = open_bundle_root_and_manifest(path)?;

    let mut acc = VerifyAcc::new();
    validate_manifest_schema(&manifest, &mut acc);

    let adapter_segs = resolve_adapter_segments(&bundle_root, &manifest);

    if !manifest.adapter_hashes.is_empty() {
        match adapter_segs.as_deref() {
            Some(segs) => verify_directory_hashes(
                "adapter_files",
                &bundle_root,
                segs,
                &manifest.adapter_hashes,
                &mut acc,
            ),
            None => acc.fail_tampered("adapter_files", "unsafe adapter_rel_dir in manifest"),
        }
    }
    if !manifest.fused_safetensors_hashes.is_empty() {
        verify_directory_hashes(
            "fused_safetensors",
            &bundle_root,
            &["export", "fused-safetensors"],
            &manifest.fused_safetensors_hashes,
            &mut acc,
        );
    }
    if let Some(expected_tok) = manifest.tokenizer_sha256.as_deref() {
        verify_tokenizer(
            &bundle_root,
            adapter_segs.as_deref(),
            expected_tok,
            &mut acc,
        );
    }
    if !manifest.quant_gguf_filename.is_empty()
        || manifest.quant_gguf_sha256.is_some()
        || manifest.quant_gguf_bytes.is_some()
    {
        verify_quant_gguf(&bundle_root, &manifest, &mut acc);
    }

    if !acc.tampered && !acc.incomplete && acc.verified_artifacts == 0 {
        acc.fail_incomplete(
            "artifacts_present",
            "manifest records no verifiable artifact hashes",
        );
    }

    let status = if acc.tampered {
        BundleVerifyStatus::Tampered
    } else if acc.incomplete {
        BundleVerifyStatus::Incomplete
    } else {
        BundleVerifyStatus::Verified
    };

    Ok(BundleVerificationReport {
        status,
        manifest_path,
        bundle_dir: bundle_root.path().to_path_buf(),
        schema_version: manifest.schema_version,
        job_id: manifest.job_id,
        base_model: manifest.base_model,
        recipe: manifest.recipe,
        gate_decision: manifest.gate_decision,
        checks: acc.checks,
        errors: acc.errors,
    })
}
