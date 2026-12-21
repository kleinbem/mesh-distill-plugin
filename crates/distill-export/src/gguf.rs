//! `SafeTensors` -> GGUF conversion/quantization plans and gate-enforced atomic promotion.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use distill_core::{hash_directory, sha256_file};
use distill_verify::{Decision, GoNoGoVerdict};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

/// Errors produced during GGUF export, promotion, or Hugging Face staging.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ExportError {
    /// Filesystem read, write, copy, or rename failure.
    #[error("I/O error on {path}: {source}")]
    Io {
        /// Path that failed I/O.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// JSON parse or serialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Task schema error while staging benchmark splits.
    #[error("schema error: {0}")]
    Schema(#[from] distill_core::SchemaError),
    /// External conversion or quantization subprocess exited non-zero.
    #[error("export command `{program}` failed with status {status}")]
    CommandFailed {
        /// Executed binary path or name.
        program: String,
        /// Formatted process exit status.
        status: String,
    },
    /// Candidate model failed one or more `#2575` Go/No-Go promotion gates.
    #[error("refusing to promote model: Go/No-Go gate returned NO-GO")]
    GateRejected,
    /// `rollback_promotion` was requested when `previous_gguf` was `None`.
    #[error("no previous promoted model available for rollback in {0}")]
    NoRollbackTarget(String),
    /// Held-out `eval` or `control` prompt appeared inside a staged training split.
    #[error("prompt leakage detected in {path}: eval/control prompt appeared in training split")]
    PromptLeak {
        /// Path of the contaminated JSONL file.
        path: String,
    },
    /// Candidate file did not start with a valid GGUF v2/v3 header or had truncated tables/tensor data.
    #[error("invalid GGUF in {path}: {reason}")]
    InvalidGguf {
        /// Path of the invalid GGUF file.
        path: String,
        /// Header or structural validation failure reason.
        reason: String,
    },
    /// Candidate GGUF SHA-256 did not match the digest recorded in the `GO` evaluation report.
    #[error(
        "candidate GGUF SHA-256 mismatch: eval report evaluated {expected}, candidate is {actual}"
    )]
    DigestMismatch {
        /// SHA-256 digest recorded during evaluation.
        expected: String,
        /// SHA-256 digest of the candidate file supplied to promotion.
        actual: String,
    },
    /// Base and tuned evaluation reports did not cover the same benchmark task cohort or content.
    #[error("evaluation report cohort mismatch: {0}")]
    CohortMismatch(String),
    /// Export or quantization subprocess was cancelled by the operator or supervisor shutdown.
    #[error("export command `{program}` cancelled")]
    Cancelled {
        /// Cancelled binary path or name.
        program: String,
    },
    /// Export or quantization subprocess exceeded its step deadline.
    #[error("export command `{program}` timed out after {timeout:?}")]
    TimedOut {
        /// Timed-out binary path or name.
        program: String,
        /// Configured step deadline.
        timeout: Duration,
    },
}

/// Parsed 24-byte GGUF binary header summary (`"GGUF"` magic + version + counts).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GgufHeaderSummary {
    /// GGUF format version (`2` or `3`).
    pub version: u32,
    /// Number of tensors declared in the GGUF file (`> 0`).
    pub tensor_count: u64,
    /// Number of key-value metadata entries declared in the header.
    pub metadata_kv_count: u64,
}

const fn ggml_type_layout(ggml_type: u32) -> Option<(u64, u64)> {
    match ggml_type {
        0 | 26 => Some((1, 4)),
        1 | 25 | 30 => Some((1, 2)),
        2 | 20 => Some((32, 18)),
        3 => Some((32, 20)),
        6 => Some((32, 22)),
        7 => Some((32, 24)),
        8 => Some((32, 34)),
        9 => Some((32, 36)),
        10 => Some((256, 84)),
        11 | 21 => Some((256, 110)),
        12 => Some((256, 144)),
        13 => Some((256, 176)),
        14 => Some((256, 210)),
        15 => Some((256, 292)),
        16 | 35 => Some((256, 66)),
        17 => Some((256, 74)),
        18 => Some((256, 98)),
        19 => Some((256, 50)),
        22 => Some((256, 82)),
        23 => Some((256, 136)),
        24 => Some((1, 1)),
        27 | 28 => Some((1, 8)),
        29 => Some((256, 56)),
        34 => Some((256, 54)),
        39 => Some((32, 17)),
        _ => None,
    }
}

struct GgufTableReader<R> {
    reader: R,
    pos: u64,
    path: String,
}

impl<R: Read + Seek> GgufTableReader<R> {
    fn read_bytes<const N: usize>(&mut self) -> Result<[u8; N], ExportError> {
        let mut buf = [0_u8; N];
        if let Err(err) = self.reader.read_exact(&mut buf) {
            if err.kind() != std::io::ErrorKind::UnexpectedEof {
                return Err(ExportError::Io {
                    path: self.path.clone(),
                    source: err,
                });
            }
            return Err(ExportError::InvalidGguf {
                path: self.path.clone(),
                reason: format!(
                    "truncated GGUF binary structure at byte {}: {err}",
                    self.pos
                ),
            });
        }
        self.pos += u64::try_from(N).unwrap_or(0);
        Ok(buf)
    }

    fn read_u32(&mut self) -> Result<u32, ExportError> {
        Ok(u32::from_le_bytes(self.read_bytes::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, ExportError> {
        Ok(u64::from_le_bytes(self.read_bytes::<8>()?))
    }

    fn skip_exact(&mut self, len: u64, file_len: u64) -> Result<(), ExportError> {
        let next = self
            .pos
            .checked_add(len)
            .ok_or_else(|| ExportError::InvalidGguf {
                path: self.path.clone(),
                reason: "GGUF table offset overflow".to_string(),
            })?;
        if next > file_len {
            return Err(ExportError::InvalidGguf {
                path: self.path.clone(),
                reason: format!(
                    "truncated GGUF field: need {next} bytes, file is {file_len} bytes"
                ),
            });
        }
        let next_pos =
            self.reader
                .seek(SeekFrom::Start(next))
                .map_err(|source| ExportError::Io {
                    path: self.path.clone(),
                    source,
                })?;
        self.pos = next_pos;
        Ok(())
    }

    fn read_small_string(&mut self, max_len: usize) -> Result<String, ExportError> {
        let raw_len = self.read_u64()?;
        let len = usize::try_from(raw_len)
            .ok()
            .filter(|&n| n <= max_len)
            .ok_or_else(|| ExportError::InvalidGguf {
                path: self.path.clone(),
                reason: format!("GGUF string length {raw_len} exceeds {max_len}"),
            })?;
        let mut buf = vec![0_u8; len];
        if let Err(err) = self.reader.read_exact(&mut buf) {
            if err.kind() != std::io::ErrorKind::UnexpectedEof {
                return Err(ExportError::Io {
                    path: self.path.clone(),
                    source: err,
                });
            }
            return Err(ExportError::InvalidGguf {
                path: self.path.clone(),
                reason: format!("truncated GGUF string at byte {}: {err}", self.pos),
            });
        }
        self.pos += raw_len;
        String::from_utf8(buf).map_err(|err| ExportError::InvalidGguf {
            path: self.path.clone(),
            reason: format!("non-UTF-8 GGUF identifier: {err}"),
        })
    }

    fn skip_metadata_value(
        &mut self,
        vtype: u32,
        file_len: u64,
        depth: u8,
    ) -> Result<Option<u32>, ExportError> {
        if depth > 4 {
            return Err(ExportError::InvalidGguf {
                path: self.path.clone(),
                reason: "GGUF nested array depth > 4".to_string(),
            });
        }
        match vtype {
            0 | 1 => {
                self.skip_exact(1, file_len)?;
                Ok(None)
            }
            7 => {
                let b = self.read_bytes::<1>()?[0];
                if b > 1 {
                    return Err(ExportError::InvalidGguf {
                        path: self.path.clone(),
                        reason: format!("invalid GGUF bool byte {b}"),
                    });
                }
                Ok(None)
            }
            2 | 3 => {
                self.skip_exact(2, file_len)?;
                Ok(None)
            }
            4 => Ok(Some(self.read_u32()?)),
            5 | 6 => {
                self.skip_exact(4, file_len)?;
                Ok(None)
            }
            8 => {
                let slen = self.read_u64()?;
                if slen > 64 * 1024 * 1024 {
                    return Err(ExportError::InvalidGguf {
                        path: self.path.clone(),
                        reason: format!("GGUF metadata string length {slen} exceeds 64 MiB"),
                    });
                }
                self.skip_exact(slen, file_len)?;
                Ok(None)
            }
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                if count > 16_000_000 {
                    return Err(ExportError::InvalidGguf {
                        path: self.path.clone(),
                        reason: format!("GGUF array count {count} exceeds 16M"),
                    });
                }
                let fixed_elem_size = match elem_type {
                    0 | 1 | 7 => Some(1_u64),
                    2 | 3 => Some(2_u64),
                    4..=6 => Some(4_u64),
                    10..=12 => Some(8_u64),
                    _ => None,
                };
                if let Some(sz) = fixed_elem_size {
                    let total = count
                        .checked_mul(sz)
                        .ok_or_else(|| ExportError::InvalidGguf {
                            path: self.path.clone(),
                            reason: "GGUF array byte length overflow".to_string(),
                        })?;
                    self.skip_exact(total, file_len)?;
                } else {
                    for _ in 0..count {
                        let _ = self.skip_metadata_value(elem_type, file_len, depth + 1)?;
                    }
                }
                Ok(None)
            }
            10..=12 => {
                self.skip_exact(8, file_len)?;
                Ok(None)
            }
            other => Err(ExportError::InvalidGguf {
                path: self.path.clone(),
                reason: format!("unknown GGUF metadata value type {other}"),
            }),
        }
    }
    fn read_alignment_from_metadata(
        &mut self,
        metadata_kv_count: u64,
        file_len: u64,
    ) -> Result<u64, ExportError> {
        let mut alignment: u64 = 32;
        for _ in 0..metadata_kv_count {
            let key = self.read_small_string(65_536)?;
            if key.is_empty() {
                return Err(ExportError::InvalidGguf {
                    path: self.path.clone(),
                    reason: "empty GGUF metadata key".to_string(),
                });
            }
            let vtype = self.read_u32()?;
            let maybe_u32 = self.skip_metadata_value(vtype, file_len, 0)?;
            if key == "general.alignment" {
                let Some(align_val) = maybe_u32.filter(|v| *v > 0 && v.is_power_of_two()) else {
                    return Err(ExportError::InvalidGguf {
                        path: self.path.clone(),
                        reason: "invalid `general.alignment` metadata value".to_string(),
                    });
                };
                alignment = u64::from(align_val);
            }
        }
        Ok(alignment)
    }

    fn verify_tables_and_payload(
        &mut self,
        metadata_kv_count: u64,
        tensor_count: u64,
        file_len: u64,
    ) -> Result<(), ExportError> {
        let alignment = self.read_alignment_from_metadata(metadata_kv_count, file_len)?;

        let mut min_payload_bytes: u64 = 0;
        for _ in 0..tensor_count {
            let name = self.read_small_string(65_536)?;
            if name.is_empty() {
                return Err(ExportError::InvalidGguf {
                    path: self.path.clone(),
                    reason: "empty GGUF tensor name".to_string(),
                });
            }
            let n_dims = self.read_u32()?;
            if n_dims > 8 {
                return Err(ExportError::InvalidGguf {
                    path: self.path.clone(),
                    reason: format!("GGUF tensor `{name}` has {n_dims} dims (> 8)"),
                });
            }
            let mut dims = Vec::with_capacity(usize::try_from(n_dims).unwrap_or(0));
            let mut elems: u64 = 1;
            for _ in 0..n_dims {
                let d = self.read_u64()?;
                dims.push(d);
                elems = elems
                    .checked_mul(d)
                    .ok_or_else(|| ExportError::InvalidGguf {
                        path: self.path.clone(),
                        reason: format!("GGUF tensor `{name}` element count overflow"),
                    })?;
            }
            let ggml_type = self.read_u32()?;
            let Some((block_elems, type_bytes)) = ggml_type_layout(ggml_type) else {
                return Err(ExportError::InvalidGguf {
                    path: self.path.clone(),
                    reason: format!("GGUF tensor `{name}` has unsupported ggml_type {ggml_type}"),
                });
            };
            if let Some(&ne0) = dims.first()
                && elems > 0
                && !ne0.is_multiple_of(block_elems)
            {
                return Err(ExportError::InvalidGguf {
                    path: self.path.clone(),
                    reason: format!(
                        "GGUF tensor `{name}` dim0={ne0} is not divisible by block size {block_elems}"
                    ),
                });
            }
            let tensor_bytes = if n_dims == 0 {
                0
            } else {
                (elems / block_elems)
                    .checked_mul(type_bytes)
                    .ok_or_else(|| ExportError::InvalidGguf {
                        path: self.path.clone(),
                        reason: format!("GGUF tensor `{name}` byte size overflow"),
                    })?
            };
            let rel_offset = self.read_u64()?;
            if !rel_offset.is_multiple_of(alignment) {
                return Err(ExportError::InvalidGguf {
                    path: self.path.clone(),
                    reason: format!(
                        "GGUF tensor `{name}` relative offset {rel_offset} is not aligned to {alignment}"
                    ),
                });
            }
            let min_tensor_end =
                rel_offset
                    .checked_add(tensor_bytes)
                    .ok_or_else(|| ExportError::InvalidGguf {
                        path: self.path.clone(),
                        reason: format!("GGUF tensor `{name}` offset overflow"),
                    })?;
            min_payload_bytes = min_payload_bytes.max(min_tensor_end);
        }

        let rem = self.pos % alignment;
        let pad = if rem == 0 { 0 } else { alignment - rem };
        let data_offset = self
            .pos
            .checked_add(pad)
            .and_then(|d| d.checked_add(min_payload_bytes))
            .ok_or_else(|| ExportError::InvalidGguf {
                path: self.path.clone(),
                reason: "GGUF data offset overflow".to_string(),
            })?;
        if file_len < data_offset {
            return Err(ExportError::InvalidGguf {
                path: self.path.clone(),
                reason: format!(
                    "truncated GGUF tensor payload: file is {file_len} bytes, need at least {data_offset} bytes"
                ),
            });
        }
        Ok(())
    }
}

/// Verify that `path` has a valid GGUF v2/v3 header, parseable KV metadata + tensor tables,
/// and non-truncated tensor payload bytes.
///
/// # Errors
///
/// Returns [`ExportError::Io`] if the file cannot be opened, or [`ExportError::InvalidGguf`] if
/// the header, metadata KV entries, tensor descriptors, or aligned tensor data region are invalid or truncated.
pub fn verify_gguf_header(path: impl AsRef<Path>) -> Result<GgufHeaderSummary, ExportError> {
    let path = path.as_ref();
    let path_str = path.display().to_string();
    let file = File::open(path).map_err(|source| ExportError::Io {
        path: path_str.clone(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| ExportError::Io {
            path: path_str.clone(),
            source,
        })?
        .len();
    let mut cur = GgufTableReader {
        reader: BufReader::new(file),
        pos: 0,
        path: path_str.clone(),
    };
    let hdr = cur.read_bytes::<24>()?;
    if &hdr[0..4] != b"GGUF" {
        return Err(ExportError::InvalidGguf {
            path: path_str,
            reason: "missing `GGUF` magic bytes".to_string(),
        });
    }
    let version = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if !matches!(version, 2 | 3) {
        return Err(ExportError::InvalidGguf {
            path: path_str,
            reason: format!("unsupported GGUF version {version} (expected 2 or 3)"),
        });
    }
    let tensor_count = u64::from_le_bytes([
        hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
    ]);
    if tensor_count == 0 {
        return Err(ExportError::InvalidGguf {
            path: path_str,
            reason: "GGUF declares 0 tensors".to_string(),
        });
    }
    let metadata_kv_count = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    if tensor_count > 1_000_000 || metadata_kv_count > 1_000_000 {
        return Err(ExportError::InvalidGguf {
            path: path_str,
            reason: format!(
                "unreasonable GGUF table counts (tensors={tensor_count}, kv={metadata_kv_count})"
            ),
        });
    }
    cur.verify_tables_and_payload(metadata_kv_count, tensor_count, file_len)?;

    Ok(GgufHeaderSummary {
        version,
        tensor_count,
        metadata_kv_count,
    })
}

/// Converter/quantizer toolchain used to turn fused BF16 `SafeTensors` into quantized GGUF.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportBackend {
    /// Native Rust `skippy-quantize` (`Mesh-LLM/skippy`).
    SkippyQuantize {
        /// Path or binary name for `skippy-quantize`.
        bin: PathBuf,
    },
    /// Upstream `llama.cpp` `convert_hf_to_gguf.py` + `llama-quantize`.
    LlamaCpp {
        /// Python interpreter executing `convert_script`.
        python_bin: PathBuf,
        /// Path to `convert_hf_to_gguf.py`.
        convert_script: PathBuf,
        /// Path to `llama-quantize`.
        quantize_bin: PathBuf,
    },
}

impl Default for ExportBackend {
    fn default() -> Self {
        Self::SkippyQuantize {
            bin: PathBuf::from("skippy-quantize"),
        }
    }
}

/// Deterministic command & path plan for `SafeTensors` -> BF16 GGUF -> quantized GGUF.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportPlan {
    /// Base Hugging Face model ID.
    pub base_model: String,
    /// Optional upstream revision hash.
    pub model_revision: Option<String>,
    /// Input PEFT `LoRA` adapter directory.
    pub adapter_dir: PathBuf,
    /// Intermediate directory holding fused BF16 `SafeTensors`.
    pub fused_safetensors_dir: PathBuf,
    /// Intermediate unquantized BF16 GGUF path.
    pub bf16_gguf: PathBuf,
    /// Final quantized GGUF output path.
    pub quant_gguf: PathBuf,
    /// Quantization scheme (e.g., `"Q4_K_M"`).
    pub quant_type: String,
    /// Command argv converting `fused_safetensors_dir` -> `bf16_gguf`.
    pub convert_cmd: Vec<String>,
    /// Command argv quantizing `bf16_gguf` -> `quant_gguf`.
    pub quantize_cmd: Vec<String>,
    /// Reference `mesh-llm serve --local-model-only` verification argv.
    pub serve_verify_cmd: Vec<String>,
}

/// Hashed artifact manifest (`artifact-manifest.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactManifest {
    /// Executed [`ExportPlan`].
    pub plan: ExportPlan,
    /// Relative path -> SHA-256 map for input adapter files.
    pub adapter_hashes: BTreeMap<String, String>,
    /// Relative path -> SHA-256 map for fused BF16 `SafeTensors` files.
    pub fused_safetensors_hashes: BTreeMap<String, String>,
    /// Whole-file SHA-256 of `bf16_gguf` if present.
    pub bf16_gguf_sha256: Option<String>,
    /// Whole-file SHA-256 of `quant_gguf` if present.
    pub quant_gguf_sha256: Option<String>,
}

/// Construct a deterministic [`ExportPlan`] without executing external commands.
#[must_use]
pub fn build_export_plan(
    base_model: &str,
    model_revision: Option<String>,
    adapter_dir: &Path,
    work_dir: &Path,
    quant_type: &str,
    model_slug: Option<&str>,
    backend: &ExportBackend,
) -> ExportPlan {
    let slug = model_slug.unwrap_or_else(|| base_model.rsplit('/').next().unwrap_or("model"));
    let fused_dir = work_dir.join("fused-safetensors");
    let gguf_dir = work_dir.join("gguf");
    let bf16_gguf = gguf_dir.join(format!("{slug}-MoA-Distill-BF16.gguf"));
    let quant_gguf = gguf_dir.join(format!("{slug}-MoA-Distill-{quant_type}.gguf"));

    let (convert_cmd, quantize_cmd) = match backend {
        ExportBackend::SkippyQuantize { bin } => {
            let b = bin.display().to_string();
            (
                vec![
                    b.clone(),
                    "convert".to_string(),
                    "--output-type".to_string(),
                    "bf16".to_string(),
                    fused_dir.display().to_string(),
                    bf16_gguf.display().to_string(),
                ],
                vec![
                    b,
                    "quantize".to_string(),
                    "--backend".to_string(),
                    "skippy-abi".to_string(),
                    bf16_gguf.display().to_string(),
                    quant_gguf.display().to_string(),
                    quant_type.to_string(),
                ],
            )
        }
        ExportBackend::LlamaCpp {
            python_bin,
            convert_script,
            quantize_bin,
        } => (
            vec![
                python_bin.display().to_string(),
                convert_script.display().to_string(),
                fused_dir.display().to_string(),
                "--outfile".to_string(),
                bf16_gguf.display().to_string(),
                "--outtype".to_string(),
                "bf16".to_string(),
            ],
            vec![
                quantize_bin.display().to_string(),
                bf16_gguf.display().to_string(),
                quant_gguf.display().to_string(),
                quant_type.to_string(),
            ],
        ),
    };

    let serve_verify_cmd = vec![
        "mesh-llm".to_string(),
        "serve".to_string(),
        "--local-model-only".to_string(),
        "--model".to_string(),
        quant_gguf.display().to_string(),
        "--ctx-size".to_string(),
        "4096".to_string(),
        "--parallel".to_string(),
        "1".to_string(),
        "--port".to_string(),
        "9338".to_string(),
    ];

    ExportPlan {
        base_model: base_model.to_string(),
        model_revision,
        adapter_dir: adapter_dir.to_path_buf(),
        fused_safetensors_dir: fused_dir,
        bf16_gguf,
        quant_gguf,
        quant_type: quant_type.to_string(),
        convert_cmd,
        quantize_cmd,
        serve_verify_cmd,
    }
}

fn terminate_export_child(mut child: std::process::Child) {
    let pid = child.id();
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    if let Ok(pgid) = i32::try_from(pid)
        && pgid > 1
    {
        // SAFETY: `child` was spawned with `process_group(0)`, so `-pgid` signals its dedicated group.
        unsafe {
            let _ = libc::kill(-pgid, libc::SIGKILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn run_argv_bounded(
    argv: &[String],
    timeout: Duration,
    cancel_flag: &AtomicBool,
) -> Result<(), ExportError> {
    let Some((program, cmd_args)) = argv.split_first() else {
        return Ok(());
    };
    if cancel_flag.load(Ordering::Relaxed) {
        return Err(ExportError::Cancelled {
            program: program.clone(),
        });
    }
    let mut cmd = Command::new(program);
    cmd.args(cmd_args).stdin(Stdio::null());
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
    let mut child = cmd.spawn().map_err(|source| ExportError::Io {
        path: program.clone(),
        source,
    })?;
    let start = Instant::now();
    let status = loop {
        if cancel_flag.load(Ordering::Relaxed) {
            terminate_export_child(child);
            return Err(ExportError::Cancelled {
                program: program.clone(),
            });
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if start.elapsed() >= timeout => {
                terminate_export_child(child);
                return Err(ExportError::TimedOut {
                    program: program.clone(),
                    timeout,
                });
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(source) => {
                terminate_export_child(child);
                return Err(ExportError::Io {
                    path: program.clone(),
                    source,
                });
            }
        }
    };
    if !status.success() {
        return Err(ExportError::CommandFailed {
            program: program.clone(),
            status: status.to_string(),
        });
    }
    Ok(())
}

fn reject_symlinks_in_dir(dir: &Path) -> Result<(), ExportError> {
    if !dir.exists() {
        return Ok(());
    }
    let meta = fs::symlink_metadata(dir).map_err(|source| ExportError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    if meta.file_type().is_symlink() {
        return Err(ExportError::Io {
            path: dir.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "symlinked checkpoint directory is not permitted",
            ),
        });
    }
    for entry in fs::read_dir(dir).map_err(|source| ExportError::Io {
        path: dir.display().to_string(),
        source,
    })? {
        let entry = entry.map_err(|source| ExportError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let ft = entry.file_type().map_err(|source| ExportError::Io {
            path: entry.path().display().to_string(),
            source,
        })?;
        if ft.is_symlink() {
            return Err(ExportError::Io {
                path: entry.path().display().to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "symlinked checkpoint file is not permitted",
                ),
            });
        }
        if ft.is_dir() {
            reject_symlinks_in_dir(&entry.path())?;
        }
    }
    Ok(())
}

fn rewrite_arg_paths(argv: &[String], replacements: &[(&Path, &Path)]) -> Vec<String> {
    argv.iter()
        .map(|arg| {
            for (orig, staged) in replacements {
                if arg == &orig.display().to_string() {
                    return staged.display().to_string();
                }
            }
            arg.clone()
        })
        .collect()
}

/// Run the BF16 conversion + quantization steps in `plan` (assuming `fused_safetensors_dir` exists)
/// and write `artifact-manifest.json`.
///
/// # Errors
///
/// Returns [`ExportError`] if conversion/quantization fails or manifest writing fails.
pub fn execute_quantize_plan(plan: &ExportPlan) -> Result<ArtifactManifest, ExportError> {
    let never_cancel = AtomicBool::new(false);
    execute_quantize_plan_cancellable(plan, Duration::from_secs(3600), &never_cancel)
}

/// Run the BF16 conversion + quantization steps in `plan` with per-step process-group timeout and
/// cooperative cancellation, cleaning up staged files on interruption.
///
/// # Errors
///
/// Returns [`ExportError`] if conversion/quantization fails, times out, is cancelled, or manifest writing fails.
pub fn execute_quantize_plan_cancellable(
    plan: &ExportPlan,
    step_timeout: Duration,
    cancel_flag: &AtomicBool,
) -> Result<ArtifactManifest, ExportError> {
    reject_symlinks_in_dir(&plan.adapter_dir)?;
    reject_symlinks_in_dir(&plan.fused_safetensors_dir)?;
    if let Some(parent) = plan.bf16_gguf.parent() {
        fs::create_dir_all(parent).map_err(|source| ExportError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    if let Some(parent) = plan.quant_gguf.parent() {
        fs::create_dir_all(parent).map_err(|source| ExportError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    let stage_token = Uuid::new_v4();
    let staged_bf16 = plan
        .bf16_gguf
        .with_file_name(format!(".staged-{stage_token}-bf16.gguf"));
    let staged_quant = plan
        .quant_gguf
        .with_file_name(format!(".staged-{stage_token}-quant.gguf"));
    let cleanup_staged = || {
        let _ = fs::remove_file(&staged_bf16);
        let _ = fs::remove_file(&staged_quant);
    };
    let replacements = [
        (plan.bf16_gguf.as_path(), staged_bf16.as_path()),
        (plan.quant_gguf.as_path(), staged_quant.as_path()),
    ];
    let staged_convert = rewrite_arg_paths(&plan.convert_cmd, &replacements);
    let staged_quantize = rewrite_arg_paths(&plan.quantize_cmd, &replacements);

    if let Err(err) = run_argv_bounded(&staged_convert, step_timeout, cancel_flag)
        .and_then(|()| verify_gguf_header(&staged_bf16).map(|_| ()))
        .and_then(|()| run_argv_bounded(&staged_quantize, step_timeout, cancel_flag))
        .and_then(|()| verify_gguf_header(&staged_quant).map(|_| ()))
    {
        cleanup_staged();
        return Err(err);
    }
    if let Err(source) = fs::rename(&staged_bf16, &plan.bf16_gguf) {
        cleanup_staged();
        return Err(ExportError::Io {
            path: plan.bf16_gguf.display().to_string(),
            source,
        });
    }
    if let Err(source) = fs::rename(&staged_quant, &plan.quant_gguf) {
        cleanup_staged();
        return Err(ExportError::Io {
            path: plan.quant_gguf.display().to_string(),
            source,
        });
    }

    let adapter_hashes = hash_directory(&plan.adapter_dir).map_err(|source| ExportError::Io {
        path: plan.adapter_dir.display().to_string(),
        source,
    })?;
    let fused_safetensors_hashes =
        hash_directory(&plan.fused_safetensors_dir).map_err(|source| ExportError::Io {
            path: plan.fused_safetensors_dir.display().to_string(),
            source,
        })?;
    let bf16_gguf_sha256 =
        Some(
            sha256_file(&plan.bf16_gguf).map_err(|source| ExportError::Io {
                path: plan.bf16_gguf.display().to_string(),
                source,
            })?,
        );
    let quant_gguf_sha256 =
        Some(
            sha256_file(&plan.quant_gguf).map_err(|source| ExportError::Io {
                path: plan.quant_gguf.display().to_string(),
                source,
            })?,
        );

    let manifest = ArtifactManifest {
        plan: plan.clone(),
        adapter_hashes,
        fused_safetensors_hashes,
        bf16_gguf_sha256,
        quant_gguf_sha256,
    };
    if let Some(work_dir) = plan.fused_safetensors_dir.parent() {
        let manifest_path = work_dir.join("artifact-manifest.json");
        let mut bytes = serde_json::to_vec_pretty(&manifest)?;
        bytes.push(b'\n');
        write_bytes_atomic(work_dir, &manifest_path, "artifact-manifest", &bytes)?;
    }
    Ok(manifest)
}

/// Active and rollback pointer metadata written during atomic GGUF promotion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotedSlot {
    /// Currently promoted verified GGUF path.
    pub active_gguf: PathBuf,
    /// Whole-file SHA-256 of `active_gguf`.
    pub active_sha256: String,
    /// Previously active GGUF retained for one-step atomic rollback.
    pub previous_gguf: Option<PathBuf>,
}

fn write_bytes_atomic(
    dir: &Path,
    dest_path: &Path,
    prefix: &str,
    payload: &[u8],
) -> Result<(), ExportError> {
    let tmp_path = dir.join(format!(".{prefix}.{}.json.tmp", Uuid::new_v4()));
    let write_and_sync = || -> Result<(), std::io::Error> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(payload)?;
        f.sync_all()?;
        Ok(())
    };
    if let Err(source) = write_and_sync() {
        let _ = fs::remove_file(&tmp_path);
        return Err(ExportError::Io {
            path: tmp_path.display().to_string(),
            source,
        });
    }
    fs::rename(&tmp_path, dest_path).map_err(|source| {
        let _ = fs::remove_file(&tmp_path);
        ExportError::Io {
            path: dest_path.display().to_string(),
            source,
        }
    })?;
    #[cfg(unix)]
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(())
}

fn lock_slot_dir(slot_dir: &Path) -> Result<File, ExportError> {
    let lock_path = slot_dir.join(".slot.lock");
    let lock_file = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|source| ExportError::Io {
            path: lock_path.display().to_string(),
            source,
        })?;
    lock_file.lock().map_err(|source| ExportError::Io {
        path: lock_path.display().to_string(),
        source,
    })?;
    Ok(lock_file)
}

fn write_slot_atomic(
    slot_dir: &Path,
    active_json_path: &Path,
    slot: &PromotedSlot,
) -> Result<(), ExportError> {
    let mut payload = serde_json::to_vec_pretty(slot)?;
    payload.push(b'\n');
    write_bytes_atomic(slot_dir, active_json_path, "active", &payload)
}

/// Promote `candidate_gguf` into `slot_dir/active.json` ONLY when `verdict.decision == Decision::Go`.
///
/// # Errors
///
/// Returns [`ExportError::GateRejected`] if `verdict` is `NO-GO`, or [`ExportError::Io`] on filesystem failure.
pub fn promote_if_go(
    candidate_gguf: impl AsRef<Path>,
    verdict: &GoNoGoVerdict,
    slot_dir: impl AsRef<Path>,
) -> Result<PromotedSlot, ExportError> {
    promote_verified_if_go(candidate_gguf, verdict, None, slot_dir)
}

/// Promote `candidate_gguf` into `slot_dir/active.json` when `verdict.decision == Decision::Go`
/// and (when `expected_sha256` is `Some`) `candidate_gguf`'s SHA-256 matches `expected_sha256`.
///
/// # Errors
///
/// Returns [`ExportError::GateRejected`], [`ExportError::DigestMismatch`], [`ExportError::InvalidGguf`],
/// or [`ExportError::Io`].
pub fn promote_verified_if_go(
    candidate_gguf: impl AsRef<Path>,
    verdict: &GoNoGoVerdict,
    expected_sha256: Option<&str>,
    slot_dir: impl AsRef<Path>,
) -> Result<PromotedSlot, ExportError> {
    let candidate_gguf = candidate_gguf.as_ref();
    let slot_dir = slot_dir.as_ref();
    if verdict.decision != Decision::Go {
        return Err(ExportError::GateRejected);
    }
    let _header = verify_gguf_header(candidate_gguf)?;
    let canonical_candidate =
        fs::canonicalize(candidate_gguf).map_err(|source| ExportError::Io {
            path: candidate_gguf.display().to_string(),
            source,
        })?;
    let active_sha256 = sha256_file(&canonical_candidate).map_err(|source| ExportError::Io {
        path: canonical_candidate.display().to_string(),
        source,
    })?;
    if let Some(exp) = expected_sha256
        && !exp.eq_ignore_ascii_case(&active_sha256)
    {
        return Err(ExportError::DigestMismatch {
            expected: exp.to_string(),
            actual: active_sha256,
        });
    }

    fs::create_dir_all(slot_dir).map_err(|source| ExportError::Io {
        path: slot_dir.display().to_string(),
        source,
    })?;
    let _slot_lock = lock_slot_dir(slot_dir)?;

    let active_json_path = slot_dir.join("active.json");
    let previous = if active_json_path.is_file() {
        let raw = fs::read_to_string(&active_json_path).map_err(|source| ExportError::Io {
            path: active_json_path.display().to_string(),
            source,
        })?;
        let old: PromotedSlot = serde_json::from_str(&raw)?;
        let old_was_canonical = old.active_gguf == canonical_candidate;
        let old_active = fs::canonicalize(&old.active_gguf).unwrap_or(old.active_gguf);
        if old_active == canonical_candidate {
            if old_was_canonical && old.active_sha256 == active_sha256 {
                return Ok(PromotedSlot {
                    active_gguf: canonical_candidate,
                    active_sha256,
                    previous_gguf: old.previous_gguf,
                });
            }
            old.previous_gguf
        } else {
            Some(old_active)
        }
    } else {
        None
    };

    let slot = PromotedSlot {
        active_gguf: canonical_candidate,
        active_sha256,
        previous_gguf: previous,
    };

    write_slot_atomic(slot_dir, &active_json_path, &slot)?;
    Ok(slot)
}

/// Atomically roll `slot_dir/active.json` back to `previous_gguf`.
///
/// # Errors
///
/// Returns [`ExportError::NoRollbackTarget`] if there is no previous model recorded.
pub fn rollback_promotion(slot_dir: impl AsRef<Path>) -> Result<PromotedSlot, ExportError> {
    let slot_dir = slot_dir.as_ref();
    let active_json_path = slot_dir.join("active.json");
    if !active_json_path.is_file() {
        return Err(ExportError::Io {
            path: active_json_path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "active.json not found in slot directory",
            ),
        });
    }
    let _slot_lock = lock_slot_dir(slot_dir)?;
    let raw = fs::read_to_string(&active_json_path).map_err(|source| ExportError::Io {
        path: active_json_path.display().to_string(),
        source,
    })?;
    let current: PromotedSlot = serde_json::from_str(&raw)?;
    let Some(prev) = current.previous_gguf else {
        return Err(ExportError::NoRollbackTarget(
            slot_dir.display().to_string(),
        ));
    };
    let _header = verify_gguf_header(&prev)?;
    let active_sha256 = sha256_file(&prev).map_err(|source| ExportError::Io {
        path: prev.display().to_string(),
        source,
    })?;
    let restored = PromotedSlot {
        active_gguf: prev,
        active_sha256,
        previous_gguf: None,
    };
    write_slot_atomic(slot_dir, &active_json_path, &restored)?;
    Ok(restored)
}

/// Inspection snapshot of a promotion slot directory (`active.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotedSlotStatus {
    /// Promotion slot directory inspected.
    pub slot_dir: PathBuf,
    /// Whether `active.json` exists and points to a promoted GGUF.
    pub has_active: bool,
    /// Active promoted GGUF path, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_gguf: Option<PathBuf>,
    /// Recorded SHA-256 of `active_gguf`, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_sha256: Option<String>,
    /// Whether `active_gguf` currently exists on disk as a regular file.
    pub active_file_exists: bool,
    /// Size of `active_gguf` in bytes when present on disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_file_bytes: Option<u64>,
    /// `Some(true)`/`Some(false)` when whole-file SHA-256 verification was requested; `None` when skipped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_sha256_verified: Option<bool>,
    /// Recorded rollback target path, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_gguf: Option<PathBuf>,
    /// Whether a rollback target is recorded and currently exists on disk.
    pub rollback_available: bool,
}

const MAX_ACTIVE_SLOT_JSON_BYTES: u64 = 1024 * 1024;

fn open_regular_readonly_nofollow(path: &Path) -> Result<(File, fs::Metadata), ExportError> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(ExportError::Io {
            path: path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing symlinked slot file",
            ),
        });
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = opts.open(path).map_err(|source| ExportError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let meta = file.metadata().map_err(|source| ExportError::Io {
        path: path.display().to_string(),
        source,
    })?;
    if !meta.file_type().is_file() {
        return Err(ExportError::Io {
            path: path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing non-regular slot file",
            ),
        });
    }
    Ok((file, meta))
}

fn read_slot_active_json(slot_dir: &Path) -> Result<Option<PromotedSlot>, ExportError> {
    let lock_path = slot_dir.join(".slot.lock");
    let _shared_lock = match File::open(&lock_path) {
        Ok(lock_file) => {
            lock_file.lock_shared().map_err(|source| ExportError::Io {
                path: lock_path.display().to_string(),
                source,
            })?;
            Some(lock_file)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(source) => {
            return Err(ExportError::Io {
                path: lock_path.display().to_string(),
                source,
            });
        }
    };
    let active_json_path = slot_dir.join("active.json");
    let (file, meta) = match open_regular_readonly_nofollow(&active_json_path) {
        Ok(pair) => pair,
        Err(ExportError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(err) => return Err(err),
    };
    if meta.len() > MAX_ACTIVE_SLOT_JSON_BYTES {
        return Err(ExportError::Io {
            path: active_json_path.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "active.json exceeds 1 MiB limit",
            ),
        });
    }
    let mut raw = String::new();
    file.take(MAX_ACTIVE_SLOT_JSON_BYTES)
        .read_to_string(&mut raw)
        .map_err(|source| ExportError::Io {
            path: active_json_path.display().to_string(),
            source,
        })?;
    let slot: PromotedSlot = serde_json::from_str(&raw)?;
    Ok(Some(slot))
}

/// Inspect `slot_dir/active.json` (optionally verifying whole-file SHA-256 of `active_gguf`).
///
/// # Errors
///
/// Returns [`ExportError`] if `active.json` exists but cannot be read or parsed.
pub fn inspect_promoted_slot(
    slot_dir: impl AsRef<Path>,
    verify_sha256: bool,
) -> Result<PromotedSlotStatus, ExportError> {
    let slot_dir = slot_dir.as_ref();
    let Some(slot) = read_slot_active_json(slot_dir)? else {
        return Ok(PromotedSlotStatus {
            slot_dir: slot_dir.to_path_buf(),
            has_active: false,
            active_gguf: None,
            active_sha256: None,
            active_file_exists: false,
            active_file_bytes: None,
            active_sha256_verified: None,
            previous_gguf: None,
            rollback_available: false,
        });
    };
    let (active_file_exists, active_file_bytes, active_sha256_verified) =
        match open_regular_readonly_nofollow(&slot.active_gguf) {
            Ok((mut file, meta)) => {
                let verified = if verify_sha256 {
                    Some(
                        distill_core::sha256_reader(&mut file)
                            .is_ok_and(|actual| actual.eq_ignore_ascii_case(&slot.active_sha256)),
                    )
                } else {
                    None
                };
                (true, Some(meta.len()), verified)
            }
            Err(_) => (false, None, verify_sha256.then_some(false)),
        };
    let rollback_available = slot
        .previous_gguf
        .as_ref()
        .is_some_and(|p| open_regular_readonly_nofollow(p).is_ok());
    Ok(PromotedSlotStatus {
        slot_dir: slot_dir.to_path_buf(),
        has_active: true,
        active_gguf: Some(slot.active_gguf),
        active_sha256: Some(slot.active_sha256),
        active_file_exists,
        active_file_bytes,
        active_sha256_verified,
        previous_gguf: slot.previous_gguf,
        rollback_available,
    })
}
