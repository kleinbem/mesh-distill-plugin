# Contributing

This project is active `v0.x` work in progress (see [Mesh-LLM/mesh-llm#2575](https://github.com/Mesh-LLM/mesh-llm/issues/2575)). Before starting on a schema change, new plugin operation, or larger refactor, open an issue to align on scope first.

## Prerequisites

- Rust stable (`edition = "2024"`, MSRV `1.99`) with `rustfmt` and `clippy`.
- Python 3.11+ (CI tests on 3.12) and `jq` on `PATH` for the execution-verified Python and `jq` grader tests (SQLite is compiled in via bundled `rusqlite`).
- Optional: `nix develop` provides the pinned Rust, `cargo-deny`, Python, and `jq` toolchain.

## Local checks before opening a PR

Run the workspace preflight, test suite, and rustdoc check:

```bash
cargo xtask preflight
cargo test --workspace --locked
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace --locked
```

`cargo xtask preflight` checks `Cargo.toml`/`plugin.toml` version sync (`check-versions`), the 2,000 LoC file cap (`check-loc`), `cargo fmt`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `ruff` (when installed), and `cargo deny --locked check` (when installed).

If you touch benchmark suites or verifiers, verify the reference solutions:

```bash
for suite in \
  benchmarks/gate0/prompts/fleet_sql_tasks.jsonl \
  benchmarks/gate0/prompts/jq_exec_tasks.jsonl \
  benchmarks/gate0/prompts/exec_tasks.jsonl; do
  cargo run --locked -p distill-plugin -- verify-suite --tasks "$suite"
done
```

If you touch `workers/` or `benchmarks/gate0/`, run the Python checks:

```bash
ruff check workers benchmarks/gate0/src benchmarks/gate0/tests
ruff format --check workers benchmarks/gate0/src benchmarks/gate0/tests
python -m pip install "benchmarks/gate0[typecheck]"
(cd benchmarks/gate0 && pyright && mypy src)
pyright workers
PYTHONPATH=benchmarks/gate0/src python -m unittest discover -s benchmarks/gate0/tests -v
```

## CI / GitHub Actions

Pull requests run [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and [`.github/workflows/fleet-lint.yaml`](.github/workflows/fleet-lint.yaml):

| Job | What it checks | Local command |
| --- | --- | --- |
| `Rust` (Linux x86_64/ARM64, macOS ARM64, Windows x64/ARM64) | `fmt`, `clippy -D warnings`, `test`, `build`, plus `cargo-deny`, `check-versions`, `check-loc`, `cargo doc -D warnings`, and `verify-suite` on Linux | `cargo xtask preflight && cargo test --workspace --locked && RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace --locked` |
| `Python` | `ruff check`, `ruff format --check`, `pyright`, `mypy`, `unittest` | See Python commands above |
| `fleet-lint` | `gitleaks`, external closing-keyword gate, `actionlint`/`zizmor`, `markdownlint`, `yamllint`, `ruff`, `osv-scanner`, `dependabot-coverage` | Runs automatically in CI |

## Code and schema conventions

- **Workspace lints ([`Cargo.toml`](Cargo.toml)):** `clippy::pedantic`, `missing_docs`, `unreachable_pub`, `unwrap_used`, `undocumented_unsafe_blocks`, and `allow_attributes` are enforced with `-D warnings` in CI. Avoid `.unwrap()` outside tests, use `#[expect(..., reason = "...")]` instead of `#[allow(...)]`, and document every `unsafe` block with a `// SAFETY:` comment.
- **File size cap:** Tracked Rust and Python source files under `crates/`, `xtask/`, `workers/`, and `benchmarks/gate0/{src,tests}/` must stay at or below 2,000 lines (`cargo xtask check-loc`).
- **Report backward compatibility:** Keep serialized evaluation report types (`EvalReport`, `SplitSummary`, `GradedTaskResult`, `GoNoGoVerdict`) backward-compatible with published eval JSON reports (for example via `#[serde(default)]`).
- **Dependencies:** New crates must satisfy [`deny.toml`](deny.toml) (licenses and advisories) and `osv-scanner`.
- **External issue/PR links:** Reference other repositories as `Owner/repo#N` prefixed with `upstream:` or `tracking:` rather than GitHub closing keywords, so squash-merges do not auto-close upstream issues.

## Commit messages and pull requests

- Fork the repository and open a pull request against `main`.
- Pull requests are squash-merged, so the PR title becomes the commit subject on `main`. Use clear, user-focused titles; Conventional Commit prefixes (`feat:`, `fix:`, `docs:`, `test:`) are welcome but not enforced.
- First-time fork pull requests require maintainer approval before GitHub Actions runs.
- Keep pull requests focused on one logical change and include tests covering the new or fixed behaviour.
- All contributions are licensed under [Apache-2.0](LICENSE).
