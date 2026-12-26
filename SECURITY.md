# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities through GitHub's private vulnerability
reporting on this repository: **Security tab -> Report a vulnerability**.

Please do not open public issues for security vulnerabilities, and do not
disclose details publicly until the maintainers have investigated and released
a fix.

## What to Include

- A description of the issue and its potential impact
- Steps to reproduce, or a proof of concept
- The affected version(s) or commit(s)
- Any suggested mitigation, if you have one

## Scope

This policy covers the `mesh-distill` Rust plugin and CLI crates, the Python
training worker scripts, and packaged release archives. Vulnerabilities in the
Mesh-LLM host or mesh protocol should be reported to
[Mesh-LLM/mesh-llm](https://github.com/Mesh-LLM/mesh-llm/security/advisories/new).
Vulnerabilities in third-party dependencies should be reported to the upstream
project.

## What to Expect

Reports are handled through GitHub's private advisory thread, where the
maintainers can investigate, discuss, and coordinate a fix directly.
Maintainers may credit reporters in the release notes when a fix ships; let
them know if you prefer to remain anonymous.
