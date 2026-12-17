# Security

## Reporting a vulnerability

Please report suspected vulnerabilities privately to the maintainers (contact address: to be added by the project owners) rather than in a public issue. Include the version or commit, the command line, and a minimal reproduction. We will acknowledge within a few days.

## Threat model of this release

* The HTTP server has **no authentication** and no TLS. Keep it on `127.0.0.1` (the default) or put it behind a reverse proxy that authenticates. `--api-key`, CORS allow-lists and Unix-socket listening are not available (see `docs/server.md`).
* Models are loaded from GGUF files and draft checkpoints. Treat them as untrusted input from the engine's point of view: the loaders validate tensor types and sizes, but only open files you trust. Draft export (`install/export_draft.py`) reads safetensors, which cannot execute code.
* The server starts two child processes (the engine and a `llama-server` sidecar) with the command line it was given. It never executes anything taken from a request.
* The code-execution tools under `dev/tools/` (HumanEval accuracy) run generated code only inside a throw-away Docker container without network.
