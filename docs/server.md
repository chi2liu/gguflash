# Server

`python3 -m server` (started for you by `python3 -m install serve`) is an OpenAI-compatible HTTP front end in front of the engine's persistent
`--mode serve` process. It is written in Python with the standard library only.

```
python3 -m install serve --model Qwen3.8-27B-UD-Q4_K_M.gguf --draft ./drafts/qwen3.8-27b --port 8000
python3 -m server        --model Qwen3.8-27B-UD-Q4_K_M.gguf --draft ./drafts/qwen3.8-27b --engine ./gguflash --llama-server llama-server
```

What runs: the engine process (model, draft and caches stay on the GPU; requests are streamed as token ids), and a CPU-only `llama-server` used only as a
tokenizer / chat-template sidecar (`/apply-template`, `/tokenize`, `/detokenize`; it never touches the GPU and needs about the weight size in host memory).
Serving a model whose GGUF is not supported by that sidecar's llama.cpp build is not possible.

## Modules

| file | role |
|---|---|
| `frontend.py` | routing, `/v1/completions`, `/v1/chat/completions`, SSE, usage, tool choice |
| `backend.py` | engine process, JSON-lines protocol (`GEN`, `CANCEL`, `QUIT`), one generation at a time |
| `tokenization.py` | the CPU sidecar |
| `output.py` | reasoning / content / tool-call splitting (streaming-safe), incremental tool-call deltas, stop strings |
| `serve_options.py` | command line |
| `runtime.py` | start-up, signals, shutdown |
| `common.py` | stop token ids per family, logging |
| `images.py` | image parts: loading, EXIF, resize to multiples of 32 (Qwen), 28 (Muse) or 40 (Inkling-2-Mini), raw RGB for the engine (needs Pillow) |

## Options

| option | default | |
|---|---|---|
| `--model FILE.gguf` | required | target model |
| `--draft DIR` | required | exported draft (`install/export_draft.py`, or downloaded and exported automatically by `install serve --draft auto`) |
| `--family 8\|27\|36\|muse\|qwen4\|inkling` | detected | |
| `--engine PATH` | `$GGUFLASH_BIN`, else `gguflash` (the launcher passes the build it chose) | engine binary |
| `--llama-server PATH` | `$LLAMA_SERVER`, else the bundled one (pip install), else `llama-server` | tokenizer sidecar |
| `--host`, `--port` | `127.0.0.1`, `8000` | listen address |
| `--ctx auto\|N`, `--max-ctx N` | `auto`, 32768 | context length (auto: sized from free GPU memory) |
| `--cache-mb N` | 6144 | prefix-cache budget (multi-turn chats do not re-prefill) |
| `--gpu I` | `$CUDA_VISIBLE_DEVICES` or 0 | |
| `--default-temperature T` | 0.7 | used when a request has none |
| `--lanes N\|auto` | 0 | concurrent requests batched with speculation (auto: 8B 2, 27B 4, 35B-A3B 3, Muse-30B 4, Qwen4-35B-A3B 3, Inkling-2-Mini 4 lanes); further requests wait |
| `--mmproj FILE`, `--max-image-pixels N`, `--image-root DIR` | off, 1,048,576, none | image input (qwen35 / qwen35moe / muse / qwen4exp / inkling2_loop) |
| `--engine-arg X` | | extra engine flag (repeatable), e.g. `--engine-arg=--kv --engine-arg=q8` |
| `--served-model-name NAME` | file name | |

## Status

| feature | state |
|---|---|
| `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` | available for all six families |
| streaming, tool calls (incremental, `tool_choice`), `reasoning_content`, thinking off, stop strings, seed, usage with cached tokens, cancel on disconnect | available |
| prefix cache | available |
| `--api-key`, CORS allow-list, `--host unix:PATH` | not available: keep the server on `127.0.0.1` or behind an authenticating proxy |
| Anthropic Messages, OpenAI Responses, JSON-Schema constrained output, built-in chat page | not available |
| concurrent requests (`--lanes`) | available |
| serving without a draft, in-engine tokenizer, `/metrics`, graceful drain, `logprobs`, `n > 1` | not available |
| `gguflash serve --model OWNER/REPO:VARIANT` auto-download | available (`install/hub.py`; checked with the pip wheel, see [validate.md](validate.md#pip-wheel)); a cached repo id resolves offline |
| image input (`image_url`, `--mmproj`) | available for qwen35, qwen35moe, muse, qwen4exp and inkling2_loop (not with `--lanes`) |
| KV options (`--engine-arg=--kv --engine-arg=q8`, `--engine-arg=--kv-paged`) | available |

One process serves one GPU. For several GPUs run one process per device (`CUDA_VISIBLE_DEVICES=i`, different ports) behind a load balancer.
