# GGUFlash

English | [简体中文](README.zh-CN.md)

![GGUFlash](docs/assets/banner.svg)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](#requirements)
[![Platform: Linux / NVIDIA](https://img.shields.io/badge/platform-Linux%20%7C%20NVIDIA-76b900.svg)](#requirements)
[![CUDA: sm_80+](https://img.shields.io/badge/CUDA-sm__80%2B-76b900.svg)](#requirements)
[![Paper: COLING 2027 demo](https://img.shields.io/badge/paper-COLING%202027%20demo-blueviolet.svg)](#citation)

**GGUFlash is a fast, lossless inference engine for quantized GGUF models on NVIDIA GPUs.** It reads the same GGUF files as `llama.cpp` — no conversion —
and breaks the memory-bandwidth limit of single-stream decoding with speculative decoding whose output is **byte-identical** to plain decoding: up to
**9.9× faster than `llama.cpp` plain** (and **2.02–2.34× faster than `llama.cpp + DFlash 2`** across every model and dataset) on one H100.

GGUFlash covers most of the top models on the [OpenEvals Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) — from multi-GPU `DeepSeek-V4.1-Flash` (`#1 UD-Q2_K_XL`, `#3 UD-IQ2_XXS`, `#4 UD-IQ1_S`, `#6 GSQ-RCO IQ2_XXS`, plus `UD-IQ1_M`/`UD-Q3_K_XL`/`UD-Q4_K_XL` via `TP=4`/`TP=8` NVLink P2P + DSpark + zero-copy CPU Engram) down to single-GPU leaders Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3.8-27B, Muse-Glimmer-1.5-30B and Inkling-2-Mini (with DFlash 2 block-diffusion drafts behind an OpenAI-compatible server with prefix caching, image input and concurrent requests). Speed is the only thing speculation changes.

## Highlights

- 🏆 **Covers most top models on the [OpenEvals Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard).** Native lossless support for 4 of the top 6 overall leaderboard entries (`DeepSeek-V4.1-Flash` `#1 UD-Q2_K_XL`, `#3 UD-IQ2_XXS`, `#4 UD-IQ1_S`, `#6 GSQ-RCO IQ2_XXS`, running **6.5–7.4× faster** than leaderboard `2× H200` `llama.cpp` numbers on `4× H100` and up to **9.1×** on `8× H100`), alongside leading single-GPU models (`Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`, `Qwen3.8-27B`, `Muse-Glimmer-1.5-30B`, `Inkling-2-Mini`).
- 🔥 **Up to 9.9× faster than `llama.cpp`, output unchanged.** **2.02–2.34× faster than `llama.cpp` running the same DFlash 2 draft checkpoints**
  (over 2× across every model and dataset), and **2.6–9.9×** faster than its plain decoding (439–1,113 tok/s across 26B–35B models). Plain decoding alone is already 1.26–1.44× `llama.cpp` on an H100.
- 🎯 **Byte-identical speculation, checked on every run.** In 3,600 of 3,600 H100 benchmark runs across five model families, speculative decoding produced
  exactly the tokens of plain decoding — greedy and sampled, on prompts up to 30K tokens. No quality trade-off, no approximation.
- ⚡ **Fast prefill** on identical token sequences (Qwen3.6-35B-A3B: 18–26K vs 5.1–7.9K tok/s; Qwen4-35B-A3B: up to 18.3K tok/s; Qwen3.8-27B: 6.2–6.7K vs 2.0–2.7K; Muse-Glimmer-1.5-30B: up to 4.1K tok/s; Inkling-2-Mini: up to 1.59K tok/s across 48 looped visits).
- 🧩 **Built for the models that are hard to accelerate.** Gated-DeltaNet hybrids, Per-Layer Embedding + 4-stream DSV4 Hyper-Connections + QSA sparse attention, 24L→48V looped MoE with 4-tap short convolutions and block attention residuals, 128/256-expert MoE, and sliding-window + full-attention
  hybrids: state tapes and deterministic verify/fold kernels ensure a rejected draft costs nothing to undo and nothing to recompute.
- 📦 **Your existing GGUF files.** Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS and IQ4_NL for single-GPU families, plus a unified 16-format INT8 tensor-core `QMat` backend for `DeepSeek-V4.1-Flash` (`Q8_0`, `MXFP4`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ3_XXS/S`, `IQ2_XXS/XS/S`, `IQ1_S/M`, `Q1_0`, `BF16` — covering `UD-Q2_K_XL`, `UD-IQ2_XXS`, `UD-IQ1_S`, `GSQ-RCO IQ2_XXS`). Nothing to convert.
- 🚀 **One command, no compiler.** `pip install gguflash` — the wheel carries prebuilt CUDA engines and pulls cuBLAS from NVIDIA's own wheel.
- 🖥️ **A production server, not just a kernel.** OpenAI-compatible API, prefix cache, image input, concurrent speculative lanes, paged and int8 KV cache.
- 💻 **Runs on the GPUs you already have.** H100, H200, A100, A10, L4, L40S, RTX 30/40/50 series and RTX PRO 6000 — every `sm_80+` NVIDIA GPU.

## Performance

![Single-stream decode throughput on NVIDIA H100](docs/assets/benchmark-decode.svg)

![Normalized decode speedup on NVIDIA H100](docs/assets/benchmark-speedup.svg)

Decode speed in tokens/s, **H100, release benchmark**: 80 MT-Bench / HumanEval / GSM8K prompts per dataset, each run three times, 256 new tokens, greedy.
Baseline `llama.cpp` (`-fa on -ngl 99`; commit f5100a8 for Qwen3.6/3.8, 5c9cd37 for Muse, 20dfac5 for Qwen4 and Inkling-2-Mini) with its own DFlash 2 speculation using the same draft checkpoints.

| Model | Dataset | llama.cpp | llama.cpp + DFlash 2 | GGUFlash plain | GGUFlash speculative | vs llama.cpp + DFlash 2 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B | MT-Bench | 87.9 | 230 | 110.9 | **500** | **2.17×** |
| | HumanEval | 87.8 | 250 | 110.4 | **551** | **2.20×** |
| | GSM8K | 86.2 | 296 | 110.9 | **603** | **2.04×** |
| Qwen3.6-35B-A3B | MT-Bench | 242.9 | 434 | 331.8 | **944** | **2.17×** |
| | HumanEval | 242.7 | 487 | 332.2 | **1,058** | **2.17×** |
| | GSM8K | 242.4 | 506 | 331.2 | **1,113** | **2.20×** |
| Muse-Glimmer-1.5-30B | MT-Bench | 91.2 | 282 | 129.8 | **631** | **2.24×** |
| | HumanEval | 92.2 | 400 | 129.6 | **909** | **2.27×** |
| | GSM8K | 92.6 | 431 | 130.0 | **878** | **2.04×** |
| Qwen4-35B-A3B | MT-Bench | 169.0 | 208 | 235.4 | **439** | **2.11×** |
| | HumanEval | 168.6 | 269 | 234.6 | **624** | **2.32×** |
| | GSM8K | 169.2 | 300 | 236.2 | **607** | **2.02×** |
| Inkling-2-Mini | MT-Bench | 128.9 | 198 | 182.0 | **449** | **2.27×** |
| | HumanEval | 128.7 | 230 | 181.3 | **537** | **2.34×** |
| | GSM8K | 127.6 | 235 | 183.4 | **543** | **2.31×** |

### Multi-GPU DeepSeek-V4.1-Flash (`8× H100` & `4× H100` — OpenEvals Local LLM Leaderboard #1 / #3 / #4 / #6)

Same-machine comparison against `llama.cpp` (`525dba5`, CUDA 13.0 `sm_90a`, `-fa on -ngl 999 -sm layer`; best DSpark setting `n_max=3, pmin=0.1`) on identical 18 MT-Bench / HumanEval / GSM8K token-ID prompts (`n=256`, greedy). Every GGUFlash configuration is **18/18 256-token bit-exact** between plain and DSpark (`90/90` pairs total, `23,040/23,040` tokens), and `--ple-cpu` saves `25.6–31.5 GiB/GPU` with only `0.4–1.4%` latency overhead (bit-exact with `--ple-gpu`).

| Quantization | GPUs & PLE | VRAM / GPU | llama.cpp plain | llama.cpp + DSpark (best) | GGUFlash plain | GGUFlash + DSpark | vs llama.cpp plain | vs llama.cpp + DSpark |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `UD-Q2_K_XL` (312 GiB) | 8× H100 (`--ple-gpu`) | 44.7 GiB | 67.0 *(tensor: 33.2)* | 107.4 *(n_max=5: 103.7)* | 109.6 | **306.3** *(peak 406.4)* | **4.57×** | **2.85×** |
| `UD-Q2_K_XL` (312 GiB) | 4× H100 (`--ple-cpu`) | 54.2 GiB | 69.4 *(tensor: 47.9)* | 112.3 *(n_max=5: 108.5)* | 105.8 | **248.5** *(peak 327.5)* | **3.58×** | **2.21×** |
| `UD-IQ2_XXS` (280 GiB) | 4× H100 (`--ple-cpu`) | 46.0 GiB | 71.6 | 113.4 *(n_max=5: 106.4)* | 103.9 | **233.5** *(peak 322.1)* | **3.26×** | **2.06×** |
| `UD-IQ1_S` (217 GiB) | 4× H100 (`--ple-gpu` / `--ple-cpu`) | 65.4 / 39.8 GiB | 78.7 *(tensor: 49.7)* | 117.5 *(n_max=5: 112.2)* | 106.3 / 105.9 | **237.9 / 234.5** | **3.02× / 2.98×** | **2.03× / 2.00×** |
| `GSQ-RCO IQ2_XXS` (233 GiB) | 4× H100 (`--ple-cpu --ple`) | 41.1 GiB | 76.5 | 119.6 *(n_max=5: 112.6)* | 104.8 | **235.6** *(peak 344.6)* | **3.08×** | **1.97×** |

Prefill, H100, one prompt, best of 3. Both engines read the same token sequences:

| Model | 945 | 2,699 | 5,999 | 10,999 | 29,999 |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 6.66 | 6.60 | 6.56 | 6.20 | 5.07 |
| Qwen3.6-35B-A3B | 18.2 | 26.2 | 25.9 | 25.5 | — |
| Muse-Glimmer-1.5-30B | 4.13 | 3.08 | 2.60 | 2.22 | 1.51 |
| Qwen4-35B-A3B | 14.3 | 12.8 | 7.87 | 6.68 | 5.29 |
| Inkling-2-Mini | 1.59 | 1.50 | 1.42 | 1.31 | 0.99 |

thousand tokens/s. Also measured on an A100 and an RTX PRO 6000, with byte-identical outputs there too: speculative GGUFlash is
1.26–1.34× (27B) and 1.81–1.86× (35B-A3B) faster than `llama.cpp` + DFlash 2 on the A100, and 1.00–1.07× and 1.33–1.34× on the RTX PRO 6000.
Confidence intervals, ranges and the full protocol: [docs/performance.md](docs/performance.md).

## Quick start

```bash
pip install gguflash
gguflash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
```

The first run downloads the GGUF into the Hugging Face cache and the matching DFlash 2 draft, converts the draft once into `~/.cache/gguflash`, and serves
on `http://127.0.0.1:8000`. Later starts reuse both. Nothing is compiled.

Once it prints `listening on http://127.0.0.1:8000`, ask it something from another terminal:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
       "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]}'
```

Point any OpenAI-compatible chat UI or SDK at `http://127.0.0.1:8000/v1`. Press Ctrl+C to stop the server.

### Requirements

Linux x86_64 with glibc 2.28 or newer (Ubuntu 20.04+, Debian 10+, RHEL / Rocky / Alma 8+), Python 3.9+, an NVIDIA GPU with compute capability 8.0 or newer (A100, A10, RTX 30/40/50
series, L4, L40S, H100, H200, RTX PRO 6000) and a driver ≥ 525. On Blackwell GPUs (driver ≥ 580) install `pip install "gguflash[cu13]"` for the native
sm_120 build. `gguflash check` prints the GPU, the driver, the engine build it picked and where cuBLAS was found.

## Models

GGUFlash picks the matching DFlash 2 draft for each model below automatically.

| Model | GGUF | DFlash 2 draft | Vision projector |
| --- | --- | --- | --- |
| Qwen3.8-27B | [`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) | [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2/tree/main) | [`mmproj-F16.gguf`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) |
| Qwen3.6-35B-A3B | [`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | [`incoai/Qwen3.6-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2/tree/main) | [`mmproj-F16.gguf`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/main) | [`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/main) | [`mmproj-BF16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/main) | [`mmproj-BF16.gguf`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) |
| DeepSeek-V4.1-Flash (`TP=4`/`8`) | [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main) · [`ISTA-DASLab GSQ-RCO`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/main) | [`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf) (DSpark) | — |

Use `--model OWNER/REPO:VARIANT` to select a GGUF variant. The family is read from the GGUF header, so other quantisations of these models work too
(see [docs/models.md](docs/models.md)). For image input add `--mmproj`, which needs `pip install "gguflash[vision]"`:

```bash
gguflash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M --mmproj unsloth/Qwen3.8-27B-GGUF:mmproj-F16
```

To serve local files offline, point GGUFlash at a GGUF file and an exported draft:

```bash
python3 -m gguflash.install.export_draft --kind dflash2 /models/Qwen3.8-27B-DFlash2 /models/drafts/qwen3.8-27b   # once
gguflash serve --model /models/Qwen3.8-27B-UD-Q4_K_M.gguf --draft /models/drafts/qwen3.8-27b \
  --mmproj /models/mmproj-F16.gguf
```

For multi-GPU `DeepSeek-V4.1-Flash` (compiled directly with `make`), run `gguflash` with `--tp 8 --ple-gpu` on `8× H100` or `--tp 4 --ple-cpu` on `4× H100` (add `--ple <Engram.gguf>` for split-Engram checkpoints such as `GSQ-RCO`):

```bash
./gguflash -m DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf --df dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --tp 8 --ple-gpu --mode compare --list prompts.txt -n 256 --pmin 0.1
./gguflash -m DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf --ple DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --df dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf --tp 4 --ple-cpu --mode compare --list prompts.txt -n 256 --pmin 0.1
```

Local paths never touch the network. Drafts are downloaded from their authors' repositories and are never redistributed here.

## Use the API

OpenAI Chat Completions and Completions with streaming, tool calls (incremental, `tool_choice`), `reasoning_content`, stop strings, seeds, usage with
cached tokens, and `image_url` parts (with `--mmproj`):

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen", "stream": true,
       "messages": [{"role": "user", "content": "Write a haiku about GPUs."}]}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
print(client.chat.completions.create(model="qwen", messages=[{"role": "user", "content": "Hello"}]).choices[0].message.content)
```

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`. Field reference: [docs/api.md](docs/api.md).

## Settings

The main `gguflash serve` options (all of them: [docs/server.md](docs/server.md); engine flags and `GGUFLASH_*` switches: [docs/flags.md](docs/flags.md)):

| Option | Default | |
|---|---|---|
| `--model` | required | GGUF file, or `OWNER/REPO:VARIANT` to download |
| `--draft` | `auto` | exported draft prefix, or `auto` to fetch and export the matching one |
| `--host`, `--port` | `127.0.0.1`, `8000` | listen address (keep it local or behind an authenticating proxy) |
| `--ctx` | `auto` | context tokens; `auto` plans from free GPU memory (up to `--max-ctx`, 32768) |
| `--cache-mb` | `6144` | prefix cache: multi-turn chats do not re-prefill |
| `--gpu` | `0` | one process per GPU; scale out behind a load balancer |
| `--lanes` | `0` | concurrent requests decoded together with speculation (`auto`: per-model cap) |
| `--mmproj` | off | image input (27B, 35B-A3B, Qwen4-35B-A3B, Muse-30B, Inkling-2-Mini) |
| `--engine-arg` | | engine flag passed through, e.g. `--engine-arg=--kv --engine-arg=q8` (int8 KV), `--engine-arg=--kv-paged` |

Other commands: `gguflash run --model ... --prompt TEXT` (one prompt, plain and speculative side by side with an equality check), `gguflash bench`
(throughput), `gguflash check` (environment report, or a teacher-forced comparison with `--ids` / `--check`).

## Design

Weights are repacked at load into the register layout of the int8 tensor-core instructions, activations are quantised by the kernel that produces them, and
every reduction has a fixed order that does not depend on batch size, so a row's result is the same whether it decodes alone or as one of sixty-four
verified rows. A draft proposes a block of tokens, the target verifies the whole block in one pass, and the recurrent (Gated-DeltaNet) layers keep a tape of
per-row states that is folded into the committed state with the same fused arithmetic. That is why speculation changes speed and nothing else.
[docs/internals.md](docs/internals.md) explains the pieces.

## News

- **2026-12** — Speculative decoding kernel & tree-verification wave across all single-GPU families (`Qwen3.8-27B`, `Qwen3.6-35B-A3B`, `Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`, `Inkling-2-Mini`, `Qwen3-8B`): adaptive tree + lookup DFlash 2 drafting, fused multi-row quantized verify/draft GEMV, zero-copy CUDA Graphs and fused recurrent/MoE/loop kernels push every model and dataset past **2× `llama.cpp + DFlash 2`** (**2.02–2.34×** across all 15/15 cells of the 5 26B–35B families, up to **1,113 tok/s** on `Qwen3.6-35B-A3B` and **9.9×** `llama.cpp` plain on `Muse-Glimmer-1.5-30B`, with 100% bit-exact greedy & multi-seed sampled parity).
- **2026-12** — Added multi-GPU `DeepSeek-V4.1-Flash` (`deepseek41`) support (`TP=4`/`TP=8` NVLink P2P, 40-layer 384+1 MoE, 4-stream mHC, MLA + KV compression + Lightning Indexer, L1/L14 Engram PLE with zero-copy pinned CPU mode `--ple-cpu` and external `--ple` GGUF overlay, unified 16-format INT8 tensor-core `QMat` covering `UD-Q2_K_XL`, `UD-IQ2_XXS`, `UD-IQ1_S`, `GSQ-RCO IQ2_XXS`, and DSpark 5-token speculation with full CUDA Graphs): up to **306.3 tok/s** on `8× H100` (**4.57×** `llama.cpp` plain, **2.85×** `llama.cpp + DSpark`) and **233.5–248.5 tok/s** on `4× H100` (**2.98–3.58×** `llama.cpp` plain, **1.97–2.21×** `llama.cpp + DSpark`), `90/90` bit-exact.
- **2026-12** — Added full `Inkling-2-Mini` (`inkling2_loop`) support (24-layer → 48-visit looped MoE with 5:1 SWA-1024 / full relative-position attention, 4-tap short convolutions, 128 SiTU experts, rank-64 loop message controllers, 6-visit block attention residuals, DFlash 2 + sparse `top_k=16` selector + adaptive margin truncation, vision tower, lanes, paged and int8 KV cache; fits in 18.2 GiB VRAM): up to 408 tok/s and 1.77× `llama.cpp` + DFlash 2 on H100.
- **2026-12** — Added full `Qwen4-35B-A3B` (`qwen4exp`) support (20.5B-param Per-Layer Embedding with automatic zero-copy host mapping on <48 GiB GPUs, 4-stream DSV4 Hyper-Connections, 30 GDN + 10 QSA sparse-attention layers, 256-expert MoE, DFlash 2 + candidate selector, vision tower, lanes, paged and int8 KV cache): up to 567 tok/s and 2.11× `llama.cpp` + DFlash 2 on H100.
- **2026-12** — Added full `Muse-Glimmer-1.5-30B` support (DFlash 2 speculation with candidate selector, sliding-window + full attention, vision tower, lanes, paged and int8 KV cache): up to 710 tok/s and 7.7× `llama.cpp` plain on H100.
- **2026-12** — GGUFlash 0.1.1: `gguflash bench` / `gguflash check` pass engine flags such as `--mode` through unchanged.
- **2026-12** — GGUFlash 0.1.0: initial release with DFlash 2 speculation, paged and int8 KV cache, vision input, and an OpenAI-compatible
  server. Release notes: [docs/release-notes/0.1.0.md](docs/release-notes/0.1.0.md).

## Citation

If GGUFlash helps your research, please cite the system demonstration paper:

```bibtex
@inproceedings{gguflash2027,
  title     = {{GGUFlash}: Lossless Speculative Decoding for Quantized {GGUF} Models on {CUDA}},
  author    = {{The GGUFlash authors}},
  booktitle = {Proceedings of the 32nd International Conference on Computational Linguistics (COLING 2027), System Demonstrations},
  year      = {2027},
  url       = {https://github.com/chi2liu/gguflash}
}
```

## References

GGUFlash builds on publicly released work — the draft checkpoints it uses, and the design it follows:

- **Splash** — the local Apple-silicon engine whose design GGUFlash follows on CUDA. <https://github.com/incoai/splash>
- **DFlash** — block-diffusion speculative decoding: <https://github.com/z-lab/dflash>
- **DFlash 2** (Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen4-35B-A3B, Muse-Glimmer-1.5-30B and Inkling-2-Mini drafts) — [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) · [`incoai/Qwen3.6-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2) · [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) · [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) · [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
- **DSpark** (DeepSeek-V4.1-Flash draft) — [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf)
- **Models** — [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) · [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) · [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) · [Inkling-2-Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) · [DeepSeek-V4.1-Flash (Unsloth)](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) · [DeepSeek-V4.1-Flash (GSQ-RCO)](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
- **Baseline** — `llama.cpp` (commit f5100a8), MIT: <https://github.com/ggml-org/llama.cpp>

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers the build, the regression gates and what a pull request should carry. For security
reports, see [SECURITY.md](SECURITY.md).

- [Documentation](docs/README.md): models, server, API, engine flags, internals, validation, performance.
- [Building from source and packaging](docs/package.md): `make`, the release wheel, deployment.
- Issues: `https://github.com/chi2liu/gguflash/issues`

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 The GGUFlash authors.

GGUFlash uses ggml lookup tables and GGUF layouts from `llama.cpp` (MIT), and its wheel ships a CPU-only `llama.cpp` `llama-server` as the tokenizer. Model
and draft weights are downloaded from their authors' repositories and keep their own licenses. See [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
