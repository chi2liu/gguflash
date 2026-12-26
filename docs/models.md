# Models

GGUFlash runs seven model families. The family is taken from the GGUF's `general.architecture`; nothing is configured by hand.

| target | architecture | what it is | draft (speculative decoding) |
|---|---|---|---|
| Qwen3-8B | `qwen3` | 36-layer dense transformer, GQA 32/8 | `z-lab/Qwen3-8B-DFlash-b16` (DFlash, 16-token blocks, MIT) |
| Qwen3.8-27B | `qwen35` | 64-layer hybrid: Gated-DeltaNet (GDN) layers, every 4th layer full attention (GQA 24/4, head dim 256) | `incoai/Qwen3.8-27B-DFlash2` (DFlash2, 5 layers, 5 taps, 8-token blocks, Apache-2.0) |
| Qwen3.6-35B-A3B | `qwen35moe` | 40-layer hybrid MoE (256 experts, 8 active + a shared expert): 30 GDN + 10 full-attention layers (GQA 16/2) | `incoai/Qwen3.6-35B-A3B-DFlash2` (DFlash2, 6 layers, 8 taps, 8-token blocks, Apache-2.0) |
| Muse-Glimmer-1.5-30B | `muse-glimmer` | 52-layer attention transformer (GQA 32/2, head dim 128, SwiGLU 19968): 39 sliding-window (2048) + 13 full-attention layers | `meta-models/Muse-Glimmer-1.5-30B-assistant` (DFlash2, 5 layers, 5 taps, 16-token blocks, Apache-2.0) |
| Qwen4-35B-A3B | `qwen4exp` | 40-layer hybrid MoE (20.5B-param Layer-1 PLE, 4-stream DSV4 Hyper-Connections, 30 GDN + 10 QSA sparse-attention layers, 256 experts + shared expert) | `incoai/Qwen4-35B-A3B-DFlash2` (DFlash2, 5 layers, 5 taps, 8-token blocks, Apache-2.0) |
| Inkling-2-Mini | `inkling2_loop` | 26B looped MoE (24 physical layers = 6 prelude + 12 core × 3 passes + 6 coda = 48 visits; 5:1 SWA-1024 / full relative-position attention, 4-tap short convolutions, 128 SiTU experts, rank-64 loop controllers, 6-visit block attention residuals) | `incoai/Inkling-2-Mini-DFlash2` (DFlash2, 5 layers, 4 taps, 8-token blocks, sparse `top_k=16` selector, Apache-2.0) |
| DeepSeek-V4.1-Flash | `deepseek41` | 40-layer multi-GPU TP=4/TP=8 MoE (384 routed + 1 shared expert, top-8, 4-stream mHC, MLA + KV compression + Lightning Indexer sparse attention, L1/L14 Engram PLE) | [`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf) (DSpark, 4-layer MoE draft, 5-token blocks) |

Targets are used as GGUF files, for example `unsloth/Qwen3-8B-GGUF`, `unsloth/Qwen3.8-27B-GGUF`, `unsloth/Qwen3.6-35B-A3B-GGUF`, `unsloth/Qwen4-35B-A3B-GGUF`, `meta-models/Muse-Glimmer-1.5-30B-GGUF` and `unsloth/Inkling-2-Mini-GGUF`.
The measured quantisations are `Q4_K_M` (8B), `UD-Q4_K_M` (27B, 35B-A3B, Qwen4-35B-A3B, Inkling-2-Mini) and `INT4-Q4_K` (Muse-30B).

Supported GGUF tensor types: Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS (used natively), IQ4_NL (used natively for PLE embeddings or converted to Q8_0 at load), Q3_K and IQ3_S (converted to Q6_K at load),
F16 / F32 for the small tensors. Other types are rejected with an error that names the tensor.
The `deepseek41` engine uses a unified 16-format INT8 tensor-core `QMat` backend supporting `Q8_0`, `MXFP4`, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `Q1_0` and `BF16` natively (covering `UD-Q2_K_XL`, `UD-IQ2_XXS`, `UD-IQ1_S`, `UD-IQ1_M`, `GSQ-RCO IQ2_XXS/IQ1_M/IQ1_S`, `UD-Q3_K_XL`, `UD-Q4_K_XL`), plus `Q8_0`/`Q6_K`/`Q5_K`/`Q4_K` token embeddings, `Q5_K`/`Q8_0`/`IQ4_NL`/`Q6_K` Engram PLE tables (GPU HBM or zero-copy pinned CPU memory via `--ple-cpu`), and external Engram GGUF overlays (`--ple`).

The mapping target -> draft lives in [`install/families.py`](../install/families.py) and `install/suggested-models.tsv`. Model weights and draft
weights keep their own licenses and are never redistributed by this repository (see `THIRD_PARTY_NOTICES`).

The DFlash2 drafts also carry a candidate selector (hidden projection + predecessor / successor codebooks). `gguflash serve` / `run --draft auto` exports
`<draft prefix>sel.{bin,manifest}` automatically whenever the checkpoint has `candidate_selector.*` tensors (or run `python3 -m install.export_draft --kind selector DRAFT_DIR <draft prefix>sel`).
Muse, Qwen4-35B-A3B and Inkling-2-Mini enable the selector by default when `<draft prefix>sel.manifest` is present (`GGUFLASH_SELECTOR=0` forces argmax; Inkling-2-Mini also uses the sparse `top_k=16` candidate head); on Qwen3.8-27B and Qwen3.6-35B-A3B pass `GGUFLASH_SELECTOR=1`.

## Hugging Face checkpoints (dense family)

`gguflash -m <Qwen3 checkpoint directory>` reads `config.json` and the `*.safetensors` (BF16 / F16 / F32) and quantizes on load with ggml's reference quantizers
(`runtime/engine/hf/ggml_quant_ref.inc`, MIT): `GGUFLASH_HF_QUANT=q4km` reproduces llama-quantize's Q4_K_M bit for bit, `q8` (default) gives Q8_0 with a Q6_K embedding.
Tokenization in the server still needs a GGUF of the model (a vocab-only GGUF is enough).

## Image input

Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen4-35B-A3B, Muse-Glimmer-1.5-30B and Inkling-2-Mini accept images through their vision towers: pass the `mmproj` GGUF of the model repository with `--mmproj`
(engine) or `python3 -m server --mmproj` (HTTP `image_url` parts; data URLs, local files under `--image-root`). Single still images; sides are resized to
multiples of 32 for Qwen (at most `--max-image-pixels`, default 1,048,576), multiples of 28 for Muse (27-layer RoPE-2D ViT with 2×2 patch merger, up to 4,096 merged tokens), and multiples of 40 for Inkling-2-Mini (23-layer RoPE-2D ViT with patch 20 and 2×2 patch merger). Text-only prompts are unaffected. Not with `--lanes`.

## Memory (H100 80 GB, context 2048)

| model | plain | speculative |
|---|---|---|
| Qwen3-8B | 6.3 GiB | 8.3 GiB |
| Qwen3.8-27B | 21.9 GiB | 25.3 GiB |
| Qwen3.6-35B-A3B | 22.0 GiB | 22.8 GiB |
| Muse-Glimmer-1.5-30B | 17.7 GiB | 23.0 GiB |
| Inkling-2-Mini | 17.5 GiB | 18.2 GiB |
| Qwen4-35B-A3B (host-mapped PLE, <48 GiB GPUs) | 28.4 GiB | 28.9 GiB |
| Qwen4-35B-A3B (all-HBM, 80 GB GPUs) | 39.1 GiB | 39.6 GiB |
| DeepSeek-V4.1-Flash UD-Q2_K_XL (TP=8 `--ple-gpu`, 8× H100, ctx 16384) | 44.7 GiB / GPU | 44.7 GiB / GPU |
| DeepSeek-V4.1-Flash UD-Q2_K_XL (TP=4 `--ple-cpu`, 4× H100, ctx 16384) | 54.2 GiB / GPU | 54.2 GiB / GPU |
| DeepSeek-V4.1-Flash UD-IQ2_XXS (TP=4 `--ple-cpu`, 4× H100, ctx 16384) | 46.0 GiB / GPU | 46.0 GiB / GPU |
| DeepSeek-V4.1-Flash UD-IQ1_S (TP=4 `--ple-cpu` / `--ple-gpu`, 4× H100) | 39.8 / 65.4 GiB / GPU | 39.8 / 65.4 GiB / GPU |
| DeepSeek-V4.1-Flash GSQ-RCO IQ2_XXS (TP=4 `--ple-cpu --ple`, 4× H100) | 41.1 GiB / GPU | 41.1 GiB / GPU |

A 24 GB card runs Qwen3-8B, Inkling-2-Mini, Qwen3.6-35B-A3B and Muse-Glimmer-1.5-30B in speculative mode at `--ctx 2048`, and Qwen3.8-27B in plain mode; a 32 GB card also runs Qwen4-35B-A3B in speculative mode via automatic zero-copy PLE host mapping (`GGUFLASH_PLE_MAPPED`).

## Known limits

* Single-GPU families (`qwen3`, `qwen35`, `qwen35moe`, `muse-glimmer`, `qwen4exp`, `inkling2_loop`) use one GPU per process; `deepseek41` runs multi-GPU NVLink P2P tensor parallelism (`--tp 4` or `--tp 8`).
* Images: single still images (no video); not with `--lanes`; `tool_choice` cannot be combined with images.
* Hugging Face checkpoints only for the dense family (BF16 / F16 / F32 sources); no pre-quantized AWQ / GPTQ / FP8 checkpoints.
* Server: no `logprobs`, no `n > 1`, no authentication or TLS (keep it on 127.0.0.1 or behind a proxy), no Anthropic Messages / Responses / JSON-Schema output;
  tokenization uses a CPU `llama-server` sidecar.
* Tuned and fully validated on H100 (sm_90); sm_120 is validated with smoke tests; other targets build and fall back to portable kernels.
