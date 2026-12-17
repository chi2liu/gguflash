# Models

GGUFlash runs three model families. The family is taken from the GGUF's `general.architecture`; nothing is configured by hand.

| target | architecture | what it is | draft (speculative decoding) |
|---|---|---|---|
| Qwen3-8B | `qwen3` | 36-layer dense transformer, GQA 32/8 | `z-lab/Qwen3-8B-DFlash-b16` (DFlash, 16-token blocks, MIT) |
| Qwen3.8-27B | `qwen35` | 64-layer hybrid: Gated-DeltaNet (GDN) layers, every 4th layer full attention (GQA 24/4, head dim 256) | `incoai/Qwen3.8-27B-DFlash2` (DFlash2, 5 layers, 5 taps, 8-token blocks, Apache-2.0) |
| Qwen3.6-35B-A3B | `qwen35moe` | 40-layer hybrid MoE (256 experts, 8 active + a shared expert): 30 GDN + 10 full-attention layers (GQA 16/2) | `incoai/Qwen3.6-35B-A3B-DFlash2` (DFlash2, 6 layers, 8 taps, 8-token blocks, Apache-2.0) |

Targets are used as GGUF files, for example `unsloth/Qwen3-8B-GGUF`, `unsloth/Qwen3.8-27B-GGUF`, `unsloth/Qwen3.6-35B-A3B-GGUF`. The measured quantisation
is `Q4_K_M` (`UD-Q4_K_M` for the two larger models).

Supported GGUF tensor types: Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS (used natively), IQ4_NL (converted to Q8_0 at load), Q3_K and IQ3_S (converted to Q6_K at load),
F16 / F32 for the small tensors. Other types are rejected with an error that names the tensor.

The mapping target -> draft lives in [`install/families.py`](../install/families.py) and `install/suggested-models.tsv`. Model weights and draft
weights keep their own licenses and are never redistributed by this repository (see `THIRD_PARTY_NOTICES`).

The DFlash2 drafts also carry a candidate selector (hidden projection + predecessor / successor codebooks). Export it with
`python3 -m install.export_draft --kind selector DRAFT_DIR <draft prefix>sel` and run with `GGUFLASH_SELECTOR=1`: the draft chain then follows the selector's
best edge instead of the argmax, which raises tokens per cycle by about 5% (output unchanged).

## Hugging Face checkpoints (dense family)

`gguflash -m <Qwen3 checkpoint directory>` reads `config.json` and the `*.safetensors` (BF16 / F16 / F32) and quantizes on load with ggml's reference quantizers
(`runtime/engine/hf/ggml_quant_ref.inc`, MIT): `GGUFLASH_HF_QUANT=q4km` reproduces llama-quantize's Q4_K_M bit for bit, `q8` (default) gives Q8_0 with a Q6_K embedding.
Tokenization in the server still needs a GGUF of the model (a vocab-only GGUF is enough).

## Image input

Qwen3.8-27B and Qwen3.6-35B-A3B accept images through their Qwen3-VL style vision tower: pass the F16 `mmproj` GGUF of the model repository with `--mmproj`
(engine) or `python3 -m server --mmproj` (HTTP `image_url` parts; data URLs, local files under `--image-root`). Single still images; sides are resized to
multiples of 32 (at most `--max-image-pixels`, default 1,048,576). Text-only prompts are unaffected. Not with `--lanes`.

## Memory (H100 80 GB, context 2048)

| model | plain | speculative |
|---|---|---|
| Qwen3-8B | 6.3 GiB | 8.3 GiB |
| Qwen3.8-27B | 21.9 GiB | 25.3 GiB |
| Qwen3.6-35B-A3B | 22.0 GiB | 22.8 GiB |

A 23 GB card (L4) runs the 8B model with every feature and the 27B model in plain mode only.

## Known limits

* One GPU per process (no tensor parallelism); scale out with one process per GPU.
* Images: single still images (no video); not with `--lanes`; `tool_choice` cannot be combined with images.
* Hugging Face checkpoints only for the dense family (BF16 / F16 / F32 sources); no pre-quantized AWQ / GPTQ / FP8 checkpoints.
* Server: no `logprobs`, no `n > 1`, no authentication or TLS (keep it on 127.0.0.1 or behind a proxy), no Anthropic Messages / Responses / JSON-Schema output;
  tokenization uses a CPU `llama-server` sidecar.
* Tuned and fully validated on H100 (sm_90); sm_120 is validated with smoke tests; other targets build and fall back to portable kernels.
