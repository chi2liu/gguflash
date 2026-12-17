# Validation

GGUFlash promises that scheduling never changes the output. The regression gate (`dev/tests/engine/regress.sh`) is what keeps the promise; it must pass before any change to the engine is merged.

## What the gate compares

`regress.sh eq` runs a *new* binary against *reference* binaries (the engines of the previous release) on the same inputs and compares generated tokens byte for byte:

| check | inputs | pass condition |
|---|---|---|
| plain greedy | first 10 prompts of MT-Bench, HumanEval, GSM8K (30), 256 tokens, `--ctx 2048` | new == reference, 30/30 |
| speculative greedy (`--mode dflash`) | same 30 | new == reference, 30/30 |
| sampled, plain and speculative | same 30, `--temp 0.7 --top-p 0.95 --seed 5` | new == reference, 30/30 each |
| speculative == plain, inside the new binary | the 30 greedy and the 30 sampled runs | 30/30 each |
| batch B=4 | `--mode batch -B 4`, `GGUFLASH_VERIFY=1` | rows equal the reference; `VERIFY OK` (every row equals its single-sequence run) |
| long prompts | 8B 6.3K tokens; 27B 11K and 30K; 35B 2.7K; plain and speculative, 128 tokens | new == reference; new speculative == new plain |
| teacher-forced agreement with llama.cpp | `--check` with reference continuations (8B: 96 tokens, 27B: 48 / 96, 35B: 128) | identical `CHECK agree a/b` line |

`regress.sh speed` compares plain decode speed (best of three runs) and the mean speculative speed over the first 20 prompts of each dataset.

For the 27B family the comparison with the *reference binary* is informational only (see "The 27B rounding change"); its pass conditions are the new binary's own invariants: speculative == plain (greedy and sampled), batch `VERIFY OK`, long-prompt speculative == plain, and `--check` agreement with llama.cpp at the same rate as before.

### Data layout (`GF_DATA`)

```
models/Qwen3-8B-Q4_K_M.gguf   models27/Qwen3.8-27B-UD-Q4_K_M.gguf   models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
dflash_run/{draft_df,draft27,draft36}.{bin,manifest}       # install/export_draft.py output
bench_data/{list8,list,list36}_{mt,he,gsm}.txt             # per-dataset lists of prompt-id files (80 prompts), chat-templated
q8_*_ids.txt q27_*_ids.txt q36_*_ids.txt                   # long and mid-length prompts; q8ref_*, q27ref_*, q36ref_* are llama.cpp reference continuations
```

Prompt-id files and reference continuations are produced with `dev/benchmarks/make_bench_prompts*.py` and `dev/tests/engine/make_*refs.*` (they need a llama.cpp `llama-server`).
Environment: `GF_DATA`, `GF_NEW` (binary under test), `GF_REF8` / `GF_REF27` / `GF_REF36` (reference binaries, optional per family), `GF_OUT` (scratch), `GF_GPU`.

## The 27B rounding change

Consolidation made the Gated-DeltaNet recurrence and fold kernels use one explicit-fma formulation (`dot4x` / `upd4x`) for both hybrid families. The 35B engine already used it; the old 27B kernels
left `a*b + c` to the compiler, which fused it differently in different kernels. Result:

* 8B and 35B: byte-identical to the previous binaries (all rows above PASS).
* 27B: different rounding in the recurrence, so free-running outputs diverge from the previous binary after some tokens (5 of 30 greedy prompts identical, 256 tokens). Reproducing the old contraction exactly is not possible (it depends on the compiler's choices per kernel); a variant study (`a*b+c` formulated four ways) found
  the closest (10 of 12 prompts identical to the old binary) and the 35B form (2 of 12). The explicit 35B form was kept for both families because it is deterministic by construction and is the form the 35B family was validated with.
* What did not change: speculative == plain on every prompt (greedy and sampled), `VERIFY OK`, and agreement with llama.cpp. Teacher-forced `--check` over 13 reference continuations (1,686 tokens):

| | agreeing tokens |
|---|---|
| previous 27B binary | 1,684 / 1,686 (99.88%) |
| unified binary | 1,681 / 1,686 (99.70%) |

(the three extra disagreements are near-ties of the two best logits; per file: chat1 192 → 190, m1 95 → 94 of 96, the other eleven files identical.)

## Results of this release (H100 80 GB, sm_90)

Summary of the final gate run on the unified binary (reference: the previous per-model binaries):

| family | result |
|---|---|
| 8B | 12 / 12 PASS, all byte-identical (greedy, sampled, plain, speculative, batch B=4, 6.3K prompt, `--check` 96/96 on two prompts); speculative == plain 30/30 greedy and 30/30 sampled |
| 35B-A3B | 13 / 13 PASS, byte-identical, batch `VERIFY OK`, 2.7K prompt, `--check` 128/128 and 125/128 (equal to the reference) |
| 27B | new-binary invariants 5 / 5 PASS: speculative == plain 30/30 greedy and 30/30 sampled, batch B=4 `VERIFY OK`, 11K and 30K prompts speculative == plain; reference comparison informational: identical to the previous binary for 5 / 30 greedy prompts, 1 / 30 sampled, 3 / 4 batch rows, both long prompts (128 tokens); `--check` 48/48 and 94/96 |
| speed (same GPU, back to back) | plain 333.3 vs 333.0 (8B), 111.2 vs 110.9 (27B), 331.9 vs 331.6 (35B); speculative mean over 60 prompts 937 vs 935, 333.2 vs 333.3, 729 vs 738 (-1.2%) — all within 2% |
| paper benchmark (240 runs per cell, 3 models x 3 datasets) | speculative == plain in 2,160 / 2,160 runs; means in [performance.md](performance.md) |

### sm_120 (RTX PRO 6000 Blackwell, CUDA 13.0)

`make ARCH=sm_120` builds (about 12 s with `-j4`). Smoke run (4 MT-Bench prompts per family, 128 tokens, `--ctx 2048`): speculative == plain 4/4 for 8B, 27B and 35B-A3B.
 Also on that card: the 35B prefill gate byte-identical with the wgmma and FGEMM2 paths (67/67 x 6) and the chunked-GDN gate passing (speculative == plain 66/66, first token of the long prompts unchanged, `--check` agreement unchanged).
 Its shared memory per block is 99 KB, so the FGEMM2 route-group count falls back to the next configuration that fits; the kernels that need more than that (the Hopper wgmma ones) are not in an sm_120 build at all.
 The full gate was run on sm_90.

## Feature gates

| feature | gate | result |
|---|---|---|
| fused-dequant MoE expert GEMMs | `prefill_gate.sh` vs the previous binary: 62 benchmark prompts >= 128 tokens + 945 / 1,891 / 2,699 / 5,999 / 10,999-token prompts, greedy and sampled, plain and speculative (192 tokens); `regress.sh eq 36` | 67/67 byte-identical in all six comparisons (also with `GGUFLASH_FGEMM=0`); regress 13/13 |

| 35B-A3B serve mode | engine level (`dev/tests/server/test_engine_equal.py`, serve vs CLI plain, `GGUFLASH_NOBIGPF=1`): 35B MT/HE sampled, GSM greedy, 27B HE sampled; HTTP: prefix cache, tools; regress eq 8/27/36 and prefill gate vs the previous binary | 6/6 identical in each run; prefix repeat cached 5,537/5,538 tokens, prefill 0.510 s -> 0.004 s, identical answer; tools ALL OK; regress 12/12, 5/5 (27B old==new 30/30 as well), 13/13; prefill gate 67/67 x 6 |

With the default big prefill, serve differs from the CLI for prompts >= 128 tokens in sampled streams (serve checkpoints one token before the prompt end, so the last prompt token goes through the int8 decode path rather than the fp16 prefill path); this is the documented prefill-path difference, not a serve bug.

| lanes (CLI) | every lane == plain decoding of the same prompt; 60 prompts (20 per dataset), L = 1, 2, 4, 8 greedy and L = 4 sampled, 8B / 27B / 35B-A3B; regress eq 8/27/36 and prefill gate vs the serve binary | 60/60 in all 15 runs; regress 12/12, 5/5, 13/13; prefill gate 67/67 x 6 |
| lanes serve | engine level, 8 concurrent requests on 3 lanes vs CLI plain (`GGUFLASH_NOBIGPF=1`), greedy and sampled, three families; HTTP (`test_lanes.py`: seeded and mixed concurrent streams, cancellation, late join, more requests than lanes; tools; prefix cache) with `--lanes auto` on 27B and 35B-A3B | 8/8 in all six runs; HTTP ALL OK. Found and fixed: the first token of a sampled request was taken greedily (the prefill graphs now switch to the request's parameters) |

| KV abstraction, contiguous (refactor) | regress eq 8/27/36 and prefill gate vs the lanes binary | 12/12, 5/5, 13/13; 67/67 x 6 (byte-identical) |
| paged KV (`--kv-paged`) | `kv_gate.sh`: same binary with / without `--kv-paged`: 30 prompts greedy + sampled, plain + speculative; batch B=4 (+VERIFY); lanes L=4; long prompts; `--check` | byte-identical everywhere: 8B 10/10, 27B 13/13, 35B-A3B 11/11 |
| paged int8 KV | `kv_gate.sh` with `GF_KVBASE="--kv q8"` (paged q8 vs contiguous q8) | byte-identical: 8B 10/10, 35B-A3B 11/11, 27B 13/13 |
| int8 KV (`--kv q8`) | `kv_q8_quality.sh`: q8 speculative == q8 plain (60 prompts); `--check` agreement f16 vs q8; free-running agreement with f16 (informational); plain speed | spec == plain 60/60 (8B, 27B, 35B-A3B); check f16 / q8: 8B 96/96 / 96/96 and 96/96 / 95/96, 27B 48/48 / 48/48, 16/16 / 16/16, 94/96 / 94/96, 35B-A3B 128/128 / 128/128, 125/128 / 125/128; free-running identical to f16 11/60, 12/60, 8/60 (divergence at near-ties, as documented for the q8 format); plain decode 342.7 -> 358.5 (8B), 111.0 -> 115.1 (27B), 331.6 -> 338.3 (35B-A3B) tok/s |
| KV options in serve mode | engine level (serve vs CLI plain, sampled, `GGUFLASH_NOBIGPF=1`, with and without 3 lanes) for `--kv q8`, `--kv-paged`, both; HTTP prefix cache (27B) with `--kv-paged` and with `--kv q8` | 6/6 in all 18 runs (3 families x {q8, paged, paged+q8} x {single request, 3 lanes}); HTTP: repeat answer identical, cached 5,537 / 5,538 tokens with both options |

| DFlash2 candidate selector (`GGUFLASH_SELECTOR=1`) | `selector_gate.sh`: speculative == plain on 60 prompts greedy, 20 sampled, lanes L=4; regress eq 27/36 with the selector off vs the previous binary | 27B and 35B-A3B: 60/60, 20/20, 60/60; regress 13/13 (35B), 5/5 (27B) |

| image input | text-only: regress eq 27 / 36 and prefill gate vs the selector binary; tower embeddings vs llama.cpp (libmtmd) dumps; end-to-end vs llama-server --mmproj (`dev/tests/vision/vqa_test.py`, 10 image/question pairs); teacher-forced (`vqa_teacher.py`, 48 tokens x 10 pairs); serve `GENV` (`test_serve_vision.py`); HTTP `image_url` (`test_http_vision.py`, 27B) | text-only byte-identical (5/5 with old==new 30/30, 13/13, 67/67 x 6); tower cosine mean 0.99992-0.99999 (27B), 0.9998 (35B-A3B); answers identical to llama.cpp 7/10 (27B) and 3/10 (35B-A3B), speculative == plain 10/10 for both; teacher-forced argmax agreement 437/440 (27B), 367/378 (35B-A3B, all near-ties); serve and HTTP: all checks pass (prefix cache 317/318 tokens on a repeated image request) |

| Hugging Face loader (dense family) | `hf_gate.sh` with the BF16 Qwen3-8B checkpoint and llama-quantize outputs of it | on-load Q4_K_M 399/399 tensors bit-identical (100.0000% of bytes); Q8_0 398/398 bit-identical (token embedding stored as Q6_K by design); speculative == plain 20/20 greedy and 20/20 sampled for both modes; HF -> Q4_K_M decodes exactly like the llama-quantized GGUF on the 2.1K prompt |

| `GGUFLASH_PF_INT8_MOE=1` option | default path byte-identical to the previous binary (prefill gate 67/67 x 6); with the option: speculative == plain 67/67 greedy and sampled; `--check` m2 / m4 / long unchanged (127, 128, 125 /128); first token of the 2.7K prompt 271 (= the decode-arithmetic small path; the default prefill gives 440) | as expected; outputs differ from the default prefill (27/67 greedy identical), prefill 9,124-10,865 tok/s vs 14,597-19,178 (slower, hence off) |

| FGEMM2 + wgmma MoE prefill (sm_90a build) | prefill gate vs the previous binary, default (wgmma) and `GGUFLASH_WGMMA=0` (FGEMM2); regress eq 8 / 27 / 36 (the whole binary is now sm_90a); builds for sm_80 / sm_89 / sm_120 | byte-identical: 67/67 x 6 for both paths, regress 12/12, 5/5 (old==new 30/30 everywhere), 13/13; other targets compile (FGEMM2 at run time) |

| chunked GDN prefill (default on) | `chunk_gdn_gate.sh` (same binary with / without `GGUFLASH_GDN_CHUNK=0`); regress eq 27 / 36 vs the wgmma binary (new-binary invariants) | speculative == plain 124/124 (27B) and 66/66 (35B-A3B), greedy and sampled, on the >= 128-token benchmark prompts + long prompts; first token of the long prompts identical to the sequential form 3/3 and 4/4; `--check` through the big prefill, sequential -> chunked: 27B m1 95 -> 95, m2 96 -> 96, m4 96 -> 94, long 63 -> 64, xl 48 -> 48, xxl 16 -> 16; 35B-A3B m2 127 -> 128, m4 128 -> 128, long 125 -> 125; batch VERIFY OK and long-prompt speculative == plain on both; outputs differ from the sequential prefill where a near-tie flips (27B 78/124 greedy identical, 35B-A3B 37/66), as expected for an fp32 reassociation |

## Other tests

| | |
|---|---|
| `python3 -m unittest discover -s dev/tests/install -t .` | launcher helpers, no GPU |
| `dev/tests/engine/*.sh` | the older ad-hoc regressions (llama.cpp references, lossless checks, long context, sampling equality) in script form |
| `dev/tests/server/` | HTTP / serve-mode tests (prefix cache, cancel, tools, engine equality); need a running server or engine |
| `dev/tools/similarity_scan.py` | mechanical similarity scan used for the provenance statement in the README |

## pip wheel

Release check of `gguflash-0.1.0-py3-none-manylinux_2_31_x86_64.whl` (28.1 MB; built on Ubuntu 20.04 / glibc 2.31 with CUDA 12.6 and 13.0, `make wheel`).
Each host: a fresh virtual environment, `pip install nvidia-cublas-cu12 [nvidia-cublas]` and the wheel, `gguflash check`, `gguflash run` on three prompts
(MT-Bench-style, explanation, GSM8K-style; 256 tokens, greedy) and one `gguflash serve` chat completion. Local GGUFs and exported drafts.

| GPU | driver (CUDA) | build chosen | model | speculative == plain | plain / speculative tok/s | serve |
|---|---|---|---|---|---|---|
| H100 80 GB (sm_90) | 580 (13.0) | cu13 | Qwen3.6-35B-A3B UD-Q4_K_M | 3 / 3 | 330 / 434–902 | ok |
| A100 80 GB (sm_80) | 550 (12.4) | cu12 (cu13 installed, rejected: driver < 580) | Qwen3.8-27B UD-Q4_K_M | 3 / 3 | 67 / 137–316 | ok |
| RTX PRO 6000 (sm_120) | 580 (13.0) | cu13 | Qwen3.6-35B-A3B UD-Q4_K_M | 3 / 3 | 265 / 392–803 | ok |
| RTX PRO 6000 (sm_120) | 580 (13.0) | cu13 | Qwen3-8B Q4_K_M | 3 / 3 | 254 / 461–1516 | ok |
| L4 (sm_89) | 535 (12.2) | cu12 | (install and `gguflash check` only: engine starts, shared libraries resolve) | not run | not run | not run |

The L4 GPU was busy with other work for the whole check window, so no model was run there; driver 535 is covered for start-up only.
Also checked: `GGUFLASH_CUDA=cu12` on H100 (35B-A3B, identical outputs) and on RTX PRO 6000 (8B through PTX JIT of the compute_90 code: identical outputs,
about 4 s extra on the first start, then cached); the download path on H100 (`gguflash serve --model unsloth/Qwen3-8B-GGUF:Q4_K_M` into an empty
Hugging Face cache: GGUF and `z-lab/Qwen3-8B-DFlash-b16` downloaded, the exported draft byte-identical to the one used by the regression gate, one chat
completion answered; a later `gguflash run` with `HF_HUB_OFFLINE=1` resolved the repo id from the cache). The numpy draft exporter reproduces the
earlier torch exports byte for byte (8B, 27B draft and the 27B candidate selector).
