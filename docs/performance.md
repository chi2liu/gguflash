# Performance

![Single-stream decode throughput on NVIDIA H100](assets/benchmark-decode.svg)

![Normalized decode speedup on NVIDIA H100](assets/benchmark-speedup.svg)

![Concurrent speculative lanes and GPU memory footprint](assets/benchmark-scaling.svg)

## Protocol

One NVIDIA H100 80 GB (CUDA 13.0 toolkit), Qwen3-8B Q4_K_M, Qwen3.8-27B UD-Q4_K_M, Qwen3.6-35B-A3B UD-Q4_K_M, Qwen4-35B-A3B UD-Q4_K_M, Muse-Glimmer-1.5-30B INT4-Q4_K and Inkling-2-Mini UD-Q4_K_M GGUF files. The first 80 prompts of MT-Bench, HumanEval and GSM8K, each in the model's own chat template
(8B: thinking off; 27B, 35B-A3B, Qwen4-35B-A3B, Muse-30B and Inkling-2-Mini: thinking on). Greedy decoding, 256 new tokens, `--ctx 2048`; every prompt is run three times, so each cell is 240 runs. Decode speed excludes prefill. Reproduce with
`dev/benchmarks/paper_bench_{8b,27b,36}.sh`, `analyze_bench.py` and `analyze_ci.py` (`GF_DATA`, `GF_BIN`, `GF_GPU`, `GF_BENCH_OUT`).

## Results of the released binary (this release)

Mean tokens/s over 240 runs (± standard deviation over runs), H100, 256 new tokens, `--ctx 2048`. Every speculative run produced exactly the tokens of the plain run
(240/240 per cell, both chains).

| model | chain | MT-Bench | HumanEval | GSM8K | tokens / cycle |
|---|---|---|---|---|---|
| Qwen3-8B plain | | 343.1 ± 7.7 | 337.2 ± 5.3 | 342.1 ± 2.0 | |
| Qwen3-8B spec | DFlash + lookup (default) | 1125.7 ± 551.5 | 2025.5 ± 401.3 | 1436.5 ± 253.6 | 4.44 / 8.29 / 5.96 |
| Qwen3.8-27B plain | | 110.9 ± 0.5 | 110.4 ± 0.4 | 110.9 ± 0.2 | |
| Qwen3.8-27B spec | DFlash 2 tree + lookup (default) | 500.2 ± 144.1 | 550.5 ± 84.4 | 602.5 ± 113.4 | 4.57 / 5.06 / 5.73 |
| Qwen3.6-35B-A3B plain | | 331.8 ± 1.5 | 332.2 ± 1.4 | 331.2 ± 2.1 | |
| Qwen3.6-35B-A3B spec | DFlash 2 + lookup (default) | 943.7 ± 204.7 | 1057.9 ± 113.7 | 1113.0 ± 107.6 | 4.79 / 5.45 / 5.77 |
| Muse-Glimmer-1.5-30B plain | | 129.8 ± 0.2 | 129.6 ± 0.1 | 130.0 ± 0.1 | |
| Muse-Glimmer-1.5-30B spec | DFlash 2 tree + lookup (default) | 630.5 ± 358.1 | 909.2 ± 277.6 | 878.1 ± 169.1 | 6.14 / 8.85 / 8.72 |
| Qwen4-35B-A3B plain | | 235.4 ± 0.7 | 234.6 ± 0.4 | 236.2 ± 0.8 | |
| Qwen4-35B-A3B spec | DFlash 2 + selector (default) | 439.3 ± 113.2 | 623.6 ± 105.7 | 607.3 ± 78.3 | 2.70 / 4.09 / 4.01 |
| Inkling-2-Mini plain | | 182.0 ± 1.2 | 181.3 ± 0.6 | 183.4 ± 0.4 | |
| Inkling-2-Mini spec | DFlash 2 + selector + adaptive R (default) | 448.8 ± 102.3 | 537.4 ± 107.6 | 542.6 ± 58.9 | 3.57 / 4.38 / 4.54 |

The selector chain (`GGUFLASH_SELECTOR=1`, opt-in) raises tokens per cycle by 3–5% and speed by 1–4% over the argmax chain.

### Against the previous per-model binaries

The three previous binaries gave the following on the same protocol: 8B plain 328.4 / 323.5 / 327.6 and speculative 791 / 1453 / 965; 27B plain 111.1 / 110.6 / 110.9, speculative 312 / 347 / 379 (tokens per cycle 3.7 / 4.2 / 4.6);
35B-A3B plain 333.4 / 330.5 / 333.0, speculative 715 / 809 / 863. The unified binary is equal within run-to-run noise: plain decoding within 0.7%, speculative means within 1–4% (the new runs shared the host with other jobs on neighbouring GPUs;
a back-to-back comparison on one GPU, `regress.sh speed`, gave plain 333.3 vs 333.0 (8B), 111.2 vs 110.9 (27B), 331.9 vs 331.6 (35B-A3B) and 60-prompt speculative means 937 vs 935, 333.2 vs 333.3, 729 vs 738 tok/s).
8B and 35B-A3B outputs are byte-identical to the previous binaries, so their tokens per cycle are identical; the 27B changed at the rounding level (see [validate.md](validate.md)) and its tokens per cycle moved by at most 0.1.

## GGUF against llama.cpp

Baseline: llama.cpp (`-fa on -ngl 99`, one `llama-server` per model, prompt cache off; commit f5100a8 for Qwen3/3.6/3.8, commit 5c9cd37 for `muse-glimmer`, commit 20dfac5 for `qwen4exp` and `inkling2_loop`), the server's own decode speed, 240 runs; llama.cpp's DFlash / DFlash2 speculation (`draft-dflash`, `draft-dflash2`) with the same draft checkpoints, 80 prompts (240 runs on Muse, Qwen4 and Inkling-2-Mini).

| model | dataset | llama.cpp plain | llama.cpp + DFlash(2) | GGUFlash plain | GGUFlash speculative | spec. / llama.cpp + DFlash(2) |
|---|---|---|---|---|---|---|
| 8B | MT-Bench | 238.0 | 429 | 343.1 | 1,126 | 2.62× |
| 8B | HumanEval | 238.5 | 802 | 337.2 | 2,026 | 2.53× |
| 8B | GSM8K | 239.4 | 640 | 342.1 | 1,437 | 2.24× |
| 27B | MT-Bench | 87.9 | 230 | 110.9 | 500 | 2.17× |
| 27B | HumanEval | 87.8 | 250 | 110.4 | 551 | 2.20× |
| 27B | GSM8K | 86.2 | 296 | 110.9 | 603 | 2.04× |
| 35B-A3B | MT-Bench | 242.9 | 434 | 331.8 | 944 | 2.17× |
| 35B-A3B | HumanEval | 242.7 | 487 | 332.2 | 1,058 | 2.17× |
| 35B-A3B | GSM8K | 242.4 | 506 | 331.2 | 1,113 | 2.20× |
| Muse-30B | MT-Bench | 91.2 | 282 | 129.8 | 631 | 2.24× |
| Muse-30B | HumanEval | 92.2 | 400 | 129.6 | 909 | 2.27× |
| Muse-30B | GSM8K | 92.6 | 431 | 130.0 | 878 | 2.04× |
| Qwen4-35B-A3B | MT-Bench | 169.0 | 208 | 235.4 | 439 | 2.11× |
| Qwen4-35B-A3B | HumanEval | 168.6 | 269 | 234.6 | 624 | 2.32× |
| Qwen4-35B-A3B | GSM8K | 169.2 | 300 | 236.2 | 607 | 2.02× |
| Inkling-2-Mini | MT-Bench | 128.9 | 198 | 182.0 | 449 | 2.27× |
| Inkling-2-Mini | HumanEval | 128.7 | 230 | 181.3 | 537 | 2.34× |
| Inkling-2-Mini | GSM8K | 127.6 | 235 | 183.4 | 543 | 2.31× |

Plain decoding is 1.26–1.44× llama.cpp's server speed; speculative decoding is 2.02–2.62× llama.cpp with the same drafts (2.02–2.34× across the five 26B–35B families) and 2.6–9.9× its plain decoding. Agreement with llama.cpp's greedy output (teacher-forced) is 94–96 / 96 tokens per prompt (8B),
1,233 / 1,236 (27B) and 190–192 / 192 (35B-A3B); the disagreements inspected were near-ties of the two best logits.

## Prefill (H100, one prompt, best of 3, released binary)

| model | 945 | 1,891 | 2,699 | 5,999 | 10,999 | 29,999 |
|---|---|---|---|---|---|---|
| Qwen3-8B | 26,250 | 25,213 | 23,885 | 21,123 | 17,683 | — |
| Qwen3.8-27B | 6,655 | 6,682 | 6,599 | 6,563 | 6,200 | 5,074 |
| Qwen3.6-35B-A3B | 18,173 | 23,937 | 26,204 | 25,858 | 25,461 | — |
| Muse-Glimmer-1.5-30B | 4,131 | 3,505 | 3,079 | 2,604 | 2,217 | 1,505 |
| Qwen4-35B-A3B | 14,259 | 18,284 | 12,817 | 7,873 | 6,683 | 5,288 |
| Inkling-2-Mini | 1,585 | 1,520 | 1,502 | 1,423 | 1,308 | 985 |

Progress of the 35B-A3B prefill over the stages (same protocol, best of 3):

| prompt tokens | 945 | 1,891 | 2,699 | 5,999 | 10,999 |
|---|---|---|---|---|---|
| fp16 dequant + grouped GEMM (`GGUFLASH_FGEMM=0`) | 9,951 | 14,082 | 16,431 | 16,370 | 17,162 |
| fused-dequant expert GEMMs (FGEMM) | 14,563 | 17,933 | 19,282 | 18,776 | 18,429 |
| + FGEMM2 / Hopper wgmma (sm_90a build, default on H100) | 15,910 | 19,744 | 21,392 | 20,901 | 20,496 |
| + chunked GDN prefill (default) | 18,173 | 23,937 | 26,204 | 25,858 | 25,461 |

The 27B gains less from the chunked GDN (+4.6 to +5.9%: 6,278 → 6,655 tok/s at 945 tokens, 4,849 → 5,074 at 30,000).

## Other GPUs

Same prompts and settings as the H100 benchmark, released binary. "ll." is llama.cpp (commit f5100a8, `-fa on -ngl 99`); "ll. + DFlash(2)" is its
DFlash / DFlash2 speculation with the same draft checkpoints (80 prompts, one run each). The kernels are tuned for sm_90.

### A100 80 GB (sm_80, CUDA 12.4)

One run per prompt, 80 prompts per row, each configuration on its own GPU; speculative and plain outputs identical in all 720 runs.
Plain decoding is 1.21–1.38× llama.cpp's; speculation is 1.63–2.04× (8B), 1.26–1.34× (27B) and 1.81–1.86× (35B-A3B) faster than llama.cpp + DFlash(2).

| model | dataset | ll. plain | ll. + DFlash(2) | GGUFlash plain | GGUFlash speculative | plain / ll. | spec. / ll. + DF | tokens / cycle |
|---|---|---|---|---|---|---|---|---|
| 8B | MT-Bench | 139.8 | 232.3 | 192.5 | 473.5 | 1.38× | 2.04× | 4.2 |
| 8B | HumanEval | 139.9 | 439.0 | 191.3 | 872.4 | 1.37× | 1.99× | 7.8 |
| 8B | GSM8K | 139.4 | 353.2 | 192.3 | 577.1 | 1.38× | 1.63× | 5.1 |
| 27B | MT-Bench | 55.0 | 142.6 | 67.5 | 187.3 | 1.23× | 1.31× | 3.7 |
| 27B | HumanEval | 55.3 | 154.2 | 67.1 | 205.9 | 1.21× | 1.34× | 4.1 |
| 27B | GSM8K | 55.6 | 180.9 | 67.5 | 227.4 | 1.21× | 1.26× | 4.5 |
| 35B-A3B | MT-Bench | 151.7 | 247.7 | 207.2 | 448.4 | 1.37× | 1.81× | 4.6 |
| 35B-A3B | HumanEval | 152.2 | 281.0 | 206.7 | 513.8 | 1.36× | 1.83× | 5.3 |
| 35B-A3B | GSM8K | 150.3 | 294.1 | 207.0 | 546.9 | 1.38× | 1.86× | 5.6 |

### RTX PRO 6000 Blackwell (sm_120, CUDA 13.0)

240 runs per row (llama.cpp + DFlash(2): 80 prompts, one run each); speculative and plain outputs identical in all 2,160 runs.
Plain decoding is only 1.02–1.11× llama.cpp's; speculation is 1.25–1.57× (8B), 1.00–1.07× (27B) and 1.33–1.34× (35B-A3B) faster than llama.cpp + DFlash(2).

| model | dataset | ll. plain | ll. + DFlash(2) | GGUFlash plain | GGUFlash speculative | plain / ll. | spec. / ll. + DF | tokens / cycle |
|---|---|---|---|---|---|---|---|---|
| 8B | MT-Bench | 229.0 | 414.9 | 254.8 | 652 | 1.11× | 1.57× | 4.2 |
| 8B | HumanEval | 229.8 | 805.5 | 253.1 | 1250 | 1.10× | 1.55× | 7.8 |
| 8B | GSM8K | 230.2 | 635.5 | 254.5 | 794 | 1.11× | 1.25× | 5.1 |
| 27B | MT-Bench | 77.6 | 209.6 | 80.2 | 220 | 1.03× | 1.05× | 3.7 |
| 27B | HumanEval | 77.7 | 231.9 | 80.2 | 249 | 1.03× | 1.07× | 4.2 |
| 27B | GSM8K | 77.7 | 273.3 | 80.2 | 273 | 1.03× | 1.00× | 4.6 |
| 35B-A3B | MT-Bench | 263.4 | 494.2 | 271.1 | 655 | 1.03× | 1.33× | 4.6 |
| 35B-A3B | HumanEval | 266.3 | 563.2 | 272.5 | 751 | 1.02× | 1.33× | 5.2 |
| 35B-A3B | GSM8K | 266.1 | 596.2 | 272.4 | 799 | 1.02× | 1.34× | 5.6 |

An L4 (sm_89, 23 GB) measurement is not part of this release.

## Batched decoding (H100, aggregate tokens/s, earlier measurements)

Plain batching (`--mode batch -B 16`): 27B 1,097, 35B-A3B 1,671, Qwen4-35B-A3B 1,596 (1,383 diverse), Muse-30B 1,163 and Inkling-2-Mini 960 (861 diverse) tokens/s at 16 sequences. Speculative lanes: see above.

## Lanes (this release, H100, 60 prompts = 20 per dataset, 256 tokens, cost-aware rows; aggregate decode tok/s)

| lanes | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Qwen3-8B | 770 | 989 | 1119 | 1190 |
| Qwen3.8-27B | 315 | 432 | 519 | 567 |
| Qwen3.6-35B-A3B | 701 | 816 | 892 | 974 |
| Muse-Glimmer-1.5-30B | 494 | 679 | 792 | 864 |
| Qwen4-35B-A3B | 437 | 647 | 805 | 986 |
| Inkling-2-Mini | 319 | 436 | 542 | 676 |

Single-pass measurements over the mixed 60-prompt list (one run each; the per-dataset lanes tables of the earlier measurements have 3 runs per cell). Every lane's output equals plain decoding.

## KV cache options (H100, mean plain decode over 60 prompts, 256 tokens)

| | f16 | `--kv q8` |
|---|---|---|
| Qwen3-8B | 342.7 | 358.5 |
| Qwen3.8-27B | 111.0 | 115.1 |
| Qwen3.6-35B-A3B | 331.6 | 338.3 |
| Muse-Glimmer-1.5-30B | 129.7 | 129.1 |
| Qwen4-35B-A3B | 236.6 | 236.8 |
| Inkling-2-Mini | 181.8 | 181.7 |

`--kv q8` halves the target KV bytes per token (8B 147,456 -> 76,032 B; 27B 65,536 -> 33,280 B; 35B-A3B / Qwen4-35B-A3B 20,480 -> 10,400 B; Muse-30B 53,248 -> 27,456 B; Inkling-2-Mini 196,608 -> 99,840 B across 48 visits). `--kv-paged` does not change speed measurably and lets
slots of different lengths share one pool (`--kv-pool-mb`).

## Candidate selector (H100, first 20 prompts per dataset, 60 runs, mean over prompts)

| | argmax chain | selector chain (`GGUFLASH_SELECTOR=1`) |
|---|---|---|
| Qwen3.8-27B | 338.0 tok/s, 4.00 tokens/cycle | 352.5 tok/s, 4.22 tokens/cycle (+4.3%) |
| Qwen3.6-35B-A3B | 745.6 tok/s, 4.80 tokens/cycle | 767.6 tok/s, 5.04 tokens/cycle (+3.0%) |

## Memory (context 2048)

8B 6.3 / 8.3 GiB, Inkling-2-Mini 17.5 / 18.2 GiB, Muse-30B 17.7 / 23.0 GiB, 35B-A3B 22.0 / 22.8 GiB, 27B 21.9 / 25.3 GiB, Qwen4-35B-A3B 28.4 / 28.9 GiB with host-mapped PLE (<48 GiB GPUs or `GGUFLASH_PLE_MAPPED=1`; 39.1 / 39.6 GiB all-HBM on 80 GB GPUs) (plain / speculative).
