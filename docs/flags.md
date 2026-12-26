# Engine flags and environment switches

The engine is one binary, `gguflash`. It reads `general.architecture` from the GGUF given with `-m` and runs the matching model family
(`qwen3` = Qwen3-8B dense, `qwen35` = Qwen3.8-27B GDN hybrid, `qwen35moe` = Qwen3.6-35B-A3B MoE, `muse-glimmer` = Muse-Glimmer-1.5-30B, `qwen4exp` = Qwen4-35B-A3B, `inkling2_loop` = Inkling-2-Mini, `deepseek41` = DeepSeek-V4.1-Flash). `--family NAME` or `GGUFLASH_FAMILY=NAME`
overrides the detection. The Python launcher (`python3 -m install ...`, see [package.md](package.md)) wraps the common cases;
everything below is the engine's own interface and stays stable across the launcher.

## Command-line flags

| flag | families | meaning |
|---|---|---|
| `-m FILE.gguf` | all | target model |
| `--ids FILE` | all | one prompt as token ids (one id per line) |
| `--list FILE` | all | a list of prompt-id files, one path per line; every prompt is run in turn (benchmarks) |
| `-n N` | all | tokens to generate (default 128) |
| `--ctx N` or `--ctx auto` | all | context length in tokens; `auto` plans it from free GPU memory (weights + draft + buffers + prefix-cache + reserve) |
| `--max-ctx N` | all | upper bound for `--ctx auto` (default 32768) |
| `--cache-mb N`, `--reserve-mb N` | all | prefix-cache snapshot budget and memory kept free (serve mode, `--ctx auto`) |
| `--mode M` | all | `plain` (default), `dflash` (speculative with the DFlash draft), `ngram` (lookup-only speculation, qwen35/qwen35moe), `batch` (B sequences in lockstep, see `-B`), `serve` (persistent process), `spec` (qwen3 only: classic speculation with a small draft GGUF, `--dm`) |
| `--df PREFIX` | all | exported DFlash draft (`PREFIX.bin` + `PREFIX.manifest`, see `install/export_draft.py`) |
| `--dm FILE.gguf` | qwen3 | small draft model for `--mode spec` |
| `-B N` | all | batch size for `--mode batch` (1..16) |
| `--rep N` | all | repeat each run N times (the log prints every run and the best) |
| `-o PREFIX` | all | write generated ids to `PREFIX` (single prompt) or `PREFIX.<i>` (`--list`) |
| `--check REF` | all | teacher-forced comparison against reference token ids (from llama.cpp): prints `CHECK agree a/b` |
| `--temp T --top-p P --top-k K --seed S` | all | seeded sampling (default greedy). A token's sample is a function of (seed, position), so speculative output equals plain output |
| `--mode lanes -B L` | all | speculation x batching: up to L (1..16) prompts of `--list` decoded at once, each as a speculative lane; every lane's output equals the prompt decoded alone |
| `--lanes N\|auto` | all (`--mode serve`) | serve concurrent requests as lanes (auto = measured cap: qwen3 2, qwen35 4, qwen35moe 3, muse 4, qwen4exp 3, inkling2_loop 4); requests beyond the lanes wait |
| `--kv f16\|q8` | all | target KV format: fp16 (default) or int8 codes + one fp32 scale per (kv head, position); the draft's KV stays fp16 |
| `--kv-paged`, `--kv-pool-mb N` | all | paged target KV cache (pages of 32 positions shared by all slots); pool size in MiB (default: as many pages as the contiguous cache) |
| `--mmproj FILE` | qwen35, qwen35moe, muse, qwen4exp, inkling2_loop | vision projector GGUF (`mmproj` of the model's repository): enables image input (CLI `--image`, serve `GENV`) |
| `--image H W FILE` | qwen35, qwen35moe, muse, qwen4exp, inkling2_loop | an image as raw uint8 RGB (H, W multiples of 32 for Qwen, 28 for Muse, 40 for Inkling-2-Mini); the `--ids` prompt holds one image placeholder token per merged patch; repeatable |
| `--mode vcheck`, `--mode vembed` | qwen35, qwen35moe, muse, qwen4exp, inkling2_loop | teacher-forced check of an image prompt against reference tokens; dump the image embeddings (tower check) |
| `--ngmax N` | qwen35, qwen35moe | longest n-gram lookup draft |
| `--draft N`, `--dfng N`, `--wide X`, `-k N`, `--ngmin N`, `--ngmax N`, `--kmax N`, `--cd X`, `--cv X` | qwen3 | tuning of the 8B speculation policy (draft length, n-gram lookup, adaptive thresholds); defaults are the benchmarked ones |
| `--tp 4\|8` | deepseek41 | tensor-parallel GPU count (auto-selects 8 or 4 from visible GPUs) |
| `--ple-cpu`, `--ple-gpu` | deepseek41 | place the Engram PLE table in zero-copy pinned CPU memory (`--ple-cpu`, 0 GiB VRAM) or GPU HBM (`--ple-gpu`); auto-selects when omitted |
| `--ple FILE.gguf`, `--ple-gguf FILE.gguf` | deepseek41 | overlay a separate Engram PLE GGUF (e.g. `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf`) |
| `--mode plain\|dspark\|compare`, `--pmin P`, `--profile`, `--no-graph` | deepseek41 | DSpark speculative decoding, paired plain-vs-DSpark parity benchmark, draft confidence threshold, step latency profiler, CUDA Graph toggle |

## Environment switches

All switches carry the `GGUFLASH_` prefix. Before the consolidation they had no prefix; the old name is the part after `GGUFLASH_`
(for example `VERIFY=1` is now `GGUFLASH_VERIFY=1`). Setting any of them to anything (even empty) enables a boolean switch.

| switch | families | effect |
|---|---|---|
| `GGUFLASH_FAMILY=name` | all | override the architecture detection |
| `GGUFLASH_LANE_FIXED=1`, `GGUFLASH_LANE_MAXROWS=n` | all (lanes) | fill n rows per pass instead of the cost-aware row count |
| `GGUFLASH_LANE_COST=r:ms,...`, `GGUFLASH_LANE_OVH=o0,o1` | all (lanes) | pass-cost table and per-cycle / per-lane overhead of the row policy (defaults: H100 measurements per family) |
| `GGUFLASH_LANE_KMAX=k`, `GGUFLASH_LANE_EQUAL=1` | all (lanes) | at most k drafts per lane; equal row split instead of acceptance-weighted |
| `GGUFLASH_LANE_REF=prefix`, `GGUFLASH_LANE_TRACE=1`, `GGUFLASH_LANE_BENCHROWS=1`, `GGUFLASH_LANE_NOCTX=1` | all (lanes) | byte-compare each output with `prefix.<i>`; trace; pass cost vs rows; ablation |
| `GGUFLASH_SELECTOR=1\|0` | qwen35, qwen35moe, muse, qwen4exp, inkling2_loop | draft chain from the DFlash2 candidate selector instead of argmax (needs `<draft prefix>sel.{bin,manifest}`); enabled by default on `muse`, `qwen4exp` and `inkling2_loop` when present (`GGUFLASH_SELECTOR=0` disables), opt-in (`=1`) on `qwen35` / `qwen35moe` |
| `GGUFLASH_INK_TAU=f` | inkling2_loop | adaptive KV-draft margin threshold (default `0.25`; `0` forces full 8-token draft blocks) |
| `GGUFLASH_PLE_MAPPED=1\|0` | qwen4exp | map the 10.7 GiB Layer-1 PLE embedding table in zero-copy pinned host memory instead of GPU HBM (auto-enabled when free VRAM < 48 GiB) |
| `GGUFLASH_Q8_DRAFT=1\|0` | muse, qwen4exp, inkling2_loop | run DFlash2 draft linear projections on int8 tensor-core GEMV (enabled by default; `=0` uses bf16) |
| `GGUFLASH_VIS_ROPE_VARIANT=k` | qwen35, qwen35moe | diagnostics of the image M-RoPE layout (0 real layout; 1 h/w swapped; 2 no position compaction; 3 sequential temporal position) |
| `GGUFLASH_HF_QUANT=q8\|q4km` | qwen3 | `-m <Hugging Face checkpoint dir>`: quantize BF16/F16/F32 weights on load (q8: Q8_0 + Q6_K embedding; q4km: the Q4_K_M recipe of llama-quantize) |
| `GGUFLASH_HF_COMPARE=gguf`, `GGUFLASH_HF_COMPARE_ONLY=1`, `GGUFLASH_KLDUMP=file` | qwen3 | compare the on-load quantization with a GGUF tensor by tensor; dump the logits of `--check` positions |
| `GGUFLASH_VERIFY=1` | qwen35, qwen35moe, muse | `--mode batch`: also run every row on its own and print `VERIFY OK` when all rows match bit for bit |
| `GGUFLASH_NOPDL=1` | all | disable programmatic dependent launch (diagnostics) |
| `GGUFLASH_PDLMASK=bits` | qwen3 | enable PDL only for the kernel classes whose bit is set |
| `GGUFLASH_NW=n`, `GGUFLASH_NWD=n` | qwen3 (NW also qwen35moe) | warps per CTA of the GEMV (shallow / deep layers) |
| `GGUFLASH_NOLOOKUP=1` | qwen35, qwen35moe | no n-gram lookup drafts (draft network only) |
| `GGUFLASH_NONG=1` | qwen3 | no n-gram lookup in speculation |
| `GGUFLASH_NOBIGPF=1` | all | prefill with the small decode path instead of the large-batch prefill |
| `GGUFLASH_PFB=rows` | all | rows per prefill batch (default 1024; 4096 for qwen35moe) |
| `GGUFLASH_GDN_CHUNK=0` | qwen35, qwen35moe | prefill: sequential Gated-DeltaNet recurrence instead of the chunked (WY) form (default chunked for chunks of >= 128 rows); `GGUFLASH_GDN_CHUNK_CHECK=1` compares both per layer, `GGUFLASH_GDN_CHUNK_TIME=1` times both, `GGUFLASH_GDN_CHUNK_TF32=1` uses TF32 GEMMs (about 1e-3 relative error) |
| `GGUFLASH_CHECKPF=1` | qwen35 | `--check`: send the prompt (minus its last token) through the large-batch prefill instead of the small path |
| `GGUFLASH_NOFLASH=1` | qwen35 | prefill attention with the split kernel instead of the flash kernel |
| `GGUFLASH_WGMMA=0` | qwen35moe | prefill: FGEMM2 instead of the Hopper wgmma expert GEMMs (identical output; the wgmma path runs only from an sm_90a build on an sm_90 GPU, otherwise FGEMM2 is used automatically) |
| `GGUFLASH_FGEMM2=0`, `GGUFLASH_FG2_NG=1\|2\|4`, `GGUFLASH_FG3=1` | qwen35moe | FGEMM v1 instead of FGEMM2; force the route-group count; warp-specialized variant |
| `GGUFLASH_FGEMM=0` | qwen35moe | prefill: dequantize experts to fp16 + grouped GEMM instead of the fused-dequant expert GEMMs (identical output, slower) |
| `GGUFLASH_FG_CMP=layer` | qwen35moe | debug: recompute that layer's expert outputs with the fp16 path and print the comparison |
| `GGUFLASH_PF_INT8_MOE=1` | qwen35moe | prefill: routed experts on the decode int8 arithmetic with a device tile schedule and decode's exact router (expert FFN bit-identical to decode; slower, off by default); `GGUFLASH_PF_ROUTER=exact\|decode\|cublas`, `GGUFLASH_PF_PROF=1`, `GGUFLASH_PF_KERNEL=ref` |
| `GGUFLASH_MOE_NOGROUP=1` | qwen35moe | no expert-grouped decode for 3..8 rows |
| `GGUFLASH_DIVERSE=1` | qwen35moe | `--mode batch` with different prompts per row |
| `GGUFLASH_TAPS=1` | qwen35, qwen35moe | keep and print the draft's tap activations (debug) |
| `GGUFLASH_ORACLE=FILE`, `GGUFLASH_ORACLE_BAD=i` | qwen35, qwen35moe | draft with tokens read from FILE (ideal acceptance), optionally corrupt draft position i (tests the accept/fold path) |
| `GGUFLASH_DBG`, `DBGCYC`, `DBGTOK`, `DBG_NOBLK`, `DBG_NOCTX`, `DBG_TAPS` | various | debug traces / ablations of the draft path (each with the `GGUFLASH_` prefix) |
| `GGUFLASH_BENCHROWS=1`, `GGUFLASH_BENCHREAL=1`, `GGUFLASH_BENCH_CUBLAS=rows`, `GGUFLASH_MOE_STATS=1` | various | micro-benchmarks: cost of a verification pass vs. row count, cuBLAS feasibility, MoE expert statistics |
| `GGUFLASH_SELFTEST=1`, `GGUFLASH_SELFTEST_DEQ=1`, `GGUFLASH_SELFTEST_FMT=1`, `GGUFLASH_SAMPLETEST=1` | qwen3 | kernel / dequantisation / sampler self-tests |

## Launcher and server options

See [server.md](server.md) (`serve`) and [package.md](package.md) (`run`, `bench`, `check`).
