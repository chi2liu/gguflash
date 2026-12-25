# Internals

How the engine is organised and why its output does not depend on how it is scheduled. For the exact flags see [flags.md](flags.md); for
what keeps this true release after release see [validate.md](validate.md).

## Source map

```
runtime/
  main.cpp                  dispatcher: reads general.architecture from the GGUF, calls gf_run_qwen3 / gf_run_qwen35 / gf_run_qwen35moe / gf_run_muse_glimmer / gf_run_qwen4exp / gf_run_inkling2_loop
  engine/                   host-side machinery shared by every family
    gguf.cuh                GGUF reader, tensor repack into the planar lane-ordered layout (the weights are uploaded once, already in MMA-fragment order)
    launch.cuh              kernel launch with PDL attributes, row buckets, gemv dispatch, per-family buffers
    draft_host.cuh          bf16 matrices of the draft models and the segmented draft GEMV driver
    ngram.cuh               n-gram lookup drafts (longest match, most recent wins) and token-file reading
    engine.cuh              includes the above in order (one translation unit per family includes it)
  ops/
    sampling.cuh            seeded sampler (temperature / top-k / top-p) and the MMA helpers it shares with the head GEMV
  cuda/
    abi/                    sys.h (all system headers), prelude.cuh (error macros, Ctl control block, PDL helpers, reductions)
    kernels/
      common/               gemv.cuh (int8 tensor-core GEMV), dequant.cuh, ggml_tables.inc
      decode/               decode_ops.cuh (norms, RoPE, attention for qwen3, activation quantisation), draft_kernels.cuh (DFlash v1 draft kernels)
      prefill/              qwen3_prefill.cuh (large-batch int8 prefill kernels of the dense family)
      shared/               qwen35_dims.cuh, qwen35_kernels.cuh (GDN / attention kernels templated on the model shape), dflash2.cuh (the DFlash2 draft network)
  model/
    qwen3.cu + qwen3/       dense family: engine, DFlash draft, prefill driver, self tests, serve mode
    qwen35.cu + qwen35/     27B hybrid: dims, model, DFlash2 wrapper, prefill, serve mode
    qwen35moe.cu + qwen35moe/  35B-A3B: dims, MoE kernels (router, expert-grouped GEMV, combine), model, prefill, DFlash2 wrapper
    muse_glimmer.cu + muse_glimmer/  Muse-30B: dims, sliding-window + full attention kernels, model, prefill, DFlash2 (16-tok) wrapper, lanes
    qwen4exp.cu + qwen4exp/  Qwen4-35B-A3B: Layer-1 PLE, 4-stream DSV4 Hyper-Connections, 30 GDN + 10 QSA sparse-attention layers, 256-expert MoE, DFlash2 (8-tok) wrapper, lanes
    inkling2_loop.cu + inkling2_loop/  Inkling-2-Mini: 24L->48V looped MoE, 5:1 SWA-1024 / full rel-pos attention, 4-tap short conv tapes, 128 SiTU experts, rank-64 loop controllers, 6-visit block attention residuals, DFlash2 + sparse top_k=16 selector, lanes
    vision/                 tower.cuh (Qwen3-VL M-RoPE tower), muse_tower.cuh (Muse 27-layer RoPE-2D ViT + 2x2 merger), inkling2_tower.cuh (Inkling2V 23-layer RoPE-2D ViT + 2x2 merger)
```

Each family is one CUDA translation unit (`model/<family>.cu`) whose whole content sits in an anonymous namespace inside `namespace gguflash`; only
`gf_run_<family>` is visible to the linker. That is why six families with overlapping names (`Engine`, `Model`, `launch`, ...) link into one binary without clashes.

## A decode step

* **Weights** are repacked at load into planar, lane-ordered tiles so that every lane's 16-byte load is exactly its tensor-core A fragment
  (`mma.m16n8k32` int8 or `m16n8k16`). Scales and mins live in separate planes.
* **Activations** are quantised by the kernel that produces them straight into B-fragment order (with per-group scale and sum), so the same weight
  bytes serve 1 to 16 rows: plain decode (1 row), speculative verification (8 or 16 rows), batched serving.
* **GEMV** (`gemv_mma<NT,NW>`): the K dimension is split over the warps of a CTA with a fixed-order reduction. The split depends only on K, never on
  the number of rows, so a row's result is bit-identical whatever else is in the batch (checked up to 64 packed rows).
* **Attention**: split-K flash-decode with a serial ordered merge; the GQA group is handled by one CTA.
* **Graph**: the whole step is captured once per row bucket as a CUDA graph. Everything that changes between steps (positions, tokens, accept counts)
  lives in a device control block (`Ctl`), so sampled tokens never leave the GPU in plain and batched decode.
* **PDL**: kernels are chained with programmatic dependent launch to hide launch latency.

## KV cache: format x addressing

Every target-attention kernel addresses the cache through `KvAddr` (`cuda/abi/kv.cuh`): `kv_row(addr, seq, nkv, kvh, pos, hd)` is the row of (slot, kv head, position),
either contiguous (`[slot][kv head][maxctx][hd]`, the default) or paged (`--kv-paged`: pages of 32 positions `[page][kv head][32][hd]`, page table per slot, page 0 = scratch).
Rows inside a 32-aligned tile are consecutive in both layouts, so kernels resolve one address per tile. The element format is independent of the addressing: fp16, or int8
codes with one fp32 scale per row (`--kv q8`, scale plane indexed by `kv_row / hd`), with dedicated decode kernels (`cuda/kernels/decode/kv_q8.cuh`,
`cuda/kernels/shared/qwen35_kv_q8.cuh`) and the prefill flash kernels dequantising each tile into shared memory. The page pool (`engine/kv_pool.cuh`) reserves a slot's pages when its
sequence starts (prompt + the tokens it may generate + 64) and releases them at the next start; serve snapshots copy rows through the same addressing (`kv_copy_layer`), so prefix caching,
lanes and batching work with every combination. Paged outputs are byte-identical to contiguous ones; q8 is a different number format and is validated by quality (see validate.md).

## Lanes (speculation x batching)

`engine/lanes.cuh` (CLI `--mode lanes`) and `engine/lanes_serve.cuh` (serve `--lanes`) are family-independent; each family supplies a traits struct
(`model/<family>/lanes.cuh`, hybrid hooks in `engine/lanes_hybrid.cuh`). Each cycle every active lane contributes its anchor plus k drafted tokens; all rows go into one
verification pass of at most 64 rows described by an `LCtl` (row -> lane, slot, position; per-lane sampling salt and, in serve mode, per-lane parameters). The attention kernels and
the sampler are templated on the control block (`Ctl` or `LCtl`), the lane GDN kernels (`cuda/kernels/shared/qwen35_lanes.cuh`) use the same explicit-fma arithmetic as `gdn_rec`,
and the accepted rows of each lane are folded into that lane's state slot. The row budget is chosen per cycle by maximising expected tokens per cycle time under the family's measured
pass-cost table. Serve caps (`--lanes auto`): 2 lanes (8B), 4 (27B), 3 (35B-A3B), 4 (Muse-30B), 3 (Qwen4-35B-A3B), 4 (Inkling-2-Mini), from the measured crossover with plain batching.

## Chunked GDN prefill

In the large-batch prefill the Gated-DeltaNet recurrence runs in chunks of 64 rows in WY form (`cuda/kernels/prefill/chunk_gdn.cuh`): per (head, chunk) the
intra-chunk interactions become a unit lower-triangular system solved by forward substitution, everything parallel over (head, chunk) runs as fp32 batched cuBLAS
GEMMs, and only the chain of chunk states is sequential (one small scan kernel). The final state is written back, so decode, verification and fold continue with the
sequential explicit-fma kernels; speculative output therefore still equals plain output. The prefill itself is not bit-identical to the sequential form (fp32
reassociation, relative error about 1e-5 of the state), which is the same class of difference as the int8-vs-fp16 prefill paths. `GGUFLASH_GDN_CHUNK=0` restores the sequential kernel.

## Image input (qwen35, qwen35moe, muse, qwen4exp, inkling2_loop)

`model/vision/tower.cuh` runs the vision tower (27 pre-LN blocks, width 1152, 2x2 merge into the text width). `engine/vision.cuh` builds the per-request image context:
placeholder rows -> embedding rows, interleaved M-RoPE triples (image token (row, col) at (p0, p0 + row, p0 + col), an image consumes max(rows, cols) positions) and a
cache key in which image rows are keyed by the image content. Image prompts always take the large-batch prefill, where `scatter_rows` replaces the placeholder rows and
per-row rope overrides are active; afterwards the rope delta (`RopeAux`, read by `qkrope35`) makes text rope positions = KV slot - delta. Serve-mode snapshots carry
the delta, cache points inside an image are not used, and the tower runs only when some image rows are not covered by the prefix cache.

## MoE prefill (qwen35moe)

Routes are sorted by expert on the GPU (`moe_sort`) and turned into a device-side tile list (`moe_tiles`: expert, 64-route chunk), so the prefill needs no host synchronisation per layer.
The expert GEMMs (`cuda/kernels/prefill/moe_fused_gemm.cuh`) read the repacked Q4_K / Q5_K super-blocks directly: each lane decodes its own values into `mma.m16n8k16` A fragments in registers
(columns permuted inside each 16-column block, the same permutation applied to the activations), activations are gathered by route with `cp.async`, SwiGLU is fused into the gate/up epilogue.
The output is bit-identical to dequantising every expert to fp16 and running a grouped GEMM (`GGUFLASH_FGEMM=0`), because both accumulate each output in K order in fp32 inside the MMA.
Layers whose experts use another format (the Q6_K down layers of UD-Q4_K_M) keep the fp16 path. The kernel sits behind three launches (`moe_tiles`, `moe_gu_fused`, `moe_down_fused`) called only from
`PF36::moe_ffn_fused`, so a faster grouped GEMM can replace it without touching the driver.

Two later generations sit behind the same tile list and output layout. FGEMM2 (`moe_fused_gemm2.cuh`) decodes each weight tile once per 64-column stage into shared memory
and shares it among NG groups of 64 routes; it also covers Q6_K, so no layer needs the fp16 path. The wgmma kernels (`moe_wgmma.cuh`, Hopper only) load raw quantized
pieces and route-sorted activations with TMA, decode into a 128B-swizzled shared-memory ring and run `wgmma.mma_async` m64nNk16 asynchronously while the next stage is decoded.
They need the architecture-specific sm_90a target: `make` (ARCH=sm_90) emits `-gencode arch=compute_90a,code=sm_90a`; other targets compile a trap stub and a start-up probe
(`wg_supported`) selects FGEMM2. All three generations produce bit-identical expert outputs.

## Speculative decoding (verify and fold)

One cycle: the draft proposes a block of tokens; the target runs one **verify** pass over `1 + k` rows (the last accepted token and the drafts); the longest prefix
equal to the target's own choice (argmax, or the seeded sample of that position) is accepted, plus one bonus token. Output is therefore exactly the output of plain decoding.

For attention layers a rejected row costs nothing (its KV slot is overwritten later). The GDN layers carry a recurrent state, so during verify they write a
**tape** of per-row intermediate states and the conv history; after acceptance `fold(a+1)` commits the first `a+1` rows into the persistent state
(`gdn_fold_state`, `gdn_fold_conv`, `gdn_conv_commit`). The draft's own context (taps from the target's hidden states) is updated for the accepted rows only.

DFlash (8B) drafts a 16-token block with a block-diffusion network; DFlash2 drafts 8-token blocks on Qwen3.8-27B / Qwen3.6-35B-A3B / Qwen4-35B-A3B / Inkling-2-Mini and 16-token blocks on
Muse-Glimmer-1.5-30B, with dynamic two-tap channel-group convolutions and an optional candidate selector (including the sparse `top_k=16` candidate head and adaptive margin truncation on Inkling-2-Mini). Both are exported to bf16 MMA fragment order by `install/export_draft.py`. A hybrid n-gram lookup draft takes over when the text repeats.

## Determinism rules

These are what make "speculative == plain, for every prompt, greedy and sampled" hold, and they must survive every change:

1. **Fixed reduction order.** Every reduction (GEMV K-split, softmax / attention merge, norms) has an order that depends on shapes only, never on batch composition, row count, or the number of SMs.
2. **Explicit fused multiply-add in recurrences.** All GDN recurrence and fold kernels use `__fmaf_rn` / `__fmul_rn` through the helpers `dot4x` / `upd4x`, in the same form in `rec` (verify) and `fold` (commit).
   Without it ptxas is free to contract `a*b+c` differently in the two kernels, the folded state then differs from the state the verify pass saw, and speculative output drifts from plain output after hundreds of tokens.
3. **Sampler as a function of (seed, position).** A position's sample does not depend on how many tokens were drafted or accepted before it.
4. **Same arithmetic for one row and for many.** Row-invariant GEMV, no split-K by row count, attention splits by context length only.
5. **PDL discipline.** Every kernel, including the tiny ones (copy, RoPE helpers, fold glue), must call `pdl_wait()` (griddepcontrol.wait) before reading data produced by the previous kernel. A tiny kernel that skips it reads stale data intermittently; it passes most runs and fails the equality gate.

## Provenance

The int8 tensor-core GEMV, the planar repack, the verify/fold design and the draft networks were written for this project; the GGUF block layouts follow ggml. The
mechanical similarity scan used to document independence from other code bases is `dev/tools/similarity_scan.py`.

## Evaluated and not merged

* **Tree verification** (DFlash2 candidates verified as a tree): measured first. With the selector's candidate coverage per position and the H100 pass-cost curve
  (9.35 ms up to 8 rows, 13.4 ms for 9-16, 23.0 ms for 17-32), every tree projected below the selector chain (0.80-0.83x at 16 rows; at 8 rows the chain is already optimal),
  so tree masks, tree RoPE and per-path GDN tapes were not built.
* **Device-resident speculation cycle** (one CUDA graph per cycle with fold, draft, verify, accept and the lookup on the GPU, about 8 host syncs per 256 tokens instead of one per cycle):
  correct (speculative == plain) but the gain on H100 was within noise of the host-driven loop, so it was not merged. It found one real rule that is kept: every kernel,
  including tiny ones, must call `pdl_wait()` before reading its inputs.

