# Porting notes

## To another NVIDIA architecture

The kernels use warp-level `mma.sync` (int8 `m16n8k32`, f16/bf16 `m16n8k16`), `ldmatrix` and programmatic dependent launch (`griddepcontrol`). `mma.sync` and `ldmatrix` exist from Ampere; `griddepcontrol` is a Hopper (sm_90) PTX feature: below sm_90 `pdl_wait` / `pdl_trigger` compile to nothing and the host does not request programmatic stream serialization (compute capability queried once), which only removes launch overlap; results are unchanged.
`make ARCH=sm_80|sm_86|sm_89|sm_90|sm_120` selects the target. Things that depend on the architecture:

* **Shared memory per CTA.** The prefill kernels use large dynamic shared-memory tiles (the flash prefill kernel asks for 33 KiB per CTA and more elsewhere); parts with less shared memory (sm_86/sm_89: 100 KiB per SM) need the tile sizes in `cuda/kernels/prefill/` and `model/*/prefill.cuh` checked.
* **Occupancy-sensitive launch bounds.** `attn_flash` uses `__launch_bounds__(32 * (Q_NH / Q_NKV), 1)`; the GEMV warp counts (`GGUFLASH_NW`, `GGUFLASH_NWD`) were tuned on H100 and RTX PRO 6000 and may deserve a sweep on a new part.
* **Memory.** 24 GB parts hold the 8B, Inkling-2-Mini, 35B-A3B and Muse-30B models with speculation at `--ctx 2048`, and the 27B model in plain mode; 32 GB parts also hold Qwen4-35B-A3B with speculation via zero-copy host-mapped PLE.
* **Numerics.** The determinism rules ([internals.md](internals.md)) do not depend on the architecture, so the equality gate applies unchanged ([validate.md](validate.md)); outputs may differ *between* architectures only where the hardware's `mma` accumulation order differs.

Validation status: sm_90 is gated in full; sm_120 builds and passes a smoke run (see [validate.md](validate.md)); sm_89 compiles; other targets are untested.

## To another model family

A family is a translation unit `runtime/model/<name>.cu` that wraps its code in `namespace gguflash { namespace { ... } }`, includes `engine/engine.cuh`, and exports
`int gf_run_<name>(int argc, char** argv)`. Steps:

1. Add the architecture string to the dispatcher in `runtime/main.cpp` and the family name to `MODELS` in the `Makefile`.
2. Hybrid families that share Gated-DeltaNet and gated attention with the Qwen3.5 line should instantiate `cuda/kernels/shared/qwen35_kernels.cuh` with a new `DimsXxx` struct in `qwen35_dims.cuh`; everything shape-dependent is a template parameter. Draft networks of the DFlash2 type use `DFlash2<Cfg>` from `shared/dflash2.cuh`.
3. Put tensor-name mapping, buffers and the step graph in `model/<name>/model.cuh`, prefill in `prefill.cuh`.
4. Reuse `gemv_mma` unchanged (it is shared and its arithmetic is part of the validation baseline). New reductions must follow the determinism rules.
5. Add the family to `dev/tests/engine/regress.sh` and generate reference tokens with `dev/tests/engine/make_*_refs.*`.
