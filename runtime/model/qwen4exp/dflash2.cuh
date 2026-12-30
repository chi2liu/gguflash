#pragma once
// DFlash2 draft model specialization for Qwen4-35B-A3B (5 causal sliding-window layers, 5 target taps, candidate selector + Q8 Tensor Core draft)
#include "cuda/kernels/shared/dflash2.cuh"

struct Draft40Cfg {
  using Dd = DraftDims40; using Eng = E40; using Mod = M40; using Buf = B40;
  static constexpr int D_NH = Dd::D_NH, D_NKV = Dd::D_NKV, D_CAUSAL = Dd::D_CAUSAL, D_SW = Dd::D_SW;
  static constexpr float EPS = 1e-6f, BASE = 1e7f;
  static constexpr int MASK_ID = 248077;
  static constexpr bool Q8_DRAFT = true, Q4_DRAFT = true, DEFAULT_SEL = true;
  static void logit_xform(const Mod&, float& ls, float& lc) { ls = 1.f; lc = 0.f; }
  static void embed_toks(const Mod& m, const DCtl* dctl, float* dx, cudaStream_t st, int B = 8) {
    launch(embed_dctl_generic, B, 256, st, (const uint8_t*)m.emb, m.emb_type, dctl, dx, Dd::D_H);
  }
};
using DF40 = DFlash2<Draft40Cfg>;
