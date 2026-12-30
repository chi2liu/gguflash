#pragma once
// DFlash2 draft for the 35B-A3B family: instantiate the shared draft with the MoE model's shape and its Q8_0 embedding.
#include "cuda/kernels/shared/dflash2.cuh"
struct Draft36Cfg {
  using Dd = DraftDimsMoe; using Eng = E36; using Mod = M36; using Buf = B36;
  static constexpr float EPS = 1e-6f, BASE = 1e7f;
  static constexpr int MASK_ID = 248077;
  static constexpr bool Q8_DRAFT = true, Q4_DRAFT = true, DEFAULT_SEL = true;
  static void logit_xform(const Mod&, float& ls, float& lc) { ls = 1.f; lc = 0.f; }
  static void embed_toks(const Mod& m, const DCtl* dctl, float* dx, cudaStream_t st, int B = 8) { launch(embed_toks_q80, B, 256, st, (const uint8_t*)m.emb, dctl, dx, Dd::D_H); }
};
using DF36 = DFlash2<Draft36Cfg>;
