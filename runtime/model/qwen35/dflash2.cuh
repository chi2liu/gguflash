#pragma once
// DFlash2 draft for the 27B family: instantiate the shared draft with the 27B shape and its embedding.
#include "cuda/kernels/shared/dflash2.cuh"
struct Draft27Cfg {
  using Dd = DraftDims27; using Eng = E35; using Mod = M35; using Buf = B35;
  static constexpr float EPS = 1e-6f, BASE = 1e7f;
  static constexpr int MASK_ID = 248070;                      // the draft's mask token (last unused special token)
  static constexpr bool Q8_DRAFT = true, Q4_DRAFT = true, DEFAULT_SEL = true;
  static void logit_xform(const Mod&, float& ls, float& lc) { ls = 1.f; lc = 0.f; }
  static void embed_toks(const Mod& m, const DCtl* dctl, float* dx, cudaStream_t st, int B = 8) { launch(embed_toks_q4k, B, 256, st, (const uint8_t*)m.emb, dctl, dx, Dd::D_H); }
};
using DF27 = DFlash2<Draft27Cfg>;
