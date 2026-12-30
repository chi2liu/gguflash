#pragma once
// DFlash2 draft for Muse-Glimmer-1.5-30B: D_H=6656, D_FF=19968, D_NH=32, D_NKV=8, HD=128, EPS=1e-5f, BASE=500000.f, MASK_ID=201818, BLK=16.
#include "cuda/kernels/shared/dflash2.cuh"
struct DraftMuseCfg {
  using Dd = DraftDimsMuse; using Eng = EMuse; using Mod = MMuse; using Buf = BMuse;
  static constexpr float EPS = 1e-5f, BASE = 500000.f;
  static constexpr int MASK_ID = 201818;
  static constexpr bool Q8_DRAFT = true, Q4_DRAFT = true, DEFAULT_SEL = true;
  static void logit_xform(const Mod&, float& ls, float& lc) { ls = 1.f; lc = 0.f; }
  static void embed_toks(const Mod& m, const DCtl* dctl, float* dx, cudaStream_t st, int B = 16) {
    launch(embed_toks_q4k, B, 256, st, (const uint8_t*)m.emb, dctl, dx, Dd::D_H);
  }
};
using DFMuse = DFlash2<DraftMuseCfg>;
