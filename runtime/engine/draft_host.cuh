#pragma once
struct BMat { int N = 0, K = 0; uint4* w = nullptr; };
static BSeg bseg(const BMat& m, float* out, int ldo, int mode) { BSeg b; b.N = m.N; b.block0 = 0; b.ldo = ldo; b.mode = mode; b.w = m.w; b.out = out; return b; }
static void gemvb(int R, const uint16_t* xb, int K, std::vector<BSeg> segs, cudaStream_t st) {
  BArgs a; a.xb = xb; a.K = K; a.R = R; a.nseg = (int)segs.size();
  int blk = 0;
  for (size_t i = 0; i < segs.size(); i++) { segs[i].block0 = blk; blk += segs[i].N / 16; a.seg[i] = segs[i]; }
  g_kid = 9;
  const bool deep = K >= 12288;
  if (deep) {
    if (R <= 8) launch(gemv_bf16<1, 16>, blk, 512, st, a); else if (R <= 16) launch(gemv_bf16<2, 16>, blk, 512, st, a);
    else if (R <= 32) launch(gemv_bf16<4, 16>, blk, 512, st, a); else launch(gemv_bf16<8, 16>, blk, 512, st, a);
  } else {
    if (R <= 8) launch(gemv_bf16<1, 8>, blk, 256, st, a); else if (R <= 16) launch(gemv_bf16<2, 8>, blk, 256, st, a);
    else if (R <= 32) launch(gemv_bf16<4, 8>, blk, 256, st, a); else launch(gemv_bf16<8, 8>, blk, 256, st, a);
  }
}
