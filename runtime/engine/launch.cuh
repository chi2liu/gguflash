#pragma once
// ------------------------------------------------------------------ runtime
struct Bufs {
  float *x, *q, *k, *v, *gate, *up, *logits, *part, *ml;
  int8_t *xB, *aB, *fB; float2 *xsc, *asc, *fsc;
  Best* pb; int *out, *hist; Ctl* ctl; float* taps; SParams* sp;
};
static bool g_taps = false;
static constexpr int NB = 148;

static int g_nw = 8, g_nw_deep = 16, g_pdl = 1; static unsigned g_pdlmask = 0xffffffffu; static int g_kid = 0;
// PDL is requested only on devices of compute capability >= 9.0 (queried once)
static bool pdl_device() {
  static int cc = -1;
  if (cc < 0) { int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev)); }
  return cc >= 9;
}
template <typename... KArgs, typename... Args>
static void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = (g_pdl && pdl_device() && ((g_pdlmask >> g_kid) & 1)) ? 1 : 0;
  cfg.attrs = at; cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, kern, args...));
}
static MSeg mkseg(const Mat& m, float* out, int ldo, int mode) {
  MSeg s{}; s.fmt = m.fmt; s.N = m.N; s.block0 = 0; s.ldo = ldo; s.mode = mode;
  s.p0 = m.p[0]; s.p1 = m.p[1]; s.p2 = m.p[2]; s.p3 = m.p[3]; s.out = out; return s;
}
static void gemv(int R, const int8_t* xB, const float2* xsc, int K, std::vector<MSeg> segs, cudaStream_t st) {
  MArgs a; a.xB = xB; a.xsc = xsc; a.K = K; a.R = R; a.nseg = (int)segs.size();
  int blk = 0;
  for (size_t i = 0; i < segs.size(); i++) { segs[i].block0 = blk; blk += segs[i].N / 16; a.seg[i] = segs[i]; }
  const int nw = (K >= 8192) ? g_nw_deep : g_nw;   // K-split width depends on K only, never on R: row results are independent of batch shape
  bool all_q4k = !segs.empty(), all_q80 = !segs.empty(), div32 = true;
  for (const auto& sg : segs) { all_q4k &= (sg.fmt == F_Q4K); all_q80 &= (sg.fmt == F_Q80); div32 &= ((sg.N & 31) == 0); }
  const bool bm2 = div32 && (R > 8) && (blk >= 256);
  if (all_q4k) {
    if (nw == 16) {
      if (R <= 8) launch(gemv_q4k<1, 16, 1>, blk, 512, st, a);
      else if (R <= 16) { if (bm2) launch(gemv_q4k<2, 16, 2>, blk / 2, 512, st, a); else launch(gemv_q4k<2, 16, 1>, blk, 512, st, a); }
      else if (R <= 32) { if (bm2) launch(gemv_q4k<4, 16, 2>, blk / 2, 512, st, a); else launch(gemv_q4k<4, 16, 1>, blk, 512, st, a); }
      else launch(gemv_q4k<8, 16, 1>, blk, 512, st, a);
    } else {
      if (R <= 8) launch(gemv_q4k<1, 8, 1>, blk, 256, st, a);
      else if (R <= 16) { if (bm2) launch(gemv_q4k<2, 8, 2>, blk / 2, 256, st, a); else launch(gemv_q4k<2, 8, 1>, blk, 256, st, a); }
      else if (R <= 32) { if (bm2) launch(gemv_q4k<4, 8, 2>, blk / 2, 256, st, a); else launch(gemv_q4k<4, 8, 1>, blk, 256, st, a); }
      else { if (bm2) launch(gemv_q4k<8, 8, 2>, blk / 2, 256, st, a); else launch(gemv_q4k<8, 8, 1>, blk, 256, st, a); }
    }
  } else if (all_q80) {
    if (nw == 16) {
      if (R <= 8) launch(gemv_q80<1, 16, 1>, blk, 512, st, a);
      else if (R <= 16) { if (bm2) launch(gemv_q80<2, 16, 2>, blk / 2, 512, st, a); else launch(gemv_q80<2, 16, 1>, blk, 512, st, a); }
      else if (R <= 32) { if (bm2) launch(gemv_q80<4, 16, 2>, blk / 2, 512, st, a); else launch(gemv_q80<4, 16, 1>, blk, 512, st, a); }
      else { if (bm2) launch(gemv_q80<8, 16, 2>, blk / 2, 512, st, a); else launch(gemv_q80<8, 16, 1>, blk, 512, st, a); }
    } else {
      if (R <= 8) launch(gemv_q80<1, 8, 1>, blk, 256, st, a);
      else if (R <= 16) { if (bm2) launch(gemv_q80<2, 8, 2>, blk / 2, 256, st, a); else launch(gemv_q80<2, 8, 1>, blk, 256, st, a); }
      else if (R <= 32) { if (bm2) launch(gemv_q80<4, 8, 2>, blk / 2, 256, st, a); else launch(gemv_q80<4, 8, 1>, blk, 256, st, a); }
      else { if (bm2) launch(gemv_q80<8, 8, 2>, blk / 2, 256, st, a); else launch(gemv_q80<8, 8, 1>, blk, 256, st, a); }
    }
  } else if (nw == 16) {
    if (R <= 8) launch(gemv_mma<1, 16>, blk, 512, st, a); else if (R <= 16) launch(gemv_mma<2, 16>, blk, 512, st, a);
    else if (R <= 32) launch(gemv_mma<4, 16>, blk, 512, st, a); else launch(gemv_mma<8, 16>, blk, 512, st, a);
  } else {
    if (R <= 8) launch(gemv_mma<1, 8>, blk, 256, st, a); else if (R <= 16) launch(gemv_mma<2, 8>, blk, 256, st, a);
    else if (R <= 32) launch(gemv_mma<4, 8>, blk, 256, st, a); else launch(gemv_mma<8, 8>, blk, 256, st, a);
  }
}

static int bucket(int n) { return n > 32 ? 64 : n > 16 ? 32 : n > 8 ? 16 : n > 4 ? 8 : n > 2 ? 4 : n > 1 ? 2 : 1; }

