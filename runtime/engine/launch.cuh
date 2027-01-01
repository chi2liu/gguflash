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
static float* get_sk_buf(cudaStream_t st = nullptr) {
  return gguflash_gemv::get_sk_buf(st);
}
static bool gemv_sk_raw(int R, const int8_t* xB, const float2* xsc, int K, MSeg seg, int sk, float* skbuf, cudaStream_t st, int nw = 4) {
  gguflash_gemv::Seg s{seg.fmt, seg.N, seg.block0, seg.ldo, seg.mode, seg.p0, seg.p1, seg.p2, seg.p3, seg.out};
  return gguflash_gemv::dispatch_sk_raw(R, xB, xsc, K, s, sk, skbuf, st, nw, g_pdl, g_pdlmask, g_kid);
}

static void gemv(int R, const int8_t* xB, const float2* xsc, int K, std::vector<MSeg> segs, cudaStream_t st) {
  if (segs.empty()) return;
  gguflash_gemv::Seg gs[4];
  const int n = (int)segs.size();
  for (int i = 0; i < n; i++)
    gs[i] = {segs[i].fmt, segs[i].N, segs[i].block0, segs[i].ldo, segs[i].mode, segs[i].p0, segs[i].p1, segs[i].p2, segs[i].p3, segs[i].out};
  gguflash_gemv::dispatch(R, xB, xsc, K, gs, n, st, g_nw, g_nw_deep, g_pdl, g_pdlmask, g_kid);
}

static int bucket(int n) { return n > 32 ? 64 : n > 16 ? 32 : n > 8 ? 16 : n > 4 ? 8 : n > 2 ? 4 : n > 1 ? 2 : 1; }

