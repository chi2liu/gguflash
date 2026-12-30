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
  static float* p = nullptr;
  if (!p) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return nullptr;
    CK(cudaMalloc(&p, (size_t)4 * MAXR * 8192 * sizeof(float)));
  }
  return p;
}
template <int NT, int NW, int SK>
static bool launch_spec_fmt(int fmt, int blk, const MArgs& a, cudaStream_t st) {
  dim3 gr(blk, SK);
  switch (fmt) {
    case F_Q4K:   launch(gemv_q4k_s<NT, NW, SK>,   gr, NW * 32, st, a); return true;
    case F_Q5K:   launch(gemv_q5k_s<NT, NW, SK>,   gr, NW * 32, st, a); return true;
    case F_IQ4XS: launch(gemv_iq4xs_s<NT, NW, SK>, gr, NW * 32, st, a); return true;
    case F_IQ4NL: launch(gemv_iq4nl_s<NT, NW, SK>, gr, NW * 32, st, a); return true;
    case F_Q6K:   launch(gemv_q6k_s<NT, NW, SK>,   gr, NW * 32, st, a); return true;
    case F_Q80:   launch(gemv_q80_s<NT, NW, SK>,   gr, NW * 32, st, a); return true;
    default: return false;
  }
}
template <int NW, int SK>
static bool launch_spec_R(int R, int fmt, int blk, const MArgs& a, cudaStream_t st) {
  if (R <= 8) return launch_spec_fmt<1, NW, SK>(fmt, blk, a, st);
  if (R <= 16) return launch_spec_fmt<2, NW, SK>(fmt, blk, a, st);
  if (R <= 32) return launch_spec_fmt<4, NW, SK>(fmt, blk, a, st);
  return launch_spec_fmt<8, NW, SK>(fmt, blk, a, st);
}
static bool gemv_sk_raw(int R, const int8_t* xB, const float2* xsc, int K, MSeg seg, int sk, float* skbuf, cudaStream_t st, int nw = 4) {
  MArgs a{}; a.xB = xB; a.xsc = xsc; a.K = K; a.R = R; a.nseg = 1;
  seg.block0 = 0; seg.out = skbuf; seg.ldo = seg.N; seg.mode = 0;
  a.seg[0] = seg;
  const int blk = seg.N / 16;
  if (sk == 2 && nw == 8) return launch_spec_R<8, 2>(R, seg.fmt, blk, a, st);
  if (sk == 2 && nw == 6) return launch_spec_R<6, 2>(R, seg.fmt, blk, a, st);
  if (sk == 2 && nw == 3) return launch_spec_R<3, 2>(R, seg.fmt, blk, a, st);
  if (sk == 2) return launch_spec_R<4, 2>(R, seg.fmt, blk, a, st);
  if (sk == 3 && nw == 2) return launch_spec_R<2, 3>(R, seg.fmt, blk, a, st);
  if (sk == 3 && nw == 3) return launch_spec_R<3, 3>(R, seg.fmt, blk, a, st);
  if (sk == 3) return launch_spec_R<4, 3>(R, seg.fmt, blk, a, st);
  if (sk == 4) return launch_spec_R<4, 4>(R, seg.fmt, blk, a, st);
  return false;
}

static void gemv(int R, const int8_t* xB, const float2* xsc, int K, std::vector<MSeg> segs, cudaStream_t st) {
  if (segs.empty()) return;
  const int nsb = K >> 8;
  bool all_same = true;
  for (size_t i = 1; i < segs.size(); i++) all_same &= (segs[i].fmt == segs[0].fmt);
  // Mixed-format calls stay fused in ONE launch (zero extra kernel overhead / zero wave-tail loss);
  // when nsb % 8 != 0 && nsb % 4 == 0 (e.g. K=5120 -> nsb=20), dispatch balanced NW=4 below.
  MArgs a; a.xB = xB; a.xsc = xsc; a.K = K; a.R = R; a.nseg = (int)segs.size();
  int blk = 0;
  for (size_t i = 0; i < segs.size(); i++) { segs[i].block0 = blk; blk += segs[i].N / 16; a.seg[i] = segs[i]; }
  const int fmt0 = segs[0].fmt;
  if (all_same && segs.size() == 1 && blk <= 384 && K >= 16384 && segs[0].N <= 8192 && fmt0 != F_NVFP4) {
    const int sk = (fmt0 == F_Q80) ? 4 : 2;
    const int sk_nw = (fmt0 == F_IQ4XS) ? 8 : 4;
    float* sb = get_sk_buf(st);
    if (sb && gemv_sk_raw(R, xB, xsc, K, segs[0], sk, sb, st, sk_nw)) {
      if (sk == 4) launch(gemv_sk_reduce<4>, dim3((segs[0].N + 255) / 256, R), 256, st, (const float*)sb, segs[0].out, segs[0].N, segs[0].ldo, R, segs[0].mode);
      else         launch(gemv_sk_reduce<2>, dim3((segs[0].N + 255) / 256, R), 256, st, (const float*)sb, segs[0].out, segs[0].N, segs[0].ldo, R, segs[0].mode);
      return;
    }
  }
  if ((nsb % 8 != 0) && (nsb % 4 == 0)) {
    // Wave-matched NW for K=5120 (nsb=20) on SM90 (row-invariant: depends only on (K, blk, fmt)):
    // - blk <= 160 (e.g. draft ckp/mkp blk=80, ctx kv blk=128): NW=10 (2 SB/warp exact, 2.5x SM occupancy)
    // - blk in [512, 1280] (e.g. attn_qkv blk=896, gdn_in blk=1030): NW=10 for blk<=960 (3.39 waves, 0% imbalance), NW=8 for >960 (2.60 waves, 3 CTA/SM)
    // - blk in (160, 512) (e.g. draft qkv blk=384): NW=8 (384/396 = 0.97 waves!)
    // - blk >= 1536 (ffn_gu blk=2176, lm_head blk=15520): NW=4 (6 CTA/SM, 0% warp imbalance)
    if (nsb % 10 == 0 && blk <= 160) {
      if (all_same && fmt0 != F_NVFP4 && launch_spec_R<10, 1>(R, fmt0, blk, a, st)) return;
      if (R <= 8) launch(gemv_mma<1, 10>, blk, 320, st, a);
      else if (R <= 16) launch(gemv_mma<2, 10>, blk, 320, st, a);
      else if (R <= 32) launch(gemv_mma<4, 10>, blk, 320, st, a);
      else launch(gemv_mma<8, 10>, blk, 320, st, a);
      return;
    }
    if (blk > 160 && blk <= 512) {
      if (all_same && fmt0 != F_NVFP4 && launch_spec_R<8, 1>(R, fmt0, blk, a, st)) return;
      if (R <= 8) {
        bool no_nvfp4 = true, has_q6k = false;
        for (const auto& sg : segs) { no_nvfp4 &= (sg.fmt != F_NVFP4); has_q6k |= (sg.fmt == F_Q6K); }
        if (no_nvfp4) {
          if (has_q6k) launch(gemv_mma_w8<1, 8, 4, true>,  blk, 128, st, a);
          else         launch(gemv_mma_w8<1, 8, 4, false>, blk, 128, st, a);
        } else         launch(gemv_mma<1, 8>, blk, 256, st, a);
      }
      else if (R <= 16) {
        bool no_nvfp4 = true, has_q6k = false;
        for (const auto& sg : segs) { no_nvfp4 &= (sg.fmt != F_NVFP4); has_q6k |= (sg.fmt == F_Q6K); }
        if (no_nvfp4) {
          if (has_q6k) launch(gemv_mma_w8<2, 4, 4, true>,  blk, 128, st, a);
          else         launch(gemv_mma_w8<2, 4, 4, false>, blk, 128, st, a);
        } else launch(gemv_mma<2, 8>, blk, 256, st, a);
      }
      else if (R <= 32) launch(gemv_mma<4, 8>, blk, 256, st, a);
      else launch(gemv_mma<8, 8>, blk, 256, st, a);
      return;
    }
    if (all_same && fmt0 != F_NVFP4 && blk > 512 && launch_spec_R<4, 1>(R, fmt0, blk, a, st)) return;
    if (blk > 512) {
      bool no_nvfp4 = true;
      for (const auto& sg : segs) no_nvfp4 &= (sg.fmt != F_NVFP4);
      if (no_nvfp4) {
        if (R <= 8)  {
          bool has_q6k = false; for (const auto& sg : segs) has_q6k |= (sg.fmt == F_Q6K);
          if (blk > 1056) {
            if (has_q6k) launch(gemv_mma_w8<1, 6, 4, true>,  blk, 128, st, a);
            else         launch(gemv_mma_w8<1, 6, 4, false>, blk, 128, st, a);
          } else {
            if (has_q6k) launch(gemv_mma_w8<1, 8, 4, true>,  blk, 128, st, a);
            else         launch(gemv_mma_w8<1, 8, 4, false>, blk, 128, st, a);
          }
          return;
        }
        if (R <= 16) {
          bool has_q6k = false; for (const auto& sg : segs) has_q6k |= (sg.fmt == F_Q6K);
          if (has_q6k) launch(gemv_mma_w8<2, 4, 4, true>,  blk, 128, st, a);
          else         launch(gemv_mma_w8<2, 4, 4, false>, blk, 128, st, a);
          return;
        }
      }
      if (R <= 8) launch(gemv_mma<1, 4>, blk, 128, st, a);
      else if (R <= 16) launch(gemv_mma<2, 4>, blk, 128, st, a);
      else if (R <= 32) launch(gemv_mma<4, 4>, blk, 128, st, a);
      else launch(gemv_mma<8, 4>, blk, 128, st, a);
      return;
    }
    if (all_same && fmt0 != F_NVFP4 && launch_spec_R<4, 1>(R, fmt0, blk, a, st)) return;
    if (R <= 8) launch(gemv_mma<1, 4>, blk, 128, st, a);
    else if (R <= 16) launch(gemv_mma<2, 4>, blk, 128, st, a);
    else if (R <= 32) launch(gemv_mma<4, 4>, blk, 128, st, a);
    else launch(gemv_mma<8, 4>, blk, 128, st, a);
    return;
  }
  // Exact zero-imbalance dispatch for nsb=26 (K=6656) and nsb=78 (K=19968) (Muse-Glimmer-1.5-30B target & draft)
  if (all_same && fmt0 != F_NVFP4 && (nsb % 2 == 0) && (nsb % 4 != 0)) {
    if (nsb == 26) {
      if (blk <= 600) { if (launch_spec_R<13, 1>(R, fmt0, blk, a, st)) return; }
      if (launch_spec_R<4, 1>(R, fmt0, blk, a, st)) return;
    } else if (nsb == 78) {
      if (segs.size() == 1 && blk <= 512 && segs[0].N <= 8192) {
        float* sb = get_sk_buf(st);
        if (sb && gemv_sk_raw(R, xB, xsc, K, segs[0], 3, sb, st, 2)) {
          launch(gemv_sk_reduce<3>, dim3((segs[0].N + 255) / 256, R), 256, st, (const float*)sb, segs[0].out, segs[0].N, segs[0].ldo, R, segs[0].mode);
          return;
        }
      }
      if (launch_spec_R<6, 1>(R, fmt0, blk, a, st)) return;
    }
  }
  // Exact zero-imbalance dispatch for nsb=9 (K=2304) and nsb=27 (K=6912) (Inkling-2-Mini target & draft)
  if (all_same && fmt0 != F_NVFP4 && (nsb == 9 || nsb == 27)) {
    if (nsb == 9 && blk > 512) { if (launch_spec_R<3, 1>(R, fmt0, blk, a, st)) return; }
    else                       { if (launch_spec_R<9, 1>(R, fmt0, blk, a, st)) return; }
  }
  // Exact zero-imbalance dispatch for K=512 (nsb=2, e.g. Qwen3.6/4 shared expert down)
  if (all_same && fmt0 != F_NVFP4 && K == 512) {
    if (launch_spec_R<2, 1>(R, fmt0, blk, a, st)) return;
  }
  // Specialized streaming path for K=4096 blk<=512 (covers Qwen3-8B, Qwen3.6/4, Muse attn_o)
  if (all_same && fmt0 != F_NVFP4 && blk <= 512 && K == 4096) {
    if (launch_spec_R<8, 1>(R, fmt0, blk, a, st)) return;
  }
  const int nw = (K >= 8192) ? g_nw_deep : g_nw;   // K-split width depends on K only, never on R: row results are independent of batch shape
  bool all_q4k = true, all_q80 = true, div32 = true;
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
  } else if (all_same && fmt0 != F_NVFP4) {
    if (nw == 16) launch_spec_R<16, 1>(R, fmt0, blk, a, st);
    else          launch_spec_R<8, 1>(R, fmt0, blk, a, st);
  } else if (nw == 16) {
    if (R <= 8) launch(gemv_mma<1, 16>, blk, 512, st, a); else if (R <= 16) launch(gemv_mma<2, 16>, blk, 512, st, a);
    else if (R <= 32) launch(gemv_mma<4, 16>, blk, 512, st, a); else launch(gemv_mma<8, 16>, blk, 512, st, a);
  } else {
    if (R <= 8) launch(gemv_mma<1, 8>, blk, 256, st, a); else if (R <= 16) launch(gemv_mma<2, 8>, blk, 256, st, a);
    else if (R <= 32) launch(gemv_mma<4, 8>, blk, 256, st, a); else launch(gemv_mma<8, 8>, blk, 256, st, a);
  }
}

static int bucket(int n) { return n > 32 ? 64 : n > 16 ? 32 : n > 8 ? 16 : n > 4 ? 8 : n > 2 ? 4 : n > 1 ? 2 : 1; }

