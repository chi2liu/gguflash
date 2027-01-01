// Single shared translation unit for generic quantized GEMV dispatch (avoids duplicating 400+ fatbin kernels per model TU).
#include "cuda/abi/sys.h"

namespace gguflash_gemv_impl {
#include "cuda/abi/prelude.cuh"
#include "cuda/kernels/common/gemv.cuh"

static bool pdl_device() {
  static int cc = -1;
  if (cc < 0) {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev));
  }
  return cc >= 9;
}

template <typename... KArgs, typename... Args>
static void launch_pdl(int pdl, unsigned pdlmask, int kid, void (*kern)(KArgs...),
                       dim3 grid, dim3 block, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = (pdl && pdl_device() && ((pdlmask >> kid) & 1)) ? 1 : 0;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, kern, args...));
}

static MSeg to_mseg(const gguflash_gemv::Seg& s) {
  MSeg m{};
  m.fmt = s.fmt; m.N = s.N; m.block0 = s.block0; m.ldo = s.ldo; m.mode = s.mode;
  m.p0 = s.p0; m.p1 = s.p1; m.p2 = s.p2; m.p3 = s.p3; m.out = s.out;
  return m;
}

static float* get_sk_buf_impl(cudaStream_t st) {
  static float* p = nullptr;
  if (!p) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return nullptr;
    CK(cudaMalloc(&p, (size_t)4 * MAXR * 8192 * sizeof(float)));
  }
  return p;
}

template <int NT, int NW, int SK>
static bool launch_spec_fmt(int fmt, int blk, const MArgs& a, cudaStream_t st, int pdl, unsigned pdlmask, int kid) {
  dim3 gr(blk, SK);
  switch (fmt) {
    case F_Q4K:   launch_pdl(pdl, pdlmask, kid, gemv_q4k_s<NT, NW, SK>,   gr, NW * 32, st, a); return true;
    case F_Q5K:   launch_pdl(pdl, pdlmask, kid, gemv_q5k_s<NT, NW, SK>,   gr, NW * 32, st, a); return true;
    case F_IQ4XS: launch_pdl(pdl, pdlmask, kid, gemv_iq4xs_s<NT, NW, SK>, gr, NW * 32, st, a); return true;
    case F_IQ4NL: launch_pdl(pdl, pdlmask, kid, gemv_iq4nl_s<NT, NW, SK>, gr, NW * 32, st, a); return true;
    case F_Q6K:   launch_pdl(pdl, pdlmask, kid, gemv_q6k_s<NT, NW, SK>,   gr, NW * 32, st, a); return true;
    case F_Q80:   launch_pdl(pdl, pdlmask, kid, gemv_q80_s<NT, NW, SK>,   gr, NW * 32, st, a); return true;
    default: return false;
  }
}

template <int NW, int SK>
static bool launch_spec_R(int R, int fmt, int blk, const MArgs& a, cudaStream_t st, int pdl, unsigned pdlmask, int kid) {
  if (R <= 8)  return launch_spec_fmt<1, NW, SK>(fmt, blk, a, st, pdl, pdlmask, kid);
  if (R <= 16) return launch_spec_fmt<2, NW, SK>(fmt, blk, a, st, pdl, pdlmask, kid);
  if (R <= 32) return launch_spec_fmt<4, NW, SK>(fmt, blk, a, st, pdl, pdlmask, kid);
  return launch_spec_fmt<8, NW, SK>(fmt, blk, a, st, pdl, pdlmask, kid);
}

static bool gemv_sk_raw_impl(int R, const int8_t* xB, const float2* xsc, int K, MSeg seg,
                             int sk, float* skbuf, cudaStream_t st, int nw,
                             int pdl, unsigned pdlmask, int kid) {
  MArgs a{}; a.xB = xB; a.xsc = xsc; a.K = K; a.R = R; a.nseg = 1;
  seg.block0 = 0; seg.out = skbuf; seg.ldo = seg.N; seg.mode = 0;
  a.seg[0] = seg;
  const int blk = seg.N / 16;
  if (sk == 2 && nw == 8) return launch_spec_R<8, 2>(R, seg.fmt, blk, a, st, pdl, pdlmask, kid);
  if (sk == 2 && nw == 6) return launch_spec_R<6, 2>(R, seg.fmt, blk, a, st, pdl, pdlmask, kid);
  if (sk == 2 && nw == 3) return launch_spec_R<3, 2>(R, seg.fmt, blk, a, st, pdl, pdlmask, kid);
  if (sk == 2)            return launch_spec_R<4, 2>(R, seg.fmt, blk, a, st, pdl, pdlmask, kid);
  if (sk == 3 && nw == 2) return launch_spec_R<2, 3>(R, seg.fmt, blk, a, st, pdl, pdlmask, kid);
  if (sk == 3 && nw == 3) return launch_spec_R<3, 3>(R, seg.fmt, blk, a, st, pdl, pdlmask, kid);
  if (sk == 3)            return launch_spec_R<4, 3>(R, seg.fmt, blk, a, st, pdl, pdlmask, kid);
  if (sk == 4)            return launch_spec_R<4, 4>(R, seg.fmt, blk, a, st, pdl, pdlmask, kid);
  return false;
}

static void gemv_impl(int R, const int8_t* xB, const float2* xsc, int K,
                      const gguflash_gemv::Seg* in_segs, int nseg, cudaStream_t st,
                      int g_nw, int g_nw_deep, int pdl, unsigned pdlmask, int kid) {
  if (nseg <= 0) return;
  MSeg segs[4];
  for (int i = 0; i < nseg; i++) segs[i] = to_mseg(in_segs[i]);
  const int nsb = K >> 8;
  bool all_same = true;
  for (int i = 1; i < nseg; i++) all_same &= (segs[i].fmt == segs[0].fmt);
  MArgs a; a.xB = xB; a.xsc = xsc; a.K = K; a.R = R; a.nseg = nseg;
  int blk = 0;
  for (int i = 0; i < nseg; i++) { segs[i].block0 = blk; blk += segs[i].N / 16; a.seg[i] = segs[i]; }
  const int fmt0 = segs[0].fmt;
  if (all_same && nseg == 1 && blk <= 384 && K >= 16384 && segs[0].N <= 8192 && fmt0 != F_NVFP4) {
    const int sk = (fmt0 == F_Q80) ? 4 : 2;
    const int sk_nw = (fmt0 == F_IQ4XS) ? 8 : 4;
    float* sb = get_sk_buf_impl(st);
    if (sb && gemv_sk_raw_impl(R, xB, xsc, K, segs[0], sk, sb, st, sk_nw, pdl, pdlmask, kid)) {
      if (sk == 4) launch_pdl(pdl, pdlmask, kid, gemv_sk_reduce<4>, dim3((segs[0].N + 255) / 256, R), 256, st, (const float*)sb, segs[0].out, segs[0].N, segs[0].ldo, R, segs[0].mode);
      else         launch_pdl(pdl, pdlmask, kid, gemv_sk_reduce<2>, dim3((segs[0].N + 255) / 256, R), 256, st, (const float*)sb, segs[0].out, segs[0].N, segs[0].ldo, R, segs[0].mode);
      return;
    }
  }
  if ((nsb % 8 != 0) && (nsb % 4 == 0)) {
    if (nsb % 10 == 0 && blk <= 160) {
      if (all_same && fmt0 != F_NVFP4 && launch_spec_R<10, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid)) return;
      if (R <= 8)       launch_pdl(pdl, pdlmask, kid, gemv_mma<1, 10>, blk, 320, st, a);
      else if (R <= 16) launch_pdl(pdl, pdlmask, kid, gemv_mma<2, 10>, blk, 320, st, a);
      else if (R <= 32) launch_pdl(pdl, pdlmask, kid, gemv_mma<4, 10>, blk, 320, st, a);
      else              launch_pdl(pdl, pdlmask, kid, gemv_mma<8, 10>, blk, 320, st, a);
      return;
    }
    if (blk > 160 && blk <= 512) {
      if (all_same && fmt0 != F_NVFP4 && launch_spec_R<8, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid)) return;
      if (R <= 8) {
        bool no_nvfp4 = true, has_q6k = false;
        for (int i = 0; i < nseg; i++) { no_nvfp4 &= (segs[i].fmt != F_NVFP4); has_q6k |= (segs[i].fmt == F_Q6K); }
        if (no_nvfp4) {
          if (has_q6k) launch_pdl(pdl, pdlmask, kid, gemv_mma_w8<1, 8, 4, true>,  blk, 128, st, a);
          else         launch_pdl(pdl, pdlmask, kid, gemv_mma_w8<1, 8, 4, false>, blk, 128, st, a);
        } else         launch_pdl(pdl, pdlmask, kid, gemv_mma<1, 8>, blk, 256, st, a);
      } else if (R <= 16) {
        bool no_nvfp4 = true, has_q6k = false;
        for (int i = 0; i < nseg; i++) { no_nvfp4 &= (segs[i].fmt != F_NVFP4); has_q6k |= (segs[i].fmt == F_Q6K); }
        if (no_nvfp4) {
          if (has_q6k) launch_pdl(pdl, pdlmask, kid, gemv_mma_w8<2, 4, 4, true>,  blk, 128, st, a);
          else         launch_pdl(pdl, pdlmask, kid, gemv_mma_w8<2, 4, 4, false>, blk, 128, st, a);
        } else         launch_pdl(pdl, pdlmask, kid, gemv_mma<2, 8>, blk, 256, st, a);
      } else if (R <= 32) launch_pdl(pdl, pdlmask, kid, gemv_mma<4, 8>, blk, 256, st, a);
      else                launch_pdl(pdl, pdlmask, kid, gemv_mma<8, 8>, blk, 256, st, a);
      return;
    }
    if (all_same && fmt0 != F_NVFP4 && blk > 512 && launch_spec_R<4, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid)) return;
    if (blk > 512) {
      bool no_nvfp4 = true;
      for (int i = 0; i < nseg; i++) no_nvfp4 &= (segs[i].fmt != F_NVFP4);
      if (no_nvfp4) {
        if (R <= 8) {
          bool has_q6k = false; for (int i = 0; i < nseg; i++) has_q6k |= (segs[i].fmt == F_Q6K);
          if (blk > 1056) {
            if (has_q6k) launch_pdl(pdl, pdlmask, kid, gemv_mma_w8<1, 6, 4, true>,  blk, 128, st, a);
            else         launch_pdl(pdl, pdlmask, kid, gemv_mma_w8<1, 6, 4, false>, blk, 128, st, a);
          } else {
            if (has_q6k) launch_pdl(pdl, pdlmask, kid, gemv_mma_w8<1, 8, 4, true>,  blk, 128, st, a);
            else         launch_pdl(pdl, pdlmask, kid, gemv_mma_w8<1, 8, 4, false>, blk, 128, st, a);
          }
          return;
        }
        if (R <= 16) {
          bool has_q6k = false; for (int i = 0; i < nseg; i++) has_q6k |= (segs[i].fmt == F_Q6K);
          if (has_q6k) launch_pdl(pdl, pdlmask, kid, gemv_mma_w8<2, 4, 4, true>,  blk, 128, st, a);
          else         launch_pdl(pdl, pdlmask, kid, gemv_mma_w8<2, 4, 4, false>, blk, 128, st, a);
          return;
        }
      }
      if (R <= 8)       launch_pdl(pdl, pdlmask, kid, gemv_mma<1, 4>, blk, 128, st, a);
      else if (R <= 16) launch_pdl(pdl, pdlmask, kid, gemv_mma<2, 4>, blk, 128, st, a);
      else if (R <= 32) launch_pdl(pdl, pdlmask, kid, gemv_mma<4, 4>, blk, 128, st, a);
      else              launch_pdl(pdl, pdlmask, kid, gemv_mma<8, 4>, blk, 128, st, a);
      return;
    }
    if (all_same && fmt0 != F_NVFP4 && launch_spec_R<4, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid)) return;
    if (R <= 8)       launch_pdl(pdl, pdlmask, kid, gemv_mma<1, 4>, blk, 128, st, a);
    else if (R <= 16) launch_pdl(pdl, pdlmask, kid, gemv_mma<2, 4>, blk, 128, st, a);
    else if (R <= 32) launch_pdl(pdl, pdlmask, kid, gemv_mma<4, 4>, blk, 128, st, a);
    else              launch_pdl(pdl, pdlmask, kid, gemv_mma<8, 4>, blk, 128, st, a);
    return;
  }
  if (all_same && fmt0 != F_NVFP4 && (nsb % 2 == 0) && (nsb % 4 != 0)) {
    if (nsb == 26) {
      if (blk <= 600) { if (launch_spec_R<13, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid)) return; }
      if (launch_spec_R<4, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid)) return;
    } else if (nsb == 78) {
      if (nseg == 1 && blk <= 512 && segs[0].N <= 8192) {
        float* sb = get_sk_buf_impl(st);
        if (sb && gemv_sk_raw_impl(R, xB, xsc, K, segs[0], 3, sb, st, 2, pdl, pdlmask, kid)) {
          launch_pdl(pdl, pdlmask, kid, gemv_sk_reduce<3>, dim3((segs[0].N + 255) / 256, R), 256, st, (const float*)sb, segs[0].out, segs[0].N, segs[0].ldo, R, segs[0].mode);
          return;
        }
      }
      if (launch_spec_R<6, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid)) return;
    }
  }
  if (all_same && fmt0 != F_NVFP4 && (nsb == 9 || nsb == 27)) {
    if (nsb == 9 && blk > 512) { if (launch_spec_R<3, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid)) return; }
    else                       { if (launch_spec_R<9, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid)) return; }
  }
  if (all_same && fmt0 != F_NVFP4 && K == 512) {
    if (launch_spec_R<2, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid)) return;
  }
  if (all_same && fmt0 != F_NVFP4 && blk <= 512 && K == 4096) {
    if (launch_spec_R<8, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid)) return;
  }
  const int nw = (K >= 8192) ? g_nw_deep : g_nw;
  bool all_q4k = true, all_q80 = true, div32 = true;
  for (int i = 0; i < nseg; i++) { all_q4k &= (segs[i].fmt == F_Q4K); all_q80 &= (segs[i].fmt == F_Q80); div32 &= ((segs[i].N & 31) == 0); }
  const bool bm2 = div32 && (R > 8) && (blk >= 256);
  if (all_q4k) {
    if (nw == 16) {
      if (R <= 8)       launch_pdl(pdl, pdlmask, kid, gemv_q4k<1, 16, 1>, blk, 512, st, a);
      else if (R <= 16) { if (bm2) launch_pdl(pdl, pdlmask, kid, gemv_q4k<2, 16, 2>, blk / 2, 512, st, a); else launch_pdl(pdl, pdlmask, kid, gemv_q4k<2, 16, 1>, blk, 512, st, a); }
      else if (R <= 32) { if (bm2) launch_pdl(pdl, pdlmask, kid, gemv_q4k<4, 16, 2>, blk / 2, 512, st, a); else launch_pdl(pdl, pdlmask, kid, gemv_q4k<4, 16, 1>, blk, 512, st, a); }
      else              launch_pdl(pdl, pdlmask, kid, gemv_q4k<8, 16, 1>, blk, 512, st, a);
    } else {
      if (R <= 8)       launch_pdl(pdl, pdlmask, kid, gemv_q4k<1, 8, 1>, blk, 256, st, a);
      else if (R <= 16) { if (bm2) launch_pdl(pdl, pdlmask, kid, gemv_q4k<2, 8, 2>, blk / 2, 256, st, a); else launch_pdl(pdl, pdlmask, kid, gemv_q4k<2, 8, 1>, blk, 256, st, a); }
      else if (R <= 32) { if (bm2) launch_pdl(pdl, pdlmask, kid, gemv_q4k<4, 8, 2>, blk / 2, 256, st, a); else launch_pdl(pdl, pdlmask, kid, gemv_q4k<4, 8, 1>, blk, 256, st, a); }
      else              { if (bm2) launch_pdl(pdl, pdlmask, kid, gemv_q4k<8, 8, 2>, blk / 2, 256, st, a); else launch_pdl(pdl, pdlmask, kid, gemv_q4k<8, 8, 1>, blk, 256, st, a); }
    }
  } else if (all_q80) {
    if (nw == 16) {
      if (R <= 8)       launch_pdl(pdl, pdlmask, kid, gemv_q80<1, 16, 1>, blk, 512, st, a);
      else if (R <= 16) { if (bm2) launch_pdl(pdl, pdlmask, kid, gemv_q80<2, 16, 2>, blk / 2, 512, st, a); else launch_pdl(pdl, pdlmask, kid, gemv_q80<2, 16, 1>, blk, 512, st, a); }
      else if (R <= 32) { if (bm2) launch_pdl(pdl, pdlmask, kid, gemv_q80<4, 16, 2>, blk / 2, 512, st, a); else launch_pdl(pdl, pdlmask, kid, gemv_q80<4, 16, 1>, blk, 512, st, a); }
      else              { if (bm2) launch_pdl(pdl, pdlmask, kid, gemv_q80<8, 16, 2>, blk / 2, 512, st, a); else launch_pdl(pdl, pdlmask, kid, gemv_q80<8, 16, 1>, blk, 512, st, a); }
    } else {
      if (R <= 8)       launch_pdl(pdl, pdlmask, kid, gemv_q80<1, 8, 1>, blk, 256, st, a);
      else if (R <= 16) { if (bm2) launch_pdl(pdl, pdlmask, kid, gemv_q80<2, 8, 2>, blk / 2, 256, st, a); else launch_pdl(pdl, pdlmask, kid, gemv_q80<2, 8, 1>, blk, 256, st, a); }
      else if (R <= 32) { if (bm2) launch_pdl(pdl, pdlmask, kid, gemv_q80<4, 8, 2>, blk / 2, 256, st, a); else launch_pdl(pdl, pdlmask, kid, gemv_q80<4, 8, 1>, blk, 256, st, a); }
      else              { if (bm2) launch_pdl(pdl, pdlmask, kid, gemv_q80<8, 8, 2>, blk / 2, 256, st, a); else launch_pdl(pdl, pdlmask, kid, gemv_q80<8, 8, 1>, blk, 256, st, a); }
    }
  } else if (all_same && fmt0 != F_NVFP4) {
    if (nw == 16) launch_spec_R<16, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid);
    else          launch_spec_R<8, 1>(R, fmt0, blk, a, st, pdl, pdlmask, kid);
  } else if (nw == 16) {
    if (R <= 8)       launch_pdl(pdl, pdlmask, kid, gemv_mma<1, 16>, blk, 512, st, a);
    else if (R <= 16) launch_pdl(pdl, pdlmask, kid, gemv_mma<2, 16>, blk, 512, st, a);
    else if (R <= 32) launch_pdl(pdl, pdlmask, kid, gemv_mma<4, 16>, blk, 512, st, a);
    else              launch_pdl(pdl, pdlmask, kid, gemv_mma<8, 16>, blk, 512, st, a);
  } else {
    if (R <= 8)       launch_pdl(pdl, pdlmask, kid, gemv_mma<1, 8>, blk, 256, st, a);
    else if (R <= 16) launch_pdl(pdl, pdlmask, kid, gemv_mma<2, 8>, blk, 256, st, a);
    else if (R <= 32) launch_pdl(pdl, pdlmask, kid, gemv_mma<4, 8>, blk, 256, st, a);
    else              launch_pdl(pdl, pdlmask, kid, gemv_mma<8, 8>, blk, 256, st, a);
  }
}

}  // namespace gguflash_gemv_impl

namespace gguflash_gemv {

float* get_sk_buf(cudaStream_t st) {
  return gguflash_gemv_impl::get_sk_buf_impl(st);
}

bool dispatch_sk_raw(int R, const int8_t* xB, const float2* xsc, int K, Seg seg,
                     int sk, float* skbuf, cudaStream_t st, int nw,
                     int pdl, unsigned pdlmask, int kid) {
  return gguflash_gemv_impl::gemv_sk_raw_impl(
      R, xB, xsc, K, gguflash_gemv_impl::to_mseg(seg), sk, skbuf, st, nw, pdl, pdlmask, kid);
}

void dispatch(int R, const int8_t* xB, const float2* xsc, int K,
              const Seg* segs, int nseg, cudaStream_t st,
              int nw, int nw_deep, int pdl, unsigned pdlmask, int kid) {
  gguflash_gemv_impl::gemv_impl(R, xB, xsc, K, segs, nseg, st, nw, nw_deep, pdl, pdlmask, kid);
}

}  // namespace gguflash_gemv
