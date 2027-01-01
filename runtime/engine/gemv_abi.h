#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace gguflash_gemv {

struct Seg {
  int fmt, N, block0, ldo, mode;
  const void *p0, *p1, *p2, *p3;
  float* out;
};

float* get_sk_buf(cudaStream_t st = nullptr);
bool dispatch_sk_raw(int R, const int8_t* xB, const float2* xsc, int K, Seg seg,
                     int sk, float* skbuf, cudaStream_t st, int nw,
                     int pdl, unsigned pdlmask, int kid);
void dispatch(int R, const int8_t* xB, const float2* xsc, int K,
              const Seg* segs, int nseg, cudaStream_t st,
              int nw, int nw_deep, int pdl, unsigned pdlmask, int kid);

}  // namespace gguflash_gemv
