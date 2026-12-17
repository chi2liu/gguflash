#pragma once
#include "cuda/kernels/shared/qwen35_lanes.cuh"
// ------------------------------------------------------------------ GDN kernels













// ------------------------------------------------------------------ large-batch prefill kernels (fp16 activations, cuBLAS GEMMs)
__global__ void __launch_bounds__(1024) rms_half5(const float* x, const float* w, half* xh, float eps) {   // K = 5120
  const int tid = threadIdx.x, r = blockIdx.x, warp = tid >> 5, lane = tid & 31;
  float v[5], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 5; i++) { v[i] = x[(size_t)r * Q_H + tid * 5 + i]; ss += v[i] * v[i]; }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) / Q_H + eps);
#pragma unroll
  for (int i = 0; i < 5; i++) xh[(size_t)r * Q_H + tid * 5 + i] = __float2half(v[i] * rs * w[tid * 5 + i]);
}


__global__ void silu_half(const float* g1, const float* g2, half* fh) {
  const size_t i = (size_t)blockIdx.x * Q_FF + blockIdx.y * 256 + threadIdx.x; const float g = g1[i], u = g2[i];
  fh[i] = __float2half(g / (1.f + __expf(-g)) * u);
}






