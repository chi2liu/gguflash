#pragma once
#include "cuda/kernels/shared/qwen35_lanes.cuh"
// ------------------------------------------------------------------ GDN kernels









// ------------------------------------------------------------------ MoE / small-dense kernels
// Q8_0 embedding row lookup (token from ctl): x[r] = dequant(emb[tok])
__global__ void embed_q80(const uint8_t* emb, const Ctl* ctl, float* x, int K) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x; const uint8_t* row = emb + (size_t)ctl->tok[r] * (K / 32) * 34;
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    const uint8_t* b = row + (i >> 5) * 34;
    x[(size_t)r * K + i] = __half2float(*(const half*)b) * (float)(int8_t)b[2 + (i & 31)];
  }
}
// rmsnorm(x)*w -> fp32 copy hn, int8 fragments (row-packed layout xB) and, when xT != null, one-row-per-tile fragments (row r in tile r) for the expert GEMVs. K = GPW*1024
template <int GPW>
__global__ void __launch_bounds__(1024) rms_dual(const float* x, const float* w, int8_t* xB, float2* xsc, float* hn, int8_t* xT, float2* xTsc, float eps) {
  pdl_trigger();
  const float wprefetch = w[threadIdx.x]; (void)wprefetch;
  pdl_wait();
  constexpr int K = GPW * 1024, NG = K / 32;
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* xr = x + (size_t)r * K;
  float v[GPW], wv[GPW]; float ss = 0.f;
#pragma unroll
  for (int i = 0; i < GPW; i++) { const int gi = warp * GPW + i; v[i] = xr[gi * 32 + lane]; wv[i] = w[gi * 32 + lane]; ss += v[i] * v[i]; }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) / K + eps);
#pragma unroll
  for (int i = 0; i < GPW; i++) {
    const int gi = warp * GPW + i; const float o = v[i] * rs * wv[i];
    hn[(size_t)r * K + gi * 32 + lane] = o;
    quant_store(o, r, gi, NG, xB, xsc, lane);
    if (xT) quant_store(o, 8 * r, gi, NG, xT, xTsc, lane);
  }
}
// Fused Split-K reduce + residual add + rms_dual<GPW>: avoids separate gemv_sk_reduce + rms_dual launches
template <int GPW, int SK>
__global__ void __launch_bounds__(1024) sk_add_rms_dual(
    float* x, const float* skbuf, const float* w, int8_t* xB, float2* xsc, float* hn,
    int8_t* xT, float2* xTsc, float eps, int R) {
  pdl_trigger();
  constexpr int K = GPW * 1024, NG = K / 32;
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float wv[GPW];
#pragma unroll
  for (int i = 0; i < GPW; i++) wv[i] = w[(warp * GPW + i) * 32 + lane];
  pdl_wait();
  float* xr = x + (size_t)r * K;
  float v[GPW], ss = 0.f;
#pragma unroll
  for (int i = 0; i < GPW; i++) {
    const int idx = (warp * GPW + i) * 32 + lane;
    float sum = xr[idx];
#pragma unroll
    for (int sk = 0; sk < SK; sk++) sum += skbuf[((size_t)sk * R + r) * K + idx];
    xr[idx] = sum; v[i] = sum; ss += sum * sum;
  }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) / K + eps);
#pragma unroll
  for (int i = 0; i < GPW; i++) {
    const int gi = warp * GPW + i; const float o = v[i] * rs * wv[i];
    hn[(size_t)r * K + gi * 32 + lane] = o;
    quant_store(o, r, gi, NG, xB, xsc, lane);
    if (xT) quant_store(o, 8 * r, gi, NG, xT, xTsc, lane);
  }
}

// Weight-stationary dual FP32 GEMV: fuses beta+alpha or router+sgw, reading each weight once across up to RMAX rows
template <int RMAX = 8>
__global__ void __launch_bounds__(64) dense_f32_dual36(
    const float* w0, int N0, float* out0,
    const float* w1, int N1, float* out1,
    const float* x, int K, int R) {
  pdl_wait(); pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g_row = blockIdx.x * 2 + warp;
  const int r0 = blockIdx.y * RMAX;
  const int nr = (R - r0 < RMAX) ? (R - r0) : RMAX;
  if (g_row >= N0 + N1 || nr <= 0) return;
  const bool second = (g_row >= N0);
  const int row = second ? (g_row - N0) : g_row;
  const int ldo = second ? N1 : N0;
  const float* wr = (second ? w1 : w0) + (size_t)row * K;
  float* out = second ? out1 : out0;
  float acc[RMAX];
#pragma unroll
  for (int m = 0; m < RMAX; m++) acc[m] = 0.f;
  for (int k = lane * 4; k < K; k += 128) {
    const float4 a = __ldg((const float4*)(wr + k));
#pragma unroll
    for (int m = 0; m < RMAX; m++) {
      if (m < nr) {
        const float4 b = *(const float4*)(x + (size_t)(r0 + m) * K + k);
        acc[m] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < RMAX; m++) {
    if (m < nr) {
      const float s = warp_sum(acc[m]);
      if (lane == 0) out[(size_t)(r0 + m) * ldo + row] = s;
    }
  }
}

__global__ void moe_route_fast36(const float* lg, const float* sgate_raw, int* eid, float* wt, float* sgate) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, lane = threadIdx.x;
  float v[8]; unsigned taken = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = lg[(size_t)r * X_NE + lane + 32 * i];
  float sel[X_TOPK]; int sid[X_TOPK];
  for (int k = 0; k < X_TOPK; k++) {
    float bv = -INFINITY; int bi = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < 8; i++) if (!((taken >> i) & 1) && better(v[i], lane + 32 * i, bv, bi)) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o); if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; } }
    sel[k] = bv; sid[k] = bi;
    if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
  }
  if (lane == 0) {
    float sum = 0.f; float e[X_TOPK];
    for (int k = 0; k < X_TOPK; k++) { e[k] = expf(sel[k] - sel[0]); sum += e[k]; }
    for (int k = 0; k < X_TOPK; k++) { eid[r * X_TOPK + k] = sid[k]; wt[r * X_TOPK + k] = e[k] / sum; }
    sgate[r] = 1.f / (1.f + expf(-sgate_raw[r]));
  }
}

// Fused top-8 routing + expert grouping into qwen35moe gu layout (gu[0]=nu, gu[16+u]=e, gu[144+u]=cnt, gu[272+16*u+k]=tid)
__global__ void __launch_bounds__(256) moe_route_group36(
    const float* lg, const float* sgate_raw, int R, int* eid, float* wt, float* sgate, int* gu) {
  pdl_trigger(); pdl_wait();
  __shared__ int s_e[64], s_rank[64], s_unit[X_NE], s_cnt[64], s_nu;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int routes = R * X_TOPK;
  if (warp < R) {
    const int r = warp;
    float v[8]; unsigned taken = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = lg[(size_t)r * X_NE + lane + 32 * i];
    float sel[X_TOPK]; int sid[X_TOPK];
    for (int k = 0; k < X_TOPK; k++) {
      float bv = -INFINITY; int bi = 0x7fffffff;
#pragma unroll
      for (int i = 0; i < 8; i++) if (!((taken >> i) & 1) && better(v[i], lane + 32 * i, bv, bi)) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o); if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; } }
      sel[k] = bv; sid[k] = bi;
      if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
    }
    if (lane == 0) {
      float sum = 0.f; float e[X_TOPK];
      for (int k = 0; k < X_TOPK; k++) { e[k] = expf(sel[k] - sel[0]); sum += e[k]; }
      for (int k = 0; k < X_TOPK; k++) {
        eid[r * X_TOPK + k] = sid[k]; s_e[r * X_TOPK + k] = sid[k];
        wt[r * X_TOPK + k] = e[k] / sum;
      }
      sgate[r] = 1.f / (1.f + expf(-sgate_raw[r]));
    }
  }
  if (tid < 64) s_cnt[tid] = 0;
  __syncthreads();
  if (tid < routes) {
    const int e = s_e[tid]; int rk = 0;
    for (int i = 0; i < tid; i++) rk += (s_e[i] == e);
    s_rank[tid] = rk;
  }
  __syncthreads();
  if (tid == 0) {
    int u = 0;
    for (int i = 0; i < routes; i++) if (s_rank[i] == 0) { s_unit[s_e[i]] = u; gu[16 + u] = s_e[i]; u++; }
    s_nu = u; gu[0] = u;
  }
  __syncthreads();
  if (tid < routes) {
    const int u = s_unit[s_e[tid]];
    gu[272 + 16 * u + s_rank[tid]] = tid;
    atomicAdd(&s_cnt[u], 1);
  }
  __syncthreads();
  if (tid < s_nu) gu[144 + tid] = s_cnt[tid];
}

// out[r][n] = dot(W[n], h[r]) in fp32 (W: [N][K] fp32). grid (ceil(N/8), R), block 256: one warp per output
__global__ void dense_f32(const float* W, const float* h, float* out, int N, int K, int ldo) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, n = blockIdx.x * 8 + w;
  if (n >= N) return;
  const float* wr = W + (size_t)n * K; const float* hr = h + (size_t)r * K;
  float s = 0.f;
  for (int k = lane * 4; k < K; k += 128) {
    const float4 a = *(const float4*)(wr + k), b = *(const float4*)(hr + k);
    s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  s = warp_sum(s);
  if (lane == 0) out[(size_t)r * ldo + n] = s;
}
// top-8 of the 256 router logits (highest first, lower id wins ties), softmax over the 8, shared-expert gate sigmoid(dot(gate_shexp, h)). grid R, block 32
__global__ void moe_route(const float* lg, const float* hn, const float* sgw, int* eid, float* wt, float* sgate) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, lane = threadIdx.x;
  float v[8]; unsigned taken = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = lg[(size_t)r * X_NE + lane + 32 * i];
  float sel[X_TOPK]; int sid[X_TOPK];
  for (int k = 0; k < X_TOPK; k++) {
    float bv = -INFINITY; int bi = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < 8; i++) if (!((taken >> i) & 1) && better(v[i], lane + 32 * i, bv, bi)) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o); if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; } }
    sel[k] = bv; sid[k] = bi;
    if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
  }
  if (lane == 0) {
    float sum = 0.f; float e[X_TOPK];
    for (int k = 0; k < X_TOPK; k++) { e[k] = expf(sel[k] - sel[0]); sum += e[k]; }
    for (int k = 0; k < X_TOPK; k++) { eid[r * X_TOPK + k] = sid[k]; wt[r * X_TOPK + k] = e[k] / sum; }
  }
  float s = 0.f;
  for (int k = lane * 4; k < Q_H; k += 128) { const float4 a = *(const float4*)(sgw + k), b = *(const float4*)(hn + (size_t)r * Q_H + k); s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
  s = warp_sum(s);
  if (lane == 0) sgate[r] = 1.f / (1.f + expf(-s));
}
// silu(gate)*up per route -> one-row-per-tile fragments (route j in tile j), K = 512. grid (routes, 4), block 128
__global__ void moe_silu_quant(const float* gate, const float* up, int8_t* fT, float2* fTsc) {
  pdl_trigger(); pdl_wait();
  const int j = blockIdx.x, gi = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const size_t o = (size_t)j * X_FF + gi * 32 + lane; const float g = gate[o], u = up[o];
  quant_store(g / (1.f + __expf(-g)) * u, 8 * j, gi, X_FF / 32, fT, fTsc, lane);
}
// x[r] += sum_k wt[r][k] * y[r*8+k] + sgate[r] * ys[r]  (fixed summation order: experts 0..7, shared last). grid R, block 256
__global__ void moe_combine(float* x, const float* y, const float* ys, const float* wt, const float* sgate) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x;
  float w[X_TOPK]; for (int k = 0; k < X_TOPK; k++) w[k] = wt[r * X_TOPK + k];
  const float sg = sgate[r];
  for (int i = threadIdx.x; i < Q_H; i += blockDim.x) {
    float s = 0.f;
    for (int k = 0; k < X_TOPK; k++) s += w[k] * y[((size_t)r * X_TOPK + k) * Q_H + i];
    s += sg * ys[(size_t)r * Q_H + i];
    x[(size_t)r * Q_H + i] += s;
  }
}

