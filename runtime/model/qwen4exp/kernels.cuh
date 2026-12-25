#pragma once
// CUDA kernels for Qwen4-35B-A3B (qwen4exp) on H100:
// 1. Generic GGUF embedding + 4-stream DSV4 Hyper-Connections (HC)
// 2. Native BF16 dual-matrix GEMV (8-row weight reuse, bit-identical per-row FP32 accumulation)
// 3. Layer-1 Per-Layer Embedding (PLE) 3-gram hash lookup (IQ4_NL), per-head RMSNorm + SiLU gate, fused 4-stream causal Conv1D
// 4. QSA 4-head Indexer (interleaved M-RoPE [11,11,10]), 4-cell mean key pool, exact 4-pass IEEE-754 radix top-512 block selection + split-KV attention
#include <cuda_bf16.h>
#include "cuda/kernels/common/gemv.cuh"
#include "cuda/kernels/shared/qwen35_kernels.cuh"
#include "cuda/kernels/shared/qwen35_lanes.cuh"

__constant__ uint64_t c_ple_mult[3];
__constant__ uint64_t c_ple_hoff[16];
__constant__ uint64_t c_ple_hvoc[16];
__constant__ int      c_ple_meta[2];   // [0] = ple_eos_token_id (248044), [1] = ple_image_token_id (248056)

// ================================================================== 1. Generic GGUF row element dequantization
__device__ __forceinline__ void q4k_sc_mn(const uint8_t* sc, int is, int& s_out, int& m_out) {
  if (is < 4) { s_out = sc[is] & 63; m_out = sc[is + 4] & 63; }
  else        { s_out = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4); m_out = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
}

__device__ __forceinline__ float deq_emb_elem(const uint8_t* base, int type, int64_t row_idx, int K, int i) {
  if (type == 8) {   // Q8_0: 34B / 32
    const uint8_t* b = base + ((size_t)row_idx * (K >> 5) + (i >> 5)) * 34;
    uint16_t dh; memcpy(&dh, b, 2);
    return __half2float(*(const half*)&dh) * (float)(int8_t)b[2 + (i & 31)];
  }
  if (type == 13 || type == 12) {   // Q5_K (176B / 256) or Q4_K (144B / 256)
    const bool q5 = (type == 13);
    const size_t bsz = q5 ? 176 : 144;
    const uint8_t* b = base + ((size_t)row_idx * (K >> 8) + (i >> 8)) * bsz;
    uint16_t dh, dmh; memcpy(&dh, b, 2); memcpy(&dmh, b + 2, 2);
    const float d = __half2float(*(const half*)&dh), dmin = __half2float(*(const half*)&dmh);
    const int in = i & 255, chunk = in >> 6, off = in & 63, h = off >> 5, l = off & 31, is = chunk * 2 + h;
    int sc, mn; q4k_sc_mn(b + 4, is, sc, mn);
    const uint8_t* qs = b + (q5 ? 48 : 16);
    int q = (qs[chunk * 32 + l] >> (h * 4)) & 0xF;
    if (q5) q |= (((b + 16)[l] >> is) & 1) << 4;
    return d * (float)sc * (float)q - dmin * (float)mn;
  }
  if (type == 14) {   // Q6_K: 210B / 256
    const uint8_t* b = base + ((size_t)row_idx * (K >> 8) + (i >> 8)) * 210;
    const int in = i & 255, h128 = in >> 7, rem = in & 127, q32 = rem >> 5, l = rem & 31;
    const uint8_t* ql = b + h128 * 64; const uint8_t* qh = b + 128 + h128 * 32; const int8_t* sc = (const int8_t*)(b + 192 + h128 * 8);
    uint16_t dh; memcpy(&dh, b + 208, 2); const float d = __half2float(*(const half*)&dh);
    const uint8_t qlb = ql[(q32 & 1) * 32 + l];
    const int q4 = (q32 >= 2) ? (qlb >> 4) : (qlb & 0xF);
    const int q2 = (qh[l] >> (q32 * 2)) & 3;
    return d * (float)sc[q32 * 2 + (l >> 4)] * (float)((q4 | (q2 << 4)) - 32);
  }
  if (type == 20) {   // IQ4_NL: 18B / 32
    static constexpr int8_t k_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const uint8_t* b = base + ((size_t)row_idx * (K >> 5) + (i >> 5)) * 18;
    uint16_t dh; memcpy(&dh, b, 2); const float d = __half2float(*(const half*)&dh);
    const int in = i & 31;
    const uint8_t qb = b[2 + (in & 15)];
    const int nib = (in < 16) ? (qb & 0xF) : (qb >> 4);
    return d * (float)k_iq4nl[nib];
  }
  if (type == 23) {   // IQ4_XS: 136B / 256
    static constexpr int8_t k_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const uint8_t* b = base + ((size_t)row_idx * (K >> 8) + (i >> 8)) * 136;
    uint16_t dh; memcpy(&dh, b, 2); const float d = __half2float(*(const half*)&dh);
    const uint16_t scales_h = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
    const int in = i & 255, ib = in >> 5, j = in & 31;
    const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
    const uint8_t qb = b[8 + ib * 16 + (j & 15)];
    const int nib = (j < 16) ? (qb & 0xF) : (qb >> 4);
    return d * (float)(ls - 32) * (float)k_iq4nl[nib];
  }
  if (type == 30) {   // BF16
    const __nv_bfloat16* row = (const __nv_bfloat16*)base + (size_t)row_idx * K;
    return __bfloat162float(row[i]);
  }
  if (type == 1) {    // F16
    const half* row = (const half*)base + (size_t)row_idx * K;
    return __half2float(row[i]);
  }
  return *((const float*)base + (size_t)row_idx * K + i);
}

// Decode / verify / lanes embedding: dequantize token_embd[ctl->tok[r]] and replicate into all 4 HC streams [R, 8192]
__global__ void embed_hc_generic(const uint8_t* emb, int type, const Ctl* ctl, float* hc, int K) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tok = ctl->tok[r];
  float* dst = hc + (size_t)r * (HC_N * K);
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    const float v = deq_emb_elem(emb, type, tok, K, i);
#pragma unroll
    for (int s = 0; s < HC_N; s++) dst[s * K + i] = v;
  }
}

// Prefill single-stream embedding into x [R, K] (before optional vision scatter_rows + hc_init_from_x)
__global__ void embed_tok_generic_pf(const uint8_t* emb, int type, const int* toks, float* x, int K) {
  const int r = blockIdx.x, tok = toks[r];
  for (int i = threadIdx.x; i < K; i += blockDim.x) x[(size_t)r * K + i] = deq_emb_elem(emb, type, tok, K, i);
}

// DFlash2 draft block token embedding (reads dc->tok[r])
__global__ void embed_dctl_generic(const uint8_t* emb, int type, const DCtl* dc, float* x, int K) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tok = dc->tok[r];
  for (int i = threadIdx.x; i < K; i += blockDim.x) x[(size_t)r * K + i] = deq_emb_elem(emb, type, tok, K, i);
}

// Broadcast x [R, Q_H] -> hc [R, 4 * Q_H]
__global__ void hc_init_from_x(const float* x, float* hc) {
  const int r = blockIdx.x;
  const float* src = x + (size_t)r * Q_H;
  float* dst = hc + (size_t)r * HC_W;
  for (int i = threadIdx.x; i < Q_H / 4; i += blockDim.x) {
    const float4 v = *((const float4*)src + i);
#pragma unroll
    for (int s = 0; s < HC_N; s++) *((float4*)(dst + s * Q_H) + i) = v;
  }
}

// ================================================================== 2. 4-Stream Hyper-Connection (DSV4 HC) Kernels
__global__ void __launch_bounds__(1024) hc_rms_quant(
    const float* hc_in, const float* w_norm, float* hc_norm, int8_t* hcB, float2* hcsc, float eps) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t base = ((size_t)r * HC_N + s) * Q_H;
  const float2 v = *(const float2*)(hc_in + base + tid * 2);
  float ss = warp_sum(v.x * v.x + v.y * v.y);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) * (1.f / Q_H) + eps);
  const float2 wv = *(const float2*)(w_norm + (size_t)s * Q_H + tid * 2);
  const float o0 = v.x * rs * wv.x, o1 = v.y * rs * wv.y;
  *(float2*)(hc_norm + base + tid * 2) = make_float2(o0, o1);
  __shared__ float sm[1024 * 2];
  sm[tid * 2] = o0; sm[tid * 2 + 1] = o1;
  __syncthreads();
  const int g0 = s * (Q_H / 32) + warp * 2;
  quant_store(sm[warp * 64 + lane],      r, g0,     HC_W / 32, hcB, hcsc, lane);
  quant_store(sm[warp * 64 + 32 + lane], r, g0 + 1, HC_W / 32, hcB, hcsc, lane);
}

// Fused hc_post_add + next sublayer hc_rms_quant: Grid (R, HC_N), Block 1024.
__global__ void __launch_bounds__(1024) hc_post_rms_quant(
    float* hc, const float* sub_out, const float* h_post,
    const float* w_norm, float* hc_norm, int8_t* hcB, float2* hcsc, float eps) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t base = ((size_t)r * HC_N + s) * Q_H;
  const float hp = h_post[r * HC_N + s];
  const float2 sv = *(const float2*)(sub_out + (size_t)r * Q_H + tid * 2);
  const float2 dv = *(const float2*)(hc + base + tid * 2);
  const float2 v = make_float2(dv.x + hp * sv.x, dv.y + hp * sv.y);
  *(float2*)(hc + base + tid * 2) = v;
  float ss = warp_sum(v.x * v.x + v.y * v.y);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) * (1.f / Q_H) + eps);
  const float2 wv = *(const float2*)(w_norm + (size_t)s * Q_H + tid * 2);
  const float o0 = v.x * rs * wv.x, o1 = v.y * rs * wv.y;
  *(float2*)(hc_norm + base + tid * 2) = make_float2(o0, o1);
  __shared__ float sm[1024 * 2];
  sm[tid * 2] = o0; sm[tid * 2 + 1] = o1;
  __syncthreads();
  const int g0 = s * (Q_H / 32) + warp * 2;
  quant_store(sm[warp * 64 + lane],      r, g0,     HC_W / 32, hcB, hcsc, lane);
  quant_store(sm[warp * 64 + 32 + lane], r, g0 + 1, HC_W / 32, hcB, hcsc, lane);
}

__global__ void __launch_bounds__(1024) hc_rms_half(
    const float* hc_in, const float* w_norm, half* hch, float* hcf, float eps) {
  const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t base = ((size_t)r * HC_N + s) * Q_H;
  const float2 v = *(const float2*)(hc_in + base + tid * 2);
  float ss = warp_sum(v.x * v.x + v.y * v.y);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) * (1.f / Q_H) + eps);
  const float2 wv = *(const float2*)(w_norm + (size_t)s * Q_H + tid * 2);
  const float o0 = v.x * rs * wv.x, o1 = v.y * rs * wv.y;
  *(float2*)(hcf + base + tid * 2) = make_float2(o0, o1);
  *(__half2*)(hch + base + tid * 2) = __floats2half2_rn(o0, o1);
}

// 8-way Split-K Q8_0 GEMV for HC down_inject (K = 8192 = 32 superblocks -> 4 superblocks = 4 warps per CTA, 136 CTAs across all 132 SMs).
template <int NT>
__global__ void __launch_bounds__(128) gemv_hc_down_sk8(
    const void* p0, const void* p1, const int8_t* hcB, const float2* hcsc,
    float* part_out, int R, int ldo) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[4][NTS * 4][32];
  const int tile = blockIdx.x, sk = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  constexpr int nsb = HC_W >> 8, ngroups = HC_W >> 5;
  const int sb = sk * 4 + warp;
  const size_t base = (size_t)tile * nsb + sb;
  const uint4* wq = (const uint4*)p0;
  const uint4* dp = (const uint4*)p1;
  const uint4 dA = __ldg(dp + base * 16 + g), dB = __ldg(dp + base * 16 + g + 8);
  const uint4 W0 = __ldg(wq + (base * 8) * 32 + lane);
  pdl_trigger();
  pdl_wait();
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint4 W = (j == 0) ? W0 : __ldg(wq + (base * 8 + j) * 32 + lane);
    const float Af = __half2float(*((const half*)&dA + j)), Ag = __half2float(*((const half*)&dB + j));
    const int group = sb * 8 + j;
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const uint2 b = *((const uint2*)hcB + ((size_t)n * ngroups + group) * 32 + lane);
      const float4 xv = *((const float4*)hcsc + ((size_t)n * ngroups + group) * 4 + t4);
      int c[4];
      mma_k32_s8(c, W.x, W.z, W.y, W.w, b.x, b.y);
      acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
      acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
    }
  }
#pragma unroll
  for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
    for (int n = 0; n < NTS; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[warp][n * 4 + e][lane] = acc[pass * NTS + n][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += 128) {
      const int e = idx >> 5, l = idx & 31;
      const float v = red[0][e][l] + red[1][e][l] + red[2][e][l] + red[3][e][l];
      const int n = pass * NTS + (e >> 2), ei = e & 3, lg = l >> 2, lt = l & 3;
      const int row = tile * 16 + lg + (ei >> 1) * 8;
      const int col = n * 8 + lt * 2 + (ei & 1);
      if (col < R) part_out[((size_t)sk * R + col) * ldo + row] = v;
    }
    if (pass + 1 < NT / NTS) __syncthreads();
  }
}

__global__ void __launch_bounds__(256) hc_di_act_sk8(
    const float* di_part, int R, int lddi, int8_t* loB, float2* losc, float* h_post) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t st = (size_t)R * lddi;
  const float* p = di_part + (size_t)r * lddi + tid;
  const float s = p[0] + p[st] + p[2 * st] + p[3 * st] + p[4 * st] + p[5 * st] + p[6 * st] + p[7 * st];
  const float x = 0.25f * s;
  const float v = x / (1.f + __expf(-x));
  quant_store(v, r, warp, HC_R / 32, loB, losc, lane);
  if (h_post && tid < HC_N) {
    const float* q = di_part + (size_t)r * lddi + HC_R + tid;
    const float sp = q[0] + q[st] + q[2 * st] + q[3 * st] + q[4 * st] + q[5 * st] + q[6 * st] + q[7 * st];
    const float xp = 0.25f * sp;
    h_post[r * HC_N + tid] = 2.0f / (1.f + __expf(-xp));
  }
}

__global__ void __launch_bounds__(256) hc_di_act(
    const float* di, int lddi, int8_t* loB, float2* losc, float* h_post) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* row = di + (size_t)r * lddi;
  const float x = 0.25f * row[tid];
  const float v = x / (1.f + __expf(-x));
  quant_store(v, r, warp, HC_R / 32, loB, losc, lane);
  if (h_post && tid < HC_N) {
    const float xp = 0.25f * row[HC_R + tid];
    h_post[r * HC_N + tid] = 2.0f / (1.f + __expf(-xp));
  }
}

__global__ void __launch_bounds__(256) hc_di_act_h(
    const float* di, int lddi, half* hcloh, float* h_post) {
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* row = di + (size_t)r * lddi;
  const float x = 0.25f * row[tid];
  hcloh[(size_t)r * HC_R + tid] = __float2half(x / (1.f + __expf(-x)));
  if (h_post && tid < HC_N) {
    const float xp = 0.25f * row[HC_R + tid];
    h_post[r * HC_N + tid] = 2.0f / (1.f + __expf(-xp));
  }
}

// Fused Q8_0 Tensor-Core hc_up (K=256, N=8192 -> 100% active 8 warps = 4 streams x 2 tiles) + sigmoid gate + 4-stream mean + quant_store!
// Grid 64 (one CTA per 32-channel group of Q_H=2048), Block 256 (8 warps). Eliminates b.hc_gate round-trip & 81 hc_mix launches!
template <int NT>
__global__ void __launch_bounds__(256) hc_up_mix_q80(
    const void* up_p0, const void* up_p1,
    const float* hc_norm, const int8_t* loB, const float2* losc, int R,
    float* hn, int8_t* xB, float2* xsc, int8_t* xT, float2* xTsc) {
  __shared__ float sm[4][8][33];
  const int gi = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int s = warp >> 1, h = warp & 1;
  const int tile = (s * Q_H + gi * 32 + h * 16) >> 4;
  const uint4* wq = (const uint4*)up_p0;
  const uint4* dp = (const uint4*)up_p1;
  const uint4 dA = __ldg(dp + (size_t)tile * 16 + g), dB = __ldg(dp + (size_t)tile * 16 + g + 8);
  const uint4 W0 = __ldg(wq + ((size_t)tile * 8) * 32 + lane);
  pdl_trigger();
  pdl_wait();
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint4 W = (j == 0) ? W0 : __ldg(wq + ((size_t)tile * 8 + j) * 32 + lane);
    const float Af = __half2float(*((const half*)&dA + j)), Ag = __half2float(*((const half*)&dB + j));
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const uint2 b = *((const uint2*)loB + ((size_t)n * 8 + j) * 32 + lane);
      const float4 xv = *((const float4*)losc + ((size_t)n * 8 + j) * 4 + t4);
      int c[4];
      mma_k32_s8(c, W.x, W.z, W.y, W.w, b.x, b.y);
      acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
      acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
    }
  }
  const int cA = h * 16 + g, cB = cA + 8;
  const size_t chA = (size_t)s * Q_H + gi * 32 + cA, chB = chA + 8;
#pragma unroll
  for (int n = 0; n < NT; n++) {
    const int r0 = n * 8 + t4 * 2, r1 = r0 + 1;
    if (r0 < R) {
      sm[s][t4 * 2][cA] = hc_norm[(size_t)r0 * HC_W + chA] / (1.f + __expf(-acc[n][0]));
      sm[s][t4 * 2][cB] = hc_norm[(size_t)r0 * HC_W + chB] / (1.f + __expf(-acc[n][2]));
    }
    if (r1 < R) {
      sm[s][t4 * 2 + 1][cA] = hc_norm[(size_t)r1 * HC_W + chA] / (1.f + __expf(-acc[n][1]));
      sm[s][t4 * 2 + 1][cB] = hc_norm[(size_t)r1 * HC_W + chB] / (1.f + __expf(-acc[n][3]));
    }
    __syncthreads();
    const int r = n * 8 + warp;
    if (r < R) {
      const float val = 0.25f * (sm[0][warp][lane] + sm[1][warp][lane] + sm[2][warp][lane] + sm[3][warp][lane]);
      if (hn) hn[(size_t)r * Q_H + gi * 32 + lane] = val;
      quant_store(val, r, gi, Q_H / 32, xB, xsc, lane);
      if (xT) quant_store(val, 8 * r, gi, Q_H / 32, xT, xTsc, lane);
    }
    if (n + 1 < NT) __syncthreads();
  }
}

// Narrow 2-warp (64 threads) Q8_0 GEMV specialized for K = 512 (nsb = 2 superblocks, e.g. shared expert ffn_down_shexp).
template <int NT>
__global__ void __launch_bounds__(64, 8) gemv_q80_k512(
    const void* p0, const void* p1, const int8_t* xB, const float2* xsc,
    float* out, int R, int ldo) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[2][NTS * 4][32];
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const size_t base = (size_t)tile * 2 + warp;
  const uint4* wq = (const uint4*)p0;
  const uint4* dp = (const uint4*)p1;
  const uint4 dA = __ldg(dp + base * 16 + g), dB = __ldg(dp + base * 16 + g + 8);
  const uint4 W0 = __ldg(wq + (base * 8) * 32 + lane);
  pdl_trigger();
  pdl_wait();
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint4 W = (j == 0) ? W0 : __ldg(wq + (base * 8 + j) * 32 + lane);
    const float Af = __half2float(*((const half*)&dA + j)), Ag = __half2float(*((const half*)&dB + j));
    const int group = warp * 8 + j;
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const uint2 b = *((const uint2*)xB + ((size_t)n * 16 + group) * 32 + lane);
      const float4 xv = *((const float4*)xsc + ((size_t)n * 16 + group) * 4 + t4);
      int c[4];
      mma_k32_s8(c, W.x, W.z, W.y, W.w, b.x, b.y);
      acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
      acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
    }
  }
#pragma unroll
  for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
    for (int n = 0; n < NTS; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[warp][n * 4 + e][lane] = acc[pass * NTS + n][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += 64) {
      const int e = idx >> 5, l = idx & 31;
      const float v = red[0][e][l] + red[1][e][l];
      const int n = pass * NTS + (e >> 2), ei = e & 3, lg = l >> 2, lt = l & 3;
      const int row = tile * 16 + lg + (ei >> 1) * 8;
      const int col = n * 8 + lt * 2 + (ei & 1);
      if (col < R) out[(size_t)col * ldo + row] = v;
    }
    if (pass + 1 < NT / NTS) __syncthreads();
  }
}

__global__ void __launch_bounds__(1024) hc_mix(
    const float* hc_norm, const float* gate, float* hn, int8_t* xB, float2* xsc, int8_t* xT, float2* xTsc) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* xn = hc_norm + (size_t)r * HC_W;
  const float* gt = gate + (size_t)r * HC_W;
  float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
  for (int s = 0; s < HC_N; s++) {
    const float2 xv = *(const float2*)(xn + s * Q_H + tid * 2);
    const float2 gv = *(const float2*)(gt + s * Q_H + tid * 2);
    acc0 += xv.x / (1.f + __expf(-gv.x));
    acc1 += xv.y / (1.f + __expf(-gv.y));
  }
  acc0 *= 0.25f; acc1 *= 0.25f;
  if (hn) *(float2*)(hn + (size_t)r * Q_H + tid * 2) = make_float2(acc0, acc1);
  if (xB) {
    __shared__ float sm[1024 * 2];
    sm[tid * 2] = acc0; sm[tid * 2 + 1] = acc1;
    __syncthreads();
    for (int h = 0; h < 2; h++) {
      const int gi = warp * 2 + h;
      const float val = sm[gi * 32 + lane];
      quant_store(val, r, gi, Q_H / 32, xB, xsc, lane);
      if (xT) quant_store(val, 8 * r, gi, Q_H / 32, xT, xTsc, lane);
    }
  }
}

__global__ void __launch_bounds__(1024) hc_mix_pf(
    const float* hc_norm, const float* gate, half* xh, float* hn) {
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* xn = hc_norm + (size_t)r * HC_W;
  const float* gt = gate + (size_t)r * HC_W;
  float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
  for (int s = 0; s < HC_N; s++) {
    const float2 xv = *(const float2*)(xn + s * Q_H + tid * 2);
    const float2 gv = *(const float2*)(gt + s * Q_H + tid * 2);
    acc0 += xv.x / (1.f + __expf(-gv.x));
    acc1 += xv.y / (1.f + __expf(-gv.y));
  }
  acc0 *= 0.25f; acc1 *= 0.25f;
  if (hn) *(float2*)(hn + (size_t)r * Q_H + tid * 2) = make_float2(acc0, acc1);
  if (xh) *(__half2*)(xh + (size_t)r * Q_H + tid * 2) = __floats2half2_rn(acc0, acc1);
}

__global__ void __launch_bounds__(512) hc_post_add(float* hc, const float* sub_out, const float* h_post) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x, tid = threadIdx.x;
  const float4 hp = *(const float4*)(h_post + r * HC_N);
  const float p[4] = {hp.x, hp.y, hp.z, hp.w};
  const float4 sv = *((const float4*)(sub_out + (size_t)r * Q_H) + tid);
  float* base = hc + (size_t)r * HC_W;
#pragma unroll
  for (int s = 0; s < HC_N; s++) {
    float4* dst = (float4*)(base + s * Q_H) + tid;
    float4 dv = *dst;
    dv.x += p[s] * sv.x; dv.y += p[s] * sv.y; dv.z += p[s] * sv.z; dv.w += p[s] * sv.w;
    *dst = dv;
  }
}

__global__ void f32_to_bf16_vec(const float* src, __nv_bfloat16* dst, size_t n) {
  const size_t idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (idx >= n) return;
  const float2 v = *(const float2*)(src + idx);
  *(__nv_bfloat162*)(dst + idx) = __floats2bfloat162_rn(v.x, v.y);
}

// ================================================================== 3. MoE Router & 4-Stream HC Combine Kernels
__global__ void dense_f32(const float* W, const float* h, float* out, int N, int K, int ldo) {
  pdl_wait(); pdl_trigger();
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

// Multi-row dual FP32 GEMV (2 warps = 64 threads/CTA for high SM occupancy; bit-identical per-row accumulation to dense_f32).
template <int RMAX = 8>
__global__ void __launch_bounds__(64) dense_f32_dual(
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

__global__ void moe_route(const float* lg, const float* hn, const float* sgw, int* eid, float* wt, float* sgate) {
  pdl_wait(); pdl_trigger();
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

// Fast top-8 route using precomputed sgate_raw (for non-grouped R < 3 or R > 16): Grid R, Block 32.
__global__ void moe_route_fast(const float* lg, const float* sgate_raw, int* eid, float* wt, float* sgate) {
  pdl_wait(); pdl_trigger();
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

// Fused top-8 MoE routing + shared-expert sigmoid + expert unit grouping (for 3 <= R <= 16): Grid 1, Block 512.
__global__ void __launch_bounds__(512) moe_route_group(
    const float* lg, const float* sgate_raw, int R, int* eid, float* wt, float* sgate, int* gu) {
  pdl_wait(); pdl_trigger();
  __shared__ int s_e[128], s_rank[128], s_unit[X_NE], s_cnt[128], s_nu;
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
        eid[r * X_TOPK + k] = sid[k];
        s_e[r * X_TOPK + k] = sid[k];
        wt[r * X_TOPK + k]  = e[k] / sum;
      }
      sgate[r] = 1.f / (1.f + expf(-sgate_raw[r]));
    }
  }
  if (tid < 128) s_cnt[tid] = 0;
  __syncthreads();
  if (tid < routes) {
    const int e = s_e[tid];
    int rk = 0;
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
    gu[528 + 16 * u + s_rank[tid]] = tid;
    atomicAdd(&s_cnt[u], 1);
  }
  __syncthreads();
  if (tid < s_nu) gu[272 + tid] = s_cnt[tid];
}

__global__ void moe_silu_quant(const float* gate, const float* up, int8_t* fT, float2* fTsc) {
  pdl_wait(); pdl_trigger();
  const int j = blockIdx.x, gi = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const size_t o = (size_t)j * X_FF + gi * 32 + lane; const float g = gate[o], u = up[o];
  quant_store(g / (1.f + __expf(-g)) * u, 8 * j, gi, X_FF / 32, fT, fTsc, lane);
}

// Combine routed experts + shared expert, inject into 4 HC streams via h_post, and optionally write stream mean directly to DFlash2 taps slot!
__global__ void __launch_bounds__(256) moe_combine_hc(
    float* hc, float* taps_base, int tap_slot, const float* y, const float* ys, const float* wt, const float* sgate, const float* h_post) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x;
  float w[X_TOPK];
#pragma unroll
  for (int k = 0; k < X_TOPK; k++) w[k] = wt[r * X_TOPK + k];
  const float sg = sgate[r];
  const float4 hp = *(const float4*)(h_post + r * HC_N);
  const float p[4] = {hp.x, hp.y, hp.z, hp.w};
  float* base = hc + (size_t)r * HC_W;
  for (int i = threadIdx.x; i < Q_H; i += blockDim.x) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < X_TOPK; k++) s += w[k] * y[((size_t)r * X_TOPK + k) * Q_H + i];
    s += sg * ys[(size_t)r * Q_H + i];
    float msum = 0.f;
#pragma unroll
    for (int st = 0; st < HC_N; st++) {
      const float nv = base[st * Q_H + i] + p[st] * s;
      base[st * Q_H + i] = nv;
      msum += nv;
    }
    if (tap_slot >= 0) taps_base[(size_t)r * TAPW + (size_t)tap_slot * Q_H + i] = 0.25f * msum;
  }
}

// Fused moe_combine_hc + next layer hc_rms_quant (eliminates 34 hc_rms_quant launches & b.hc round-trips per pass): Grid (R, HC_N), Block 1024.
__global__ void __launch_bounds__(1024) moe_combine_rms_quant(
    float* hc, const float* y, const float* ys, const float* wt, const float* sgate, const float* h_post,
    const float* w_norm, float* hc_norm, int8_t* hcB, float2* hcsc, float eps) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float w[X_TOPK];
#pragma unroll
  for (int k = 0; k < X_TOPK; k++) w[k] = wt[r * X_TOPK + k];
  const float sg = sgate[r];
  const float hp = h_post[r * HC_N + s];
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int k = 0; k < X_TOPK; k++) {
    const float2 yv = *(const float2*)(y + ((size_t)r * X_TOPK + k) * Q_H + tid * 2);
    s0 += w[k] * yv.x; s1 += w[k] * yv.y;
  }
  const float2 ysv = *(const float2*)(ys + (size_t)r * Q_H + tid * 2);
  s0 += sg * ysv.x; s1 += sg * ysv.y;
  const size_t base = ((size_t)r * HC_N + s) * Q_H;
  const float2 dv = *(const float2*)(hc + base + tid * 2);
  const float2 v = make_float2(dv.x + hp * s0, dv.y + hp * s1);
  *(float2*)(hc + base + tid * 2) = v;
  float ss = warp_sum(v.x * v.x + v.y * v.y);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) * (1.f / Q_H) + eps);
  const float2 wv = *(const float2*)(w_norm + (size_t)s * Q_H + tid * 2);
  const float o0 = v.x * rs * wv.x, o1 = v.y * rs * wv.y;
  *(float2*)(hc_norm + base + tid * 2) = make_float2(o0, o1);
  __shared__ float sm[1024 * 2];
  sm[tid * 2] = o0; sm[tid * 2 + 1] = o1;
  __syncthreads();
  const int g0 = s * (Q_H / 32) + warp * 2;
  quant_store(sm[warp * 64 + lane],      r, g0,     HC_W / 32, hcB, hcsc, lane);
  quant_store(sm[warp * 64 + 32 + lane], r, g0 + 1, HC_W / 32, hcB, hcsc, lane);
}

__global__ void __launch_bounds__(256) moe_combine_hc_pf(
    float* hc, float* x_mean, const half* Yd, const int* inv, const float* ys, const float* wt, const float* sgate, const float* h_post) {
  const int r = blockIdx.x;
  float w[X_TOPK]; const half* yk[X_TOPK];
#pragma unroll
  for (int k = 0; k < X_TOPK; k++) { w[k] = wt[r * X_TOPK + k]; yk[k] = Yd + (size_t)inv[r * X_TOPK + k] * Q_H; }
  const float sg = sgate[r];
  const float4 hp = *(const float4*)(h_post + r * HC_N);
  const float p[4] = {hp.x, hp.y, hp.z, hp.w};
  float* base = hc + (size_t)r * HC_W;
  for (int i = threadIdx.x; i < Q_H; i += blockDim.x) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < X_TOPK; k++) s += w[k] * __half2float(yk[k][i]);
    s += sg * ys[(size_t)r * Q_H + i];
    float msum = 0.f;
#pragma unroll
    for (int st = 0; st < HC_N; st++) {
      const float nv = base[st * Q_H + i] + p[st] * s;
      base[st * Q_H + i] = nv;
      msum += nv;
    }
    if (x_mean) x_mean[(size_t)r * Q_H + i] = 0.25f * msum;
  }
}

// ================================================================== 4. Native BF16 Dual-Matrix GEMV (PLE key/val & QSA Indexer q/k)
template <int RMAX = 8>
__global__ void __launch_bounds__(256) dense_bf16_dual(
    const __nv_bfloat16* w0, int N0, float* out0,
    const __nv_bfloat16* w1, int N1, float* out1,
    const float* x, int K, int R) {
  pdl_trigger(); pdl_wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g_row = blockIdx.x * 8 + warp;
  const int r0 = blockIdx.y * RMAX;
  const int nr = (R - r0 < RMAX) ? (R - r0) : RMAX;
  if (g_row >= N0 + N1 || nr <= 0) return;

  const bool second = (g_row >= N0);
  const int row = second ? (g_row - N0) : g_row;
  const int ldo = second ? N1 : N0;
  const uint4* wr = (const uint4*)((second ? w1 : w0) + (size_t)row * K);
  float* out = second ? out1 : out0;

  float acc[RMAX];
#pragma unroll
  for (int m = 0; m < RMAX; m++) acc[m] = 0.f;

  const int nvec = K >> 3;
  for (int c = lane; c < nvec; c += 32) {
    const uint4 wv = __ldg(wr + c);
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
    const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
    const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
#pragma unroll
    for (int m = 0; m < RMAX; m++) {
      if (m < nr) {
        const float4* xp = (const float4*)(x + (size_t)(r0 + m) * K) + (c << 1);
        const float4 x0 = xp[0], x1 = xp[1];
        acc[m] = fmaf(f0.x, x0.x, acc[m]); acc[m] = fmaf(f0.y, x0.y, acc[m]);
        acc[m] = fmaf(f1.x, x0.z, acc[m]); acc[m] = fmaf(f1.y, x0.w, acc[m]);
        acc[m] = fmaf(f2.x, x1.x, acc[m]); acc[m] = fmaf(f2.y, x1.y, acc[m]);
        acc[m] = fmaf(f3.x, x1.z, acc[m]); acc[m] = fmaf(f3.y, x1.w, acc[m]);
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

// ================================================================== 5. Layer-1 Per-Layer Embedding (PLE) Kernels
// Exact Qwen4 build_ple (qwen4exp.cpp:1416-1465, 1544-1628):
//   1) ple_lookup: 16 heads (8x 2-gram + 8x 3-gram) x 128 dim -> ple_emb [R, 2048] (cut only on tp < 0 or tp == eos_id, padded with eos_id)
//   2) ple_key [2048->8192] & ple_val [2048->2048] projections from ple_emb
//   3) ple_gate_norm: per-stream RMSNorm(2048) on key & hc query -> signed-sqrt dot sigmoid gate -> gated = v * gate -> per-stream RMSNorm(2048) for conv
//   4) ple_conv_apply: dilated-by-3 causal depthwise Conv1D (K=4, dil=3, hist=9) + SiLU -> hc += gated + conv_out (applied before layer-1 hc_attn_norm)
__global__ void __launch_bounds__(128) ple_lookup(
    const uint8_t* ple_tab, const int* cur_toks, const int* hist_toks,
    const Ctl* ctl, const LCtl* lc, float* out_f32, __nv_bfloat16* out_bf16,
    int maxctx, int ple_type, float ple_scale, int is_pf) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
  const size_t idx = (size_t)r * Q_H + h * PLE_HD + i;
  const bool valid = lc ? (r < lc->total) : (is_pf || ctl->batched || r < ctl->nrows);
  if (!valid) {
    if (out_f32)  out_f32[idx]  = 0.f;
    if (out_bf16) out_bf16[idx] = __float2bfloat16(0.f);
    return;
  }
  const int ngram = (h >> 3) + 2;

  const int pos = lc ? lc->pos[r] : (is_pf ? (ctl->pos0 + r) : row_pos(ctl, r));
  const int seq = lc ? lc->slot[r] : (is_pf ? ctl->seq0 : row_seq(ctl, r));
  const int j   = lc ? (r - lc->first[lc->lane_of[r]]) : ((!is_pf && ctl->batched) ? 0 : r);

  const int eos_id = c_ple_meta[0];
  uint64_t mix = 0ULL;
  bool cut = false;
#pragma unroll
  for (int s = 0; s < 3; s++) {
    if (s < ngram) {
      int t = eos_id;
      if (!cut) {
        const int p = pos - s;
        int tp = -1;
        if (p >= 0) {
          if (j - s >= 0) tp = cur_toks[r - s];
          else            tp = hist_toks[(size_t)seq * maxctx + p];
        }
        if (s == 0) t = (tp >= 0) ? tp : eos_id;
        else if (tp < 0 || tp == eos_id) { cut = true; t = eos_id; }
        else t = tp;
      }
      mix ^= (uint64_t)(uint32_t)t * c_ple_mult[s];
    }
  }
  const int64_t flat_idx = (int64_t)(c_ple_hoff[h] + (mix % c_ple_hvoc[h]));
  const float val = deq_emb_elem(ple_tab, ple_type, flat_idx, PLE_HD, i) * ple_scale;
  if (out_f32)  out_f32[idx]  = val;
  if (out_bf16) out_bf16[idx] = __float2bfloat16(val);
}

// Grid (R, HC_N = 4), Block 512 (4 elements/thread = 2048 = Q_H per stream).
__global__ void __launch_bounds__(512) ple_gate_norm(
    const float* ple_k, const float* hc, const float* ple_v,
    const float* nk, const float* nq, const float* nc,
    const int* cur_toks, int* hist_toks, const Ctl* ctl, const LCtl* lc,
    float* ple_gated, float* ple_traw, int maxctx, float eps, int is_pf) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int off = s * Q_H + tid * 4;
  const bool valid = lc ? (r < lc->total) : (is_pf || ctl->batched || r < ctl->nrows);
  if (!valid) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    *(float4*)(ple_gated + (size_t)r * HC_W + off) = z;
    *(float4*)(ple_traw  + (size_t)r * HC_W + off) = z;
    return;
  }

  const float4 kv = *(const float4*)(ple_k + (size_t)r * HC_W + off);
  const float4 qv = *(const float4*)(hc    + (size_t)r * HC_W + off);
  const float4 vv = *(const float4*)(ple_v + (size_t)r * Q_H  + tid * 4);
  const float4 wk = *(const float4*)(nk    + off);
  const float4 wq = *(const float4*)(nq    + off);
  const float4 wc = *(const float4*)(nc    + off);

  float kss = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
  float qss = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
  __shared__ float sk[16], sq[16];
  if (lane == 0) { sk[warp] = kss; sq[warp] = qss; }
  __syncthreads();
  if (warp == 0) {
    const float ak = warp_sum(lane < 16 ? sk[lane] : 0.f);
    const float aq = warp_sum(lane < 16 ? sq[lane] : 0.f);
    if (lane == 0) {
      sk[0] = rsqrtf(ak * (1.f / Q_H) + eps);
      sq[0] = rsqrtf(aq * (1.f / Q_H) + eps);
    }
  }
  __syncthreads();
  const float krs = sk[0], qrs = sq[0];

  const float d4 = (kv.x * krs * wk.x) * (qv.x * qrs * wq.x) +
                   (kv.y * krs * wk.y) * (qv.y * qrs * wq.y) +
                   (kv.z * krs * wk.z) * (qv.z * qrs * wq.z) +
                   (kv.w * krs * wk.w) * (qv.w * qrs * wq.w);
  const float dsum = warp_sum(d4);
  if (lane == 0) sk[warp] = dsum;
  __syncthreads();
  if (warp == 0) {
    const float dot = warp_sum(lane < 16 ? sk[lane] : 0.f) * 0.02209708691207961f; // 1 / sqrt(2048)
    if (lane == 0) {
      const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
      const float sgn = (dot > 0.f) ? 1.f : ((dot < 0.f) ? -1.f : 0.f);
      sk[0] = 1.f / (1.f + __expf(-sgn * mag));
    }
  }
  __syncthreads();
  const float gate = sk[0];

  const float4 gv = make_float4(vv.x * gate, vv.y * gate, vv.z * gate, vv.w * gate);
  const float gss = warp_sum(gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w);
  if (lane == 0) sq[warp] = gss;
  __syncthreads();
  if (warp == 0) {
    const float ag = warp_sum(lane < 16 ? sq[lane] : 0.f);
    if (lane == 0) sq[0] = rsqrtf(ag * (1.f / Q_H) + eps);
  }
  __syncthreads();
  const float grs = sq[0];

  *(float4*)(ple_gated + (size_t)r * HC_W + off) = gv;
  *(float4*)(ple_traw  + (size_t)r * HC_W + off) =
      make_float4(gv.x * grs * wc.x, gv.y * grs * wc.y, gv.z * grs * wc.z, gv.w * grs * wc.w);

  if (s == 0 && tid == 0) {
    const int pos = lc ? lc->pos[r] : (is_pf ? (ctl->pos0 + r) : row_pos(ctl, r));
    const int seq = lc ? lc->slot[r] : (is_pf ? ctl->seq0 : row_seq(ctl, r));
    if (pos >= 0 && pos < maxctx) hist_toks[(size_t)seq * maxctx + pos] = cur_toks[r];
  }
}

// Dilated-by-3 causal depthwise Conv1D (K=4, dil=3, hist=9) + SiLU -> hc += ple_gated + conv_out.
// Grid (R, HC_W / 256 = 32), Block 256.
__global__ void __launch_bounds__(256) ple_conv_apply(
    const float* ple_traw, const float* ple_convh, const float* convw, const float* ple_gated,
    const Ctl* ctl, const LCtl* lc, float* hc, int is_pf) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
  const bool valid = lc ? (r < lc->total) : (is_pf || ctl->batched || r < ctl->nrows);
  if (!valid || c >= HC_W) return;
  const int seq = lc ? lc->slot[r] : (is_pf ? ctl->seq0 : row_seq(ctl, r));
  const int j   = lc ? (r - lc->first[lc->lane_of[r]]) : ((!is_pf && ctl->batched) ? 0 : r);

  float u = 0.f;
#pragma unroll
  for (int k = 0; k < PLE_CONV_K; k++) {
    const int back = (PLE_CONV_K - 1 - k) * PLE_NG;   // 9, 6, 3, 0
    const float v = (j - back >= 0)
        ? ple_traw[(size_t)(r - back) * HC_W + c]
        : ple_convh[((size_t)seq * HC_W + c) * PLE_HIST + (PLE_HIST + j - back)];
    u = fmaf(convw[c * PLE_CONV_K + k], v, u);
  }
  const float conv_out = u / (1.f + __expf(-u));
  const size_t idx = (size_t)r * HC_W + c;
  hc[idx] += ple_gated[idx] + conv_out;
}

// Commit PLE causal conv history for plain / batched / prefill_small / big_prefill. Grid (HC_W / 256), Block 256.
__global__ void __launch_bounds__(256) ple_commit_conv(
    float* ple_convh, const float* ple_traw, const Ctl* ctl, int use_fold_n, int is_pf) {
  pdl_trigger(); pdl_wait();
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= HC_W) return;
  if (!is_pf && ctl->batched && !use_fold_n) {
    for (int r = 0; r < ctl->nrows; r++) {
      float* h = ple_convh + ((size_t)r * HC_W + c) * PLE_HIST;
#pragma unroll
      for (int i = 0; i < PLE_HIST - 1; i++) h[i] = h[i + 1];
      h[PLE_HIST - 1] = ple_traw[(size_t)r * HC_W + c];
    }
    return;
  }
  const int n = use_fold_n ? ctl->fold_n : ctl->nrows;
  const int seq = ctl->seq0;
  if (n <= 0) return;
  float* h = ple_convh + ((size_t)seq * HC_W + c) * PLE_HIST;
  if (n >= PLE_HIST) {
#pragma unroll
    for (int i = 0; i < PLE_HIST; i++) h[i] = ple_traw[(size_t)(n - PLE_HIST + i) * HC_W + c];
  } else {
    float tmp[PLE_HIST];
    for (int i = 0; i < PLE_HIST - n; i++) tmp[i] = h[i + n];
    for (int i = 0; i < n; i++) tmp[PLE_HIST - n + i] = ple_traw[(size_t)i * HC_W + c];
#pragma unroll
    for (int i = 0; i < PLE_HIST; i++) h[i] = tmp[i];
  }
}

__global__ void __launch_bounds__(256) ple_fold_conv_ctl(float* ple_convh, const float* ple_traw, const Ctl* ctl) {
  pdl_trigger(); pdl_wait();
  const int c = blockIdx.x * 256 + threadIdx.x, n = ctl->fold_n, seq = ctl->seq0;
  if (c >= HC_W || n <= 0) return;
  float* h = ple_convh + ((size_t)seq * HC_W + c) * PLE_HIST;
  if (n >= PLE_HIST) {
#pragma unroll
    for (int i = 0; i < PLE_HIST; i++) h[i] = ple_traw[(size_t)(n - PLE_HIST + i) * HC_W + c];
  } else {
    float tmp[PLE_HIST];
    for (int i = 0; i < PLE_HIST - n; i++) tmp[i] = h[i + n];
    for (int i = 0; i < n; i++) tmp[PLE_HIST - n + i] = ple_traw[(size_t)i * HC_W + c];
#pragma unroll
    for (int i = 0; i < PLE_HIST; i++) h[i] = tmp[i];
  }
}

__global__ void __launch_bounds__(256) ple_fold_conv_L(float* ple_convh, const float* ple_traw, int slot, int first, int n) {
  pdl_trigger(); pdl_wait();
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= HC_W || n <= 0) return;
  float* h = ple_convh + ((size_t)slot * HC_W + c) * PLE_HIST;
  if (n >= PLE_HIST) {
#pragma unroll
    for (int i = 0; i < PLE_HIST; i++) h[i] = ple_traw[(size_t)(first + n - PLE_HIST + i) * HC_W + c];
  } else {
    float tmp[PLE_HIST];
    for (int i = 0; i < PLE_HIST - n; i++) tmp[i] = h[i + n];
    for (int i = 0; i < n; i++) tmp[PLE_HIST - n + i] = ple_traw[(size_t)(first + i) * HC_W + c];
#pragma unroll
    for (int i = 0; i < PLE_HIST; i++) h[i] = tmp[i];
  }
}

// ================================================================== 6. QSA 4-Head Indexer, 4-Cell Key Pool, Exact Radix Top-512 & Sparse Attention
__device__ __forceinline__ bool any_row_sparse(int R, const Ctl* ctl, const LCtl* lc, int is_pf) {
  if (lc) {
    const int n = lc->total;
    for (int r = 0; r < n; r++) if (((lc->pos[r] + 1) >> 2) > QSA_TOPK) return true;
    return false;
  }
  const int n = is_pf ? R : ctl->nrows;
  if (!is_pf && ctl->batched) {
    for (int r = 0; r < n; r++) if (((ctl->pos[r] + 1) >> 2) > QSA_TOPK) return true;
    return false;
  }
  return ((ctl->pos0 + n) >> 2) > QSA_TOPK;
}

// QSA Indexer BF16 GEMV (2 warps = 64 threads/CTA, 320 CTAs): CTAs 0..63 compute ix_wk (always needed for KV history),
// CTAs 64..319 compute ix_wq ONLY when at least one active row has pos >= QSA_THRESH (2051)!
template <int RMAX = 8>
__global__ void __launch_bounds__(64) dense_bf16_ix(
    const __nv_bfloat16* w_k, int Nk, float* out_k,
    const __nv_bfloat16* w_q, int Nq, float* out_q,
    const float* x, int K, int R, const Ctl* ctl, const LCtl* lc) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g_row = blockIdx.x * 2 + warp;
  const int r0 = blockIdx.y * RMAX;
  const int nr = (R - r0 < RMAX) ? (R - r0) : RMAX;
  if (g_row >= Nk + Nq || nr <= 0) return;
  const bool is_q = (g_row >= Nk);
  pdl_wait(); pdl_trigger();
  if (is_q && !any_row_sparse(R, ctl, lc, 0)) return;

  const int row = is_q ? (g_row - Nk) : g_row;
  const int ldo = is_q ? Nq : Nk;
  const uint4* wr = (const uint4*)((is_q ? w_q : w_k) + (size_t)row * K);
  float* out = is_q ? out_q : out_k;

  float acc[RMAX];
#pragma unroll
  for (int m = 0; m < RMAX; m++) acc[m] = 0.f;
  const int nvec = K >> 3;
  for (int c = lane; c < nvec; c += 32) {
    const uint4 wv = __ldg(wr + c);
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
    const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
    const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
#pragma unroll
    for (int m = 0; m < RMAX; m++) {
      if (m < nr) {
        const float4* xp = (const float4*)(x + (size_t)(r0 + m) * K) + (c << 1);
        const float4 x0 = xp[0], x1 = xp[1];
        acc[m] = fmaf(f0.x, x0.x, acc[m]); acc[m] = fmaf(f0.y, x0.y, acc[m]);
        acc[m] = fmaf(f1.x, x0.z, acc[m]); acc[m] = fmaf(f1.y, x0.w, acc[m]);
        acc[m] = fmaf(f2.x, x1.x, acc[m]); acc[m] = fmaf(f2.y, x1.y, acc[m]);
        acc[m] = fmaf(f3.x, x1.z, acc[m]); acc[m] = fmaf(f3.y, x1.w, acc[m]);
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

// Fused decode/verify/lanes QSA Indexer write + 4-cell K pooling: Grid (R, IX_NH + 1), Block 128.
// Skips ix_q RMSNorm+M-RoPE when pos < 2051; CTA (0, IX_NH) writes ix_kraw/ix_pos and pools completed 4-cell blocks race-free.
__global__ void __launch_bounds__(128) qsa_ix_write_pool(
    const float* qraw, const float* kraw, const float* w_qn, const float* w_kn,
    float* ix_q, __nv_bfloat16* ix_kraw, int3* ix_pos, __nv_bfloat16* ix_kpool,
    const Ctl* ctl, const LCtl* lc, const RopeAux* ra,
    int maxctx, int max_pools, float base, float eps) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x, warp = d >> 5, lane = d & 31;
  __shared__ float red[4], xs[IX_HD];

  if (hh == IX_NH) {
    if (r != 0) return;
    const int nr = lc ? lc->total : ctl->nrows;
    for (int rr = 0; rr < nr; rr++) {
      const int pos = lc ? lc->pos[rr] : row_pos(ctl, rr);
      const int seq = lc ? lc->slot[rr] : row_seq(ctl, rr);
      int p0 = pos, p1 = pos, p2 = pos;
      if (ra) {
        if (ra->use_ovr && ra->ovr) { p0 = ra->ovr[3 * rr]; p1 = ra->ovr[3 * rr + 1]; p2 = ra->ovr[3 * rr + 2]; }
        else { p0 = p1 = p2 = pos - ra->delta; }
      }
      if (pos >= 0 && pos < maxctx) {
        ix_kraw[((size_t)seq * maxctx + pos) * IX_HD + d] = __float2bfloat16(kraw[(size_t)rr * IX_HD + d]);
        if (d == 0) ix_pos[(size_t)seq * maxctx + pos] = make_int3(p0, p1, p2);
      }
      __syncthreads();
      if ((pos & 3) == 3 && pos >= 3 && pos < maxctx) {
        const int blk = pos >> 2;
        if (blk < max_pools) {
          const int pstart = blk << 2;
          const __nv_bfloat16* kb = ix_kraw + ((size_t)seq * maxctx + pstart) * IX_HD;
          const float km = 0.25f * (__bfloat162float(kb[d]) + __bfloat162float(kb[IX_HD + d]) +
                                    __bfloat162float(kb[2 * IX_HD + d]) + __bfloat162float(kb[3 * IX_HD + d]));
          const float ss = warp_sum(km * km);
          if (lane == 0) red[warp] = ss;
          __syncthreads();
          const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / IX_HD) + eps);
          xs[d] = km * rs * w_kn[d];
          __syncthreads();
          if (d < 32) {
            const int3 pt = ix_pos[(size_t)seq * maxctx + pstart];
            const int rp = (d % 3 == 0) ? pt.x : ((d % 3 == 1) ? pt.y : pt.z);
            float sn, cs; sincosf((float)rp * powf(base, -(float)d / 32.f), &sn, &cs);
            const float a0 = xs[d], a1 = xs[d + 32];
            xs[d] = a0 * cs - a1 * sn;
            xs[d + 32] = a1 * cs + a0 * sn;
          }
          __syncthreads();
          ix_kpool[((size_t)seq * max_pools + blk) * IX_HD + d] = __float2bfloat16(xs[d]);
          __syncthreads();
        }
      }
    }
    return;
  }

  if (lc ? (r >= lc->total) : (r >= ctl->nrows)) return;
  const int pos = lc ? lc->pos[r] : row_pos(ctl, r);
  if (((pos + 1) >> 2) <= QSA_TOPK) return;
  int p0 = pos, p1 = pos, p2 = pos;
  if (ra) {
    if (ra->use_ovr && ra->ovr) { p0 = ra->ovr[3 * r]; p1 = ra->ovr[3 * r + 1]; p2 = ra->ovr[3 * r + 2]; }
    else { p0 = p1 = p2 = pos - ra->delta; }
  }
  const float x = qraw[((size_t)r * IX_NH + hh) * IX_HD + d];
  const float ss = warp_sum(x * x);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / IX_HD) + eps);
  xs[d] = x * rs * w_qn[d];
  __syncthreads();
  if (d < 32) {
    const int rp = (d % 3 == 0) ? p0 : ((d % 3 == 1) ? p1 : p2);
    float sn, cs; sincosf((float)rp * powf(base, -(float)d / 32.f), &sn, &cs);
    const float a0 = xs[d], a1 = xs[d + 32];
    xs[d] = a0 * cs - a1 * sn;
    xs[d + 32] = a1 * cs + a0 * sn;
  }
  __syncthreads();
  ix_q[((size_t)r * IX_NH + hh) * IX_HD + d] = xs[d];
}

// Write Indexer Q (RMSNorm + Neox interleaved M-RoPE [11,11,10] matching LLAMA_ROPE_TYPE_IMROPE)
// and raw un-normed/un-rotated K (BF16) + 3D M-RoPE triple (used by prefill). Grid (R, IX_NH + 1 = 5), Block 128.
__global__ void __launch_bounds__(128) qsa_ix_write(
    const float* qraw, const float* kraw, const float* w_qn,
    float* ix_q, __nv_bfloat16* ix_kraw, int3* ix_pos,
    const Ctl* ctl, const LCtl* lc, const RopeAux* ra,
    int maxctx, float base, float eps, int is_pf) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x, warp = d >> 5, lane = d & 31;
  if (lc ? (r >= lc->total) : (!is_pf && !ctl->batched && r >= ctl->nrows)) return;
  const int pos = lc ? lc->pos[r] : (is_pf ? (ctl->pos0 + r) : row_pos(ctl, r));
  const int seq = lc ? lc->slot[r] : (is_pf ? ctl->seq0 : row_seq(ctl, r));

  int p0 = pos, p1 = pos, p2 = pos;
  if (ra) {
    if (ra->use_ovr && ra->ovr) { p0 = ra->ovr[3 * r]; p1 = ra->ovr[3 * r + 1]; p2 = ra->ovr[3 * r + 2]; }
    else { p0 = p1 = p2 = pos - ra->delta; }
  }

  if (hh == IX_NH) {
    if (pos >= 0 && pos < maxctx) {
      ix_kraw[((size_t)seq * maxctx + pos) * IX_HD + d] = __float2bfloat16(kraw[(size_t)r * IX_HD + d]);
      if (d == 0) ix_pos[(size_t)seq * maxctx + pos] = make_int3(p0, p1, p2);
    }
    return;
  }

  const float x = qraw[((size_t)r * IX_NH + hh) * IX_HD + d];
  const float ss = warp_sum(x * x);
  __shared__ float red[4], xs[IX_HD];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / IX_HD) + eps);
  const float xn = x * rs * w_qn[d];
  xs[d] = xn;
  __syncthreads();

  if (d < 32) {
    const int rp = (d % 3 == 0) ? p0 : ((d % 3 == 1) ? p1 : p2);
    float sn, cs; sincosf((float)rp * powf(base, -(float)d / 32.f), &sn, &cs);
    const float a0 = xs[d], a1 = xs[d + 32];
    xs[d] = a0 * cs - a1 * sn;
    xs[d + 32] = a1 * cs + a0 * sn;
  }
  __syncthreads();
  ix_q[((size_t)r * IX_NH + hh) * IX_HD + d] = xs[d];
}

// 4-cell raw K mean -> RMSNorm(128, w_kn, eps) -> Neox interleaved M-RoPE using block-start 4*b's M-RoPE position (qwen4exp.cpp:944-960).
// Grid R, Block 128.
__global__ void __launch_bounds__(128) qsa_ix_pool(
    const __nv_bfloat16* ix_kraw, const int3* ix_pos, const float* w_kn,
    __nv_bfloat16* ix_kpool, const Ctl* ctl, const LCtl* lc,
    int maxctx, int max_pools, float base, float eps, int is_pf) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, d = threadIdx.x, warp = d >> 5, lane = d & 31;
  if (lc ? (r >= lc->total) : (!is_pf && !ctl->batched && r >= ctl->nrows)) return;
  const int pos = lc ? lc->pos[r] : (is_pf ? (ctl->pos0 + r) : row_pos(ctl, r));
  if ((pos & 3) != 3 || pos < 3 || pos >= maxctx) return;

  const int seq = lc ? lc->slot[r] : (is_pf ? ctl->seq0 : row_seq(ctl, r));
  const int blk = pos >> 2;
  if (blk >= max_pools) return;
  const int pstart = blk << 2;
  const __nv_bfloat16* kb = ix_kraw + ((size_t)seq * maxctx + pstart) * IX_HD;
  const float km = 0.25f * (__bfloat162float(kb[d]) + __bfloat162float(kb[IX_HD + d]) +
                            __bfloat162float(kb[2 * IX_HD + d]) + __bfloat162float(kb[3 * IX_HD + d]));

  const float ss = warp_sum(km * km);
  __shared__ float red[4], xs[IX_HD];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / IX_HD) + eps);
  const float kn = km * rs * w_kn[d];
  xs[d] = kn;
  __syncthreads();

  if (d < 32) {
    const int3 pt = ix_pos[(size_t)seq * maxctx + pstart];
    const int rp = (d % 3 == 0) ? pt.x : ((d % 3 == 1) ? pt.y : pt.z);
    float sn, cs; sincosf((float)rp * powf(base, -(float)d / 32.f), &sn, &cs);
    const float a0 = xs[d], a1 = xs[d + 32];
    xs[d] = a0 * cs - a1 * sn;
    xs[d + 32] = a1 * cs + a0 * sn;
  }
  __syncthreads();
  ix_kpool[((size_t)seq * max_pools + blk) * IX_HD + d] = __float2bfloat16(xs[d]);
}

// Score complete 4-cell blocks (sum_{h=0..3} relu(dot(ix_q[h], ix_kpool[b])) * rsqrt(128)) and select top-512 blocks
// via exact 4-pass 8-bit IEEE-754 radix select (ties broken by lower block index b), plus ascending output of all 4*512 + tail positions!
// Grid R, Block 256.
__global__ void __launch_bounds__(256) qsa_ix_score(
    const float* ix_q, const __nv_bfloat16* ix_kpool,
    float* scores_buf, int* qsa_idx, int* qsa_cnt,
    const Ctl* ctl, const LCtl* lc, int max_pools, int is_pf) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (lc ? (r >= lc->total) : (!is_pf && r >= ctl->nrows)) { if (tid == 0) qsa_cnt[r] = 0; return; }
  const int pos = lc ? lc->pos[r] : (is_pf ? (ctl->pos0 + r) : row_pos(ctl, r));
  const int seq = lc ? lc->slot[r] : (is_pf ? ctl->seq0 : row_seq(ctl, r));

  int* idx_out = qsa_idx + (size_t)r * QSA_MAX_ATT;
  const int n_tok = pos + 1;
  const int n_full = n_tok >> 2;
  const int n_tail = n_tok & 3;

  // Dense fast path inside the same CUDA Graph whenever n_full <= 512 (pos < 2051): decode reads 0..pos directly with zero qsa_idx traffic!
  if (n_full <= QSA_TOPK) {
    if (is_pf) {
      for (int t = tid; t < n_tok; t += 256) idx_out[t] = t;
      if (tid == 0) qsa_cnt[r] = n_tok;
    }
    return;
  }

  __shared__ float sq[IX_NH][IX_HD];
  for (int i = tid; i < IX_NH * IX_HD; i += 256) sq[i >> 7][i & 127] = ix_q[(size_t)r * IX_Q + i];
  __syncthreads();

  float* sc = scores_buf + (size_t)r * max_pools;
  const __nv_bfloat16* kp_base = ix_kpool + (size_t)seq * max_pools * IX_HD;
  constexpr float scale = 0.08838834764831845f;   // 1 / sqrt(128)

  // Each of the 8 warps scores one block b per iteration (32 threads x 4 bf16 = 128 dims)
  for (int b = warp; b < n_full; b += 8) {
    const uint2 kv = *((const uint2*)(kp_base + (size_t)b * IX_HD) + lane);
    const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
    const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
    const int d0 = lane * 4;
    float d_h[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < IX_NH; h++) {
      const float4 qv = *(const float4*)(&sq[h][d0]);
      d_h[h] = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
    }
    float total = 0.f;
#pragma unroll
    for (int h = 0; h < IX_NH; h++) {
      const float s = warp_sum(d_h[h]);
      total += fmaxf(s, 0.f);
    }
    if (lane == 0) sc[b] = total * scale;
  }
  __syncthreads();

  // Exact 4-pass 8-bit MSB-to-LSB radix select of the 512th largest score (all scores >= 0 -> IEEE-754 uint32 bits are strictly monotonic!)
  __shared__ int hist[256];
  __shared__ uint32_t s_prefix, s_mask;
  __shared__ int s_rem, s_gt_cnt;
  if (tid == 0) { s_prefix = 0u; s_mask = 0u; s_rem = QSA_TOPK; }
  __syncthreads();

  for (int pass = 3; pass >= 0; pass--) {
    hist[tid] = 0;
    __syncthreads();
    const int shift = pass * 8;
    const uint32_t pref = s_prefix, msk = s_mask;
    for (int b = tid; b < n_full; b += 256) {
      const uint32_t u = __float_as_uint(sc[b]);
      if ((u & msk) == pref) atomicAdd(&hist[(u >> shift) & 0xFFu], 1);
    }
    __syncthreads();
    if (tid == 0) {
      int rem = s_rem, chosen = 0;
      for (int bucket = 255; bucket >= 0; bucket--) {
        const int c = hist[bucket];
        if (c >= rem) { chosen = bucket; break; }
        rem -= c;
      }
      s_prefix |= ((uint32_t)chosen << shift);
      s_mask   |= (0xFFu << shift);
      s_rem     = rem;
    }
    __syncthreads();
  }

  const uint32_t thresh_u = s_prefix;
  if (tid == 0) s_gt_cnt = 0;
  __syncthreads();
  int my_gt = 0;
  for (int b = tid; b < n_full; b += 256) if (__float_as_uint(sc[b]) > thresh_u) my_gt++;
  my_gt = warp_sum(my_gt);
  if (lane == 0) atomicAdd(&s_gt_cnt, my_gt);
  __syncthreads();

  // Deterministic ascending scan: keep all blocks with score > thresh, plus the first (512 - gt_cnt) blocks with score == thresh
  __shared__ int s_out_blk, s_eq_rem, w_eq[8], w_kp[8];
  if (tid == 0) { s_out_blk = 0; s_eq_rem = QSA_TOPK - s_gt_cnt; }
  __syncthreads();

  for (int base_b = 0; base_b < n_full; base_b += 256) {
    const int b = base_b + tid;
    bool keep = false;
    bool is_eq = false;
    if (b < n_full) {
      const uint32_t u = __float_as_uint(sc[b]);
      if (u > thresh_u) keep = true;
      else if (u == thresh_u) is_eq = true;
    }
    // Count equal elements in ascending thread order to break ties deterministically by smallest b
    const unsigned eq_bal = __ballot_sync(0xffffffffu, is_eq);
    if (lane == 0) w_eq[warp] = __popc(eq_bal);
    __syncthreads();
    int eq_before = 0;
    for (int w = 0; w < warp; w++) eq_before += w_eq[w];
    eq_before += __popc(eq_bal & ((1u << lane) - 1u));
    if (is_eq && eq_before < s_eq_rem) keep = true;
    const int eq_tot_chunk = w_eq[0] + w_eq[1] + w_eq[2] + w_eq[3] + w_eq[4] + w_eq[5] + w_eq[6] + w_eq[7];

    const unsigned kp_bal = __ballot_sync(0xffffffffu, keep);
    if (lane == 0) w_kp[warp] = __popc(kp_bal);
    __syncthreads();
    int kp_before = 0;
    for (int w = 0; w < warp; w++) kp_before += w_kp[w];
    kp_before += __popc(kp_bal & ((1u << lane) - 1u));
    if (keep) {
      const int out_bi = s_out_blk + kp_before;
      if (out_bi < QSA_TOPK) {
        int4* dst4 = (int4*)(idx_out + out_bi * 4);
        *dst4 = make_int4(b * 4, b * 4 + 1, b * 4 + 2, b * 4 + 3);
      }
    }
    const int kp_tot_chunk = w_kp[0] + w_kp[1] + w_kp[2] + w_kp[3] + w_kp[4] + w_kp[5] + w_kp[6] + w_kp[7];
    __syncthreads();
    if (tid == 0) {
      s_out_blk += kp_tot_chunk;
      s_eq_rem = max(0, s_eq_rem - eq_tot_chunk);
    }
    __syncthreads();
  }

  if (tid < n_tail) idx_out[QSA_TOPK * 4 + tid] = n_full * 4 + tid;
  if (tid == 0) qsa_cnt[r] = QSA_TOPK * 4 + n_tail;
}

// Indexed Split-KV GQA Attention over the selected qsa_idx[0 .. qsa_cnt[r]-1] KV positions (supports FP16, Q8_0, and Paged KV!).
// Grid (Q_SPL = 8, Q_NKV = 2, R), Block 256 (8 GQA query heads per KV head, 32 threads per query head, 8 dims per thread = 256 head_dim).
template <bool KVQ8>
__global__ void __launch_bounds__(256) attn_qsa_split(
    const float* q, const void* Kc, const void* Vc, const float* Ksc, const float* Vsc,
    const int* qsa_idx, const int* qsa_cnt, float* part, float* ml,
    const Ctl* ctl, const LCtl* lc, KvAddr ka, int is_pf) {
  pdl_trigger(); pdl_wait();
  constexpr int GQA = Q_NH / Q_NKV;   // 8
  const int sp = blockIdx.x, kh = blockIdx.y, r = blockIdx.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int qh = kh * GQA + warp;
  const size_t ml_idx = (((size_t)r * Q_NH + qh) * Q_SPL + sp) * 2;
  float* po = part + (((size_t)r * Q_NH + qh) * Q_SPL + sp) * Q_HD;

  if (lc ? (r >= lc->total) : (!is_pf && r >= ctl->nrows)) {
    if (lane == 0) { ml[ml_idx] = -INFINITY; ml[ml_idx + 1] = 0.f; }
    return;
  }

  const int pos = lc ? lc->pos[r] : (is_pf ? (ctl->pos0 + r) : row_pos(ctl, r));
  const bool dense_all = !is_pf && (((pos + 1) >> 2) <= QSA_TOPK);
  const int len = dense_all ? (pos + 1) : qsa_cnt[r];
  const int chunk = max(Q_MINC, (len + Q_SPL - 1) / Q_SPL);
  const int start = sp * chunk, end = min(len, start + chunk);
  if (start >= end) {
    if (lane == 0) { ml[ml_idx] = -INFINITY; ml[ml_idx + 1] = 0.f; }
    return;
  }

  const int seq = lc ? lc->slot[r] : (is_pf ? ctl->seq0 : row_seq(ctl, r));
  const int* idx_row = qsa_idx + (size_t)r * QSA_MAX_ATT;
  constexpr float sm = 0.0625f;   // 1 / sqrt(256)

  const float4 q0 = *((const float4*)(q + ((size_t)r * Q_NH + qh) * Q_HD) + lane * 2);
  const float4 q1 = *((const float4*)(q + ((size_t)r * Q_NH + qh) * Q_HD) + lane * 2 + 1);
  const float qv[8] = {q0.x * sm, q0.y * sm, q0.z * sm, q0.w * sm, q1.x * sm, q1.y * sm, q1.z * sm, q1.w * sm};

  float m = -INFINITY, l = 0.f;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  __shared__ float s_k[8][Q_HD], s_v[8][Q_HD];   // 8 KV positions loaded collaboratively by all 8 warps!
  for (int base_t = start; base_t < end; base_t += 8) {
    const int ti = base_t + warp;
    if (ti < end) {
      const int kv_pos = dense_all ? ti : idx_row[ti];
      const size_t row_idx = kv_row(ka, seq, Q_NKV, kh, kv_pos, 1);
      if constexpr (KVQ8) {
        const char4* kr0 = (const char4*)((const int8_t*)Kc + row_idx * Q_HD) + lane * 2;
        const char4* vr0 = (const char4*)((const int8_t*)Vc + row_idx * Q_HD) + lane * 2;
        const float ks = Ksc[row_idx], vs = Vsc[row_idx];
        const char4 ka0 = kr0[0], ka1 = kr0[1], va0 = vr0[0], va1 = vr0[1];
        const int d0 = lane * 8;
        s_k[warp][d0 + 0] = ks * ka0.x; s_k[warp][d0 + 1] = ks * ka0.y; s_k[warp][d0 + 2] = ks * ka0.z; s_k[warp][d0 + 3] = ks * ka0.w;
        s_k[warp][d0 + 4] = ks * ka1.x; s_k[warp][d0 + 5] = ks * ka1.y; s_k[warp][d0 + 6] = ks * ka1.z; s_k[warp][d0 + 7] = ks * ka1.w;
        s_v[warp][d0 + 0] = vs * va0.x; s_v[warp][d0 + 1] = vs * va0.y; s_v[warp][d0 + 2] = vs * va0.z; s_v[warp][d0 + 3] = vs * va0.w;
        s_v[warp][d0 + 4] = vs * va1.x; s_v[warp][d0 + 5] = vs * va1.y; s_v[warp][d0 + 6] = vs * va1.z; s_v[warp][d0 + 7] = vs * va1.w;
      } else {
        const uint4 kv4 = *((const uint4*)((const half*)Kc + row_idx * Q_HD) + lane);
        const uint4 vv4 = *((const uint4*)((const half*)Vc + row_idx * Q_HD) + lane);
        const half2* kh2 = (const half2*)&kv4; const half2* vh2 = (const half2*)&vv4;
        const int d0 = lane * 8;
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const float2 kf = __half22float2(kh2[u]), vf = __half22float2(vh2[u]);
          s_k[warp][d0 + 2 * u] = kf.x; s_k[warp][d0 + 2 * u + 1] = kf.y;
          s_v[warp][d0 + 2 * u] = vf.x; s_v[warp][d0 + 2 * u + 1] = vf.y;
        }
      }
    }
    __syncthreads();

    const int n_tile = min(8, end - base_t);
    for (int u = 0; u < n_tile; u++) {
      const int d0 = lane * 8;
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) dot = fmaf(qv[j], s_k[u][d0 + j], dot);
      const float sc = warp_sum(dot);
      const float mn = fmaxf(m, sc);
      const float alpha = __expf(m - mn);
      const float p = __expf(sc - mn);
      l = l * alpha + p;
      m = mn;
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j] = fmaf(p, s_v[u][d0 + j], acc[j] * alpha);
    }
    __syncthreads();
  }

  if (lane == 0) { ml[ml_idx] = m; ml[ml_idx + 1] = l; }
  const int d0 = lane * 8;
#pragma unroll
  for (int j = 0; j < 8; j++) po[d0 + j] = acc[j];
}

// Decode / verify / lanes combine for QSA Split-KV: combines active splits * sigmoid(gate) -> quantized aB/asc [R, Q_QD].
// Grid (Q_NH, R), Block 256.
__global__ void __launch_bounds__(256) attn_qsa_combine(
    const float* part, const float* ml, const float* gate,
    const int* qsa_cnt, const Ctl* ctl, const LCtl* lc, int8_t* aB, float2* asc) {
  pdl_wait(); pdl_trigger();
  const int qh = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  int n_act = 0;
  if (lc ? (r < lc->total) : (r < ctl->nrows)) {
    const int pos = lc ? lc->pos[r] : row_pos(ctl, r);
    const bool dense_all = (((pos + 1) >> 2) <= QSA_TOPK);
    const int len = dense_all ? (pos + 1) : qsa_cnt[r];
    const int chunk = max(Q_MINC, (len + Q_SPL - 1) / Q_SPL);
    n_act = min(Q_SPL, (len + chunk - 1) / chunk);
  }
  const float* mlr = ml + ((size_t)r * Q_NH + qh) * Q_SPL * 2;
  float m = -INFINITY;
  for (int s = 0; s < n_act; s++) m = fmaxf(m, mlr[s * 2]);
  float l = 0.f, acc = 0.f;
  for (int s = 0; s < n_act; s++) {
    const float ms = mlr[s * 2], ls = mlr[s * 2 + 1];
    if (ls > 0.f) {
      const float w = __expf(ms - m);
      l += ls * w;
      acc += part[(((size_t)r * Q_NH + qh) * Q_SPL + s) * Q_HD + d] * w;
    }
  }
  const float g = gate[((size_t)r * Q_NH + qh) * Q_HD + d];
  const float sig_g = 1.f / (1.f + __expf(-g));
  const float out = (l > 0.f ? (acc / l) : 0.f) * sig_g;
  quant_store(out, r, qh * 8 + (d >> 5), Q_QD / 32, aB, asc, d & 31);
}

// Prefill FP16 combine for QSA Split-KV when pos >= QSA_THRESH: combines splits * sigmoid(gate) -> FP16 ah [R, Q_QD].
// Grid (Q_NH, R), Block 256.
__global__ void __launch_bounds__(256) attn_qsa_combine_h(
    const float* part, const float* ml, const float* gate, half* ah) {
  const int qh = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const float* mlr = ml + ((size_t)r * Q_NH + qh) * Q_SPL * 2;
  float m = -INFINITY;
  for (int s = 0; s < Q_SPL; s++) m = fmaxf(m, mlr[s * 2]);
  float l = 0.f, acc = 0.f;
  for (int s = 0; s < Q_SPL; s++) {
    const float ms = mlr[s * 2], ls = mlr[s * 2 + 1];
    if (ls > 0.f) {
      const float w = __expf(ms - m);
      l += ls * w;
      acc += part[(((size_t)r * Q_NH + qh) * Q_SPL + s) * Q_HD + d] * w;
    }
  }
  const float g = gate[((size_t)r * Q_NH + qh) * Q_HD + d];
  const float sig_g = 1.f / (1.f + __expf(-g));
  const float out = (l > 0.f ? (acc / l) : 0.f) * sig_g;
  ah[((size_t)r * Q_NH + qh) * Q_HD + d] = __float2half(out);
}
