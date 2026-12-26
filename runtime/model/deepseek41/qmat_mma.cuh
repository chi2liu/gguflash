#pragma once
// Unified multi-quantization INT8 Tensor-Core MMA engine for DeepSeek-V4.1-Flash & DSpark.
// Supports Q8_0, MXFP4, Q6_K, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S (plus BF16 for tiny dense tensors).
// Strictly row-invariant across batch size R (verify == plain bit-for-bit).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "model/deepseek41/iq_tables.cuh"

enum QMatFmt : int {
  QM_Q8_0    = 0,
  QM_MXFP4   = 1,
  QM_Q6_K    = 2,
  QM_IQ3_XXS = 3,
  QM_IQ3_S   = 4,
  QM_IQ2_XXS = 5,
  QM_IQ2_XS  = 6,
  QM_IQ2_S   = 7,
  QM_BF16    = 8,
  QM_Q2_K    = 9,
  QM_Q3_K    = 10,
  QM_Q4_K    = 11,
  QM_Q5_K    = 12,
  QM_IQ1_S   = 13,
  QM_IQ1_M   = 14,
  QM_Q1_0    = 15,
};

struct QMat {
  int fmt = QM_Q8_0;
  int N = 0, K = 0;
  void* p[4] = {nullptr, nullptr, nullptr, nullptr};
  size_t stride[4] = {0, 0, 0, 0}; // per-expert byte strides (3D MoE)
};

__device__ __forceinline__ uint16_t qm_ld_u16(const uint8_t* p) {
  return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
__device__ __forceinline__ uint32_t qm_ld_u32(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
__device__ __forceinline__ float qm_e8m0_half(uint8_t x) {
  const uint32_t bits = (x < 2u) ? (0x00200000u << x) : ((uint32_t)(x - 1u) << 23);
  return __uint_as_float(bits);
}
__device__ __forceinline__ uint32_t qm_apply_sign4(uint32_t g, uint32_t s4) {
  // Valid for all IQ2/IQ3 grids: every grid byte is in [1..62] (nonzero), so (~b)+1 never carries across bytes.
  const uint32_t m1 = (s4 * 0x00204081u) & 0x01010101u;
  const uint32_t sm = m1 * 255u;
  return (g ^ sm) + m1;
}
__device__ __forceinline__ int2 qm_tab16_mxfp4(uint32_t q4) {
  const uint32_t T0 = 0x03020100u, T1 = 0x0c080604u, T2 = 0xfdfeff00u, T3 = 0xf4f8fafcu;
  const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
  const uint32_t q7  = q4 & 0x77777777u;
  uint32_t tmp[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const uint32_t sh = 16 * i;
    const uint32_t lo = __byte_perm(T0, T1, q7 >> sh);
    const uint32_t hi = __byte_perm(T2, T3, q7 >> sh);
    tmp[i] = __byte_perm(lo, hi, sel >> sh);
  }
  return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420), (int)__byte_perm(tmp[0], tmp[1], 0x7531));
}
__device__ __forceinline__ uint32_t qm_unpack6(int u, uint32_t Wa, uint32_t Wb, uint32_t H) {
  const uint32_t m = 0x0F0F0F0Fu, h3 = 0x03030303u;
  uint32_t v;
  switch (u) {
    case 0: v = (Wa & m) | ((H & h3) << 4); break;
    case 1: v = ((Wa >> 4) & m) | (((H >> 2) & h3) << 4); break;
    case 2: v = (Wb & m) | (((H >> 4) & h3) << 4); break;
    default: v = ((Wb >> 4) & m) | (((H >> 6) & h3) << 4); break;
  }
  return __vsub4(v, 0x20202020u);
}
__device__ __forceinline__ uint32_t qm_sel_byte(const uint4& v, int idx) {
  const uint32_t w = (idx >> 2) == 0 ? v.x : (idx >> 2) == 1 ? v.y : (idx >> 2) == 2 ? v.z : v.w;
  return (w >> ((idx & 3) * 8)) & 0xFFu;
}
__device__ __forceinline__ void qm_mma_k32_s8(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}
__device__ __forceinline__ void qm_mma_k16_s8(int* c, uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
               : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
               : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}

__device__ __forceinline__ uint32_t qm_unpack2_4(uint32_t b8) {
  return (b8 & 3u) | (((b8 >> 2) & 3u) << 8) | (((b8 >> 4) & 3u) << 16) | (((b8 >> 6) & 3u) << 24);
}
__device__ __forceinline__ uint32_t qm_unpack4_u(uint32_t u16) {
  return (u16 & 0x000Fu) | ((u16 & 0x00F0u) << 4) | ((u16 & 0x0F00u) << 8) | ((u16 & 0xF000u) << 12);
}
__device__ __forceinline__ uint32_t qm_unpack4_bias(uint32_t u16, uint32_t bias4) {
  return __vsub4(qm_unpack4_u(u16), bias4);
}
__device__ __forceinline__ uint32_t qm_expand_h4(uint32_t h4) {
  return ((h4 * 0x00204081u) & 0x01010101u) << 4;
}
__device__ __forceinline__ uint32_t qm_unpack1_pm1(uint32_t b4) {
  const uint32_t m1 = (b4 * 0x00204081u) & 0x01010101u;
  return ~(m1 * 254u);
}
__device__ __forceinline__ void qm_bsum32(uint32_t bx, uint32_t by, int t4, int& sa, int& sb) {
  int s = __dp4a(0x01010101, (int)bx, __dp4a(0x01010101, (int)by, 0));
  s += __shfl_xor_sync(0xffffffffu, s, 1);
  s += __shfl_xor_sync(0xffffffffu, s, 2);
  sa = __shfl_sync(0xffffffffu, s, (2 * t4) * 4);
  sb = __shfl_sync(0xffffffffu, s, (2 * t4 + 1) * 4);
}
__device__ __forceinline__ void qm_bsum16(uint32_t bx, uint32_t by, int t4,
                                          int& slo_a, int& slo_b, int& shi_a, int& shi_b) {
  int slo = __dp4a(0x01010101, (int)bx, 0);
  int shi = __dp4a(0x01010101, (int)by, 0);
  slo += __shfl_xor_sync(0xffffffffu, slo, 1); slo += __shfl_xor_sync(0xffffffffu, slo, 2);
  shi += __shfl_xor_sync(0xffffffffu, shi, 1); shi += __shfl_xor_sync(0xffffffffu, shi, 2);
  slo_a = __shfl_sync(0xffffffffu, slo, (2 * t4) * 4);
  slo_b = __shfl_sync(0xffffffffu, slo, (2 * t4 + 1) * 4);
  shi_a = __shfl_sync(0xffffffffu, shi, (2 * t4) * 4);
  shi_b = __shfl_sync(0xffffffffu, shi, (2 * t4 + 1) * 4);
}
__device__ __forceinline__ void qm_get_sc_min_k4(const uint8_t* scales, int j, uint8_t& sc, uint8_t& mn) {
  if (j < 4) { sc = scales[j] & 63u; mn = scales[j + 4] & 63u; }
  else {
    sc = (scales[j + 4] & 0xFu) | ((scales[j - 4] >> 6) << 4);
    mn = (scales[j + 4] >> 4)   | ((scales[j] >> 6) << 4);
  }
}

// ================================================================== Activation quantization (per-32 B-fragment order)
// xB : [ntile][ng][32 lanes] uint2 (each lane holds 4 bytes k_lo + 4 bytes k_hi of row grp)
// xsc: [ntile][ng][8 cols] float
__device__ __forceinline__ void qm_quant_store32(float v, int r, int group, int ng, int8_t* xB, float* xsc, int lane) {
  float amax = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float d = amax * (1.0f / 127.0f);
  const float id = d > 0.0f ? (1.0f / d) : 0.0f;
  const int q = __float2int_rn(v * id);
  const int nt = r >> 3, col = r & 7;
  const int hl = lane >> 4, t4 = (lane & 15) >> 2, i = lane & 3;
  const size_t base = ((size_t)nt * ng + group) * 32;
  xB[(base + col * 4 + t4) * 8 + hl * 4 + i] = (int8_t)q;
  if (lane == 0) xsc[((size_t)nt * ng + group) * 8 + col] = d;
}

__global__ void qm_quant_x_k(const float* __restrict__ x, int8_t* __restrict__ xB, float* __restrict__ xsc, int K, int R) {
  const int ng = K >> 5;
  const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int r = blockIdx.y;
  const int lane = threadIdx.x & 31;
  if (g >= ng || r >= R) return;
  const float v = x[(size_t)r * K + g * 32 + lane];
  qm_quant_store32(v, r, g, ng, xB, xsc, lane);
}

// ================================================================== GPU Repacking Kernels (load-time, fast)
__global__ void qm_repack_q8_0_k(const uint8_t* __restrict__ raw, int4* __restrict__ q, uint32_t* __restrict__ sc,
                                 int ng, int ng_full, int g0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  for (int g = warp; g < ng; g += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * ng_full + (g0 + g)) * 34;
    const uint8_t* b1 = raw + ((size_t)r1 * ng_full + (g0 + g)) * 34;
    const size_t tbase = (size_t)tile * ng + g;
    q[tbase * 32 + lid] = make_int4((int)qm_ld_u32(b0 + 2 + 4 * t4), (int)qm_ld_u32(b1 + 2 + 4 * t4),
                                    (int)qm_ld_u32(b0 + 18 + 4 * t4), (int)qm_ld_u32(b1 + 18 + 4 * t4));
    if (t4 == 0) sc[tbase * 8 + grp] = (uint32_t)qm_ld_u16(b0) | ((uint32_t)qm_ld_u16(b1) << 16);
  }
}

__global__ void qm_repack_mxfp4_k(const uint8_t* __restrict__ raw, uint2* __restrict__ q, uint16_t* __restrict__ sc,
                                  int ng, int ng_full, int g0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  for (int g = warp; g < ng; g += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * ng_full + (g0 + g)) * 17;
    const uint8_t* b1 = raw + ((size_t)r1 * ng_full + (g0 + g)) * 17;
    const size_t tbase = (size_t)tile * ng + g;
    q[tbase * 32 + lid] = make_uint2(qm_ld_u32(b0 + 1 + 4 * t4), qm_ld_u32(b1 + 1 + 4 * t4));
    if (t4 == 0) sc[tbase * 8 + grp] = (uint16_t)b0[0] | ((uint16_t)b1[0] << 8);
  }
}

__device__ __forceinline__ int qm_v6(const uint8_t* b, int e) {
  const int n = e >> 7, w = e & 127, q = w >> 5, l = w & 31;
  const uint8_t* ql = b + n * 64;
  const uint8_t* qh = b + 128 + n * 32;
  switch (q) {
    case 0: return (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
    case 1: return (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
    case 2: return (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
    default: return (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
  }
}

__global__ void qm_repack_q6_k_k(const uint8_t* __restrict__ raw, uint4* __restrict__ ql_o, uint2* __restrict__ qh_o,
                                 uint4* __restrict__ sc_o, uint32_t* __restrict__ d_o,
                                 int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 210;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 210;
    const size_t base = (size_t)tile * nsb + sb;
    if (t4 == 0) {
      uint4 s0, s1;
      s0.x = qm_ld_u32(b0 + 192); s0.y = qm_ld_u32(b0 + 196); s0.z = qm_ld_u32(b0 + 200); s0.w = qm_ld_u32(b0 + 204);
      s1.x = qm_ld_u32(b1 + 192); s1.y = qm_ld_u32(b1 + 196); s1.z = qm_ld_u32(b1 + 200); s1.w = qm_ld_u32(b1 + 204);
      sc_o[base * 16 + grp]     = s0;
      sc_o[base * 16 + grp + 8] = s1;
      d_o[base * 8 + grp]       = (uint32_t)qm_ld_u16(b0 + 208) | ((uint32_t)qm_ld_u16(b1 + 208) << 16);
    }
    for (int q4 = 0; q4 < 4; q4++) {
      uint32_t Wa[2] = {0, 0}, Wb[2] = {0, 0}, H[2] = {0, 0};
      for (int rs = 0; rs < 2; rs++) {
        const uint8_t* b = rs ? b1 : b0;
        for (int i = 0; i < 4; i++) {
          int v[4];
          for (int u = 0; u < 4; u++) v[u] = qm_v6(b, (q4 * 4 + u) * 16 + t4 * 4 + i);
          Wa[rs] |= (uint32_t)((v[0] & 0xF) | ((v[1] & 0xF) << 4)) << (8 * i);
          Wb[rs] |= (uint32_t)((v[2] & 0xF) | ((v[3] & 0xF) << 4)) << (8 * i);
          H[rs]  |= (uint32_t)((v[0] >> 4) | ((v[1] >> 4) << 2) | ((v[2] >> 4) << 4) | ((v[3] >> 4) << 6)) << (8 * i);
        }
      }
      ql_o[(base * 4 + q4) * 32 + lid] = make_uint4(Wa[0], Wb[0], Wa[1], Wb[1]);
      qh_o[(base * 4 + q4) * 32 + lid] = make_uint2(H[0], H[1]);
    }
  }
}

__global__ void qm_repack_iq3_xxs_k(const uint8_t* __restrict__ raw, uint32_t* __restrict__ q_o, uint16_t* __restrict__ s_o,
                                    uint8_t* __restrict__ sc_o, uint32_t* __restrict__ d_o,
                                    int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb * 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 98;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 98;
    const size_t sbase = (size_t)tile * nsb + sb;
    if (t4 == 0) d_o[sbase * 8 + grp] = (uint32_t)qm_ld_u16(b0) | ((uint32_t)qm_ld_u16(b1) << 16);
    for (int j = 0; j < 8; j++) {
      const uint32_t aux0 = qm_ld_u32(b0 + 66 + 4 * j);
      const uint32_t aux1 = qm_ld_u32(b1 + 66 + 4 * j);
      const uint32_t idx_lo0 = b0[2 + 8 * j + t4],     idx_hi0 = b0[2 + 8 * j + 4 + t4];
      const uint32_t idx_lo1 = b1[2 + 8 * j + t4],     idx_hi1 = b1[2 + 8 * j + 4 + t4];
      const int l_lo = t4 >> 1, l_hi = 2 + (t4 >> 1), sh = 4 * (t4 & 1);
      const uint32_t s_lo0 = (D_KSIGNS_IQ2XS[(aux0 >> (7 * l_lo)) & 127u] >> sh) & 15u;
      const uint32_t s_hi0 = (D_KSIGNS_IQ2XS[(aux0 >> (7 * l_hi)) & 127u] >> sh) & 15u;
      const uint32_t s_lo1 = (D_KSIGNS_IQ2XS[(aux1 >> (7 * l_lo)) & 127u] >> sh) & 15u;
      const uint32_t s_hi1 = (D_KSIGNS_IQ2XS[(aux1 >> (7 * l_hi)) & 127u] >> sh) & 15u;
      const size_t tbase = (size_t)tile * ng + sb * 8 + j;
      q_o[tbase * 32 + lid] = idx_lo0 | (idx_hi0 << 8) | (idx_lo1 << 16) | (idx_hi1 << 24);
      s_o[tbase * 32 + lid] = (uint16_t)(s_lo0 | (s_hi0 << 4) | (s_lo1 << 8) | (s_hi1 << 12));
      if (t4 == 0) sc_o[tbase * 8 + grp] = (uint8_t)((aux0 >> 28) | ((aux1 >> 28) << 4));
    }
  }
}

__global__ void qm_repack_iq3_s_k(const uint8_t* __restrict__ raw, uint32_t* __restrict__ q_o, uint32_t* __restrict__ sh_o,
                                  uint8_t* __restrict__ sc_o, uint32_t* __restrict__ d_o,
                                  int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb * 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 110;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 110;
    const size_t sbase = (size_t)tile * nsb + sb;
    if (t4 == 0) d_o[sbase * 8 + grp] = (uint32_t)qm_ld_u16(b0) | ((uint32_t)qm_ld_u16(b1) << 16);
    for (int j = 0; j < 8; j++) {
      const uint32_t idx_lo0 = b0[2 + 8 * j + t4],     idx_hi0 = b0[2 + 8 * j + 4 + t4];
      const uint32_t idx_lo1 = b1[2 + 8 * j + t4],     idx_hi1 = b1[2 + 8 * j + 4 + t4];
      const uint8_t  qh0 = b0[66 + j], qh1 = b1[66 + j];
      const uint32_t h_lo0 = (qh0 >> t4) & 1u, h_hi0 = (qh0 >> (4 + t4)) & 1u;
      const uint32_t h_lo1 = (qh1 >> t4) & 1u, h_hi1 = (qh1 >> (4 + t4)) & 1u;
      const int l_lo = t4 >> 1, l_hi = 2 + (t4 >> 1), sh = 4 * (t4 & 1);
      const uint32_t s_lo0 = (b0[74 + 4 * j + l_lo] >> sh) & 15u;
      const uint32_t s_hi0 = (b0[74 + 4 * j + l_hi] >> sh) & 15u;
      const uint32_t s_lo1 = (b1[74 + 4 * j + l_lo] >> sh) & 15u;
      const uint32_t s_hi1 = (b1[74 + 4 * j + l_hi] >> sh) & 15u;
      const size_t tbase = (size_t)tile * ng + sb * 8 + j;
      q_o[tbase * 32 + lid]  = idx_lo0 | (idx_hi0 << 8) | (idx_lo1 << 16) | (idx_hi1 << 24);
      sh_o[tbase * 32 + lid] = s_lo0 | (s_hi0 << 4) | (s_lo1 << 8) | (s_hi1 << 12)
                             | (h_lo0 << 16) | (h_hi0 << 17) | (h_lo1 << 18) | (h_hi1 << 19);
      if (t4 == 0) {
        const uint8_t sc0 = (j & 1) ? (b0[106 + (j >> 1)] >> 4) : (b0[106 + (j >> 1)] & 15u);
        const uint8_t sc1 = (j & 1) ? (b1[106 + (j >> 1)] >> 4) : (b1[106 + (j >> 1)] & 15u);
        sc_o[tbase * 8 + grp] = (uint8_t)(sc0 | (sc1 << 4));
      }
    }
  }
}

__global__ void qm_repack_iq2_xxs_k(const uint8_t* __restrict__ raw, uint4* __restrict__ qs_o,
                                    uint8_t* __restrict__ sc_o, uint32_t* __restrict__ d_o,
                                    int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  if (t4 != 0) return;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb * 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 66;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 66;
    const size_t sbase = (size_t)tile * nsb + sb;
    d_o[sbase * 8 + grp] = (uint32_t)qm_ld_u16(b0) | ((uint32_t)qm_ld_u16(b1) << 16);
    for (int j = 0; j < 8; j++) {
      const uint32_t q0 = qm_ld_u32(b0 + 2 + 8 * j), a0 = qm_ld_u32(b0 + 6 + 8 * j);
      const uint32_t q1 = qm_ld_u32(b1 + 2 + 8 * j), a1 = qm_ld_u32(b1 + 6 + 8 * j);
      uint32_t sg0 = 0, sg1 = 0;
#pragma unroll
      for (int l = 0; l < 4; l++) {
        sg0 |= (uint32_t)D_KSIGNS_IQ2XS[(a0 >> (7 * l)) & 127u] << (8 * l);
        sg1 |= (uint32_t)D_KSIGNS_IQ2XS[(a1 >> (7 * l)) & 127u] << (8 * l);
      }
      const size_t tbase = (size_t)tile * ng + sb * 8 + j;
      qs_o[tbase * 8 + grp] = make_uint4(q0, q1, sg0, sg1);
      sc_o[tbase * 8 + grp] = (uint8_t)((a0 >> 28) | ((a1 >> 28) << 4));
    }
  }
}

__global__ void qm_repack_iq2_xs_k(const uint8_t* __restrict__ raw, uint4* __restrict__ qs_o, uint8_t* __restrict__ qh_o,
                                   uint16_t* __restrict__ sc_o, uint32_t* __restrict__ d_o,
                                   int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  if (t4 != 0) return;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb * 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 74;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 74;
    const size_t sbase = (size_t)tile * nsb + sb;
    d_o[sbase * 8 + grp] = (uint32_t)qm_ld_u16(b0) | ((uint32_t)qm_ld_u16(b1) << 16);
    for (int j = 0; j < 8; j++) {
      uint32_t q0 = 0, q1 = 0, sg0 = 0, sg1 = 0, h = 0;
#pragma unroll
      for (int l = 0; l < 4; l++) {
        const uint16_t w0 = qm_ld_u16(b0 + 2 + 8 * j + 2 * l);
        const uint16_t w1 = qm_ld_u16(b1 + 2 + 8 * j + 2 * l);
        q0  |= (uint32_t)(w0 & 255u) << (8 * l);
        q1  |= (uint32_t)(w1 & 255u) << (8 * l);
        h   |= (((uint32_t)(w0 >> 8) & 1u) << l) | (((uint32_t)(w1 >> 8) & 1u) << (4 + l));
        sg0 |= (uint32_t)D_KSIGNS_IQ2XS[w0 >> 9] << (8 * l);
        sg1 |= (uint32_t)D_KSIGNS_IQ2XS[w1 >> 9] << (8 * l);
      }
      const size_t tbase = (size_t)tile * ng + sb * 8 + j;
      qs_o[tbase * 8 + grp] = make_uint4(q0, q1, sg0, sg1);
      qh_o[tbase * 8 + grp] = (uint8_t)h;
      sc_o[tbase * 8 + grp] = (uint16_t)b0[66 + j] | ((uint16_t)b1[66 + j] << 8);
    }
  }
}

__global__ void qm_repack_iq2_s_k(const uint8_t* __restrict__ raw, uint4* __restrict__ qs_o, uint16_t* __restrict__ qh_o,
                                  uint16_t* __restrict__ sc_o, uint32_t* __restrict__ d_o,
                                  int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  if (t4 != 0) return;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb * 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 82;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 82;
    const size_t sbase = (size_t)tile * nsb + sb;
    d_o[sbase * 8 + grp] = (uint32_t)qm_ld_u16(b0) | ((uint32_t)qm_ld_u16(b1) << 16);
    for (int j = 0; j < 8; j++) {
      const size_t tbase = (size_t)tile * ng + sb * 8 + j;
      qs_o[tbase * 8 + grp] = make_uint4(qm_ld_u32(b0 + 2 + 4 * j),  qm_ld_u32(b1 + 2 + 4 * j),
                                         qm_ld_u32(b0 + 34 + 4 * j), qm_ld_u32(b1 + 34 + 4 * j));
      qh_o[tbase * 8 + grp] = (uint16_t)b0[66 + j] | ((uint16_t)b1[66 + j] << 8);
      sc_o[tbase * 8 + grp] = (uint16_t)b0[74 + j] | ((uint16_t)b1[74 + j] << 8);
    }
  }
}

__global__ void qm_repack_q2_k_k(const uint8_t* __restrict__ raw, uint32_t* __restrict__ q_o,
                                 uint32_t* __restrict__ sc_o, uint2* __restrict__ dm_o,
                                 int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb * 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 84;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 84;
    const size_t sbase = (size_t)tile * nsb + sb;
    if (t4 == 0) dm_o[sbase * 8 + grp] = make_uint2(qm_ld_u32(b0 + 80), qm_ld_u32(b1 + 80));
    for (int j = 0; j < 8; j++) {
      const int half = j >> 2, sub = j & 3, shift = 2 * sub;
      const uint8_t* q0 = b0 + 16 + half * 32;
      const uint8_t* q1 = b1 + 16 + half * 32;
      uint32_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        lo0 |= (uint32_t)((q0[4 * t4 + i]      >> shift) & 3u) << (2 * i);
        hi0 |= (uint32_t)((q0[16 + 4 * t4 + i] >> shift) & 3u) << (2 * i);
        lo1 |= (uint32_t)((q1[4 * t4 + i]      >> shift) & 3u) << (2 * i);
        hi1 |= (uint32_t)((q1[16 + 4 * t4 + i] >> shift) & 3u) << (2 * i);
      }
      const size_t tbase = (size_t)tile * ng + sb * 8 + j;
      q_o[tbase * 32 + lid] = lo0 | (hi0 << 8) | (lo1 << 16) | (hi1 << 24);
      if (t4 == 0) {
        sc_o[tbase * 8 + grp] = (uint32_t)b0[2 * j] | ((uint32_t)b0[2 * j + 1] << 8)
                              | ((uint32_t)b1[2 * j] << 16) | ((uint32_t)b1[2 * j + 1] << 24);
      }
    }
  }
}

__global__ void qm_repack_q3_k_k(const uint8_t* __restrict__ raw, uint2* __restrict__ q_o,
                                 uint32_t* __restrict__ sc_o, uint32_t* __restrict__ d_o,
                                 int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb * 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 110;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 110;
    const size_t sbase = (size_t)tile * nsb + sb;
    uint32_t aux0[4], aux1[4];
    if (t4 == 0) {
      d_o[sbase * 8 + grp] = (uint32_t)qm_ld_u16(b0 + 108) | ((uint32_t)qm_ld_u16(b1 + 108) << 16);
      const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
      uint32_t a0 = qm_ld_u32(b0 + 96), a1 = qm_ld_u32(b0 + 100), t0 = qm_ld_u32(b0 + 104);
      aux0[0] = (a0 & km2) | (((t0 >> 0) & km1) << 4);
      aux0[1] = (a1 & km2) | (((t0 >> 2) & km1) << 4);
      aux0[2] = ((a0 >> 4) & km2) | (((t0 >> 4) & km1) << 4);
      aux0[3] = ((a1 >> 4) & km2) | (((t0 >> 6) & km1) << 4);
      uint32_t c0 = qm_ld_u32(b1 + 96), c1 = qm_ld_u32(b1 + 100), t1 = qm_ld_u32(b1 + 104);
      aux1[0] = (c0 & km2) | (((t1 >> 0) & km1) << 4);
      aux1[1] = (c1 & km2) | (((t1 >> 2) & km1) << 4);
      aux1[2] = ((c0 >> 4) & km2) | (((t1 >> 4) & km1) << 4);
      aux1[3] = ((c1 >> 4) & km2) | (((t1 >> 6) & km1) << 4);
    }
    const uint8_t* sc0 = (const uint8_t*)aux0;
    const uint8_t* sc1 = (const uint8_t*)aux1;
    for (int j = 0; j < 8; j++) {
      const int half = j >> 2, sub = j & 3, shift = 2 * sub;
      const uint8_t m = (uint8_t)(1u << j);
      const uint8_t* hm0 = b0,      *q0 = b0 + 32 + half * 32;
      const uint8_t* hm1 = b1,      *q1 = b1 + 32 + half * 32;
      uint32_t w0 = 0, w1 = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t v0_lo = ((q0[4 * t4 + i]      >> shift) & 3u) + ((hm0[4 * t4 + i]      & m) ? 4u : 0u);
        const uint32_t v0_hi = ((q0[16 + 4 * t4 + i] >> shift) & 3u) + ((hm0[16 + 4 * t4 + i] & m) ? 4u : 0u);
        const uint32_t v1_lo = ((q1[4 * t4 + i]      >> shift) & 3u) + ((hm1[4 * t4 + i]      & m) ? 4u : 0u);
        const uint32_t v1_hi = ((q1[16 + 4 * t4 + i] >> shift) & 3u) + ((hm1[16 + 4 * t4 + i] & m) ? 4u : 0u);
        w0 |= (v0_lo << (4 * i)) | (v0_hi << (16 + 4 * i));
        w1 |= (v1_lo << (4 * i)) | (v1_hi << (16 + 4 * i));
      }
      const size_t tbase = (size_t)tile * ng + sb * 8 + j;
      q_o[tbase * 32 + lid] = make_uint2(w0, w1);
      if (t4 == 0) {
        const uint32_t s0l = (uint8_t)(sc0[2 * j]     - 32);
        const uint32_t s0h = (uint8_t)(sc0[2 * j + 1] - 32);
        const uint32_t s1l = (uint8_t)(sc1[2 * j]     - 32);
        const uint32_t s1h = (uint8_t)(sc1[2 * j + 1] - 32);
        sc_o[tbase * 8 + grp] = s0l | (s0h << 8) | (s1l << 16) | (s1h << 24);
      }
    }
  }
}

__global__ void qm_repack_q4_k_k(const uint8_t* __restrict__ raw, uint2* __restrict__ q_o,
                                 uint32_t* __restrict__ sc_o, uint2* __restrict__ dm_o,
                                 int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb * 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 144;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 144;
    const size_t sbase = (size_t)tile * nsb + sb;
    if (t4 == 0) dm_o[sbase * 8 + grp] = make_uint2(qm_ld_u32(b0), qm_ld_u32(b1));
    for (int j = 0; j < 8; j++) {
      const int pair = j >> 1, hi = j & 1;
      const uint8_t* q0 = b0 + 16 + pair * 32;
      const uint8_t* q1 = b1 + 16 + pair * 32;
      uint32_t w0 = 0, w1 = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t v0_lo = hi ? (q0[4 * t4 + i] >> 4)      : (q0[4 * t4 + i] & 0xFu);
        const uint32_t v0_hi = hi ? (q0[16 + 4 * t4 + i] >> 4) : (q0[16 + 4 * t4 + i] & 0xFu);
        const uint32_t v1_lo = hi ? (q1[4 * t4 + i] >> 4)      : (q1[4 * t4 + i] & 0xFu);
        const uint32_t v1_hi = hi ? (q1[16 + 4 * t4 + i] >> 4) : (q1[16 + 4 * t4 + i] & 0xFu);
        w0 |= (v0_lo << (4 * i)) | (v0_hi << (16 + 4 * i));
        w1 |= (v1_lo << (4 * i)) | (v1_hi << (16 + 4 * i));
      }
      const size_t tbase = (size_t)tile * ng + sb * 8 + j;
      q_o[tbase * 32 + lid] = make_uint2(w0, w1);
      if (t4 == 0) {
        uint8_t s0, m0, s1, m1;
        qm_get_sc_min_k4(b0 + 4, j, s0, m0);
        qm_get_sc_min_k4(b1 + 4, j, s1, m1);
        sc_o[tbase * 8 + grp] = (uint32_t)s0 | ((uint32_t)m0 << 8) | ((uint32_t)s1 << 16) | ((uint32_t)m1 << 24);
      }
    }
  }
}

__global__ void qm_repack_q5_k_k(const uint8_t* __restrict__ raw, uint2* __restrict__ q_o, uint16_t* __restrict__ qh_o,
                                 uint32_t* __restrict__ sc_o, uint2* __restrict__ dm_o,
                                 int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb * 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 176;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 176;
    const size_t sbase = (size_t)tile * nsb + sb;
    if (t4 == 0) dm_o[sbase * 8 + grp] = make_uint2(qm_ld_u32(b0), qm_ld_u32(b1));
    for (int j = 0; j < 8; j++) {
      const int pair = j >> 1, hi = j & 1;
      const uint8_t* h0 = b0 + 16, *q0 = b0 + 48 + pair * 32;
      const uint8_t* h1 = b1 + 16, *q1 = b1 + 48 + pair * 32;
      uint32_t w0 = 0, w1 = 0, hb = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint32_t v0_lo = hi ? (q0[4 * t4 + i] >> 4)      : (q0[4 * t4 + i] & 0xFu);
        const uint32_t v0_hi = hi ? (q0[16 + 4 * t4 + i] >> 4) : (q0[16 + 4 * t4 + i] & 0xFu);
        const uint32_t v1_lo = hi ? (q1[4 * t4 + i] >> 4)      : (q1[4 * t4 + i] & 0xFu);
        const uint32_t v1_hi = hi ? (q1[16 + 4 * t4 + i] >> 4) : (q1[16 + 4 * t4 + i] & 0xFu);
        w0 |= (v0_lo << (4 * i)) | (v0_hi << (16 + 4 * i));
        w1 |= (v1_lo << (4 * i)) | (v1_hi << (16 + 4 * i));
        hb |= (((uint32_t)(h0[4 * t4 + i]      >> j) & 1u) << (0 + i))
            | (((uint32_t)(h0[16 + 4 * t4 + i] >> j) & 1u) << (4 + i))
            | (((uint32_t)(h1[4 * t4 + i]      >> j) & 1u) << (8 + i))
            | (((uint32_t)(h1[16 + 4 * t4 + i] >> j) & 1u) << (12 + i));
      }
      const size_t tbase = (size_t)tile * ng + sb * 8 + j;
      q_o[tbase * 32 + lid]  = make_uint2(w0, w1);
      qh_o[tbase * 32 + lid] = (uint16_t)hb;
      if (t4 == 0) {
        uint8_t s0, m0, s1, m1;
        qm_get_sc_min_k4(b0 + 4, j, s0, m0);
        qm_get_sc_min_k4(b1 + 4, j, s1, m1);
        sc_o[tbase * 8 + grp] = (uint32_t)s0 | ((uint32_t)m0 << 8) | ((uint32_t)s1 << 16) | ((uint32_t)m1 << 24);
      }
    }
  }
}

__global__ void qm_repack_iq1_s_k(const uint8_t* __restrict__ raw, uint4* __restrict__ qs_o,
                                  uint32_t* __restrict__ d_o,
                                  int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  if (t4 != 0) return;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb * 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 50;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 50;
    const size_t sbase = (size_t)tile * nsb + sb;
    d_o[sbase * 8 + grp] = (uint32_t)qm_ld_u16(b0) | ((uint32_t)qm_ld_u16(b1) << 16);
    for (int j = 0; j < 8; j++) {
      const uint32_t q0 = qm_ld_u32(b0 + 2 + 4 * j);
      const uint32_t q1 = qm_ld_u32(b1 + 2 + 4 * j);
      const uint32_t h0 = qm_ld_u16(b0 + 34 + 2 * j);
      const uint32_t h1 = qm_ld_u16(b1 + 34 + 2 * j);
      const size_t tbase = (size_t)tile * ng + sb * 8 + j;
      qs_o[tbase * 8 + grp] = make_uint4(q0, q1, h0 | (h1 << 16), 0u);
    }
  }
}

__global__ void qm_repack_iq1_m_k(const uint8_t* __restrict__ raw, uint4* __restrict__ qs_o,
                                  uint32_t* __restrict__ d_o,
                                  int nsb, int nsb_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  if (t4 != 0) return;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb * 8;
  for (int sb = warp; sb < nsb; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb_full + (sb0 + sb)) * 56;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb_full + (sb0 + sb)) * 56;
    const size_t sbase = (size_t)tile * nsb + sb;
    uint16_t s0[4], s1[4];
#pragma unroll
    for (int k = 0; k < 4; k++) { s0[k] = qm_ld_u16(b0 + 48 + 2 * k); s1[k] = qm_ld_u16(b1 + 48 + 2 * k); }
    const uint32_t dh0 = (s0[0] >> 12) | ((s0[1] >> 8) & 0x00f0u) | ((s0[2] >> 4) & 0x0f00u) | (s0[3] & 0xf000u);
    const uint32_t dh1 = (s1[0] >> 12) | ((s1[1] >> 8) & 0x00f0u) | ((s1[2] >> 4) & 0x0f00u) | (s1[3] & 0xf000u);
    d_o[sbase * 8 + grp] = dh0 | (dh1 << 16);
    for (int j = 0; j < 8; j++) {
      const uint32_t q0 = qm_ld_u32(b0 + 4 * j);
      const uint32_t q1 = qm_ld_u32(b1 + 4 * j);
      const uint32_t h0 = qm_ld_u16(b0 + 32 + 2 * j);
      const uint32_t h1 = qm_ld_u16(b1 + 32 + 2 * j);
      const int sh = 6 * (j & 1);
      const uint32_t s0l = (s0[j >> 1] >> (sh + 0)) & 7u, s0h = (s0[j >> 1] >> (sh + 3)) & 7u;
      const uint32_t s1l = (s1[j >> 1] >> (sh + 0)) & 7u, s1h = (s1[j >> 1] >> (sh + 3)) & 7u;
      const uint32_t sp = s0l | (s0h << 4) | (s1l << 8) | (s1h << 12);
      const size_t tbase = (size_t)tile * ng + sb * 8 + j;
      qs_o[tbase * 8 + grp] = make_uint4(q0, q1, h0 | (h1 << 16), sp);
    }
  }
}

__global__ void qm_repack_q1_0_k(const uint8_t* __restrict__ raw, uint16_t* __restrict__ q_o,
                                 uint32_t* __restrict__ d_o,
                                 int nsb128, int nsb128_full, int sb0) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int grp = lid >> 2, t4 = lid & 3;
  const int r0 = tile * 16 + grp, r1 = r0 + 8;
  const int ng = nsb128 * 4;
  for (int sb = warp; sb < nsb128; sb += nw) {
    const uint8_t* b0 = raw + ((size_t)r0 * nsb128_full + (sb0 + sb)) * 18;
    const uint8_t* b1 = raw + ((size_t)r1 * nsb128_full + (sb0 + sb)) * 18;
    const size_t sbase = (size_t)tile * nsb128 + sb;
    if (t4 == 0) d_o[sbase * 8 + grp] = (uint32_t)qm_ld_u16(b0) | ((uint32_t)qm_ld_u16(b1) << 16);
    for (int j = 0; j < 4; j++) {
      const uint8_t* q0 = b0 + 2 + j * 4;
      const uint8_t* q1 = b1 + 2 + j * 4;
      const int by = t4 >> 1, sh = 4 * (t4 & 1);
      const uint32_t lo0 = (q0[by]     >> sh) & 0xFu;
      const uint32_t hi0 = (q0[2 + by] >> sh) & 0xFu;
      const uint32_t lo1 = (q1[by]     >> sh) & 0xFu;
      const uint32_t hi1 = (q1[2 + by] >> sh) & 0xFu;
      const size_t tbase = (size_t)tile * ng + sb * 4 + j;
      q_o[tbase * 32 + lid] = (uint16_t)(lo0 | (hi0 << 4) | (lo1 << 8) | (hi1 << 12));
    }
  }
}

// ================================================================== Core Unified Inner Tile Accumulator (Dense + MoE)
template <int FMT, int NT, int NW>
__device__ __forceinline__ void qm_tile_accum(
    const void* p0, const void* p1, const void* p2, const void* p3,
    const uint2* __restrict__ xB, const float2* __restrict__ xsc,
    int tile, int ng, int warp, int lid, int grp, int t4,
    float acc[NT][4]) {
  const int nsb = ng >> 3;
  if constexpr (FMT == QM_Q8_0) {
    const int4* q = (const int4*)p0;
    const uint32_t* sc = (const uint32_t*)p1;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const int4 W = __ldg(q + tb * 32 + lid);
      const uint32_t sp = __ldg(sc + tb * 8 + grp);
      const float2 ds = __half22float2(*(const half2*)&sp);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int c[4];
        qm_mma_k32_s8(c, (uint32_t)W.x, (uint32_t)W.y, (uint32_t)W.z, (uint32_t)W.w, b.x, b.y);
        acc[n][0] += xv.x * ds.x * (float)c[0];
        acc[n][1] += xv.y * ds.x * (float)c[1];
        acc[n][2] += xv.x * ds.y * (float)c[2];
        acc[n][3] += xv.y * ds.y * (float)c[3];
      }
    }
  } else if constexpr (FMT == QM_MXFP4) {
    const uint2* q = (const uint2*)p0;
    const uint16_t* sc = (const uint16_t*)p1;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint2 W = __ldg(q + tb * 32 + lid);
      const uint16_t ep = __ldg(sc + tb * 8 + grp);
      const float d0 = qm_e8m0_half((uint8_t)(ep & 255u));
      const float d1 = qm_e8m0_half((uint8_t)(ep >> 8));
      const int2 av = qm_tab16_mxfp4(W.x), bv = qm_tab16_mxfp4(W.y);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int c[4];
        qm_mma_k32_s8(c, (uint32_t)av.x, (uint32_t)bv.x, (uint32_t)av.y, (uint32_t)bv.y, b.x, b.y);
        acc[n][0] += xv.x * d0 * (float)c[0];
        acc[n][1] += xv.y * d0 * (float)c[1];
        acc[n][2] += xv.x * d1 * (float)c[2];
        acc[n][3] += xv.y * d1 * (float)c[3];
      }
    }
  } else if constexpr (FMT == QM_Q6_K) {
    const uint4* ql = (const uint4*)p0;
    const uint2* qh = (const uint2*)p1;
    const uint4* scp = (const uint4*)p2;
    const uint32_t* dp = (const uint32_t*)p3;
    const uint32_t* xB32 = (const uint32_t*)xB;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 s0 = __ldg(scp + base * 16 + grp);
      const uint4 s1 = __ldg(scp + base * 16 + grp + 8);
      const uint32_t dv = __ldg(dp + base * 8 + grp);
      const float2 dd = __half22float2(*(const half2*)&dv);
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const uint4 W = __ldg(ql + (base * 4 + q4) * 32 + lid);
        const uint2 H = __ldg(qh + (base * 4 + q4) * 32 + lid);
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int st = q4 * 4 + u;
          const uint32_t a0 = qm_unpack6(u, W.x, W.y, H.x);
          const uint32_t a1 = qm_unpack6(u, W.z, W.w, H.y);
          const float d0 = dd.x * (float)(int8_t)qm_sel_byte(s0, st);
          const float d1 = dd.y * (float)(int8_t)qm_sel_byte(s1, st);
          const int g = sb * 8 + (st >> 1);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint32_t b = xB32[(((size_t)n * ng + g) * 32 + lid) * 2 + (st & 1)];
            const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
            int c[4];
            qm_mma_k16_s8(c, a0, a1, b);
            acc[n][0] += xv.x * d0 * (float)c[0];
            acc[n][1] += xv.y * d0 * (float)c[1];
            acc[n][2] += xv.x * d1 * (float)c[2];
            acc[n][3] += xv.y * d1 * (float)c[3];
          }
        }
      }
    }
  } else if constexpr (FMT == QM_IQ3_XXS) {
    const uint32_t* q = (const uint32_t*)p0;
    const uint16_t* sg = (const uint16_t*)p1;
    const uint8_t* sc = (const uint8_t*)p2;
    const uint32_t* dp = (const uint32_t*)p3;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint32_t W = __ldg(q + tb * 32 + lid);
      const uint16_t S = __ldg(sg + tb * 32 + lid);
      const uint8_t sp = __ldg(sc + tb * 8 + grp);
      const uint32_t dv = __ldg(dp + ((size_t)tile * nsb + (g >> 3)) * 8 + grp);
      const float2 dd = __half22float2(*(const half2*)&dv);
      const float d0 = dd.x * (0.5f + (float)(sp & 15u)) * 0.5f;
      const float d1 = dd.y * (0.5f + (float)(sp >> 4))  * 0.5f;
      const uint32_t a0 = qm_apply_sign4(__ldg(&D_IQ3XXS_GRID[W & 255u]),         S & 15u);
      const uint32_t a2 = qm_apply_sign4(__ldg(&D_IQ3XXS_GRID[(W >> 8) & 255u]),  (S >> 4) & 15u);
      const uint32_t a1 = qm_apply_sign4(__ldg(&D_IQ3XXS_GRID[(W >> 16) & 255u]), (S >> 8) & 15u);
      const uint32_t a3 = qm_apply_sign4(__ldg(&D_IQ3XXS_GRID[W >> 24]),          (S >> 12) & 15u);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int c[4];
        qm_mma_k32_s8(c, a0, a1, a2, a3, b.x, b.y);
        acc[n][0] += xv.x * d0 * (float)c[0];
        acc[n][1] += xv.y * d0 * (float)c[1];
        acc[n][2] += xv.x * d1 * (float)c[2];
        acc[n][3] += xv.y * d1 * (float)c[3];
      }
    }
  } else if constexpr (FMT == QM_IQ3_S) {
    const uint32_t* q = (const uint32_t*)p0;
    const uint32_t* sh = (const uint32_t*)p1;
    const uint8_t* sc = (const uint8_t*)p2;
    const uint32_t* dp = (const uint32_t*)p3;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint32_t W = __ldg(q + tb * 32 + lid);
      const uint32_t S = __ldg(sh + tb * 32 + lid);
      const uint8_t sp = __ldg(sc + tb * 8 + grp);
      const uint32_t dv = __ldg(dp + ((size_t)tile * nsb + (g >> 3)) * 8 + grp);
      const float2 dd = __half22float2(*(const half2*)&dv);
      const float d0 = dd.x * (1.0f + 2.0f * (float)(sp & 15u));
      const float d1 = dd.y * (1.0f + 2.0f * (float)(sp >> 4));
      const uint32_t a0 = qm_apply_sign4(__ldg(&D_IQ3S_GRID[(W & 255u)         | (((S >> 16) & 1u) << 8)]), S & 15u);
      const uint32_t a2 = qm_apply_sign4(__ldg(&D_IQ3S_GRID[((W >> 8) & 255u)  | (((S >> 17) & 1u) << 8)]), (S >> 4) & 15u);
      const uint32_t a1 = qm_apply_sign4(__ldg(&D_IQ3S_GRID[((W >> 16) & 255u) | (((S >> 18) & 1u) << 8)]), (S >> 8) & 15u);
      const uint32_t a3 = qm_apply_sign4(__ldg(&D_IQ3S_GRID[(W >> 24)          | (((S >> 19) & 1u) << 8)]), (S >> 12) & 15u);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int c[4];
        qm_mma_k32_s8(c, a0, a1, a2, a3, b.x, b.y);
        acc[n][0] += xv.x * d0 * (float)c[0];
        acc[n][1] += xv.y * d0 * (float)c[1];
        acc[n][2] += xv.x * d1 * (float)c[2];
        acc[n][3] += xv.y * d1 * (float)c[3];
      }
    }
  } else if constexpr (FMT == QM_IQ2_XXS) {
    const uint4* qs = (const uint4*)p0;
    const uint8_t* sc = (const uint8_t*)p2;
    const uint32_t* dp = (const uint32_t*)p3;
    const int l_lo = t4 >> 1, l_hi = 2 + (t4 >> 1), hi32 = t4 & 1;
    const int ssh_lo = 8 * l_lo + 4 * hi32, ssh_hi = 8 * l_hi + 4 * hi32;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint4 W = __ldg(qs + tb * 8 + grp);
      const uint8_t sp = __ldg(sc + tb * 8 + grp);
      const uint32_t dv = __ldg(dp + ((size_t)tile * nsb + (g >> 3)) * 8 + grp);
      const float2 dd = __half22float2(*(const half2*)&dv);
      const float d0 = dd.x * (0.5f + (float)(sp & 15u)) * 0.25f;
      const float d1 = dd.y * (0.5f + (float)(sp >> 4))  * 0.25f;
      const uint32_t* g32 = (const uint32_t*)D_IQ2XXS_GRID;
      const uint32_t a0 = qm_apply_sign4(__ldg(g32 + (((W.x >> (8 * l_lo)) & 255u) << 1) + hi32), (W.z >> ssh_lo) & 15u);
      const uint32_t a2 = qm_apply_sign4(__ldg(g32 + (((W.x >> (8 * l_hi)) & 255u) << 1) + hi32), (W.z >> ssh_hi) & 15u);
      const uint32_t a1 = qm_apply_sign4(__ldg(g32 + (((W.y >> (8 * l_lo)) & 255u) << 1) + hi32), (W.w >> ssh_lo) & 15u);
      const uint32_t a3 = qm_apply_sign4(__ldg(g32 + (((W.y >> (8 * l_hi)) & 255u) << 1) + hi32), (W.w >> ssh_hi) & 15u);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int c[4];
        qm_mma_k32_s8(c, a0, a1, a2, a3, b.x, b.y);
        acc[n][0] += xv.x * d0 * (float)c[0];
        acc[n][1] += xv.y * d0 * (float)c[1];
        acc[n][2] += xv.x * d1 * (float)c[2];
        acc[n][3] += xv.y * d1 * (float)c[3];
      }
    }
  } else if constexpr (FMT == QM_IQ2_XS) {
    const uint4* qs = (const uint4*)p0;
    const uint8_t* qh = (const uint8_t*)p1;
    const uint16_t* sc = (const uint16_t*)p2;
    const uint32_t* dp = (const uint32_t*)p3;
    const int l_lo = t4 >> 1, l_hi = 2 + (t4 >> 1), hi32 = t4 & 1;
    const int ssh_lo = 8 * l_lo + 4 * hi32, ssh_hi = 8 * l_hi + 4 * hi32;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint4 W = __ldg(qs + tb * 8 + grp);
      const uint8_t H = __ldg(qh + tb * 8 + grp);
      const uint16_t sp = __ldg(sc + tb * 8 + grp);
      const uint32_t dv = __ldg(dp + ((size_t)tile * nsb + (g >> 3)) * 8 + grp);
      const float2 dd = __half22float2(*(const half2*)&dv);
      const float d0 = dd.x * 0.125f, d1 = dd.y * 0.125f;
      const int s0_lo = 1 + 2 * (int)(sp & 15u),        s0_hi = 1 + 2 * (int)((sp >> 4) & 15u);
      const int s1_lo = 1 + 2 * (int)((sp >> 8) & 15u), s1_hi = 1 + 2 * (int)(sp >> 12);
      const uint32_t i_lo0 = ((W.x >> (8 * l_lo)) & 255u) | (((H >> l_lo) & 1u) << 8);
      const uint32_t i_hi0 = ((W.x >> (8 * l_hi)) & 255u) | (((H >> l_hi) & 1u) << 8);
      const uint32_t i_lo1 = ((W.y >> (8 * l_lo)) & 255u) | (((H >> (4 + l_lo)) & 1u) << 8);
      const uint32_t i_hi1 = ((W.y >> (8 * l_hi)) & 255u) | (((H >> (4 + l_hi)) & 1u) << 8);
      const uint32_t* g32 = (const uint32_t*)D_IQ2XS_GRID;
      const uint32_t a0_lo = qm_apply_sign4(__ldg(g32 + (i_lo0 << 1) + hi32), (W.z >> ssh_lo) & 15u);
      const uint32_t a1_lo = qm_apply_sign4(__ldg(g32 + (i_lo1 << 1) + hi32), (W.w >> ssh_lo) & 15u);
      const uint32_t a0_hi = qm_apply_sign4(__ldg(g32 + (i_hi0 << 1) + hi32), (W.z >> ssh_hi) & 15u);
      const uint32_t a1_hi = qm_apply_sign4(__ldg(g32 + (i_hi1 << 1) + hi32), (W.w >> ssh_hi) & 15u);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int c0[4], c1[4];
        qm_mma_k16_s8(c0, a0_lo, a1_lo, b.x);
        qm_mma_k16_s8(c1, a0_hi, a1_hi, b.y);
        acc[n][0] += xv.x * d0 * (float)(c0[0] * s0_lo + c1[0] * s0_hi);
        acc[n][1] += xv.y * d0 * (float)(c0[1] * s0_lo + c1[1] * s0_hi);
        acc[n][2] += xv.x * d1 * (float)(c0[2] * s1_lo + c1[2] * s1_hi);
        acc[n][3] += xv.y * d1 * (float)(c0[3] * s1_lo + c1[3] * s1_hi);
      }
    }
  } else if constexpr (FMT == QM_IQ2_S) {
    const uint4* qs = (const uint4*)p0;
    const uint16_t* qh = (const uint16_t*)p1;
    const uint16_t* sc = (const uint16_t*)p2;
    const uint32_t* dp = (const uint32_t*)p3;
    const int l_lo = t4 >> 1, l_hi = 2 + (t4 >> 1), hi32 = t4 & 1;
    const int ssh_lo = 8 * l_lo + 4 * hi32, ssh_hi = 8 * l_hi + 4 * hi32;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint4 W = __ldg(qs + tb * 8 + grp);
      const uint16_t H = __ldg(qh + tb * 8 + grp);
      const uint16_t sp = __ldg(sc + tb * 8 + grp);
      const uint32_t dv = __ldg(dp + ((size_t)tile * nsb + (g >> 3)) * 8 + grp);
      const float2 dd = __half22float2(*(const half2*)&dv);
      const float d0 = dd.x * 0.125f, d1 = dd.y * 0.125f;
      const int s0_lo = 1 + 2 * (int)(sp & 15u),        s0_hi = 1 + 2 * (int)((sp >> 4) & 15u);
      const int s1_lo = 1 + 2 * (int)((sp >> 8) & 15u), s1_hi = 1 + 2 * (int)(sp >> 12);
      const uint32_t h0 = H & 255u, h1 = H >> 8;
      const uint32_t i_lo0 = ((W.x >> (8 * l_lo)) & 255u) | (((h0 >> (2 * l_lo)) & 3u) << 8);
      const uint32_t i_hi0 = ((W.x >> (8 * l_hi)) & 255u) | (((h0 >> (2 * l_hi)) & 3u) << 8);
      const uint32_t i_lo1 = ((W.y >> (8 * l_lo)) & 255u) | (((h1 >> (2 * l_lo)) & 3u) << 8);
      const uint32_t i_hi1 = ((W.y >> (8 * l_hi)) & 255u) | (((h1 >> (2 * l_hi)) & 3u) << 8);
      const uint32_t* g32 = (const uint32_t*)D_IQ2S_GRID;
      const uint32_t a0_lo = qm_apply_sign4(__ldg(g32 + (i_lo0 << 1) + hi32), (W.z >> ssh_lo) & 15u);
      const uint32_t a1_lo = qm_apply_sign4(__ldg(g32 + (i_lo1 << 1) + hi32), (W.w >> ssh_lo) & 15u);
      const uint32_t a0_hi = qm_apply_sign4(__ldg(g32 + (i_hi0 << 1) + hi32), (W.z >> ssh_hi) & 15u);
      const uint32_t a1_hi = qm_apply_sign4(__ldg(g32 + (i_hi1 << 1) + hi32), (W.w >> ssh_hi) & 15u);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int c0[4], c1[4];
        qm_mma_k16_s8(c0, a0_lo, a1_lo, b.x);
        qm_mma_k16_s8(c1, a0_hi, a1_hi, b.y);
        acc[n][0] += xv.x * d0 * (float)(c0[0] * s0_lo + c1[0] * s0_hi);
        acc[n][1] += xv.y * d0 * (float)(c0[1] * s0_lo + c1[1] * s0_hi);
        acc[n][2] += xv.x * d1 * (float)(c0[2] * s1_lo + c1[2] * s1_hi);
        acc[n][3] += xv.y * d1 * (float)(c0[3] * s1_lo + c1[3] * s1_hi);
      }
    }
  } else if constexpr (FMT == QM_Q2_K) {
    const uint32_t* q = (const uint32_t*)p0;
    const uint32_t* sc = (const uint32_t*)p2;
    const uint2* dmp = (const uint2*)p3;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint32_t W = __ldg(q + tb * 32 + lid);
      const uint32_t sp = __ldg(sc + tb * 8 + grp);
      const uint2 dmv = __ldg(dmp + ((size_t)tile * nsb + (g >> 3)) * 8 + grp);
      const float2 dm0 = __half22float2(*(const half2*)&dmv.x);
      const float2 dm1 = __half22float2(*(const half2*)&dmv.y);
      const int s0_lo = (int)(sp & 15u),          m0_lo = (int)((sp >> 4) & 15u);
      const int s0_hi = (int)((sp >> 8) & 15u),   m0_hi = (int)((sp >> 12) & 15u);
      const int s1_lo = (int)((sp >> 16) & 15u),  m1_lo = (int)((sp >> 20) & 15u);
      const int s1_hi = (int)((sp >> 24) & 15u),  m1_hi = (int)(sp >> 28);
      const uint32_t a0_lo = qm_unpack2_4(W & 255u);
      const uint32_t a0_hi = qm_unpack2_4((W >> 8) & 255u);
      const uint32_t a1_lo = qm_unpack2_4((W >> 16) & 255u);
      const uint32_t a1_hi = qm_unpack2_4(W >> 24);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int slo_a, slo_b, shi_a, shi_b;
        qm_bsum16(b.x, b.y, t4, slo_a, slo_b, shi_a, shi_b);
        int c0[4], c1[4];
        qm_mma_k16_s8(c0, a0_lo, a1_lo, b.x);
        qm_mma_k16_s8(c1, a0_hi, a1_hi, b.y);
        acc[n][0] += xv.x * (dm0.x * (float)(c0[0] * s0_lo + c1[0] * s0_hi) - dm0.y * (float)(slo_a * m0_lo + shi_a * m0_hi));
        acc[n][1] += xv.y * (dm0.x * (float)(c0[1] * s0_lo + c1[1] * s0_hi) - dm0.y * (float)(slo_b * m0_lo + shi_b * m0_hi));
        acc[n][2] += xv.x * (dm1.x * (float)(c0[2] * s1_lo + c1[2] * s1_hi) - dm1.y * (float)(slo_a * m1_lo + shi_a * m1_hi));
        acc[n][3] += xv.y * (dm1.x * (float)(c0[3] * s1_lo + c1[3] * s1_hi) - dm1.y * (float)(slo_b * m1_lo + shi_b * m1_hi));
      }
    }
  } else if constexpr (FMT == QM_Q3_K) {
    const uint2* q = (const uint2*)p0;
    const uint32_t* sc = (const uint32_t*)p2;
    const uint32_t* dp = (const uint32_t*)p3;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint2 W = __ldg(q + tb * 32 + lid);
      const uint32_t sp = __ldg(sc + tb * 8 + grp);
      const uint32_t dv = __ldg(dp + ((size_t)tile * nsb + (g >> 3)) * 8 + grp);
      const float2 dd = __half22float2(*(const half2*)&dv);
      const int s0_lo = (int)(int8_t)(sp & 255u),        s0_hi = (int)(int8_t)((sp >> 8) & 255u);
      const int s1_lo = (int)(int8_t)((sp >> 16) & 255u), s1_hi = (int)(int8_t)(sp >> 24);
      const uint32_t a0_lo = qm_unpack4_bias(W.x & 0xFFFFu, 0x04040404u);
      const uint32_t a0_hi = qm_unpack4_bias(W.x >> 16,     0x04040404u);
      const uint32_t a1_lo = qm_unpack4_bias(W.y & 0xFFFFu, 0x04040404u);
      const uint32_t a1_hi = qm_unpack4_bias(W.y >> 16,     0x04040404u);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int c0[4], c1[4];
        qm_mma_k16_s8(c0, a0_lo, a1_lo, b.x);
        qm_mma_k16_s8(c1, a0_hi, a1_hi, b.y);
        acc[n][0] += xv.x * dd.x * (float)(c0[0] * s0_lo + c1[0] * s0_hi);
        acc[n][1] += xv.y * dd.x * (float)(c0[1] * s0_lo + c1[1] * s0_hi);
        acc[n][2] += xv.x * dd.y * (float)(c0[2] * s1_lo + c1[2] * s1_hi);
        acc[n][3] += xv.y * dd.y * (float)(c0[3] * s1_lo + c1[3] * s1_hi);
      }
    }
  } else if constexpr (FMT == QM_Q4_K) {
    const uint2* q = (const uint2*)p0;
    const uint32_t* sc = (const uint32_t*)p2;
    const uint2* dmp = (const uint2*)p3;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint2 W = __ldg(q + tb * 32 + lid);
      const uint32_t sp = __ldg(sc + tb * 8 + grp);
      const uint2 dmv = __ldg(dmp + ((size_t)tile * nsb + (g >> 3)) * 8 + grp);
      const float2 dm0 = __half22float2(*(const half2*)&dmv.x);
      const float2 dm1 = __half22float2(*(const half2*)&dmv.y);
      const float d0 = dm0.x * (float)(sp & 255u),        m0 = dm0.y * (float)((sp >> 8) & 255u);
      const float d1 = dm1.x * (float)((sp >> 16) & 255u), m1 = dm1.y * (float)(sp >> 24);
      const uint32_t a0 = qm_unpack4_u(W.x & 0xFFFFu);
      const uint32_t a2 = qm_unpack4_u(W.x >> 16);
      const uint32_t a1 = qm_unpack4_u(W.y & 0xFFFFu);
      const uint32_t a3 = qm_unpack4_u(W.y >> 16);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int sa, sb;
        qm_bsum32(b.x, b.y, t4, sa, sb);
        int c[4];
        qm_mma_k32_s8(c, a0, a1, a2, a3, b.x, b.y);
        acc[n][0] += xv.x * (d0 * (float)c[0] - m0 * (float)sa);
        acc[n][1] += xv.y * (d0 * (float)c[1] - m0 * (float)sb);
        acc[n][2] += xv.x * (d1 * (float)c[2] - m1 * (float)sa);
        acc[n][3] += xv.y * (d1 * (float)c[3] - m1 * (float)sb);
      }
    }
  } else if constexpr (FMT == QM_Q5_K) {
    const uint2* q = (const uint2*)p0;
    const uint16_t* qh = (const uint16_t*)p1;
    const uint32_t* sc = (const uint32_t*)p2;
    const uint2* dmp = (const uint2*)p3;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint2 W = __ldg(q + tb * 32 + lid);
      const uint32_t H = __ldg(qh + tb * 32 + lid);
      const uint32_t sp = __ldg(sc + tb * 8 + grp);
      const uint2 dmv = __ldg(dmp + ((size_t)tile * nsb + (g >> 3)) * 8 + grp);
      const float2 dm0 = __half22float2(*(const half2*)&dmv.x);
      const float2 dm1 = __half22float2(*(const half2*)&dmv.y);
      const float d0 = dm0.x * (float)(sp & 255u),        m0 = dm0.y * (float)((sp >> 8) & 255u);
      const float d1 = dm1.x * (float)((sp >> 16) & 255u), m1 = dm1.y * (float)(sp >> 24);
      const uint32_t a0 = qm_unpack4_u(W.x & 0xFFFFu) | qm_expand_h4(H & 15u);
      const uint32_t a2 = qm_unpack4_u(W.x >> 16)     | qm_expand_h4((H >> 4) & 15u);
      const uint32_t a1 = qm_unpack4_u(W.y & 0xFFFFu) | qm_expand_h4((H >> 8) & 15u);
      const uint32_t a3 = qm_unpack4_u(W.y >> 16)     | qm_expand_h4(H >> 12);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int sa, sb;
        qm_bsum32(b.x, b.y, t4, sa, sb);
        int c[4];
        qm_mma_k32_s8(c, a0, a1, a2, a3, b.x, b.y);
        acc[n][0] += xv.x * (d0 * (float)c[0] - m0 * (float)sa);
        acc[n][1] += xv.y * (d0 * (float)c[1] - m0 * (float)sb);
        acc[n][2] += xv.x * (d1 * (float)c[2] - m1 * (float)sa);
        acc[n][3] += xv.y * (d1 * (float)c[3] - m1 * (float)sb);
      }
    }
  } else if constexpr (FMT == QM_IQ1_S) {
    const uint4* qs = (const uint4*)p0;
    const uint32_t* dp = (const uint32_t*)p3;
    const int l_lo = t4 >> 1, l_hi = 2 + (t4 >> 1), hi32 = t4 & 1;
    const uint32_t* g32 = (const uint32_t*)D_IQ1S_GRID;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint4 W = __ldg(qs + tb * 8 + grp);
      const uint32_t dv = __ldg(dp + ((size_t)tile * nsb + (g >> 3)) * 8 + grp);
      const float2 dd = __half22float2(*(const half2*)&dv);
      const uint32_t h0 = W.z & 0xFFFFu, h1 = W.z >> 16;
      const float d0 = dd.x * (0.125f * (float)(2 * ((h0 >> 12) & 7u) + 1));
      const float d1 = dd.y * (0.125f * (float)(2 * ((h1 >> 12) & 7u) + 1));
      const uint32_t db0 = (h0 >> 15) << 11, db1 = (h1 >> 15) << 11;
      const uint32_t i_lo0 = ((W.x >> (8 * l_lo)) & 255u) | (((h0 >> (3 * l_lo)) & 7u) << 8) | db0;
      const uint32_t i_hi0 = ((W.x >> (8 * l_hi)) & 255u) | (((h0 >> (3 * l_hi)) & 7u) << 8) | db0;
      const uint32_t i_lo1 = ((W.y >> (8 * l_lo)) & 255u) | (((h1 >> (3 * l_lo)) & 7u) << 8) | db1;
      const uint32_t i_hi1 = ((W.y >> (8 * l_hi)) & 255u) | (((h1 >> (3 * l_hi)) & 7u) << 8) | db1;
      const uint32_t a0 = __ldg(g32 + (i_lo0 << 1) + hi32);
      const uint32_t a2 = __ldg(g32 + (i_hi0 << 1) + hi32);
      const uint32_t a1 = __ldg(g32 + (i_lo1 << 1) + hi32);
      const uint32_t a3 = __ldg(g32 + (i_hi1 << 1) + hi32);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int c[4];
        qm_mma_k32_s8(c, a0, a1, a2, a3, b.x, b.y);
        acc[n][0] += xv.x * d0 * (float)c[0];
        acc[n][1] += xv.y * d0 * (float)c[1];
        acc[n][2] += xv.x * d1 * (float)c[2];
        acc[n][3] += xv.y * d1 * (float)c[3];
      }
    }
  } else if constexpr (FMT == QM_IQ1_M) {
    const uint4* qs = (const uint4*)p0;
    const uint32_t* dp = (const uint32_t*)p3;
    const int l_lo = t4 >> 1, l_hi = 2 + (t4 >> 1), hi32 = t4 & 1;
    const uint32_t* g32 = (const uint32_t*)D_IQ1S_GRID;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint4 W = __ldg(qs + tb * 8 + grp);
      const uint32_t dv = __ldg(dp + ((size_t)tile * nsb + (g >> 3)) * 8 + grp);
      const float2 dd = __half22float2(*(const half2*)&dv);
      const float d0 = dd.x * 0.125f, d1 = dd.y * 0.125f;
      const uint32_t h0 = W.z & 0xFFFFu, h1 = W.z >> 16, sp = W.w;
      const int s0_lo = 1 + 2 * (int)(sp & 7u),         s0_hi = 1 + 2 * (int)((sp >> 4) & 7u);
      const int s1_lo = 1 + 2 * (int)((sp >> 8) & 7u),  s1_hi = 1 + 2 * (int)((sp >> 12) & 7u);
      const uint32_t i_lo0 = ((W.x >> (8 * l_lo)) & 255u) | (((h0 >> (4 * l_lo)) & 15u) << 8);
      const uint32_t i_hi0 = ((W.x >> (8 * l_hi)) & 255u) | (((h0 >> (4 * l_hi)) & 15u) << 8);
      const uint32_t i_lo1 = ((W.y >> (8 * l_lo)) & 255u) | (((h1 >> (4 * l_lo)) & 15u) << 8);
      const uint32_t i_hi1 = ((W.y >> (8 * l_hi)) & 255u) | (((h1 >> (4 * l_hi)) & 15u) << 8);
      const uint32_t a0_lo = __ldg(g32 + (i_lo0 << 1) + hi32);
      const uint32_t a1_lo = __ldg(g32 + (i_lo1 << 1) + hi32);
      const uint32_t a0_hi = __ldg(g32 + (i_hi0 << 1) + hi32);
      const uint32_t a1_hi = __ldg(g32 + (i_hi1 << 1) + hi32);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int c0[4], c1[4];
        qm_mma_k16_s8(c0, a0_lo, a1_lo, b.x);
        qm_mma_k16_s8(c1, a0_hi, a1_hi, b.y);
        acc[n][0] += xv.x * d0 * (float)(c0[0] * s0_lo + c1[0] * s0_hi);
        acc[n][1] += xv.y * d0 * (float)(c0[1] * s0_lo + c1[1] * s0_hi);
        acc[n][2] += xv.x * d1 * (float)(c0[2] * s1_lo + c1[2] * s1_hi);
        acc[n][3] += xv.y * d1 * (float)(c0[3] * s1_lo + c1[3] * s1_hi);
      }
    }
  } else if constexpr (FMT == QM_Q1_0) {
    const uint16_t* q = (const uint16_t*)p0;
    const uint32_t* dp = (const uint32_t*)p3;
    const int nsb128 = ng >> 2;
    for (int g = warp; g < ng; g += NW) {
      const size_t tb = (size_t)tile * ng + g;
      const uint32_t W = __ldg(q + tb * 32 + lid);
      const uint32_t dv = __ldg(dp + ((size_t)tile * nsb128 + (g >> 2)) * 8 + grp);
      const float2 dd = __half22float2(*(const half2*)&dv);
      const uint32_t a0 = qm_unpack1_pm1(W & 15u);
      const uint32_t a2 = qm_unpack1_pm1((W >> 4) & 15u);
      const uint32_t a1 = qm_unpack1_pm1((W >> 8) & 15u);
      const uint32_t a3 = qm_unpack1_pm1(W >> 12);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = xB[((size_t)n * ng + g) * 32 + lid];
        const float2 xv = xsc[((size_t)n * ng + g) * 4 + t4];
        int c[4];
        qm_mma_k32_s8(c, a0, a1, a2, a3, b.x, b.y);
        acc[n][0] += xv.x * dd.x * (float)c[0];
        acc[n][1] += xv.y * dd.x * (float)c[1];
        acc[n][2] += xv.x * dd.y * (float)c[2];
        acc[n][3] += xv.y * dd.y * (float)c[3];
      }
    }
  }
}

// ================================================================== Dense GEMM Kernel (row-invariant across R)
template <int FMT, int NT, int NW>
__global__ void __launch_bounds__(NW * 32) qm_dense_k(
    const void* p0, const void* p1, const void* p2, const void* p3,
    const uint2* __restrict__ xB, const float2* __restrict__ xsc,
    float* __restrict__ out, int K, int R, int ldo, int add_mode) {
  const int tile = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const int grp = lid >> 2, t4 = lid & 3;
  const int ng = K >> 5;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

  qm_tile_accum<FMT, NT, NW>(p0, p1, p2, p3, xB, xsc, tile, ng, warp, lid, grp, t4, acc);

  __shared__ float red[NW][NT * 4][32];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) red[warp][n * 4 + e][lid] = acc[n][e];
  __syncthreads();
  for (int idx = threadIdx.x; idx < NT * 4 * 32; idx += NW * 32) {
    const int e = idx >> 5, l = idx & 31;
    float v = 0.0f;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) v += red[w2][e][l];
    const int n = e >> 2, ei = e & 3, lg = l >> 2, lt = l & 3;
    const int row = tile * 16 + lg + (ei >> 1) * 8;
    const int col = n * 8 + lt * 2 + (ei & 1);
    if (col < R) {
      float* o = out + (size_t)col * ldo + row;
      if (add_mode) *o += v; else *o = v;
    }
  }
}

// BF16 exact row-invariant dense GEMM (for 27 tiny compressor/indexer tensors)
template <int NW>
__global__ void __launch_bounds__(NW * 32) qm_bf16_dense_k(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, int N, int K, int R, int ldo, int add_mode) {
  const int row = blockIdx.x;
  const int r   = blockIdx.y;
  if (row >= N || r >= R) return;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const __nv_bfloat16* wr = w + (size_t)row * K;
  const float* xr = x + (size_t)r * K;
  float sum = 0.0f;
  for (int k = threadIdx.x; k < K; k += NW * 32) {
    sum += __bfloat162float(__ldg(wr + k)) * xr[k];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  __shared__ float ws[NW];
  if (lid == 0) ws[warp] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float v = 0.0f;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) v += ws[w2];
    float* o = out + (size_t)r * ldo + row;
    if (add_mode) *o += v; else *o = v;
  }
}

// ================================================================== MoE Dynamic-Expert GEMM Kernels
// Strictly row-invariant: each (row r, expert slot k) is computed with identical single-token NT=1 warp reduction!
// Note: grid.x = N/16, grid.y = R * TOPK (each block handles 16 output rows for 1 (r, k) pair!)
// For small R (1..6), R*TOPK = 6..36 and N/16 = 18..40 -> 108..1440 blocks = full H100 saturation (132 SMs)!
template <int FMT, int NW>
__global__ void __launch_bounds__(NW * 32) qm_moe_single_k(
    QMat wm, const uint2* __restrict__ xB_all, const float2* __restrict__ xsc_all,
    const int* __restrict__ exp_ids, const float* __restrict__ exp_w,
    float* __restrict__ out, int R, int topk, int x_per_exp, int ldo, int weighted_reduce) {
  const int tile = blockIdx.x;
  const int rk   = blockIdx.y;
  const int r    = rk / topk;
    const int eid  = exp_ids[rk];
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const int grp  = lid >> 2, t4 = lid & 3;
  const int ng   = wm.K >> 5;

  const void* p0 = wm.p[0] ? (const uint8_t*)wm.p[0] + (size_t)eid * wm.stride[0] : nullptr;
  const void* p1 = wm.p[1] ? (const uint8_t*)wm.p[1] + (size_t)eid * wm.stride[1] : nullptr;
  const void* p2 = wm.p[2] ? (const uint8_t*)wm.p[2] + (size_t)eid * wm.stride[2] : nullptr;
  const void* p3 = wm.p[3] ? (const uint8_t*)wm.p[3] + (size_t)eid * wm.stride[3] : nullptr;

  // x_per_exp == 0: shared input x[r] (for gate/up), packed in xB as row r in ntile (r>>3), col (r&7)
  // x_per_exp == 1: per-(r,k) input x[rk] (for down), packed as row 0 of slot rk (stride = ng*32 uint2 / ng*4 float2)
  const int nt_idx = x_per_exp ? rk : (r >> 3);
  const int col_in = x_per_exp ? 0  : (r & 7);
  const uint2*  xB  = xB_all  + (size_t)nt_idx * ng * 32;
  const float2* xsc = xsc_all + (size_t)nt_idx * ng * 4;

  float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
  qm_tile_accum<FMT, 1, NW>(p0, p1, p2, p3, xB, xsc, tile, ng, warp, lid, grp, t4, acc);

  __shared__ float red[NW][4][32];
#pragma unroll
  for (int e = 0; e < 4; e++) red[warp][e][lid] = acc[0][e];
  __syncthreads();
  // Only lanes matching col_in need to write (16 outputs total: row0=0..7, row1=8..15)
  if (threadIdx.x < 16) {
    const int lg = threadIdx.x & 7, rs = threadIdx.x >> 3;
    const int lt = col_in >> 1, ei = (rs << 1) | (col_in & 1);
    const int l  = (lg << 2) | lt;
    float v = 0.0f;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) v += red[w2][ei][l];
    const int row = tile * 16 + threadIdx.x;
    if (weighted_reduce) {
      // Write to per-(r,k) scratch [rk * ldo + row], scaled by exp_w[rk], then deterministic sum over k=0..topk-1!
      out[(size_t)rk * ldo + row] = v * exp_w[rk];
    } else {
      out[(size_t)rk * ldo + row] = v;
    }
  }
}

// ================================================================== Host Dispatch Helpers
template <int FMT>
static inline void qm_launch_dense_fmt(const QMat& m, const int8_t* xB, const float* xsc,
                                       float* out, int R, int ldo, int add_mode, cudaStream_t st) {
  const dim3 grid(m.N / 16);
  const uint2*  xb2 = (const uint2*)xB;
  const float2* xs2 = (const float2*)xsc;
  if (R <= 8) {
    qm_dense_k<FMT, 1, 8><<<grid, 256, 0, st>>>(m.p[0], m.p[1], m.p[2], m.p[3], xb2, xs2, out, m.K, R, ldo, add_mode);
  } else if (R <= 16) {
    qm_dense_k<FMT, 2, 8><<<grid, 256, 0, st>>>(m.p[0], m.p[1], m.p[2], m.p[3], xb2, xs2, out, m.K, R, ldo, add_mode);
  } else if (R <= 32) {
    qm_dense_k<FMT, 4, 8><<<grid, 256, 0, st>>>(m.p[0], m.p[1], m.p[2], m.p[3], xb2, xs2, out, m.K, R, ldo, add_mode);
  } else {
    // Chunk >32 rows in blocks of 32 for strict invariance & low smem
    const int ng = m.K >> 5;
    for (int r0 = 0; r0 < R; r0 += 32) {
      const int rc = (R - r0) < 32 ? (R - r0) : 32;
      const int nt0 = r0 >> 3;
      qm_launch_dense_fmt<FMT>(m, xB + (size_t)nt0 * ng * 32 * 8, xsc + (size_t)nt0 * ng * 8,
                               out + (size_t)r0 * ldo, rc, ldo, add_mode, st);
    }
  }
}

static inline void launch_qmat_dense(const QMat& m, const int8_t* xB, const float* xsc, const float* x_f32,
                                     float* out, int R, int ldo, int add_mode, cudaStream_t st) {
  switch (m.fmt) {
    case QM_Q8_0:    qm_launch_dense_fmt<QM_Q8_0>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_MXFP4:   qm_launch_dense_fmt<QM_MXFP4>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_Q6_K:    qm_launch_dense_fmt<QM_Q6_K>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_IQ3_XXS: qm_launch_dense_fmt<QM_IQ3_XXS>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_IQ3_S:   qm_launch_dense_fmt<QM_IQ3_S>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_IQ2_XXS: qm_launch_dense_fmt<QM_IQ2_XXS>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_IQ2_XS:  qm_launch_dense_fmt<QM_IQ2_XS>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_IQ2_S:   qm_launch_dense_fmt<QM_IQ2_S>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_Q2_K:    qm_launch_dense_fmt<QM_Q2_K>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_Q3_K:    qm_launch_dense_fmt<QM_Q3_K>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_Q4_K:    qm_launch_dense_fmt<QM_Q4_K>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_Q5_K:    qm_launch_dense_fmt<QM_Q5_K>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_IQ1_S:   qm_launch_dense_fmt<QM_IQ1_S>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_IQ1_M:   qm_launch_dense_fmt<QM_IQ1_M>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_Q1_0:    qm_launch_dense_fmt<QM_Q1_0>(m, xB, xsc, out, R, ldo, add_mode, st); break;
    case QM_BF16:
      qm_bf16_dense_k<4><<<dim3(m.N, R), 128, 0, st>>>((const __nv_bfloat16*)m.p[0], x_f32, out, m.N, m.K, R, ldo, add_mode);
      break;
  }
}

static inline void launch_qmat_moe(const QMat& m, const int8_t* xB, const float* xsc,
                                   const int* exp_ids, const float* exp_w,
                                   float* out, int R, int topk, int x_per_exp, int ldo, int weighted, cudaStream_t st) {
  const dim3 grid(m.N / 16, R * topk);
  const uint2*  xb2 = (const uint2*)xB;
  const float2* xs2 = (const float2*)xsc;
  switch (m.fmt) {
    case QM_Q8_0:    qm_moe_single_k<QM_Q8_0,    4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_MXFP4:   qm_moe_single_k<QM_MXFP4,   4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_Q6_K:    qm_moe_single_k<QM_Q6_K,    4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_IQ3_XXS: qm_moe_single_k<QM_IQ3_XXS, 4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_IQ3_S:   qm_moe_single_k<QM_IQ3_S,   4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_IQ2_XXS: qm_moe_single_k<QM_IQ2_XXS, 4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_IQ2_XS:  qm_moe_single_k<QM_IQ2_XS,  4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_IQ2_S:   qm_moe_single_k<QM_IQ2_S,   4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_Q2_K:    qm_moe_single_k<QM_Q2_K,    4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_Q3_K:    qm_moe_single_k<QM_Q3_K,    4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_Q4_K:    qm_moe_single_k<QM_Q4_K,    4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_Q5_K:    qm_moe_single_k<QM_Q5_K,    4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_IQ1_S:   qm_moe_single_k<QM_IQ1_S,   4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_IQ1_M:   qm_moe_single_k<QM_IQ1_M,   4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    case QM_Q1_0:    qm_moe_single_k<QM_Q1_0,    4><<<grid, 128, 0, st>>>(m, xb2, xs2, exp_ids, exp_w, out, R, topk, x_per_exp, ldo, weighted); break;
    default: break;
  }
}

// ================================================================== Host Upload & Repack Helper
static inline int qm_ggml_to_fmt(int ggml_type) {
  switch (ggml_type) {
    case 8:  return QM_Q8_0;
    case 39: return QM_MXFP4;
    case 14: return QM_Q6_K;
    case 18: return QM_IQ3_XXS;
    case 21: return QM_IQ3_S;
    case 16: return QM_IQ2_XXS;
    case 17: return QM_IQ2_XS;
    case 22: return QM_IQ2_S;
    case 30: return QM_BF16;
    case 10: return QM_Q2_K;
    case 11: return QM_Q3_K;
    case 12: return QM_Q4_K;
    case 13: return QM_Q5_K;
    case 19: return QM_IQ1_S;
    case 29: return QM_IQ1_M;
    case 41: return QM_Q1_0;
    default: return -1;
  }
}

static inline void qm_ggml_geom(int ggml_type, int& bbytes, int& belems) {
  switch (ggml_type) {
    case 8:  bbytes = 34;  belems = 32;  break;
    case 39: bbytes = 17;  belems = 32;  break;
    case 14: bbytes = 210; belems = 256; break;
    case 18: bbytes = 98;  belems = 256; break;
    case 21: bbytes = 110; belems = 256; break;
    case 16: bbytes = 66;  belems = 256; break;
    case 17: bbytes = 74;  belems = 256; break;
    case 22: bbytes = 82;  belems = 256; break;
    case 30: bbytes = 2;   belems = 1;   break;
    case 10: bbytes = 84;  belems = 256; break;
    case 11: bbytes = 110; belems = 256; break;
    case 12: bbytes = 144; belems = 256; break;
    case 13: bbytes = 176; belems = 256; break;
    case 19: bbytes = 50;  belems = 256; break;
    case 29: bbytes = 56;  belems = 256; break;
    case 41: bbytes = 18;  belems = 128; break;
    default: bbytes = 0;   belems = 0;   break;
  }
}


// Fused Gate+Up MoE kernel: halves kernel launches & doubles SM occupancy at small R (strictly row-invariant!)
template <int FMT, int NW>
__global__ void __launch_bounds__(NW * 32) qm_moe_gu_k(
    QMat wg, QMat wu, const uint2* __restrict__ xB_all, const float2* __restrict__ xsc_all,
    const int* __restrict__ exp_ids, float* __restrict__ out_g, float* __restrict__ out_u,
    int R, int topk, int ldo) {
  const int ntiles = wg.N >> 4;
  const int is_up  = (blockIdx.x >= ntiles) ? 1 : 0;
  const int tile   = is_up ? (blockIdx.x - ntiles) : blockIdx.x;
  const QMat& wm   = is_up ? wu : wg;
  float* out       = is_up ? out_u : out_g;

  const int rk   = blockIdx.y;
  const int r    = rk / topk;
  const int eid  = exp_ids[rk];
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const int grp  = lid >> 2, t4 = lid & 3;
  const int ng   = wm.K >> 5;

  const void* p0 = wm.p[0] ? (const uint8_t*)wm.p[0] + (size_t)eid * wm.stride[0] : nullptr;
  const void* p1 = wm.p[1] ? (const uint8_t*)wm.p[1] + (size_t)eid * wm.stride[1] : nullptr;
  const void* p2 = wm.p[2] ? (const uint8_t*)wm.p[2] + (size_t)eid * wm.stride[2] : nullptr;
  const void* p3 = wm.p[3] ? (const uint8_t*)wm.p[3] + (size_t)eid * wm.stride[3] : nullptr;

  const int nt_idx = r >> 3;
  const int col_in = r & 7;
  const uint2*  xB  = xB_all  + (size_t)nt_idx * ng * 32;
  const float2* xsc = xsc_all + (size_t)nt_idx * ng * 4;

  float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
  qm_tile_accum<FMT, 1, NW>(p0, p1, p2, p3, xB, xsc, tile, ng, warp, lid, grp, t4, acc);

  __shared__ float red[NW][4][32];
#pragma unroll
  for (int e = 0; e < 4; e++) red[warp][e][lid] = acc[0][e];
  __syncthreads();
  if (threadIdx.x < 16) {
    const int lg = threadIdx.x & 7, rs = threadIdx.x >> 3;
    const int lt = col_in >> 1, ei = (rs << 1) | (col_in & 1);
    const int l  = (lg << 2) | lt;
    float v = 0.0f;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) v += red[w2][ei][l];
    out[(size_t)rk * ldo + tile * 16 + threadIdx.x] = v;
  }
}

static inline void launch_qmat_moe_gu(const QMat& wg, const QMat& wu,
                                      const int8_t* xB, const float* xsc,
                                      const int* exp_ids, float* out_g, float* out_u,
                                      int R, int topk, int ldo, cudaStream_t st) {
  if (wg.fmt != wu.fmt || wg.N != wu.N || wg.K != wu.K) {
    launch_qmat_moe(wg, xB, xsc, exp_ids, nullptr, out_g, R, topk, 0, ldo, 0, st);
    launch_qmat_moe(wu, xB, xsc, exp_ids, nullptr, out_u, R, topk, 0, ldo, 0, st);
    return;
  }
  const dim3 grid(2 * (wg.N / 16), R * topk);
  const uint2*  xb2 = (const uint2*)xB;
  const float2* xs2 = (const float2*)xsc;
  switch (wg.fmt) {
    case QM_Q8_0:    qm_moe_gu_k<QM_Q8_0,    4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_MXFP4:   qm_moe_gu_k<QM_MXFP4,   4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_Q6_K:    qm_moe_gu_k<QM_Q6_K,    4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_IQ3_XXS: qm_moe_gu_k<QM_IQ3_XXS, 4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_IQ3_S:   qm_moe_gu_k<QM_IQ3_S,   4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_IQ2_XXS: qm_moe_gu_k<QM_IQ2_XXS, 4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_IQ2_XS:  qm_moe_gu_k<QM_IQ2_XS,  4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_IQ2_S:   qm_moe_gu_k<QM_IQ2_S,   4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_Q2_K:    qm_moe_gu_k<QM_Q2_K,    4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_Q3_K:    qm_moe_gu_k<QM_Q3_K,    4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_Q4_K:    qm_moe_gu_k<QM_Q4_K,    4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_Q5_K:    qm_moe_gu_k<QM_Q5_K,    4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_IQ1_S:   qm_moe_gu_k<QM_IQ1_S,   4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_IQ1_M:   qm_moe_gu_k<QM_IQ1_M,   4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    case QM_Q1_0:    qm_moe_gu_k<QM_Q1_0,    4><<<grid, 128, 0, st>>>(wg, wu, xb2, xs2, exp_ids, out_g, out_u, R, topk, ldo); break;
    default: break;
  }
}

// Fused Dual-Output Dense GEMM (same quantized input xB/xsc -> two matrices ma, mb in 1 kernel launch!)
template <int FMT, int NT, int NW>
__global__ void __launch_bounds__(NW * 32) qm_dense_dual_k(
    QMat ma, QMat mb, const uint2* __restrict__ xB, const float2* __restrict__ xsc,
    float* __restrict__ oa, float* __restrict__ ob, int R, int ldoa, int ldob) {
  const int na = ma.N >> 4;
  const int is_b = (blockIdx.x >= na) ? 1 : 0;
  const int tile = is_b ? (blockIdx.x - na) : blockIdx.x;
  const QMat& wm = is_b ? mb : ma;
  float* out     = is_b ? ob : oa;
  const int ldo  = is_b ? ldob : ldoa;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const int grp  = lid >> 2, t4 = lid & 3;
  const int ng   = wm.K >> 5;
  float acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
  qm_tile_accum<FMT, NT, NW>(wm.p[0], wm.p[1], wm.p[2], wm.p[3], xB, xsc, tile, ng, warp, lid, grp, t4, acc);
  __shared__ float red[NW][NT][4][32];
#pragma unroll
  for (int t = 0; t < NT; t++)
#pragma unroll
    for (int e = 0; e < 4; e++) red[warp][t][e][lid] = acc[t][e];
  __syncthreads();
  const int ntot = 16 * R;
  for (int idx = threadIdx.x; idx < ntot; idx += NW * 32) {
    const int r = idx >> 4, row_in = idx & 15;
    const int t = r >> 3, col = r & 7;
    const int lg = row_in & 7, rs = row_in >> 3;
    const int lt = col >> 1, ei = (rs << 1) | (col & 1);
    const int l  = (lg << 2) | lt;
    float v = 0.0f;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) v += red[w2][t][ei][l];
    out[(size_t)r * ldo + tile * 16 + row_in] = v;
  }
}

static inline void launch_qmat_dense_dual(const QMat& ma, const QMat& mb,
                                          const int8_t* xB, const float* xsc, const float* x_f32,
                                          float* oa, float* ob, int R, int ldoa, int ldob, cudaStream_t st) {
  if (ma.fmt != mb.fmt || ma.K != mb.K || R > 8 || (ma.fmt != QM_Q8_0 && ma.fmt != QM_Q6_K && ma.fmt != QM_Q5_K)) {
    launch_qmat_dense(ma, xB, xsc, x_f32, oa, R, ldoa, 0, st);
    launch_qmat_dense(mb, xB, xsc, x_f32, ob, R, ldob, 0, st);
    return;
  }
  const int ntot = (ma.N + mb.N) >> 4;
  if (ma.fmt == QM_Q8_0)
    qm_dense_dual_k<QM_Q8_0, 1, 4><<<ntot, 128, 0, st>>>(ma, mb, (const uint2*)xB, (const float2*)xsc, oa, ob, R, ldoa, ldob);
  else if (ma.fmt == QM_Q6_K)
    qm_dense_dual_k<QM_Q6_K, 1, 4><<<ntot, 128, 0, st>>>(ma, mb, (const uint2*)xB, (const float2*)xsc, oa, ob, R, ldoa, ldob);
  else
    qm_dense_dual_k<QM_Q5_K, 1, 4><<<ntot, 128, 0, st>>>(ma, mb, (const uint2*)xB, (const float2*)xsc, oa, ob, R, ldoa, ldob);
}

// Fused 2-Group Dense GEMM with independent inputs (for TP=4 wo_a[0]+wo_a[1]: 128 CTAs = 97% H100 saturation!)
template <int FMT, int NT, int NW>
__global__ void __launch_bounds__(NW * 32) qm_dense_dual_x_k(
    QMat ma, QMat mb,
    const uint2* __restrict__ xBa, const float2* __restrict__ xsca,
    const uint2* __restrict__ xBb, const float2* __restrict__ xscb,
    float* __restrict__ oa, float* __restrict__ ob, int R, int ldo) {
  const int na = ma.N >> 4;
  const int is_b = (blockIdx.x >= na) ? 1 : 0;
  const int tile = is_b ? (blockIdx.x - na) : blockIdx.x;
  const QMat& wm = is_b ? mb : ma;
  const uint2*  xB  = is_b ? xBb  : xBa;
  const float2* xsc = is_b ? xscb : xsca;
  float* out     = is_b ? ob : oa;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const int grp  = lid >> 2, t4 = lid & 3;
  const int ng   = wm.K >> 5;
  float acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
  qm_tile_accum<FMT, NT, NW>(wm.p[0], wm.p[1], wm.p[2], wm.p[3], xB, xsc, tile, ng, warp, lid, grp, t4, acc);
  __shared__ float red[NW][NT][4][32];
#pragma unroll
  for (int t = 0; t < NT; t++)
#pragma unroll
    for (int e = 0; e < 4; e++) red[warp][t][e][lid] = acc[t][e];
  __syncthreads();
  const int ntot = 16 * R;
  for (int idx = threadIdx.x; idx < ntot; idx += NW * 32) {
    const int r = idx >> 4, row_in = idx & 15;
    const int t = r >> 3, col = r & 7;
    const int lg = row_in & 7, rs = row_in >> 3;
    const int lt = col >> 1, ei = (rs << 1) | (col & 1);
    const int l  = (lg << 2) | lt;
    float v = 0.0f;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) v += red[w2][t][ei][l];
    out[(size_t)r * ldo + tile * 16 + row_in] = v;
  }
}

static inline void launch_qmat_dense_dual_x(const QMat& ma, const QMat& mb,
                                            const int8_t* xBa, const float* xsca,
                                            const int8_t* xBb, const float* xscb,
                                            float* oa, float* ob, int R, int ldo, cudaStream_t st) {
  if (ma.fmt == mb.fmt && ma.K == mb.K && R <= 8) {
    const int ntot = (ma.N + mb.N) >> 4;
    const uint2 *ba = (const uint2*)xBa, *bb = (const uint2*)xBb;
    const float2 *sa = (const float2*)xsca, *sb = (const float2*)xscb;
    switch (ma.fmt) {
      case QM_Q8_0:  qm_dense_dual_x_k<QM_Q8_0,  1, 8><<<ntot, 256, 0, st>>>(ma, mb, ba, sa, bb, sb, oa, ob, R, ldo); return;
      case QM_Q6_K:  qm_dense_dual_x_k<QM_Q6_K,  1, 8><<<ntot, 256, 0, st>>>(ma, mb, ba, sa, bb, sb, oa, ob, R, ldo); return;
      case QM_Q5_K:  qm_dense_dual_x_k<QM_Q5_K,  1, 8><<<ntot, 256, 0, st>>>(ma, mb, ba, sa, bb, sb, oa, ob, R, ldo); return;
      case QM_Q4_K:  qm_dense_dual_x_k<QM_Q4_K,  1, 8><<<ntot, 256, 0, st>>>(ma, mb, ba, sa, bb, sb, oa, ob, R, ldo); return;
      case QM_MXFP4: qm_dense_dual_x_k<QM_MXFP4, 1, 8><<<ntot, 256, 0, st>>>(ma, mb, ba, sa, bb, sb, oa, ob, R, ldo); return;
      default: break;
    }
  }
  launch_qmat_dense(ma, xBa, xsca, nullptr, oa, R, ldo, 0, st);
  launch_qmat_dense(mb, xBb, xscb, nullptr, ob, R, ldo, 0, st);
}

static inline void qm_plane_sizes(int fmt, int N, int K, size_t sz[4]) {
  sz[0] = sz[1] = sz[2] = sz[3] = 0;
  if (fmt == QM_BF16) { sz[0] = (size_t)N * K * 2; return; }
  const size_t nt = (size_t)N / 16, ng = (size_t)K / 32, nsb = (size_t)K / 256;
  switch (fmt) {
    case QM_Q8_0:
      sz[0] = nt * ng * 32 * 16; sz[1] = nt * ng * 8 * 4; break;
    case QM_MXFP4:
      sz[0] = nt * ng * 32 * 8;  sz[1] = nt * ng * 8 * 2; break;
    case QM_Q6_K:
      sz[0] = nt * nsb * 4 * 32 * 16; sz[1] = nt * nsb * 4 * 32 * 8;
      sz[2] = nt * nsb * 16 * 16;     sz[3] = nt * nsb * 8 * 4; break;
    case QM_IQ3_XXS:
      sz[0] = nt * ng * 32 * 4; sz[1] = nt * ng * 32 * 2;
      sz[2] = nt * ng * 8 * 1;  sz[3] = nt * nsb * 8 * 4; break;
    case QM_IQ3_S:
      sz[0] = nt * ng * 32 * 4; sz[1] = nt * ng * 32 * 4;
      sz[2] = nt * ng * 8 * 1;  sz[3] = nt * nsb * 8 * 4; break;
    case QM_IQ2_XXS:
      sz[0] = nt * ng * 8 * 16; sz[2] = nt * ng * 8 * 1; sz[3] = nt * nsb * 8 * 4; break;
    case QM_IQ2_XS:
      sz[0] = nt * ng * 8 * 16; sz[1] = nt * ng * 8 * 1;
      sz[2] = nt * ng * 8 * 2;  sz[3] = nt * nsb * 8 * 4; break;
    case QM_IQ2_S:
      sz[0] = nt * ng * 8 * 16; sz[1] = nt * ng * 8 * 2;
      sz[2] = nt * ng * 8 * 2;  sz[3] = nt * nsb * 8 * 4; break;
    case QM_Q2_K:
      sz[0] = nt * ng * 32 * 4; sz[2] = nt * ng * 8 * 4; sz[3] = nt * nsb * 8 * 8; break;
    case QM_Q3_K:
      sz[0] = nt * ng * 32 * 8; sz[2] = nt * ng * 8 * 4; sz[3] = nt * nsb * 8 * 4; break;
    case QM_Q4_K:
      sz[0] = nt * ng * 32 * 8; sz[2] = nt * ng * 8 * 4; sz[3] = nt * nsb * 8 * 8; break;
    case QM_Q5_K:
      sz[0] = nt * ng * 32 * 8; sz[1] = nt * ng * 32 * 2;
      sz[2] = nt * ng * 8 * 4;  sz[3] = nt * nsb * 8 * 8; break;
    case QM_IQ1_S:
    case QM_IQ1_M:
      sz[0] = nt * ng * 8 * 16; sz[3] = nt * nsb * 8 * 4; break;
    case QM_Q1_0:
      sz[0] = nt * ng * 32 * 2; sz[3] = nt * (ng >> 2) * 8 * 4; break;
  }
}

static inline void qm_repack_slice_gpu(int fmt, const uint8_t* d_raw, void* const p[4],
                                       int N, int K, int K_full, int k0, cudaStream_t st) {
  const int nt = N / 16, ng = K / 32, ng_full = K_full / 32, g0 = k0 / 32;
  const int nsb = K / 256, nsb_full = K_full / 256, sb0 = k0 / 256;
  switch (fmt) {
    case QM_Q8_0:
      qm_repack_q8_0_k<<<nt, 256, 0, st>>>(d_raw, (int4*)p[0], (uint32_t*)p[1], ng, ng_full, g0); break;
    case QM_MXFP4:
      qm_repack_mxfp4_k<<<nt, 256, 0, st>>>(d_raw, (uint2*)p[0], (uint16_t*)p[1], ng, ng_full, g0); break;
    case QM_Q6_K:
      qm_repack_q6_k_k<<<nt, 256, 0, st>>>(d_raw, (uint4*)p[0], (uint2*)p[1], (uint4*)p[2], (uint32_t*)p[3], nsb, nsb_full, sb0); break;
    case QM_IQ3_XXS:
      qm_repack_iq3_xxs_k<<<nt, 256, 0, st>>>(d_raw, (uint32_t*)p[0], (uint16_t*)p[1], (uint8_t*)p[2], (uint32_t*)p[3], nsb, nsb_full, sb0); break;
    case QM_IQ3_S:
      qm_repack_iq3_s_k<<<nt, 256, 0, st>>>(d_raw, (uint32_t*)p[0], (uint32_t*)p[1], (uint8_t*)p[2], (uint32_t*)p[3], nsb, nsb_full, sb0); break;
    case QM_IQ2_XXS:
      qm_repack_iq2_xxs_k<<<nt, 256, 0, st>>>(d_raw, (uint4*)p[0], (uint8_t*)p[2], (uint32_t*)p[3], nsb, nsb_full, sb0); break;
    case QM_IQ2_XS:
      qm_repack_iq2_xs_k<<<nt, 256, 0, st>>>(d_raw, (uint4*)p[0], (uint8_t*)p[1], (uint16_t*)p[2], (uint32_t*)p[3], nsb, nsb_full, sb0); break;
    case QM_IQ2_S:
      qm_repack_iq2_s_k<<<nt, 256, 0, st>>>(d_raw, (uint4*)p[0], (uint16_t*)p[1], (uint16_t*)p[2], (uint32_t*)p[3], nsb, nsb_full, sb0); break;
    case QM_Q2_K:
      qm_repack_q2_k_k<<<nt, 256, 0, st>>>(d_raw, (uint32_t*)p[0], (uint32_t*)p[2], (uint2*)p[3], nsb, nsb_full, sb0); break;
    case QM_Q3_K:
      qm_repack_q3_k_k<<<nt, 256, 0, st>>>(d_raw, (uint2*)p[0], (uint32_t*)p[2], (uint32_t*)p[3], nsb, nsb_full, sb0); break;
    case QM_Q4_K:
      qm_repack_q4_k_k<<<nt, 256, 0, st>>>(d_raw, (uint2*)p[0], (uint32_t*)p[2], (uint2*)p[3], nsb, nsb_full, sb0); break;
    case QM_Q5_K:
      qm_repack_q5_k_k<<<nt, 256, 0, st>>>(d_raw, (uint2*)p[0], (uint16_t*)p[1], (uint32_t*)p[2], (uint2*)p[3], nsb, nsb_full, sb0); break;
    case QM_IQ1_S:
      qm_repack_iq1_s_k<<<nt, 256, 0, st>>>(d_raw, (uint4*)p[0], (uint32_t*)p[3], nsb, nsb_full, sb0); break;
    case QM_IQ1_M:
      qm_repack_iq1_m_k<<<nt, 256, 0, st>>>(d_raw, (uint4*)p[0], (uint32_t*)p[3], nsb, nsb_full, sb0); break;
    case QM_Q1_0:
      qm_repack_q1_0_k<<<nt, 256, 0, st>>>(d_raw, (uint16_t*)p[0], (uint32_t*)p[3], ng >> 2, ng_full >> 2, g0 >> 2); break;
    default: break;
  }
}

static inline QMat qm_upload_2d(int ggml_type, const uint8_t* h_raw, int N_full, int K_full,
                                int row0, int N, int k0, int K,
                                uint8_t*& d_stage, size_t& stage_cap, cudaStream_t st) {
  QMat m;
  m.fmt = qm_ggml_to_fmt(ggml_type);
  m.N = N; m.K = K;
  if (m.fmt < 0) { fprintf(stderr, "qm_upload_2d: unsupported ggml type %d\n", ggml_type); exit(1); }
  int bby = 0, bel = 0; qm_ggml_geom(ggml_type, bby, bel);
  size_t sz[4]; qm_plane_sizes(m.fmt, N, K, sz);
  for (int i = 0; i < 4; i++) { if (sz[i]) { CK(cudaMalloc(&m.p[i], sz[i])); } }
  const size_t row_bytes = (size_t)(K_full / bel) * bby;
  if (m.fmt == QM_BF16) {
    if (k0 == 0 && K == K_full) {
      CK(cudaMemcpyAsync(m.p[0], h_raw + (size_t)row0 * row_bytes, (size_t)N * row_bytes, cudaMemcpyHostToDevice, st));
    } else {
      for (int r = 0; r < N; r++)
        CK(cudaMemcpyAsync((uint8_t*)m.p[0] + (size_t)r * K * 2, h_raw + (size_t)(row0 + r) * row_bytes + (size_t)k0 * 2, (size_t)K * 2, cudaMemcpyHostToDevice, st));
    }
    CK(cudaStreamSynchronize(st));
    return m;
  }
  const size_t need = (size_t)N * row_bytes;
  if (need > stage_cap) {
    if (d_stage) CK(cudaFree(d_stage));
    CK(cudaMalloc(&d_stage, need));
    stage_cap = need;
  }
  CK(cudaMemcpyAsync(d_stage, h_raw + (size_t)row0 * row_bytes, need, cudaMemcpyHostToDevice, st));
  qm_repack_slice_gpu(m.fmt, d_stage, m.p, N, K, K_full, k0, st);
  CK(cudaStreamSynchronize(st));
  return m;
}

static inline QMat qm_upload_3d(int ggml_type, const uint8_t* h_raw, int E, int N_full, int K_full,
                                int row0, int N, int k0, int K,
                                uint8_t*& d_stage, size_t& stage_cap, cudaStream_t st) {
  QMat m;
  m.fmt = qm_ggml_to_fmt(ggml_type);
  m.N = N; m.K = K;
  if (m.fmt < 0) { fprintf(stderr, "qm_upload_3d: unsupported ggml type %d\n", ggml_type); exit(1); }
  int bby = 0, bel = 0; qm_ggml_geom(ggml_type, bby, bel);
  size_t sz[4]; qm_plane_sizes(m.fmt, N, K, sz);
  for (int i = 0; i < 4; i++) {
    m.stride[i] = sz[i];
    if (sz[i]) CK(cudaMalloc(&m.p[i], sz[i] * (size_t)E));
  }
  const size_t row_bytes = (size_t)(K_full / bel) * bby;
  const size_t exp_bytes = (size_t)N_full * row_bytes;
  const size_t slice_bytes = (size_t)N * row_bytes;
  if (slice_bytes > stage_cap) {
    if (d_stage) CK(cudaFree(d_stage));
    CK(cudaMalloc(&d_stage, slice_bytes));
    stage_cap = slice_bytes;
  }
  for (int e = 0; e < E; e++) {
    const uint8_t* src = h_raw + (size_t)e * exp_bytes + (size_t)row0 * row_bytes;
    CK(cudaMemcpyAsync(d_stage, src, slice_bytes, cudaMemcpyHostToDevice, st));
    void* ep[4];
    for (int i = 0; i < 4; i++) ep[i] = m.p[i] ? (uint8_t*)m.p[i] + (size_t)e * sz[i] : nullptr;
    qm_repack_slice_gpu(m.fmt, d_stage, ep, N, K, K_full, k0, st);
  }
  CK(cudaStreamSynchronize(st));
  return m;
}
