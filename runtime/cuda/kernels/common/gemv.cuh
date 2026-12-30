#pragma once
// ------------------------------------------------------------------ activation quantization in B-fragment order
// layout: xB  : [ntile][group(K/32)][lane(32)][2 words]   (word h = k16 step 2*group+h: bytes = k t4*4..t4*4+3 of col g)
//         xsc : [ntile][group][8 cols] float2 {scale, sum of int8 codes}
__device__ __forceinline__ void quant_store(float v, int r, int group, int ngroups, int8_t* xB, float2* xsc, int lane) {
  float amax = warp_max(fabsf(v));
  float d = amax / 127.f;
  float id = d > 0.f ? 1.f / d : 0.f;
  int q = __float2int_rn(v * id);
  int sum = q;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  const int nt = r >> 3, col = r & 7;
  const int half = lane >> 4, t4 = (lane & 15) >> 2, i = lane & 3;
  const size_t base = ((size_t)nt * ngroups + group) * 32;
  xB[(base + col * 4 + t4) * 8 + half * 4 + i] = (int8_t)q;
  if (lane == 0) xsc[((size_t)nt * ngroups + group) * 8 + col] = make_float2(d, (float)sum);
}

// ------------------------------------------------------------------ MMA GEMV
struct MSeg { int fmt, N, block0, ldo, mode; const void *p0, *p1, *p2, *p3; float* out; };
struct MArgs { const int8_t* xB; const float2* xsc; int K, R, nseg; MSeg seg[4]; };
// MoE variant (gemv_mma<..., true>): grid.y = route; every segment reads its expert id from device memory (eidx[route]), offsets the weight pointers by expert * es[i],
// the activation tile by (route / xdiv) * xoff/soff (xB bytes / xsc float2 elements) and the output by route * ooff. Kept separate so the dense kernels' parameter block stays small.
struct MSegX : MSeg { const int* eidx; long es[4]; long xoff, soff, ooff; int xdiv; const float* escale = nullptr; };
struct MArgsX { const int8_t* xB; const float2* xsc; int K, R, nseg; MSegX seg[4]; };

__device__ __forceinline__ void mma_k32(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}
__device__ __forceinline__ void mma_k32_s8(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}
// 16-entry int8 table lookup of 8 packed nibbles (kvalues_iq4nl): .x = values of the low nibbles of the 4 bytes, .y = of the high nibbles
__host__ __device__ constexpr uint32_t kvw(int a, int b, int c, int d) { return (uint32_t)(uint8_t)a | ((uint32_t)(uint8_t)b << 8) | ((uint32_t)(uint8_t)c << 16) | ((uint32_t)(uint8_t)d << 24); }
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}
__device__ __forceinline__ uint2 ld_cs_u2(const uint2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}
__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}
// 6-PRMT table lookup on non-interleaved repacked IQ4 nibbles: low 16 bits -> .x (4 int8), high 16 bits -> .y (4 int8)
__device__ __forceinline__ int2 tab16_iq4nl(uint32_t q4) {
  const uint32_t T0 = kvw(-127, -104, -83, -65), T1 = kvw(-49, -35, -22, -10), T2 = kvw(1, 13, 25, 38), T3 = kvw(53, 69, 89, 113);
  const uint32_t q7 = q4 & 0x77777777u;
  uint32_t sel, lo0, hi0, r0, lo1, hi1, r1;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(sel) : "r"(q4 >> 1), "r"(0x44444444u), "r"(0x32103210u));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo0) : "r"(T0), "r"(T1), "r"(q7));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi0) : "r"(T2), "r"(T3), "r"(q7));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r0)  : "r"(lo0), "r"(hi0), "r"(sel));
  const uint32_t q7h = q7 >> 16, selh = sel >> 16;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo1) : "r"(T0), "r"(T1), "r"(q7h));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi1) : "r"(T2), "r"(T3), "r"(q7h));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r1)  : "r"(lo1), "r"(hi1), "r"(selh));
  return make_int2((int)r0, (int)r1);
}
__device__ __forceinline__ int2 tab16_nvfp4(uint32_t q4) {
  const uint32_t T0 = kvw(0, 1, 2, 3), T1 = kvw(4, 6, 8, 12), T2 = kvw(0, -1, -2, -3), T3 = kvw(-4, -6, -8, -12);
  const uint32_t sel = 0x32103210u | ((q4 >> 1) & 0x44444444u), q7 = q4 & 0x77777777u;
  uint32_t tmp[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const uint32_t sh = 16 * i;
    const uint32_t lo = __byte_perm(T0, T1, q7 >> sh), hi = __byte_perm(T2, T3, q7 >> sh);
    tmp[i] = __byte_perm(lo, hi, sel >> sh);
  }
  return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420), (int)__byte_perm(tmp[0], tmp[1], 0x7531));
}
__host__ __device__ __forceinline__ float ue4m3_f(uint8_t x) {
  if (x == 0u || x == 0x7Fu) return 0.f;
  const uint32_t exp = (x >> 3) & 0xFu, man = x & 0x7u;
  if (exp == 0u) return (float)man * (1.0f / 1024.0f);
  const uint32_t bits = ((exp + 119u) << 23) | (man << 20);
  float f; memcpy(&f, &bits, 4); return f;
}
__device__ __forceinline__ uint32_t spread4(uint32_t n) { return (n * 0x00204081u) & 0x01010101u; }   // 4 bits -> bit 0 of each of 4 bytes
__device__ __forceinline__ void mma_k16(int* c, uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
               : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
               : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}
__device__ __forceinline__ uint32_t unpack6(int u, uint32_t Wa, uint32_t Wb, uint32_t H) {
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
__device__ __forceinline__ uint32_t sel_byte(const uint4& v, int idx) {   // byte idx (0..15) of a 16-byte vector
  uint32_t w = (idx >> 2) == 0 ? v.x : (idx >> 2) == 1 ? v.y : (idx >> 2) == 2 ? v.z : v.w;
  return (w >> ((idx & 3) * 8)) & 0xFF;
}

#define GEMV_MB_MMA(NT, NW) ((NW) == 2 ? ((NT) == 1 ? 12 : ((NT) == 2 ? 8 : 2)) : ((NW) == 4 ? ((NT) == 1 ? 6 : ((NT) == 2 ? 3 : 1)) : ((NW) == 8 ? ((NT) == 1 ? 3 : 1) : ((NW) == 10 ? ((NT) == 1 ? 2 : 1) : ((NT) == 1 ? 2 : 1)))))
template <int NT, int NW>
__global__ void __launch_bounds__(NW * 32, GEMV_MB_MMA(NT, NW)) gemv_mma(MArgs a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  const int bid = blockIdx.x;
  int si = 0; if (a.nseg > 1 && bid >= a.seg[1].block0) si = 1; if (a.nseg > 2 && bid >= a.seg[2].block0) si = 2; if (a.nseg > 3 && bid >= a.seg[3].block0) si = 3;
  const MSeg& s = a.seg[si];
  const int tile = bid - s.block0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int K = a.K, nsb = K >> 8, ngroups = K >> 5;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  pdl_trigger();
  bool first = true;

  if (s.fmt == F_Q4K) {
    const uint4* qs = (const uint4*)s.p0; const uint4* meta = (const uint4*)s.p1; const uint32_t* dd = (const uint32_t*)s.p2;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4];
#pragma unroll
      for (int k = 0; k < 4; k++) w[k] = ld_cs_u4(qs + base * 128 + k * 32 + lane);
      const uint4 mA = ld_cs_u4(meta + base * 16 + g), mB = ld_cs_u4(meta + base * 16 + g + 8);
      const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
      if (first) { pdl_wait(); first = false; }   // weights are read-only: fetched before waiting on the producer kernel
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int k = j >> 1, sh = (j & 1) * 4;
        const uint32_t m = 0x0F0F0F0Fu;
        const uint32_t a0 = (w[k].x >> sh) & m, a2 = (w[k].y >> sh) & m, a1 = (w[k].z >> sh) & m, a3 = (w[k].w >> sh) & m;
        const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
        const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4];
          mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
          acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
          acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else if (s.fmt == F_Q5K) {
    const uint4* qs = (const uint4*)s.p0; const uint4* meta = (const uint4*)s.p1; const uint32_t* dd = (const uint32_t*)s.p2; const uint32_t* qhp = (const uint32_t*)s.p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4]; uint32_t qhw[4];
#pragma unroll
      for (int k = 0; k < 4; k++) { w[k] = ld_cs_u4(qs + base * 128 + k * 32 + lane); qhw[k] = ld_cs_u32(qhp + base * 128 + k * 32 + lane); }
      const uint4 mA = ld_cs_u4(meta + base * 16 + g), mB = ld_cs_u4(meta + base * 16 + g + 8);
      const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int k = j >> 1, hl = j & 1, sh = hl * 4;
        const uint32_t m = 0x0F0F0F0Fu, qq = qhw[k];
        const uint32_t a0 = ((w[k].x >> sh) & m) | (spread4((qq >> (4 * (hl * 4 + 0))) & 15) << 4);
        const uint32_t a2 = ((w[k].y >> sh) & m) | (spread4((qq >> (4 * (hl * 4 + 1))) & 15) << 4);
        const uint32_t a1 = ((w[k].z >> sh) & m) | (spread4((qq >> (4 * (hl * 4 + 2))) & 15) << 4);
        const uint32_t a3 = ((w[k].w >> sh) & m) | (spread4((qq >> (4 * (hl * 4 + 3))) & 15) << 4);
        const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
        const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4];
          mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
          acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
          acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else if (s.fmt == F_Q80) {
    const uint4* wq = (const uint4*)s.p0; const uint4* dp = (const uint4*)s.p1;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 dAv = ld_cs_u4(dp + base * 16 + g), dBv = ld_cs_u4(dp + base * 16 + g + 8);
      uint4 W0[4];
#pragma unroll
      for (int j = 0; j < 4; j++) W0[j] = ld_cs_u4(wq + (base * 8 + j) * 32 + lane);
      if (first) { pdl_wait(); first = false; }
      const uint32_t dA4[4] = {dAv.x, dAv.y, dAv.z, dAv.w}, dB4[4] = {dBv.x, dBv.y, dBv.z, dBv.w};
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint4 U[4];
#pragma unroll
        for (int j = 0; j < 4; j++) U[j] = (h == 0) ? W0[j] : ld_cs_u4(wq + (base * 8 + 4 + j) * 32 + lane);
#pragma unroll
        for (int j2 = 0; j2 < 4; j2++) {
          const int j = h * 4 + j2, group = sb * 8 + j;
          const float Af = __half2float(__ushort_as_half((unsigned short)(dA4[j >> 1] >> ((j & 1) * 16))));
          const float Ag = __half2float(__ushort_as_half((unsigned short)(dB4[j >> 1] >> ((j & 1) * 16))));
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint2 b = *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
            const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
            int c[4];
            mma_k32_s8(c, U[j2].x, U[j2].z, U[j2].y, U[j2].w, b.x, b.y);
            acc[n][0] += xv.x * Af * (float)c[0];
            acc[n][1] += xv.z * Af * (float)c[1];
            acc[n][2] += xv.x * Ag * (float)c[2];
            acc[n][3] += xv.z * Ag * (float)c[3];
          }
        }
      }
    }
  } else if (s.fmt == F_NVFP4) {
    const uint4* qs = (const uint4*)s.p0; const uint4* dp = (const uint4*)s.p1;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = __ldg(dp + base * 16 + g), sG8 = __ldg(dp + base * 16 + g + 8);
      uint4 Wp = ld_cs_u4(qs + (base * 4) * 32 + lane);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const uint4 W = q4 == 0 ? Wp : ld_cs_u4(qs + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int up = 0; up < 2; up++) {
          const int2 av = tab16_nvfp4(up ? W.z : W.x), bv = tab16_nvfp4(up ? W.w : W.y);
#pragma unroll
          for (int hl = 0; hl < 2; hl++) {
            const int st = q4 * 4 + up * 2 + hl;
            const uint32_t a0 = (uint32_t)(hl ? av.y : av.x), a1 = (uint32_t)(hl ? bv.y : bv.x);
            const float Rg = ue4m3_f((uint8_t)sel_byte(sG, st)), Rg8 = ue4m3_f((uint8_t)sel_byte(sG8, st));
            const int group = sb * 8 + (st >> 1);
#pragma unroll
            for (int n = 0; n < NT; n++) {
              const uint32_t b = *((const uint32_t*)a.xB + (((size_t)n * ngroups + group) * 32 + lane) * 2 + (st & 1));
              const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
              int c[4];
              mma_k16(c, a0, a1, b);
              acc[n][0] += xv.x * Rg * (float)c[0];
              acc[n][1] += xv.z * Rg * (float)c[1];
              acc[n][2] += xv.x * Rg8 * (float)c[2];
              acc[n][3] += xv.z * Rg8 * (float)c[3];
            }
          }
        }
      }
    }
  } else if (s.fmt == F_IQ4XS) {
    const uint4* qs = (const uint4*)s.p0; const uint2* scp = (const uint2*)s.p1; const half* dp = (const half*)s.p2;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4];
#pragma unroll
      for (int q = 0; q < 4; q++) w[q] = ld_cs_u4(qs + (base * 4 + q) * 32 + lane);
      const uint2 sA = ld_cs_u2(scp + base * 16 + g), sB = ld_cs_u2(scp + base * 16 + g + 8);
      const float dA = __half2float(dp[base * 16 + g]), dB = __half2float(dp[base * 16 + g + 8]);
      if (first) { pdl_wait(); first = false; }
      const uint32_t sA4[2] = {sA.x, sA.y}, sB4[2] = {sB.x, sB.y};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t wg = (j & 1) ? w[j >> 1].z : w[j >> 1].x, wg8 = (j & 1) ? w[j >> 1].w : w[j >> 1].y;
        const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
        const float Af = dA * (float)(int8_t)(sA4[j >> 2] >> ((j & 3) * 8)), Ag = dB * (float)(int8_t)(sB4[j >> 2] >> ((j & 3) * 8));
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4];
          mma_k32_s8(c, (uint32_t)av.x, (uint32_t)bv.x, (uint32_t)av.y, (uint32_t)bv.y, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0];
          acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2];
          acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    }
  } else if (s.fmt == F_IQ4NL) {
    const uint4* qs = (const uint4*)s.p0; const uint4* dp = (const uint4*)s.p1;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4];
#pragma unroll
      for (int q = 0; q < 4; q++) w[q] = ld_cs_u4(qs + (base * 4 + q) * 32 + lane);
      const uint4 dAv = ld_cs_u4(dp + base * 16 + g), dBv = ld_cs_u4(dp + base * 16 + g + 8);
      if (first) { pdl_wait(); first = false; }
      const uint32_t dA4[4] = {dAv.x, dAv.y, dAv.z, dAv.w}, dB4[4] = {dBv.x, dBv.y, dBv.z, dBv.w};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t wg = (j & 1) ? w[j >> 1].z : w[j >> 1].x, wg8 = (j & 1) ? w[j >> 1].w : w[j >> 1].y;
        const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
        const float Af = __half2float(__ushort_as_half((unsigned short)(dA4[j >> 1] >> ((j & 1) * 16))));
        const float Ag = __half2float(__ushort_as_half((unsigned short)(dB4[j >> 1] >> ((j & 1) * 16))));
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4];
          mma_k32_s8(c, (uint32_t)av.x, (uint32_t)bv.x, (uint32_t)av.y, (uint32_t)bv.y, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0];
          acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2];
          acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    }
  } else {
    const uint4* ql = (const uint4*)s.p0; const uint2* qh = (const uint2*)s.p1; const uint4* scp = (const uint4*)s.p2; const half* dp = (const half*)s.p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = ld_cs_u4(scp + base * 16 + g), sG8 = ld_cs_u4(scp + base * 16 + g + 8);
      const float dG = __half2float(dp[base * 16 + g]), dG8 = __half2float(dp[base * 16 + g + 8]);
      uint4 Wp = ld_cs_u4(ql + (base * 4) * 32 + lane); uint2 Hp = ld_cs_u2(qh + (base * 4) * 32 + lane);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const uint4 W = q4 == 0 ? Wp : ld_cs_u4(ql + (base * 4 + q4) * 32 + lane);
        const uint2 H = q4 == 0 ? Hp : ld_cs_u2(qh + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int st = q4 * 4 + u;
          const uint32_t a0 = unpack6(u, W.x, W.y, H.x), a1 = unpack6(u, W.z, W.w, H.y);
          const float Rg = dG * (float)(int8_t)sel_byte(sG, st), Rg8 = dG8 * (float)(int8_t)sel_byte(sG8, st);
          const int group = sb * 8 + (st >> 1);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint32_t b = *((const uint32_t*)a.xB + (((size_t)n * ngroups + group) * 32 + lane) * 2 + (st & 1));
            const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
            int c[4];
            mma_k16(c, a0, a1, b);
            acc[n][0] += xv.x * Rg * (float)c[0];
            acc[n][1] += xv.z * Rg * (float)c[1];
            acc[n][2] += xv.x * Rg8 * (float)c[2];
            acc[n][3] += xv.z * Rg8 * (float)c[3];
          }
        }
      }
    }
  }
  if (first) pdl_wait();
#pragma unroll
  for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
    for (int n = 0; n < NTS; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[warp][n * 4 + e][lane] = acc[pass * NTS + n][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
      const int e = idx >> 5, l = idx & 31;
      float v = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) v += red[w2][e][l];
      const int n = pass * NTS + (e >> 2), ei = e & 3, lg = l >> 2, lt = l & 3;
      const int row = tile * 16 + lg + (ei >> 1) * 8;
      const int col = n * 8 + lt * 2 + (ei & 1);
      if (col < a.R) {
        float* o = s.out + (size_t)col * s.ldo + row;
        if (s.mode == 0) *o = v; else *o += v;
      }
    }
    __syncthreads();
  }
}



// Specialized single-format Tensor-Core GEMVs: zero format branches, BM=2 weight-tile reuse for NT>=2 (halves L2 xB/xsc traffic).
__device__ __forceinline__ float sel_f16(uint4 v, int idx) {
  uint32_t w = (idx >> 1) == 0 ? v.x : (idx >> 1) == 1 ? v.y : (idx >> 1) == 2 ? v.z : v.w;
  uint16_t u = (uint16_t)((w >> ((idx & 1) * 16)) & 0xFFFFu);
  return __half2float(__ushort_as_half(u));
}
#define GEMV_MB_Q80(NT, NW, BM) ((BM) == 1 ? ((NW) == 8 ? ((NT) == 1 ? 3 : 2) : ((NT) == 1 ? 2 : 1)) : ((NW) == 8 && (NT) <= 2 ? 2 : 1))
#define GEMV_MB_Q4K(NT, NW, BM) ((BM) == 1 ? ((NW) == 8 ? ((NT) == 1 ? 3 : 2) : ((NW) == 2 ? ((NT) == 1 ? 12 : 8) : ((NT) == 1 ? 2 : 1))) : ((NW) == 8 && (NT) <= 2 ? 2 : ((NW) == 2 && (NT) <= 2 ? 8 : 1)))

template <int NT, int NW, int BM = 1>
__global__ void __launch_bounds__(NW * 32, GEMV_MB_Q4K(NT, NW, BM)) gemv_q4k(MArgs a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  const int bid = blockIdx.x * BM;
  const void *p0 = a.seg[0].p0, *p1 = a.seg[0].p1, *p2 = a.seg[0].p2;
  int b0 = a.seg[0].block0;
  if (a.nseg > 1 && bid >= a.seg[1].block0) { p0 = a.seg[1].p0; p1 = a.seg[1].p1; p2 = a.seg[1].p2; b0 = a.seg[1].block0; }
  if (a.nseg > 2 && bid >= a.seg[2].block0) { p0 = a.seg[2].p0; p1 = a.seg[2].p1; p2 = a.seg[2].p2; b0 = a.seg[2].block0; }
  if (a.nseg > 3 && bid >= a.seg[3].block0) { p0 = a.seg[3].p0; p1 = a.seg[3].p1; p2 = a.seg[3].p2; b0 = a.seg[3].block0; }
  const int tile = bid - b0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nsb = a.K >> 8, ngroups = a.K >> 5;
  float acc[BM][NT][4];
#pragma unroll
  for (int m = 0; m < BM; m++)
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;
  pdl_trigger();
  const uint4* qs = (const uint4*)p0; const uint4* meta = (const uint4*)p1; const uint32_t* dd = (const uint32_t*)p2;
  bool first = true;
  if constexpr (NT <= 2 || NW == 8) {
    for (int sb = warp; sb < nsb; sb += NW) {
      uint4 w[BM][4], mA[BM], mB[BM]; float2 dA[BM], dB[BM];
#pragma unroll
      for (int m = 0; m < BM; m++) {
        const size_t base = (size_t)(tile + m) * nsb + sb;
#pragma unroll
        for (int k = 0; k < 4; k++) w[m][k] = ld_cs_u4(qs + base * 128 + k * 32 + lane);
        mA[m] = ld_cs_u4(meta + base * 16 + g); mB[m] = ld_cs_u4(meta + base * 16 + g + 8);
        const uint32_t uA = ld_cs_u32(dd + base * 16 + g), uB = ld_cs_u32(dd + base * 16 + g + 8);
        dA[m] = __half22float2(*(const half2*)&uA); dB[m] = __half22float2(*(const half2*)&uB);
      }
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int k = j >> 1, sh = (j & 1) * 4;
        const uint32_t msk = 0x0F0F0F0Fu;
        const int group = sb * 8 + j;
        uint32_t a0[BM], a1[BM], a2[BM], a3[BM]; float Af[BM], Bf[BM], Ag[BM], Bg[BM];
#pragma unroll
        for (int m = 0; m < BM; m++) {
          a0[m] = (w[m][k].x >> sh) & msk; a2[m] = (w[m][k].y >> sh) & msk;
          a1[m] = (w[m][k].z >> sh) & msk; a3[m] = (w[m][k].w >> sh) & msk;
          Af[m] = dA[m].x * (float)sel_byte(mA[m], j); Bf[m] = dA[m].y * (float)sel_byte(mA[m], 8 + j);
          Ag[m] = dB[m].x * (float)sel_byte(mB[m], j); Bg[m] = dB[m].y * (float)sel_byte(mB[m], 8 + j);
        }
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
#pragma unroll
          for (int m = 0; m < BM; m++) {
            int c[4];
            mma_k32(c, a0[m], a1[m], a2[m], a3[m], b.x, b.y);
            acc[m][n][0] += xv.x * (Af[m] * (float)c[0] - Bf[m] * xv.y);
            acc[m][n][1] += xv.z * (Af[m] * (float)c[1] - Bf[m] * xv.w);
            acc[m][n][2] += xv.x * (Ag[m] * (float)c[2] - Bg[m] * xv.y);
            acc[m][n][3] += xv.z * (Ag[m] * (float)c[3] - Bg[m] * xv.w);
          }
        }
      }
    }
  } else {
    for (int sb = warp; sb < nsb; sb += NW) {
      uint4 wk[BM], mA[BM], mB[BM]; float2 dA[BM], dB[BM];
#pragma unroll
      for (int m = 0; m < BM; m++) {
        const size_t base = (size_t)(tile + m) * nsb + sb;
        wk[m] = ld_cs_u4(qs + base * 128 + lane);
        mA[m] = ld_cs_u4(meta + base * 16 + g); mB[m] = ld_cs_u4(meta + base * 16 + g + 8);
        const uint32_t uA = ld_cs_u32(dd + base * 16 + g), uB = ld_cs_u32(dd + base * 16 + g + 8);
        dA[m] = __half22float2(*(const half2*)&uA); dB[m] = __half22float2(*(const half2*)&uB);
      }
      if (first) { pdl_wait(); first = false; }
#pragma unroll 1
      for (int j = 0; j < 8; j++) {
        if ((j & 1) == 0 && j > 0) {
#pragma unroll
          for (int m = 0; m < BM; m++) wk[m] = ld_cs_u4(qs + ((size_t)(tile + m) * nsb + sb) * 128 + (j >> 1) * 32 + lane);
        }
        const int sh = (j & 1) * 4;
        const uint32_t msk = 0x0F0F0F0Fu;
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
#pragma unroll
          for (int m = 0; m < BM; m++) {
            const uint32_t a0 = (wk[m].x >> sh) & msk, a2 = (wk[m].y >> sh) & msk;
            const uint32_t a1 = (wk[m].z >> sh) & msk, a3 = (wk[m].w >> sh) & msk;
            const float Af = dA[m].x * (float)sel_byte(mA[m], j), Bf = dA[m].y * (float)sel_byte(mA[m], 8 + j);
            const float Ag = dB[m].x * (float)sel_byte(mB[m], j), Bg = dB[m].y * (float)sel_byte(mB[m], 8 + j);
            int c[4];
            mma_k32(c, a0, a1, a2, a3, b.x, b.y);
            acc[m][n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
            acc[m][n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
            acc[m][n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
            acc[m][n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
          }
        }
      }
    }
  }
  if (first) pdl_wait();
  float* out = a.seg[0].out; int ldo = a.seg[0].ldo, mode = a.seg[0].mode, tb0 = a.seg[0].block0;
  if (a.nseg > 1 && bid >= a.seg[1].block0) { out = a.seg[1].out; ldo = a.seg[1].ldo; mode = a.seg[1].mode; tb0 = a.seg[1].block0; }
  if (a.nseg > 2 && bid >= a.seg[2].block0) { out = a.seg[2].out; ldo = a.seg[2].ldo; mode = a.seg[2].mode; tb0 = a.seg[2].block0; }
  if (a.nseg > 3 && bid >= a.seg[3].block0) { out = a.seg[3].out; ldo = a.seg[3].ldo; mode = a.seg[3].mode; tb0 = a.seg[3].block0; }
  const int rtile = bid - tb0;
#pragma unroll
  for (int m = 0; m < BM; m++) {
#pragma unroll
    for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
      for (int n = 0; n < NTS; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) red[warp][n * 4 + e][lane] = acc[m][pass * NTS + n][e];
      __syncthreads();
      for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
        const int e = idx >> 5, l = idx & 31;
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) v += red[w][e][l];
        const int n = pass * NTS + (e >> 2), ei = e & 3, lg = l >> 2, lt = l & 3;
        const int row = (rtile + m) * 16 + lg + (ei >> 1) * 8;
        const int col = n * 8 + lt * 2 + (ei & 1);
        if (col < a.R) { float* o = out + (size_t)col * ldo + row; if (mode == 0) *o = v; else *o += v; }
      }
      __syncthreads();
    }
  }
}

template <int NT, int NW, int BM = 1>
__global__ void __launch_bounds__(NW * 32, GEMV_MB_Q80(NT, NW, BM)) gemv_q80(MArgs a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  const int bid = blockIdx.x * BM;
  const void *p0 = a.seg[0].p0, *p1 = a.seg[0].p1;
  int b0 = a.seg[0].block0;
  if (a.nseg > 1 && bid >= a.seg[1].block0) { p0 = a.seg[1].p0; p1 = a.seg[1].p1; b0 = a.seg[1].block0; }
  if (a.nseg > 2 && bid >= a.seg[2].block0) { p0 = a.seg[2].p0; p1 = a.seg[2].p1; b0 = a.seg[2].block0; }
  if (a.nseg > 3 && bid >= a.seg[3].block0) { p0 = a.seg[3].p0; p1 = a.seg[3].p1; b0 = a.seg[3].block0; }
  const int tile = bid - b0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nsb = a.K >> 8, ngroups = a.K >> 5;
  float acc[BM][NT][4];
#pragma unroll
  for (int m = 0; m < BM; m++)
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;
  pdl_trigger();
  const uint4* wq = (const uint4*)p0; const uint4* dp = (const uint4*)p1;
  bool first = true;
  if constexpr (NT <= 2) {
    for (int sb = warp; sb < nsb; sb += NW) {
      uint4 dAv[BM], dBv[BM], W[BM][4];
#pragma unroll
      for (int m = 0; m < BM; m++) {
        const size_t base = (size_t)(tile + m) * nsb + sb;
        dAv[m] = ld_cs_u4(dp + base * 16 + g); dBv[m] = ld_cs_u4(dp + base * 16 + g + 8);
#pragma unroll
        for (int j = 0; j < 4; j++) W[m][j] = ld_cs_u4(wq + (base * 8 + j) * 32 + lane);
      }
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint4 U[BM][4];
#pragma unroll
        for (int m = 0; m < BM; m++) {
          const size_t base = (size_t)(tile + m) * nsb + sb;
          if (h == 0) {
#pragma unroll
            for (int j = 0; j < 4; j++) U[m][j] = W[m][j];
          } else {
#pragma unroll
            for (int j = 0; j < 4; j++) U[m][j] = ld_cs_u4(wq + (base * 8 + 4 + j) * 32 + lane);
          }
        }
#pragma unroll
        for (int j2 = 0; j2 < 4; j2++) {
          const int j = h * 4 + j2;
          const int group = sb * 8 + j;
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint2 b = *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
            const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
#pragma unroll
            for (int m = 0; m < BM; m++) {
              const float Af = sel_f16(dAv[m], j), Ag = sel_f16(dBv[m], j);
              int c[4];
              mma_k32_s8(c, U[m][j2].x, U[m][j2].z, U[m][j2].y, U[m][j2].w, b.x, b.y);
              acc[m][n][0] += xv.x * Af * (float)c[0];
              acc[m][n][1] += xv.z * Af * (float)c[1];
              acc[m][n][2] += xv.x * Ag * (float)c[2];
              acc[m][n][3] += xv.z * Ag * (float)c[3];
            }
          }
        }
      }
    }
  } else {
    for (int sb = warp; sb < nsb; sb += NW) {
      uint4 dAv[BM], dBv[BM], W0[BM];
#pragma unroll
      for (int m = 0; m < BM; m++) {
        const size_t base = (size_t)(tile + m) * nsb + sb;
        dAv[m] = ld_cs_u4(dp + base * 16 + g); dBv[m] = ld_cs_u4(dp + base * 16 + g + 8);
        W0[m] = ld_cs_u4(wq + (base * 8) * 32 + lane);
      }
      if (first) { pdl_wait(); first = false; }
#pragma unroll 1
      for (int j = 0; j < 8; j++) {
        uint4 U[BM];
#pragma unroll
        for (int m = 0; m < BM; m++) U[m] = (j == 0) ? W0[m] : ld_cs_u4(wq + (((size_t)(tile + m) * nsb + sb) * 8 + j) * 32 + lane);
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
#pragma unroll
          for (int m = 0; m < BM; m++) {
            const float Af = sel_f16(dAv[m], j), Ag = sel_f16(dBv[m], j);
            int c[4];
            mma_k32_s8(c, U[m].x, U[m].z, U[m].y, U[m].w, b.x, b.y);
            acc[m][n][0] += xv.x * Af * (float)c[0];
            acc[m][n][1] += xv.z * Af * (float)c[1];
            acc[m][n][2] += xv.x * Ag * (float)c[2];
            acc[m][n][3] += xv.z * Ag * (float)c[3];
          }
        }
      }
    }
  }
  if (first) pdl_wait();
  float* out = a.seg[0].out; int ldo = a.seg[0].ldo, mode = a.seg[0].mode, tb0 = a.seg[0].block0;
  if (a.nseg > 1 && bid >= a.seg[1].block0) { out = a.seg[1].out; ldo = a.seg[1].ldo; mode = a.seg[1].mode; tb0 = a.seg[1].block0; }
  if (a.nseg > 2 && bid >= a.seg[2].block0) { out = a.seg[2].out; ldo = a.seg[2].ldo; mode = a.seg[2].mode; tb0 = a.seg[2].block0; }
  if (a.nseg > 3 && bid >= a.seg[3].block0) { out = a.seg[3].out; ldo = a.seg[3].ldo; mode = a.seg[3].mode; tb0 = a.seg[3].block0; }
  const int rtile = bid - tb0;
#pragma unroll
  for (int m = 0; m < BM; m++) {
#pragma unroll
    for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
      for (int n = 0; n < NTS; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) red[warp][n * 4 + e][lane] = acc[m][pass * NTS + n][e];
      __syncthreads();
      for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
        const int e = idx >> 5, l = idx & 31;
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) v += red[w][e][l];
        const int n = pass * NTS + (e >> 2), ei = e & 3, lg = l >> 2, lt = l & 3;
        const int row = (rtile + m) * 16 + lg + (ei >> 1) * 8;
        const int col = n * 8 + lt * 2 + (ei & 1);
        if (col < a.R) { float* o = out + (size_t)col * ldo + row; if (mode == 0) *o = v; else *o += v; }
      }
      __syncthreads();
    }
  }
}


// ================================================================== Specialized single-format Split-K + streaming-cache GEMVs
// Supports arbitrary NW (2, 3, 4, 6, 8, 9, 10, 13, 16) and deterministic contiguous Split-K (SK = 1..4).
// For SK == 1: writes directly to s.out (mode 0 = write, mode 1 = add).
// For SK > 1 : blockIdx.y = sk in [0, SK); writes partial sum to s.out + ((size_t)sk * a.R + col) * s.ldo + row.
// Row-invariance: (NW, SK) depend ONLY on (K, N, fmt), NEVER on R -> 100% bit-exact parity across R=1..64.
#define GEMV_MB_SPEC(NT, NW, SK) ( \
  (NW) == 2  ? ((NT) == 1 ? 12 : ((NT) == 2 ? 10 : ((NT) == 4 ? 4 : 2))) : \
  (NW) == 3  ? ((NT) == 1 ? 8  : ((NT) == 2 ? 6 : ((NT) == 4 ? 3 : 2))) : \
  (NW) == 4  ? ((NT) == 1 ? ((SK) == 3 ? 8 : 6) : ((NT) == 2 ? 4 : ((NT) == 4 ? 2 : 1))) : \
  (NW) == 6  ? ((NT) == 1 ? 4  : ((NT) == 2 ? 3 : ((NT) == 4 ? 2 : 1))) : \
  (NW) == 8  ? ((NT) == 1 ? 3  : ((NT) == 2 ? 2 : 1)) : \
  (NW) == 9  ? ((NT) <= 2 ? 2  : 1) : \
  (NW) == 10 ? ((NT) <= 2 ? 2  : 1) : \
  (NW) == 13 ? ((NT) <= 2 ? 2  : 1) : \
               ((NT) == 1 ? 2  : 1))

template <int NT, int NW, int SK>
__device__ __forceinline__ void gemv_spec_epilogue(const MArgs& a, int bid, int sk, int warp, int lane, float (&acc)[NT][4]) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  float* out = a.seg[0].out; int ldo = a.seg[0].ldo, mode = a.seg[0].mode, tb0 = a.seg[0].block0;
  if constexpr (SK == 1) {
    if (a.nseg > 1 && bid >= a.seg[1].block0) { out = a.seg[1].out; ldo = a.seg[1].ldo; mode = a.seg[1].mode; tb0 = a.seg[1].block0; }
    if (a.nseg > 2 && bid >= a.seg[2].block0) { out = a.seg[2].out; ldo = a.seg[2].ldo; mode = a.seg[2].mode; tb0 = a.seg[2].block0; }
    if (a.nseg > 3 && bid >= a.seg[3].block0) { out = a.seg[3].out; ldo = a.seg[3].ldo; mode = a.seg[3].mode; tb0 = a.seg[3].block0; }
  }
  const int rtile = bid - tb0;
#pragma unroll
  for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
    for (int n = 0; n < NTS; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[warp][n * 4 + e][lane] = acc[pass * NTS + n][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
      const int e = idx >> 5, l = idx & 31;
      float v = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) v += red[w2][e][l];
      const int n = pass * NTS + (e >> 2), ei = e & 3, lg = l >> 2, lt = l & 3;
      const int row = rtile * 16 + lg + (ei >> 1) * 8;
      const int col = n * 8 + lt * 2 + (ei & 1);
      if (col < a.R) {
        if constexpr (SK == 1) {
          float* o = out + (size_t)col * ldo + row;
          if (mode == 0) *o = v; else *o += v;
        } else {
          out[((size_t)sk * a.R + col) * ldo + row] = v;
        }
      }
    }
    if constexpr (NT > NTS) __syncthreads();
  }
}

template <int NT, int NW, int SK>
__global__ void __launch_bounds__(NW * 32, GEMV_MB_SPEC(NT, NW, SK)) gemv_q4k_s(MArgs a) {
  const int bid = blockIdx.x, sk = (SK > 1) ? blockIdx.y : 0;
  const void *p0 = a.seg[0].p0, *p1 = a.seg[0].p1, *p2 = a.seg[0].p2; int b0 = a.seg[0].block0;
  if constexpr (SK == 1) {
    if (a.nseg > 1 && bid >= a.seg[1].block0) { p0 = a.seg[1].p0; p1 = a.seg[1].p1; p2 = a.seg[1].p2; b0 = a.seg[1].block0; }
    if (a.nseg > 2 && bid >= a.seg[2].block0) { p0 = a.seg[2].p0; p1 = a.seg[2].p1; p2 = a.seg[2].p2; b0 = a.seg[2].block0; }
    if (a.nseg > 3 && bid >= a.seg[3].block0) { p0 = a.seg[3].p0; p1 = a.seg[3].p1; p2 = a.seg[3].p2; b0 = a.seg[3].block0; }
  }
  const int tile = bid - b0, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nsb = a.K >> 8, ngroups = a.K >> 5;
  const int sb0 = (SK == 1) ? 0 : (sk * nsb) / SK, sb1 = (SK == 1) ? nsb : ((sk + 1) * nsb) / SK;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++) for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  pdl_trigger();
  const uint4* qs = (const uint4*)p0; const uint4* meta = (const uint4*)p1; const uint32_t* dd = (const uint32_t*)p2;
  bool first = true;
  const uint2* xB_base = (const uint2*)a.xB + lane;
  const float4* xsc_base = (const float4*)a.xsc + t4;
  for (int sb = sb0 + warp; sb < sb1; sb += NW) {
    const int base = tile * nsb + sb;
    const uint4* qsp = qs + (size_t)base * 128 + lane;
    const uint4 mA = ld_cs_u4(meta + base * 16 + g), mB = ld_cs_u4(meta + base * 16 + g + 8);
    const uint32_t uA = ld_cs_u32(dd + base * 16 + g), uB = ld_cs_u32(dd + base * 16 + g + 8);
    const float2 dA = __half22float2(*(const half2*)&uA), dB = __half22float2(*(const half2*)&uB);
    const uint2* xBp = xB_base + sb * 256; const float4* xscp = xsc_base + sb * 32;
    if constexpr ((SK >= 2 && !(NW == 2 && NT <= 2)) || NT >= 4 || (NT == 2 && NW > 4)) {
      uint4 wn = ld_cs_u4(qsp);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint4 wk = wn;
        if (k + 1 < 4) wn = ld_cs_u4(qsp + (k + 1) * 32);
#pragma unroll
        for (int hl = 0; hl < 2; hl++) {
          const int j = 2 * k + hl, sh = hl * 4;
          const uint32_t a0 = (wk.x >> sh) & 0x0F0F0F0Fu, a2 = (wk.y >> sh) & 0x0F0F0F0Fu;
          const uint32_t a1 = (wk.z >> sh) & 0x0F0F0F0Fu, a3 = (wk.w >> sh) & 0x0F0F0F0Fu;
          const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
          const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint2 b = xBp[(size_t)n * ngroups * 32 + j * 32];
            const float4 xv = xscp[(size_t)n * ngroups * 4 + j * 4];
            int c[4];
            mma_k32(c, a0, a1, a2, a3, b.x, b.y);
            acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
            acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
            acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
            acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
          }
        }
      }
    } else {
      uint4 w[4];
#pragma unroll
      for (int k = 0; k < 4; k++) w[k] = ld_cs_u4(qsp + k * 32);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int k = j >> 1, sh = (j & 1) * 4;
        const uint32_t a0 = (w[k].x >> sh) & 0x0F0F0F0Fu, a2 = (w[k].y >> sh) & 0x0F0F0F0Fu;
        const uint32_t a1 = (w[k].z >> sh) & 0x0F0F0F0Fu, a3 = (w[k].w >> sh) & 0x0F0F0F0Fu;
        const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
        const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = xBp[(size_t)n * ngroups * 32 + j * 32];
          const float4 xv = xscp[(size_t)n * ngroups * 4 + j * 4];
          int c[4];
          mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
          acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
          acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  }
  if (first) pdl_wait();
  gemv_spec_epilogue<NT, NW, SK>(a, bid, sk, warp, lane, acc);
}


template <int NT, int NW, int SK>
__global__ void __launch_bounds__(NW * 32, GEMV_MB_SPEC(NT, NW, SK)) gemv_q5k_s(MArgs a) {
  const int bid = blockIdx.x, sk = (SK > 1) ? blockIdx.y : 0;
  const void *p0 = a.seg[0].p0, *p1 = a.seg[0].p1, *p2 = a.seg[0].p2, *p3 = a.seg[0].p3; int b0 = a.seg[0].block0;
  if constexpr (SK == 1) {
    if (a.nseg > 1 && bid >= a.seg[1].block0) { p0 = a.seg[1].p0; p1 = a.seg[1].p1; p2 = a.seg[1].p2; p3 = a.seg[1].p3; b0 = a.seg[1].block0; }
    if (a.nseg > 2 && bid >= a.seg[2].block0) { p0 = a.seg[2].p0; p1 = a.seg[2].p1; p2 = a.seg[2].p2; p3 = a.seg[2].p3; b0 = a.seg[2].block0; }
    if (a.nseg > 3 && bid >= a.seg[3].block0) { p0 = a.seg[3].p0; p1 = a.seg[3].p1; p2 = a.seg[3].p2; p3 = a.seg[3].p3; b0 = a.seg[3].block0; }
  }
  const int tile = bid - b0, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nsb = a.K >> 8, ngroups = a.K >> 5;
  const int sb0 = (SK == 1) ? 0 : (sk * nsb) / SK, sb1 = (SK == 1) ? nsb : ((sk + 1) * nsb) / SK;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++) for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  pdl_trigger();
  const uint4* qs = (const uint4*)p0; const uint4* meta = (const uint4*)p1; const uint32_t* dd = (const uint32_t*)p2; const uint32_t* qhp = (const uint32_t*)p3;
  bool first = true;
  const uint2* xB_base = (const uint2*)a.xB + lane;
  const float4* xsc_base = (const float4*)a.xsc + t4;
  for (int sb = sb0 + warp; sb < sb1; sb += NW) {
    const int base = tile * nsb + sb;
    const uint4* qsp = qs + (size_t)base * 128 + lane;
    const uint32_t* qhpp = qhp + (size_t)base * 128 + lane;
    const uint4 mA = ld_cs_u4(meta + base * 16 + g), mB = ld_cs_u4(meta + base * 16 + g + 8);
    const uint32_t uA = ld_cs_u32(dd + base * 16 + g), uB = ld_cs_u32(dd + base * 16 + g + 8);
    const uint2* xBp = xB_base + sb * 256; const float4* xscp = xsc_base + sb * 32;
    if constexpr ((SK >= 2 && NT == 1) || NT >= 4 || (NT == 2 && NW > 4)) {
      uint4 wn = ld_cs_u4(qsp); uint32_t qn = ld_cs_u32(qhpp);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint4 wk = wn; const uint32_t qhk = qn;
        if (k + 1 < 4) { wn = ld_cs_u4(qsp + (k + 1) * 32); qn = ld_cs_u32(qhpp + (k + 1) * 32); }
        const float2 dA = __half22float2(*(const half2*)&uA), dB = __half22float2(*(const half2*)&uB);
#pragma unroll
        for (int hl = 0; hl < 2; hl++) {
          const int j = 2 * k + hl, sh = hl * 4;
          const uint32_t hb = qhk >> (hl * 16);
          const uint32_t a0 = ((wk.x >> sh) & 0x0F0F0F0Fu) | (spread4(hb & 15) << 4);
          const uint32_t a2 = ((wk.y >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 4) & 15) << 4);
          const uint32_t a1 = ((wk.z >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 8) & 15) << 4);
          const uint32_t a3 = ((wk.w >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 12) & 15) << 4);
          const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
          const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint2 b = xBp[(size_t)n * ngroups * 32 + j * 32];
            const float4 xv = xscp[(size_t)n * ngroups * 4 + j * 4];
            int c[4];
            mma_k32(c, a0, a1, a2, a3, b.x, b.y);
            acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
            acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
            acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
            acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
          }
        }
      }
    } else {
      const float2 dA = __half22float2(*(const half2*)&uA), dB = __half22float2(*(const half2*)&uB);
      uint4 w[4]; uint32_t qh[4];
#pragma unroll
      for (int k = 0; k < 4; k++) { w[k] = ld_cs_u4(qsp + k * 32); qh[k] = ld_cs_u32(qhpp + k * 32); }
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int k = j >> 1, hl = j & 1, sh = hl * 4;
        const uint32_t hb = qh[k] >> (hl * 16);
        const uint32_t a0 = ((w[k].x >> sh) & 0x0F0F0F0Fu) | (spread4(hb & 15) << 4);
        const uint32_t a2 = ((w[k].y >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 4) & 15) << 4);
        const uint32_t a1 = ((w[k].z >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 8) & 15) << 4);
        const uint32_t a3 = ((w[k].w >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 12) & 15) << 4);
        const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
        const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = xBp[(size_t)n * ngroups * 32 + j * 32];
          const float4 xv = xscp[(size_t)n * ngroups * 4 + j * 4];
          int c[4];
          mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
          acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
          acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  }
  if (first) pdl_wait();
  gemv_spec_epilogue<NT, NW, SK>(a, bid, sk, warp, lane, acc);
}

template <int NT, int NW, int SK>
__global__ void __launch_bounds__(NW * 32, GEMV_MB_SPEC(NT, NW, SK)) gemv_iq4xs_s(MArgs a) {
  const int bid = blockIdx.x, sk = (SK > 1) ? blockIdx.y : 0;
  const void *p0 = a.seg[0].p0, *p1 = a.seg[0].p1, *p2 = a.seg[0].p2; int b0 = a.seg[0].block0;
  if constexpr (SK == 1) {
    if (a.nseg > 1 && bid >= a.seg[1].block0) { p0 = a.seg[1].p0; p1 = a.seg[1].p1; p2 = a.seg[1].p2; b0 = a.seg[1].block0; }
    if (a.nseg > 2 && bid >= a.seg[2].block0) { p0 = a.seg[2].p0; p1 = a.seg[2].p1; p2 = a.seg[2].p2; b0 = a.seg[2].block0; }
    if (a.nseg > 3 && bid >= a.seg[3].block0) { p0 = a.seg[3].p0; p1 = a.seg[3].p1; p2 = a.seg[3].p2; b0 = a.seg[3].block0; }
  }
  const int tile = bid - b0, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nsb = a.K >> 8, ngroups = a.K >> 5;
  const int sb0 = (SK == 1) ? 0 : (sk * nsb) / SK, sb1 = (SK == 1) ? nsb : ((sk + 1) * nsb) / SK;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++) for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  pdl_trigger();
  const uint4* qs = (const uint4*)p0; const uint2* scp = (const uint2*)p1; const half* dp = (const half*)p2;
  bool first = true;
  const uint2* xB_base = (const uint2*)a.xB + lane;
  const float4* xsc_base = (const float4*)a.xsc + t4;
  for (int sb = sb0 + warp; sb < sb1; sb += NW) {
    const int base = tile * nsb + sb;
    const uint4* qsp = qs + (size_t)base * 128 + lane;
    const uint2 sA = ld_cs_u2(scp + base * 16 + g), sB = ld_cs_u2(scp + base * 16 + g + 8);
    const float dA = __half2float(__ldg(dp + base * 16 + g)), dB = __half2float(__ldg(dp + base * 16 + g + 8));
    const uint32_t sA4[2] = {sA.x, sA.y}, sB4[2] = {sB.x, sB.y};
    const uint2* xBp = xB_base + sb * 256; const float4* xscp = xsc_base + sb * 32;
    if constexpr ((SK == 1 && NT == 1) || (NT == 2 && NW <= 4)) {
      uint4 w[4];
#pragma unroll
      for (int q = 0; q < 4; q++) w[q] = ld_cs_u4(qsp + q * 32);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t wg = (j & 1) ? w[j >> 1].z : w[j >> 1].x, wg8 = (j & 1) ? w[j >> 1].w : w[j >> 1].y;
        const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
        const float Af = dA * (float)(int8_t)(sA4[j >> 2] >> ((j & 3) * 8)), Ag = dB * (float)(int8_t)(sB4[j >> 2] >> ((j & 3) * 8));
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = xBp[(size_t)n * ngroups * 32 + j * 32];
          const float4 xv = xscp[(size_t)n * ngroups * 4 + j * 4];
          int c[4];
          mma_k32_s8(c, (uint32_t)av.x, (uint32_t)bv.x, (uint32_t)av.y, (uint32_t)bv.y, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0];
          acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2];
          acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    } else {
      uint4 wn = ld_cs_u4(qsp);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const uint4 wq = wn;
        if (q + 1 < 4) wn = ld_cs_u4(qsp + (q + 1) * 32);
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const int j = 2 * q + p;
          const uint32_t wg = p ? wq.z : wq.x, wg8 = p ? wq.w : wq.y;
          const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
          const float Af = dA * (float)(int8_t)(sA4[j >> 2] >> ((j & 3) * 8)), Ag = dB * (float)(int8_t)(sB4[j >> 2] >> ((j & 3) * 8));
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint2 b = xBp[(size_t)n * ngroups * 32 + j * 32];
            const float4 xv = xscp[(size_t)n * ngroups * 4 + j * 4];
            int c[4];
            mma_k32_s8(c, (uint32_t)av.x, (uint32_t)bv.x, (uint32_t)av.y, (uint32_t)bv.y, b.x, b.y);
            acc[n][0] += xv.x * Af * (float)c[0];
            acc[n][1] += xv.z * Af * (float)c[1];
            acc[n][2] += xv.x * Ag * (float)c[2];
            acc[n][3] += xv.z * Ag * (float)c[3];
          }
        }
      }
    }
  }
  if (first) pdl_wait();
  gemv_spec_epilogue<NT, NW, SK>(a, bid, sk, warp, lane, acc);
}

template <int NT, int NW, int SK>
__global__ void __launch_bounds__(NW * 32, GEMV_MB_SPEC(NT, NW, SK)) gemv_iq4nl_s(MArgs a) {
  const int bid = blockIdx.x, sk = (SK > 1) ? blockIdx.y : 0;
  const void *p0 = a.seg[0].p0, *p1 = a.seg[0].p1; int b0 = a.seg[0].block0;
  if constexpr (SK == 1) {
    if (a.nseg > 1 && bid >= a.seg[1].block0) { p0 = a.seg[1].p0; p1 = a.seg[1].p1; b0 = a.seg[1].block0; }
    if (a.nseg > 2 && bid >= a.seg[2].block0) { p0 = a.seg[2].p0; p1 = a.seg[2].p1; b0 = a.seg[2].block0; }
    if (a.nseg > 3 && bid >= a.seg[3].block0) { p0 = a.seg[3].p0; p1 = a.seg[3].p1; b0 = a.seg[3].block0; }
  }
  const int tile = bid - b0, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nsb = a.K >> 8, ngroups = a.K >> 5;
  const int sb0 = (SK == 1) ? 0 : (sk * nsb) / SK, sb1 = (SK == 1) ? nsb : ((sk + 1) * nsb) / SK;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++) for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  pdl_trigger();
  const uint4* qs = (const uint4*)p0; const uint4* dp = (const uint4*)p1;
  bool first = true;
  const uint2* xB_base = (const uint2*)a.xB + lane;
  const float4* xsc_base = (const float4*)a.xsc + t4;
  for (int sb = sb0 + warp; sb < sb1; sb += NW) {
    const int base = tile * nsb + sb;
    const uint4* qsp = qs + (size_t)base * 128 + lane;
    const uint4 dA = ld_cs_u4(dp + base * 16 + g), dB = ld_cs_u4(dp + base * 16 + g + 8);
    const uint2* xBp = xB_base + sb * 256; const float4* xscp = xsc_base + sb * 32;
    uint4 w4[4], wn;
    if constexpr ((SK == 1 && NT == 1) || (NT == 2 && NW <= 4)) {
#pragma unroll
      for (int q = 0; q < 4; q++) w4[q] = ld_cs_u4(qsp + q * 32);
    } else {
      wn = ld_cs_u4(qsp);
    }
    if (first) { pdl_wait(); first = false; }
#pragma unroll
    for (int q = 0; q < 4; q++) {
      uint4 wq;
      if constexpr ((SK == 1 && NT == 1) || (NT == 2 && NW <= 4)) { wq = w4[q]; }
      else { wq = wn; if (q + 1 < 4) wn = ld_cs_u4(qsp + (q + 1) * 32); }
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const int j = 2 * q + p;
        const uint32_t wg = p ? wq.z : wq.x, wg8 = p ? wq.w : wq.y;
        const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
        const float Af = sel_f16(dA, j), Ag = sel_f16(dB, j);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = xBp[(size_t)n * ngroups * 32 + j * 32];
          const float4 xv = xscp[(size_t)n * ngroups * 4 + j * 4];
          int c[4];
          mma_k32_s8(c, (uint32_t)av.x, (uint32_t)bv.x, (uint32_t)av.y, (uint32_t)bv.y, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0];
          acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2];
          acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    }
  }
  if (first) pdl_wait();
  gemv_spec_epilogue<NT, NW, SK>(a, bid, sk, warp, lane, acc);
}

template <int NT, int NW, int SK>
__global__ void __launch_bounds__(NW * 32, GEMV_MB_SPEC(NT, NW, SK)) gemv_q6k_s(MArgs a) {
  const int bid = blockIdx.x, sk = (SK > 1) ? blockIdx.y : 0;
  const void *p0 = a.seg[0].p0, *p1 = a.seg[0].p1, *p2 = a.seg[0].p2, *p3 = a.seg[0].p3; int b0 = a.seg[0].block0;
  if constexpr (SK == 1) {
    if (a.nseg > 1 && bid >= a.seg[1].block0) { p0 = a.seg[1].p0; p1 = a.seg[1].p1; p2 = a.seg[1].p2; p3 = a.seg[1].p3; b0 = a.seg[1].block0; }
    if (a.nseg > 2 && bid >= a.seg[2].block0) { p0 = a.seg[2].p0; p1 = a.seg[2].p1; p2 = a.seg[2].p2; p3 = a.seg[2].p3; b0 = a.seg[2].block0; }
    if (a.nseg > 3 && bid >= a.seg[3].block0) { p0 = a.seg[3].p0; p1 = a.seg[3].p1; p2 = a.seg[3].p2; p3 = a.seg[3].p3; b0 = a.seg[3].block0; }
  }
  const int tile = bid - b0, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nsb = a.K >> 8, ngroups = a.K >> 5;
  const int sb0 = (SK == 1) ? 0 : (sk * nsb) / SK, sb1 = (SK == 1) ? nsb : ((sk + 1) * nsb) / SK;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++) for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  pdl_trigger();
  const uint4* ql = (const uint4*)p0; const uint2* qh = (const uint2*)p1; const uint4* scp = (const uint4*)p2; const half* dp = (const half*)p3;
  bool first = true;
  const uint32_t* xB_base = (const uint32_t*)a.xB + lane * 2;
  const float4* xsc_base = (const float4*)a.xsc + t4;
  for (int sb = sb0 + warp; sb < sb1; sb += NW) {
    const int base = tile * nsb + sb;
    const uint4* qlp = ql + (size_t)base * 128 + lane;
    const uint2* qhp = qh + (size_t)base * 128 + lane;
    const uint4 sG = ld_cs_u4(scp + base * 16 + g), sG8 = ld_cs_u4(scp + base * 16 + g + 8);
    const float dG = __half2float(__ldg(dp + base * 16 + g)), dG8 = __half2float(__ldg(dp + base * 16 + g + 8));
    const uint32_t* xBp = xB_base + sb * 512; const float4* xscp = xsc_base + sb * 32;
    uint4 Wp = ld_cs_u4(qlp); uint2 Hp = ld_cs_u2(qhp);
    if (first) { pdl_wait(); first = false; }
#pragma unroll
    for (int q4 = 0; q4 < 4; q4++) {
      const uint4 W = Wp; const uint2 H = Hp;
      if (q4 + 1 < 4) { Wp = ld_cs_u4(qlp + (q4 + 1) * 32); Hp = ld_cs_u2(qhp + (q4 + 1) * 32); }
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int st = q4 * 4 + u;
        const uint32_t a0 = unpack6(u, W.x, W.y, H.x), a1 = unpack6(u, W.z, W.w, H.y);
        const float Rg = dG * (float)(int8_t)sel_byte(sG, st), Rg8 = dG8 * (float)(int8_t)sel_byte(sG8, st);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint32_t b = (NT == 1) ? xBp[(st >> 1) * 64 + (st & 1)] : *((const uint32_t*)a.xB + (((size_t)n * ngroups + sb * 8 + (st >> 1)) * 32 + lane) * 2 + (st & 1));
          const float4 xv = (NT == 1) ? xscp[(st >> 1) * 4] : *((const float4*)a.xsc + ((size_t)n * ngroups + sb * 8 + (st >> 1)) * 4 + t4);
          int c[4];
          mma_k16(c, a0, a1, b);
          acc[n][0] += xv.x * Rg * (float)c[0];
          acc[n][1] += xv.z * Rg * (float)c[1];
          acc[n][2] += xv.x * Rg8 * (float)c[2];
          acc[n][3] += xv.z * Rg8 * (float)c[3];
        }
      }
    }
  }
  if (first) pdl_wait();
  gemv_spec_epilogue<NT, NW, SK>(a, bid, sk, warp, lane, acc);
}

template <int NT, int NW, int SK>
__global__ void __launch_bounds__(NW * 32, GEMV_MB_SPEC(NT, NW, SK)) gemv_q80_s(MArgs a) {
  const int bid = blockIdx.x, sk = (SK > 1) ? blockIdx.y : 0;
  const void *p0 = a.seg[0].p0, *p1 = a.seg[0].p1; int b0 = a.seg[0].block0;
  if constexpr (SK == 1) {
    if (a.nseg > 1 && bid >= a.seg[1].block0) { p0 = a.seg[1].p0; p1 = a.seg[1].p1; b0 = a.seg[1].block0; }
    if (a.nseg > 2 && bid >= a.seg[2].block0) { p0 = a.seg[2].p0; p1 = a.seg[2].p1; b0 = a.seg[2].block0; }
    if (a.nseg > 3 && bid >= a.seg[3].block0) { p0 = a.seg[3].p0; p1 = a.seg[3].p1; b0 = a.seg[3].block0; }
  }
  const int tile = bid - b0, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nsb = a.K >> 8, ngroups = a.K >> 5;
  const int sb0 = (SK == 1) ? 0 : (sk * nsb) / SK, sb1 = (SK == 1) ? nsb : ((sk + 1) * nsb) / SK;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++) for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  pdl_trigger();
  const uint4* wq = (const uint4*)p0; const uint4* dp = (const uint4*)p1;
  bool first = true;
  const uint2* xB_base = (const uint2*)a.xB + lane;
  const float4* xsc_base = (const float4*)a.xsc + t4;
  for (int sb = sb0 + warp; sb < sb1; sb += NW) {
    const int base = tile * nsb + sb;
    const uint4* wqp = wq + (size_t)base * 256 + lane;
    const uint4 dAv = ld_cs_u4(dp + base * 16 + g), dBv = ld_cs_u4(dp + base * 16 + g + 8);
    const uint2* xBp = xB_base + sb * 256; const float4* xscp = xsc_base + sb * 32;
    if constexpr ((SK >= 2 && NT == 1) || NT >= 4 || (NT == 2 && NW > 4)) {
      uint4 wn = ld_cs_u4(wqp);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint4 wj = wn;
        if (j + 1 < 8) wn = ld_cs_u4(wqp + (j + 1) * 32);
        const float Af = sel_f16(dAv, j), Ag = sel_f16(dBv, j);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = xBp[(size_t)n * ngroups * 32 + j * 32];
          const float4 xv = xscp[(size_t)n * ngroups * 4 + j * 4];
          int c[4];
          mma_k32_s8(c, wj.x, wj.z, wj.y, wj.w, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0];
          acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2];
          acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    } else {
      uint4 W0[4];
#pragma unroll
      for (int j = 0; j < 4; j++) W0[j] = ld_cs_u4(wqp + j * 32);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint4 U[4];
#pragma unroll
        for (int j = 0; j < 4; j++) U[j] = (h == 0) ? W0[j] : ld_cs_u4(wqp + (4 + j) * 32);
#pragma unroll
        for (int j2 = 0; j2 < 4; j2++) {
          const int j = h * 4 + j2;
          const float Af = sel_f16(dAv, j), Ag = sel_f16(dBv, j);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint2 b = xBp[(size_t)n * ngroups * 32 + j * 32];
            const float4 xv = xscp[(size_t)n * ngroups * 4 + j * 4];
            int c[4];
            mma_k32_s8(c, U[j2].x, U[j2].z, U[j2].y, U[j2].w, b.x, b.y);
            acc[n][0] += xv.x * Af * (float)c[0];
            acc[n][1] += xv.z * Af * (float)c[1];
            acc[n][2] += xv.x * Ag * (float)c[2];
            acc[n][3] += xv.z * Ag * (float)c[3];
          }
        }
      }
    }
  }
  if (first) pdl_wait();
  gemv_spec_epilogue<NT, NW, SK>(a, bid, sk, warp, lane, acc);
}

template <int SK>
__global__ void __launch_bounds__(256) gemv_sk_reduce(const float* __restrict__ in, float* __restrict__ out, int N, int ldo, int R, int mode) {
  pdl_trigger(); pdl_wait();
  const int i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  if (i >= N) return;
  float v = 0.f;
#pragma unroll
  for (int sk = 0; sk < SK; sk++) v += in[((size_t)sk * R + r) * N + i];
  float* o = out + (size_t)r * ldo + i;
  if (mode == 0) *o = v; else *o += v;
}

// High-occupancy mixed-format GEMV (NW=2 or NW=4). Identical NW reduction order to gemv_mma<NT, NW>.

template <int NT = 1, int MINB = (NT == 1 ? 8 : 4), int NW = 4, bool HAS_Q6K = true>
__global__ void __launch_bounds__(NW * 32, MINB) gemv_mma_w8(MArgs a) {
  constexpr bool PREF4 = ((NT == 1) && (NW == 2 ? MINB <= 12 : MINB <= 6)) || ((NT == 2) && (NW == 4) && (MINB <= 4));
  const int bid = blockIdx.x;
  int si = 0; if (a.nseg > 1 && bid >= a.seg[1].block0) si = 1; if (a.nseg > 2 && bid >= a.seg[2].block0) si = 2; if (a.nseg > 3 && bid >= a.seg[3].block0) si = 3;
  const MSeg& s = a.seg[si];
  const int tile = bid - s.block0, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nsb = a.K >> 8, ngroups = a.K >> 5;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++) { acc[n][0] = 0.f; acc[n][1] = 0.f; acc[n][2] = 0.f; acc[n][3] = 0.f; }
  pdl_trigger();
  bool first = true;
  if (s.fmt == F_Q4K) {
    const uint4* qs = (const uint4*)s.p0; const uint4* meta = (const uint4*)s.p1; const uint32_t* dd = (const uint32_t*)s.p2;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 mA = ld_cs_u4(meta + base * 16 + g), mB = ld_cs_u4(meta + base * 16 + g + 8);
      const uint32_t uA = ld_cs_u32(dd + base * 16 + g), uB = ld_cs_u32(dd + base * 16 + g + 8);
      uint4 w4[4], wn;
      if constexpr (PREF4) {
        const uint4* qsp = qs + base * 128 + lane;
#pragma unroll
        for (int k = 0; k < 4; k++) w4[k] = ld_cs_u4(qsp + k * 32);
      } else {
        wn = ld_cs_u4(qs + base * 128 + lane);
      }
      if (first) { pdl_wait(); first = false; }
      const uint2* xBp = (PREF4 && NT == 1) ? ((const uint2*)a.xB + sb * 256 + lane) : nullptr;
      const float4* xscp = (PREF4 && NT == 1) ? ((const float4*)a.xsc + sb * 32 + t4) : nullptr;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        uint4 wk;
        if constexpr (PREF4) { wk = w4[k]; }
        else { wk = wn; if (k + 1 < 4) wn = ld_cs_u4(qs + base * 128 + (k + 1) * 32 + lane); }
        const float2 dA = __half22float2(*(const half2*)&uA), dB = __half22float2(*(const half2*)&uB);
#pragma unroll
        for (int hl = 0; hl < 2; hl++) {
          const int j = 2 * k + hl, sh = hl * 4;
          const uint32_t a0 = (wk.x >> sh) & 0x0F0F0F0Fu, a2 = (wk.y >> sh) & 0x0F0F0F0Fu, a1 = (wk.z >> sh) & 0x0F0F0F0Fu, a3 = (wk.w >> sh) & 0x0F0F0F0Fu;
          const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
          const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
          const int group = sb * 8 + j;
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint2 b = (PREF4 && NT == 1) ? xBp[j * 32] : *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
            const float4 xv = (PREF4 && NT == 1) ? xscp[j * 4] : *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
            int c[4]; mma_k32(c, a0, a1, a2, a3, b.x, b.y);
            acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y); acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
            acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y); acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
          }
        }
      }
    }
  } else if (s.fmt == F_Q5K) {
    const uint4* qs = (const uint4*)s.p0; const uint4* meta = (const uint4*)s.p1; const uint32_t* dd = (const uint32_t*)s.p2; const uint32_t* qhp = (const uint32_t*)s.p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 mA = ld_cs_u4(meta + base * 16 + g), mB = ld_cs_u4(meta + base * 16 + g + 8);
      const uint32_t uA = ld_cs_u32(dd + base * 16 + g), uB = ld_cs_u32(dd + base * 16 + g + 8);
      uint4 w4[4], wn; uint32_t qn;
      if constexpr (PREF4 && NT == 1) {
#pragma unroll
        for (int k = 0; k < 4; k++) w4[k] = ld_cs_u4(qs + base * 128 + k * 32 + lane);
        qn = ld_cs_u32(qhp + base * 128 + lane);
      } else {
        wn = ld_cs_u4(qs + base * 128 + lane); qn = ld_cs_u32(qhp + base * 128 + lane);
      }
      if (first) { pdl_wait(); first = false; }
      const uint2* xBp = (PREF4 && NT == 1) ? ((const uint2*)a.xB + sb * 256 + lane) : nullptr;
      const float4* xscp = (PREF4 && NT == 1) ? ((const float4*)a.xsc + sb * 32 + t4) : nullptr;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        uint4 wk; uint32_t qhk = qn;
        if (k + 1 < 4) qn = ld_cs_u32(qhp + base * 128 + (k + 1) * 32 + lane);
        if constexpr (PREF4 && NT == 1) { wk = w4[k]; }
        else { wk = wn; if (k + 1 < 4) wn = ld_cs_u4(qs + base * 128 + (k + 1) * 32 + lane); }
        const float2 dA = __half22float2(*(const half2*)&uA), dB = __half22float2(*(const half2*)&uB);
#pragma unroll
        for (int hl = 0; hl < 2; hl++) {
          const int j = 2 * k + hl, sh = hl * 4;
          const uint32_t hb = qhk >> (hl * 16);
          const uint32_t a0 = ((wk.x >> sh) & 0x0F0F0F0Fu) | (spread4(hb & 15) << 4);
          const uint32_t a2 = ((wk.y >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 4) & 15) << 4);
          const uint32_t a1 = ((wk.z >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 8) & 15) << 4);
          const uint32_t a3 = ((wk.w >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 12) & 15) << 4);
          const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
          const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
          const int group = sb * 8 + j;
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint2 b = (PREF4 && NT == 1) ? xBp[j * 32] : *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
            const float4 xv = (PREF4 && NT == 1) ? xscp[j * 4] : *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
            int c[4]; mma_k32(c, a0, a1, a2, a3, b.x, b.y);
            acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y); acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
            acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y); acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
          }
        }
      }
    }
  } else if (s.fmt == F_IQ4XS) {
    const uint4* qs = (const uint4*)s.p0; const uint2* scp = (const uint2*)s.p1; const half* dp = (const half*)s.p2;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint2 sA = ld_cs_u2(scp + base * 16 + g), sB = ld_cs_u2(scp + base * 16 + g + 8);
      const float dA = __half2float(__ldg(dp + base * 16 + g)), dB = __half2float(__ldg(dp + base * 16 + g + 8));
      uint4 w4[4], wn;
      if constexpr (PREF4) {
#pragma unroll
        for (int q = 0; q < 4; q++) w4[q] = ld_cs_u4(qs + (base * 4 + q) * 32 + lane);
      } else {
        wn = ld_cs_u4(qs + (base * 4) * 32 + lane);
      }
      if (first) { pdl_wait(); first = false; }
      const uint32_t sA4[2] = {sA.x, sA.y}, sB4[2] = {sB.x, sB.y};
      const uint2* xBp = (PREF4 && NT == 1) ? ((const uint2*)a.xB + sb * 256 + lane) : nullptr;
      const float4* xscp = (PREF4 && NT == 1) ? ((const float4*)a.xsc + sb * 32 + t4) : nullptr;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        uint4 wq;
        if constexpr (PREF4) { wq = w4[q]; }
        else { wq = wn; if (q + 1 < 4) wn = ld_cs_u4(qs + (base * 4 + q + 1) * 32 + lane); }
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const int j = 2 * q + p;
          const uint32_t wg = p ? wq.z : wq.x, wg8 = p ? wq.w : wq.y;
          const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
          const float Af = dA * (float)(int8_t)(sA4[j >> 2] >> ((j & 3) * 8)), Ag = dB * (float)(int8_t)(sB4[j >> 2] >> ((j & 3) * 8));
          const int group = sb * 8 + j;
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint2 b = (PREF4 && NT == 1) ? xBp[j * 32] : *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
            const float4 xv = (PREF4 && NT == 1) ? xscp[j * 4] : *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
            int c[4]; mma_k32_s8(c, (uint32_t)av.x, (uint32_t)bv.x, (uint32_t)av.y, (uint32_t)bv.y, b.x, b.y);
            acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
            acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
          }
        }
      }
    }
  } else if (s.fmt == F_IQ4NL) {
    const uint4* qs = (const uint4*)s.p0; const uint4* dp = (const uint4*)s.p1;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 dA = ld_cs_u4(dp + base * 16 + g), dB = ld_cs_u4(dp + base * 16 + g + 8);
      uint4 wn = ld_cs_u4(qs + (base * 4) * 32 + lane);
      if (first) { pdl_wait(); first = false; }
      const uint2* xBp = (PREF4 && NT == 1) ? ((const uint2*)a.xB + sb * 256 + lane) : nullptr;
      const float4* xscp = (PREF4 && NT == 1) ? ((const float4*)a.xsc + sb * 32 + t4) : nullptr;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const uint4 wq = wn;
        if (q + 1 < 4) wn = ld_cs_u4(qs + (base * 4 + q + 1) * 32 + lane);
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const int j = 2 * q + p;
          const uint32_t wg = p ? wq.z : wq.x, wg8 = p ? wq.w : wq.y;
          const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
          const float Af = sel_f16(dA, j), Ag = sel_f16(dB, j);
          const int group = sb * 8 + j;
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint2 b = (PREF4 && NT == 1) ? xBp[j * 32] : *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
            const float4 xv = (PREF4 && NT == 1) ? xscp[j * 4] : *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
            int c[4]; mma_k32_s8(c, (uint32_t)av.x, (uint32_t)bv.x, (uint32_t)av.y, (uint32_t)bv.y, b.x, b.y);
            acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
            acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
          }
        }
      }
    }
  } else if (HAS_Q6K && s.fmt == F_Q6K) {
    const uint4* ql = (const uint4*)s.p0; const uint2* qh = (const uint2*)s.p1; const uint4* scp = (const uint4*)s.p2; const half* dp = (const half*)s.p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = ld_cs_u4(scp + base * 16 + g), sG8 = ld_cs_u4(scp + base * 16 + g + 8);
      const float dG = __half2float(__ldg(dp + base * 16 + g)), dG8 = __half2float(__ldg(dp + base * 16 + g + 8));
      uint4 Wp = ld_cs_u4(ql + (base * 4) * 32 + lane); uint2 Hp = ld_cs_u2(qh + (base * 4) * 32 + lane);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const uint4 W = q4 == 0 ? Wp : ld_cs_u4(ql + (base * 4 + q4) * 32 + lane);
        const uint2 H = q4 == 0 ? Hp : ld_cs_u2(qh + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int st = q4 * 4 + u;
          const uint32_t a0 = unpack6(u, W.x, W.y, H.x), a1 = unpack6(u, W.z, W.w, H.y);
          const float Rg = dG * (float)(int8_t)sel_byte(sG, st), Rg8 = dG8 * (float)(int8_t)sel_byte(sG8, st);
          const int group = sb * 8 + (st >> 1);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint32_t b = *((const uint32_t*)a.xB + (((size_t)n * ngroups + group) * 32 + lane) * 2 + (st & 1));
            const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
            int c[4]; mma_k16(c, a0, a1, b);
            acc[n][0] += xv.x * Rg * (float)c[0]; acc[n][1] += xv.z * Rg * (float)c[1];
            acc[n][2] += xv.x * Rg8 * (float)c[2]; acc[n][3] += xv.z * Rg8 * (float)c[3];
          }
        }
      }
    }
  } else if (s.fmt == F_Q80) {
    const uint4* wq = (const uint4*)s.p0; const uint4* dh = (const uint4*)s.p1;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 dA = ld_cs_u4(dh + base * 16 + g), dB = ld_cs_u4(dh + base * 16 + g + 8);
      uint4 W0[4], Wp;
      if constexpr (PREF4 && NT == 1) {
#pragma unroll
        for (int j = 0; j < 4; j++) W0[j] = ld_cs_u4(wq + (base * 8 + j) * 32 + lane);
      } else {
        Wp = ld_cs_u4(wq + (base * 8) * 32 + lane);
      }
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        uint4 W;
        if constexpr (PREF4 && NT == 1) { W = (j < 4) ? W0[j] : ld_cs_u4(wq + (base * 8 + j) * 32 + lane); }
        else { W = Wp; if (j + 1 < 8) Wp = ld_cs_u4(wq + (base * 8 + j + 1) * 32 + lane); }
        const float Af = sel_f16(dA, j), Ag = sel_f16(dB, j);
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)a.xB + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)a.xsc + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4]; mma_k32_s8(c, W.x, W.z, W.y, W.w, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    }
  }
  if (first) pdl_wait();
  gemv_spec_epilogue<NT, NW, 1>(a, bid, 0, warp, lane, acc);
}

