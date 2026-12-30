#pragma once
// ================================================================== dequantization of the repacked tiles to row-major fp16 (for the large-batch prefill path)
// one warp per (16-row tile, 256-column superblock); the lane (g, t4) expands exactly the fragment elements the GEMV kernels feed to the tensor cores
__device__ __forceinline__ void st4h(half* p, float a, float b, float c, float d) {
  __half2 lo = __floats2half2_rn(a, b), hi = __floats2half2_rn(c, d); uint2 u; u.x = *(uint32_t*)&lo; u.y = *(uint32_t*)&hi; *(uint2*)p = u;
}
__global__ void deq_q4k(const uint4* qs, const uint4* meta, const uint32_t* dd, const uint32_t* qhp, half* out, int K, int nsb, int has_qh) {
  const int tile = blockIdx.x, sb = blockIdx.y, lane = threadIdx.x, g = lane >> 2, t4 = lane & 3;
  const size_t base = (size_t)tile * nsb + sb;
  uint4 w[4]; uint32_t qh[4] = {0, 0, 0, 0};
  for (int k = 0; k < 4; k++) { w[k] = qs[base * 128 + k * 32 + lane]; if (has_qh) qh[k] = qhp[base * 128 + k * 32 + lane]; }
  const uint4 mA = meta[base * 16 + g], mB = meta[base * 16 + g + 8];
  const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
  for (int j = 0; j < 8; j++) {
    const int k = j >> 1, hl = j & 1, sh = hl * 4;
    for (int rs = 0; rs < 2; rs++) {
      const uint4& mm = rs ? mB : mA; const float2 dv = rs ? dB : dA;
      const float Af = dv.x * (float)sel_byte(mm, j), Bf = dv.y * (float)sel_byte(mm, 8 + j);
      for (int kh = 0; kh < 2; kh++) {
        const uint32_t word = rs ? (kh ? w[k].w : w[k].z) : (kh ? w[k].y : w[k].x);
        const uint32_t nib = has_qh ? ((qh[k] >> (4 * (hl * 4 + rs * 2 + kh))) & 15) : 0;
        float v[4];
        for (int i = 0; i < 4; i++) { const int q = ((word >> (sh + 8 * i)) & 15) | (((nib >> i) & 1) << 4); v[i] = Af * q - Bf; }
        st4h(out + (size_t)(tile * 16 + g + 8 * rs) * K + sb * 256 + j * 32 + kh * 16 + t4 * 4, v[0], v[1], v[2], v[3]);
      }
    }
  }
}
__global__ void deq_q80(const uint4* wq, const uint4* dp, half* out, int K, int nsb) {
  const int tile = blockIdx.x, sb = blockIdx.y, lane = threadIdx.x, g = lane >> 2, t4 = lane & 3;
  const size_t base = (size_t)tile * nsb + sb;
  const uint4 dAv = dp[base * 16 + g], dBv = dp[base * 16 + g + 8];
  const uint32_t dA4[4] = {dAv.x, dAv.y, dAv.z, dAv.w}, dB4[4] = {dBv.x, dBv.y, dBv.z, dBv.w};
  for (int j = 0; j < 8; j++) {
    const uint4 W = wq[(base * 8 + j) * 32 + lane];
    for (int rs = 0; rs < 2; rs++) {
      const uint32_t* d4 = rs ? dB4 : dA4; const float d = __half2float(__ushort_as_half((unsigned short)(d4[j >> 1] >> ((j & 1) * 16))));
      for (int kh = 0; kh < 2; kh++) {
        const uint32_t word = rs ? (kh ? W.w : W.z) : (kh ? W.y : W.x);
        st4h(out + (size_t)(tile * 16 + g + 8 * rs) * K + sb * 256 + j * 32 + kh * 16 + t4 * 4,
             d * (float)(int8_t)(word), d * (float)(int8_t)(word >> 8), d * (float)(int8_t)(word >> 16), d * (float)(int8_t)(word >> 24));
      }
    }
  }
}
__global__ void deq_iq4xs(const uint4* qs, const uint2* scp, const half* dp, half* out, int K, int nsb) {
  const int tile = blockIdx.x, sb = blockIdx.y, lane = threadIdx.x, g = lane >> 2, t4 = lane & 3;
  const size_t base = (size_t)tile * nsb + sb;
  uint4 w[4]; for (int q = 0; q < 4; q++) w[q] = qs[(base * 4 + q) * 32 + lane];
  const uint2 sA = scp[base * 16 + g], sB = scp[base * 16 + g + 8];
  const float dA = __half2float(dp[base * 16 + g]), dB = __half2float(dp[base * 16 + g + 8]);
  const uint32_t sA4[2] = {sA.x, sA.y}, sB4[2] = {sB.x, sB.y};
  for (int j = 0; j < 8; j++) {
    const uint32_t wg = (j & 1) ? w[j >> 1].z : w[j >> 1].x, wg8 = (j & 1) ? w[j >> 1].w : w[j >> 1].y;
    const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
    for (int rs = 0; rs < 2; rs++) {
      const float Af = (rs ? dB : dA) * (float)(int8_t)((rs ? sB4 : sA4)[j >> 2] >> ((j & 3) * 8));
      const int2 v = rs ? bv : av;
      for (int kh = 0; kh < 2; kh++) {
        const uint32_t word = (uint32_t)(kh ? v.y : v.x);
        st4h(out + (size_t)(tile * 16 + g + 8 * rs) * K + sb * 256 + j * 32 + kh * 16 + t4 * 4,
             Af * (float)(int8_t)(word), Af * (float)(int8_t)(word >> 8), Af * (float)(int8_t)(word >> 16), Af * (float)(int8_t)(word >> 24));
      }
    }
  }
}
__global__ void deq_q6k(const uint4* ql, const uint2* qh, const uint4* scp, const half* dp, half* out, int K, int nsb) {
  const int tile = blockIdx.x, sb = blockIdx.y, lane = threadIdx.x, g = lane >> 2, t4 = lane & 3;
  const size_t base = (size_t)tile * nsb + sb;
  const uint4 sG = scp[base * 16 + g], sG8 = scp[base * 16 + g + 8];
  const float dG = __half2float(dp[base * 16 + g]), dG8 = __half2float(dp[base * 16 + g + 8]);
  for (int q4 = 0; q4 < 4; q4++) {
    const uint4 W = ql[(base * 4 + q4) * 32 + lane]; const uint2 H = qh[(base * 4 + q4) * 32 + lane];
    for (int u = 0; u < 4; u++) {
      const int st = q4 * 4 + u;
      for (int rs = 0; rs < 2; rs++) {
        const uint32_t a = rs ? unpack6(u, W.z, W.w, H.y) : unpack6(u, W.x, W.y, H.x);
        const float R = (rs ? dG8 : dG) * (float)(int8_t)sel_byte(rs ? sG8 : sG, st);
        st4h(out + (size_t)(tile * 16 + g + 8 * rs) * K + sb * 256 + st * 16 + t4 * 4, R * (float)(int8_t)(a), R * (float)(int8_t)(a >> 8), R * (float)(int8_t)(a >> 16), R * (float)(int8_t)(a >> 24));
      }
    }
  }
}


__global__ void deq_nvfp4(const uint4* qs, const uint4* dp, half* out, int K, int nsb, float scale) {
  const int tile = blockIdx.x, sb = blockIdx.y, lane = threadIdx.x, g = lane >> 2, t4 = lane & 3;
  const size_t base = (size_t)tile * nsb + sb;
  const uint4 sG = dp[base * 16 + g], sG8 = dp[base * 16 + g + 8];
  for (int q4 = 0; q4 < 4; q4++) {
    const uint4 W = qs[(base * 4 + q4) * 32 + lane];
    for (int up = 0; up < 2; up++) {
      const int2 av = tab16_nvfp4(up ? W.z : W.x), bv = tab16_nvfp4(up ? W.w : W.y);
      for (int hl = 0; hl < 2; hl++) {
        const int st = q4 * 4 + up * 2 + hl;
        for (int rs = 0; rs < 2; rs++) {
          const uint32_t a = (uint32_t)(rs ? (hl ? bv.y : bv.x) : (hl ? av.y : av.x));
          const float R = scale * ue4m3_f((uint8_t)sel_byte(rs ? sG8 : sG, st));
          st4h(out + (size_t)(tile * 16 + g + 8 * rs) * K + sb * 256 + st * 16 + t4 * 4,
               R * (float)(int8_t)(a), R * (float)(int8_t)(a >> 8), R * (float)(int8_t)(a >> 16), R * (float)(int8_t)(a >> 24));
        }
      }
    }
  }
}

__global__ void deq_iq4nl(const uint4* qs, const uint4* dp, half* out, int K, int nsb) {
  const int tile = blockIdx.x, sb = blockIdx.y, lane = threadIdx.x, g = lane >> 2, t4 = lane & 3;
  const size_t base = (size_t)tile * nsb + sb;
  uint4 w[4]; for (int q = 0; q < 4; q++) w[q] = qs[(base * 4 + q) * 32 + lane];
  const uint4 dAv = dp[base * 16 + g], dBv = dp[base * 16 + g + 8];
  const uint32_t dA4[4] = {dAv.x, dAv.y, dAv.z, dAv.w}, dB4[4] = {dBv.x, dBv.y, dBv.z, dBv.w};
  for (int j = 0; j < 8; j++) {
    const uint32_t wg = (j & 1) ? w[j >> 1].z : w[j >> 1].x, wg8 = (j & 1) ? w[j >> 1].w : w[j >> 1].y;
    const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
    for (int rs = 0; rs < 2; rs++) {
      const uint32_t* d4 = rs ? dB4 : dA4;
      const float Af = __half2float(__ushort_as_half((unsigned short)(d4[j >> 1] >> ((j & 1) * 16))));
      const int2 v = rs ? bv : av;
      for (int kh = 0; kh < 2; kh++) {
        const uint32_t word = (uint32_t)(kh ? v.y : v.x);
        st4h(out + (size_t)(tile * 16 + g + 8 * rs) * K + sb * 256 + j * 32 + kh * 16 + t4 * 4,
             Af * (float)(int8_t)(word), Af * (float)(int8_t)(word >> 8), Af * (float)(int8_t)(word >> 16), Af * (float)(int8_t)(word >> 24));
      }
    }
  }
}
