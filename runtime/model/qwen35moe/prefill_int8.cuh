#pragma once
// MoE prefill option GGUFLASH_PF_INT8_MOE=1: the routed experts run on the int8 tensor-core arithmetic of the decode engine (gemv_mma_g, copied as gemv_mma_p,
// and an optimised bit-identical variant gemv_mma_q) with a device-side tile schedule (no host synchronization), and the router uses decode's exact fp32 arithmetic
// (pf_router, bit-identical to dense_f32). The routed-expert FFN is then bit-identical to the decode path given identical inputs (fp16 attention, dense GEMMs and the
// shared expert of the prefill are unchanged). Slower than the fused fp16 expert GEMMs; off by default. GGUFLASH_PF_ROUTER=exact|decode|cublas, GGUFLASH_PF_PROF=1.

#ifndef PF_NT
#define PF_NT 4
#endif
#ifndef PF_MINB
#define PF_MINB 3
#endif
constexpr int PF_COLS = 8 * PF_NT;
// ================================================================== prefill expert FFN on the int8 decode path, scheduled on the device
// Tile schedule: expert e with cnt[e] routes gets ceil(cnt/PF_COLS) tiles of up to PF_COLS = 8*PF_NT routes (columns of the mma). tl[3t] = expert, tl[3t+1] = first sorted route position, tl[3t+2] = routes in the tile.
// Sorted positions follow moe_sort (expert ascending, routes ascending inside an expert), so the schedule only depends on the routing. grid 1, block 256.
__global__ void __launch_bounds__(256) pf_sched(const int* cnt, int* tl, int* ntl) {
  __shared__ int sn[256], sb[256];
  const int e = threadIdx.x, c = cnt[e], nt = (c + PF_COLS - 1) / PF_COLS;
  sn[e] = nt; sb[e] = c; __syncthreads();
  for (int o = 1; o < 256; o <<= 1) {
    const int vn = e >= o ? sn[e - o] : 0, vb = e >= o ? sb[e - o] : 0;
    __syncthreads(); sn[e] += vn; sb[e] += vb; __syncthreads();
  }
  const int tstart = sn[e] - nt, base = sb[e] - c;
  for (int i = 0; i < nt; i++) { tl[3 * (tstart + i)] = e; tl[3 * (tstart + i) + 1] = base + PF_COLS * i; tl[3 * (tstart + i) + 2] = min(PF_COLS, c - PF_COLS * i); }
  if (e == 255) *ntl = sn[255];
}
// fp16 copy of the (fp32) normed rows for the shared-expert / dense fp16 GEMMs. grid R, block 256
__global__ void pf_to_half(const float* hn, half* xh) {
  const size_t o = (size_t)blockIdx.x * Q_H + threadIdx.x * 8;
  const float4 a = *(const float4*)(hn + o), b = *(const float4*)(hn + o + 4);
  uint4 u; u.x = pack_h2(a.x, a.y); u.y = pack_h2(a.z, a.w); u.z = pack_h2(b.x, b.y); u.w = pack_h2(b.z, b.w);
  *(uint4*)(xh + o) = u;
}
// Router logits with the arithmetic of dense_f32 (the decode kernel) but tiled so that RW rows share every weight load: lane l of a warp accumulates the same 16 float4 terms in the same order and
// the 32 lane partials are combined by the same butterfly, so the logits (and the top-8 choice) are bit-identical to decode's. grid (X_NE/8, ceil(R/RW)), block 256 (warp = expert)
constexpr int PF_RW = 16;
__global__ void __launch_bounds__(256) pf_router(const float* W, const float* h, float* out, int R) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, n = blockIdx.x * 8 + w, r0 = blockIdx.y * PF_RW;
  const float* wr = W + (size_t)n * Q_H;
  float s[PF_RW];
#pragma unroll
  for (int i = 0; i < PF_RW; i++) s[i] = 0.f;
  for (int k = lane * 4; k < Q_H; k += 128) {
    const float4 a = *(const float4*)(wr + k);
#pragma unroll
    for (int i = 0; i < PF_RW; i++) {
      if (r0 + i < R) { const float4 b = *(const float4*)(h + (size_t)(r0 + i) * Q_H + k); s[i] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
    }
  }
#pragma unroll
  for (int i = 0; i < PF_RW; i++) { const float v = warp_sum(s[i]); if (lane == 0 && r0 + i < R) out[(size_t)(r0 + i) * X_NE + n] = v; }
}
__global__ void pf_cmp(const float* a, const float* b, size_t n, unsigned* bad) { const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n && __float_as_uint(a[i]) != __float_as_uint(b[i])) atomicAdd(bad, 1u); }
struct MArgsP { const int8_t* xB; const float2* xsc; int K, rshift, nseg; MSegX seg[2]; const int* tl; const int* perm; const int* ntiles; };
template <int NT, int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) gemv_mma_p(MArgsP a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  pdl_wait();
  const int u = blockIdx.y;
  if (u >= *a.ntiles) return;
  const int bid = blockIdx.x;
  int si = 0; if (a.nseg > 1 && bid >= a.seg[1].block0) si = 1;
  const MSegX& sx = a.seg[si];
  const int e = a.tl[3 * u], cnt = a.tl[3 * u + 2]; const int* lst = a.perm + a.tl[3 * u + 1];
  const char* p0 = (const char*)sx.p0 + (size_t)e * sx.es[0]; const char* p1 = (const char*)sx.p1 + (size_t)e * sx.es[1];
  const char* p2 = (const char*)sx.p2 + (size_t)e * sx.es[2]; const char* p3 = (const char*)sx.p3 + (size_t)e * sx.es[3];
  const int tile = bid - sx.block0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int K = a.K, nsb = K >> 8, ngroups = K >> 5;
  // per lane: source rows of the B-fragment column (g) and of the two scale columns (2*t4, 2*t4+1) of every column tile
  int srcb[NT], src0[NT], src1[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) {
    const int cb = n * 8 + g, c0 = n * 8 + 2 * t4;
    srcb[n] = cb < cnt ? (lst[cb] >> a.rshift) : -1; src0[n] = c0 < cnt ? (lst[c0] >> a.rshift) : -1; src1[n] = c0 + 1 < cnt ? (lst[c0 + 1] >> a.rshift) : -1;
  }
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int q = 0; q < 4; q++) acc[n][q] = 0.f;
  auto ldb = [&](int n, int group) -> uint2 {
    const int s = srcb[n]; if (s < 0) return make_uint2(0u, 0u);
    return *((const uint2*)a.xB + ((size_t)(s >> 3) * ngroups + group) * 32 + (s & 7) * 4 + t4);
  };
  auto ldb1 = [&](int n, int group, int half) -> uint32_t {
    const int s = srcb[n]; if (s < 0) return 0u;
    return *((const uint32_t*)a.xB + (((size_t)(s >> 3) * ngroups + group) * 32 + (s & 7) * 4 + t4) * 2 + half);
  };
  auto ldx = [&](int n, int group) -> float4 {
    float2 x0 = make_float2(0.f, 0.f), x1 = x0; const int s0 = src0[n], s1 = src1[n];
    if (s0 >= 0) x0 = a.xsc[((size_t)(s0 >> 3) * ngroups + group) * 8 + (s0 & 7)];
    if (s1 >= 0) x1 = a.xsc[((size_t)(s1 >> 3) * ngroups + group) * 8 + (s1 & 7)];
    return make_float4(x0.x, x0.y, x1.x, x1.y);
  };
  pdl_trigger();
  if (sx.fmt == F_Q4K || sx.fmt == F_Q5K) {
    const bool q5 = sx.fmt == F_Q5K;
    const uint4* qs = (const uint4*)p0; const uint4* meta = (const uint4*)p1; const uint32_t* dd = (const uint32_t*)p2; const uint32_t* qhp = (const uint32_t*)p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4]; uint32_t qhw[4] = {0, 0, 0, 0};
#pragma unroll
      for (int k = 0; k < 4; k++) { w[k] = __ldg(qs + base * 128 + k * 32 + lane); if (q5) qhw[k] = __ldg(qhp + base * 128 + k * 32 + lane); }
      const uint4 mA = __ldg(meta + base * 16 + g), mB = __ldg(meta + base * 16 + g + 8);
      const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int k = j >> 1, hl = j & 1, sh = hl * 4;
        const uint32_t m = 0x0F0F0F0Fu, qq = qhw[k];
        uint32_t a0 = (w[k].x >> sh) & m, a2 = (w[k].y >> sh) & m, a1 = (w[k].z >> sh) & m, a3 = (w[k].w >> sh) & m;
        if (q5) {
          a0 |= spread4((qq >> (4 * (hl * 4 + 0))) & 15) << 4; a2 |= spread4((qq >> (4 * (hl * 4 + 1))) & 15) << 4;
          a1 |= spread4((qq >> (4 * (hl * 4 + 2))) & 15) << 4; a3 |= spread4((qq >> (4 * (hl * 4 + 3))) & 15) << 4;
        }
        const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
        const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = ldb(n, group); const float4 xv = ldx(n, group);
          int c[4];
          mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
          acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
          acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else {                                   // Q6_K
    const uint4* ql = (const uint4*)p0; const uint2* qh = (const uint2*)p1; const uint4* scp = (const uint4*)p2; const half* dp = (const half*)p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = __ldg(scp + base * 16 + g), sG8 = __ldg(scp + base * 16 + g + 8);
      const float dG = __half2float(dp[base * 16 + g]), dG8 = __half2float(dp[base * 16 + g + 8]);
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const uint4 W = __ldg(ql + (base * 4 + q4) * 32 + lane);
        const uint2 H = __ldg(qh + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int uu = 0; uu < 4; uu++) {
          const int st = q4 * 4 + uu;
          const uint32_t a0 = unpack6(uu, W.x, W.y, H.x), a1 = unpack6(uu, W.z, W.w, H.y);
          const float Rg = dG * (float)(int8_t)sel_byte(sG, st), Rg8 = dG8 * (float)(int8_t)sel_byte(sG8, st);
          const int group = sb * 8 + (st >> 1);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint32_t b = ldb1(n, group, st & 1); const float4 xv = ldx(n, group);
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
#pragma unroll
  for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
    for (int n = 0; n < NTS; n++)
#pragma unroll
      for (int q = 0; q < 4; q++) red[warp][n * 4 + q][lane] = acc[pass * NTS + n][q];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
      const int q = idx >> 5, l = idx & 31;
      float v = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) v += red[w2][q][l];
      const int n = pass * NTS + (q >> 2), ei = q & 3, lg = l >> 2, lt = l & 3;
      const int row = tile * 16 + lg + (ei >> 1) * 8;
      const int col = n * 8 + lt * 2 + (ei & 1);
      if (col < cnt) sx.out[(size_t)lst[col] * sx.ooff + row] = v;
    }
    __syncthreads();
  }
}



// Optimized variant of gemv_mma_p: identical per-element arithmetic and summation order (so bit-identical results), but the 8 warps are split into NCG column groups when K is small
// (down projection: K = 512 = 2 superblocks, so only 2 of 8 warps worked in gemv_mma_p) and every warp loops over its own column tiles. Columns per block = 8 * NTL * NCG.
template <int NTL, int NW, int NCG, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) gemv_mma_q(MArgsP a) {
  constexpr int NTT = NTL * NCG;
  constexpr int KSPLIT = NW / NCG;
  __shared__ float red[NW][NTL * 4][32];
  pdl_wait();
  const int u = blockIdx.y;
  if (u >= *a.ntiles) return;
  const int bid = blockIdx.x;
  int si = 0; if (a.nseg > 1 && bid >= a.seg[1].block0) si = 1;
  const MSegX& sx = a.seg[si];
  const int e = a.tl[3 * u], cnt = a.tl[3 * u + 2]; const int* lst = a.perm + a.tl[3 * u + 1];
  const char* p0 = (const char*)sx.p0 + (size_t)e * sx.es[0]; const char* p1 = (const char*)sx.p1 + (size_t)e * sx.es[1];
  const char* p2 = (const char*)sx.p2 + (size_t)e * sx.es[2]; const char* p3 = (const char*)sx.p3 + (size_t)e * sx.es[3];
  const int tile = bid - sx.block0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int cg = warp / KSPLIT, kw = warp % KSPLIT;
  const int K = a.K, nsb = K >> 8, ngroups = K >> 5;
  int srcb[NTL], src0[NTL], src1[NTL];
#pragma unroll
  for (int n = 0; n < NTL; n++) {
    const int ng = n * NCG + cg, cb = ng * 8 + g, c0 = ng * 8 + 2 * t4;
    srcb[n] = cb < cnt ? (lst[cb] >> a.rshift) : -1; src0[n] = c0 < cnt ? (lst[c0] >> a.rshift) : -1; src1[n] = c0 + 1 < cnt ? (lst[c0 + 1] >> a.rshift) : -1;
  }
  float acc[NTL][4];
#pragma unroll
  for (int n = 0; n < NTL; n++)
#pragma unroll
    for (int q = 0; q < 4; q++) acc[n][q] = 0.f;
  auto ldb = [&](int n, int group) -> uint2 {
    const int s = srcb[n]; if (s < 0) return make_uint2(0u, 0u);
    return *((const uint2*)a.xB + ((size_t)(s >> 3) * ngroups + group) * 32 + (s & 7) * 4 + t4);
  };
  auto ldb1 = [&](int n, int group, int half) -> uint32_t {
    const int s = srcb[n]; if (s < 0) return 0u;
    return *((const uint32_t*)a.xB + (((size_t)(s >> 3) * ngroups + group) * 32 + (s & 7) * 4 + t4) * 2 + half);
  };
  auto ldx = [&](int n, int group) -> float4 {
    float2 x0 = make_float2(0.f, 0.f), x1 = x0; const int s0 = src0[n], s1 = src1[n];
    if (s0 >= 0) x0 = a.xsc[((size_t)(s0 >> 3) * ngroups + group) * 8 + (s0 & 7)];
    if (s1 >= 0) x1 = a.xsc[((size_t)(s1 >> 3) * ngroups + group) * 8 + (s1 & 7)];
    return make_float4(x0.x, x0.y, x1.x, x1.y);
  };
  if (sx.fmt == F_Q4K || sx.fmt == F_Q5K) {
    const bool q5 = sx.fmt == F_Q5K;
    const uint4* qs = (const uint4*)p0; const uint4* meta = (const uint4*)p1; const uint32_t* dd = (const uint32_t*)p2; const uint32_t* qhp = (const uint32_t*)p3;
    for (int sb = kw; sb < nsb; sb += KSPLIT) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4]; uint32_t qhw[4] = {0, 0, 0, 0};
#pragma unroll
      for (int k = 0; k < 4; k++) { w[k] = __ldg(qs + base * 128 + k * 32 + lane); if (q5) qhw[k] = __ldg(qhp + base * 128 + k * 32 + lane); }
      const uint4 mA = __ldg(meta + base * 16 + g), mB = __ldg(meta + base * 16 + g + 8);
      const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int k = j >> 1, hl = j & 1, sh = hl * 4;
        const uint32_t m = 0x0F0F0F0Fu, qq = qhw[k];
        uint32_t a0 = (w[k].x >> sh) & m, a2 = (w[k].y >> sh) & m, a1 = (w[k].z >> sh) & m, a3 = (w[k].w >> sh) & m;
        if (q5) {
          a0 |= spread4((qq >> (4 * (hl * 4 + 0))) & 15) << 4; a2 |= spread4((qq >> (4 * (hl * 4 + 1))) & 15) << 4;
          a1 |= spread4((qq >> (4 * (hl * 4 + 2))) & 15) << 4; a3 |= spread4((qq >> (4 * (hl * 4 + 3))) & 15) << 4;
        }
        const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
        const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NTL; n++) {
          const uint2 b = ldb(n, group); const float4 xv = ldx(n, group);
          int c[4];
          mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
          acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
          acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else {                                   // Q6_K
    const uint4* ql = (const uint4*)p0; const uint2* qh = (const uint2*)p1; const uint4* scp = (const uint4*)p2; const half* dp = (const half*)p3;
    for (int sb = kw; sb < nsb; sb += KSPLIT) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = __ldg(scp + base * 16 + g), sG8 = __ldg(scp + base * 16 + g + 8);
      const float dG = __half2float(dp[base * 16 + g]), dG8 = __half2float(dp[base * 16 + g + 8]);
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const uint4 W = __ldg(ql + (base * 4 + q4) * 32 + lane);
        const uint2 H = __ldg(qh + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int uu = 0; uu < 4; uu++) {
          const int st = q4 * 4 + uu;
          const uint32_t a0 = unpack6(uu, W.x, W.y, H.x), a1 = unpack6(uu, W.z, W.w, H.y);
          const float Rg = dG * (float)(int8_t)sel_byte(sG, st), Rg8 = dG8 * (float)(int8_t)sel_byte(sG8, st);
          const int group = sb * 8 + (st >> 1);
#pragma unroll
          for (int n = 0; n < NTL; n++) {
            const uint32_t b = ldb1(n, group, st & 1); const float4 xv = ldx(n, group);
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
#pragma unroll
  for (int n = 0; n < NTL; n++)
#pragma unroll
    for (int q = 0; q < 4; q++) red[warp][n * 4 + q][lane] = acc[n][q];
  __syncthreads();
  for (int idx = threadIdx.x; idx < NTT * 4 * 32; idx += NW * 32) {
    const int ng = idx >> 7, q = (idx >> 5) & 3, l = idx & 31;
    const int cgx = ng % NCG, nl = ng / NCG;
    float v = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < KSPLIT; k2++) v += red[cgx * KSPLIT + k2][nl * 4 + q][l];
    const int lg = l >> 2, lt = l & 3;
    const int row = tile * 16 + lg + (q >> 1) * 8;
    const int col = ng * 8 + lt * 2 + (q & 1);
    if (col < cnt) sx.out[(size_t)lst[col] * sx.ooff + row] = v;
  }
}

static void gemv_moe_p(int maxtiles, const int8_t* xB, const float2* xsc, int K, int rshift, std::vector<MSegX> segs, const int* tl, const int* perm, const int* ntl, cudaStream_t st) {
  MArgsP a; a.xB = xB; a.xsc = xsc; a.K = K; a.rshift = rshift; a.nseg = (int)segs.size(); a.tl = tl; a.perm = perm; a.ntiles = ntl;
  int blk = 0;
  for (size_t i = 0; i < segs.size(); i++) { segs[i].block0 = blk; blk += segs[i].N / 16; a.seg[i] = segs[i]; }
  static const bool ref = getenv("GGUFLASH_PF_KERNEL") && !strcmp(getenv("GGUFLASH_PF_KERNEL"), "ref");     // ref = verbatim copy of the decode kernel; default = optimized, bit-identical
  if (ref) launch(gemv_mma_p<PF_NT, 8, PF_MINB>, dim3(blk, maxtiles), 256, st, a);
  else if (K >= 2048) launch(gemv_mma_q<PF_NT, 8, 1, PF_MINB>, dim3(blk, maxtiles), 256, st, a);     // gate/up: K = 2048 = 8 superblocks, one per warp
  else launch(gemv_mma_q<PF_NT / 4, 8, 4, PF_MINB>, dim3(blk, maxtiles), 256, st, a);               // down: K = 512 = 2 superblocks, 4 column groups
}
