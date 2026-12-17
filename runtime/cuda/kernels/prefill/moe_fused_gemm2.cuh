#pragma once
// MoE prefill, second generation of the fused-dequant expert GEMMs (FGEMM2, default when the WGMMA kernel is not available):
// each block decodes a weight tile once per 64-column K stage into shared memory in MMA-fragment order, shared by NG route groups of 64 routes;
// exact int->float conversion with the 2^23 magic constant; Q4_K, Q5_K and Q6_K. Bit-identical to the fp16 dequant + GEMM path (GGUFLASH_FG_CMP).
// moe_fg3 is a warp-specialized variant kept as an option (GGUFLASH_FG3=1).

// ================================================================== FGEMM2: smem-decoded fused expert GEMMs (MoE prefill)
#ifndef F2_SWAP
#define F2_SWAP 1          // 1: grid (feature blocks, tiles): the feature blocks of one route tile run together and share its activations in L2
#endif
static constexpr int F2_KS = 64;                    // K columns per stage (4 fragments of 16)
static constexpr int F2_LDS = F2_KS + 16;           // activation smem row stride in halves (80 halves = 40 words = 8 mod 32: conflict-free 8-byte B loads)
__host__ __device__ constexpr int f2_wbytes(int nmat) { return 2 * nmat * 4 * 4 * 32 * 16; }     // 2 stages x mats x 4 row tiles x 4 fragments x 32 lanes x uint4
__host__ __device__ constexpr int f2_abytes(int ng) { return 2 * ng * 64 * F2_LDS * 2; }       // 2 stages x NG*64 routes x LDS halves
__host__ __device__ constexpr int f2_smem(int nmat, int ng) { return f2_wbytes(nmat) + f2_abytes(ng); }
__device__ __forceinline__ float f2_u2f(uint32_t q) { return __int_as_float(0x4B000000u | q) - 8388608.f; }   // exact for q < 2^23
// tile list for route groups of tm routes: tiles[i] = expert | (chunk << 16)
__global__ void __launch_bounds__(X_NE) moe_tiles2(const int* cnt, int* off, int* tiles, int* ntiles, int maxt, int tm) {
  __shared__ int sc[X_NE], sn[X_NE];
  const int e = threadIdx.x, c = cnt[e], nch = (c + tm - 1) / tm;
  sc[e] = c; sn[e] = nch; __syncthreads();
  for (int o = 1; o < X_NE; o <<= 1) {
    const int a = e >= o ? sc[e - o] : 0, b = e >= o ? sn[e - o] : 0; __syncthreads();
    sc[e] += a; sn[e] += b; __syncthreads();
  }
  const int t0 = sn[e] - nch; off[e] = sc[e] - c;
  for (int k = 0; k < nch; k++) if (t0 + k < maxt) tiles[t0 + k] = e | (k << 16);
  if (e == X_NE - 1) *ntiles = min(sn[e], maxt);
}
struct F2Mat { const void* p0; const void* p1; const void* p2; const void* p3; };
// quantized data of one (matrix, 16-row tile, 64-column stage) for this lane
struct F2Raw { uint4 w; uint32_t qh; uint2 h6; uint4 mA, mB; uint32_t dA, dB; };
template <int FMT>   // 0 Q4_K, 1 Q5_K, 2 Q6_K
__device__ __forceinline__ void f2_fetch(F2Raw& r, const F2Mat& m, size_t base, int qq, int lane, int g) {
  if (FMT == 2) {
    r.w = ((const uint4*)m.p0)[(base * 4 + qq) * 32 + lane]; r.h6 = ((const uint2*)m.p1)[(base * 4 + qq) * 32 + lane];
    r.mA = ((const uint4*)m.p2)[base * 16 + g]; r.mB = ((const uint4*)m.p2)[base * 16 + g + 8];
    r.dA = ((const unsigned short*)m.p3)[base * 16 + g]; r.dB = ((const unsigned short*)m.p3)[base * 16 + g + 8];
  } else {
    r.w = ((const uint4*)m.p0)[base * 128 + qq * 32 + lane];
    r.qh = FMT == 1 ? ((const uint32_t*)m.p3)[base * 128 + qq * 32 + lane] : 0u;
    r.mA = ((const uint4*)m.p1)[base * 16 + g]; r.mB = ((const uint4*)m.p1)[base * 16 + g + 8];
    r.dA = ((const uint32_t*)m.p2)[base * 16 + g]; r.dB = ((const uint32_t*)m.p2)[base * 16 + g + 8];
  }
}
// decode into the 4 A fragments (16-column blocks kb = 0..3 of the stage) of this lane, written to dst[kb * 32] (uint4)
template <int FMT>
__device__ __forceinline__ void f2_decode(uint4* dst, const F2Raw& r, int qq) {
  if (FMT == 2) {
    const float dG = __half2float(__ushort_as_half((unsigned short)r.dA)), dG8 = __half2float(__ushort_as_half((unsigned short)r.dB));
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int st = qq * 4 + u;
      const uint32_t a = __vadd4(unpack6(u, r.w.x, r.w.y, r.h6.x), 0x20202020u), b = __vadd4(unpack6(u, r.w.z, r.w.w, r.h6.y), 0x20202020u);   // raw 6-bit codes
      const float R = dG * (float)(int8_t)sel_byte(r.mA, st), R8 = dG8 * (float)(int8_t)sel_byte(r.mB, st);
      float va[4], vb[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        va[i] = R * (f2_u2f((a >> (8 * i)) & 0xFFu) - 32.f);
        vb[i] = R8 * (f2_u2f((b >> (8 * i)) & 0xFFu) - 32.f);
      }
      dst[u * 32] = make_uint4(pack_h2(va[0], va[1]), pack_h2(vb[0], vb[1]), pack_h2(va[2], va[3]), pack_h2(vb[2], vb[3]));
    }
  } else {
    const float2 dA = __half22float2(*(const half2*)&r.dA), dB = __half22float2(*(const half2*)&r.dB);
#pragma unroll
    for (int hl = 0; hl < 2; hl++) {
      const int j = qq * 2 + hl, sh = hl * 4;
      const float Af = dA.x * (float)sel_byte(r.mA, j), Bf = dA.y * (float)sel_byte(r.mA, 8 + j);
      const float Ag = dB.x * (float)sel_byte(r.mB, j), Bg = dB.y * (float)sel_byte(r.mB, 8 + j);
#pragma unroll
      for (int kh = 0; kh < 2; kh++) {
        const uint32_t wa = kh ? r.w.y : r.w.x, wb = kh ? r.w.w : r.w.z;
        const uint32_t na = FMT == 1 ? ((r.qh >> (4 * (hl * 4 + 0 * 2 + kh))) & 15u) : 0u;
        const uint32_t nb = FMT == 1 ? ((r.qh >> (4 * (hl * 4 + 1 * 2 + kh))) & 15u) : 0u;
        float va[4], vb[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint32_t qa = ((wa >> (sh + 8 * i)) & 15u) | (((na >> i) & 1u) << 4), qb = ((wb >> (sh + 8 * i)) & 15u) | (((nb >> i) & 1u) << 4);
          va[i] = Af * f2_u2f(qa) - Bf; vb[i] = Ag * f2_u2f(qb) - Bg;
        }
        dst[(hl * 2 + kh) * 32] = make_uint4(pack_h2(va[0], va[1]), pack_h2(vb[0], vb[1]), pack_h2(va[2], va[3]), pack_h2(vb[2], vb[3]));
      }
    }
  }
}
// activations of stage st (columns st*64 .. +64) of the NG*64 routes of this tile; rows past nt zero. GATHER: row = perm[j0+r] / X_TOPK
template <bool GATHER, int NG>
__device__ __forceinline__ void f2_load(half* dst, const half* src, int ld, const int* perm, int j0, int nt, int st) {
  for (int q = threadIdx.x; q < NG * 64 * 8; q += NG * 128) {
    const int r = q >> 3, cc = q & 7;
    half* d = dst + r * F2_LDS + cc * 8;
    if (r < nt) {
      const size_t row = GATHER ? (size_t)(perm[j0 + r] / X_TOPK) : (size_t)(j0 + r);
      fg_cp16(d, src + row * ld + st * F2_KS + cc * 8);
    } else *(uint4*)d = make_uint4(0, 0, 0, 0);
  }
  fg_commit();
}
// NMAT = 2: gate+up with SwiGLU (input xh gathered by route, K = Q_H, out Fg width X_FF); NMAT = 1: down (input Fg, K = X_FF, out Yd width Q_H)
// grid (maxt, NOUT/64), block NG*128: warp w -> row tile w%4 (16 output features), route group w/4 (64 routes)
template <int NMAT, int NG, int FMT>
__global__ void __launch_bounds__(NG * 128) moe_fg2(F2Mat m0, F2Mat m1, const half* in, const int* perm, const int* cnt, const int* off,
                                                  const int* tiles, const int* ntiles, half* outp) {
  constexpr int K = NMAT == 2 ? Q_H : X_FF, NOUT = NMAT == 2 ? X_FF : Q_H, NSB = K / 256, NST = K / F2_KS, NW = NG * 4;
  extern __shared__ __align__(16) unsigned char f2_smem_raw[];
  uint4* Wd = (uint4*)f2_smem_raw;                                   // [2][NMAT][4][4][32]
  half* As = (half*)(f2_smem_raw + f2_wbytes(NMAT));                 // [2][NG*64][F2_LDS]
  const int TB = F2_SWAP ? (int)blockIdx.y : (int)blockIdx.x, FB = F2_SWAP ? (int)blockIdx.x : (int)blockIdx.y;   // tile, feature block
  if (TB >= *ntiles) return;
  const int tv = tiles[TB], e = tv & 0xffff, s0 = (tv >> 16) * (NG * 64);
  const int nt = min(NG * 64, cnt[e] - s0), j0 = off[e] + s0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int rt = warp & 3, grp = warp >> 2;
  const int ng = min(64, max(0, nt - grp * 64)), ntile8 = (ng + 7) >> 3;
  const size_t tile0 = (size_t)e * (NOUT / 16) + FB * 4;    // first 16-row tile of this block
  // decode units: (mat, row tile); warp w handles units w, w+NW, ...
  constexpr int NU = NMAT * 4, UPW = (NU + NW - 1) / NW;
  F2Raw raw[UPW];
  auto fetch = [&](int stg) {
#pragma unroll
    for (int k = 0; k < UPW; k++) {
      const int u = warp + k * NW;
      if (u < NU) { const int mt = u >> 2, t = u & 3; f2_fetch<FMT>(raw[k], mt ? m1 : m0, (tile0 + t) * NSB + (stg >> 2), stg & 3, lane, g); }
    }
  };
  auto decode = [&](int stg, int buf) {
#pragma unroll
    for (int k = 0; k < UPW; k++) {
      const int u = warp + k * NW;
      if (u < NU) { const int mt = u >> 2, t = u & 3; f2_decode<FMT>(Wd + ((size_t)((buf * NMAT + mt) * 4 + t) * 4) * 32 + lane, raw[k], stg & 3); }
    }
  };
  float acc[NMAT][8][4];
#pragma unroll
  for (int a = 0; a < NMAT; a++)
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int i = 0; i < 4; i++) acc[a][n][i] = 0.f;
  f2_load<NMAT == 2, NG>(As, in, K, perm, j0, nt, 0);
  fetch(0); decode(0, 0);
#ifdef F2_NODEC
  decode(0, 1);
#endif
  fg_wait<0>(); __syncthreads();
  for (int st = 0; st < NST; st++) {
    const int buf = st & 1;
#ifdef F2_NODEC
    if (st + 1 < NST) f2_load<NMAT == 2, NG>(As + (buf ^ 1) * NG * 64 * F2_LDS, in, K, perm, j0, nt, st + 1);
#else
    if (st + 1 < NST) { f2_load<NMAT == 2, NG>(As + (buf ^ 1) * NG * 64 * F2_LDS, in, K, perm, j0, nt, st + 1); fetch(st + 1); }
#endif
    const half* Ab = As + buf * NG * 64 * F2_LDS + grp * 64 * F2_LDS;
#ifndef F2_NOMMA
    if (ntile8 > 0) {
#pragma unroll
      for (int kb = 0; kb < 4; kb++) {
        uint4 A[NMAT];
#pragma unroll
        for (int a = 0; a < NMAT; a++) A[a] = Wd[((size_t)((buf * NMAT + a) * 4 + rt) * 4 + kb) * 32 + lane];
        const int col = kb * 16 + t4 * 4;
#pragma unroll
        for (int n = 0; n < 8; n++) if (n < ntile8) {
          const uint2 b = *(const uint2*)(Ab + (n * 8 + g) * F2_LDS + col);
#pragma unroll
          for (int a = 0; a < NMAT; a++) mma_f16(acc[a][n], A[a].x, A[a].y, A[a].z, A[a].w, b.x, b.y);
        }
      }
    }
#endif
#ifndef F2_NODEC
    if (st + 1 < NST) decode(st + 1, buf ^ 1);
#endif
    fg_wait<0>(); __syncthreads();
  }
  // epilogue: stage per warp (64 routes x 16 features), coalesced 32-byte row segments
  half* Os = As + warp * 64 * 16;
#pragma unroll
  for (int n = 0; n < 8; n++)
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int tk = n * 8 + 2 * t4 + (i & 1), fr = g + 8 * (i >> 1);
      if (NMAT == 2) {
        const float a = __half2float(__float2half(acc[0][n][i])), u = __half2float(__float2half(acc[NMAT - 1][n][i]));
        Os[tk * 16 + fr] = __float2half(a / (1.f + __expf(-a)) * u);
      } else Os[tk * 16 + fr] = __float2half(acc[0][n][i]);
    }
  __syncwarp();
  for (int q = lane; q < 64 * 2; q += 32) {
    const int tk = q >> 1, hf = q & 1;
    if (tk < ng) *(uint4*)(outp + (size_t)(j0 + grp * 64 + tk) * NOUT + (FB * 4 + rt) * 16 + hf * 8) = *(const uint4*)(Os + tk * 16 + hf * 8);
  }
}

// ================================================================== FGEMM3: warp-specialized version of FGEMM2 (producer warps fetch+decode+cp.async, consumer warps MMA)
#ifndef F3_NP
#define F3_NP 8            // producer warps
#endif
#ifndef F3_RB
#define F3_RB 1            // 64-feature row blocks per thread block
#endif
#ifndef F3_MINB
#define F3_MINB 1
#endif
#ifndef F3_S
#define F3_S 3             // pipeline stages
#endif
__host__ __device__ constexpr int f3_smem(int nmat, int ng) { return F3_S * (nmat * 4 * F3_RB * 4 * 32 * 16 + ng * 64 * F2_LDS * 2); }
__device__ __forceinline__ void nb_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nb_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int NMAT, int NG, int FMT>
__global__ void __launch_bounds__((NG * 4 * F3_RB + F3_NP) * 32, F3_MINB) moe_fg3(F2Mat m0, F2Mat m1, const half* in, const int* perm, const int* cnt, const int* off,
                                                                 const int* tiles, const int* ntiles, half* outp) {
  constexpr int K = NMAT == 2 ? Q_H : X_FF, NOUT = NMAT == 2 ? X_FF : Q_H, NSB = K / 256, NST = K / F2_KS, NC = NG * 4 * F3_RB, RT = 4 * F3_RB, NP = F3_NP, S = F3_S;
  constexpr int NT = (NC + NP) * 32, WST = NMAT * RT * 4 * 32, AST = NG * 64 * F2_LDS;   // uint4 per weight stage, halves per activation stage
  extern __shared__ __align__(16) unsigned char f3_smem_raw[];
  uint4* Wd = (uint4*)f3_smem_raw;
  half* As = (half*)(f3_smem_raw + (size_t)S * WST * 16);
  const int TB = F2_SWAP ? (int)blockIdx.y : (int)blockIdx.x, FB = F2_SWAP ? (int)blockIdx.x : (int)blockIdx.y;
  if (TB >= *ntiles) return;
  const int tv = tiles[TB], e = tv & 0xffff, s0 = (tv >> 16) * (NG * 64);
  const int nt = min(NG * 64, cnt[e] - s0), j0 = off[e] + s0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const size_t tile0 = (size_t)e * (NOUT / 16) + FB * RT;
  float acc[NMAT][8][4];
#pragma unroll
  for (int a = 0; a < NMAT; a++)
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int i = 0; i < 4; i++) acc[a][n][i] = 0.f;
  const int rt = warp % RT, grp = warp / RT;
  const int ng = warp < NC ? min(64, max(0, nt - grp * 64)) : 0, ntile8 = (ng + 7) >> 3;
  if (warp >= NC) {                                   // ---------------- producers
    const int pw = warp - NC, ptid = threadIdx.x - NC * 32;
    constexpr int NU = NMAT * RT, UPW = (NU + NP - 1) / NP;
    F2Raw rA[UPW], rB[UPW];
    auto fetch = [&](F2Raw* raw, int stg) {
#pragma unroll
      for (int k = 0; k < UPW; k++) { const int u = pw + k * NP; if (u < NU) { const int mt = u / RT, t = u % RT; f2_fetch<FMT>(raw[k], mt ? m1 : m0, (tile0 + t) * NSB + (stg >> 2), stg & 3, lane, g); } }
    };
    auto step = [&](int st, F2Raw* raw) {
      const int b = st % S;
      if (st >= S) nb_sync(1 + S + b, NT);            // wait until the consumers released buffer b
      half* Ab = As + (size_t)b * AST;
      for (int q = ptid; q < NG * 64 * 8; q += NP * 32) {
        const int r = q >> 3, cc = q & 7;
        half* d = Ab + r * F2_LDS + cc * 8;
        if (r < nt) {
          const size_t row = NMAT == 2 ? (size_t)(perm[j0 + r] / X_TOPK) : (size_t)(j0 + r);
          fg_cp16(d, in + row * K + st * F2_KS + cc * 8);
        } else *(uint4*)d = make_uint4(0, 0, 0, 0);
      }
      fg_commit();
#pragma unroll
      for (int k = 0; k < UPW; k++) { const int u = pw + k * NP; if (u < NU) { const int mt = u / RT, t = u % RT; f2_decode<FMT>(Wd + (size_t)b * WST + ((size_t)(mt * RT + t) * 4) * 32 + lane, raw[k], st & 3); } }
      if (st + 2 < NST) fetch(raw, st + 2);           // weights two stages ahead
      if (st > 0) { fg_wait<1>(); nb_arrive(1 + (st - 1) % S, NT); }   // stage st-1 complete (its activations landed)
    };
    fetch(rA, 0); if (NST > 1) fetch(rB, 1);
    for (int st = 0; st < NST; st += 2) { step(st, rA); if (st + 1 < NST) step(st + 1, rB); }
    fg_wait<0>(); nb_arrive(1 + (NST - 1) % S, NT);
  } else {                                            // ---------------- consumers
    for (int st = 0; st < NST; st++) {
      const int b = st % S;
      nb_sync(1 + b, NT);
      const half* Ab = As + (size_t)b * AST + grp * 64 * F2_LDS;
      const uint4* Wb = Wd + (size_t)b * WST;
      if (ntile8 > 0) {
#pragma unroll
        for (int kb = 0; kb < 4; kb++) {
          uint4 A[NMAT];
#pragma unroll
          for (int a = 0; a < NMAT; a++) A[a] = Wb[((size_t)(a * RT + rt) * 4 + kb) * 32 + lane];
          const int col = kb * 16 + t4 * 4;
#pragma unroll
          for (int n = 0; n < 8; n++) if (n < ntile8) {
            const uint2 bb = *(const uint2*)(Ab + (n * 8 + g) * F2_LDS + col);
#pragma unroll
            for (int a = 0; a < NMAT; a++) mma_f16(acc[a][n], A[a].x, A[a].y, A[a].z, A[a].w, bb.x, bb.y);
          }
        }
      }
      if (st + S < NST) { __threadfence_block(); nb_arrive(1 + S + b, NT); }   // release buffer b
    }
  }
  __syncthreads();
  if (warp >= NC) return;
  half* Os = As + warp * 64 * 16;
#pragma unroll
  for (int n = 0; n < 8; n++)
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int tk = n * 8 + 2 * t4 + (i & 1), fr = g + 8 * (i >> 1);
      if (NMAT == 2) {
        const float a = __half2float(__float2half(acc[0][n][i])), u = __half2float(__float2half(acc[NMAT - 1][n][i]));
        Os[tk * 16 + fr] = __float2half(a / (1.f + __expf(-a)) * u);
      } else Os[tk * 16 + fr] = __float2half(acc[0][n][i]);
    }
  __syncwarp();
  for (int q = lane; q < 64 * 2; q += 32) {
    const int tk = q >> 1, hf = q & 1;
    if (tk < ng) *(uint4*)(outp + (size_t)(j0 + grp * 64 + tk) * NOUT + (FB * RT + rt) * 16 + hf * 8) = *(const uint4*)(Os + tk * 16 + hf * 8);
  }
}
