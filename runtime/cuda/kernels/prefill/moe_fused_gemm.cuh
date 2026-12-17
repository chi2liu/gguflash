#pragma once
// MoE prefill: fused-dequant grouped expert GEMMs (Q4_K / Q5_K weights decoded in registers inside the GEMM).
// Interface used by the prefill driver: moe_tiles (device tile list), moe_gu_fused<Q5G,Q5U> (gate+up with SwiGLU epilogue), moe_down_fused<Q5> (down).
// Expert outputs are bit-identical to the dequantize-to-fp16 + grouped-GEMM path (see docs/internals.md). Needs the qwen35moe dims (X_NE, X_FF, Q_H).
// ================================================================== fused-dequant grouped expert GEMMs (MoE prefill, FGEMM)
// The repacked Q4_K/Q5_K tile layout puts, for lane (g, t4) of a warp, rows g and g+8 of a 16-row tile and columns
// j*32 + kh*16 + t4*4 + {0..3} of a 256-column superblock in its registers. An m16n8k16 f16 A fragment needs, per lane,
// logical k = 2*t4+{0,1} and 2*t4+8+{0,1}; mapping logical (2t4+i) -> physical (4t4+i) and (2t4+8+i) -> (4t4+2+i) inside
// each 16-column block lets every lane build its A fragment from its own decoded values, and the B fragment (activations)
// becomes one 8-byte load of columns 4t4..4t4+3. The permutation is applied to both operands, so the product is unchanged.
static constexpr int FG_TM = 64;                 // tokens (routes) per tile
static constexpr int FG_LDS = 256 + 16;          // smem row stride in halves (one superblock + 32 B pad)
static constexpr int FG_SMEM = 2 * FG_TM * FG_LDS * 2;   // two stages
__device__ __forceinline__ void fg_cp16(void* dst, const void* src) {
  const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}
__device__ __forceinline__ void fg_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void fg_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
// tile list: tiles[i] = expert | (chunk << 16), sorted by expert; off[e] = first sorted route of expert e. one block of X_NE threads
__global__ void __launch_bounds__(X_NE) moe_tiles(const int* cnt, int* off, int* tiles, int* ntiles, int maxt) {
  __shared__ int sc[X_NE], sn[X_NE];
  const int e = threadIdx.x, c = cnt[e], nch = (c + FG_TM - 1) / FG_TM;
  sc[e] = c; sn[e] = nch; __syncthreads();
  for (int o = 1; o < X_NE; o <<= 1) {
    const int a = e >= o ? sc[e - o] : 0, b = e >= o ? sn[e - o] : 0; __syncthreads();
    sc[e] += a; sn[e] += b; __syncthreads();
  }
  const int t0 = sn[e] - nch; off[e] = sc[e] - c;
  for (int k = 0; k < nch; k++) if (t0 + k < maxt) tiles[t0 + k] = e | (k << 16);
  if (e == X_NE - 1) *ntiles = min(sn[e], maxt);
}
// decode the 4 values of row (rs ? g+8 : g) for 16-column block (j, kh) of a Q4_K/Q5_K superblock held in registers
template <bool QH>
__device__ __forceinline__ void fg_dec4(float* v, const uint4* w, const uint32_t* qh, int j, int kh, int rs, float Af, float Bf) {
  const int k = j >> 1, hl = j & 1, sh = hl * 4;
  const uint32_t word = rs ? (kh ? w[k].w : w[k].z) : (kh ? w[k].y : w[k].x);
  const uint32_t nib = QH ? ((qh[k] >> (4 * (hl * 4 + rs * 2 + kh))) & 15) : 0;
#pragma unroll
  for (int i = 0; i < 4; i++) { const int q = ((word >> (sh + 8 * i)) & 15) | (((nib >> i) & 1) << 4); v[i] = Af * q - Bf; }
}
// load one 256-column superblock of FG_TM activation rows into smem (rows past nt are zero). src row r = rowptr(r)
template <bool GATHER>
__device__ __forceinline__ void fg_load(half* dst, const half* src, int ld, const int* perm, int j0, int nt, int sb) {
  for (int q = threadIdx.x; q < FG_TM * 32; q += blockDim.x) {
    const int r = q >> 5, cc = q & 31;
    half* d = dst + r * FG_LDS + cc * 8;
    if (r < nt) {
      const size_t row = GATHER ? (size_t)(perm[j0 + r] / X_TOPK) : (size_t)(j0 + r);
      fg_cp16(d, src + row * ld + sb * 256 + cc * 8);
    } else *(uint4*)d = make_uint4(0, 0, 0, 0);
  }
  fg_commit();
}
// gate+up: Fg[j][f] = silu(gate_e[f] . x_tok(j)) * (up_e[f] . x_tok(j)) for sorted routes j of expert e, features f of this block's 64 rows
// grid (maxt, X_FF/64), block 128 (4 warps x 16 feature rows), dynamic smem FG_SMEM
template <bool GQH, bool UQH>
__global__ void __launch_bounds__(128, 3) moe_gu_fused(   // 3 blocks/SM (register cap 168): faster than 2 blocks at 255 registers despite a few spills
const uint4* gqs, const uint4* gmeta, const uint32_t* gdd, const uint32_t* gqh,
                                                   const uint4* uqs, const uint4* umeta, const uint32_t* udd, const uint32_t* uqh,
                                                   const half* xh, const int* perm, const int* cnt, const int* off, const int* tiles, const int* ntiles, half* Fg) {
  extern __shared__ __align__(16) unsigned char fg_smem[];
  half* As = (half*)fg_smem;
  if ((int)blockIdx.x >= *ntiles) return;
  const int tv = tiles[blockIdx.x], e = tv & 0xffff, s0 = (tv >> 16) * FG_TM;
  const int nt = min(FG_TM, cnt[e] - s0), j0 = off[e] + s0, ntile8 = (nt + 7) >> 3;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int rtl = blockIdx.y * 4 + warp;
  const size_t tile = (size_t)e * (X_FF / 16) + rtl;
  constexpr int NSB = Q_H / 256;
  float ag[8][4], au[8][4];
#pragma unroll
  for (int n = 0; n < 8; n++)
#pragma unroll
    for (int i = 0; i < 4; i++) { ag[n][i] = 0.f; au[n][i] = 0.f; }
  fg_load<true>(As, xh, Q_H, perm, j0, nt, 0);
  for (int sb = 0; sb < NSB; sb++) {
    if (sb + 1 < NSB) { fg_load<true>(As + ((sb + 1) & 1) * FG_TM * FG_LDS, xh, Q_H, perm, j0, nt, sb + 1); fg_wait<1>(); } else fg_wait<0>();
    __syncthreads();
    const half* Ab = As + (sb & 1) * FG_TM * FG_LDS;
    const size_t base = tile * NSB + sb;
    uint4 wg[4], wu[4]; uint32_t hg[4] = {0, 0, 0, 0}, hu[4] = {0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < 4; k++) {
      wg[k] = gqs[base * 128 + k * 32 + lane]; wu[k] = uqs[base * 128 + k * 32 + lane];
      if (GQH) hg[k] = gqh[base * 128 + k * 32 + lane];
      if (UQH) hu[k] = uqh[base * 128 + k * 32 + lane];
    }
    const uint4 gA = gmeta[base * 16 + g], gB = gmeta[base * 16 + g + 8], uA = umeta[base * 16 + g], uB = umeta[base * 16 + g + 8];
    const float2 gdA = __half22float2(*(const half2*)&gdd[base * 16 + g]), gdB = __half22float2(*(const half2*)&gdd[base * 16 + g + 8]);
    const float2 udA = __half22float2(*(const half2*)&udd[base * 16 + g]), udB = __half22float2(*(const half2*)&udd[base * 16 + g + 8]);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float gAf = gdA.x * (float)sel_byte(gA, j), gAb = gdA.y * (float)sel_byte(gA, 8 + j);
      const float gBf = gdB.x * (float)sel_byte(gB, j), gBb = gdB.y * (float)sel_byte(gB, 8 + j);
      const float uAf = udA.x * (float)sel_byte(uA, j), uAb = udA.y * (float)sel_byte(uA, 8 + j);
      const float uBf = udB.x * (float)sel_byte(uB, j), uBb = udB.y * (float)sel_byte(uB, 8 + j);
#pragma unroll
      for (int kh = 0; kh < 2; kh++) {
        float va[4], vb[4], wa[4], wb[4];
        fg_dec4<GQH>(va, wg, hg, j, kh, 0, gAf, gAb); fg_dec4<GQH>(vb, wg, hg, j, kh, 1, gBf, gBb);
        fg_dec4<UQH>(wa, wu, hu, j, kh, 0, uAf, uAb); fg_dec4<UQH>(wb, wu, hu, j, kh, 1, uBf, uBb);
        const uint32_t a0 = pack_h2(va[0], va[1]), a1 = pack_h2(vb[0], vb[1]), a2 = pack_h2(va[2], va[3]), a3 = pack_h2(vb[2], vb[3]);
        const uint32_t c0 = pack_h2(wa[0], wa[1]), c1 = pack_h2(wb[0], wb[1]), c2 = pack_h2(wa[2], wa[3]), c3 = pack_h2(wb[2], wb[3]);
        const int col = j * 32 + kh * 16 + t4 * 4;
#pragma unroll
        for (int n = 0; n < 8; n++) if (n < ntile8) {
          const uint2 b = *(const uint2*)(Ab + (n * 8 + g) * FG_LDS + col);
          mma_f16(ag[n], a0, a1, a2, a3, b.x, b.y);
          mma_f16(au[n], c0, c1, c2, c3, b.x, b.y);
        }
      }
    }
    __syncthreads();
  }
  // epilogue: round gate/up to fp16 (as the cuBLAS path writes them), SwiGLU in fp32 (as silu_mul_hh), stage per warp, coalesced 32-byte rows
  half* Os = As + warp * FG_TM * 16;
#pragma unroll
  for (int n = 0; n < 8; n++)
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int tk = n * 8 + 2 * t4 + (i & 1), fr = g + 8 * (i >> 1);
      const float a = __half2float(__float2half(ag[n][i])), u = __half2float(__float2half(au[n][i]));
      Os[tk * 16 + fr] = __float2half(a / (1.f + __expf(-a)) * u);
    }
  __syncwarp();
  for (int q = lane; q < FG_TM * 2; q += 32) {
    const int tk = q >> 1, hf = q & 1;
    if (tk < nt) *(uint4*)(Fg + (size_t)(j0 + tk) * X_FF + rtl * 16 + hf * 8) = *(const uint4*)(Os + tk * 16 + hf * 8);
  }
}
// down: Yd[j][f] = down_e[f] . Fg[j] for sorted routes j of expert e, f of this block's 64 rows. grid (maxt, Q_H/64), block 128
template <bool QH>
__global__ void __launch_bounds__(128) moe_down_fused(const uint4* qs, const uint4* meta, const uint32_t* dd, const uint32_t* qhp,
                                                     const half* Fg, const int* cnt, const int* off, const int* tiles, const int* ntiles, half* Yd) {
  extern __shared__ __align__(16) unsigned char fg_smem[];
  half* As = (half*)fg_smem;
  if ((int)blockIdx.x >= *ntiles) return;
  const int tv = tiles[blockIdx.x], e = tv & 0xffff, s0 = (tv >> 16) * FG_TM;
  const int nt = min(FG_TM, cnt[e] - s0), j0 = off[e] + s0, ntile8 = (nt + 7) >> 3;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int rtl = blockIdx.y * 4 + warp;
  const size_t tile = (size_t)e * (Q_H / 16) + rtl;
  constexpr int NSB = X_FF / 256;
  float ac[8][4];
#pragma unroll
  for (int n = 0; n < 8; n++)
#pragma unroll
    for (int i = 0; i < 4; i++) ac[n][i] = 0.f;
  fg_load<false>(As, Fg, X_FF, nullptr, j0, nt, 0);
  for (int sb = 0; sb < NSB; sb++) {
    if (sb + 1 < NSB) { fg_load<false>(As + ((sb + 1) & 1) * FG_TM * FG_LDS, Fg, X_FF, nullptr, j0, nt, sb + 1); fg_wait<1>(); } else fg_wait<0>();
    __syncthreads();
    const half* Ab = As + (sb & 1) * FG_TM * FG_LDS;
    const size_t base = tile * NSB + sb;
    uint4 w[4]; uint32_t h[4] = {0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < 4; k++) { w[k] = qs[base * 128 + k * 32 + lane]; if (QH) h[k] = qhp[base * 128 + k * 32 + lane]; }
    const uint4 mA = meta[base * 16 + g], mB = meta[base * 16 + g + 8];
    const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float Af = dA.x * (float)sel_byte(mA, j), Ab0 = dA.y * (float)sel_byte(mA, 8 + j);
      const float Bf = dB.x * (float)sel_byte(mB, j), Bb0 = dB.y * (float)sel_byte(mB, 8 + j);
#pragma unroll
      for (int kh = 0; kh < 2; kh++) {
        float va[4], vb[4];
        fg_dec4<QH>(va, w, h, j, kh, 0, Af, Ab0); fg_dec4<QH>(vb, w, h, j, kh, 1, Bf, Bb0);
        const uint32_t a0 = pack_h2(va[0], va[1]), a1 = pack_h2(vb[0], vb[1]), a2 = pack_h2(va[2], va[3]), a3 = pack_h2(vb[2], vb[3]);
        const int col = j * 32 + kh * 16 + t4 * 4;
#pragma unroll
        for (int n = 0; n < 8; n++) if (n < ntile8) {
          const uint2 b = *(const uint2*)(Ab + (n * 8 + g) * FG_LDS + col);
          mma_f16(ac[n], a0, a1, a2, a3, b.x, b.y);
        }
      }
    }
    __syncthreads();
  }
  half* Os = As + warp * FG_TM * 16;
#pragma unroll
  for (int n = 0; n < 8; n++)
#pragma unroll
    for (int i = 0; i < 4; i++) Os[(n * 8 + 2 * t4 + (i & 1)) * 16 + g + 8 * (i >> 1)] = __float2half(ac[n][i]);
  __syncwarp();
  for (int q = lane; q < FG_TM * 2; q += 32) {
    const int tk = q >> 1, hf = q & 1;
    if (tk < nt) *(uint4*)(Yd + (size_t)(j0 + tk) * Q_H + rtl * 16 + hf * 8) = *(const uint4*)(Os + tk * 16 + hf * 8);
  }
}
