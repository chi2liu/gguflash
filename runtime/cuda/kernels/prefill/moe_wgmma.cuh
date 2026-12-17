// Hopper (sm_90a) warpgroup MoE expert GEMMs with fused Q4_K/Q5_K/Q6_K dequant (prefill), no CUTLASS.
// Same data and call contract as moe_fg2 (cuda/kernels/prefill/moe_fused_gemm2.cuh) (tile list from moe_tiles2 with tm = WG_TM):
//   NMAT = 2: gate+up + SwiGLU, input xg = route-sorted activations (moe_gather of xh), K = Q_H, output Fg [route][X_FF]
//   NMAT = 1: down, input Fg (sorted routes), K = X_FF, output Yd [route][Q_H]
// CTA = 3 warpgroups (384 threads, 168 registers each, no setmaxnreg rebalancing needed):
//   WG0 producer: warp 0 issues all TMA -- per stage and matrix 3-4 3-D tensor copies of the raw quantized pieces (quants, Q5_K/Q6_K high bits,
//       scales/mins, d) of the CTA's 8 16-row tiles into a raw ring (4 stages), and N/16 2-D tensor copies (64 columns x 16 routes, 128B
//       swizzle) of the route-sorted activations (gate/up: gathered beforehand by moe_gather) into the activation (B) ring (5 stages).
//       Warps 1-3 exit.
//   WG1-2 consumers: warp w of consumer warpgroup cw decodes the raw pieces of 16-row tile 4cw+w (both matrices for gate/up) into the
//       128B-swizzled fp16 weight (A) ring (2 stages) -- the same arithmetic as f2_decode, so the fp16 weights are bit-identical -- then
//       the warpgroup issues wgmma.mma_async m64nNk16 (f16 in, f32 accumulate; A = its 64 rows, B = N routes, both K-major in smem).
//       The decode of stage s+1 overlaps the asynchronous wgmma of stage s (retired with wait_group 0 at the end of the iteration:
//       leaving it in flight across the loop back edge makes ptxas serialize every wgmma).
// M = 128 output features per CTA, N = routes of the tile rounded up to 16 (16..128, block-uniform template switch), K stage = 64.
// Synchronization: mbarriers with transaction counts for the TMA data, warpgroup-local named barriers for the A ring, and released[]
// named barriers from the consumers to the TMA warp for ring-slot reuse. B rows >= nt of a tile hold the next expert's routes or TMA
// zero fill: they only feed output columns that are not stored.
// Requires from the including file: Q_H, X_FF, X_NE, X_TOPK, F2Mat, F2Raw, f2_u2f, pack_h2, sel_byte, unpack6.
#pragma once
#include "cuda/kernels/prefill/wgmma_ops.cuh"

// Arch guard: the device code needs sm_90a (wgmma, setmaxnreg, TMA). In any other device pass (sm_80/89/90/120 builds) the kernel body
// is a trap stub so the file still compiles; hosts call wg_supported() once and fall back to FGEMM2 when it returns false.
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WG_DEVICE_STUB 1
#endif
__global__ void wg_probe_k(int* f) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  *f = 1;
#else
  *f = 0;
#endif
}
static bool wg_supported() {   // true only if this binary carries sm_90a code and runs on it
  int* d = nullptr; int h = 0;
  if (cudaMalloc(&d, 4) != cudaSuccess) { cudaGetLastError(); return false; }
  wg_probe_k<<<1, 1>>>(d);
  const bool ok = cudaGetLastError() == cudaSuccess && cudaMemcpy(&h, d, 4, cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(d); cudaGetLastError();
  return ok && h == 1;
}
#ifndef WG_SA
#define WG_SA 2            // decoded-weight (A) ring stages
#endif
#ifndef WG_DA
#define WG_DA 3            // TMA prefetch distance (stages); B ring = WG_DA + WG_SA stages, raw ring = WG_DA + 1
#endif
#ifndef WG_PREG
#define WG_PREG 56         // producer registers after setmaxnreg
#endif
#ifndef WG_CREG
#define WG_CREG 224        // consumer registers after setmaxnreg (128*WG_PREG + 256*WG_CREG <= 65536)
#endif
static constexpr int WG_M = 128;            // output features per CTA
static constexpr int WG_TM = 128;           // routes per tile (max N)
static constexpr int WG_MATB = 8448;        // raw bytes per (matrix, 8 tiles, stage): see WgFmt
static constexpr int WG_SB = WG_DA + WG_SA; // activation (B) ring stages
static constexpr int WG_RS = WG_DA + 1;     // raw ring stages
static constexpr int WG_NP = 128;           // producer threads
static constexpr int WG_THREADS = WG_NP + 256;
static constexpr int WG_OLD = 72;           // epilogue staging row stride (halves)
__host__ __device__ constexpr int wg_aslot(int nmat) { return nmat * WG_M * 128; }
__host__ __device__ constexpr int wg_bslot() { return WG_TM * 128; }
__host__ __device__ constexpr int wg_rawslot(int nmat) { return nmat * WG_MATB; }
__host__ __device__ constexpr int wg_rawbytes(int nmat) {
  return WG_RS * wg_rawslot(nmat) > 2 * WG_TM * WG_OLD * 2 ? WG_RS * wg_rawslot(nmat) : 2 * WG_TM * WG_OLD * 2; }
__host__ __device__ constexpr int wg_moff(int nmat) { return WG_SA * wg_aslot(nmat) + WG_SB * wg_bslot() + wg_rawbytes(nmat); }   // mbarriers
__host__ __device__ constexpr int wg_smem(int nmat) { return 1024 + wg_moff(nmat) + 8 * (WG_RS + WG_SB); }

#ifdef WG_NOFENCE  // ablation only (unsafe)
__device__ __forceinline__ void wg_fence_async() {}
#else
__device__ __forceinline__ void wg_fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
#endif
__device__ __forceinline__ void wg_bsync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_barrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit_mma() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait_mma() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void wg_fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void wg_mbar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_mbar_expect(uint32_t b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void wg_mbar_wait(uint32_t b, uint32_t parity) {
  asm volatile("{\n.reg .pred P;\nWG_WAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n@!P bra WG_WAIT_%=;\n}\n" :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void wg_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(b) : "memory");
}
__device__ __forceinline__ void wg_tma3d(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t b) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               :: "r"(dst), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(c2), "r"(b) : "memory");
}
__device__ __forceinline__ void wg_tma2d(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t b) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(b) : "memory");
}
// low word of a K-major 128B-swizzle smem descriptor (start address >> 4, LBO = 1); high word (SBO = 1024 B, layout 1) is built in wg_mma32
__device__ __forceinline__ uint32_t wg_dlo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t wg_desc64(uint32_t addr) { return (uint64_t)wg_dlo(addr) | ((uint64_t)0x40000040u << 32); }

#ifdef WG_PROF   // instrumentation only: cycle totals of producer thread 0 / consumer thread 0 phases
__device__ unsigned long long wg_prof[16];
#define WG_TS(v) const long long v = clock64()
#define WG_ACC(i, d) do { if (prof) atomicAdd(&wg_prof[i], (unsigned long long)(d)); } while (0)
#else
#define WG_TS(v)
#define WG_ACC(i, d)
#endif

// raw slot layout per matrix (WG_MATB bytes), segments of the 8 tiles t of the CTA ([t][bytes]):
//   Q4_K/Q5_K: quants [0,4096) 8x512, Q5_K high bits [4096,5120) 8x128, meta [5120,7168) 8x256 (16 rows x uint4), d [7168,7680) 8x64 (16 x half2)
//   Q6_K:      quants [0,4096) 8x512, high bits [4096,6144) 8x256, int8 scales [6144,8192) 8x256, d [8192,8448) 8x32 (16 x half)
// each segment is one TMA: 3-D u32 tensor (E words, M = stages (per-stage pieces) or super-blocks, tiles), box (E, 1, 8)
template <int FMT> struct WgFmt {
  static constexpr int NSEG = FMT == 0 ? 3 : 4;
  static constexpr int BYTES = FMT == 0 ? 8 * (512 + 256 + 64) : FMT == 1 ? 8 * (512 + 128 + 256 + 64) : 8 * (512 + 256 + 256 + 32);
  __host__ __device__ static constexpr int off(int sg) { return FMT == 2 ? (sg == 0 ? 0 : sg == 1 ? 4096 : sg == 2 ? 6144 : 8192)
                                                                   : (sg == 0 ? 0 : sg == 1 ? 5120 : sg == 2 ? 7168 : 4096); }
  __host__ __device__ static constexpr int words(int sg) { return FMT == 2 ? (sg == 0 ? 128 : sg == 1 ? 64 : sg == 2 ? 64 : 8)
                                                                     : (sg == 0 ? 128 : sg == 1 ? 64 : sg == 2 ? 16 : 32); }
  __host__ __device__ static constexpr bool perstage(int sg) { return FMT == 2 ? sg < 2 : (sg == 0 || sg == 3); }
};
struct WgMat { CUtensorMap t[4]; };            // TMA descriptors of the segments of one matrix (all experts)
template <int FMT>
__device__ __forceinline__ void wg_read_raw(F2Raw& r, const unsigned char* raw, int tt, int lane, int g) {
  if (FMT == 2) {
    r.w = *(const uint4*)(raw + tt * 512 + lane * 16); r.h6 = *(const uint2*)(raw + 4096 + tt * 256 + lane * 8);
    r.mA = *(const uint4*)(raw + 6144 + tt * 256 + g * 16); r.mB = *(const uint4*)(raw + 6144 + tt * 256 + (g + 8) * 16);
    r.dA = *(const unsigned short*)(raw + 8192 + tt * 32 + g * 2); r.dB = *(const unsigned short*)(raw + 8192 + tt * 32 + (g + 8) * 2);
  } else {
    r.w = *(const uint4*)(raw + tt * 512 + lane * 16); r.qh = FMT == 1 ? *(const uint32_t*)(raw + 4096 + tt * 128 + lane * 4) : 0u;
    r.mA = *(const uint4*)(raw + 5120 + tt * 256 + g * 16); r.mB = *(const uint4*)(raw + 5120 + tt * 256 + (g + 8) * 16);
    r.dA = *(const uint32_t*)(raw + 7168 + tt * 64 + g * 4); r.dB = *(const uint32_t*)(raw + 7168 + tt * 64 + (g + 8) * 4);
  }
}
// same arithmetic as f2_decode (bit-identical fp16 weights); o[kb] = {row g cols 0-1, row g+8 cols 0-1, row g cols 2-3, row g+8 cols 2-3}
// of the 4 physical columns kb*16 + t4*4 + i of the stage
template <int FMT>
__device__ __forceinline__ void wg_decode(uint4 (&o)[4], const F2Raw& r, int qq) {
  if (FMT == 2) {
    const float dG = __half2float(__ushort_as_half((unsigned short)r.dA)), dG8 = __half2float(__ushort_as_half((unsigned short)r.dB));
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int st = qq * 4 + u;
      const uint32_t a = __vadd4(unpack6(u, r.w.x, r.w.y, r.h6.x), 0x20202020u), b = __vadd4(unpack6(u, r.w.z, r.w.w, r.h6.y), 0x20202020u);
      const float R = dG * (float)(int8_t)sel_byte(r.mA, st), R8 = dG8 * (float)(int8_t)sel_byte(r.mB, st);
      float va[4], vb[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        va[i] = R * (f2_u2f((a >> (8 * i)) & 0xFFu) - 32.f);
        vb[i] = R8 * (f2_u2f((b >> (8 * i)) & 0xFFu) - 32.f);
      }
      o[u] = make_uint4(pack_h2(va[0], va[1]), pack_h2(vb[0], vb[1]), pack_h2(va[2], va[3]), pack_h2(vb[2], vb[3]));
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
        o[hl * 2 + kh] = make_uint4(pack_h2(va[0], va[1]), pack_h2(vb[0], vb[1]), pack_h2(va[2], va[3]), pack_h2(vb[2], vb[3]));
      }
    }
  }
}

// Faster decode with the same values bit for bit: the byte-wise nibble/6-bit codes are expanded once per 32-bit word and every value is
// built with one PRMT into the 2^23 magic float, so each value costs PRMT + FADD + FFMA (Q4_K/Q5_K, same FADD/FFMA as f2_decode) or
// PRMT + FADD + FMUL (Q6_K: (2^23 + c) - (2^23 + 32) == f2_u2f(c) - 32 exactly). Scales use the same magic conversion (exact).
__device__ __forceinline__ float wg_m2f(uint32_t word, uint32_t sel) {     // float of byte `sel` (0..3) of word, exact
  return __int_as_float(__byte_perm(word, 0x4B000000u, 0x7540u + sel)) - 8388608.f; }
__device__ __forceinline__ float wg_b2f(uint32_t b) { return __int_as_float(0x4B000000u | b) - 8388608.f; }   // b < 2^23
template <int FMT>
__device__ __forceinline__ void wg_decode_fast(uint4 (&o)[4], const F2Raw& r, int qq) {
  if (FMT == 2) {
    const float dG = __half2float(__ushort_as_half((unsigned short)r.dA)), dG8 = __half2float(__ushort_as_half((unsigned short)r.dB));
    const uint32_t m = 0x0F0F0F0Fu, h3 = 0x03030303u;
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int st = qq * 4 + u;
      const uint32_t Wa = u < 2 ? r.w.x : r.w.y, Wb = u < 2 ? r.w.z : r.w.w, sh = (u & 1) * 4;
      const uint32_t a = ((Wa >> sh) & m) | (((r.h6.x >> (2 * u)) & h3) << 4), b = ((Wb >> sh) & m) | (((r.h6.y >> (2 * u)) & h3) << 4);
      const float R = dG * (float)(int8_t)sel_byte(r.mA, st), R8 = dG8 * (float)(int8_t)sel_byte(r.mB, st);
      float va[4], vb[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        va[i] = R * (__int_as_float(__byte_perm(a, 0x4B000000u, 0x7540u + i)) - 8388640.f);
        vb[i] = R8 * (__int_as_float(__byte_perm(b, 0x4B000000u, 0x7540u + i)) - 8388640.f);
      }
      o[u] = make_uint4(pack_h2(va[0], va[1]), pack_h2(vb[0], vb[1]), pack_h2(va[2], va[3]), pack_h2(vb[2], vb[3]));
    }
  } else {
    const float2 dA = __half22float2(*(const half2*)&r.dA), dB = __half22float2(*(const half2*)&r.dB);
#pragma unroll
    for (int hl = 0; hl < 2; hl++) {
      const int j = qq * 2 + hl, sh = hl * 4;
      const float Af = dA.x * wg_b2f(sel_byte(r.mA, j)), Bf = dA.y * wg_b2f(sel_byte(r.mA, 8 + j));
      const float Ag = dB.x * wg_b2f(sel_byte(r.mB, j)), Bg = dB.y * wg_b2f(sel_byte(r.mB, 8 + j));
#pragma unroll
      for (int kh = 0; kh < 2; kh++) {
        uint32_t wa = ((kh ? r.w.y : r.w.x) >> sh) & 0x0F0F0F0Fu, wb = ((kh ? r.w.w : r.w.z) >> sh) & 0x0F0F0F0Fu;
        if (FMT == 1) {
          const uint32_t na = (r.qh >> (4 * (hl * 4 + 0 * 2 + kh))) & 15u, nb = (r.qh >> (4 * (hl * 4 + 1 * 2 + kh))) & 15u;
          wa |= ((na * 0x00204081u) & 0x01010101u) << 4; wb |= ((nb * 0x00204081u) & 0x01010101u) << 4;
        }
        float va[4], vb[4];
#pragma unroll
        for (int i = 0; i < 4; i++) { va[i] = Af * wg_m2f(wa, i) - Bf; vb[i] = Ag * wg_m2f(wb, i) - Bg; }
        o[hl * 2 + kh] = make_uint4(pack_h2(va[0], va[1]), pack_h2(vb[0], vb[1]), pack_h2(va[2], va[3]), pack_h2(vb[2], vb[3]));
      }
    }
  }
}

// per-CTA context shared by the producer and consumer code
struct WgCtx {
  uint32_t sb, mbR, mbB;          // smem base (shared window), raw / activation mbarriers
  unsigned char* gb;              // generic smem base
  int nt, j0, NP16, ttile, FB;
};
// TMA for stage s (one thread): activations (N/16 boxes of 16 routes) and the raw weight segments of the CTA's 8 tiles per matrix
template <int NMAT, int FMT>
__device__ __forceinline__ void wg_issue(const WgCtx& c, const CUtensorMap* tmap, const WgMat* w0, const WgMat* w1, int s) {
  constexpr int BOFF = WG_SA * wg_aslot(NMAT), ROFF = BOFF + WG_SB * wg_bslot();
  const uint32_t bB = c.mbB + 8 * (s % WG_SB), bR = c.mbR + 8 * (s % WG_RS);
  wg_mbar_expect(bB, c.NP16 * 16 * 128); wg_mbar_expect(bR, NMAT * WgFmt<FMT>::BYTES);
  const uint32_t dB = c.sb + BOFF + (s % WG_SB) * wg_bslot();
  for (int i = 0; i < c.NP16; i++) wg_tma2d(dB + i * 16 * 128, tmap, s * 64, c.j0 + 16 * i, bB);
  const uint32_t dR = c.sb + ROFF + (s % WG_RS) * wg_rawslot(NMAT);
#pragma unroll
  for (int mt = 0; mt < NMAT; mt++)
#pragma unroll
    for (int sg = 0; sg < WgFmt<FMT>::NSEG; sg++)
      wg_tma3d(dR + mt * WG_MATB + WgFmt<FMT>::off(sg), &(mt ? w1 : w0)->t[sg], 0, WgFmt<FMT>::perstage(sg) ? s : (s >> 2), c.ttile, bR);
}
// decode unit (matrix mt, 16-row tile tt) of stage t: raw ring -> 128B-swizzled A ring (one warp)
template <int NMAT, int FMT>
__device__ __forceinline__ void wg_unit(const WgCtx& c, int t, int mt, int tt, int lane) {
  constexpr int BOFF = WG_SA * wg_aslot(NMAT), ROFF = BOFF + WG_SB * wg_bslot();
  const int g = lane >> 2, t4 = lane & 3;
  const unsigned char* raw = c.gb + ROFF + (t % WG_RS) * wg_rawslot(NMAT) + mt * WG_MATB;
  F2Raw r; wg_read_raw<FMT>(r, raw, tt, lane, g);
  uint4 o[4];
#ifdef WG_NODEC   // ablation only (wrong results)
  o[0] = r.w; o[1] = r.mA; o[2] = r.mB; o[3] = make_uint4(r.dA, r.dB, r.qh, r.h6.x);
#elif defined(WG_SLOWDEC)
  wg_decode<FMT>(o, r, t & 3);
#else
  wg_decode_fast<FMT>(o, r, t & 3);
#endif
  unsigned char* Am = c.gb + (t % WG_SA) * wg_aslot(NMAT) + mt * WG_M * 128;
  const int f0 = 16 * tt + g, f1 = f0 + 8;
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const int c16 = kb * 2 + (t4 >> 1), bo = (t4 & 1) * 8;
    *(uint2*)(Am + f0 * 128 + ((c16 ^ (f0 & 7)) << 4) + bo) = make_uint2(o[kb].x, o[kb].z);
    *(uint2*)(Am + f1 * 128 + ((c16 ^ (f1 & 7)) << 4) + bo) = make_uint2(o[kb].y, o[kb].w);
  }
}

// Each consumer warp decodes the units of its own warpgroup's rows (tile 4cw+w; both matrices for gate/up) for stage s+1 while wgmma(s)
// runs, so the A ring needs only warpgroup-local barriers (id 1 + cw). Producer warp 0 is the TMA issuer: before issuing stage s >= WG_DA it
// syncs released[(s-4) % 4] (ids 3..6, 32 + 256 threads), which every consumer thread arrives at once wgmma(s-4) retired (stage s-4 was
// decoded even earlier) -- this frees raw slot s % 4 and activation slot s % 5.
template <int NMAT, int FMT, int N, int NST, int NOUT>
__device__ __forceinline__ void wg_consume(const WgCtx& c, int cw, int ct, half* outp) {
  constexpr int SA = WG_SA, BOFF = SA * wg_aslot(NMAT);
  const int cwarp = ct >> 5, lane = ct & 31;
#ifdef WG_PROF
  const bool prof = cw == 0 && ct == 0;
#endif
  auto decode = [&](int s) {
#pragma unroll
    for (int mt = 0; mt < NMAT; mt++) wg_unit<NMAT, FMT>(c, s, mt, 4 * cw + cwarp, lane);
    wg_fence_async();
  };
  wg_mbar_wait(c.mbR, 0);
  decode(0);
  float acc[NMAT][N / 2];
#pragma unroll
  for (int a = 0; a < NMAT; a++)
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[a][i] = 0.f;
#ifdef WG_UNROLL
#pragma unroll WG_UNROLL
#else
#pragma unroll 1
#endif
  for (int st = 0; st < NST; st++) {
    WG_TS(c0);
    wg_bsync(1 + cw, 128);                                            // all 4 warps' parts of A(st) written
    wg_mbar_wait(c.mbB + 8 * (st % WG_SB), (st / WG_SB) & 1);
    WG_TS(c1);
    const uint32_t sa = c.sb + (st % SA) * wg_aslot(NMAT) + cw * 64 * 128, sbB = c.sb + BOFF + (st % WG_SB) * wg_bslot();
#ifdef WG_FOPS
#pragma unroll
    for (int a = 0; a < NMAT; a++)
#pragma unroll
      for (int i = 0; i < N / 2; i++) wg_fence_reg(acc[a][i]);
#endif
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4 * NMAT; q++)
#ifndef WG_NOMMA  // ablation only
#ifdef WG_DESC64
      wg_mma<N>(acc[q % NMAT], wg_desc64(sa + (q % NMAT) * WG_M * 128 + (q / NMAT) * 32), wg_desc64(sbB + (q / NMAT) * 32));
#else
      wg_mma32<N>(acc[q % NMAT], wg_dlo(sa + (q % NMAT) * WG_M * 128 + (q / NMAT) * 32), wg_dlo(sbB + (q / NMAT) * 32));
#endif
#else
      ;
#endif
    wg_commit_mma();
    WG_TS(c2);
#ifdef WG_XITER   // wgmma(st) left in flight across the loop back edge: ptxas then serializes every wgmma (C7514); kept for reference
    wg_wait_mma<1>();
#ifdef WG_FOPS
#pragma unroll
    for (int a = 0; a < NMAT; a++)
#pragma unroll
      for (int i = 0; i < N / 2; i++) wg_fence_reg(acc[a][i]);
#endif
    if (st >= 1 && st - 1 + 4 < NST) wg_barrive(3 + (st - 1) % 4, 32 + 256);
    WG_TS(c3);
    if (st + 1 < NST) { wg_mbar_wait(c.mbR + 8 * ((st + 1) % WG_RS), ((st + 1) / WG_RS) & 1); decode(st + 1); }
#else             // default: wgmma(st) retires within the iteration, overlapping the decode of stage st+1
    WG_TS(c3);
    if (st + 1 < NST) { wg_mbar_wait(c.mbR + 8 * ((st + 1) % WG_RS), ((st + 1) / WG_RS) & 1); WG_TS(c3b); WG_ACC(7, c3b - c3); decode(st + 1); }
    wg_wait_mma<0>();
    if (st + 4 < NST) wg_barrive(3 + st % 4, 32 + 256);
#endif
    WG_TS(c4); WG_ACC(8, c1 - c0); WG_ACC(9, c2 - c1); WG_ACC(10, c3 - c2); WG_ACC(6, c4 - c3); WG_ACC(5, 1);
  }
  wg_wait_mma<0>();
#pragma unroll
  for (int a = 0; a < NMAT; a++)
#pragma unroll
    for (int i = 0; i < N / 2; i++) wg_fence_reg(acc[a][i]);
  wg_bsync(1 + cw, 128);
  // epilogue: acc[a][4j+i] = (feature 16*warp + g + 8*(i>>1), route 8j + 2t4 + (i&1)); staged [route][64 features] (16-byte chunks
  // XOR-swizzled by route) in this warpgroup's own rows of A slots 0 (routes 0-63) and 1 (routes 64-127)
  const int g = lane >> 2, t4 = lane & 3;
  half* O0 = (half*)(c.gb + cw * 64 * 128); half* O1 = (half*)(c.gb + wg_aslot(NMAT) + cw * 64 * 128);
#pragma unroll
  for (int j = 0; j < N / 8; j++)
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int rr = 8 * j + 2 * t4 + (i & 1), fl = 16 * cwarp + g + 8 * (i >> 1);
      half* O = j < 8 ? O0 : O1; const int r6 = rr & 63;
      half v;
      if (NMAT == 2) {
        const float a = __half2float(__float2half(acc[0][4 * j + i])), u = __half2float(__float2half(acc[NMAT - 1][4 * j + i]));
        v = __float2half(a / (1.f + __expf(-a)) * u);
      } else v = __float2half(acc[0][4 * j + i]);
      O[r6 * 64 + (((fl >> 3) ^ (r6 & 7)) << 3) + (fl & 7)] = v;
    }
  wg_bsync(1 + cw, 128);
  for (int q = ct; q < N * 8; q += 128) {
    const int rr = q >> 3, cc = q & 7, r6 = rr & 63;
    const half* O = rr < 64 ? O0 : O1;
    if (rr < c.nt) *(uint4*)(outp + (size_t)(c.j0 + rr) * NOUT + c.FB * WG_M + cw * 64 + cc * 8) = *(const uint4*)(O + r6 * 64 + ((cc ^ (r6 & 7)) << 3));
  }
}

// grid (NOUT / 128, maxt), block WG_THREADS, dynamic smem wg_smem(NMAT)
// tmap: route-sorted activations [routes][K] fp16 (gate/up: xg from moe_gather; down: Fg), box 64 x 16, 128B swizzle (wg_tmap)
// w0, w1: weight segment descriptors (wg_wmat) of gate/up (NMAT = 2) or down (w0)
template <int NMAT, int FMT>
__global__ void __launch_bounds__(WG_THREADS, 1) moe_wg(const __grid_constant__ CUtensorMap tmap, const __grid_constant__ WgMat w0,
                                                       const __grid_constant__ WgMat w1, const int* cnt, const int* off, const int* tiles,
                                                       const int* ntiles, half* outp) {
#ifdef WG_DEVICE_STUB
  __trap();
#else
  constexpr int K = NMAT == 2 ? Q_H : X_FF, NOUT = NMAT == 2 ? X_FF : Q_H, NST = K / 64, SA = WG_SA, DA = WG_DA;
  static_assert(NST > DA, "pipeline deeper than K");
  static_assert(WG_RS == 4 && WG_SB == 5, "released[] barrier scheme assumes WG_DA = 3, WG_SA = 2");
  extern __shared__ __align__(1024) unsigned char wg_smem_raw[];
  const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(wg_smem_raw), pad = (1024u - (s0 & 1023u)) & 1023u;
  WgCtx c;
  c.gb = wg_smem_raw + pad; c.sb = s0 + pad; c.mbR = c.sb + wg_moff(NMAT); c.mbB = c.mbR + 8 * WG_RS;
  const int TB = blockIdx.y; c.FB = blockIdx.x;
  if (TB >= *ntiles) return;
  const int tv = tiles[TB], e = tv & 0xffff, c0 = (tv >> 16) * WG_TM;
  c.nt = min(WG_TM, cnt[e] - c0); c.j0 = off[e] + c0; c.NP16 = (c.nt + 15) >> 4;   // N = 16 * NP16
  c.ttile = e * (NOUT / 16) + c.FB * 8;
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&tmap) : "memory");
#pragma unroll
    for (int sg = 0; sg < WgFmt<FMT>::NSEG; sg++) {
      asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&w0.t[sg]) : "memory");
      if (NMAT == 2) asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&w1.t[sg]) : "memory");
    }
    for (int i = 0; i < WG_RS + WG_SB; i++) wg_mbar_init(c.mbR + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < WG_NP) {
    // ---------------------------------------------------------------- producer warpgroup: warp 0 = TMA issuer, warps 1-3 idle
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(WG_PREG));
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x;
    if (lane == 0) for (int s = 0; s < DA; s++) wg_issue<NMAT, FMT>(c, &tmap, &w0, &w1, s);
#pragma unroll 1
    for (int s = DA; s < NST; s++) {
      if (s >= 4) wg_bsync(3 + (s - 4) % 4, 32 + 256);
      if (lane == 0) wg_issue<NMAT, FMT>(c, &tmap, &w0, &w1, s);
    }
  } else {
    // ---------------------------------------------------------------- consumer warpgroups
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(WG_CREG));
    const int cw = (threadIdx.x - WG_NP) >> 7, ct = threadIdx.x & 127;
    switch (c.NP16) {
      case 1: wg_consume<NMAT, FMT, 16, NST, NOUT>(c, cw, ct, outp); break;
      case 2: wg_consume<NMAT, FMT, 32, NST, NOUT>(c, cw, ct, outp); break;
      case 3: wg_consume<NMAT, FMT, 48, NST, NOUT>(c, cw, ct, outp); break;
      case 4: wg_consume<NMAT, FMT, 64, NST, NOUT>(c, cw, ct, outp); break;
      case 5: wg_consume<NMAT, FMT, 80, NST, NOUT>(c, cw, ct, outp); break;
      case 6: wg_consume<NMAT, FMT, 96, NST, NOUT>(c, cw, ct, outp); break;
      case 7: wg_consume<NMAT, FMT, 112, NST, NOUT>(c, cw, ct, outp); break;
      default: wg_consume<NMAT, FMT, 128, NST, NOUT>(c, cw, ct, outp); break;
    }
  }
#endif
}

// host: tensor maps
static PFN_cuTensorMapEncodeTiled_v12000 wg_encoder() {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc) {
#else
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q) != cudaSuccess || !enc) {
#endif
      fprintf(stderr, "wg_tmap: cuTensorMapEncodeTiled unavailable\n"); exit(1); }
  }
  return enc;
}
// activations [rows][K] fp16 (row pitch K*2 bytes), box 64 x 16, 128B swizzle; rows past `rows` read as zero
static CUtensorMap wg_tmap(const half* base, int K, size_t rows) {
  PFN_cuTensorMapEncodeTiled_v12000 enc = wg_encoder();
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, 16}, es[2] = {1, 1};
  const CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, (void*)base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "wg_tmap: encode failed (%d)\n", (int)r); exit(1); }
  return m;
}
// weight segment descriptors of one repacked matrix (fmt 0 Q4_K, 1 Q5_K, 2 Q6_K; rows = all experts' rows, K columns)
template <int FMT>
static WgMat wg_wmat_t(const F2Mat& m, size_t rows, int K) {
  PFN_cuTensorMapEncodeTiled_v12000 enc = wg_encoder();
  WgMat w; memset(&w, 0, sizeof w);
  const void* base[4] = {m.p0, FMT == 2 ? m.p1 : m.p1, FMT == 2 ? m.p2 : m.p2, FMT == 2 ? m.p3 : m.p3};
  // segment sg -> source array: Q4/Q5: 0 quants p0, 1 meta p1, 2 d p2, 3 qh p3; Q6: 0 quants p0, 1 high p1, 2 scales p2, 3 d p3
  const int NSB = K / 256; const cuuint64_t T = rows / 16;
  for (int sg = 0; sg < WgFmt<FMT>::NSEG; sg++) {
    const void* p = base[FMT == 2 ? sg : (sg == 0 ? 0 : sg == 1 ? 1 : sg == 2 ? 2 : 3)];
    const cuuint64_t E = WgFmt<FMT>::words(sg), M = WgFmt<FMT>::perstage(sg) ? NSB * 4 : NSB;
    const cuuint64_t dims[3] = {E, M, T}, strides[2] = {E * 4, E * 4 * M};
    const cuuint32_t box[3] = {(cuuint32_t)E, 1, 8}, es[3] = {1, 1, 1};
    const CUresult r = enc(&w.t[sg], CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, (void*)p, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                           CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "wg_wmat: encode failed (%d) seg %d\n", (int)r, sg); exit(1); }
  }
  return w;
}
static WgMat wg_wmat(const F2Mat& m, int fmt, size_t rows, int K) {
  return fmt == 2 ? wg_wmat_t<2>(m, rows, K) : fmt == 1 ? wg_wmat_t<1>(m, rows, K) : wg_wmat_t<0>(m, rows, K);
}
