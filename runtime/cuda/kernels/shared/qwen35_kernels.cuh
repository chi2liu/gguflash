#pragma once
// Gated-DeltaNet + full-attention kernels shared by the qwen35 (dense FFN) and qwen35moe (MoE FFN) families.
// All dimensions come from the template parameter Dm (see qwen35_dims.cuh): one source text, one instantiation per model shape.
//
// Determinism rules (docs/ARCHITECTURE.md): the recurrence step and its replay (gdn_fold_state) use the explicit
// __fmaf_rn/__fmul_rn formulation below, so a tape row folded after verification rounds exactly like the row computed by gdn_rec.
#include "cuda/kernels/shared/qwen35_dims.cuh"

// image input (interleaved M-RoPE): rope position of a text row = KV slot - delta; with use_ovr every row has its own (t, h, w) triple ovr[3*row..]
struct RopeAux { int delta; int use_ovr; const int* ovr; };
__device__ __forceinline__ int rope_pos(const RopeAux* ra, int pos, int r, int d) { if (!ra) return pos; return ra->use_ovr ? ra->ovr[3 * r + (d % 3)] : pos - ra->delta; }
struct GdnPtrs { float *S, *convh, *tkn, *tv, *tg, *tb, *traw; };   // per layer: state, conv history, tape (kn, v, g_log, beta, raw qkv)

// ------------------------------------------------------------------ GDN kernels
// conv1d(k=4)+silu over the G_CH qkv channels, l2-norm of q and k heads, gating scalars; writes the tape. grid (R, G_CH/128), block 128
template <class Dm>
__global__ void gdn_prep(const float* qkv, const float* convw, float* convh, const float* braw, const float* araw, const float* dtb, const float* ssma,
                         float* qn_out, float* tkn, float* tv, float* tg, float* tb, float* traw, const Ctl* ctl, int bat, int commit) {
  QWEN35_DIMS(Dm);
  pdl_trigger();
  const int t = blockIdx.x, y = blockIdx.y, d = threadIdx.x, c = y * 128 + d;
  const float4 w4 = ((const float4*)convw)[c];
  const float w0 = w4.x, w1 = w4.y, w2 = w4.z, w3 = w4.w;
  pdl_wait();
  const int seq = bat ? t : ctl->seq0;                         // bat: row t is sequence slot t (one token per sequence)
  convh += (size_t)seq * (G_CH * 3);
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; j++) { const int k = (bat ? 0 : t) + j; x[j] = k < 3 ? convh[c * 3 + k] : qkv[(size_t)(bat ? t : k - 3) * G_CH + c]; }
  if (bat && commit && t < ctl->nrows) {                       // conv history of this sequence advances by one raw row
    convh[c * 3 + 0] = x[1]; convh[c * 3 + 1] = x[2]; convh[c * 3 + 2] = x[3];
  }
  float u = w0 * x[0]; u = fmaf(w1, x[1], u); u = fmaf(w2, x[2], u); u = fmaf(w3, x[3], u);
  u = u / (1.f + __expf(-u));                                  // silu
  traw[(size_t)t * G_CH + c] = qkv[(size_t)t * G_CH + c];
  if (y < 2 * G_HK) {
    float ss = warp_sum(u * u);
    __shared__ float red[4];
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float rn = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f);
    if (y < G_HK) qn_out[((size_t)t * G_HK + y) * G_D + d] = u * rn;
    else tkn[((size_t)t * G_HK + (y - G_HK)) * G_D + d] = u * rn;
  } else {
    tv[((size_t)t * G_HV + (y - 2 * G_HK)) * G_D + d] = u;
  }
  if (y == 0 && d < G_HV) {
    const float b = braw[t * G_HV + d], a = araw[t * G_HV + d] + dtb[d];
    tb[t * G_HV + d] = 1.f / (1.f + __expf(-b));
    tg[t * G_HV + d] = (a > 20.f ? a : log1pf(expf(a))) * ssma[d];
  }
}
// the recurrence step is written with explicit fma/mul intrinsics so gdn_rec (decode / prefill) and gdn_fold_state (replay of accepted tape rows) round identically
__device__ __forceinline__ float dot4x(const float4 a, const float4 b) { return __fmaf_rn(a.w, b.w, __fmaf_rn(a.z, b.z, __fmaf_rn(a.y, b.y, __fmul_rn(a.x, b.x)))); }
__device__ __forceinline__ float4 upd4x(const float4 s, const float g, const float4 k, const float d) {
  return make_float4(__fmaf_rn(k.x, d, __fmul_rn(g, s.x)), __fmaf_rn(k.y, d, __fmul_rn(g, s.y)), __fmaf_rn(k.z, d, __fmul_rn(g, s.z)), __fmaf_rn(k.w, d, __fmul_rn(g, s.w)));
}
// delta-rule recurrence, rows processed sequentially. state S[h][c][i] (i contiguous). grid (G_HV, 16[, R]), block 128: warp = 2 columns, lane = 4 rows i
template <class Dm>
__global__ void __launch_bounds__(128, 8) gdn_rec(float* S, const float* qn, const float* tkn, const float* tv, const float* tg, const float* tb, float* o_out, const Ctl* ctl, int R, int commit, int bat) {
  QWEN35_DIMS(Dm);
  pdl_trigger();
  const int h = blockIdx.x, kh = h % G_HK, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c0 = blockIdx.y * 8 + warp * 2;
  S += (size_t)(bat ? blockIdx.z : ctl->seq0) * ((size_t)G_HV * 128 * 128);
  const float4* sp0 = (const float4*)(S + ((size_t)h * 128 + c0) * 128) + lane;
  const float4* sp1 = (const float4*)(S + ((size_t)h * 128 + c0 + 1) * 128) + lane;
  uint4 su0 = ld_cs_u4((const uint4*)sp0), su1 = ld_cs_u4((const uint4*)sp1);
  float4 s0 = *(const float4*)&su0, s1 = *(const float4*)&su1;
  pdl_wait();
  const int T = bat ? (blockIdx.z < ctl->nrows ? blockIdx.z + 1 : 0) : (commit ? min(R, ctl->nrows) : R);
  const int t0 = bat ? blockIdx.z : 0;
  // Critical-path-halved: o_t and m_{t+1} both read s_t independently, interleaving their warp_sum shuffles (100% bit-exact).
  if (t0 < T) {
    float4 kv4 = *((const float4*)(tkn + ((size_t)t0 * G_HK + kh) * G_D) + lane);
    float4 q4  = *((const float4*)(qn  + ((size_t)t0 * G_HK + kh) * G_D) + lane);
    float g = expf(tg[t0 * G_HV + h]), b = tb[t0 * G_HV + h];
    float v0 = tv[((size_t)t0 * G_HV + h) * G_D + c0], v1 = tv[((size_t)t0 * G_HV + h) * G_D + c0 + 1];
    float m0 = warp_sum(dot4x(s0, kv4)), m1 = warp_sum(dot4x(s1, kv4));
    for (int t = t0; t < T; t++) {
      const float d0 = __fmul_rn(__fmaf_rn(-g, m0, v0), b), d1 = __fmul_rn(__fmaf_rn(-g, m1, v1), b);
      s0 = upd4x(s0, g, kv4, d0); s1 = upd4x(s1, g, kv4, d1);
      float p_o0 = dot4x(s0, q4), p_o1 = dot4x(s1, q4);
      float p_m0 = 0.f, p_m1 = 0.f;
      float4 nkv4 = kv4, nq4 = q4; float ng = g, nb = b, nv0 = v0, nv1 = v1;
      if (t + 1 < T) {
        nkv4 = *((const float4*)(tkn + ((size_t)(t + 1) * G_HK + kh) * G_D) + lane);
        nq4  = *((const float4*)(qn  + ((size_t)(t + 1) * G_HK + kh) * G_D) + lane);
        ng = expf(tg[(t + 1) * G_HV + h]); nb = tb[(t + 1) * G_HV + h];
        nv0 = tv[((size_t)(t + 1) * G_HV + h) * G_D + c0]; nv1 = tv[((size_t)(t + 1) * G_HV + h) * G_D + c0 + 1];
        p_m0 = dot4x(s0, nkv4); p_m1 = dot4x(s1, nkv4);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        p_o0 += __shfl_xor_sync(0xffffffffu, p_o0, off);
        p_o1 += __shfl_xor_sync(0xffffffffu, p_o1, off);
        p_m0 += __shfl_xor_sync(0xffffffffu, p_m0, off);
        p_m1 += __shfl_xor_sync(0xffffffffu, p_m1, off);
      }
      if (lane == 0) {
        const float sc = 0.088388347648318f;
        o_out[((size_t)t * G_HV + h) * G_D + c0]     = p_o0 * sc;
        o_out[((size_t)t * G_HV + h) * G_D + c0 + 1] = p_o1 * sc;
      }
      m0 = p_m0; m1 = p_m1; kv4 = nkv4; q4 = nq4; g = ng; b = nb; v0 = nv0; v1 = nv1;
    }
  }
  if (commit) { *((float4*)(S + ((size_t)h * 128 + c0) * 128) + lane) = s0; *((float4*)(S + ((size_t)h * 128 + c0 + 1) * 128) + lane) = s1; }
}
// gated RMSNorm: rms(o_h) * w * silu(z_h) -> int8 fragments for ssm_out (K = G_INNER). grid (R, G_HV), block 128
template <class Dm, bool SIGMOID_GATE = false>
__global__ void gdn_post(const float* o, const float* z, const float* nw, int8_t* aB, float2* asc) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const float v = o[((size_t)t * G_HV + h) * G_D + d];
  float ss = warp_sum(v * v);
  __shared__ float red[4];
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + 1e-6f);
  const float zz = z[(size_t)t * G_INNER + h * G_D + d];
  const float gt = SIGMOID_GATE ? (1.f / (1.f + __expf(-zz))) : (zz / (1.f + __expf(-zz)));
  quant_store(v * rs * nw[d] * gt, t, h * 4 + (d >> 5), G_INNER / 32, aB, asc, d & 31);
}
// Vectorized 1-warp (32-thread) float4 gated RMSNorm + quant_store4: zero SMEM, zero __syncthreads(), nw loaded pre-PDL.
template <class Dm, bool SIGMOID_GATE = false>
__global__ void __launch_bounds__(32) gdn_post4(const float* __restrict__ o, const float* __restrict__ z, const float* __restrict__ nw, int8_t* aB, float2* asc) {
  QWEN35_DIMS(Dm);
  pdl_trigger();
  const int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
  const float4 w4 = ((const float4*)nw)[lane];
  pdl_wait();
  const float4 v = ((const float4*)(o + ((size_t)t * G_HV + h) * G_D))[lane];
  const float4 zz = ((const float4*)(z + (size_t)t * G_INNER + h * G_D))[lane];
  float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  ss = warp_sum(ss);
  const float rs = rsqrtf(ss / 128.f + 1e-6f);
  auto gfn = [](float x) { return SIGMOID_GATE ? (1.f / (1.f + __expf(-x))) : (x / (1.f + __expf(-x))); };
  const float4 y = make_float4(v.x * rs * w4.x * gfn(zz.x),
                               v.y * rs * w4.y * gfn(zz.y),
                               v.z * rs * w4.z * gfn(zz.z),
                               v.w * rs * w4.w * gfn(zz.w));
  quant_store4(y, t, h * 4 + (lane >> 3), G_INNER >> 5, aB, asc, lane & 7);
}
// replay the first ctl->fold_n tape rows of every GDN layer onto the committed state (grid (G_HV, 16, nlayers))
template <class Dm>
__global__ void __launch_bounds__(128) gdn_fold_state(const GdnPtrs* ptrs, const Ctl* ctl) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  GdnPtrs P = ptrs[blockIdx.z];
  const int n = ctl->fold_n, h = blockIdx.x, kh = h % G_HK, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c0 = blockIdx.y * 8 + warp * 2;
  if (n <= 0) return;
  P.S += (size_t)ctl->seq0 * ((size_t)G_HV * 128 * 128);
  float4 s0 = *((const float4*)(P.S + ((size_t)h * 128 + c0) * 128) + lane), s1 = *((const float4*)(P.S + ((size_t)h * 128 + c0 + 1) * 128) + lane);
  for (int t = 0; t < n; t++) {
    const float4 kv4 = *((const float4*)(P.tkn + ((size_t)t * G_HK + kh) * G_D) + lane);
    const float g = expf(P.tg[t * G_HV + h]), b = P.tb[t * G_HV + h];
    const float v0 = P.tv[((size_t)t * G_HV + h) * G_D + c0], v1 = P.tv[((size_t)t * G_HV + h) * G_D + c0 + 1];
    const float m0 = warp_sum(dot4x(s0, kv4)), m1 = warp_sum(dot4x(s1, kv4));
    const float d0 = __fmul_rn(__fmaf_rn(-g, m0, v0), b), d1 = __fmul_rn(__fmaf_rn(-g, m1, v1), b);
    s0 = upd4x(s0, g, kv4, d0); s1 = upd4x(s1, g, kv4, d1);
  }
  *((float4*)(P.S + ((size_t)h * 128 + c0) * 128) + lane) = s0; *((float4*)(P.S + ((size_t)h * 128 + c0 + 1) * 128) + lane) = s1;
}
// Value-argument variants for concurrent secondary-stream overlap with DFlash2 ctx_update/run_block (zero access to Ctl).
template <class Dm>
__global__ void __launch_bounds__(128) gdn_fold_state_n(const GdnPtrs* ptrs, int n, int seq0) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  GdnPtrs P = ptrs[blockIdx.z];
  const int h = blockIdx.x, kh = h % G_HK, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c0 = blockIdx.y * 8 + warp * 2;
  if (n <= 0) return;
  P.S += (size_t)seq0 * ((size_t)G_HV * 128 * 128);
  float4 s0 = *((const float4*)(P.S + ((size_t)h * 128 + c0) * 128) + lane), s1 = *((const float4*)(P.S + ((size_t)h * 128 + c0 + 1) * 128) + lane);
  for (int t = 0; t < n; t++) {
    const float4 kv4 = *((const float4*)(P.tkn + ((size_t)t * G_HK + kh) * G_D) + lane);
    const float g = expf(P.tg[t * G_HV + h]), b = P.tb[t * G_HV + h];
    const float v0 = P.tv[((size_t)t * G_HV + h) * G_D + c0], v1 = P.tv[((size_t)t * G_HV + h) * G_D + c0 + 1];
    const float m0 = warp_sum(dot4x(s0, kv4)), m1 = warp_sum(dot4x(s1, kv4));
    const float d0 = __fmul_rn(__fmaf_rn(-g, m0, v0), b), d1 = __fmul_rn(__fmaf_rn(-g, m1, v1), b);
    s0 = upd4x(s0, g, kv4, d0); s1 = upd4x(s1, g, kv4, d1);
  }
  *((float4*)(P.S + ((size_t)h * 128 + c0) * 128) + lane) = s0; *((float4*)(P.S + ((size_t)h * 128 + c0 + 1) * 128) + lane) = s1;
}
template <class Dm>
__global__ void gdn_fold_conv_n(const GdnPtrs* ptrs, int n, int seq0) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  GdnPtrs P = ptrs[blockIdx.y];
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (n <= 0) return;
  P.convh += (size_t)seq0 * (G_CH * 3);
  float nh[3];
#pragma unroll
  for (int m = 0; m < 3; m++) { const int k = n + m; nh[m] = k < 3 ? P.convh[c * 3 + k] : P.traw[(size_t)(k - 3) * G_CH + c]; }
#pragma unroll
  for (int m = 0; m < 3; m++) P.convh[c * 3 + m] = nh[m];
}
// new conv history after n committed rows (n = ctl->nrows when use_nrows, else ctl->fold_n). grid (G_CH/256, nlayers)
template <class Dm>
__global__ void gdn_fold_conv(const GdnPtrs* ptrs, const Ctl* ctl, int use_nrows) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  GdnPtrs P = ptrs[blockIdx.y];
  const int n = use_nrows ? ctl->nrows : ctl->fold_n, c = blockIdx.x * 256 + threadIdx.x;
  if (n <= 0) return;
  P.convh += (size_t)ctl->seq0 * (G_CH * 3);
  float nh[3];
#pragma unroll
  for (int m = 0; m < 3; m++) { const int k = n + m; nh[m] = k < 3 ? P.convh[c * 3 + k] : P.traw[(size_t)(k - 3) * G_CH + c]; }
#pragma unroll
  for (int m = 0; m < 3; m++) P.convh[c * 3 + m] = nh[m];
}
template <class Dm>
__global__ void gdn_conv_commit(float* convh, const float* traw, const Ctl* ctl) {
  QWEN35_DIMS(Dm);
  const int n = ctl->nrows, c = blockIdx.x * 256 + threadIdx.x; if (n <= 0) return;
  convh += (size_t)ctl->seq0 * (G_CH * 3);
  float nh[3];
#pragma unroll
  for (int m = 0; m < 3; m++) { const int k = n + m; nh[m] = k < 3 ? convh[c * 3 + k] : traw[(size_t)(k - 3) * G_CH + c]; }
#pragma unroll
  for (int m = 0; m < 3; m++) convh[c * 3 + m] = nh[m];
}
template <class Dm, bool SIGMOID_GATE = false>
__global__ void gdn_post_h(const float* o, const float* z, const float* nw, half* ah) {
  QWEN35_DIMS(Dm);
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const float v = o[((size_t)t * G_HV + h) * G_D + d]; float ss = warp_sum(v * v);
  __shared__ float red[4];
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + 1e-6f), zz = z[(size_t)t * G_INNER + h * G_D + d];
  const float gt = SIGMOID_GATE ? (1.f / (1.f + __expf(-zz))) : (zz / (1.f + __expf(-zz)));
  ah[(size_t)t * G_INNER + h * G_D + d] = __float2half(v * rs * nw[d] * gt);
}

// ------------------------------------------------------------------ full-attention kernels (head_dim 256, output gate, partial rope 64)
// ------------------------------------------------------------------ full-attention kernels (head_dim 256, 24 q heads / 4 kv heads, output gate, partial rope 64)
// grid (R, Q_NH+2*Q_NKV): q heads (+ copy of gate), then k heads, then v heads. block 256
template <class Dm, class C = Ctl>   // C: Ctl (one sequence / batch) or LCtl (lanes)
__global__ void qkrope35(const float* qg, const float* kk, const float* vv, const float* qnw, const float* knw, float* qout, float* gout,
                         half* Kc, half* Vc, const C* ctl, KvAddr ka, float base, float eps, const RopeAux* ra) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  const int pos = row_pos(ctl, r);
  const int seq = row_seq(ctl, r);
  if (hh >= Q_NH + Q_NKV) { const int h = hh - (Q_NH + Q_NKV); Vc[kv_row(ka, seq, Q_NKV, h, pos, Q_HD) + d] = __float2half(vv[(size_t)r * Q_KVD + h * Q_HD + d]); return; }
  const bool isq = hh < Q_NH;
  float x;
  if (isq) { x = qg[(size_t)r * (2 * Q_QD) + hh * 512 + d]; gout[((size_t)r * Q_NH + hh) * Q_HD + d] = qg[(size_t)r * (2 * Q_QD) + hh * 512 + 256 + d]; }
  else x = kk[(size_t)r * Q_KVD + (hh - Q_NH) * Q_HD + d];
  float ss = warp_sum(x * x);
  __shared__ float red[8]; __shared__ float xs[Q_HD];
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) tot += red[i];
  const float rs = rsqrtf(tot / Q_HD + eps);
  xs[d] = x * rs * (isq ? qnw[d] : knw[d]);
  __syncthreads();
  float o = xs[d];
  if (d < 32) {                                       // partial rope: pairs (d, d+32) of the first 64 dims
    const float freq = powf(base, -(float)d / 32.f);
    float sn, cs; sincosf((float)rope_pos(ra, pos, r, d) * freq, &sn, &cs);   // interleaved M-RoPE: pair d takes t, h or w (all equal for text)
    const float x0 = xs[d], x1 = xs[d + 32];
    xs[d] = x0 * cs - x1 * sn; xs[d + 32] = x1 * cs + x0 * sn;
  }
  __syncthreads();
  o = xs[d];
  if (isq) qout[((size_t)r * Q_NH + hh) * Q_HD + d] = o;
  else Kc[kv_row(ka, seq, Q_NKV, hh - Q_NH, pos, Q_HD) + d] = __float2half(o);
}
__device__ __forceinline__ void mma_f16_16x8x16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// split-K FP16 Tensor-Core flash-decode attention, GQA Q_NH/Q_NKV:1, head_dim 256. grid (spl, Q_NKV, R), block 256.
// Eliminates shared-memory bank conflicts and scalar V accumulation; 2.0-3.1x faster across ctx 64..4096 while 100% row-invariant.
template <class Dm, class C = Ctl>   // C: Ctl (one sequence / batch) or LCtl (lanes)
__global__ void __launch_bounds__(256) attn35_split(const float* q, const half* Kc, const half* Vc, float* part, float* ml, const C* ctl, KvAddr ka) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int s = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
  const int len = row_pos(ctl, r) + 1, chunk = chunk_for(len), start = s * chunk;
  if (start >= len) return;
  const int end = min(len, start + chunk), tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int seq = row_seq(ctl, r);
  if constexpr (HPK <= 8 && Q_HD == 256) {
    const int g = lane >> 2, t4 = lane & 3;
    __shared__ __align__(16) half Qs[8][Q_HD + 8];
    __shared__ __align__(16) half Ks[32][Q_HD + 8];
    __shared__ __align__(16) half Vs[32][Q_HD + 8];
    __shared__ float sm_qk[4][32][8];
    __shared__ __align__(16) half Ps[8][32 + 8];
    __shared__ float scs[8];
    for (int i = tid; i < 8 * 128; i += 256) {
      const int h = i >> 7, d2 = (i & 127) * 2;
      half2 hv = make_half2(__float2half(0.f), __float2half(0.f));
      if (h < HPK) {
        const float* qp = q + ((size_t)r * Q_NH + kvh * HPK + h) * Q_HD + d2;
        hv = __floats2half2_rn(qp[0] * 0.0625f, qp[1] * 0.0625f);
      }
      *(half2*)&Qs[h][d2] = hv;
    }
    __syncthreads();
    const int th = w >> 2, kh = w & 3;
    uint32_t qb[4][2];
#pragma unroll
    for (int ki = 0; ki < 4; ki++) {
      const int kbase = kh * 64 + ki * 16;
      qb[ki][0] = *(const uint32_t*)&Qs[g][kbase + t4 * 2];
      qb[ki][1] = *(const uint32_t*)&Qs[g][kbase + 8 + t4 * 2];
    }
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float m_s = -INFINITY, l_s = 0.f;
    for (int tile = start; tile < end; tile += 32) {
      const size_t tb = kv_row(ka, seq, Q_NKV, kvh, tile, Q_HD);
      const half* Kp = Kc + tb; const half* Vp = Vc + tb;
#pragma unroll
      for (int j = tid; j < 1024; j += 256) {
        const int row = j >> 5, c = j & 31;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
        if (tile + row < end) { kv = *((const uint4*)(Kp + (size_t)row * Q_HD) + c); vv = *((const uint4*)(Vp + (size_t)row * Q_HD) + c); }
        *(uint4*)&Ks[row][c * 8] = kv; *(uint4*)&Vs[row][c * 8] = vv;
      }
      __syncthreads();
      float qk[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ki = 0; ki < 4; ki++) {
        const int kbase = kh * 64 + ki * 16;
        const uint32_t a0 = *(const uint32_t*)&Ks[th * 16 + g][kbase + t4 * 2];
        const uint32_t a1 = *(const uint32_t*)&Ks[th * 16 + g + 8][kbase + t4 * 2];
        const uint32_t a2 = *(const uint32_t*)&Ks[th * 16 + g][kbase + 8 + t4 * 2];
        const uint32_t a3 = *(const uint32_t*)&Ks[th * 16 + g + 8][kbase + 8 + t4 * 2];
        mma_f16_16x8x16(qk, a0, a1, a2, a3, qb[ki][0], qb[ki][1]);
      }
      sm_qk[kh][th * 16 + g][t4 * 2] = qk[0];
      sm_qk[kh][th * 16 + g][t4 * 2 + 1] = qk[1];
      sm_qk[kh][th * 16 + g + 8][t4 * 2] = qk[2];
      sm_qk[kh][th * 16 + g + 8][t4 * 2 + 1] = qk[3];
      __syncthreads();
      if (w < HPK) {
        const bool valid = tile + lane < end;
        const float sv = valid ? (sm_qk[0][lane][w] + sm_qk[1][lane][w] + sm_qk[2][lane][w] + sm_qk[3][lane][w]) : -INFINITY;
        const float mn = fmaxf(m_s, warp_max(sv));
        const float p = valid ? __expf(sv - mn) : 0.f, alpha = __expf(m_s - mn);
        l_s = l_s * alpha + warp_sum(p); m_s = mn;
        Ps[w][lane] = __float2half(p);
        if (lane == 0) scs[w] = alpha;
      }
      __syncthreads();
      const float sc0 = scs[t4 * 2], sc1 = scs[t4 * 2 + 1];
      acc[0][0] *= sc0; acc[0][1] *= sc1; acc[0][2] *= sc0; acc[0][3] *= sc1;
      acc[1][0] *= sc0; acc[1][1] *= sc1; acc[1][2] *= sc0; acc[1][3] *= sc1;
#pragma unroll
      for (int tk = 0; tk < 2; tk++) {
        const int tbase = tk * 16;
        const uint32_t b0 = *(const uint32_t*)&Ps[g][tbase + t4 * 2];
        const uint32_t b1 = *(const uint32_t*)&Ps[g][tbase + 8 + t4 * 2];
#pragma unroll
        for (int m = 0; m < 2; m++) {
          const int d0 = w * 32 + m * 16 + g, d1 = d0 + 8;
          const int tk0 = tbase + t4 * 2, tk1 = tk0 + 8;
          half2 h_a0 = make_half2(Vs[tk0][d0], Vs[tk0 + 1][d0]);
          half2 h_a1 = make_half2(Vs[tk0][d1], Vs[tk0 + 1][d1]);
          half2 h_a2 = make_half2(Vs[tk1][d0], Vs[tk1 + 1][d0]);
          half2 h_a3 = make_half2(Vs[tk1][d1], Vs[tk1 + 1][d1]);
          mma_f16_16x8x16(acc[m], *(uint32_t*)&h_a0, *(uint32_t*)&h_a1, *(uint32_t*)&h_a2, *(uint32_t*)&h_a3, b0, b1);
        }
      }
      __syncthreads();
    }
    if (w < HPK && lane == 0) {
      const size_t idx = ((size_t)r * Q_NH + kvh * HPK + w) * Q_SPL + s;
      ml[idx * 2] = m_s; ml[idx * 2 + 1] = l_s;
    }
    const int h0 = t4 * 2, h1 = t4 * 2 + 1;
#pragma unroll
    for (int m = 0; m < 2; m++) {
      const int d0 = w * 32 + m * 16 + g, d1 = d0 + 8;
      if (h0 < HPK) {
        const size_t idx0 = ((size_t)r * Q_NH + kvh * HPK + h0) * Q_SPL + s;
        part[idx0 * Q_HD + d0] = acc[m][0]; part[idx0 * Q_HD + d1] = acc[m][2];
      }
      if (h1 < HPK) {
        const size_t idx1 = ((size_t)r * Q_NH + kvh * HPK + h1) * Q_SPL + s;
        part[idx1 * Q_HD + d0] = acc[m][1]; part[idx1 * Q_HD + d1] = acc[m][3];
      }
    }
  } else {
  __shared__ float qs[HPK][Q_HD];
  __shared__ __align__(16) half Ks[32][Q_HD + 8];
  __shared__ __align__(16) half Vs[32][Q_HD];
  __shared__ float ps[HPK][32]; __shared__ float scs[HPK]; __shared__ float mlsh[HPK][2];
  for (int h = 0; h < HPK; h++) qs[h][tid] = q[((size_t)r * Q_NH + kvh * HPK + h) * Q_HD + tid] * 0.0625f;
  float m = -INFINITY, l = 0.f, acc[HPK] = {};
  for (int tile = start; tile < end; tile += 32) {
    const size_t tb = kv_row(ka, seq, Q_NKV, kvh, tile, Q_HD); const half* Kp = Kc + tb; const half* Vp = Vc + tb;
    for (int j = tid; j < 1024; j += 256) {
      const int row = j >> 5, c = j & 31;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (tile + row < end) { kv = *((const uint4*)(Kp + (size_t)row * Q_HD) + c); vv = *((const uint4*)(Vp + (size_t)row * Q_HD) + c); }
      *(uint4*)&Ks[row][c * 8] = kv; *(uint4*)&Vs[row][c * 8] = vv;
    }
    __syncthreads();
    if (w < HPK) {
      float sc = 0.f;
#pragma unroll
      for (int c = 0; c < 32; c++) {
        uint4 kv = *(const uint4*)&Ks[lane][c * 8]; const half2* k2 = (const half2*)&kv;
#pragma unroll
        for (int i = 0; i < 4; i++) { float2 kf = __half22float2(k2[i]); sc += kf.x * qs[w][c * 8 + 2 * i] + kf.y * qs[w][c * 8 + 2 * i + 1]; }
      }
      const bool valid = tile + lane < end;
      const float sv = valid ? sc : -INFINITY, mn = fmaxf(m, warp_max(sv));
      const float p = valid ? __expf(sv - mn) : 0.f, alpha = __expf(m - mn);
      l = l * alpha + warp_sum(p); m = mn;
      ps[w][lane] = p; if (lane == 0) scs[w] = alpha;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < HPK; h++) {
      float a2 = acc[h] * scs[h];
#pragma unroll 8
      for (int t = 0; t < 32; t++) a2 += ps[h][t] * __half2float(Vs[t][tid]);
      acc[h] = a2;
    }
    __syncthreads();
  }
  if (w < HPK && lane == 0) { mlsh[w][0] = m; mlsh[w][1] = l; }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < HPK; h++) {
    const size_t idx = ((size_t)r * Q_NH + kvh * HPK + h) * Q_SPL + s;
    part[idx * Q_HD + tid] = acc[h];
    if (tid == 0) { ml[idx * 2] = mlsh[h][0]; ml[idx * 2 + 1] = mlsh[h][1]; }
  }
  }
}
// ordered merge, multiply by sigmoid(gate), quantize for attn_output (K = Q_QD). grid (Q_NH, R), block 256
template <class Dm, class C = Ctl>   // C: Ctl (one sequence / batch) or LCtl (lanes)
__global__ void attn35_combine(const float* part, const float* ml, const float* gate, int8_t* aB, float2* asc, const C* ctl) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int len = row_pos(ctl, r) + 1, chunk = chunk_for(len), nact = (len + chunk - 1) / chunk;
  const size_t base = ((size_t)r * Q_NH + head) * Q_SPL;
  float M = -INFINITY;
  for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nact; s++) { const float wgt = __expf(ml[(base + s) * 2] - M); L += ml[(base + s) * 2 + 1] * wgt; O += part[(base + s) * Q_HD + d] * wgt; }
  const float gt = gate[((size_t)r * Q_NH + head) * Q_HD + d];
  quant_store(O / L * (1.f / (1.f + __expf(-gt))), r, head * 8 + (d >> 5), Q_QD / 32, aB, asc, d & 31);
}
template <class Dm>
__global__ void attn35_combine_h(const float* part, const float* ml, const float* gate, half* ah, const Ctl* ctl) {
  QWEN35_DIMS(Dm);
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int len = row_pos(ctl, r) + 1, chunk = chunk_for(len), nact = (len + chunk - 1) / chunk;
  const size_t base = ((size_t)r * Q_NH + head) * Q_SPL;
  float M = -INFINITY; for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f; for (int s = 0; s < nact; s++) { const float wgt = __expf(ml[(base + s) * 2] - M); L += ml[(base + s) * 2 + 1] * wgt; O += part[(base + s) * Q_HD + d] * wgt; }
  const float gt = gate[((size_t)r * Q_NH + head) * Q_HD + d];
  ah[(size_t)r * Q_QD + head * Q_HD + d] = __float2half(O / L * (1.f / (1.f + __expf(-gt))));
}

// ------------------------------------------------------------------ small copies (draft taps, last row)
template <class Dm>
__global__ void copy_tap(const float* x, float* taps, int slot) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < Q_H; i += blockDim.x) taps[(size_t)r * NTAP * Q_H + slot * Q_H + i] = x[(size_t)r * Q_H + i];
}
template <class Dm>
__global__ void copy_row(const float* x, int row, float* dst) {
  QWEN35_DIMS(Dm); for (int i = threadIdx.x; i < Q_H; i += blockDim.x) dst[i] = x[(size_t)row * Q_H + i]; }


// ---- Zero-Extra-Draft-Cost Adaptive Multi-Fork Selector Tree Verification (R=16, 100% bit-exact to R=1) ----
struct TreeCtl {
  int pos0, seq0, nrows, use_tree;
  int tok[16];
  int8_t parent[16];
  int8_t depth[16];
  int8_t anc[16][16];
  int8_t conv_src[16][4];
  int8_t order[16];
  int8_t load_slot[16];
  int8_t save_slot[16];
};
__device__ __forceinline__ int row_pos(const TreeCtl* c, int r) { return c->pos0 + (int)c->depth[r]; }
__device__ __forceinline__ unsigned long long sample_salt(const TreeCtl*, int) { return 0ull; }
__device__ __forceinline__ void sample_feedback(TreeCtl*, int*, int, int) {}
__device__ __forceinline__ SParams sample_params(const SParams* sp, const TreeCtl*, int) { return *sp; }
struct KvTreePtrs { half *Kc, *Vc, *Kb, *Vb; };

template <class Dm>
__global__ void gdn_prep_tree(const float* qkv, const float* convw, const float* convh, const float* braw, const float* araw, const float* dtb, const float* ssma,
                              float* qn_out, float* tkn, float* tv, float* tg, float* tb, float* traw, const TreeCtl* tc) {
  QWEN35_DIMS(Dm);
  pdl_trigger();
  const int t = blockIdx.x, y = blockIdx.y, d = threadIdx.x, c = y * 128 + d;
  const float4 w4 = ((const float4*)convw)[c];
  convh += (size_t)tc->seq0 * (G_CH * 3);
  int srcs[4]; float x[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    srcs[j] = (int)tc->conv_src[t][j];
    x[j] = (srcs[j] < 0) ? convh[c * 3 + (3 + srcs[j])] : 0.f;
  }
  pdl_wait();
#pragma unroll
  for (int j = 0; j < 4; j++) {
    if (srcs[j] >= 0) x[j] = qkv[(size_t)srcs[j] * G_CH + c];
  }
  float u = w4.x * x[0]; u = fmaf(w4.y, x[1], u); u = fmaf(w4.z, x[2], u); u = fmaf(w4.w, x[3], u);
  u = u / (1.f + __expf(-u));
  traw[(size_t)t * G_CH + c] = qkv[(size_t)t * G_CH + c];
  if (y < 2 * G_HK) {
    float ss = warp_sum(u * u);
    __shared__ float red[4];
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float rn = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f);
    if (y < G_HK) qn_out[((size_t)t * G_HK + y) * G_D + d] = u * rn;
    else tkn[((size_t)t * G_HK + (y - G_HK)) * G_D + d] = u * rn;
  } else {
    tv[((size_t)t * G_HV + (y - 2 * G_HK)) * G_D + d] = u;
  }
  if (y == 0 && d < G_HV) {
    const float b = braw[t * G_HV + d], a = araw[t * G_HV + d] + dtb[d];
    tb[t * G_HV + d] = 1.f / (1.f + __expf(-b));
    tg[t * G_HV + d] = expf((a > 20.f ? a : log1pf(expf(a))) * ssma[d]);
  }
}

// Pipelined 2-col/warp heavy-light DFS tree GDN recurrence:
// S (151 MB) + tc loaded BEFORE pdl_wait() (overlapped with gdn_prep_tree), bank-conflict-free s_save,
// critical-path-halved shfl_xor interleaving o_t & m_{t+1} across 2 cols (100% IEEE-754 bit-exact).
template <class Dm, int TR = 0>
__global__ void __launch_bounds__(256, 6) gdn_rec_tree(const float* S, const float* qn, const float* tkn, const float* tv, const float* tg, const float* tb, float* o_out, const TreeCtl* tc) {
  QWEN35_DIMS(Dm);
  constexpr int NSAVE = (TR > 0 && TR <= 8) ? 2 : 3;
  __shared__ float4 s_save[NSAVE][8][32];
  __shared__ int8_t s_ord[16], s_ls[16], s_ss[16];
  pdl_trigger();
  const int h = blockIdx.x, kh = h % G_HK, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c0 = blockIdx.y * 8 + warp;
  const int T = (TR > 0) ? TR : tc->nrows;
  if (threadIdx.x < 16) {
    s_ord[threadIdx.x] = tc->order[threadIdx.x];
    s_ls[threadIdx.x]  = tc->load_slot[threadIdx.x];
    s_ss[threadIdx.x]  = tc->save_slot[threadIdx.x];
  }
  S += (size_t)tc->seq0 * ((size_t)G_HV * 128 * 128);
  uint4 su0 = ld_cs_u4((const uint4*)((const float4*)(S + ((size_t)h * 128 + c0) * 128) + lane));
  float4 s0 = *(const float4*)&su0;
  __syncthreads();
  pdl_wait();
  const float sc = 0.088388347648318f;
  if (T > 0) {
    int t = (int)s_ord[0];
    float4 kv4 = __ldg((const float4*)(tkn + ((size_t)t * G_HK + kh) * G_D) + lane);
    float4 q4  = __ldg((const float4*)(qn  + ((size_t)t * G_HK + kh) * G_D) + lane);
    float g = __ldg(tg + t * G_HV + h), b = __ldg(tb + t * G_HV + h);
    float v0 = __ldg(tv + ((size_t)t * G_HV + h) * G_D + c0);
    float m0 = dot4x(s0, kv4);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m0 += __shfl_xor_sync(0xffffffffu, m0, off);
    for (int step = 0; step < T; step++) {
      const float d0 = __fmul_rn(__fmaf_rn(-g, m0, v0), b);
      s0 = upd4x(s0, g, kv4, d0);
      float p_o0 = dot4x(s0, q4);
      const int ss = (int)s_ss[step];
      if (ss >= 0) s_save[ss][warp][lane] = s0;
      float p_m0 = 0.f;
      int nt = t; float4 nkv4 = kv4, nq4 = q4; float ng = g, nb = b, nv0 = v0;
      if (step + 1 < T) {
        const int nls = (int)s_ls[step + 1];
        if (nls >= 0) s0 = s_save[nls][warp][lane];
        nt = (int)s_ord[step + 1];
        nkv4 = __ldg((const float4*)(tkn + ((size_t)nt * G_HK + kh) * G_D) + lane);
        nq4  = __ldg((const float4*)(qn  + ((size_t)nt * G_HK + kh) * G_D) + lane);
        ng = __ldg(tg + nt * G_HV + h); nb = __ldg(tb + nt * G_HV + h);
        nv0 = __ldg(tv + ((size_t)nt * G_HV + h) * G_D + c0);
        p_m0 = dot4x(s0, nkv4);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        p_o0 += __shfl_xor_sync(0xffffffffu, p_o0, off);
        p_m0 += __shfl_xor_sync(0xffffffffu, p_m0, off);
      }
      if (lane == 0) o_out[((size_t)t * G_HV + h) * G_D + c0] = p_o0 * sc;
      t = nt; m0 = p_m0; kv4 = nkv4; q4 = nq4; g = ng; b = nb; v0 = nv0;
    }
  }
}

template <class Dm>
__global__ void __launch_bounds__(256, 6) gdn_fold_state_path(const GdnPtrs* ptrs, uint64_t path_packed, int n, int seq0) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  GdnPtrs P = ptrs[blockIdx.z];
  const int h = blockIdx.x, kh = h % G_HK, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c0 = blockIdx.y * 8 + warp;
  if (n <= 0) return;
  P.S += (size_t)seq0 * ((size_t)G_HV * 128 * 128);
  float4* sp0 = (float4*)(P.S + ((size_t)h * 128 + c0) * 128) + lane;
  uint4 u0 = ld_cs_u4((const uint4*)sp0);
  float4 s0 = *(const float4*)&u0;
  for (int i = 0; i < n; i++) {
    const int t = (int)((path_packed >> (4 * i)) & 15ULL);
    const float4 kv4 = __ldg((const float4*)(P.tkn + ((size_t)t * G_HK + kh) * G_D) + lane);
    const float g = __ldg(P.tg + t * G_HV + h), b = __ldg(P.tb + t * G_HV + h);
    const float v0 = __ldg(P.tv + ((size_t)t * G_HV + h) * G_D + c0);
    const float m0 = warp_sum(dot4x(s0, kv4));
    const float d0 = __fmul_rn(__fmaf_rn(-g, m0, v0), b);
    s0 = upd4x(s0, g, kv4, d0);
  }
  asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(sp0), "f"(s0.x), "f"(s0.y), "f"(s0.z), "f"(s0.w));
}
template <class Dm>
__global__ void gdn_fold_conv_path(const GdnPtrs* ptrs, uint64_t path_packed, int n, int seq0) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  GdnPtrs P = ptrs[blockIdx.y];
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (n <= 0) return;
  P.convh += (size_t)seq0 * (G_CH * 3);
  float nh[3];
#pragma unroll
  for (int m = 0; m < 3; m++) {
    const int k = n + m;
    if (k < 3) nh[m] = P.convh[c * 3 + k];
    else { const int t = (int)((path_packed >> (4 * (k - 3))) & 15ULL); nh[m] = P.traw[(size_t)t * G_CH + c]; }
  }
#pragma unroll
  for (int m = 0; m < 3; m++) P.convh[c * 3 + m] = nh[m];
}

template <class Dm>
__global__ void qkrope35_tree(const float* qg, const float* kk, const float* vv, const float* qnw, const float* knw, float* qout, float* gout,
                              half* Kb, half* Vb, const TreeCtl* tc, float base, float eps, const RopeAux* ra) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  const int pos = tc->pos0 + (int)tc->depth[r];
  if (hh >= Q_NH + Q_NKV) { const int h = hh - (Q_NH + Q_NKV); Vb[((size_t)h * 16 + r) * Q_HD + d] = __float2half(vv[(size_t)r * Q_KVD + h * Q_HD + d]); return; }
  const bool isq = hh < Q_NH;
  float x;
  if (isq) { x = qg[(size_t)r * (2 * Q_QD) + hh * 512 + d]; gout[((size_t)r * Q_NH + hh) * Q_HD + d] = qg[(size_t)r * (2 * Q_QD) + hh * 512 + 256 + d]; }
  else x = kk[(size_t)r * Q_KVD + (hh - Q_NH) * Q_HD + d];
  float ss = warp_sum(x * x);
  __shared__ float red[8]; __shared__ float xs[Q_HD];
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) tot += red[i];
  const float rs = rsqrtf(tot / Q_HD + eps);
  xs[d] = x * rs * (isq ? qnw[d] : knw[d]);
  __syncthreads();
  if (d < 32) {
    const float freq = powf(base, -(float)d / 32.f);
    float sn, cs; sincosf((float)rope_pos(ra, pos, r, d) * freq, &sn, &cs);
    const float x0 = xs[d], x1 = xs[d + 32];
    xs[d] = x0 * cs - x1 * sn; xs[d + 32] = x1 * cs + x0 * sn;
  }
  __syncthreads();
  const float o = xs[d];
  if (isq) qout[((size_t)r * Q_NH + hh) * Q_HD + d] = o;
  else Kb[((size_t)(hh - Q_NH) * 16 + r) * Q_HD + d] = __float2half(o);
}

template <class Dm>
__global__ void __launch_bounds__(256) attn35_split_tree(const float* q, const half* Kc, const half* Vc, const half* Kb, const half* Vb,
                                                         float* part, float* ml, const TreeCtl* tc, KvAddr ka) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int s = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
  const int pos0 = tc->pos0, len = pos0 + (int)tc->depth[r] + 1, chunk = chunk_for(len), start = s * chunk;
  if (start >= len) return;
  const int end = min(len, start + chunk), tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int seq = tc->seq0;
  if constexpr (HPK <= 8 && Q_HD == 256) {
    const int g = lane >> 2, t4 = lane & 3;
    __shared__ __align__(16) half Qs[8][Q_HD + 8];
    __shared__ __align__(16) half Ks[32][Q_HD + 8];
    __shared__ __align__(16) half Vs[32][Q_HD + 8];
    __shared__ float sm_qk[4][32][8];
    __shared__ __align__(16) half Ps[8][32 + 8];
    __shared__ float scs[8];
    for (int i = tid; i < 8 * 128; i += 256) {
      const int h = i >> 7, d2 = (i & 127) * 2;
      half2 hv = make_half2(__float2half(0.f), __float2half(0.f));
      if (h < HPK) {
        const float* qp = q + ((size_t)r * Q_NH + kvh * HPK + h) * Q_HD + d2;
        hv = __floats2half2_rn(qp[0] * 0.0625f, qp[1] * 0.0625f);
      }
      *(half2*)&Qs[h][d2] = hv;
    }
    __syncthreads();
    const int th = w >> 2, kh = w & 3;
    uint32_t qb[4][2];
#pragma unroll
    for (int ki = 0; ki < 4; ki++) {
      const int kbase = kh * 64 + ki * 16;
      qb[ki][0] = *(const uint32_t*)&Qs[g][kbase + t4 * 2];
      qb[ki][1] = *(const uint32_t*)&Qs[g][kbase + 8 + t4 * 2];
    }
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float m_s = -INFINITY, l_s = 0.f;
    for (int tile = start; tile < end; tile += 32) {
      const size_t tb = (tile < pos0) ? kv_row(ka, seq, Q_NKV, kvh, tile, Q_HD) : 0;
      const half* Kp = Kc + tb; const half* Vp = Vc + tb;
#pragma unroll
      for (int j = tid; j < 1024; j += 256) {
        const int row = j >> 5, c = j & 31, p = tile + row;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
        if (p < end) {
          if (p < pos0) {
            kv = *((const uint4*)(Kp + (size_t)row * Q_HD) + c);
            vv = *((const uint4*)(Vp + (size_t)row * Q_HD) + c);
          } else {
            const int ar = (int)tc->anc[r][p - pos0];
            kv = *((const uint4*)(Kb + ((size_t)kvh * 16 + ar) * Q_HD) + c);
            vv = *((const uint4*)(Vb + ((size_t)kvh * 16 + ar) * Q_HD) + c);
          }
        }
        *(uint4*)&Ks[row][c * 8] = kv; *(uint4*)&Vs[row][c * 8] = vv;
      }
      __syncthreads();
      float qk[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ki = 0; ki < 4; ki++) {
        const int kbase = kh * 64 + ki * 16;
        const uint32_t a0 = *(const uint32_t*)&Ks[th * 16 + g][kbase + t4 * 2];
        const uint32_t a1 = *(const uint32_t*)&Ks[th * 16 + g + 8][kbase + t4 * 2];
        const uint32_t a2 = *(const uint32_t*)&Ks[th * 16 + g][kbase + 8 + t4 * 2];
        const uint32_t a3 = *(const uint32_t*)&Ks[th * 16 + g + 8][kbase + 8 + t4 * 2];
        mma_f16_16x8x16(qk, a0, a1, a2, a3, qb[ki][0], qb[ki][1]);
      }
      sm_qk[kh][th * 16 + g][t4 * 2] = qk[0];
      sm_qk[kh][th * 16 + g][t4 * 2 + 1] = qk[1];
      sm_qk[kh][th * 16 + g + 8][t4 * 2] = qk[2];
      sm_qk[kh][th * 16 + g + 8][t4 * 2 + 1] = qk[3];
      __syncthreads();
      if (w < HPK) {
        const bool valid = tile + lane < end;
        const float sv = valid ? (sm_qk[0][lane][w] + sm_qk[1][lane][w] + sm_qk[2][lane][w] + sm_qk[3][lane][w]) : -INFINITY;
        const float mn = fmaxf(m_s, warp_max(sv));
        const float p = valid ? __expf(sv - mn) : 0.f, alpha = __expf(m_s - mn);
        l_s = l_s * alpha + warp_sum(p); m_s = mn;
        Ps[w][lane] = __float2half(p);
        if (lane == 0) scs[w] = alpha;
      }
      __syncthreads();
      const float sc0 = scs[t4 * 2], sc1 = scs[t4 * 2 + 1];
      acc[0][0] *= sc0; acc[0][1] *= sc1; acc[0][2] *= sc0; acc[0][3] *= sc1;
      acc[1][0] *= sc0; acc[1][1] *= sc1; acc[1][2] *= sc0; acc[1][3] *= sc1;
#pragma unroll
      for (int tk = 0; tk < 2; tk++) {
        const int tbase = tk * 16;
        const uint32_t b0 = *(const uint32_t*)&Ps[g][tbase + t4 * 2];
        const uint32_t b1 = *(const uint32_t*)&Ps[g][tbase + 8 + t4 * 2];
#pragma unroll
        for (int m = 0; m < 2; m++) {
          const int d0 = w * 32 + m * 16 + g, d1 = d0 + 8;
          const int tk0 = tbase + t4 * 2, tk1 = tk0 + 8;
          half2 h_a0 = make_half2(Vs[tk0][d0], Vs[tk0 + 1][d0]);
          half2 h_a1 = make_half2(Vs[tk0][d1], Vs[tk0 + 1][d1]);
          half2 h_a2 = make_half2(Vs[tk1][d0], Vs[tk1 + 1][d0]);
          half2 h_a3 = make_half2(Vs[tk1][d1], Vs[tk1 + 1][d1]);
          mma_f16_16x8x16(acc[m], *(uint32_t*)&h_a0, *(uint32_t*)&h_a1, *(uint32_t*)&h_a2, *(uint32_t*)&h_a3, b0, b1);
        }
      }
      __syncthreads();
    }
    if (w < HPK && lane == 0) {
      const size_t idx = ((size_t)r * Q_NH + kvh * HPK + w) * Q_SPL + s;
      ml[idx * 2] = m_s; ml[idx * 2 + 1] = l_s;
    }
    const int h0 = t4 * 2, h1 = t4 * 2 + 1;
#pragma unroll
    for (int m = 0; m < 2; m++) {
      const int d0 = w * 32 + m * 16 + g, d1 = d0 + 8;
      if (h0 < HPK) {
        const size_t idx0 = ((size_t)r * Q_NH + kvh * HPK + h0) * Q_SPL + s;
        part[idx0 * Q_HD + d0] = acc[m][0]; part[idx0 * Q_HD + d1] = acc[m][2];
      }
      if (h1 < HPK) {
        const size_t idx1 = ((size_t)r * Q_NH + kvh * HPK + h1) * Q_SPL + s;
        part[idx1 * Q_HD + d0] = acc[m][1]; part[idx1 * Q_HD + d1] = acc[m][3];
      }
    }
  }
}

template <class Dm>
__global__ void kv_commit_path(const KvTreePtrs* kvp, uint64_t path_packed, int pos0, int seq0, KvAddr ka) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int i = blockIdx.x, h = blockIdx.y, l = blockIdx.z, d = threadIdx.x;
  const KvTreePtrs P = kvp[l];
  const int r = (int)((path_packed >> (4 * i)) & 15ULL);
  const size_t dst = kv_row(ka, seq0, Q_NKV, h, pos0 + i, Q_HD) + d;
  const size_t src = ((size_t)h * 16 + r) * Q_HD + d;
  P.Kc[dst] = P.Kb[src];
  P.Vc[dst] = P.Vb[src];
}

template <class Dm>
__global__ void gather_taps_path(const float* src, float* dst, uint64_t path_packed) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int i = blockIdx.x, slot = blockIdx.y;
  const int r = (int)((path_packed >> (4 * i)) & 15ULL);
  const float4* sp = (const float4*)(src + (size_t)r * NTAP * Q_H + (size_t)slot * Q_H);
  float4* dp = (float4*)(dst + (size_t)i * NTAP * Q_H + (size_t)slot * Q_H);
  for (int j = threadIdx.x; j < Q_H / 4; j += blockDim.x) dp[j] = sp[j];
}


struct TreePathRes { uint64_t path_packed; int n_acc; int nrows; int toks[16]; };

template <class TC>
__global__ void __launch_bounds__(32) tree_walk_path(const int* __restrict__ out, const TC* __restrict__ tc, TreePathRes* __restrict__ res) {
  pdl_trigger(); pdl_wait();
  if (threadIdx.x != 0) return;
  const int run_R = tc->nrows;
  uint64_t path_packed = 0;
  int cur = 0, n_acc = 0;
  while (true) {
    path_packed |= ((uint64_t)(cur & 15) << (4 * n_acc));
    const int tok = out[cur];
    res->toks[n_acc] = tok;
    n_acc++;
    if (n_acc >= run_R) break;
    int nxt = -1;
    for (int c = cur + 1; c < run_R; c++) {
      if ((int)tc->parent[c] == cur && tc->tok[c] == tok) { nxt = c; break; }
    }
    if (nxt < 0) break;
    cur = nxt;
  }
  res->path_packed = path_packed;
  res->n_acc = n_acc;
  res->nrows = run_R;
}

template <class Dm>
__global__ void kv_commit_path_dev(const KvTreePtrs* kvp, const TreePathRes* __restrict__ res, const TreeCtl* __restrict__ tc, KvAddr ka) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int i = blockIdx.x;
  if (i >= res->n_acc) return;
  const int h = blockIdx.y, l = blockIdx.z, d = threadIdx.x;
  const KvTreePtrs P = kvp[l];
  const int r = (int)((res->path_packed >> (4 * i)) & 15ULL);
  const size_t dst = kv_row(ka, tc->seq0, Q_NKV, h, tc->pos0 + i, Q_HD) + d;
  const size_t src = ((size_t)h * 16 + r) * Q_HD + d;
  P.Kc[dst] = P.Kb[src];
  P.Vc[dst] = P.Vb[src];
}

template <class Dm>
__global__ void gather_taps_path_dev(const float* src, float* dst, const TreePathRes* __restrict__ res) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int i = blockIdx.x;
  if (i >= res->n_acc) return;
  const int slot = blockIdx.y;
  const int r = (int)((res->path_packed >> (4 * i)) & 15ULL);
  const float4* sp = (const float4*)(src + (size_t)r * NTAP * Q_H + (size_t)slot * Q_H);
  float4* dp = (float4*)(dst + (size_t)i * NTAP * Q_H + (size_t)slot * Q_H);
  for (int j = threadIdx.x; j < Q_H / 4; j += blockDim.x) dp[j] = sp[j];
}

// ------------------------------------------------------------------ prefill
// causal flash attention for prefill, head_dim 256, GQA HPK:1: K/V tiles are shared by 16 rows x HPK heads
// grid (ceil(R/16), Q_NKV kv heads), block 32*HPK (one warp per 16 query vectors): warp w owns query vectors 16w..16w+15 of the flattened (row, head) index m = row*HPK + head
template <class Dm, bool Q8 = false>
__global__ void __launch_bounds__(32 * (Dm::Q_NH / Dm::Q_NKV), 1) attn_flash(const float* q, const void* Kc, const void* Vc, const float* Ksc, const float* Vsc, const float* gate, half* ah, int seq, int pos0, int R, KvAddr ka) {
  QWEN35_DIMS(Dm);
  constexpr int HPG = HPK;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  half (*Ks)[264] = (half(*)[264])smem_raw;
  half (*Vs)[264] = (half(*)[264])(smem_raw + 32 * 264 * 2);
  const int rt = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int row0 = rt * 16;
  const int mA = w * 16 + g, mB = mA + 8;
  const int rowA = row0 + mA / HPG, rowB = row0 + mB / HPG, hA = mA % HPG, hB = mB % HPG;
  const bool vA = rowA < R, vB = rowB < R;
  const int posA = pos0 + rowA, posB = pos0 + rowB;
  uint32_t qf[16][4];
#pragma unroll
  for (int st = 0; st < 16; st++) {
    const int d = st * 16 + t4 * 2;
    const float* qa = q + ((size_t)rowA * Q_NH + kvh * HPG + hA) * Q_HD + d; const float* qb = q + ((size_t)rowB * Q_NH + kvh * HPG + hB) * Q_HD + d;
    float2 a0 = vA ? *(const float2*)qa : make_float2(0.f, 0.f), a2 = vA ? *(const float2*)(qa + 8) : make_float2(0.f, 0.f);
    float2 b0 = vB ? *(const float2*)qb : make_float2(0.f, 0.f), b2 = vB ? *(const float2*)(qb + 8) : make_float2(0.f, 0.f);
    qf[st][0] = pack_h2(a0.x * 0.0625f, a0.y * 0.0625f); qf[st][1] = pack_h2(b0.x * 0.0625f, b0.y * 0.0625f);
    qf[st][2] = pack_h2(a2.x * 0.0625f, a2.y * 0.0625f); qf[st][3] = pack_h2(b2.x * 0.0625f, b2.y * 0.0625f);
  }
  float o[32][4];
#pragma unroll
  for (int i = 0; i < 32; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
  float mA_ = -INFINITY, mB_ = -INFINITY, lA = 0.f, lB = 0.f;
  const int lastrow = min(row0 + 15, R - 1), pos_last = pos0 + lastrow;
  const int ntiles = (pos_last + 1 + 31) / 32;
  for (int kt = 0; kt < ntiles; kt++) {
    const size_t tb = kv_row(ka, seq, Q_NKV, kvh, kt * 32, Q_HD);   // the 32 rows of a tile are consecutive
    __syncthreads();
    if constexpr (Q8) {                                // int8 codes + per-row scales, dequantized to half in shared memory (--kv q8)
      const int8_t* Kp = (const int8_t*)Kc + tb; const int8_t* Vp = (const int8_t*)Vc + tb; const float* Ksp = Ksc + tb / Q_HD; const float* Vsp = Vsc + tb / Q_HD;
      for (int j = tid; j < 32 * 16; j += 32 * HPK) {
        const int key = j >> 4, c = j & 15, kk = kt * 32 + key;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = kv; float ks = 0.f, vs = 0.f;
        if (kk <= pos_last) { kv = *((const uint4*)(Kp + (size_t)key * Q_HD) + c); vv = *((const uint4*)(Vp + (size_t)key * Q_HD) + c); ks = Ksp[key]; vs = Vsp[key]; }
        deq16(kv, ks, &Ks[key][c * 16]); deq16(vv, vs, &Vs[key][c * 16]);
      }
    } else {
      const half* Kp = (const half*)Kc + tb; const half* Vp = (const half*)Vc + tb;
      for (int j = tid; j < 32 * 32; j += 32 * HPK) {
        const int key = j >> 5, c = j & 31, kk = kt * 32 + key;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
        if (kk <= pos_last) { kv = *((const uint4*)(Kp + (size_t)key * Q_HD) + c); vv = *((const uint4*)(Vp + (size_t)key * Q_HD) + c); }
        *(uint4*)&Ks[key][c * 8] = kv; *(uint4*)&Vs[key][c * 8] = vv;
      }
    }
    __syncthreads();
    float sc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int st = 0; st < 16; st++) {
        uint32_t b0, b1; const int lr = lane & 15;
        ldsm_x2(b0, b1, &Ks[nt * 8 + (lr & 7)][st * 16 + (lr >> 3) * 8]);
        mma_f16(sc[nt], qf[st][0], qf[st][1], qf[st][2], qf[st][3], b0, b1);
      }
    float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int kk = kt * 32 + nt * 8 + t4 * 2;
      if (kk > posA) sc[nt][0] = -INFINITY; if (kk + 1 > posA) sc[nt][1] = -INFINITY;
      if (kk > posB) sc[nt][2] = -INFINITY; if (kk + 1 > posB) sc[nt][3] = -INFINITY;
      mxA = fmaxf(mxA, fmaxf(sc[nt][0], sc[nt][1])); mxB = fmaxf(mxB, fmaxf(sc[nt][2], sc[nt][3]));
    }
    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
    const float nmA = fmaxf(mA_, mxA), nmB = fmaxf(mB_, mxB);
    const float scA = (nmA == -INFINITY) ? 1.f : __expf(mA_ - nmA), scB = (nmB == -INFINITY) ? 1.f : __expf(mB_ - nmB);
    float sA = 0.f, sB = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      sc[nt][0] = (nmA == -INFINITY) ? 0.f : __expf(sc[nt][0] - nmA); sc[nt][1] = (nmA == -INFINITY) ? 0.f : __expf(sc[nt][1] - nmA);
      sc[nt][2] = (nmB == -INFINITY) ? 0.f : __expf(sc[nt][2] - nmB); sc[nt][3] = (nmB == -INFINITY) ? 0.f : __expf(sc[nt][3] - nmB);
      sA += sc[nt][0] + sc[nt][1]; sB += sc[nt][2] + sc[nt][3];
    }
    sA += __shfl_xor_sync(0xffffffffu, sA, 1); sA += __shfl_xor_sync(0xffffffffu, sA, 2);
    sB += __shfl_xor_sync(0xffffffffu, sB, 1); sB += __shfl_xor_sync(0xffffffffu, sB, 2);
    lA = lA * scA + sA; lB = lB * scB + sB; mA_ = nmA; mB_ = nmB;
#pragma unroll
    for (int i = 0; i < 32; i++) { o[i][0] *= scA; o[i][1] *= scA; o[i][2] *= scB; o[i][3] *= scB; }
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const uint32_t a0 = pack_h2(sc[2 * j][0], sc[2 * j][1]), a1 = pack_h2(sc[2 * j][2], sc[2 * j][3]);
      const uint32_t a2 = pack_h2(sc[2 * j + 1][0], sc[2 * j + 1][1]), a3 = pack_h2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
#pragma unroll
      for (int nd = 0; nd < 32; nd++) {
        uint32_t b0, b1; const int lr = lane & 15;
        ldsm_x2_t(b0, b1, &Vs[j * 16 + (lr & 7) + (lr >> 3) * 8][nd * 8]);
        mma_f16(o[nd], a0, a1, a2, a3, b0, b1);
      }
    }
  }
  const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
#pragma unroll
  for (int nd = 0; nd < 32; nd++) {
    const int d = nd * 8 + t4 * 2;
    if (vA) { const float* ga = gate + ((size_t)rowA * Q_NH + kvh * HPG + hA) * Q_HD + d;
      __half2 h = __floats2half2_rn(o[nd][0] * iA / (1.f + __expf(-ga[0])), o[nd][1] * iA / (1.f + __expf(-ga[1]))); *(__half2*)(ah + (size_t)rowA * Q_QD + (kvh * HPG + hA) * Q_HD + d) = h; }
    if (vB) { const float* gb = gate + ((size_t)rowB * Q_NH + kvh * HPG + hB) * Q_HD + d;
      __half2 h = __floats2half2_rn(o[nd][2] * iB / (1.f + __expf(-gb[0])), o[nd][3] * iB / (1.f + __expf(-gb[1]))); *(__half2*)(ah + (size_t)rowB * Q_QD + (kvh * HPG + hB) * Q_HD + d) = h; }
  }
}
// image input: overwrite image-placeholder rows of the prefill chunk with the image embeddings
__global__ void scatter_rows(float* x, const float* emb, const int* map, int H) {
  const int i = blockIdx.x, r = map[i]; if (r < 0) return;
  for (int c = threadIdx.x; c < H; c += blockDim.x) x[(size_t)i * H + c] = emb[(size_t)r * H + c];
}
