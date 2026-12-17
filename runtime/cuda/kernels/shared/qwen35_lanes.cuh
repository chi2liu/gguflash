#pragma once
// Lanes (speculation x batching) for the Gated-DeltaNet hybrid families: GDN kernels over packed rows of several sequences.
// Row t belongs to lane lc->lane_of[t]; a lane's rows are consecutive positions of one sequence, starting from that sequence's committed
// state (slot lc->slotl[lane]). The arithmetic is exactly that of gdn_prep / gdn_rec / gdn_fold_state (explicit fma via dot4x / upd4x),
// so a lane computes bit for bit what the same sequence computes alone. Attention uses qkrope35 / attn35_split / attn35_combine with C = LCtl.
#include "cuda/kernels/shared/qwen35_kv_q8.cuh"

// conv1d + silu + l2 norms + gates for the packed rows. Row t is local row j of its lane: conv taps come from the lane's committed history for k < 3,
// else from the lane's previous raw rows. grid (R, G_CH/128), block 128
template <class Dm>
__global__ void gdn_prep_L(const float* qkv, const float* convw, const float* convh, const float* braw, const float* araw, const float* dtb, const float* ssma,
                           float* qn_out, float* tkn, float* tv, float* tg, float* tb, float* traw, const LCtl* lc) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int t = blockIdx.x, y = blockIdx.y, d = threadIdx.x, c = y * 128 + d;
  if (t >= lc->total) return;
  const int ln = lc->lane_of[t], f = lc->first[ln], j = t - f;
  convh += (size_t)lc->slot[t] * (G_CH * 3);
  const float w0 = convw[c * 4 + 0], w1 = convw[c * 4 + 1], w2 = convw[c * 4 + 2], w3 = convw[c * 4 + 3];
  float x[4];
#pragma unroll
  for (int jj = 0; jj < 4; jj++) { const int k = j + jj; x[jj] = k < 3 ? convh[c * 3 + k] : qkv[(size_t)(f + k - 3) * G_CH + c]; }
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
// delta-rule scan of every lane's rows from its committed state (no commit: the accepted prefix is folded afterwards). grid (G_HV, 16, lanes)
template <class Dm>
__global__ void __launch_bounds__(128) gdn_rec_L(const float* S, const float* qn, const float* tkn, const float* tv, const float* tg, const float* tb, float* o_out, const LCtl* lc) {
  QWEN35_DIMS(Dm);
  pdl_trigger();
  const int ln = blockIdx.z;
  if (ln >= lc->nl) return;
  const int h = blockIdx.x, kh = h % G_HK, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  S += (size_t)lc->slotl[ln] * ((size_t)G_HV * 128 * 128);
  const int c0 = blockIdx.y * 8 + warp * 2;
  float4 s0 = *((const float4*)(S + ((size_t)h * 128 + c0) * 128) + lane), s1 = *((const float4*)(S + ((size_t)h * 128 + c0 + 1) * 128) + lane);
  pdl_wait();
  const int f = lc->first[ln], T = lc->n[ln];
  for (int t = f; t < f + T; t++) {
    const float4 kv4 = *((const float4*)(tkn + ((size_t)t * G_HK + kh) * G_D) + lane), q4 = *((const float4*)(qn + ((size_t)t * G_HK + kh) * G_D) + lane);
    const float g = expf(tg[t * G_HV + h]), b = tb[t * G_HV + h];
    const float v0 = tv[((size_t)t * G_HV + h) * G_D + c0], v1 = tv[((size_t)t * G_HV + h) * G_D + c0 + 1];
    const float m0 = warp_sum(dot4x(s0, kv4)), m1 = warp_sum(dot4x(s1, kv4));
    const float d0 = __fmul_rn(__fmaf_rn(-g, m0, v0), b), d1 = __fmul_rn(__fmaf_rn(-g, m1, v1), b);
    s0 = upd4x(s0, g, kv4, d0); s1 = upd4x(s1, g, kv4, d1);
    const float o0 = warp_sum(dot4x(s0, q4)), o1 = warp_sum(dot4x(s1, q4));
    if (lane == 0) { const float sc = 0.088388347648318f; o_out[((size_t)t * G_HV + h) * G_D + c0] = o0 * sc; o_out[((size_t)t * G_HV + h) * G_D + c0 + 1] = o1 * sc; }
  }
}
// fold the first n rows of a lane's tape (packed rows first .. first+n-1) onto the lane's committed state. grid (G_HV, 16, nlayers)
template <class Dm>
__global__ void __launch_bounds__(128) gdn_fold_state_L(const GdnPtrs* ptrs, int slot, int first, int n) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  GdnPtrs P = ptrs[blockIdx.z];
  const int h = blockIdx.x, kh = h % G_HK, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c0 = blockIdx.y * 8 + warp * 2;
  if (n <= 0) return;
  P.S += (size_t)slot * ((size_t)G_HV * 128 * 128);
  float4 s0 = *((const float4*)(P.S + ((size_t)h * 128 + c0) * 128) + lane), s1 = *((const float4*)(P.S + ((size_t)h * 128 + c0 + 1) * 128) + lane);
  for (int t = first; t < first + n; t++) {
    const float4 kv4 = *((const float4*)(P.tkn + ((size_t)t * G_HK + kh) * G_D) + lane);
    const float g = expf(P.tg[t * G_HV + h]), b = P.tb[t * G_HV + h];
    const float v0 = P.tv[((size_t)t * G_HV + h) * G_D + c0], v1 = P.tv[((size_t)t * G_HV + h) * G_D + c0 + 1];
    const float m0 = warp_sum(dot4x(s0, kv4)), m1 = warp_sum(dot4x(s1, kv4));
    const float d0 = __fmul_rn(__fmaf_rn(-g, m0, v0), b), d1 = __fmul_rn(__fmaf_rn(-g, m1, v1), b);
    s0 = upd4x(s0, g, kv4, d0); s1 = upd4x(s1, g, kv4, d1);
  }
  *((float4*)(P.S + ((size_t)h * 128 + c0) * 128) + lane) = s0; *((float4*)(P.S + ((size_t)h * 128 + c0 + 1) * 128) + lane) = s1;
}
// new conv history of a lane after its n accepted rows. grid (G_CH/256, nlayers)
template <class Dm>
__global__ void gdn_fold_conv_L(const GdnPtrs* ptrs, int slot, int first, int n) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  GdnPtrs P = ptrs[blockIdx.y];
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (n <= 0) return;
  float* ch = P.convh + (size_t)slot * (G_CH * 3);
  float nh[3];
#pragma unroll
  for (int m = 0; m < 3; m++) { const int k = n + m; nh[m] = k < 3 ? ch[c * 3 + k] : P.traw[(size_t)(first + k - 3) * G_CH + c]; }
#pragma unroll
  for (int m = 0; m < 3; m++) ch[c * 3 + m] = nh[m];
}
