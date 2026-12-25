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
  pdl_trigger(); pdl_wait();
  const int t = blockIdx.x, y = blockIdx.y, d = threadIdx.x, c = y * 128 + d;
  const int seq = bat ? t : ctl->seq0;                         // bat: row t is sequence slot t (one token per sequence)
  convh += (size_t)seq * (G_CH * 3);
  const float w0 = convw[c * 4 + 0], w1 = convw[c * 4 + 1], w2 = convw[c * 4 + 2], w3 = convw[c * 4 + 3];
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
__global__ void __launch_bounds__(128) gdn_rec(float* S, const float* qn, const float* tkn, const float* tv, const float* tg, const float* tb, float* o_out, const Ctl* ctl, int R, int commit, int bat) {
  QWEN35_DIMS(Dm);
  pdl_trigger();
  const int h = blockIdx.x, kh = h % G_HK, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  S += (size_t)(bat ? blockIdx.z : ctl->seq0) * ((size_t)G_HV * 128 * 128);
  const int c0 = blockIdx.y * 8 + warp * 2;
  float4 s0 = *((const float4*)(S + ((size_t)h * 128 + c0) * 128) + lane), s1 = *((const float4*)(S + ((size_t)h * 128 + c0 + 1) * 128) + lane);
  pdl_wait();
  const int T = bat ? (blockIdx.z < ctl->nrows ? blockIdx.z + 1 : 0) : (commit ? min(R, ctl->nrows) : R);
  const int t0 = bat ? blockIdx.z : 0;
  // software-pipelined: the inputs of step t+1 are loaded (and g = exp(.) computed) while step t runs, so the serial chain does not wait on global memory
  float4 kv4, q4; float g = 0.f, b = 0.f, v0 = 0.f, v1 = 0.f;
  if (t0 < T) {
    kv4 = *((const float4*)(tkn + ((size_t)t0 * G_HK + kh) * G_D) + lane); q4 = *((const float4*)(qn + ((size_t)t0 * G_HK + kh) * G_D) + lane);
    g = expf(tg[t0 * G_HV + h]); b = tb[t0 * G_HV + h];
    v0 = tv[((size_t)t0 * G_HV + h) * G_D + c0]; v1 = tv[((size_t)t0 * G_HV + h) * G_D + c0 + 1];
  }
  for (int t = t0; t < T; t++) {
    float4 nkv4 = kv4, nq4 = q4; float ng = g, nb = b, nv0 = v0, nv1 = v1;
    if (t + 1 < T) {
      nkv4 = *((const float4*)(tkn + ((size_t)(t + 1) * G_HK + kh) * G_D) + lane); nq4 = *((const float4*)(qn + ((size_t)(t + 1) * G_HK + kh) * G_D) + lane);
      ng = expf(tg[(t + 1) * G_HV + h]); nb = tb[(t + 1) * G_HV + h];
      nv0 = tv[((size_t)(t + 1) * G_HV + h) * G_D + c0]; nv1 = tv[((size_t)(t + 1) * G_HV + h) * G_D + c0 + 1];
    }
    const float m0 = warp_sum(dot4x(s0, kv4)), m1 = warp_sum(dot4x(s1, kv4));
    const float d0 = __fmul_rn(__fmaf_rn(-g, m0, v0), b), d1 = __fmul_rn(__fmaf_rn(-g, m1, v1), b);
    s0 = upd4x(s0, g, kv4, d0); s1 = upd4x(s1, g, kv4, d1);
    const float o0 = warp_sum(dot4x(s0, q4)), o1 = warp_sum(dot4x(s1, q4));
    if (lane == 0) { const float sc = 0.088388347648318f; o_out[((size_t)t * G_HV + h) * G_D + c0] = o0 * sc; o_out[((size_t)t * G_HV + h) * G_D + c0 + 1] = o1 * sc; }
    kv4 = nkv4; q4 = nq4; g = ng; b = nb; v0 = nv0; v1 = nv1;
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
// split-K flash-decode attention, GQA Q_NH/Q_NKV:1, head_dim 256. grid (Q_SPL, Q_NKV, R), block 256 (warps 0..HPK-1 = the q heads of the group)
template <class Dm, class C = Ctl>   // C: Ctl (one sequence / batch) or LCtl (lanes)
__global__ void __launch_bounds__(256) attn35_split(const float* q, const half* Kc, const half* Vc, float* part, float* ml, const C* ctl, KvAddr ka) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int s = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
  const int len = row_pos(ctl, r) + 1, chunk = chunk_for(len), start = s * chunk;
  if (start >= len) return;
  const int end = min(len, start + chunk), tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  __shared__ float qs[HPK][Q_HD];
  __shared__ __align__(16) half Ks[32][Q_HD + 8];
  __shared__ __align__(16) half Vs[32][Q_HD];
  __shared__ float ps[HPK][32]; __shared__ float scs[HPK]; __shared__ float mlsh[HPK][2];
  for (int h = 0; h < HPK; h++) qs[h][tid] = q[((size_t)r * Q_NH + kvh * HPK + h) * Q_HD + tid] * 0.0625f;
  const int seq = row_seq(ctl, r);
  float m = -INFINITY, l = 0.f, acc[HPK] = {};
  for (int tile = start; tile < end; tile += 32) {
    const size_t tb = kv_row(ka, seq, Q_NKV, kvh, tile, Q_HD); const half* Kp = Kc + tb; const half* Vp = Vc + tb;   // the 32 rows of a tile are consecutive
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
