#pragma once
#include "cuda/kernels/shared/qwen35_lanes.cuh"

// Fused Q4_K token embedding + unweighted RMSNorm (writes x) + L[0].an RMSNorm + Q8_1 quant (grid R, block 832 = 26 warps * 32).
template <class C = Ctl>
__global__ void __launch_bounds__(832) muse_embed_q4k_rms_quant(
    const uint8_t* emb, const C* ctl, float* x, const float* w0, int8_t* xB, float2* xsc, float eps) {
  pdl_trigger();
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float wv[8];
#pragma unroll
  for (int i = 0; i < 8; i++) wv[i] = w0[(warp * 8 + i) * 32 + lane];
  pdl_wait();
  const uint8_t* row = emb + (size_t)ctl->tok[r] * 26 * 144;
  const uint8_t* b = row + warp * 144;
  const float d = __half2float(*(const half*)b), dm = __half2float(*(const half*)(b + 2));
  float v[8], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    int sc, mn;
    scale_min_k4(i, b + 4, sc, mn);
    const uint8_t byte = b[16 + (i >> 1) * 32 + lane];
    const int q = (i & 1) ? (byte >> 4) : (byte & 15);
    v[i] = d * sc * q - dm * mn;
    ss += v[i] * v[i];
  }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs1 = rsqrtf(warp_sum(lane < 26 ? red[lane] : 0.f) / (float)M_H + eps);
  float* xr = x + (size_t)r * M_H;
  float ss2 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int c = (warp * 8 + i) * 32 + lane;
    v[i] *= rs1;
    xr[c] = v[i];
    ss2 += v[i] * v[i];
  }
  ss2 = warp_sum(ss2);
  if (lane == 0) red[warp] = ss2;
  __syncthreads();
  const float rs2 = rsqrtf(warp_sum(lane < 26 ? red[lane] : 0.f) / (float)M_H + eps);
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int grp = warp * 8 + i;
    quant_store(v[i] * rs2 * wv[i], r, grp, 208, xB, xsc, lane);
  }
}

// Fused Split-K reduce + post-sublayer RMSNorm + residual add + optional DFlash tap copy + next pre-norm + Q8_1 quant (grid R, block 832).
template <int SK>
__global__ void __launch_bounds__(832) muse_sk_post_add_prenorm_quant(
    float* x, const float* __restrict__ skbuf, int R, const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ next_w, int8_t* xB, float2* xsc, float next_eps,
    float* taps, int tap_idx) {
  pdl_trigger();
  constexpr int H4 = M_H >> 2;
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int sub = lane >> 3, l8 = lane & 7;
  const float4* pw4 = (const float4*)post_w;
  const float4* nw4 = (const float4*)next_w;
  float4 pw[2], nw[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int idx4 = ((warp * 2 + i) * 4 + sub) * 8 + l8;
    pw[i] = pw4[idx4];
    if (nw4) nw[i] = nw4[idx4];
  }
  pdl_wait();
  float4* xr4 = (float4*)(x + (size_t)r * M_H);
  const float4* sk4 = (const float4*)skbuf;
  float4 sv[2]; float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int idx4 = ((warp * 2 + i) * 4 + sub) * 8 + l8;
    float4 sum = sk4[((size_t)0 * R + r) * H4 + idx4];
#pragma unroll
    for (int sk = 1; sk < SK; sk++) {
      const float4 p = sk4[((size_t)sk * R + r) * H4 + idx4];
      sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
    }
    sv[i] = sum;
    ss = fmaf(sum.x, sum.x, ss); ss = fmaf(sum.y, sum.y, ss);
    ss = fmaf(sum.z, sum.z, ss); ss = fmaf(sum.w, sum.w, ss);
  }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs_post = rsqrtf(warp_sum(lane < 26 ? red[lane] : 0.f) / (float)M_H + post_eps);
  float4 xv[2]; float ss2 = 0.f;
  float4* tr4 = (tap_idx >= 0) ? (float4*)(taps + (size_t)r * M_TAPW + (size_t)tap_idx * M_H) : nullptr;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int idx4 = ((warp * 2 + i) * 4 + sub) * 8 + l8;
    const float4 xo = xr4[idx4];
    const float4 xn = make_float4(xo.x + sv[i].x * rs_post * pw[i].x,
                                  xo.y + sv[i].y * rs_post * pw[i].y,
                                  xo.z + sv[i].z * rs_post * pw[i].z,
                                  xo.w + sv[i].w * rs_post * pw[i].w);
    xr4[idx4] = xn;
    if (tr4) tr4[idx4] = xn;
    xv[i] = xn;
    ss2 = fmaf(xn.x, xn.x, ss2); ss2 = fmaf(xn.y, xn.y, ss2);
    ss2 = fmaf(xn.z, xn.z, ss2); ss2 = fmaf(xn.w, xn.w, ss2);
  }
  if (!nw4) return;
  ss2 = warp_sum(ss2);
  if (lane == 0) red[warp] = ss2;
  __syncthreads();
  const float rs_next = rsqrtf(warp_sum(lane < 26 ? red[lane] : 0.f) / (float)M_H + next_eps);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int grp = (warp * 2 + i) * 4 + sub;
    const float4 y = make_float4(xv[i].x * rs_next * nw[i].x, xv[i].y * rs_next * nw[i].y,
                                 xv[i].z * rs_next * nw[i].z, xv[i].w * rs_next * nw[i].w);
    quant_store4(y, r, grp, 208, xB, xsc, l8);
  }
}

// Fused post-sublayer RMSNorm + residual add + optional DFlash tap copy + next pre-norm + Q8_1 quant (grid R, block 832).
__global__ void __launch_bounds__(832) muse_post_add_prenorm_quant(
    float* x, const float* sub, const float* post_w, float post_eps,
    const float* next_w, int8_t* xB, float2* xsc, float next_eps,
    float* taps, int tap_idx) {
  pdl_trigger();
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float pw[8], nw[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int c = (warp * 8 + i) * 32 + lane;
    pw[i] = post_w[c];
    if (next_w) nw[i] = next_w[c];
  }
  pdl_wait();
  float* xr = x + (size_t)r * M_H;
  const float* sr = sub + (size_t)r * M_H;
  float sv[8], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    sv[i] = sr[(warp * 8 + i) * 32 + lane];
    ss += sv[i] * sv[i];
  }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs_post = rsqrtf(warp_sum(lane < 26 ? red[lane] : 0.f) / (float)M_H + post_eps);
  float xv[8], ss2 = 0.f;
  float* tr = (tap_idx >= 0) ? (taps + (size_t)r * M_TAPW + (size_t)tap_idx * M_H) : nullptr;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int c = (warp * 8 + i) * 32 + lane;
    const float xn = xr[c] + sv[i] * rs_post * pw[i];
    xr[c] = xn;
    if (tr) tr[c] = xn;
    xv[i] = xn;
    ss2 += xn * xn;
  }
  if (!next_w) return;
  ss2 = warp_sum(ss2);
  if (lane == 0) red[warp] = ss2;
  __syncthreads();
  const float rs_next = rsqrtf(warp_sum(lane < 26 ? red[lane] : 0.f) / (float)M_H + next_eps);
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int grp = warp * 8 + i;
    quant_store(xv[i] * rs_next * nw[i], r, grp, 208, xB, xsc, lane);
  }
}

// Fused scale + softcap + argmax1 for greedy decode/verify (avoids writing & re-reading R * 262,144 floats).
__global__ void __launch_bounds__(256) muse_argmax1_softcap(
    const float* logits, int V, Best* pb, int nb, float scale, float cap) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, b = blockIdx.y;
  float bv = -INFINITY; int bi = 0x7fffffff;
  for (int i = b * 256 + (int)threadIdx.x; i < V; i += nb * 256) {
    float v = logits[(size_t)r * V + i] * scale;
    if (cap > 0.f) v = cap * tanhf(v / cap);
    if (better(v, i, bv, bi)) { bv = v; bi = i; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[8]; __shared__ int si[8];
  if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 8; i++) if (better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; }
    pb[r * nb + b] = {bv, bi};
  }
}


// Unweighted RMSNorm in-place across M_H = 6656 (after token embedding & vision row scatter).
__global__ void __launch_bounds__(1024) muse_rms_unweighted_inplace(float* x, float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* xr = x + (size_t)r * M_H;
  float ss = 0.f;
  for (int c = tid; c < M_H; c += 1024) { const float v = xr[c]; ss += v * v; }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) / (float)M_H + eps);
  for (int c = tid; c < M_H; c += 1024) xr[c] *= rs;
}

// Post-sublayer RMSNorm + residual add: x[r] += rmsnorm(sub[r], w, post_eps)  (post_eps = 1e-8f).
__global__ void __launch_bounds__(1024) muse_post_rms_add(float* x, const float* sub, const float* w, float post_eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* xr = x + (size_t)r * M_H;
  const float* sr = sub + (size_t)r * M_H;
  float ss = 0.f;
  for (int c = tid; c < M_H; c += 1024) { const float v = sr[c]; ss += v * v; }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) / (float)M_H + post_eps);
  for (int c = tid; c < M_H; c += 1024) xr[c] += sr[c] * rs * w[c];
}

// Prefill pre-norm to fp16 across M_H = 6656.
__global__ void __launch_bounds__(1024) muse_rms_half(const float* x, const float* w, half* xh, float eps) {
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* xr = x + (size_t)r * M_H;
  half* yr = xh + (size_t)r * M_H;
  float ss = 0.f;
  for (int c = tid; c < M_H; c += 1024) { const float v = xr[c]; ss += v * v; }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) / (float)M_H + eps);
  for (int c = tid; c < M_H; c += 1024) yr[c] = __float2half(xr[c] * rs * w[c]);
}

// Prefill SwiGLU to fp16 across M_FF = 19968 (78 blocks of 256 per row).
__global__ void __launch_bounds__(256) muse_silu_half(const float* g1, const float* g2, half* fh) {
  const size_t i = (size_t)blockIdx.x * M_FF + (size_t)blockIdx.y * 256 + threadIdx.x;
  const float g = g1[i], u = g2[i];
  fh[i] = __float2half((g / (1.f + __expf(-g))) * u);
}

// Q/K per-head 128-dim RMSNorm + conditional adjacent-pair RoPE (base=500000 on sliding layers, none on full layers) + KV write.
// grid (R, M_NH + 2*M_NKV), block 128.
template <class C = Ctl, bool Q8 = false>
__global__ void __launch_bounds__(128) muse_qkrope(
    const float* qraw, const float* kk, const float* vv, const float* qnw, const float* knw,
    float* qout, void* Kc, void* Vc, float* Ksc, float* Vsc,
    const C* ctl, KvAddr ka, float base, float eps, int slide, const RopeAux* ra) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  const int pos = row_pos(ctl, r), seq = row_seq(ctl, r);
  __shared__ float red[4], red2[4], xs[M_HD];

  if (hh >= M_NH + M_NKV) {
    const int h = hh - (M_NH + M_NKV);
    const float x = vv[(size_t)r * M_KVD + h * M_HD + d];
    const size_t row = kv_row(ka, seq, M_NKV, h, pos, M_HD);
    if constexpr (Q8) {
      const float mx = block_max128(fabsf(x), red2);
      ((int8_t*)Vc)[row + d] = kv_code(x, mx);
      if (d == 0) Vsc[row / M_HD] = mx == 0.f ? 0.f : mx / 127.f;
    } else {
      ((half*)Vc)[row + d] = __float2half(x);
    }
    return;
  }

  const bool isq = hh < M_NH;
  const float x = isq ? qraw[((size_t)r * M_NH + hh) * M_HD + d]
                      : kk[(size_t)r * M_KVD + (hh - M_NH) * M_HD + d];
  const float ss = warp_sum(x * x);
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)M_HD + eps);
  xs[d] = x * rs * (isq ? qnw[d] : knw[d]);
  __syncthreads();

  float o = xs[d];
  if (slide) {
    const int pair = d >> 1;
    const int rpos = ra ? (pos - ra->delta) : pos;
    const float freq = powf(base, -2.f * (float)pair / (float)M_HD);
    float sn, cs; sincosf((float)rpos * freq, &sn, &cs);
    const float x0 = xs[2 * pair], x1 = xs[2 * pair + 1];
    o = (d & 1) == 0 ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
  }

  if (isq) {
    qout[((size_t)r * M_NH + hh) * M_HD + d] = o;
    return;
  }
  const int h = hh - M_NH;
  const size_t row = kv_row(ka, seq, M_NKV, h, pos, M_HD);
  if constexpr (Q8) {
    __syncthreads();
    const float mx = block_max128(fabsf(o), red2);
    ((int8_t*)Kc)[row + d] = kv_code(o, mx);
    if (d == 0) Ksc[row / M_HD] = mx == 0.f ? 0.f : mx / 127.f;
  } else {
    ((half*)Kc)[row + d] = __float2half(o);
  }
}

__device__ __forceinline__ void muse_split_bounds(int pos, int slide, int& t_first, int& tps, int& ntiles, int& nact, int& k_lo, int& k_hi) {
  k_hi = pos + 1;
  k_lo = slide ? max(0, pos - (M_WIN - 1)) : 0;
  t_first = k_lo & ~31;                           // 32-aligned for paged KV
  ntiles = (k_hi - t_first + 31) >> 5;
  tps = max(2, (ntiles + M_SPL - 1) / M_SPL);     // >= 64 keys per active split
  nact = (ntiles + tps - 1) / tps;
}

// Tensor-Core Split-K GQA 16:1 attention with 4-row shared KV tiles in SMEM.
// grid (M_SPL, M_NKV, (R + 3) / 4), block 128 (4 warps: warp w owns row r0 + w and all 16 query heads of kvh).
template <class C = Ctl, bool Q8 = false>
__global__ void __launch_bounds__(128, 3) muse_attn_split(
    const float* q, const void* Kc, const void* Vc, const float* Ksc, const float* Vsc,
    float* part, float* ml, const C* ctl, KvAddr ka, int slide, int R) {
  pdl_trigger(); pdl_wait();
  const int s = blockIdx.x, kvh = blockIdx.y, r0 = blockIdx.z * 4;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;

  __shared__ int kt_beg[4], kt_end[4], k_lo_a[4], k_hi_a[4], seq_a[4], s_meta[6];
  __shared__ bool act[4];
  if (tid < 4) {
    const int rr = r0 + tid;
    bool ok = false;
    if (rr < R) {
      const int p = row_pos(ctl, rr), sq = row_seq(ctl, rr);
      int tf, tps, nt, na, klo, khi;
      muse_split_bounds(p, slide, tf, tps, nt, na, klo, khi);
      if (s < na) {
        ok = true;
        kt_beg[tid] = (tf >> 5) + s * tps;
        kt_end[tid] = (tf >> 5) + min(nt, (s + 1) * tps);
        k_lo_a[tid] = klo; k_hi_a[tid] = khi; seq_a[tid] = sq;
      }
    }
    act[tid] = ok;
  }
  __syncthreads();
  if (tid == 0) {
    int any_a = 0, same_s = 1, sq0 = -1, kmin = 0x7fffffff, kmax = 0, mkhi = 0;
    for (int rw = 0; rw < 4; rw++) if (act[rw]) {
      any_a = 1;
      if (sq0 < 0) sq0 = seq_a[rw]; else if (seq_a[rw] != sq0) same_s = 0;
      kmin = min(kmin, kt_beg[rw]); kmax = max(kmax, kt_end[rw]); mkhi = max(mkhi, k_hi_a[rw]);
    }
    s_meta[0] = any_a; s_meta[1] = same_s; s_meta[2] = kmin; s_meta[3] = kmax; s_meta[4] = mkhi; s_meta[5] = sq0;
  }
  __syncthreads();
  if (!s_meta[0]) return;
  const bool same_seq = s_meta[1] != 0;
  const int seq0 = s_meta[5], kt_min = s_meta[2], kt_max = s_meta[3], max_khi = s_meta[4];

  __shared__ __align__(16) half Ks[32][136];
  __shared__ __align__(16) half Vs[32][136];

  const int rw_me = r0 + w;
  const bool w_act = act[w];
  const int w_klo = w_act ? k_lo_a[w] : 0, w_khi = w_act ? k_hi_a[w] : 0;
  uint32_t qf[8][4];
  constexpr float sm = 0.08838834764831845f;
  if (w_act) {
    const int hA = g, hB = g + 8;
#pragma unroll
    for (int st = 0; st < 8; st++) {
      const int d = st * 16 + t4 * 2;
      const float* qa = q + ((size_t)rw_me * M_NH + kvh * M_HPK + hA) * M_HD + d;
      const float* qb = q + ((size_t)rw_me * M_NH + kvh * M_HPK + hB) * M_HD + d;
      const float2 a0 = *(const float2*)qa, a2 = *(const float2*)(qa + 8);
      const float2 b0 = *(const float2*)qb, b2 = *(const float2*)(qb + 8);
      qf[st][0] = pack_h2(a0.x * sm, a0.y * sm); qf[st][1] = pack_h2(b0.x * sm, b0.y * sm);
      qf[st][2] = pack_h2(a2.x * sm, a2.y * sm); qf[st][3] = pack_h2(b2.x * sm, b2.y * sm);
    }
  }

  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
  float mA_ = -INFINITY, mB_ = -INFINITY, lA = 0.f, lB = 0.f;

  auto load_kv_tile = [&](int sq, int kt, int khi_lim) {
    const size_t tb = kv_row(ka, sq, M_NKV, kvh, kt * 32, M_HD);
    if constexpr (Q8) {
      const int8_t* Kp = (const int8_t*)Kc + tb; const int8_t* Vp = (const int8_t*)Vc + tb;
      const float* Ksp = Ksc + tb / M_HD; const float* Vsp = Vsc + tb / M_HD;
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const int idx = tid + p * 128, key = idx >> 3, c = idx & 7, kk = kt * 32 + key;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = kv; float ks = 0.f, vs = 0.f;
        if (kk < khi_lim) { kv = *((const uint4*)(Kp + (size_t)key * M_HD) + c); vv = *((const uint4*)(Vp + (size_t)key * M_HD) + c); ks = Ksp[key]; vs = Vsp[key]; }
        deq16(kv, ks, &Ks[key][c * 16]); deq16(vv, vs, &Vs[key][c * 16]);
      }
    } else {
      const half* Kp = (const half*)Kc + tb; const half* Vp = (const half*)Vc + tb;
#pragma unroll
      for (int p = 0; p < 4; p++) {
        const int idx = tid + p * 128, key = idx >> 4, c = idx & 15, kk = kt * 32 + key;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
        if (kk < khi_lim) { kv = *((const uint4*)(Kp + (size_t)key * M_HD) + c); vv = *((const uint4*)(Vp + (size_t)key * M_HD) + c); }
        *(uint4*)&Ks[key][c * 8] = kv; *(uint4*)&Vs[key][c * 8] = vv;
      }
    }
  };

  auto step_warp = [&](int kt) {
    float sc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int st = 0; st < 8; st++) {
        uint32_t b0, b1; const int lr = lane & 15;
        ldsm_x2(b0, b1, &Ks[nt * 8 + (lr & 7)][st * 16 + (lr >> 3) * 8]);
        mma_f16(sc[nt], qf[st][0], qf[st][1], qf[st][2], qf[st][3], b0, b1);
      }
    float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int kk = kt * 32 + nt * 8 + t4 * 2;
      if (kk < w_klo || kk >= w_khi) { sc[nt][0] = -INFINITY; sc[nt][2] = -INFINITY; }
      if (kk + 1 < w_klo || kk + 1 >= w_khi) { sc[nt][1] = -INFINITY; sc[nt][3] = -INFINITY; }
      mxA = fmaxf(mxA, fmaxf(sc[nt][0], sc[nt][1])); mxB = fmaxf(mxB, fmaxf(sc[nt][2], sc[nt][3]));
    }
    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
    const float nmA = fmaxf(mA_, mxA), nmB = fmaxf(mB_, mxB);
    const float scA = (mA_ == -INFINITY) ? 0.f : __expf(mA_ - nmA), scB = (mB_ == -INFINITY) ? 0.f : __expf(mB_ - nmB);
    float sA = 0.f, sB = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      sc[nt][0] = (sc[nt][0] == -INFINITY) ? 0.f : __expf(sc[nt][0] - nmA);
      sc[nt][1] = (sc[nt][1] == -INFINITY) ? 0.f : __expf(sc[nt][1] - nmA);
      sc[nt][2] = (sc[nt][2] == -INFINITY) ? 0.f : __expf(sc[nt][2] - nmB);
      sc[nt][3] = (sc[nt][3] == -INFINITY) ? 0.f : __expf(sc[nt][3] - nmB);
      sA += sc[nt][0] + sc[nt][1]; sB += sc[nt][2] + sc[nt][3];
    }
    sA += __shfl_xor_sync(0xffffffffu, sA, 1); sA += __shfl_xor_sync(0xffffffffu, sA, 2);
    sB += __shfl_xor_sync(0xffffffffu, sB, 1); sB += __shfl_xor_sync(0xffffffffu, sB, 2);
    lA = lA * scA + sA; lB = lB * scB + sB; mA_ = nmA; mB_ = nmB;
#pragma unroll
    for (int i = 0; i < 16; i++) { o[i][0] *= scA; o[i][1] *= scA; o[i][2] *= scB; o[i][3] *= scB; }
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const uint32_t a0 = pack_h2(sc[2 * j][0], sc[2 * j][1]), a1 = pack_h2(sc[2 * j][2], sc[2 * j][3]);
      const uint32_t a2 = pack_h2(sc[2 * j + 1][0], sc[2 * j + 1][1]), a3 = pack_h2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
#pragma unroll
      for (int nd = 0; nd < 16; nd++) {
        uint32_t b0, b1; const int lr = lane & 15;
        ldsm_x2_t(b0, b1, &Vs[j * 16 + (lr & 7) + (lr >> 3) * 8][nd * 8]);
        mma_f16(o[nd], a0, a1, a2, a3, b0, b1);
      }
    }
  };

  if (same_seq && (kt_max - kt_min) <= (kt_end[0] - kt_beg[0] + 4)) {
    for (int kt = kt_min; kt < kt_max; kt++) {
      load_kv_tile(seq0, kt, max_khi);
      __syncthreads();
      if (w_act && kt >= kt_beg[w] && kt < kt_end[w]) step_warp(kt);
      __syncthreads();
    }
  } else {
    for (int ow = 0; ow < 4; ow++) {
      if (!act[ow]) continue;
      for (int kt = kt_beg[ow]; kt < kt_end[ow]; kt++) {
        load_kv_tile(seq_a[ow], kt, k_hi_a[ow]);
        __syncthreads();
        if (w == ow) step_warp(kt);
        __syncthreads();
      }
    }
  }

  if (w_act) {
    const int hA = g, hB = g + 8;
    const size_t idxA = ((size_t)rw_me * M_NH + kvh * M_HPK + hA) * M_SPL + s;
    const size_t idxB = ((size_t)rw_me * M_NH + kvh * M_HPK + hB) * M_SPL + s;
#pragma unroll
    for (int nd = 0; nd < 16; nd++) {
      const int d = nd * 8 + t4 * 2;
      *(float2*)(part + idxA * M_HD + d) = make_float2(o[nd][0], o[nd][1]);
      *(float2*)(part + idxB * M_HD + d) = make_float2(o[nd][2], o[nd][3]);
    }
    if (t4 == 0) {
      ml[idxA * 2 + 0] = mA_; ml[idxA * 2 + 1] = lA;
      ml[idxB * 2 + 0] = mB_; ml[idxB * 2 + 1] = lB;
    }
  }
}

// Merge splits, apply sigmoid(gate), quantize to Q8_1 for attn_output (K = M_QD = 4096). grid (M_NH, R), block 128.
// Tree verification QK-RMSNorm + RoPE: writes K/V into per-layer scratch Kb/Vb[M_NKV, 16, M_HD] at pos = tc->pos0 + depth[r].
__global__ void __launch_bounds__(128) muse_qkrope_tree(
    const float* qraw, const float* kk, const float* vv, const float* qnw, const float* knw,
    float* qout, half* Kb, half* Vb, const TreeCtl* tc, float base, float eps, int slide, const RopeAux* ra) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  const int pos = tc->pos0 + (int)tc->depth[r];
  __shared__ float red[4], xs[M_HD];

  if (hh >= M_NH + M_NKV) {
    const int h = hh - (M_NH + M_NKV);
    const float x = vv[(size_t)r * M_KVD + h * M_HD + d];
    Vb[((size_t)h * 16 + r) * M_HD + d] = __float2half(x);
    return;
  }

  const bool isq = hh < M_NH;
  const float x = isq ? qraw[((size_t)r * M_NH + hh) * M_HD + d]
                      : kk[(size_t)r * M_KVD + (hh - M_NH) * M_HD + d];
  const float ss = warp_sum(x * x);
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)M_HD + eps);
  xs[d] = x * rs * (isq ? qnw[d] : knw[d]);
  __syncthreads();

  float o = xs[d];
  if (slide) {
    const int pair = d >> 1;
    const int rpos = ra ? (pos - ra->delta) : pos;
    const float freq = powf(base, -2.f * (float)pair / (float)M_HD);
    float sn, cs; sincosf((float)rpos * freq, &sn, &cs);
    const float x0 = xs[2 * pair], x1 = xs[2 * pair + 1];
    o = (d & 1) == 0 ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
  }

  if (isq) {
    qout[((size_t)r * M_NH + hh) * M_HD + d] = o;
    return;
  }
  const int h = hh - M_NH;
  Kb[((size_t)h * 16 + r) * M_HD + d] = __float2half(o);
}

// Tensor-Core Split-K GQA 16:1 tree attention (FP16 KV, 100% bit-exact to muse_attn_split R=1).
// Shares committed Kc/Vc tiles (kt < pos0/32) across 4 tree rows; loads per-row ancestor Kb/Vb only on the 1-2 tail tiles.
__global__ void __launch_bounds__(128, 3) muse_attn_split_tree(
    const float* q, const half* Kc, const half* Vc, const half* Kb, const half* Vb,
    float* part, float* ml, const TreeCtl* tc, KvAddr ka, int slide, int R) {
  pdl_trigger(); pdl_wait();
  const int s = blockIdx.x, kvh = blockIdx.y, r0 = blockIdx.z * 4;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int pos0 = tc->pos0, seq0 = tc->seq0, kt_pos0 = pos0 >> 5;

  __shared__ int kt_beg[4], kt_end[4], k_lo_a[4], k_hi_a[4], s_meta[4];
  __shared__ bool act[4];
  if (tid < 4) {
    const int rr = r0 + tid;
    bool ok = false;
    if (rr < R) {
      const int p = pos0 + (int)tc->depth[rr];
      int tf, tps, nt, na, klo, khi;
      muse_split_bounds(p, slide, tf, tps, nt, na, klo, khi);
      if (s < na) {
        ok = true;
        kt_beg[tid] = (tf >> 5) + s * tps;
        kt_end[tid] = (tf >> 5) + min(nt, (s + 1) * tps);
        k_lo_a[tid] = klo; k_hi_a[tid] = khi;
      }
    }
    act[tid] = ok;
  }
  __syncthreads();
  if (tid == 0) {
    int any_a = 0, kmin = 0x7fffffff, kmax = 0, mkhi = 0;
    for (int rw = 0; rw < 4; rw++) if (act[rw]) {
      any_a = 1;
      kmin = min(kmin, kt_beg[rw]); kmax = max(kmax, kt_end[rw]); mkhi = max(mkhi, k_hi_a[rw]);
    }
    s_meta[0] = any_a; s_meta[1] = kmin; s_meta[2] = kmax; s_meta[3] = mkhi;
  }
  __syncthreads();
  if (!s_meta[0]) return;
  const int kt_min = s_meta[1], kt_max = s_meta[2], max_khi = s_meta[3];

  __shared__ __align__(16) half Ks[32][136];
  __shared__ __align__(16) half Vs[32][136];

  const int rw_me = r0 + w;
  const bool w_act = act[w];
  const int w_klo = w_act ? k_lo_a[w] : 0, w_khi = w_act ? k_hi_a[w] : 0;
  uint32_t qf[8][4];
  constexpr float sm = 0.08838834764831845f;
  if (w_act) {
    const int hA = g, hB = g + 8;
#pragma unroll
    for (int st = 0; st < 8; st++) {
      const int d = st * 16 + t4 * 2;
      const float* qa = q + ((size_t)rw_me * M_NH + kvh * M_HPK + hA) * M_HD + d;
      const float* qb = q + ((size_t)rw_me * M_NH + kvh * M_HPK + hB) * M_HD + d;
      const float2 a0 = *(const float2*)qa, a2 = *(const float2*)(qa + 8);
      const float2 b0 = *(const float2*)qb, b2 = *(const float2*)(qb + 8);
      qf[st][0] = pack_h2(a0.x * sm, a0.y * sm); qf[st][1] = pack_h2(b0.x * sm, b0.y * sm);
      qf[st][2] = pack_h2(a2.x * sm, a2.y * sm); qf[st][3] = pack_h2(b2.x * sm, b2.y * sm);
    }
  }

  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
  float mA_ = -INFINITY, mB_ = -INFINITY, lA = 0.f, lB = 0.f;

  auto step_warp = [&](int kt) {
    float sc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int st = 0; st < 8; st++) {
        uint32_t b0, b1; const int lr = lane & 15;
        ldsm_x2(b0, b1, &Ks[nt * 8 + (lr & 7)][st * 16 + (lr >> 3) * 8]);
        mma_f16(sc[nt], qf[st][0], qf[st][1], qf[st][2], qf[st][3], b0, b1);
      }
    float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int kk = kt * 32 + nt * 8 + t4 * 2;
      if (kk < w_klo || kk >= w_khi) { sc[nt][0] = -INFINITY; sc[nt][2] = -INFINITY; }
      if (kk + 1 < w_klo || kk + 1 >= w_khi) { sc[nt][1] = -INFINITY; sc[nt][3] = -INFINITY; }
      mxA = fmaxf(mxA, fmaxf(sc[nt][0], sc[nt][1])); mxB = fmaxf(mxB, fmaxf(sc[nt][2], sc[nt][3]));
    }
    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
    const float nmA = fmaxf(mA_, mxA), nmB = fmaxf(mB_, mxB);
    const float scA = (mA_ == -INFINITY) ? 0.f : __expf(mA_ - nmA), scB = (mB_ == -INFINITY) ? 0.f : __expf(mB_ - nmB);
    float sA = 0.f, sB = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      sc[nt][0] = (sc[nt][0] == -INFINITY) ? 0.f : __expf(sc[nt][0] - nmA);
      sc[nt][1] = (sc[nt][1] == -INFINITY) ? 0.f : __expf(sc[nt][1] - nmA);
      sc[nt][2] = (sc[nt][2] == -INFINITY) ? 0.f : __expf(sc[nt][2] - nmB);
      sc[nt][3] = (sc[nt][3] == -INFINITY) ? 0.f : __expf(sc[nt][3] - nmB);
      sA += sc[nt][0] + sc[nt][1]; sB += sc[nt][2] + sc[nt][3];
    }
    sA += __shfl_xor_sync(0xffffffffu, sA, 1); sA += __shfl_xor_sync(0xffffffffu, sA, 2);
    sB += __shfl_xor_sync(0xffffffffu, sB, 1); sB += __shfl_xor_sync(0xffffffffu, sB, 2);
    lA = lA * scA + sA; lB = lB * scB + sB; mA_ = nmA; mB_ = nmB;
#pragma unroll
    for (int i = 0; i < 16; i++) { o[i][0] *= scA; o[i][1] *= scA; o[i][2] *= scB; o[i][3] *= scB; }
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const uint32_t a0 = pack_h2(sc[2 * j][0], sc[2 * j][1]), a1 = pack_h2(sc[2 * j][2], sc[2 * j][3]);
      const uint32_t a2 = pack_h2(sc[2 * j + 1][0], sc[2 * j + 1][1]), a3 = pack_h2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
#pragma unroll
      for (int nd = 0; nd < 16; nd++) {
        uint32_t b0, b1; const int lr = lane & 15;
        ldsm_x2_t(b0, b1, &Vs[j * 16 + (lr & 7) + (lr >> 3) * 8][nd * 8]);
        mma_f16(o[nd], a0, a1, a2, a3, b0, b1);
      }
    }
  };

  __shared__ __align__(16) half Kbs[17][136];
  __shared__ __align__(16) half Vbs[17][136];
  const half* Kbp = Kb + (size_t)kvh * 16 * M_HD;
  const half* Vbp = Vb + (size_t)kvh * 16 * M_HD;
  const int kt_shared_end = min(kt_max, kt_pos0);
  for (int kt = kt_min; kt < kt_shared_end; kt++) {
    const size_t tb = kv_row(ka, seq0, M_NKV, kvh, kt * 32, M_HD);
    const half* Kp = Kc + tb; const half* Vp = Vc + tb;
#pragma unroll
    for (int p = 0; p < 4; p++) {
      const int idx = tid + p * 128, key = idx >> 4, c = idx & 15, kk = kt * 32 + key;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (kk < max_khi) { kv = *((const uint4*)(Kp + (size_t)key * M_HD) + c); vv = *((const uint4*)(Vp + (size_t)key * M_HD) + c); }
      *(uint4*)&Ks[key][c * 8] = kv; *(uint4*)&Vs[key][c * 8] = vv;
    }
    __syncthreads();
    if (w_act && kt >= kt_beg[w] && kt < kt_end[w]) step_warp(kt);
    __syncthreads();
  }
  if (kt_max > kt_pos0) {
    // Load all 16 tree nodes Kb/Vb into Kbs/Vbs once (plus row 16 zero sentinel), then run all 4 warps in parallel!
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int idx = tid + p * 128, node = idx >> 4, c = idx & 15;
      *(uint4*)&Kbs[node][c * 8] = *((const uint4*)(Kbp + (size_t)node * M_HD) + c);
      *(uint4*)&Vbs[node][c * 8] = *((const uint4*)(Vbp + (size_t)node * M_HD) + c);
    }
    if (tid < 16) {
      const uint4 z4 = make_uint4(0, 0, 0, 0);
      *(uint4*)&Kbs[16][tid * 8] = z4; *(uint4*)&Vbs[16][tid * 8] = z4;
    }
    for (int kt = max(kt_min, kt_pos0); kt < kt_max; kt++) {
      if (kt * 32 < pos0) {
        const size_t tb = kv_row(ka, seq0, M_NKV, kvh, kt * 32, M_HD);
        const half* Kp = Kc + tb; const half* Vp = Vc + tb;
#pragma unroll
        for (int p = 0; p < 4; p++) {
          const int idx = tid + p * 128, key = idx >> 4, c = idx & 15, kk = kt * 32 + key;
          uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
          if (kk < pos0) { kv = *((const uint4*)(Kp + (size_t)key * M_HD) + c); vv = *((const uint4*)(Vp + (size_t)key * M_HD) + c); }
          *(uint4*)&Ks[key][c * 8] = kv; *(uint4*)&Vs[key][c * 8] = vv;
        }
      }
      __syncthreads();
      if (w_act && kt >= kt_beg[w] && kt < kt_end[w]) {
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          const int lr = lane & 15, key = nt * 8 + (lr & 7), kk = kt * 32 + key;
          const int anc = (kk >= pos0 && kk < w_khi) ? (int)tc->anc[rw_me][kk - pos0] : 16;
          const half* krow = (kk < pos0) ? &Ks[key][0] : &Kbs[anc][0];
#pragma unroll
          for (int st = 0; st < 8; st++) {
            uint32_t b0, b1;
            ldsm_x2(b0, b1, krow + st * 16 + (lr >> 3) * 8);
            mma_f16(sc[nt], qf[st][0], qf[st][1], qf[st][2], qf[st][3], b0, b1);
          }
        }
        float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          const int kk = kt * 32 + nt * 8 + t4 * 2;
          if (kk < w_klo || kk >= w_khi) { sc[nt][0] = -INFINITY; sc[nt][2] = -INFINITY; }
          if (kk + 1 < w_klo || kk + 1 >= w_khi) { sc[nt][1] = -INFINITY; sc[nt][3] = -INFINITY; }
          mxA = fmaxf(mxA, fmaxf(sc[nt][0], sc[nt][1])); mxB = fmaxf(mxB, fmaxf(sc[nt][2], sc[nt][3]));
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
        const float nmA = fmaxf(mA_, mxA), nmB = fmaxf(mB_, mxB);
        const float scA = (mA_ == -INFINITY) ? 0.f : __expf(mA_ - nmA), scB = (mB_ == -INFINITY) ? 0.f : __expf(mB_ - nmB);
        float sA = 0.f, sB = 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          sc[nt][0] = (sc[nt][0] == -INFINITY) ? 0.f : __expf(sc[nt][0] - nmA);
          sc[nt][1] = (sc[nt][1] == -INFINITY) ? 0.f : __expf(sc[nt][1] - nmA);
          sc[nt][2] = (sc[nt][2] == -INFINITY) ? 0.f : __expf(sc[nt][2] - nmB);
          sc[nt][3] = (sc[nt][3] == -INFINITY) ? 0.f : __expf(sc[nt][3] - nmB);
          sA += sc[nt][0] + sc[nt][1]; sB += sc[nt][2] + sc[nt][3];
        }
        sA += __shfl_xor_sync(0xffffffffu, sA, 1); sA += __shfl_xor_sync(0xffffffffu, sA, 2);
        sB += __shfl_xor_sync(0xffffffffu, sB, 1); sB += __shfl_xor_sync(0xffffffffu, sB, 2);
        lA = lA * scA + sA; lB = lB * scB + sB; mA_ = nmA; mB_ = nmB;
#pragma unroll
        for (int i = 0; i < 16; i++) { o[i][0] *= scA; o[i][1] *= scA; o[i][2] *= scB; o[i][3] *= scB; }
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const uint32_t a0 = pack_h2(sc[2 * j][0], sc[2 * j][1]), a1 = pack_h2(sc[2 * j][2], sc[2 * j][3]);
          const uint32_t a2 = pack_h2(sc[2 * j + 1][0], sc[2 * j + 1][1]), a3 = pack_h2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
          const int lr = lane & 15, key = j * 16 + (lr & 7) + (lr >> 3) * 8, kk = kt * 32 + key;
          const int anc = (kk >= pos0 && kk < w_khi) ? (int)tc->anc[rw_me][kk - pos0] : 16;
          const half* vrow = (kk < pos0) ? &Vs[key][0] : &Vbs[anc][0];
#pragma unroll
          for (int nd = 0; nd < 16; nd++) {
            uint32_t b0, b1;
            ldsm_x2_t(b0, b1, vrow + nd * 8);
            mma_f16(o[nd], a0, a1, a2, a3, b0, b1);
          }
        }
      }
      __syncthreads();
    }
  }

  if (w_act) {
    const int hA = g, hB = g + 8;
    const size_t idxA = ((size_t)rw_me * M_NH + kvh * M_HPK + hA) * M_SPL + s;
    const size_t idxB = ((size_t)rw_me * M_NH + kvh * M_HPK + hB) * M_SPL + s;
#pragma unroll
    for (int nd = 0; nd < 16; nd++) {
      const int d = nd * 8 + t4 * 2;
      *(float2*)(part + idxA * M_HD + d) = make_float2(o[nd][0], o[nd][1]);
      *(float2*)(part + idxB * M_HD + d) = make_float2(o[nd][2], o[nd][3]);
    }
    if (t4 == 0) {
      ml[idxA * 2] = mA_; ml[idxA * 2 + 1] = lA;
      ml[idxB * 2] = mB_; ml[idxB * 2 + 1] = lB;
    }
  }
}

template <class C = Ctl>
__global__ void __launch_bounds__(128) muse_attn_combine(
    const float* part, const float* ml, const float* gate, int8_t* aB, float2* asc, const C* ctl, int slide) {
  pdl_trigger(); pdl_wait();
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int pos = row_pos(ctl, r);
  int t_first, tps, ntiles, nact, k_lo, k_hi;
  muse_split_bounds(pos, slide, t_first, tps, ntiles, nact, k_lo, k_hi);
  const size_t base = ((size_t)r * M_NH + head) * M_SPL;
  float M = -INFINITY;
  for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nact; s++) {
    const float wgt = __expf(ml[(base + s) * 2] - M);
    L += ml[(base + s) * 2 + 1] * wgt;
    O += part[(base + s) * M_HD + d] * wgt;
  }
  const float gt = gate[((size_t)r * M_NH + head) * M_HD + d];
  quant_store((O / L) * (1.f / (1.f + __expf(-gt))), r, head * 4 + (d >> 5), M_QD / 32, aB, asc, d & 31);
}

// Merge splits + sigmoid(gate) -> half for large-batch prefill cuBLAS GEMM. grid (M_NH, R), block 128.
__global__ void __launch_bounds__(128) muse_attn_combine_h(
    const float* part, const float* ml, const float* gate, half* ah, const Ctl* ctl, int slide) {
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int pos = row_pos(ctl, r);
  int t_first, tps, ntiles, nact, k_lo, k_hi;
  muse_split_bounds(pos, slide, t_first, tps, ntiles, nact, k_lo, k_hi);
  const size_t base = ((size_t)r * M_NH + head) * M_SPL;
  float M = -INFINITY;
  for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nact; s++) {
    const float wgt = __expf(ml[(base + s) * 2] - M);
    L += ml[(base + s) * 2 + 1] * wgt;
    O += part[(base + s) * M_HD + d] * wgt;
  }
  const float gt = gate[((size_t)r * M_NH + head) * M_HD + d];
  ah[(size_t)r * M_QD + head * M_HD + d] = __float2half((O / L) * (1.f / (1.f + __expf(-gt))));
}

// Tensor-Core causal + sliding-window flash attention for prefill (HD=128, GQA 16:1, sigmoid gate).
// grid (ceil(R/16), M_NKV), block 512 (16 warps = 16 rows x 16 heads), dynamic smem 2 * 32 * 136 * 2 bytes.
template <bool Q8 = false>
__global__ void __launch_bounds__(512, 2) muse_attn_flash(
    const float* q, const void* Kc, const void* Vc, const float* Ksc, const float* Vsc,
    const float* gate, half* ah, int seq, int pos0, int R, KvAddr ka, int slide) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  half (*Ks)[136] = (half(*)[136])smem_raw;
  half (*Vs)[136] = (half(*)[136])(smem_raw + 32 * 136 * 2);
  const int rt = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int row0 = rt * 16, mA = w * 16 + g, mB = mA + 8;
  const int rowA = row0 + mA / M_HPK, rowB = row0 + mB / M_HPK, hA = mA % M_HPK, hB = mB % M_HPK;
  const bool vA = rowA < R, vB = rowB < R;
  const int posA = pos0 + rowA, posB = pos0 + rowB;
  const int loA = slide ? max(0, posA - (M_WIN - 1)) : 0, loB = slide ? max(0, posB - (M_WIN - 1)) : 0;
  uint32_t qf[8][4];
  constexpr float sm = 0.08838834764831845f;
#pragma unroll
  for (int st = 0; st < 8; st++) {
    const int d = st * 16 + t4 * 2;
    const float* qa = q + ((size_t)rowA * M_NH + kvh * M_HPK + hA) * M_HD + d;
    const float* qb = q + ((size_t)rowB * M_NH + kvh * M_HPK + hB) * M_HD + d;
    float2 a0 = vA ? *(const float2*)qa : make_float2(0.f, 0.f), a2 = vA ? *(const float2*)(qa + 8) : make_float2(0.f, 0.f);
    float2 b0 = vB ? *(const float2*)qb : make_float2(0.f, 0.f), b2 = vB ? *(const float2*)(qb + 8) : make_float2(0.f, 0.f);
    qf[st][0] = pack_h2(a0.x * sm, a0.y * sm); qf[st][1] = pack_h2(b0.x * sm, b0.y * sm);
    qf[st][2] = pack_h2(a2.x * sm, a2.y * sm); qf[st][3] = pack_h2(b2.x * sm, b2.y * sm);
  }
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
  float mA_ = -INFINITY, mB_ = -INFINITY, lA = 0.f, lB = 0.f;
  const int lastrow = min(row0 + 15, R - 1), pos_first = pos0 + row0, pos_last = pos0 + lastrow;
  const int k_first = slide ? max(0, pos_first - (M_WIN - 1)) : 0;
  const int kt_beg = k_first >> 5, kt_end = (pos_last + 1 + 31) >> 5;
  for (int kt = kt_beg; kt < kt_end; kt++) {
    const size_t tb = kv_row(ka, seq, M_NKV, kvh, kt * 32, M_HD);
    __syncthreads();
    if constexpr (Q8) {
      const int8_t* Kp = (const int8_t*)Kc + tb; const int8_t* Vp = (const int8_t*)Vc + tb;
      const float* Ksp = Ksc + tb / M_HD; const float* Vsp = Vsc + tb / M_HD;
      if (tid < 32 * 8) {
        const int key = tid >> 3, c = tid & 7, kk = kt * 32 + key;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = kv; float ks = 0.f, vs = 0.f;
        if (kk <= pos_last) { kv = *((const uint4*)(Kp + (size_t)key * M_HD) + c); vv = *((const uint4*)(Vp + (size_t)key * M_HD) + c); ks = Ksp[key]; vs = Vsp[key]; }
        deq16(kv, ks, &Ks[key][c * 16]); deq16(vv, vs, &Vs[key][c * 16]);
      }
    } else {
      const half* Kp = (const half*)Kc + tb; const half* Vp = (const half*)Vc + tb;
      const int key = tid >> 4, c = tid & 15, kk = kt * 32 + key;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (kk <= pos_last) { kv = *((const uint4*)(Kp + (size_t)key * M_HD) + c); vv = *((const uint4*)(Vp + (size_t)key * M_HD) + c); }
      *(uint4*)&Ks[key][c * 8] = kv; *(uint4*)&Vs[key][c * 8] = vv;
    }
    __syncthreads();
    float sc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int st = 0; st < 8; st++) {
        uint32_t b0, b1; const int lr = lane & 15;
        ldsm_x2(b0, b1, &Ks[nt * 8 + (lr & 7)][st * 16 + (lr >> 3) * 8]);
        mma_f16(sc[nt], qf[st][0], qf[st][1], qf[st][2], qf[st][3], b0, b1);
      }
    float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int kk = kt * 32 + nt * 8 + t4 * 2;
      if (kk < loA || kk > posA) sc[nt][0] = -INFINITY;
      if (kk + 1 < loA || kk + 1 > posA) sc[nt][1] = -INFINITY;
      if (kk < loB || kk > posB) sc[nt][2] = -INFINITY;
      if (kk + 1 < loB || kk + 1 > posB) sc[nt][3] = -INFINITY;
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
    for (int i = 0; i < 16; i++) { o[i][0] *= scA; o[i][1] *= scA; o[i][2] *= scB; o[i][3] *= scB; }
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const uint32_t a0 = pack_h2(sc[2 * j][0], sc[2 * j][1]), a1 = pack_h2(sc[2 * j][2], sc[2 * j][3]);
      const uint32_t a2 = pack_h2(sc[2 * j + 1][0], sc[2 * j + 1][1]), a3 = pack_h2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
#pragma unroll
      for (int nd = 0; nd < 16; nd++) {
        uint32_t b0, b1; const int lr = lane & 15;
        ldsm_x2_t(b0, b1, &Vs[j * 16 + (lr & 7) + (lr >> 3) * 8][nd * 8]);
        mma_f16(o[nd], a0, a1, a2, a3, b0, b1);
      }
    }
  }
  const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
#pragma unroll
  for (int nd = 0; nd < 16; nd++) {
    const int d = nd * 8 + t4 * 2;
    if (vA) {
      const float* ga = gate + ((size_t)rowA * M_NH + kvh * M_HPK + hA) * M_HD + d;
      *(__half2*)(ah + (size_t)rowA * M_QD + (kvh * M_HPK + hA) * M_HD + d) =
          __floats2half2_rn(o[nd][0] * iA / (1.f + __expf(-ga[0])), o[nd][1] * iA / (1.f + __expf(-ga[1])));
    }
    if (vB) {
      const float* gb = gate + ((size_t)rowB * M_NH + kvh * M_HPK + hB) * M_HD + d;
      *(__half2*)(ah + (size_t)rowB * M_QD + (kvh * M_HPK + hB) * M_HD + d) =
          __floats2half2_rn(o[nd][2] * iB / (1.f + __expf(-gb[0])), o[nd][3] * iB / (1.f + __expf(-gb[1])));
    }
  }
}
