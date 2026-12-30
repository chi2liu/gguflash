#pragma once

struct RopeAux { int delta; int use_ovr; const int* ovr; };

__global__ void dense_f32(const float* W, const float* h, float* out, int N, int K, int ldo) {
  pdl_trigger(); pdl_wait(); pdl_trigger();
  const int r = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, n = blockIdx.x * 8 + w;
  if (n >= N) return;
  const float* wr = W + (size_t)n * K; const float* hr = h + (size_t)r * K;
  float s = 0.f;
  for (int k = lane * 4; k < K; k += 128) {
    const float4 a = *(const float4*)(wr + k), b = *(const float4*)(hr + k);
    s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  s = warp_sum(s);
  if (lane == 0) out[(size_t)r * ldo + n] = s;
}

__device__ __forceinline__ bool ink_row_valid(const Ctl* c, int r) { return r < c->nrows; }
__device__ __forceinline__ bool ink_row_valid(const LCtl* c, int r) { return r < c->total; }

// Q8_0 token embedding + RMSNorm(tok_norm, eps); if rowmap && rowmap[r] >= 0, copies raw image embedding WITHOUT tok_norm (inkling2.cpp:282).
__global__ void __launch_bounds__(256) ink_embed_norm(
    const uint8_t* __restrict__ emb, const float* __restrict__ tok_norm,
    const Ctl* __restrict__ ctl, float* __restrict__ x, float eps,
    const float* __restrict__ img_emb = nullptr, const int* __restrict__ rowmap = nullptr) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (rowmap && img_emb && r < ctl->nrows) {
    const int ir = rowmap[r];
    if (ir >= 0) {
#pragma unroll
      for (int u = 0; u < 9; u++) {
        const int i = u * 256 + tid;
        x[(size_t)r * I_H + i] = img_emb[(size_t)ir * I_H + i];
      }
      return;
    }
  }
  const int tok = ctl->tok[r];
  const uint8_t* row = emb + (size_t)tok * (I_H / 32) * 34;
  float v[9], ss = 0.f;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    const uint8_t* b = row + (i >> 5) * 34;
    v[u] = __half2float(*(const half*)b) * (float)(int8_t)b[2 + (i & 31)];
    ss += v[u] * v[u];
  }
  ss = warp_sum(ss);
  __shared__ float red[8];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) * (1.f / (float)I_H) + eps);
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    x[(size_t)r * I_H + i] = v[u] * rs * tok_norm[i];
  }
}

// Unweighted RMSNorm (1e-6f) from src [R, I_H] into dst [R, I_H], with optional fused reload (reload_dst = reload_src).
__global__ void __launch_bounds__(256) ink_rms_noweight(
    const float* __restrict__ src, float* __restrict__ dst, float eps,
    const float* __restrict__ reload_src = nullptr, float* __restrict__ reload_dst = nullptr) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float v[9], ss = 0.f;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const float x = src[(size_t)r * I_H + u * 256 + tid];
    v[u] = x; ss += x * x;
  }
  ss = warp_sum(ss);
  __shared__ float red[8];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) * (1.f / (float)I_H) + eps);
#pragma unroll
  for (int u = 0; u < 9; u++) dst[(size_t)r * I_H + u * 256 + tid] = v[u] * rs;
  if (reload_src && reload_dst) {
#pragma unroll
    for (int u = 0; u < 9; u++) {
      const size_t idx = (size_t)r * I_H + u * 256 + tid;
      reload_dst[idx] = reload_src[idx];
    }
  }
}

// Fused 3-stream weighted RMSNorm + int8 B-fragment quantization for Q/K/V inputs.
// grid = dim3(R, 3), block = 576 (18 warps * 4 groups of 32 = 2304).
__global__ void __launch_bounds__(576) ink_rms_quant3(
    const float* __restrict__ x0, const float* __restrict__ x1, const float* __restrict__ x2,
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,
    int8_t* __restrict__ xB0, float2* __restrict__ xsc0, float* __restrict__ hn0,
    int8_t* __restrict__ xB1, float2* __restrict__ xsc1, float* __restrict__ hn1,
    int8_t* __restrict__ xB2, float2* __restrict__ xsc2, float* __restrict__ hn2,
    float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, s = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* xr = (s == 0 ? x0 : (s == 1 ? x1 : x2)) + (size_t)r * I_H;
  const float* w  = (s == 0 ? w0 : (s == 1 ? w1 : w2));
  int8_t* xB      = (s == 0 ? xB0 : (s == 1 ? xB1 : xB2));
  float2* xsc     = (s == 0 ? xsc0 : (s == 1 ? xsc1 : xsc2));
  float*  hn      = (s == 0 ? hn0 : (s == 1 ? hn1 : hn2));
  float v[4], ss = 0.f;
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const int idx = (warp * 4 + u) * 32 + lane;
    v[u] = xr[idx]; ss += v[u] * v[u];
  }
  ss = warp_sum(ss);
  __shared__ float red[18];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 18; i++) tot += red[i];
  const float rs = rsqrtf(tot * (1.f / (float)I_H) + eps);
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const int gi = warp * 4 + u, idx = gi * 32 + lane;
    const float y = v[u] * rs * w[idx];
    if (hn) hn[(size_t)r * I_H + idx] = y;
    quant_store(y, r, gi, I_H / 32, xB, xsc, lane);
  }
}

// Weighted RMSNorm [R, I_H] -> optional fp32 hn [R, I_H] + optional int8 B-fragment (xB, xsc).
// 18 warps (576 threads) * 4 groups/warp = 72 groups of 32 = 2304.
__global__ void __launch_bounds__(576) ink_rms_quant(
    const float* __restrict__ x, const float* __restrict__ w,
    int8_t* __restrict__ xB, float2* __restrict__ xsc,
    float* __restrict__ hn, float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* xr = x + (size_t)r * I_H;
  float v[4], ss = 0.f;
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const int idx = (warp * 4 + u) * 32 + lane;
    v[u] = xr[idx]; ss += v[u] * v[u];
  }
  ss = warp_sum(ss);
  __shared__ float red[18];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 18; i++) tot += red[i];
  const float rs = rsqrtf(tot * (1.f / (float)I_H) + eps);
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const int gi = warp * 4 + u, idx = gi * 32 + lane;
    const float y = v[u] * rs * w[idx];
    if (hn) hn[(size_t)r * I_H + idx] = y;
    if (xB) quant_store(y, r, gi, I_H / 32, xB, xsc, lane);
  }
}

// Fused ink_mix + ink_rms_quant / ink_rms_quant3 for all !has_ctrl layers + final output norm.
// Eliminates mix_buf HBM round-trip and 48 kernel launches/cycle.
// grid = dim3(R, nq), block = 576 (18 warps * 4 groups of 32 = 2304). Row-invariant across R=1..64.
__global__ void __launch_bounds__(576) ink_mix_rms_quant(
    const float* __restrict__ blk_norm, int s0, int s1, int s2, int s3, int nb,
    const float* __restrict__ cur, const float* __restrict__ query,
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,
    int8_t* __restrict__ xB0, float2* __restrict__ xsc0, float* __restrict__ hn0,
    int8_t* __restrict__ xB1, float2* __restrict__ xsc1, float* __restrict__ hn1,
    int8_t* __restrict__ xB2, float2* __restrict__ xsc2, float* __restrict__ hn2,
    float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, q = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int slots[4] = {s0, s1, s2, s3};
  __shared__ float red[5][18];
  __shared__ float sw[5];

  float cv[4], qv[4], css = 0.f;
  const float* qp = query + (size_t)q * I_H;
  const float* cp = cur + (size_t)r * I_H;
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const int idx = (warp * 4 + u) * 32 + lane;
    const float v = cp[idx];
    cv[u] = v; css += v * v;
    qv[u] = qp[idx];
  }
  css = warp_sum(css);
  if (lane == 0) red[0][warp] = css;
  __syncthreads();
  float ctot = 0.f;
#pragma unroll
  for (int i = 0; i < 18; i++) ctot += red[0][i];
  const float crs = rsqrtf(ctot * (1.f / (float)I_H) + eps);
  float dpc = 0.f;
#pragma unroll
  for (int u = 0; u < 4; u++) { cv[u] *= crs; dpc += cv[u] * qv[u]; }
  dpc = warp_sum(dpc);
  __syncthreads();
  if (lane == 0) red[nb][warp] = dpc;
  for (int m = 0; m < nb; m++) {
    const float* bp = blk_norm + ((size_t)slots[nb - 1 - m] * MAXR + r) * I_H;
    float dp = 0.f;
#pragma unroll
    for (int u = 0; u < 4; u++) dp += bp[(warp * 4 + u) * 32 + lane] * qv[u];
    dp = warp_sum(dp);
    if (lane == 0) red[m][warp] = dp;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float mx = -1e30f;
    for (int m = 0; m <= nb; m++) {
      float tot = 0.f;
#pragma unroll
      for (int i = 0; i < 18; i++) tot += red[m][i];
      const float s = tot * (1.f / 48.f);
      sw[m] = s;
      mx = fmaxf(mx, s);
    }
    float se = 0.f;
    for (int m = 0; m <= nb; m++) { sw[m] = __expf(sw[m] - mx); se += sw[m]; }
    const float inv = 1.f / se;
    for (int m = 0; m <= nb; m++) sw[m] *= inv;
  }
  __syncthreads();

  float acc[4];
  const float wc = sw[nb];
#pragma unroll
  for (int u = 0; u < 4; u++) acc[u] = wc * cv[u];
  for (int m = 0; m < nb; m++) {
    const float wm = sw[m];
    const float* bp = blk_norm + ((size_t)slots[nb - 1 - m] * MAXR + r) * I_H;
#pragma unroll
    for (int u = 0; u < 4; u++) acc[u] += wm * bp[(warp * 4 + u) * 32 + lane];
  }
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 4; u++) ss += acc[u] * acc[u];
  ss = warp_sum(ss);
  if (lane == 0) red[0][warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 18; i++) tot += red[0][i];
  const float rs = rsqrtf(tot * (1.f / (float)I_H) + eps);
  const float* w  = (q == 0 ? w0 : (q == 1 ? w1 : w2));
  int8_t* xB      = (q == 0 ? xB0 : (q == 1 ? xB1 : xB2));
  float2* xsc     = (q == 0 ? xsc0 : (q == 1 ? xsc1 : xsc2));
  float*  hn      = (q == 0 ? hn0 : (q == 1 ? hn1 : hn2));
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const int gi = warp * 4 + u, idx = gi * 32 + lane;
    const float y = acc[u] * rs * w[idx];
    if (hn) hn[(size_t)r * I_H + idx] = y;
    if (xB) quant_store(y, r, gi, I_H / 32, xB, xsc, lane);
  }
}

// Depth-attention residual mix (inkling2.cpp:191-206):
// Candidates in exact GGML order: [norm(b_{nb-1}), ..., norm(b_0), norm(cur)], query: [nq, I_H], out: [nq, R, I_H].
// grid = dim3(R, nq), block = 256.
__global__ void __launch_bounds__(256) ink_mix(
    const float* __restrict__ blk_norm, int s0, int s1, int s2, int s3, int nb,
    const float* __restrict__ cur, const float* __restrict__ query,
    float* __restrict__ out, int R, float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, q = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int slots[4] = {s0, s1, s2, s3};
  __shared__ float red[8];
  __shared__ float sw[5];

  float cv[9], css = 0.f;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const float v = cur[(size_t)r * I_H + u * 256 + tid];
    cv[u] = v; css += v * v;
  }
  css = warp_sum(css);
  if (lane == 0) red[warp] = css;
  __syncthreads();
  const float crs = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) * (1.f / (float)I_H) + eps);
#pragma unroll
  for (int u = 0; u < 9; u++) cv[u] *= crs;
  __syncthreads();

  const float* qp = query + (size_t)q * I_H;
  float qv[9];
#pragma unroll
  for (int u = 0; u < 9; u++) qv[u] = qp[u * 256 + tid];

  // Compute dot(cand[m], q) / sqrt(2304) for m = 0..nb
  for (int m = 0; m <= nb; m++) {
    float dp = 0.f;
    if (m < nb) {
      const float* bp = blk_norm + ((size_t)slots[nb - 1 - m] * MAXR + r) * I_H;
#pragma unroll
      for (int u = 0; u < 9; u++) dp += bp[u * 256 + tid] * qv[u];
    } else {
#pragma unroll
      for (int u = 0; u < 9; u++) dp += cv[u] * qv[u];
    }
    dp = warp_sum(dp);
    if (lane == 0) red[warp] = dp;
    __syncthreads();
    if (tid == 0) {
      const float s = (red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) * (1.f / 48.f);
      sw[m] = s;
    }
    __syncthreads();
  }

  if (tid == 0) {
    float mx = sw[0];
    for (int m = 1; m <= nb; m++) mx = fmaxf(mx, sw[m]);
    float se = 0.f;
    for (int m = 0; m <= nb; m++) { sw[m] = __expf(sw[m] - mx); se += sw[m]; }
    const float inv = 1.f / se;
    for (int m = 0; m <= nb; m++) sw[m] *= inv;
  }
  __syncthreads();

  float acc[9];
  const float wc = sw[nb];
#pragma unroll
  for (int u = 0; u < 9; u++) acc[u] = wc * cv[u];
  for (int m = 0; m < nb; m++) {
    const float wm = sw[m];
    const float* bp = blk_norm + ((size_t)slots[nb - 1 - m] * MAXR + r) * I_H;
#pragma unroll
    for (int u = 0; u < 9; u++) acc[u] += wm * bp[u * 256 + tid];
  }
  float* dst = out + ((size_t)q * R + r) * I_H;
#pragma unroll
  for (int u = 0; u < 9; u++) dst[u * 256 + tid] = acc[u];
}

// Fused cross-pass message mix + gated loop controller (inkling2.cpp:259-273 & inkling2-loop.cpp:101-113):
// Computes msg = mix(bank={slot_b2_prev}, bank_out={SLOT_BANK_OUT}, msg_query[ctrl]),
// then gate = ctrl_down[ctrl] * [rms_norm(cur); rms_norm(msg)],
// gain = tanh(ctrl_gain_T[ctrl] * gate), forget = tanh(ctrl_forget_T[ctrl] * gate),
// out = (cur - forget * cur) + gain * msg.
// Note: ctrl_gain_T and ctrl_forget_T are transposed at load time to [I_CTRL, I_H] for 100% coalesced reads!
// grid = dim3(R, nctrl), block = 256.
struct LoopCtrlPtrs {
  const float* msg_query;
  const float* down[4];
  const float* gain_T[4];
  const float* forget_T[4];
};
__global__ void __launch_bounds__(256) ink_msg_control(
    const float* __restrict__ blk_norm, int slot_b2_prev,
    const float* __restrict__ cur_in, size_t in_stride,
    LoopCtrlPtrs lc, int ctrl_base,
    float* __restrict__ out, int R, float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, ci = blockIdx.y, ctrl = ctrl_base + ci;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  __shared__ float s_cat[I_CTRL_IN];
  __shared__ float s_g64[I_CTRL];
  __shared__ float red0[8], red1[8];
  __shared__ float w01[2];

  const float* b0p = blk_norm + ((size_t)slot_b2_prev * MAXR + r) * I_H;
  const float* b1p = blk_norm + ((size_t)SLOT_BANK_OUT * MAXR + r) * I_H;
  const float* mqp = lc.msg_query + (size_t)ctrl * I_H;

  float b0[9], b1[9], d0 = 0.f, d1 = 0.f;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    const float q = mqp[i];
    b0[u] = b0p[i]; b1[u] = b1p[i];
    d0 += b0[u] * q; d1 += b1[u] * q;
  }
  d0 = warp_sum(d0); d1 = warp_sum(d1);
  if (lane == 0) { red0[warp] = d0; red1[warp] = d1; }
  __syncthreads();
  if (tid == 0) {
    const float s0 = (red0[0] + red0[1] + red0[2] + red0[3] + red0[4] + red0[5] + red0[6] + red0[7]) * (1.f / 48.f);
    const float s1 = (red1[0] + red1[1] + red1[2] + red1[3] + red1[4] + red1[5] + red1[6] + red1[7]) * (1.f / 48.f);
    const float mx = fmaxf(s0, s1);
    const float e0 = __expf(s0 - mx), e1 = __expf(s1 - mx), inv = 1.f / (e0 + e1);
    w01[0] = e0 * inv; w01[1] = e1 * inv;
  }
  __syncthreads();

  const float w0 = w01[0], w1 = w01[1];
  const float* cp = cur_in + (size_t)ci * in_stride + (size_t)r * I_H;
  float cv[9], mv[9], css = 0.f, mss = 0.f;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    const float c = cp[i];
    const float m = w0 * b0[u] + w1 * b1[u];
    cv[u] = c; mv[u] = m;
    css += c * c; mss += m * m;
  }
  css = warp_sum(css); mss = warp_sum(mss);
  if (lane == 0) { red0[warp] = css; red1[warp] = mss; }
  __syncthreads();
  const float crs = rsqrtf((red0[0] + red0[1] + red0[2] + red0[3] + red0[4] + red0[5] + red0[6] + red0[7]) * (1.f / (float)I_H) + eps);
  const float mrs = rsqrtf((red1[0] + red1[1] + red1[2] + red1[3] + red1[4] + red1[5] + red1[6] + red1[7]) * (1.f / (float)I_H) + eps);
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    s_cat[i]       = cv[u] * crs;
    s_cat[I_H + i] = mv[u] * mrs;
  }
  __syncthreads();

  // gate [64] = ctrl_down [64, 4608] * s_cat [4608]; each of the 8 warps computes 8 rows
  const float4* cat4 = (const float4*)s_cat;
  const float* down_w = lc.down[ctrl];
  float gacc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k4 = lane; k4 < I_CTRL_IN / 4; k4 += 32) {
    const float4 xv = cat4[k4];
#pragma unroll
    for (int m = 0; m < 8; m++) {
      const float4 wv = *((const float4*)(down_w + (size_t)(warp * 8 + m) * I_CTRL_IN) + k4);
      gacc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
  }
#pragma unroll
  for (int m = 0; m < 8; m++) {
    const float s = warp_sum(gacc[m]);
    if (lane == 0) s_g64[warp * 8 + m] = s;
  }
  __syncthreads();

  const float* gain_T = lc.gain_T[ctrl];
  const float* fgt_T  = lc.forget_T[ctrl];
  float ga[9], fa[9];
#pragma unroll
  for (int u = 0; u < 9; u++) { ga[u] = 0.f; fa[u] = 0.f; }
  for (int k = 0; k < I_CTRL; k++) {
    const float gk = s_g64[k];
    const float* gp = gain_T + (size_t)k * I_H;
    const float* fp = fgt_T  + (size_t)k * I_H;
#pragma unroll
    for (int u = 0; u < 9; u++) {
      const int i = u * 256 + tid;
      ga[u] += gp[i] * gk;
      fa[u] += fp[i] * gk;
    }
  }
  float* dst = out + ((size_t)ci * R + r) * I_H;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const float gain = tanhf(ga[u]);
    const float fgt  = tanhf(fa[u]);
    dst[u * 256 + tid] = (cv[u] - fgt * cv[u]) + gain * mv[u];
  }
}

// Multi-SM 3-stage loop controller saturating all 132 H100 SMs even at R = 1:
// 1) ink_ctrl_prep (grid = dim3(R, nctrl), block = 256): computes msg mix & writes [norm_cur(2304), norm_msg(2304), raw_msg(2304)] into L2-resident ctrl_cat.
// 2) ink_ctrl_down (grid = dim3(64, nctrl, R), block = 128): 4 warps/row across 64..192 CTAs compute gate[64] = ctrl_down[64, 4608] * [norm_cur; norm_msg].
// 3) ink_ctrl_apply (grid = dim3(72, nctrl, R), block = 32): 1 warp/CTA across 72..216 CTAs computes gain/forget & writes gated output with zero shared memory / zero syncthreads.

// Fused ink_mix + ink_ctrl_prep: computes depth-attention mix, writes mix_buf (needed by ink_ctrl_apply),
// and immediately prepares ctrl_cat ([norm_cur, norm_msg, raw_msg]) from registers with ZERO reload of mix_buf!
// grid = dim3(R, nctrl), block = 256. nq is either 1 (shared mix_buf across ci=0..nctrl-1) or nctrl.
__global__ void __launch_bounds__(256) ink_mix_ctrl_prep(
    const float* __restrict__ blk_norm, int s0, int s1, int s2, int s3, int nb,
    const float* __restrict__ cur, const float* __restrict__ query, int nq,
    float* __restrict__ mix_buf,
    int slot_b2_prev, const float* __restrict__ msg_query, int ctrl_base,
    float* __restrict__ ctrl_cat, int R, float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, ci = blockIdx.y, q = (nq == 1) ? 0 : ci, ctrl = ctrl_base + ci;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int slots[4] = {s0, s1, s2, s3};
  __shared__ float red0[8], red1[8], redm[5][8], sw[5], w01[2];

  float cv[9], qv[9], css = 0.f;
  const float* qp = query + (size_t)q * I_H;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const float v = cur[(size_t)r * I_H + u * 256 + tid];
    cv[u] = v; css += v * v;
    qv[u] = qp[u * 256 + tid];
  }
  css = warp_sum(css);
  if (lane == 0) red0[warp] = css;
  __syncthreads();
  const float crs0 = rsqrtf((red0[0] + red0[1] + red0[2] + red0[3] + red0[4] + red0[5] + red0[6] + red0[7]) * (1.f / (float)I_H) + eps);
  float dpc = 0.f;
#pragma unroll
  for (int u = 0; u < 9; u++) { cv[u] *= crs0; dpc += cv[u] * qv[u]; }
  dpc = warp_sum(dpc);
  if (lane == 0) redm[nb][warp] = dpc;
  for (int m = 0; m < nb; m++) {
    const float* bp = blk_norm + ((size_t)slots[nb - 1 - m] * MAXR + r) * I_H;
    float dp = 0.f;
#pragma unroll
    for (int u = 0; u < 9; u++) dp += bp[u * 256 + tid] * qv[u];
    dp = warp_sum(dp);
    if (lane == 0) redm[m][warp] = dp;
  }
  __syncthreads();
  if (tid == 0) {
    float mx = -1e30f;
    for (int m = 0; m <= nb; m++) {
      const float s = (redm[m][0] + redm[m][1] + redm[m][2] + redm[m][3] + redm[m][4] + redm[m][5] + redm[m][6] + redm[m][7]) * (1.f / 48.f);
      sw[m] = s; mx = fmaxf(mx, s);
    }
    float se = 0.f;
    for (int m = 0; m <= nb; m++) { sw[m] = __expf(sw[m] - mx); se += sw[m]; }
    const float inv = 1.f / se;
    for (int m = 0; m <= nb; m++) sw[m] *= inv;
  }
  __syncthreads();

  float acc[9];
  const float wc = sw[nb];
#pragma unroll
  for (int u = 0; u < 9; u++) acc[u] = wc * cv[u];
  for (int m = 0; m < nb; m++) {
    const float wm = sw[m];
    const float* bp = blk_norm + ((size_t)slots[nb - 1 - m] * MAXR + r) * I_H;
#pragma unroll
    for (int u = 0; u < 9; u++) acc[u] += wm * bp[u * 256 + tid];
  }
  if (nq > 1 || ci == 0) {
    float* dst = mix_buf + ((size_t)q * R + r) * I_H;
#pragma unroll
    for (int u = 0; u < 9; u++) dst[u * 256 + tid] = acc[u];
  }

  // Stage 2: ink_ctrl_prep directly from acc[0..8] in registers!
  const float* b0p = blk_norm + ((size_t)slot_b2_prev * MAXR + r) * I_H;
  const float* b1p = blk_norm + ((size_t)SLOT_BANK_OUT * MAXR + r) * I_H;
  const float* mqp = msg_query + (size_t)ctrl * I_H;
  float b0[9], b1[9], d0 = 0.f, d1 = 0.f;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    const float mq = mqp[i];
    b0[u] = b0p[i]; b1[u] = b1p[i];
    d0 += b0[u] * mq; d1 += b1[u] * mq;
  }
  d0 = warp_sum(d0); d1 = warp_sum(d1);
  if (lane == 0) { red0[warp] = d0; red1[warp] = d1; }
  __syncthreads();
  if (tid == 0) {
    const float s0v = (red0[0] + red0[1] + red0[2] + red0[3] + red0[4] + red0[5] + red0[6] + red0[7]) * (1.f / 48.f);
    const float s1v = (red1[0] + red1[1] + red1[2] + red1[3] + red1[4] + red1[5] + red1[6] + red1[7]) * (1.f / 48.f);
    const float mx = fmaxf(s0v, s1v);
    const float e0 = __expf(s0v - mx), e1 = __expf(s1v - mx), inv = 1.f / (e0 + e1);
    w01[0] = e0 * inv; w01[1] = e1 * inv;
  }
  __syncthreads();

  const float w0 = w01[0], w1 = w01[1];
  float mv[9], acss = 0.f, mss = 0.f;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const float mv_u = w0 * b0[u] + w1 * b1[u];
    mv[u] = mv_u;
    acss += acc[u] * acc[u];
    mss += mv_u * mv_u;
  }
  acss = warp_sum(acss); mss = warp_sum(mss);
  if (lane == 0) { red0[warp] = acss; red1[warp] = mss; }
  __syncthreads();
  const float crs = rsqrtf((red0[0] + red0[1] + red0[2] + red0[3] + red0[4] + red0[5] + red0[6] + red0[7]) * (1.f / (float)I_H) + eps);
  const float mrs = rsqrtf((red1[0] + red1[1] + red1[2] + red1[3] + red1[4] + red1[5] + red1[6] + red1[7]) * (1.f / (float)I_H) + eps);

  float* base = ctrl_cat + ((size_t)ci * R + r) * (3 * I_H);
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    base[i]           = acc[u] * crs;
    base[I_H + i]     = mv[u] * mrs;
    base[2 * I_H + i] = mv[u];
  }
}

__global__ void __launch_bounds__(256) ink_ctrl_prep(
    const float* __restrict__ blk_norm, int slot_b2_prev,
    const float* __restrict__ cur_in, size_t in_stride,
    const float* __restrict__ msg_query, int ctrl_base,
    float* __restrict__ ctrl_cat, int R, float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, ci = blockIdx.y, ctrl = ctrl_base + ci;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float red0[8], red1[8];
  __shared__ float w01[2];

  const float* b0p = blk_norm + ((size_t)slot_b2_prev * MAXR + r) * I_H;
  const float* b1p = blk_norm + ((size_t)SLOT_BANK_OUT * MAXR + r) * I_H;
  const float* mqp = msg_query + (size_t)ctrl * I_H;

  float b0[9], b1[9], d0 = 0.f, d1 = 0.f;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    const float q = mqp[i];
    b0[u] = b0p[i]; b1[u] = b1p[i];
    d0 += b0[u] * q; d1 += b1[u] * q;
  }
  d0 = warp_sum(d0); d1 = warp_sum(d1);
  if (lane == 0) { red0[warp] = d0; red1[warp] = d1; }
  __syncthreads();
  if (tid == 0) {
    const float s0 = (red0[0] + red0[1] + red0[2] + red0[3] + red0[4] + red0[5] + red0[6] + red0[7]) * (1.f / 48.f);
    const float s1 = (red1[0] + red1[1] + red1[2] + red1[3] + red1[4] + red1[5] + red1[6] + red1[7]) * (1.f / 48.f);
    const float mx = fmaxf(s0, s1);
    const float e0 = __expf(s0 - mx), e1 = __expf(s1 - mx), inv = 1.f / (e0 + e1);
    w01[0] = e0 * inv; w01[1] = e1 * inv;
  }
  __syncthreads();

  const float w0 = w01[0], w1 = w01[1];
  const float* cp = cur_in + (size_t)ci * in_stride + (size_t)r * I_H;
  float cv[9], mv[9], css = 0.f, mss = 0.f;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    const float c = cp[i];
    const float m = w0 * b0[u] + w1 * b1[u];
    cv[u] = c; mv[u] = m;
    css += c * c; mss += m * m;
  }
  css = warp_sum(css); mss = warp_sum(mss);
  if (lane == 0) { red0[warp] = css; red1[warp] = mss; }
  __syncthreads();
  const float crs = rsqrtf((red0[0] + red0[1] + red0[2] + red0[3] + red0[4] + red0[5] + red0[6] + red0[7]) * (1.f / (float)I_H) + eps);
  const float mrs = rsqrtf((red1[0] + red1[1] + red1[2] + red1[3] + red1[4] + red1[5] + red1[6] + red1[7]) * (1.f / (float)I_H) + eps);

  float* base = ctrl_cat + ((size_t)ci * R + r) * (3 * I_H);
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    base[i]           = cv[u] * crs;
    base[I_H + i]     = mv[u] * mrs;
    base[2 * I_H + i] = mv[u];
  }
}

// Weight-stationary across up to RB=8 rows per CTA (grid = dim3(64, nctrl, (R+7)/8), block = 128):
// Reads ctrl_down weights ONCE for all rows in [r0, r0+8), cutting HBM weight traffic by 8x at R=8!
template <int RB>
__global__ void __launch_bounds__(384) ink_ctrl_down(
    const float* __restrict__ ctrl_cat,
    const float* __restrict__ d0, const float* __restrict__ d1, const float* __restrict__ d2,
    float* __restrict__ ctrl_gate, int R) {
  const int g = blockIdx.x, ci = blockIdx.y, r0 = blockIdx.z * RB;
  const int nr = min(RB, R - r0);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* dp = (ci == 0) ? d0 : ((ci == 1) ? d1 : d2);
  const uint4* dwu = (const uint4*)(dp + (size_t)g * I_CTRL_IN);
  uint4 u0 = ld_cs_u4(dwu + tid), u1 = ld_cs_u4(dwu + 384 + tid), u2 = ld_cs_u4(dwu + 768 + tid);
  const float4 w0 = *(const float4*)&u0, w1 = *(const float4*)&u1, w2 = *(const float4*)&u2;
  pdl_trigger(); pdl_wait();
  float acc[RB];
#pragma unroll
  for (int m = 0; m < RB; m++) acc[m] = 0.f;
#pragma unroll
  for (int m = 0; m < RB; m++) {
    if (m < nr) {
      const float4* xv4 = (const float4*)(ctrl_cat + ((size_t)ci * R + (r0 + m)) * (3 * I_H));
      const float4 x0 = xv4[tid], x1 = xv4[384 + tid], x2 = xv4[768 + tid];
      acc[m] += w0.x * x0.x + w0.y * x0.y + w0.z * x0.z + w0.w * x0.w;
      acc[m] += w1.x * x1.x + w1.y * x1.y + w1.z * x1.z + w1.w * x1.w;
      acc[m] += w2.x * x2.x + w2.y * x2.y + w2.z * x2.z + w2.w * x2.w;
    }
  }
  __shared__ float red[12][RB];
#pragma unroll
  for (int m = 0; m < RB; m++) {
    const float s = warp_sum(acc[m]);
    if (lane == 0) red[warp][m] = s;
  }
  __syncthreads();
  if (tid < nr) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 12; w++) tot += red[w][tid];
    ctrl_gate[((size_t)ci * R + (r0 + tid)) * I_CTRL + g] = tot;
  }
}

// Weight-stationary across up to RB=8 rows per warp (grid = dim3(72, nctrl, (R+7)/8), block = 32):
// Reads ctrl_gain_T and ctrl_forget_T ONCE for all rows in [r0, r0+8), cutting HBM weight traffic by 8x at R=8!
template <int RB>
__global__ void __launch_bounds__(128) ink_ctrl_apply(
    const float* __restrict__ cur_in, size_t in_stride,
    const float* __restrict__ ctrl_cat, const float* __restrict__ ctrl_gate,
    const float* __restrict__ g0, const float* __restrict__ g1, const float* __restrict__ g2,
    const float* __restrict__ f0, const float* __restrict__ f1, const float* __restrict__ f2,
    float* __restrict__ out, int R) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int i = blockIdx.x * 32 + lane;
  const int ci = blockIdx.y, r0 = blockIdx.z * RB;
  const int nr = min(RB, R - r0);
  const int k0 = warp * 16;
  const float* gbase = (ci == 0) ? g0 : ((ci == 1) ? g1 : g2);
  const float* fbase = (ci == 0) ? f0 : ((ci == 1) ? f1 : f2);
  const float* gp = gbase + (size_t)k0 * I_H + i;
  const float* fp = fbase + (size_t)k0 * I_H + i;
  float gw0 = __ldg(gp), fw0 = __ldg(fp);
  float gw1 = __ldg(gp + I_H), fw1 = __ldg(fp + I_H);
  pdl_trigger(); pdl_wait();

  float gv[RB], ga[RB], fa[RB];
#pragma unroll
  for (int m = 0; m < RB; m++) {
    const size_t idx = (size_t)ci * R + (r0 + (m < nr ? m : 0));
    gv[m] = (m < nr && lane < 16) ? ctrl_gate[idx * I_CTRL + k0 + lane] : 0.f;
    const float gk0 = __shfl_sync(0xffffffffu, gv[m], 0);
    const float gk1 = __shfl_sync(0xffffffffu, gv[m], 1);
    ga[m] = gw0 * gk0 + gw1 * gk1;
    fa[m] = fw0 * gk0 + fw1 * gk1;
  }
#pragma unroll 4
  for (int k = 2; k < 16; k++) {
    const float gw = __ldg(gp + (size_t)k * I_H);
    const float fw = __ldg(fp + (size_t)k * I_H);
#pragma unroll
    for (int m = 0; m < RB; m++) {
      const float gk = __shfl_sync(0xffffffffu, gv[m], k);
      ga[m] += gw * gk;
      fa[m] += fw * gk;
    }
  }
  __shared__ float s_g[4][RB][32], s_f[4][RB][32];
#pragma unroll
  for (int m = 0; m < RB; m++) { s_g[warp][m][lane] = ga[m]; s_f[warp][m][lane] = fa[m]; }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int m = 0; m < RB; m++) {
      if (m < nr) {
        const float gt = s_g[0][m][lane] + s_g[1][m][lane] + s_g[2][m][lane] + s_g[3][m][lane];
        const float ft = s_f[0][m][lane] + s_f[1][m][lane] + s_f[2][m][lane] + s_f[3][m][lane];
        const int r = r0 + m;
        const size_t idx = (size_t)ci * R + r;
        const float c = cur_in[(size_t)ci * in_stride + (size_t)r * I_H + i];
        const float msg = ctrl_cat[idx * (3 * I_H) + 2 * I_H + i];
        out[idx * I_H + i] = (c - tanhf(ft) * c) + tanhf(gt) * msg;
      }
    }
  }
}

// Weight-stationary 4-warp/row FP32 GEMV for router [128, 2304] across up to RB=8 rows (grid = dim3(N, (R+7)/8), block = 128)
template <int RB>
__global__ void __launch_bounds__(192) ink_dense_f32_4w(
    const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int R) {
  const int row = blockIdx.x, r0 = blockIdx.y * RB;
  const int nr = min(RB, R - r0);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint4* wru = (const uint4*)(W + (size_t)row * I_H);
  uint4 u0 = ld_cs_u4(wru + tid), u1 = ld_cs_u4(wru + 192 + tid), u2 = ld_cs_u4(wru + 384 + tid);
  const float4 w0 = *(const float4*)&u0, w1 = *(const float4*)&u1, w2 = *(const float4*)&u2;
  pdl_trigger(); pdl_wait();
  float acc[RB];
#pragma unroll
  for (int m = 0; m < RB; m++) acc[m] = 0.f;
#pragma unroll
  for (int m = 0; m < RB; m++) {
    if (m < nr) {
      const float4* xr4 = (const float4*)(x + (size_t)(r0 + m) * I_H);
      const float4 x0 = xr4[tid], x1 = xr4[192 + tid], x2 = xr4[384 + tid];
      acc[m] += w0.x * x0.x + w0.y * x0.y + w0.z * x0.z + w0.w * x0.w;
      acc[m] += w1.x * x1.x + w1.y * x1.y + w1.z * x1.z + w1.w * x1.w;
      acc[m] += w2.x * x2.x + w2.y * x2.y + w2.z * x2.z + w2.w * x2.w;
    }
  }
  __shared__ float red[6][RB];
#pragma unroll
  for (int m = 0; m < RB; m++) {
    const float s = warp_sum(acc[m]);
    if (lane == 0) red[warp][m] = s;
  }
  __syncthreads();
  if (tid < nr) y[(size_t)(r0 + tid) * N + row] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid] + red[4][tid] + red[5][tid];
}

// Weight-stationary fused auxiliary FP32 projections across up to RB=8 rows (grid = dim3(rows, (R+7)/8), block = 128)
template <int RB>
__global__ void __launch_bounds__(192) ink_aux_proj(
    const float* __restrict__ sink_w, const float* __restrict__ k_w, const float* __restrict__ v_w,
    const float* __restrict__ hn_q, const float* __restrict__ hn_k, const float* __restrict__ hn_v,
    float* __restrict__ sinks, float* __restrict__ dyn_k, float* __restrict__ dyn_v, int R) {
  const int row = blockIdx.x, r0 = blockIdx.y * RB;
  const int nr = min(RB, R - r0);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int DYN_N = I_NKV * I_CONV_K;
  const float* W = (row < I_NH) ? (sink_w + (size_t)row * I_H)
                 : (row < I_NH + DYN_N) ? (k_w + (size_t)(row - I_NH) * I_H)
                                        : (v_w + (size_t)(row - I_NH - DYN_N) * I_H);
  const uint4* wru = (const uint4*)W;
  uint4 u0 = ld_cs_u4(wru + tid), u1 = ld_cs_u4(wru + 192 + tid), u2 = ld_cs_u4(wru + 384 + tid);
  const float4 w0 = *(const float4*)&u0, w1 = *(const float4*)&u1, w2 = *(const float4*)&u2;
  pdl_trigger(); pdl_wait();
  const float* X = (row < I_NH) ? hn_q : ((row < I_NH + DYN_N) ? hn_k : hn_v);
  float acc[RB];
#pragma unroll
  for (int m = 0; m < RB; m++) acc[m] = 0.f;
#pragma unroll
  for (int m = 0; m < RB; m++) {
    if (m < nr) {
      const float4* xr4 = (const float4*)(X + (size_t)(r0 + m) * I_H);
      const float4 x0 = xr4[tid], x1 = xr4[192 + tid], x2 = xr4[384 + tid];
      acc[m] += w0.x * x0.x + w0.y * x0.y + w0.z * x0.z + w0.w * x0.w;
      acc[m] += w1.x * x1.x + w1.y * x1.y + w1.z * x1.z + w1.w * x1.w;
      acc[m] += w2.x * x2.x + w2.y * x2.y + w2.z * x2.z + w2.w * x2.w;
    }
  }
  __shared__ float red[6][RB];
#pragma unroll
  for (int m = 0; m < RB; m++) {
    const float s = warp_sum(acc[m]);
    if (lane == 0) red[warp][m] = s;
  }
  __syncthreads();
  if (tid < nr) {
    const float val = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid] + red[4][tid] + red[5][tid];
    const int r = r0 + tid;
    if (row < I_NH) sinks[(size_t)r * I_NH + row] = val;
    else if (row < I_NH + DYN_N) dyn_k[(size_t)r * DYN_N + (row - I_NH)] = val;
    else dyn_v[(size_t)r * DYN_N + (row - I_NH - DYN_N)] = val;
  }
}

// 4-tap causal short convolution on K (1024 ch, off 0) and V (1024 ch, off 1024) simultaneously.
// grid = 8 (blocks 0..3 -> K, blocks 4..7 -> V), block = 256 (each block covers 2 KV heads = 256 channels).
template <class C>
__global__ void __launch_bounds__(256) ink_conv_kv(
    float* __restrict__ k_io, float* __restrict__ v_io,
    const float* __restrict__ kw, const float* __restrict__ vw,
    const float* __restrict__ dyn_k, const float* __restrict__ dyn_v,
    float* __restrict__ convh, float* __restrict__ conv_raw,
    int il, bool commit, const C* __restrict__ ctl) {
  pdl_trigger(); pdl_wait();
  const int bid = blockIdx.x, tid = threadIdx.x;
  const bool is_v = (bid >= 4);
  const int ch_local = (bid & 3) * 256 + tid;   // 0..1023
  const int hkv = ch_local >> 7;                // 0..7
  const int ch_full = (is_v ? I_CV_OFF : I_CK_OFF) + ch_local;
  float* io = is_v ? v_io : k_io;
  const float* w4 = (is_v ? vw : kw) + ch_local * 4;
  const float w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];
  const float* dyn = is_v ? dyn_v : dyn_k;
  const float out_sc = dyn ? (1.f / 3.f) : rsqrtf(5.f);

  auto step_one = [&](int r, float& p0, float& p1, float& p2) {
    const float cur = io[(size_t)r * I_KVD + ch_local];
    if (!commit && conv_raw) conv_raw[((size_t)il * MAXR + r) * I_CONV_CH + ch_full] = cur;
    float s = w0 * p0 + w1 * p1 + w2 * p2 + w3 * cur;
    if (dyn) {
      const float* d = dyn + (r * I_NKV + hkv) * 4;
      s += d[3] * p0 + d[2] * p1 + d[1] * p2 + d[0] * cur;
    }
    io[(size_t)r * I_KVD + ch_local] = (cur + s) * out_sc;
    p0 = p1; p1 = p2; p2 = cur;
  };

  if constexpr (std::is_same_v<C, Ctl>) {
    const int nr = ctl->nrows;
    if (ctl->batched) {
      for (int r = 0; r < nr; r++) {
        float* hp = convh + ((size_t)r * I_VL + il) * (3 * I_CONV_CH) + ch_full;
        float p0 = hp[0], p1 = hp[I_CONV_CH], p2 = hp[2 * I_CONV_CH];
        step_one(r, p0, p1, p2);
        if (commit) { hp[0] = p0; hp[I_CONV_CH] = p1; hp[2 * I_CONV_CH] = p2; }
      }
    } else if (nr > 0) {
      float* hp = convh + ((size_t)ctl->seq0 * I_VL + il) * (3 * I_CONV_CH) + ch_full;
      float p0 = hp[0], p1 = hp[I_CONV_CH], p2 = hp[2 * I_CONV_CH];
      for (int r = 0; r < nr; r++) step_one(r, p0, p1, p2);
      if (commit) { hp[0] = p0; hp[I_CONV_CH] = p1; hp[2 * I_CONV_CH] = p2; }
    }
  } else {
    for (int li = 0; li < ctl->nl; li++) {
      const int cnt = ctl->n[li]; if (cnt <= 0) continue;
      const int f = ctl->first[li], slot = ctl->slotl[li];
      float* hp = convh + ((size_t)slot * I_VL + il) * (3 * I_CONV_CH) + ch_full;
      float p0 = hp[0], p1 = hp[I_CONV_CH], p2 = hp[2 * I_CONV_CH];
      for (int i = 0; i < cnt; i++) step_one(f + i, p0, p1, p2);
    }
  }
}

// 4-tap static short convolution on 2304-dim vectors (attn_post_conv at off=2048 or ffn_post_conv at off=4352),
// with optional fused residual add: out[r] = convolve(x_in[r]) + (res ? res[r] : 0).
// grid = 9 (9 * 256 = 2304), block = 256.
template <int CH_OFF, class C>
__global__ void __launch_bounds__(32) ink_conv_vec(
    const float* __restrict__ x_in, const float* __restrict__ res,
    float* __restrict__ x_out, const float* __restrict__ w,
    float* __restrict__ convh, float* __restrict__ conv_raw,
    int il, bool commit, const C* __restrict__ ctl) {
  pdl_trigger(); pdl_wait();
  const int ch_local = blockIdx.x * 32 + threadIdx.x;   // 0..2303
  const int ch_full = CH_OFF + ch_local;
  const float* w4 = w + ch_local * 4;
  const float w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];
  const float out_sc = rsqrtf(5.f);

  auto step_one = [&](int r, float& p0, float& p1, float& p2) {
    const float cur = x_in[(size_t)r * I_H + ch_local];
    if (!commit && conv_raw) conv_raw[((size_t)il * MAXR + r) * I_CONV_CH + ch_full] = cur;
    const float s = w0 * p0 + w1 * p1 + w2 * p2 + w3 * cur;
    const float y = (cur + s) * out_sc;
    x_out[(size_t)r * I_H + ch_local] = res ? (res[(size_t)r * I_H + ch_local] + y) : y;
    p0 = p1; p1 = p2; p2 = cur;
  };

  if constexpr (std::is_same_v<C, Ctl>) {
    const int nr = ctl->nrows;
    if (ctl->batched) {
      for (int r = 0; r < nr; r++) {
        float* hp = convh + ((size_t)r * I_VL + il) * (3 * I_CONV_CH) + ch_full;
        float p0 = hp[0], p1 = hp[I_CONV_CH], p2 = hp[2 * I_CONV_CH];
        step_one(r, p0, p1, p2);
        if (commit) { hp[0] = p0; hp[I_CONV_CH] = p1; hp[2 * I_CONV_CH] = p2; }
      }
    } else if (nr > 0) {
      float* hp = convh + ((size_t)ctl->seq0 * I_VL + il) * (3 * I_CONV_CH) + ch_full;
      float p0 = hp[0], p1 = hp[I_CONV_CH], p2 = hp[2 * I_CONV_CH];
      for (int r = 0; r < nr; r++) step_one(r, p0, p1, p2);
      if (commit) { hp[0] = p0; hp[I_CONV_CH] = p1; hp[2 * I_CONV_CH] = p2; }
    }
  } else {
    for (int li = 0; li < ctl->nl; li++) {
      const int cnt = ctl->n[li]; if (cnt <= 0) continue;
      const int f = ctl->first[li], slot = ctl->slotl[li];
      float* hp = convh + ((size_t)slot * I_VL + il) * (3 * I_CONV_CH) + ch_full;
      float p0 = hp[0], p1 = hp[I_CONV_CH], p2 = hp[2 * I_CONV_CH];
      for (int i = 0; i < cnt; i++) step_one(f + i, p0, p1, p2);
    }
  }
}

// Fold accepted rows [0, ctl->fold_n) of conv_raw into convh[ctl->seq0]. grid = (I_CONV_CH/256 = 26, I_VL = 48), block = 256.
__global__ void __launch_bounds__(256) ink_fold_conv(
    float* __restrict__ convh, const float* __restrict__ conv_raw, const Ctl* __restrict__ ctl) {
  pdl_trigger(); pdl_wait();
  const int n = ctl->fold_n; if (n <= 0) return;
  const int ch = blockIdx.x * 256 + threadIdx.x, il = blockIdx.y;
  float* hp = convh + ((size_t)ctl->seq0 * I_VL + il) * (3 * I_CONV_CH) + ch;
  auto raw = [&](int r) { return conv_raw[((size_t)il * MAXR + r) * I_CONV_CH + ch]; };
  float n0, n1, n2;
  if (n == 1)      { n0 = hp[I_CONV_CH];     n1 = hp[2 * I_CONV_CH]; n2 = raw(0); }
  else if (n == 2) { n0 = hp[2 * I_CONV_CH]; n1 = raw(0);            n2 = raw(1); }
  else             { n0 = raw(n - 3);        n1 = raw(n - 2);        n2 = raw(n - 1); }
  hp[0] = n0; hp[I_CONV_CH] = n1; hp[2 * I_CONV_CH] = n2;
}

__global__ void __launch_bounds__(256) ink_fold_conv_L(
    float* __restrict__ convh, const float* __restrict__ conv_raw, int slot, int first, int n) {
  pdl_trigger(); pdl_wait();
  if (n <= 0) return;
  const int ch = blockIdx.x * 256 + threadIdx.x, il = blockIdx.y;
  float* hp = convh + ((size_t)slot * I_VL + il) * (3 * I_CONV_CH) + ch;
  auto raw = [&](int r) { return conv_raw[((size_t)il * MAXR + r) * I_CONV_CH + ch]; };
  float n0, n1, n2;
  if (n == 1)      { n0 = hp[I_CONV_CH];     n1 = hp[2 * I_CONV_CH]; n2 = raw(first); }
  else if (n == 2) { n0 = hp[2 * I_CONV_CH]; n1 = raw(first);        n2 = raw(first + 1); }
  else             { n0 = raw(first + n - 3); n1 = raw(first + n - 2); n2 = raw(first + n - 1); }
  hp[0] = n0; hp[I_CONV_CH] = n1; hp[2 * I_CONV_CH] = n2;
}

// Prepare Q (scale + L2 clip + optional tau), R (scale + L2 clip + optional tau), K (L2 clip + KV write), V (RMSNorm + KV write).
// grid = dim3(R, I_NH + 2 * I_NKV = 40), block = 128.
template <bool Q8KV, bool IS_SWA, class C>
__global__ void __launch_bounds__(128) ink_qkvr_prep(
    const float* __restrict__ q_in, const float* __restrict__ k_in,
    const float* __restrict__ v_in, const float* __restrict__ r_in,
    const float* __restrict__ q_clip, const float* __restrict__ r_clip,
    float* __restrict__ q_out, float* __restrict__ r_out,
    void* __restrict__ Kc, void* __restrict__ Vc,
    float* __restrict__ Ksc, float* __restrict__ Vsc,
    const C* __restrict__ ctl, KvAddr ka,
    float qk_clip_t, float r_clip_t, float eps, float tau_floor, float tau_alpha) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, what = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (!ink_row_valid(ctl, r)) {
    if (what < I_NH) {
      q_out[((size_t)r * I_NH + what) * I_HD + tid] = 0.f;
      if (tid < I_RD) r_out[((size_t)r * I_NH + what) * I_RD + tid] = 0.f;
    }
    return;
  }
  const int pos = row_pos(ctl, r), seq = row_seq(ctl, r);
  __shared__ float red[4];

  auto sum128 = [&](float x) {
    x = warp_sum(x);
    if (lane == 0) red[warp] = x;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
  };
  auto max128 = [&](float x) {
    x = warp_max(x);
    if (lane == 0) red[warp] = x;
    __syncthreads();
    return fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  };

  if (what < I_NH) {
    const int h = what;
    const float tau = IS_SWA ? 1.f : (1.f + tau_alpha * logf(fmaxf(1.f, (float)(pos + 1) / tau_floor)));
    const float qv = q_in[((size_t)r * I_NH + h) * I_HD + tid] * q_clip[h * I_HD + tid];
    const float qn = sqrtf(sum128(qv * qv));
    q_out[((size_t)r * I_NH + h) * I_HD + tid] = qv * (qk_clip_t / fmaxf(qn, qk_clip_t)) * tau;

    if (warp == 0) {
      const float rv = (lane < I_RD) ? (r_in[((size_t)r * I_NH + h) * I_RD + lane] * r_clip[h * I_RD + lane]) : 0.f;
      float rs = rv * rv;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) rs += __shfl_xor_sync(0xffffffffu, rs, o);
      const float rn = sqrtf(rs);
      if (lane < I_RD) r_out[((size_t)r * I_NH + h) * I_RD + lane] = rv * (r_clip_t / fmaxf(rn, r_clip_t)) * tau;
    }
  } else if (what < I_NH + I_NKV) {
    const int hkv = what - I_NH;
    const float kv0 = k_in[((size_t)r * I_NKV + hkv) * I_HD + tid];
    const float kn = sqrtf(sum128(kv0 * kv0));
    const float kv = kv0 * (qk_clip_t / fmaxf(kn, qk_clip_t));
    const size_t off = kv_row(ka, seq, I_NKV, hkv, pos, I_HD);
    if constexpr (!Q8KV) {
      ((half*)Kc)[off + tid] = __float2half(kv);
    } else {
      __syncthreads();
      const float mx = max128(fabsf(kv));
      ((int8_t*)Kc)[off + tid] = kv_code(kv, mx);
      if (tid == 0) Ksc[off / I_HD] = mx / 127.f;
    }
  } else {
    const int hkv = what - I_NH - I_NKV;
    const float vv0 = v_in[((size_t)r * I_NKV + hkv) * I_HD + tid];
    const float vrs = rsqrtf(sum128(vv0 * vv0) * (1.f / (float)I_HD) + eps);
    const float vv = vv0 * vrs;
    const size_t off = kv_row(ka, seq, I_NKV, hkv, pos, I_HD);
    if constexpr (!Q8KV) {
      ((half*)Vc)[off + tid] = __float2half(vv);
    } else {
      __syncthreads();
      const float mx = max128(fabsf(vv));
      ((int8_t*)Vc)[off + tid] = kv_code(vv, mx);
      if (tid == 0) Vsc[off / I_HD] = mx / 127.f;
    }
  }
}

// Split-K GQA=3 attention with learned 16-D relative-position bias (dist = pos_q - pos_k in [0, 1024)) and optional 1024 SWA window.
// grid = dim3(I_SPL, I_NKV, R), block = 256 (8 warps).
template <bool Q8KV, bool IS_SWA, class C>
__global__ void __launch_bounds__(256) ink_attn_split(
    const float* __restrict__ Q, const float* __restrict__ Rq, const float* __restrict__ rel_bias,
    const void* __restrict__ Kc, const void* __restrict__ Vc,
    const float* __restrict__ Ksc, const float* __restrict__ Vsc,
    float* __restrict__ part, float* __restrict__ ml,
    const C* __restrict__ ctl, KvAddr ka) {
  pdl_trigger(); pdl_wait();
  const int sp = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int NW = 8;

  if (!ink_row_valid(ctl, r)) {
    if (tid == 0) {
      for (int g = 0; g < I_GQA; g++) {
        const size_t mo = (((size_t)r * I_NH + kvh * I_GQA + g) * I_SPL + sp) * 2;
        ml[mo] = -INFINITY; ml[mo + 1] = 0.f;
      }
    }
    return;
  }

  const int pos_q = row_pos(ctl, r), seq = row_seq(ctl, r);
  const int k_min = IS_SWA ? max(0, pos_q - (I_SWA - 1)) : 0;
  const int nkeys = pos_q + 1 - k_min;
  const int per = (nkeys + I_SPL - 1) / I_SPL;
  const int ks = k_min + sp * per, ke = min(pos_q + 1, ks + per);
  if (ks >= ke) {
    if (tid == 0) {
      for (int g = 0; g < I_GQA; g++) {
        const size_t mo = (((size_t)r * I_NH + kvh * I_GQA + g) * I_SPL + sp) * 2;
        ml[mo] = -INFINITY; ml[mo + 1] = 0.f;
      }
    }
    return;
  }

  __shared__ float s_rq[I_GQA][I_RD];
  if (tid < I_GQA * I_RD) {
    const int g = tid / I_RD, d = tid % I_RD;
    s_rq[g][d] = Rq[((size_t)r * I_NH + kvh * I_GQA + g) * I_RD + d];
  }
  __syncthreads();

  const float scale = rsqrtf((float)I_HD);
  float4 qv[I_GQA];
#pragma unroll
  for (int g = 0; g < I_GQA; g++) {
    float4 t = *((const float4*)(Q + ((size_t)r * I_NH + kvh * I_GQA + g) * I_HD) + lane);
    qv[g] = make_float4(t.x * scale, t.y * scale, t.z * scale, t.w * scale);
  }

  float m[I_GQA] = {-INFINITY, -INFINITY, -INFINITY};
  float l[I_GQA] = {0.f, 0.f, 0.f};
  float4 acc[I_GQA] = {make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)};

  for (int kp = ks + warp; kp < ke; kp += NW) {
    const size_t koff = kv_row(ka, seq, I_NKV, kvh, kp, I_HD);
    float4 kf, vf;
    if constexpr (!Q8KV) {
      const uint2 kh = *((const uint2*)((const half*)Kc + koff) + lane);
      const uint2 vh = *((const uint2*)((const half*)Vc + koff) + lane);
      const float2 k0 = __half22float2(*(const half2*)&kh.x), k1 = __half22float2(*(const half2*)&kh.y);
      const float2 v0 = __half22float2(*(const half2*)&vh.x), v1 = __half22float2(*(const half2*)&vh.y);
      kf = make_float4(k0.x, k0.y, k1.x, k1.y);
      vf = make_float4(v0.x, v0.y, v1.x, v1.y);
    } else {
      const float ks_sc = Ksc[koff / I_HD], vs_sc = Vsc[koff / I_HD];
      const char4 kc4 = *((const char4*)((const int8_t*)Kc + koff) + lane);
      const char4 vc4 = *((const char4*)((const int8_t*)Vc + koff) + lane);
      kf = make_float4((float)kc4.x * ks_sc, (float)kc4.y * ks_sc, (float)kc4.z * ks_sc, (float)kc4.w * ks_sc);
      vf = make_float4((float)vc4.x * vs_sc, (float)vc4.y * vs_sc, (float)vc4.z * vs_sc, (float)vc4.w * vs_sc);
    }

    const int dist = pos_q - kp;
    float rb[I_GQA] = {0.f, 0.f, 0.f};
    if (dist >= 0 && dist < I_SWA) {
      const float bval = (lane < I_RD) ? rel_bias[(size_t)dist * I_RD + lane] : 0.f;
#pragma unroll
      for (int g = 0; g < I_GQA; g++) {
        float p = (lane < I_RD) ? (s_rq[g][lane] * bval) : 0.f;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        rb[g] = __shfl_sync(0xffffffffu, p, 0);
      }
    }

#pragma unroll
    for (int g = 0; g < I_GQA; g++) {
      float s = qv[g].x * kf.x + qv[g].y * kf.y + qv[g].z * kf.z + qv[g].w * kf.w;
      s = warp_sum(s) + rb[g];
      const float nm = fmaxf(m[g], s);
      const float alpha = __expf(m[g] - nm), beta = __expf(s - nm);
      m[g] = nm;
      l[g] = l[g] * alpha + beta;
      acc[g].x = acc[g].x * alpha + vf.x * beta;
      acc[g].y = acc[g].y * alpha + vf.y * beta;
      acc[g].z = acc[g].z * alpha + vf.z * beta;
      acc[g].w = acc[g].w * alpha + vf.w * beta;
    }
  }

  __shared__ float sm[I_GQA][NW], sl[I_GQA][NW];
  __shared__ float4 sa[I_GQA][NW][32];
#pragma unroll
  for (int g = 0; g < I_GQA; g++) {
    if (lane == 0) { sm[g][warp] = m[g]; sl[g][warp] = l[g]; }
    sa[g][warp][lane] = acc[g];
  }
  __syncthreads();

  if (warp < I_GQA) {
    const int g = warp, qh = kvh * I_GQA + g;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < NW; w++) M = fmaxf(M, sm[g][w]);
    float L = 0.f; float4 O = make_float4(0, 0, 0, 0);
    if (M > -INFINITY) {
#pragma unroll
      for (int w = 0; w < NW; w++) {
        const float lw = sl[g][w];
        if (lw > 0.f) {
          const float e = __expf(sm[g][w] - M);
          L += lw * e;
          const float4 aw = sa[g][w][lane];
          O.x += aw.x * e; O.y += aw.y * e; O.z += aw.z * e; O.w += aw.w * e;
        }
      }
    }
    *((float4*)(part + (((size_t)r * I_NH + qh) * I_SPL + sp) * I_HD) + lane) = O;
    if (lane == 0) {
      const size_t mo = (((size_t)r * I_NH + qh) * I_SPL + sp) * 2;
      ml[mo] = M; ml[mo + 1] = L;
    }
  }
}

// Combine I_SPL splits with learned per-query sink logit sinks[r, head], multiply by sigmoid(gate), and quantize to int8 B-fragment for L.wo!
// grid = dim3(I_NH, R), block = 128 (4 warps * 32 dims = 128 = 4 quantization groups of 32).
template <class C>
__global__ void __launch_bounds__(128) ink_attn_combine_gate(
    const float* __restrict__ part, const float* __restrict__ ml,
    const float* __restrict__ sinks, const float* __restrict__ gate,
    int8_t* __restrict__ aB, float2* __restrict__ asc, const C* __restrict__ ctl) {
  pdl_trigger(); pdl_wait();
  const int head = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (!ink_row_valid(ctl, r)) {
    quant_store(0.f, r, head * 4 + warp, I_QD / 32, aB, asc, lane);
    return;
  }
  const float sink_h = sinks[(size_t)r * I_NH + head];
  const float* mlp = ml + ((size_t)r * I_NH + head) * I_SPL * 2;
  const float* pp  = part + ((size_t)r * I_NH + head) * I_SPL * I_HD + tid;

  float M = sink_h;
  for (int s = 0; s < I_SPL; s++) {
    if (mlp[s * 2 + 1] > 0.f) M = fmaxf(M, mlp[s * 2]);
  }
  float L = __expf(sink_h - M), acc = 0.f;
  for (int s = 0; s < I_SPL; s++) {
    const float ls = mlp[s * 2 + 1];
    if (ls > 0.f) {
      const float e = __expf(mlp[s * 2] - M);
      L += ls * e;
      acc += pp[s * I_HD] * e;
    }
  }
  const float g = gate[((size_t)r * I_NH + head) * I_HD + tid];
  const float val = (L > 0.f ? (acc / L) : 0.f) * (1.f / (1.f + __expf(-g)));
  quant_store(val, r, head * 4 + warp, I_QD / 32, aB, asc, lane);
}

// Sigmoid + exp_probs_b Top-8 MoE router (norm_w=true, w_scale=8.0, eps=1e-20f). grid = R, block = 128.
__device__ __forceinline__ void ink_warp_topk8(
    const float* __restrict__ logits_r, const float* __restrict__ bias,
    int lane, float w_scale, int& out_id, float& out_wt) {
  float pr[4], sc[4];
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const int id = c * 32 + lane;
    const float p = 1.f / (1.f + __expf(-logits_r[id]));
    pr[c] = p;
    sc[c] = p + (bias ? bias[id] : 0.f);
  }
  int sel_id = 0;
  float sel_p = 0.f, wsum = 0.f;
#pragma unroll
  for (int k = 0; k < I_TOPK; k++) {
    float mx = sc[0]; int mi = lane;
#pragma unroll
    for (int c = 1; c < 4; c++) {
      const int id = c * 32 + lane;
      if (sc[c] > mx || (sc[c] == mx && id < mi)) { mx = sc[c]; mi = id; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ox = __shfl_xor_sync(0xffffffffu, mx, o);
      const int   oi = __shfl_xor_sync(0xffffffffu, mi, o);
      if (ox > mx || (ox == mx && oi < mi)) { mx = ox; mi = oi; }
    }
    const int wc = mi >> 5, wl = mi & 31;
    const float my_p = (wc == 0) ? pr[0] : (wc == 1) ? pr[1] : (wc == 2) ? pr[2] : pr[3];
    const float wp = __shfl_sync(0xffffffffu, my_p, wl);
    if (lane == wl) {
      if (wc == 0) sc[0] = -INFINITY;
      else if (wc == 1) sc[1] = -INFINITY;
      else if (wc == 2) sc[2] = -INFINITY;
      else sc[3] = -INFINITY;
    }
    if (lane == k) { sel_id = mi; sel_p = wp; }
    wsum += wp;
  }
  out_id = sel_id;
  out_wt = (sel_p / fmaxf(wsum, 1e-20f)) * w_scale;
}

__global__ void __launch_bounds__(32) ink_moe_route(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int* __restrict__ eid, float* __restrict__ wt, float w_scale) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, lane = threadIdx.x;
  int sel_id; float sel_wt;
  ink_warp_topk8(logits + (size_t)r * I_NE, bias, lane, w_scale, sel_id, sel_wt);
  if (lane < I_TOPK) {
    eid[r * I_TOPK + lane] = sel_id;
    wt[r * I_TOPK + lane]  = sel_wt;
  }
}

// Fused Top-8 MoE router + unique-expert grouping for 2 <= R <= 16 (grid = 1, block = 512):
// Eliminates 48 kernel launch barriers + global eid round-trip per decode step!
__global__ void __launch_bounds__(256) ink_moe_route_group(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int* __restrict__ eid, float* __restrict__ wt, int* __restrict__ gu,
    int R, float w_scale) {
  pdl_trigger(); pdl_wait();
  __shared__ int s_e[128], s_unit[I_NE], s_cnt[128];
  __shared__ unsigned long long s_mask[2];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = R * I_TOPK;
  if (tid < 2) s_mask[tid] = 0ULL;
  if (tid < 128) s_cnt[tid] = 0;
  __syncthreads();
  for (int r = warp; r < R; r += 8) {
    int sel_id; float sel_wt;
    ink_warp_topk8(logits + (size_t)r * I_NE, bias, lane, w_scale, sel_id, sel_wt);
    if (lane < I_TOPK) {
      const int j = r * I_TOPK + lane;
      s_e[j] = sel_id;
      eid[j] = sel_id;
      wt[j]  = sel_wt;
      atomicOr(&s_mask[sel_id >> 6], 1ULL << (sel_id & 63));
    }
  }
  __syncthreads();
  const unsigned long long m0 = s_mask[0], m1 = s_mask[1];
  const int nu = __popcll(m0) + __popcll(m1);
  if (tid == 0) gu[0] = nu;
  if (tid < 128) {
    const unsigned long long bit = 1ULL << (tid & 63);
    const unsigned long long mw = (tid < 64) ? m0 : m1;
    if (mw & bit) {
      const int u = (tid < 64) ? __popcll(m0 & (bit - 1ULL)) : (__popcll(m0) + __popcll(m1 & (bit - 1ULL)));
      s_unit[tid] = u;
      gu[16 + u] = tid;
    }
  }
  __syncthreads();
  if (tid < n) {
    const int e = s_e[tid];
    const int u = s_unit[e];
    const int rk = atomicAdd(&s_cnt[u], 1);
    gu[272 + 16 * u + rk] = tid;
  }
  __syncthreads();
  if (tid < nu) gu[144 + tid] = s_cnt[tid];
}

// SiTU(gate, up) = beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb), padded from 1152 -> 1280 groups of 32.
// R1 == true: single-row tile layout (route j in tile j col 0, for gemv_mma_x_ink).
// R1 == false: standard packed row layout (route j as row j, for gemv_mma_g_ink and gemv_mma_p_ink).
// grid = dim3(routes, 10) where 10 * 4 warps = 40 groups of 32 = 1280, block = 128.
template <bool R1>
__global__ void __launch_bounds__(128) ink_situ_quant(
    const float* __restrict__ gu, int8_t* __restrict__ fB, float2* __restrict__ fsc,
    float beta, float lb) {
  pdl_trigger(); pdl_wait();
  const int j = blockIdx.x, gi = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int idx = gi * 32 + lane;
  float val = 0.f;
  if (idx < I_FF) {
    const float g = gu[(size_t)j * I_GU + idx];
    const float u = gu[(size_t)j * I_GU + I_FF + idx];
    val = beta * tanhf(g / beta) * (1.f / (1.f + __expf(-g))) * lb * tanhf(u / lb);
  }
  constexpr int NG = I_FF_PAD / 32;   // 40
  if constexpr (R1) {
    quant_store(val, 0, gi, NG, fB + (size_t)j * NG * 256, fsc + (size_t)j * NG * 8, lane);
  } else {
    quant_store(val, j, gi, NG, fB, fsc, lane);
  }
}

// Fused Top-8 MoE combine + 4-tap ffn_post_conv + residual add (+ optional prelude_x save). grid = 9, block = 256.
template <int CH_OFF, class C>
__global__ void __launch_bounds__(32) ink_moe_combine_conv(
    const float* __restrict__ yR, const float* __restrict__ wt,
    const float* __restrict__ res, float* __restrict__ x_out, float* __restrict__ prelude_out,
    const float* __restrict__ w, float* __restrict__ convh, float* __restrict__ conv_raw,
    int il, bool commit, const C* __restrict__ ctl) {
  pdl_trigger(); pdl_wait();
  const int ch_local = blockIdx.x * 32 + threadIdx.x;   // 0..2303
  const int ch_full = CH_OFF + ch_local;
  const float* w4 = w + ch_local * 4;
  const float w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];
  const float out_sc = rsqrtf(5.f);

  auto step_one = [&](int r, float& p0, float& p1, float& p2) {
    float cur = 0.f;
    const float* wtr = wt + r * I_TOPK;
    const float* yr  = yR + (size_t)r * I_TOPK * I_H + ch_local;
#pragma unroll
    for (int k = 0; k < I_TOPK; k++) cur += wtr[k] * yr[(size_t)k * I_H];
    if (!commit && conv_raw) conv_raw[((size_t)il * MAXR + r) * I_CONV_CH + ch_full] = cur;
    const float s = w0 * p0 + w1 * p1 + w2 * p2 + w3 * cur;
    const float out_v = res[(size_t)r * I_H + ch_local] + (cur + s) * out_sc;
    x_out[(size_t)r * I_H + ch_local] = out_v;
    if (prelude_out) prelude_out[(size_t)r * I_H + ch_local] = out_v;
    p0 = p1; p1 = p2; p2 = cur;
  };

  if constexpr (std::is_same_v<C, Ctl>) {
    const int nr = ctl->nrows;
    if (ctl->batched) {
      for (int r = 0; r < nr; r++) {
        float* hp = convh + ((size_t)r * I_VL + il) * (3 * I_CONV_CH) + ch_full;
        float p0 = hp[0], p1 = hp[I_CONV_CH], p2 = hp[2 * I_CONV_CH];
        step_one(r, p0, p1, p2);
        if (commit) { hp[0] = p0; hp[I_CONV_CH] = p1; hp[2 * I_CONV_CH] = p2; }
      }
    } else if (nr > 0) {
      float* hp = convh + ((size_t)ctl->seq0 * I_VL + il) * (3 * I_CONV_CH) + ch_full;
      float p0 = hp[0], p1 = hp[I_CONV_CH], p2 = hp[2 * I_CONV_CH];
      for (int r = 0; r < nr; r++) step_one(r, p0, p1, p2);
      if (commit) { hp[0] = p0; hp[I_CONV_CH] = p1; hp[2 * I_CONV_CH] = p2; }
    }
  } else {
    for (int li = 0; li < ctl->nl; li++) {
      const int cnt = ctl->n[li]; if (cnt <= 0) continue;
      const int f = ctl->first[li], slot = ctl->slotl[li];
      float* hp = convh + ((size_t)slot * I_VL + il) * (3 * I_CONV_CH) + ch_full;
      float p0 = hp[0], p1 = hp[I_CONV_CH], p2 = hp[2 * I_CONV_CH];
      for (int i = 0; i < cnt; i++) step_one(f + i, p0, p1, p2);
    }
  }
}

// Weighted sum of Top-8 expert outputs into moe_out [R, I_H]. grid = R, block = 256.
__global__ void __launch_bounds__(256) ink_moe_combine(
    const float* __restrict__ yR, const float* __restrict__ wt, float* __restrict__ moe_out) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
  float w[I_TOPK];
#pragma unroll
  for (int k = 0; k < I_TOPK; k++) w[k] = wt[r * I_TOPK + k];
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < I_TOPK; k++) s += w[k] * yR[((size_t)r * I_TOPK + k) * I_H + i];
    moe_out[(size_t)r * I_H + i] = s;
  }
}

// Copy target tap t (0..3) from x [R, I_H] into taps [R, 4 * I_H]. grid = R, block = 256.
__global__ void __launch_bounds__(256) ink_copy_tap(
    const float* __restrict__ x, float* __restrict__ taps, int t) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = u * 256 + tid;
    taps[((size_t)r * I_NTAP + t) * I_H + i] = x[(size_t)r * I_H + i];
  }
}

// Final logit softcapping (cap * tanh(x / cap)) on [0, Vlim) and -INFINITY mask on padded [Vlim, V).
__global__ void __launch_bounds__(256) ink_softcap_mask_logits(
    float* __restrict__ logits, int Vlim, int V, float cap) {
  pdl_trigger(); pdl_wait();
  const int v = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  if (v >= V) return;
  float* p = logits + (size_t)r * V + v;
  if (v >= Vlim) { *p = -INFINITY; return; }
  if (cap > 0.f) { const float x = *p; *p = cap * tanhf(x / cap); }
}

// ============================================================================
// Dynamic R=3..8 Best-First Selector Tree verification kernels (100% bit-exact)
// ============================================================================
struct InkTreeCtl {
  int pos0, seq0, nrows;
  int tok[8];
  int8_t parent[8];
  int8_t depth[8];
  int8_t anc[8][8];
  int8_t conv_src[8][4];
};
__device__ __forceinline__ int row_pos(const InkTreeCtl* c, int r) { return c->pos0 + (int)c->depth[r]; }
__device__ __forceinline__ unsigned long long sample_salt(const InkTreeCtl*, int) { return 0ull; }
__device__ __forceinline__ void sample_feedback(InkTreeCtl*, int*, int, int) {}
__device__ __forceinline__ SParams sample_params(const SParams* sp, const InkTreeCtl*, int) { return *sp; }
struct InkKvTreePtrs { half *Kc, *Vc, *Kb, *Vb; };

__global__ void __launch_bounds__(256) ink_conv_kv_tree(
    float* __restrict__ k_io, float* __restrict__ v_io,
    const float* __restrict__ kw, const float* __restrict__ vw,
    const float* __restrict__ dyn_k, const float* __restrict__ dyn_v,
    const float* __restrict__ convh, float* __restrict__ conv_raw,
    int il, const InkTreeCtl* __restrict__ tc) {
  pdl_trigger(); pdl_wait();
  const int bid = blockIdx.x, tid = threadIdx.x;
  const bool is_v = (bid >= 4);
  const int ch_local = (bid & 3) * 256 + tid;
  const int hkv = ch_local >> 7;
  const int ch_full = (is_v ? I_CV_OFF : I_CK_OFF) + ch_local;
  float* io = is_v ? v_io : k_io;
  const float* w4 = (is_v ? vw : kw) + ch_local * 4;
  const float w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];
  const float* dyn = is_v ? dyn_v : dyn_k;
  const float out_sc = dyn ? (1.f / 3.f) : rsqrtf(5.f);
  const int nr = tc->nrows;
  const float* hp = convh + ((size_t)tc->seq0 * I_VL + il) * (3 * I_CONV_CH) + ch_full;
  const float h0 = hp[0], h1 = hp[I_CONV_CH], h2 = hp[2 * I_CONV_CH];
  __shared__ float s_raw[8][256];
  for (int r = 0; r < nr; r++) {
    const float c = io[(size_t)r * I_KVD + ch_local];
    s_raw[r][tid] = c;
    conv_raw[((size_t)il * MAXR + r) * I_CONV_CH + ch_full] = c;
  }
  auto tap = [&](int src) -> float {
    if (src == -3) return h0;
    if (src == -2) return h1;
    if (src == -1) return h2;
    return s_raw[src][tid];
  };
  for (int r = 0; r < nr; r++) {
    const float x0 = tap((int)tc->conv_src[r][0]);
    const float x1 = tap((int)tc->conv_src[r][1]);
    const float x2 = tap((int)tc->conv_src[r][2]);
    const float x3 = s_raw[r][tid];
    float sv = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    if (dyn) {
      const float* d = dyn + (r * I_NKV + hkv) * 4;
      sv += d[3] * x0 + d[2] * x1 + d[1] * x2 + d[0] * x3;
    }
    io[(size_t)r * I_KVD + ch_local] = (x3 + sv) * out_sc;
  }
}

template <int CH_OFF>
__global__ void __launch_bounds__(32) ink_conv_vec_tree(
    const float* __restrict__ x_in, const float* __restrict__ res,
    float* __restrict__ x_out, const float* __restrict__ w,
    const float* __restrict__ convh, float* __restrict__ conv_raw,
    int il, const InkTreeCtl* __restrict__ tc) {
  pdl_trigger(); pdl_wait();
  const int ch_local = blockIdx.x * 32 + threadIdx.x;
  const int ch_full = CH_OFF + ch_local;
  const float* w4 = w + ch_local * 4;
  const float w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];
  const float out_sc = rsqrtf(5.f);
  const int nr = tc->nrows;
  const float* hp = convh + ((size_t)tc->seq0 * I_VL + il) * (3 * I_CONV_CH) + ch_full;
  const float h0 = hp[0], h1 = hp[I_CONV_CH], h2 = hp[2 * I_CONV_CH];
  __shared__ float s_raw[8][32];
  const int lane = threadIdx.x;
  for (int r = 0; r < nr; r++) {
    const float c = x_in[(size_t)r * I_H + ch_local];
    s_raw[r][lane] = c;
    conv_raw[((size_t)il * MAXR + r) * I_CONV_CH + ch_full] = c;
  }
  auto tap = [&](int src) -> float {
    if (src == -3) return h0;
    if (src == -2) return h1;
    if (src == -1) return h2;
    return s_raw[src][lane];
  };
  for (int r = 0; r < nr; r++) {
    const float x0 = tap((int)tc->conv_src[r][0]);
    const float x1 = tap((int)tc->conv_src[r][1]);
    const float x2 = tap((int)tc->conv_src[r][2]);
    const float x3 = s_raw[r][lane];
    const float s = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    const float y = __fmul_rn(x3 + s, out_sc);
    x_out[(size_t)r * I_H + ch_local] = res ? __fadd_rn(res[(size_t)r * I_H + ch_local], y) : y;
  }
}

template <int CH_OFF>
__global__ void __launch_bounds__(32) ink_moe_combine_conv_tree(
    const float* __restrict__ yR, const float* __restrict__ wt,
    const float* __restrict__ res, float* __restrict__ x_out, float* __restrict__ prelude_out,
    const float* __restrict__ w, const float* __restrict__ convh, float* __restrict__ conv_raw,
    int il, const InkTreeCtl* __restrict__ tc) {
  pdl_trigger(); pdl_wait();
  const int ch_local = blockIdx.x * 32 + threadIdx.x;
  const int ch_full = CH_OFF + ch_local;
  const float* w4 = w + ch_local * 4;
  const float w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];
  const float out_sc = rsqrtf(5.f);
  const int nr = tc->nrows;
  const float* hp = convh + ((size_t)tc->seq0 * I_VL + il) * (3 * I_CONV_CH) + ch_full;
  const float h0 = hp[0], h1 = hp[I_CONV_CH], h2 = hp[2 * I_CONV_CH];
  __shared__ float s_raw[8][32];
  const int lane = threadIdx.x;
  for (int r = 0; r < nr; r++) {
    float cur = 0.f;
    const float* wtr = wt + r * I_TOPK;
    const float* yr  = yR + (size_t)r * I_TOPK * I_H + ch_local;
#pragma unroll
    for (int k = 0; k < I_TOPK; k++) cur += wtr[k] * yr[(size_t)k * I_H];
    s_raw[r][lane] = cur;
    conv_raw[((size_t)il * MAXR + r) * I_CONV_CH + ch_full] = cur;
  }
  auto tap = [&](int src) -> float {
    if (src == -3) return h0;
    if (src == -2) return h1;
    if (src == -1) return h2;
    return s_raw[src][lane];
  };
  for (int r = 0; r < nr; r++) {
    const float x0 = tap((int)tc->conv_src[r][0]);
    const float x1 = tap((int)tc->conv_src[r][1]);
    const float x2 = tap((int)tc->conv_src[r][2]);
    const float x3 = s_raw[r][lane];
    const float out_v = res[(size_t)r * I_H + ch_local] + (x3 + (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3)) * out_sc;
    x_out[(size_t)r * I_H + ch_local] = out_v;
    if (prelude_out) prelude_out[(size_t)r * I_H + ch_local] = out_v;
  }
}

template <bool IS_SWA>
__global__ void __launch_bounds__(128) ink_qkvr_prep_tree(
    const float* __restrict__ q_in, const float* __restrict__ k_in,
    const float* __restrict__ v_in, const float* __restrict__ r_in,
    const float* __restrict__ q_clip, const float* __restrict__ r_clip,
    float* __restrict__ q_out, float* __restrict__ r_out,
    half* __restrict__ Kb, half* __restrict__ Vb,
    const InkTreeCtl* __restrict__ tc,
    float qk_clip_t, float r_clip_t, float eps, float tau_floor, float tau_alpha) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, what = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (r >= tc->nrows) {
    if (what < I_NH) {
      q_out[((size_t)r * I_NH + what) * I_HD + tid] = 0.f;
      if (tid < I_RD) r_out[((size_t)r * I_NH + what) * I_RD + tid] = 0.f;
    }
    return;
  }
  const int pos = tc->pos0 + (int)tc->depth[r];
  __shared__ float red[4];
  auto sum128 = [&](float x) {
    x = warp_sum(x);
    if (lane == 0) red[warp] = x;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
  };
  if (what < I_NH) {
    const int h = what;
    const float tau = IS_SWA ? 1.f : (1.f + tau_alpha * logf(fmaxf(1.f, (float)(pos + 1) / tau_floor)));
    const float qv = q_in[((size_t)r * I_NH + h) * I_HD + tid] * q_clip[h * I_HD + tid];
    const float qn = sqrtf(sum128(qv * qv));
    q_out[((size_t)r * I_NH + h) * I_HD + tid] = qv * (qk_clip_t / fmaxf(qn, qk_clip_t)) * tau;
    if (warp == 0) {
      const float rv = (lane < I_RD) ? (r_in[((size_t)r * I_NH + h) * I_RD + lane] * r_clip[h * I_RD + lane]) : 0.f;
      float rs = rv * rv;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) rs += __shfl_xor_sync(0xffffffffu, rs, o);
      const float rn = sqrtf(rs);
      if (lane < I_RD) r_out[((size_t)r * I_NH + h) * I_RD + lane] = rv * (r_clip_t / fmaxf(rn, r_clip_t)) * tau;
    }
  } else if (what < I_NH + I_NKV) {
    const int hkv = what - I_NH;
    const float kv0 = k_in[((size_t)r * I_NKV + hkv) * I_HD + tid];
    const float kn = sqrtf(sum128(kv0 * kv0));
    const float kv = kv0 * (qk_clip_t / fmaxf(kn, qk_clip_t));
    Kb[((size_t)hkv * 8 + r) * I_HD + tid] = __float2half(kv);
  } else {
    const int hkv = what - I_NH - I_NKV;
    const float vv0 = v_in[((size_t)r * I_NKV + hkv) * I_HD + tid];
    const float vrs = rsqrtf(sum128(vv0 * vv0) * (1.f / (float)I_HD) + eps);
    Vb[((size_t)hkv * 8 + r) * I_HD + tid] = __float2half(vv0 * vrs);
  }
}

template <bool IS_SWA>
__global__ void __launch_bounds__(256) ink_attn_split_tree(
    const float* __restrict__ Q, const float* __restrict__ Rq, const float* __restrict__ rel_bias,
    const half* __restrict__ Kc, const half* __restrict__ Vc,
    const half* __restrict__ Kb, const half* __restrict__ Vb,
    float* __restrict__ part, float* __restrict__ ml,
    const InkTreeCtl* __restrict__ tc, KvAddr ka) {
  pdl_trigger(); pdl_wait();
  const int sp = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int NW = 8;
  if (r >= tc->nrows) {
    if (tid == 0) {
      for (int g = 0; g < I_GQA; g++) {
        const size_t mo = (((size_t)r * I_NH + kvh * I_GQA + g) * I_SPL + sp) * 2;
        ml[mo] = -INFINITY; ml[mo + 1] = 0.f;
      }
    }
    return;
  }
  const int pos0 = tc->pos0, seq = tc->seq0, pos_q = pos0 + (int)tc->depth[r];
  const int k_min = IS_SWA ? max(0, pos_q - (I_SWA - 1)) : 0;
  const int nkeys = pos_q + 1 - k_min;
  const int per = (nkeys + I_SPL - 1) / I_SPL;
  const int ks = k_min + sp * per, ke = min(pos_q + 1, ks + per);
  if (ks >= ke) {
    if (tid == 0) {
      for (int g = 0; g < I_GQA; g++) {
        const size_t mo = (((size_t)r * I_NH + kvh * I_GQA + g) * I_SPL + sp) * 2;
        ml[mo] = -INFINITY; ml[mo + 1] = 0.f;
      }
    }
    return;
  }
  __shared__ float s_rq[I_GQA][I_RD];
  if (tid < I_GQA * I_RD) {
    const int g = tid / I_RD, d = tid % I_RD;
    s_rq[g][d] = Rq[((size_t)r * I_NH + kvh * I_GQA + g) * I_RD + d];
  }
  __syncthreads();
  const float scale = rsqrtf((float)I_HD);
  float4 qv[I_GQA];
#pragma unroll
  for (int g = 0; g < I_GQA; g++) {
    float4 t = *((const float4*)(Q + ((size_t)r * I_NH + kvh * I_GQA + g) * I_HD) + lane);
    qv[g] = make_float4(t.x * scale, t.y * scale, t.z * scale, t.w * scale);
  }
  float m[I_GQA] = {-INFINITY, -INFINITY, -INFINITY};
  float l[I_GQA] = {0.f, 0.f, 0.f};
  float4 acc[I_GQA] = {make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)};
  for (int kp = ks + warp; kp < ke; kp += NW) {
    uint2 kh, vh;
    if (kp < pos0) {
      const size_t koff = kv_row(ka, seq, I_NKV, kvh, kp, I_HD);
      kh = *((const uint2*)(Kc + koff) + lane);
      vh = *((const uint2*)(Vc + koff) + lane);
    } else {
      const int ar = (int)tc->anc[r][kp - pos0];
      const size_t boff = ((size_t)kvh * 8 + ar) * I_HD;
      kh = *((const uint2*)(Kb + boff) + lane);
      vh = *((const uint2*)(Vb + boff) + lane);
    }
    const float2 k0 = __half22float2(*(const half2*)&kh.x), k1 = __half22float2(*(const half2*)&kh.y);
    const float2 v0 = __half22float2(*(const half2*)&vh.x), v1 = __half22float2(*(const half2*)&vh.y);
    const float4 kf = make_float4(k0.x, k0.y, k1.x, k1.y);
    const float4 vf = make_float4(v0.x, v0.y, v1.x, v1.y);
    const int dist = pos_q - kp;
    float rb[I_GQA] = {0.f, 0.f, 0.f};
    if (dist >= 0 && dist < I_SWA) {
      const float bval = (lane < I_RD) ? rel_bias[(size_t)dist * I_RD + lane] : 0.f;
#pragma unroll
      for (int g = 0; g < I_GQA; g++) {
        float p = (lane < I_RD) ? (s_rq[g][lane] * bval) : 0.f;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        rb[g] = __shfl_sync(0xffffffffu, p, 0);
      }
    }
#pragma unroll
    for (int g = 0; g < I_GQA; g++) {
      float s = qv[g].x * kf.x + qv[g].y * kf.y + qv[g].z * kf.z + qv[g].w * kf.w;
      s = warp_sum(s) + rb[g];
      const float nm = fmaxf(m[g], s);
      const float alpha = __expf(m[g] - nm), beta = __expf(s - nm);
      m[g] = nm;
      l[g] = l[g] * alpha + beta;
      acc[g].x = acc[g].x * alpha + vf.x * beta;
      acc[g].y = acc[g].y * alpha + vf.y * beta;
      acc[g].z = acc[g].z * alpha + vf.z * beta;
      acc[g].w = acc[g].w * alpha + vf.w * beta;
    }
  }
  __shared__ float sm[I_GQA][NW], sl[I_GQA][NW];
  __shared__ float4 sa[I_GQA][NW][32];
#pragma unroll
  for (int g = 0; g < I_GQA; g++) {
    if (lane == 0) { sm[g][warp] = m[g]; sl[g][warp] = l[g]; }
    sa[g][warp][lane] = acc[g];
  }
  __syncthreads();
  if (warp < I_GQA) {
    const int g = warp, qh = kvh * I_GQA + g;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < NW; w++) M = fmaxf(M, sm[g][w]);
    float L = 0.f; float4 O = make_float4(0, 0, 0, 0);
    if (M > -INFINITY) {
#pragma unroll
      for (int w = 0; w < NW; w++) {
        const float lw = sl[g][w];
        if (lw > 0.f) {
          const float e = __expf(sm[g][w] - M);
          L += lw * e;
          const float4 aw = sa[g][w][lane];
          O.x += aw.x * e; O.y += aw.y * e; O.z += aw.z * e; O.w += aw.w * e;
        }
      }
    }
    *((float4*)(part + (((size_t)r * I_NH + qh) * I_SPL + sp) * I_HD) + lane) = O;
    if (lane == 0) {
      const size_t mo = (((size_t)r * I_NH + qh) * I_SPL + sp) * 2;
      ml[mo] = M; ml[mo + 1] = L;
    }
  }
}

__global__ void __launch_bounds__(128) ink_kv_commit_path(
    const InkKvTreePtrs* __restrict__ ptrs, uint64_t path_packed, int pos0, int seq0, KvAddr ka) {
  pdl_trigger(); pdl_wait();
  const int step = blockIdx.x, hkv = blockIdx.y, il = blockIdx.z, d = threadIdx.x;
  const int r = (int)((path_packed >> (4 * step)) & 15ULL);
  const InkKvTreePtrs P = ptrs[il];
  const size_t dst = kv_row(ka, seq0, I_NKV, hkv, pos0 + step, I_HD) + d;
  const size_t src = ((size_t)hkv * 8 + r) * I_HD + d;
  P.Kc[dst] = P.Kb[src];
  P.Vc[dst] = P.Vb[src];
}

__global__ void __launch_bounds__(256) ink_gather_taps_path(
    const float* __restrict__ src, float* __restrict__ dst, uint64_t path_packed) {
  pdl_trigger(); pdl_wait();
  const int step = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const int r = (int)((path_packed >> (4 * step)) & 15ULL);
  const float* sp = src + (size_t)r * TAPW + (size_t)t * I_H;
  float* dp = dst + (size_t)step * TAPW + (size_t)t * I_H;
#pragma unroll
  for (int u = 0; u < 9; u++) dp[u * 256 + tid] = sp[u * 256 + tid];
}

__global__ void __launch_bounds__(256) ink_fold_conv_path(
    float* __restrict__ convh, const float* __restrict__ conv_raw, uint64_t path_packed, int n, int seq0) {
  pdl_trigger(); pdl_wait();
  if (n <= 0) return;
  const int ch = blockIdx.x * 256 + threadIdx.x, il = blockIdx.y;
  float* hp = convh + ((size_t)seq0 * I_VL + il) * (3 * I_CONV_CH) + ch;
  auto raw = [&](int step) {
    const int r = (int)((path_packed >> (4 * step)) & 15ULL);
    return conv_raw[((size_t)il * MAXR + r) * I_CONV_CH + ch];
  };
  float n0, n1, n2;
  if (n == 1)      { n0 = hp[I_CONV_CH];     n1 = hp[2 * I_CONV_CH]; n2 = raw(0); }
  else if (n == 2) { n0 = hp[2 * I_CONV_CH]; n1 = raw(0);            n2 = raw(1); }
  else             { n0 = raw(n - 3);        n1 = raw(n - 2);        n2 = raw(n - 1); }
  hp[0] = n0; hp[I_CONV_CH] = n1; hp[2 * I_CONV_CH] = n2;
}
