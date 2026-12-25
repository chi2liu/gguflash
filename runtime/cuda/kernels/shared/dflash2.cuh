#pragma once
// DFlash2 draft network (block-parallel, bf16 or int8 Q8_0 tensor-core path, dynamic 2-tap channel-group convolutions), shared by qwen35, qwen35moe, and muse_glimmer.
struct DraftDims27  { static constexpr int D_H = 5120, D_FF = 17408, D_DL = 5, D_NTAP = 5, D_BLK = 8; };   // 5 layers, taps of layers 5,19,33,47,61
struct DraftDimsMoe { static constexpr int D_H = 2048, D_FF = 6144,  D_DL = 6, D_NTAP = 8, D_BLK = 8; };   // 6 layers, taps of layers 1,6,11,16,22,27,32,37
#define DRAFT_NT(Dd) ((Dd::D_H % 1024 == 0) ? 1024 : ((Dd::D_H % 512 == 0) ? 512 : 256))
#define DRAFT_QNW(Dd) ((Dd::D_H % 1024 == 0) ? 32 : (Dd::D_H / 256))
#define DRAFT_QGPW(Dd) ((Dd::D_H / 32) / DRAFT_QNW(Dd))
#define DRAFT_DIMS(Dd)   constexpr int D_H = Dd::D_H, D_FF = Dd::D_FF, D_NTAP = Dd::D_NTAP, D_TAPW = D_NTAP * D_H, D_DYN = 4 * (D_H / 16), D_NT = DRAFT_NT(Dd), D_NW = D_NT / 32, DPT = D_H / D_NT;   (void)D_H; (void)D_FF; (void)D_NTAP; (void)D_TAPW; (void)D_DYN; (void)D_NT; (void)D_NW; (void)DPT

// RMSNorm over D_H -> float copy + bf16 fragments.
template <class Dd>
__global__ void __launch_bounds__(DRAFT_NT(Dd)) rms_bf_f(const float* x, const float* w, float* nf, uint16_t* xb, float eps) {
  DRAFT_DIMS(Dd);
  const int tid = threadIdx.x, r = blockIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_trigger();
  float wv[DPT];
#pragma unroll
  for (int i = 0; i < DPT; i++) wv[i] = w[tid * DPT + i];
  pdl_wait();
  float v[DPT], ss = 0.f;
#pragma unroll
  for (int i = 0; i < DPT; i++) { v[i] = x[(size_t)r * D_H + tid * DPT + i]; ss += v[i] * v[i]; }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(lane < D_NW ? red[lane] : 0.f) / D_H + eps);
#pragma unroll
  for (int i = 0; i < DPT; i++) { const float o = v[i] * rs * wv[i]; nf[(size_t)r * D_H + tid * DPT + i] = o; bfrag_put(xb, r, tid * DPT + i, D_H / 16, o); }
}

// Q8_0 activation variants for int8 Tensor-Core draft execution.
template <class Dd>
__global__ void __launch_bounds__(256) tap_q8(const float* taps, int8_t* dB, float2* dsc) {
  DRAFT_DIMS(Dd);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int group = blockIdx.y * 8 + warp, ngroups = D_TAPW / 32;
  quant_store(taps[(size_t)r * D_TAPW + group * 32 + lane], r, group, ngroups, dB, dsc, lane);
}

template <class Dd>
__global__ void __launch_bounds__(DRAFT_QNW(Dd) * 32) rms_q8_f(const float* x, const float* w, float* nf, int8_t* dB, float2* dsc, float eps) {
  constexpr int D_H = Dd::D_H, QNW = DRAFT_QNW(Dd), QGPW = DRAFT_QGPW(Dd), NG = D_H / 32;
  const int tid = threadIdx.x, r = blockIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_trigger();
  float wv[QGPW];
#pragma unroll
  for (int i = 0; i < QGPW; i++) wv[i] = w[(warp * QGPW + i) * 32 + lane];
  pdl_wait();
  float v[QGPW], ss = 0.f;
#pragma unroll
  for (int i = 0; i < QGPW; i++) { v[i] = x[(size_t)r * D_H + (warp * QGPW + i) * 32 + lane]; ss += v[i] * v[i]; }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(lane < QNW ? red[lane] : 0.f) / (float)D_H + eps);
#pragma unroll
  for (int i = 0; i < QGPW; i++) {
    const int grp = warp * QGPW + i, c = grp * 32 + lane;
    const float o = v[i] * rs * wv[i];
    nf[(size_t)r * D_H + c] = o;
    quant_store(o, r, grp, NG, dB, dsc, lane);
  }
}

template <class Dd>
__global__ void __launch_bounds__(DRAFT_QNW(Dd) * 32) dconv0_q8(const float* in, const float* base, const float* dyn, int8_t* dB, float2* dsc) {
  constexpr int D_H = Dd::D_H, D_DYN = 4 * (D_H / 16), QNW = DRAFT_QNW(Dd), QGPW = DRAFT_QGPW(Dd), NG = D_H / 32;
  (void)QNW;
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
  for (int i = 0; i < QGPW; i++) {
    const int grp = warp * QGPW + i, c = grp * 32 + lane;
    float o = in[(size_t)r * D_H + c] * (base[c] + dyn[r * D_DYN + c / 16]);
    if (r > 0) o += in[(size_t)(r - 1) * D_H + c] * (base[D_H + c] + dyn[r * D_DYN + (D_H / 16) + c / 16]);
    quant_store(o, r, grp, NG, dB, dsc, lane);
  }
}

// Fused dconv<FIN=1> + residual + next RMSNorm + Q8_1 quant (row_shift=1 skips row 0 and writes r-1 for final head).
template <class Dd>
__global__ void __launch_bounds__(DRAFT_QNW(Dd) * 32) dconv1_rms_q8_f(
    const float* in, const float* base, const float* dyn, const float* res, float* outf,
    const float* next_w, float* nf, int8_t* dB, float2* dsc, float eps, int row_shift) {
  constexpr int D_H = Dd::D_H, D_DYN = 4 * (D_H / 16), QNW = DRAFT_QNW(Dd), QGPW = DRAFT_QGPW(Dd), NG = D_H / 32;
  pdl_trigger();
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float wv[QGPW];
  if (next_w) {
#pragma unroll
    for (int i = 0; i < QGPW; i++) wv[i] = next_w[(warp * QGPW + i) * 32 + lane];
  }
  pdl_wait();
  float xv[QGPW], ss = 0.f;
#pragma unroll
  for (int i = 0; i < QGPW; i++) {
    const int c = (warp * QGPW + i) * 32 + lane;
    float o = in[(size_t)r * D_H + c] * (base[2 * D_H + c] + dyn[r * D_DYN + 2 * (D_H / 16) + c / 16]);
    if (r > 0) o += in[(size_t)(r - 1) * D_H + c] * (base[3 * D_H + c] + dyn[r * D_DYN + 3 * (D_H / 16) + c / 16]);
    const float v = o + res[(size_t)r * D_H + c];
    outf[(size_t)r * D_H + c] = v;
    xv[i] = v;
    ss += v * v;
  }
  if (!next_w || r < row_shift) return;
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(lane < QNW ? red[lane] : 0.f) / (float)D_H + eps);
  const int qr = r - row_shift;
#pragma unroll
  for (int i = 0; i < QGPW; i++) {
    const int grp = warp * QGPW + i, c = grp * 32 + lane;
    const float o = xv[i] * rs * wv[i];
    if (nf) nf[(size_t)r * D_H + c] = o;
    quant_store(o, qr, grp, NG, dB, dsc, lane);
  }
}

template <class Dd, int FIN>
__global__ void __launch_bounds__(DRAFT_NT(Dd)) dconv(const float* in, const float* base, const float* dyn, const float* res, float* outf, uint16_t* outb) {
  DRAFT_DIMS(Dd);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < DPT; i++) {
    const int c = tid * DPT + i;
    const float w0 = base[(FIN * 2 + 0) * D_H + c] + dyn[r * D_DYN + (FIN * 2 + 0) * (D_H / 16) + c / 16];
    float o = in[(size_t)r * D_H + c] * w0;
    if (r > 0) o += in[(size_t)(r - 1) * D_H + c] * (base[(FIN * 2 + 1) * D_H + c] + dyn[r * D_DYN + (FIN * 2 + 1) * (D_H / 16) + c / 16]);
    if (FIN) outf[(size_t)r * D_H + c] = o + res[(size_t)r * D_H + c]; else bfrag_put(outb, r, c, D_H / 16, o);
  }
}
template <class Dd>
__global__ void tap_bfrag(const float* taps, uint16_t* xb) {
  DRAFT_DIMS(Dd);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, k = blockIdx.y * 256 + threadIdx.x;
  bfrag_put(xb, r, k, D_TAPW / 16, taps[(size_t)r * D_TAPW + k]);
}
template <class Dd>
__global__ void silu_bfrag(const float* gate, const float* up, uint16_t* xb) {
  DRAFT_DIMS(Dd);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, k = blockIdx.y * 128 + threadIdx.x;
  const float g = gate[(size_t)r * D_FF + k], u = up[(size_t)r * D_FF + k];
  bfrag_put(xb, r, k, D_FF / 16, g / (1.f + __expf(-g)) * u);
}

__global__ void __launch_bounds__(128) dattn2_split(const float* q, const half* Kc, const half* Vc, const half* Kb, const half* Vb, float* part, float* ml, const DCtl* dc, int maxctx, int blk = 8) {
  pdl_trigger(); pdl_wait();
  const int s = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
  const int P = dc->nctx, lo = max(0, P + r - 2047), nc = P - lo, len = nc + blk;
  const int chunk = chunk_for(len), start = s * chunk;
  if (start >= len) return;
  const int end = min(len, start + chunk), tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  __shared__ float qs[4][HD];
  __shared__ __align__(16) half Ks[32][HD + 8];
  __shared__ __align__(16) half Vs[32][HD];
  __shared__ float ps[4][32]; __shared__ float scs[4]; __shared__ float mlsh[4][2];
  const float sm = rsqrtf((float)HD);
#pragma unroll
  for (int h = 0; h < 4; h++) qs[h][tid] = q[(size_t)r * 4096 + (kvh * 4 + h) * HD + tid] * sm;
  const half* Kg = Kc + (size_t)kvh * maxctx * HD; const half* Vg = Vc + (size_t)kvh * maxctx * HD;
  const half* Kbl = Kb + (size_t)kvh * 16 * HD; const half* Vbl = Vb + (size_t)kvh * 16 * HD;
  float m = -INFINITY, l = 0.f, acc[4] = {0, 0, 0, 0};
  for (int tile = start; tile < end; tile += 32) {
    for (int j = tid; j < 512; j += 128) {
      const int row = j >> 4, c = j & 15, tt = tile + row;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (tt < end) {
        const half* kp = tt < nc ? Kg + (size_t)(lo + tt) * HD : Kbl + (size_t)(tt - nc) * HD;
        const half* vp = tt < nc ? Vg + (size_t)(lo + tt) * HD : Vbl + (size_t)(tt - nc) * HD;
        kv = *((const uint4*)kp + c); vv = *((const uint4*)vp + c);
      }
      *(uint4*)&Ks[row][c * 8] = kv; *(uint4*)&Vs[row][c * 8] = vv;
    }
    __syncthreads();
    float sc = 0.f;
#pragma unroll
    for (int c = 0; c < 16; c++) {
      uint4 kv = *(const uint4*)&Ks[lane][c * 8]; const half2* k2 = (const half2*)&kv;
#pragma unroll
      for (int i = 0; i < 4; i++) { float2 kf = __half22float2(k2[i]); sc += kf.x * qs[w][c * 8 + 2 * i] + kf.y * qs[w][c * 8 + 2 * i + 1]; }
    }
    const bool valid = tile + lane < end;
    const float sv = valid ? sc : -INFINITY, mn = fmaxf(m, warp_max(sv));
    const float p = valid ? __expf(sv - mn) : 0.f, alpha = __expf(m - mn);
    l = l * alpha + warp_sum(p); m = mn;
    ps[w][lane] = p; if (lane == 0) scs[w] = alpha;
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 4; h++) {
      float a2 = acc[h] * scs[h];
#pragma unroll 8
      for (int t = 0; t < 32; t++) a2 += ps[h][t] * __half2float(Vs[t][tid]);
      acc[h] = a2;
    }
    __syncthreads();
  }
  if (lane == 0) { mlsh[w][0] = m; mlsh[w][1] = l; }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < 4; h++) {
    const size_t idx = ((size_t)r * 32 + kvh * 4 + h) * NSPL + s;
    part[idx * HD + tid] = acc[h];
    if (tid == 0) { ml[idx * 2] = mlsh[h][0]; ml[idx * 2 + 1] = mlsh[h][1]; }
  }
}
__global__ void dattn2_combine(const float* part, const float* ml, uint16_t* xb, const DCtl* dc, int blk = 8) {
  pdl_trigger(); pdl_wait();
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int P = dc->nctx, lo = max(0, P + r - 2047), len = (P - lo) + blk, chunk = chunk_for(len), nact = (len + chunk - 1) / chunk;
  const size_t base = ((size_t)r * 32 + head) * NSPL;
  float M = -INFINITY;
  for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nact; s++) { const float wgt = __expf(ml[(base + s) * 2] - M); L += ml[(base + s) * 2 + 1] * wgt; O += part[(base + s) * HD + d] * wgt; }
  bfrag_put(xb, r, head * HD + d, 4096 / 16, O / L);
}
__global__ void __launch_bounds__(128) dattn2_combine_q8(const float* part, const float* ml, int8_t* dB, float2* dsc, const DCtl* dc, int blk = 8) {
  pdl_trigger(); pdl_wait();
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int P = dc->nctx, lo = max(0, P + r - 2047), len = (P - lo) + blk, chunk = chunk_for(len), nact = (len + chunk - 1) / chunk;
  const size_t base = ((size_t)r * 32 + head) * NSPL;
  float M = -INFINITY;
  for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nact; s++) { const float wgt = __expf(ml[(base + s) * 2] - M); L += ml[(base + s) * 2 + 1] * wgt; O += part[(base + s) * HD + d] * wgt; }
  quant_store(O / L, r, head * 4 + (d >> 5), 4096 / 32, dB, dsc, d & 31);
}

// ------------------------------------------------------------------ DFlash2 candidate selector as a chain draft (GGUFLASH_SELECTOR=1)
__device__ __forceinline__ float bf16_round_f(float a) { unsigned u = __float_as_uint(a); u += 0x7FFFu + ((u >> 16) & 1u); return __uint_as_float(u & 0xFFFF0000u); }
__device__ __forceinline__ float bf16_bits_f(uint16_t b) { return __uint_as_float(((unsigned)b) << 16); }
template <class Dd>
__global__ void __launch_bounds__(1024) sel_hs(const float* dx, const float* fnorm, const float* W, float* hs, float eps) {
  DRAFT_DIMS(Dd);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, o = blockIdx.y * 32 + (threadIdx.x >> 5), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float f[D_H]; __shared__ float red[32];
  float ss = 0.f;
  for (int c = tid; c < D_H; c += 1024) { const float v = dx[(size_t)r * D_H + c]; f[c] = v; ss += v * v; }
  ss = warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) / D_H + eps);
  for (int c = tid; c < D_H; c += 1024) f[c] *= rs * fnorm[c];
  __syncthreads();
  float a = 0.f;
  for (int d = lane; d < D_H; d += 32) a += f[d] * W[(size_t)o * D_H + d];
  a = warp_sum(a);
  if (lane == 0) hs[r * 256 + o] = bf16_round_f(a);
}

// Single-pass register-cached top-16 logits per shard (1 global read pass instead of 17).
static constexpr int SELSH = 32;
__global__ void __launch_bounds__(512) sel_top16_part(const float* logits, int Vlim, int Vstride, float* pv, int* pi) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x + 1, sh = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int lo = (int)((long long)Vlim * sh / SELSH), hi = (int)((long long)Vlim * (sh + 1) / SELSH);
  const float* L = logits + (size_t)r * Vstride;
  __shared__ float wv[16]; __shared__ int wi[16]; __shared__ int win_i;
  float lv[16]; int li[16];
  float bv = -INFINITY; int bi = 0x7fffffff;
#pragma unroll
  for (int m = 0; m < 16; m++) {
    const int idx = lo + tid + m * 512;
    const float v = (idx < hi) ? L[idx] : -INFINITY;
    lv[m] = v; li[m] = idx;
    if (idx < hi && better(v, idx, bv, bi)) { bv = v; bi = idx; }
  }
  for (int k = 0; k < 16; k++) {
    float v = bv; int i = bi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, i, o); if (better(ov, oi, v, i)) { v = ov; i = oi; } }
    if (lane == 0) { wv[warp] = v; wi[warp] = i; }
    __syncthreads();
    if (tid == 0) {
      float v2 = wv[0]; int i2 = wi[0];
      for (int w2 = 1; w2 < 16; w2++) if (better(wv[w2], wi[w2], v2, i2)) { v2 = wv[w2]; i2 = wi[w2]; }
      win_i = i2; pv[((size_t)r * SELSH + sh) * 16 + k] = v2; pi[((size_t)r * SELSH + sh) * 16 + k] = i2;
    }
    __syncthreads();
    if (win_i >= lo && win_i < hi && ((win_i - lo) & 511) == tid) {
      bv = -INFINITY; bi = 0x7fffffff;
#pragma unroll
      for (int m = 0; m < 16; m++) {
        if (li[m] == win_i) lv[m] = -INFINITY;
        if (li[m] < hi && lv[m] > -INFINITY && better(lv[m], li[m], bv, bi)) { bv = lv[m]; bi = li[m]; }
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(512) sel_top16_merge(const float* pv, const int* pi, int* cand, float* candv) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x + 1, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float wv[16]; __shared__ int wi[16]; __shared__ int win;
  float v = pv[(size_t)r * SELSH * 16 + tid]; const int idx = pi[(size_t)r * SELSH * 16 + tid];
  for (int k = 0; k < 16; k++) {
    float bv = v; int bi = idx;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o); if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; } }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
      float v2 = wv[0]; int i2 = wi[0];
      for (int w2 = 1; w2 < 16; w2++) if (better(wv[w2], wi[w2], v2, i2)) { v2 = wv[w2]; i2 = wi[w2]; }
      cand[r * 16 + k] = i2; candv[r * 16 + k] = v2; win = i2;
    }
    __syncthreads();
    if (idx == win) v = -INFINITY;
    __syncthreads();
  }
}

__global__ void __launch_bounds__(512) sel_chain(
    const int* cand, const float* candv, const float* hs, const uint16_t* pred, const uint16_t* succ,
    Ctl* tctl, int* dout, int* stats, int nprop = 7, float lscale = 1.f, float lcap = 0.f) {
  pdl_trigger(); pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float w[256]; __shared__ float sc[16]; __shared__ int utok;
  if (tid == 0) { utok = tctl->tok[0]; tctl->nrows = 1 + nprop; }
  for (int p = 0; p < nprop; p++) {
    const int r = p + 1;
    __syncthreads();
    if (tid < 256) w[tid] = bf16_bits_f(pred[(size_t)utok * 256 + tid]) * hs[r * 256 + tid];
    __syncthreads();
    { const int tokc = cand[r * 16 + warp]; float a = 0.f;
      for (int d = lane; d < 256; d += 32) a += w[d] * bf16_bits_f(succ[(size_t)tokc * 256 + d]);
      a = warp_sum(a);
      if (lane == 0) {
        float u = candv[r * 16 + warp] * lscale;
        if (lcap > 0.f) u = lcap * tanhf(u / lcap);
        sc[warp] = u + a;
      } }
    __syncthreads();
    if (tid == 0) {
      int best = 0; for (int c = 1; c < 16; c++) if (sc[c] > sc[best]) best = c;
      const int tok = cand[r * 16 + best];
      tctl->tok[1 + p] = tok; dout[p] = tok; utok = tok;
      if (best != 0) atomicAdd(&stats[p], 1);
      if (p == 0) atomicAdd(&stats[16], 1);
    }
  }
}

static Mat q80_from_bf16_tiles(const uint16_t* wp, int N, int K) {
  Mat m{}; m.fmt = F_Q80; m.N = N; m.K = K;
  const int nt = N / 16, nsb = K / 256, S = K / 16;
  std::vector<uint32_t> wq((size_t)nt * nsb * 8 * 32 * 4);
  std::vector<uint16_t> dh((size_t)nt * nsb * 16 * 8);
#pragma omp parallel for schedule(static)
  for (int tl = 0; tl < nt; tl++) {
    for (int sb = 0; sb < nsb; sb++) {
      const size_t base = (size_t)tl * nsb + sb;
      for (int j = 0; j < 8; j++) {
        const int grp = sb * 8 + j;
        float r32[16][32];
        for (int sp = 0; sp < 2; sp++) {
          const int s = grp * 2 + sp;
          for (int g = 0; g < 8; g++) for (int t4 = 0; t4 < 4; t4++) for (int kh = 0; kh < 2; kh++) for (int rs = 0; rs < 2; rs++) for (int e = 0; e < 2; e++) {
            const uint16_t bits = wp[(((((size_t)tl * S + s) * 8 + g) * 4 + t4) * 2 + kh) * 4 + rs * 2 + e];
            const uint32_t u32 = (uint32_t)bits << 16;
            float val; memcpy(&val, &u32, 4);
            r32[rs * 8 + g][sp * 16 + kh * 8 + t4 * 2 + e] = val;
          }
        }
        int8_t q[16][32];
        for (int mi = 0; mi < 16; mi++) {
          float amax = 0.f;
          for (int c = 0; c < 32; c++) amax = fmaxf(amax, fabsf(r32[mi][c]));
          const __half dh_v = __float2half(amax / 127.f);
          const float df = __half2float(dh_v), inv = (df > 0.f) ? (1.f / df) : 0.f;
          memcpy(&dh[(base * 16 + mi) * 8 + j], &dh_v, 2);
          for (int c = 0; c < 32; c++) {
            int qi = (int)lrintf(r32[mi][c] * inv);
            q[mi][c] = (int8_t)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
          }
        }
        for (int lane = 0; lane < 32; lane++) {
          const int gg = lane >> 2, t4 = lane & 3;
          uint32_t* o = &wq[((base * 8 + j) * 32 + lane) * 4];
          memcpy(&o[0], &q[gg][t4 * 4], 4);
          memcpy(&o[1], &q[gg][16 + t4 * 4], 4);
          memcpy(&o[2], &q[gg + 8][t4 * 4], 4);
          memcpy(&o[3], &q[gg + 8][16 + t4 * 4], 4);
        }
      }
    }
  }
  m.p[0] = dev_upload(wq.data(), wq.size() * 4);
  m.p[1] = dev_upload(dh.data(), dh.size() * 2);
  return m;
}

struct DraftLayer {
  BMat q, k, v, o, gate, up, down, ckp, mkp;
  Mat qq, kq, vq, oq, gateq, upq, downq, ckpq, mkpq;
  float *in, *post, *qn, *kn, *cbase, *mbase;
  half *Kc, *Vc, *Kb, *Vb;
};

template <class T, class = void> struct df_nh_tr { static constexpr int v = 32; };
template <class T> struct df_nh_tr<T, std::void_t<decltype(T::D_NH)>> { static constexpr int v = T::D_NH; };
template <class T, class = void> struct df_nkv_tr { static constexpr int v = 8; };
template <class T> struct df_nkv_tr<T, std::void_t<decltype(T::D_NKV)>> { static constexpr int v = T::D_NKV; };
template <class T, class = void> struct df_causal_tr { static constexpr int v = 0; };
template <class T> struct df_causal_tr<T, std::void_t<decltype(T::D_CAUSAL)>> { static constexpr int v = T::D_CAUSAL; };
template <class T, class = void> struct df_sw_tr { static constexpr int v = 2048; };
template <class T> struct df_sw_tr<T, std::void_t<decltype(T::D_SW)>> { static constexpr int v = T::D_SW; };
template <class T, class Mod, class = void> struct df_vlim_tr { static int get(const Mod& m) { return m.V; } };
template <class T, class Mod> struct df_vlim_tr<T, Mod, std::void_t<decltype(T::vocab_limit(std::declval<const Mod&>()))>> { static int get(const Mod& m) { return T::vocab_limit(m); } };

template <int D_NKV>
__global__ void dctx_store_t(const float* kc, const float* vc, const float* kn, half* Kc, half* Vc, const DCtl* dc, int maxctx, float base, float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  if (r >= dc->c) return;
  const int pos = dc->ctx_pos0 + r;
  if (hh >= D_NKV) { Vc[((size_t)(hh - D_NKV) * maxctx + pos) * HD + d] = __float2half(vc[(size_t)r * (D_NKV * HD) + (hh - D_NKV) * HD + d]); return; }
  const float x = kc[(size_t)r * (D_NKV * HD) + hh * HD + d];
  float ss = warp_sum(x * x);
  __shared__ float red[4]; __shared__ float xs[HD];
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / HD + eps);
  xs[d] = x * rs * kn[d];
  __syncthreads();
  if (d < 64) {
    float freq = powf(base, -2.0f * d / HD), sn, cs; sincosf((float)pos * freq, &sn, &cs);
    const float x0 = xs[d], x1 = xs[d + 64];
    half* dst = Kc + ((size_t)hh * maxctx + pos) * HD;
    dst[d] = __float2half(x0 * cs - x1 * sn); dst[d + 64] = __float2half(x1 * cs + x0 * sn);
  }
}
template <int D_NH, int D_NKV>
__global__ void dblk_qkrope_t(float* q, const float* kk, const float* vv, const float* qn, const float* kn, half* Kb, half* Vb, const DCtl* dc, float base, float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x, pos = dc->start + r;
  if (hh >= D_NH + D_NKV) { const int h = hh - (D_NH + D_NKV); Vb[((size_t)h * 16 + r) * HD + d] = __float2half(vv[(size_t)r * (D_NKV * HD) + h * HD + d]); return; }
  const bool isq = hh < D_NH;
  const float x = isq ? q[(size_t)r * (D_NH * HD) + hh * HD + d] : kk[(size_t)r * (D_NKV * HD) + (hh - D_NH) * HD + d];
  const float* nw = isq ? qn : kn;
  float ss = warp_sum(x * x);
  __shared__ float red[4]; __shared__ float xs[HD];
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / HD + eps);
  xs[d] = x * rs * nw[d];
  __syncthreads();
  if (d < 64) {
    float freq = powf(base, -2.0f * d / HD), sn, cs; sincosf((float)pos * freq, &sn, &cs);
    const float x0 = xs[d], x1 = xs[d + 64], o0 = x0 * cs - x1 * sn, o1 = x1 * cs + x0 * sn;
    if (isq) { float* dst = q + (size_t)r * (D_NH * HD) + hh * HD; dst[d] = o0; dst[d + 64] = o1; }
    else { half* dst = Kb + ((size_t)(hh - D_NH) * 16 + r) * HD; dst[d] = __float2half(o0); dst[d + 64] = __float2half(o1); }
  }
}
template <int D_NH, int D_NKV, int D_CAUSAL, int D_SW>
__global__ void __launch_bounds__(128) dattn2_split_t(const float* q, const half* Kc, const half* Vc, const half* Kb, const half* Vb, float* part, float* ml, const DCtl* dc, int maxctx, int blk = 8) {
  pdl_trigger(); pdl_wait();
  constexpr int HPG = D_NH / D_NKV, BG_PER_KV = HPG / 4;
  const int s = blockIdx.x, hg = blockIdx.y, r = blockIdx.z, kvh = hg / BG_PER_KV;
  const int P = dc->nctx, lo = D_SW > 0 ? max(0, P + r - (D_SW - 1)) : 0, nc = P - lo, len = nc + (D_CAUSAL ? (r + 1) : blk);
  const int chunk = chunk_for(len), start = s * chunk;
  if (start >= len) return;
  const int end = min(len, start + chunk), tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  __shared__ float qs[4][HD];
  __shared__ __align__(16) half Ks[32][HD + 8];
  __shared__ __align__(16) half Vs[32][HD];
  __shared__ float ps[4][32]; __shared__ float scs[4]; __shared__ float mlsh[4][2];
  const float sm = rsqrtf((float)HD);
#pragma unroll
  for (int h = 0; h < 4; h++) qs[h][tid] = q[(size_t)r * (D_NH * HD) + (hg * 4 + h) * HD + tid] * sm;
  const half* Kg = Kc + (size_t)kvh * maxctx * HD; const half* Vg = Vc + (size_t)kvh * maxctx * HD;
  const half* Kbl = Kb + (size_t)kvh * 16 * HD; const half* Vbl = Vb + (size_t)kvh * 16 * HD;
  float m = -INFINITY, l = 0.f, acc[4] = {0, 0, 0, 0};
  for (int tile = start; tile < end; tile += 32) {
    for (int j = tid; j < 512; j += 128) {
      const int row = j >> 4, c = j & 15, tt = tile + row;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (tt < end) {
        const half* kp = tt < nc ? Kg + (size_t)(lo + tt) * HD : Kbl + (size_t)(tt - nc) * HD;
        const half* vp = tt < nc ? Vg + (size_t)(lo + tt) * HD : Vbl + (size_t)(tt - nc) * HD;
        kv = *((const uint4*)kp + c); vv = *((const uint4*)vp + c);
      }
      *(uint4*)&Ks[row][c * 8] = kv; *(uint4*)&Vs[row][c * 8] = vv;
    }
    __syncthreads();
    float sc = 0.f;
#pragma unroll
    for (int c = 0; c < 16; c++) {
      uint4 kv = *(const uint4*)&Ks[lane][c * 8]; const half2* k2 = (const half2*)&kv;
#pragma unroll
      for (int i = 0; i < 4; i++) { float2 kf = __half22float2(k2[i]); sc += kf.x * qs[w][c * 8 + 2 * i] + kf.y * qs[w][c * 8 + 2 * i + 1]; }
    }
    const bool valid = tile + lane < end;
    const float sv = valid ? sc : -INFINITY, mn = fmaxf(m, warp_max(sv));
    const float p = valid ? __expf(sv - mn) : 0.f, alpha = __expf(m - mn);
    l = l * alpha + warp_sum(p); m = mn;
    ps[w][lane] = p; if (lane == 0) scs[w] = alpha;
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 4; h++) {
      float a2 = acc[h] * scs[h];
#pragma unroll 8
      for (int t = 0; t < 32; t++) a2 += ps[h][t] * __half2float(Vs[t][tid]);
      acc[h] = a2;
    }
    __syncthreads();
  }
  if (lane == 0) { mlsh[w][0] = m; mlsh[w][1] = l; }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < 4; h++) {
    const size_t idx = ((size_t)r * D_NH + hg * 4 + h) * NSPL + s;
    part[idx * HD + tid] = acc[h];
    if (tid == 0) { ml[idx * 2] = mlsh[h][0]; ml[idx * 2 + 1] = mlsh[h][1]; }
  }
}
template <int D_NH, int D_CAUSAL, int D_SW>
__global__ void dattn2_combine_t(const float* part, const float* ml, uint16_t* xb, const DCtl* dc, int blk = 8) {
  pdl_trigger(); pdl_wait();
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int P = dc->nctx, lo = D_SW > 0 ? max(0, P + r - (D_SW - 1)) : 0, len = (P - lo) + (D_CAUSAL ? (r + 1) : blk);
  const int chunk = chunk_for(len), nact = (len + chunk - 1) / chunk;
  const size_t base = ((size_t)r * D_NH + head) * NSPL;
  float M = -INFINITY;
  for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nact; s++) { const float wgt = __expf(ml[(base + s) * 2] - M); L += ml[(base + s) * 2 + 1] * wgt; O += part[(base + s) * HD + d] * wgt; }
  bfrag_put(xb, r, head * HD + d, (D_NH * HD) / 16, O / L);
}
template <int D_NH, int D_CAUSAL, int D_SW>
__global__ void __launch_bounds__(128) dattn2_combine_q8_t(const float* part, const float* ml, int8_t* dB, float2* dsc, const DCtl* dc, int blk = 8) {
  pdl_trigger(); pdl_wait();
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int P = dc->nctx, lo = D_SW > 0 ? max(0, P + r - (D_SW - 1)) : 0, len = (P - lo) + (D_CAUSAL ? (r + 1) : blk);
  const int chunk = chunk_for(len), nact = (len + chunk - 1) / chunk;
  const size_t base = ((size_t)r * D_NH + head) * NSPL;
  float M = -INFINITY;
  for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nact; s++) { const float wgt = __expf(ml[(base + s) * 2] - M); L += ml[(base + s) * 2 + 1] * wgt; O += part[(base + s) * HD + d] * wgt; }
  quant_store(O / L, r, head * 4 + (d >> 5), (D_NH * HD) / 32, dB, dsc, d & 31);
}

template <class Cfg>
struct DFlash2 {
  using Dd = typename Cfg::Dd; using Eng = typename Cfg::Eng; using Mod = typename Cfg::Mod; using Buf = typename Cfg::Buf;
  static constexpr int D_H = Dd::D_H, D_FF = Dd::D_FF, D_DL = Dd::D_DL, D_NTAP = Dd::D_NTAP, D_BLK = Dd::D_BLK, D_TAPW = D_NTAP * D_H, D_DYN = 4 * (D_H / 16), D_NT = DRAFT_NT(Dd);
  static constexpr int D_NH = df_nh_tr<Cfg>::v, D_NKV = df_nkv_tr<Cfg>::v, D_CAUSAL = df_causal_tr<Cfg>::v, D_SW = df_sw_tr<Cfg>::v, NKV = D_NKV;
  static constexpr int D_QD = D_NH * HD, D_KVD = D_NKV * HD;
  int blk = D_BLK;
  bool use_q8 = false;
  std::vector<DraftLayer> L; BMat fc; Mat fcq; float *hnorm, *fnorm;
  float *hc, *kc, *vc, *nf, *xr, *dyn, *dq, *dk, *dv, *ao, *g1, *g2, *dx;
  uint16_t *tapb = nullptr, *xb5 = nullptr, *xb4 = nullptr, *xb17 = nullptr;
  int8_t *dB = nullptr; float2 *dsc = nullptr;
  DCtl* dctl; DCtl* ring[64]; int ri = 0; int* dout; int maxctx = 4096; float eps = Cfg::EPS, base = Cfg::BASE; int mask_id = Cfg::MASK_ID;
  std::map<int, cudaGraphExec_t> ctxg, blkgs; cudaGraphExec_t blkg = nullptr;
  bool sel = false; float *selW = nullptr, *selhs = nullptr, *selcandv = nullptr, *selpv = nullptr; uint16_t *selPred = nullptr, *selSucc = nullptr; int *selcand = nullptr, *selstat = nullptr, *selpi = nullptr;

  void load_selector(const std::string& prefix) {
    FILE* mf = fopen((prefix + ".manifest").c_str(), "r"); if (!mf) { fprintf(stderr, "selector: %s.manifest not found (export it with install/export_draft.py --kind selector)\n", prefix.c_str()); exit(1); }
    struct Ent { int N, K; size_t off, nb; }; std::map<std::string, Ent> ents; char nm[256], kd[8]; int N, K; unsigned long long off, nb;
    while (fscanf(mf, "%255s %7s %d %d %llu %llu", nm, kd, &N, &K, &off, &nb) == 6) ents[nm] = {N, K, (size_t)off, (size_t)nb};
    fclose(mf);
    FILE* bf = fopen((prefix + ".bin").c_str(), "rb"); if (!bf) { perror("selector bin"); exit(1); }
    auto get = [&](const std::string& name) -> void* { const Ent& en = ents.at(name); std::vector<char> buf(en.nb); fseek(bf, (long)en.off, SEEK_SET);
      if (fread(buf.data(), 1, en.nb, bf) != en.nb) { fprintf(stderr, "short read %s\n", name.c_str()); exit(1); } return dev_upload(buf.data(), en.nb); };
    selW = (float*)get("hidden_projection"); selPred = (uint16_t*)get("predecessor_codebook"); selSucc = (uint16_t*)get("successor_codebook"); fclose(bf);
    CK(cudaMalloc(&selhs, 16 * 256 * 4)); CK(cudaMalloc(&selcandv, 16 * 16 * 4)); CK(cudaMalloc(&selcand, 16 * 16 * 4)); CK(cudaMalloc(&selstat, 32 * 4));
    CK(cudaMalloc(&selpv, 16 * SELSH * 16 * 4)); CK(cudaMalloc(&selpi, 16 * SELSH * 16 * 4)); CK(cudaMemset(selstat, 0, 32 * 4));
    sel = true; CK(cudaDeviceSynchronize());
  }

  void load(const std::string& prefix, int maxctx_) {
    maxctx = maxctx_; if (const char* eb = getenv("GGUFLASH_BLK")) blk = atoi(eb);
    use_q8 = Cfg::Q8_DRAFT ? (getenv("GGUFLASH_DRAFT_BF16") == nullptr) : (getenv("GGUFLASH_DRAFT_Q8") != nullptr);
    FILE* mf = fopen((prefix + ".manifest").c_str(), "r"); if (!mf) { perror("manifest"); exit(1); }
    struct Ent { std::string kind; int N, K; size_t off, nb; };
    std::map<std::string, Ent> ents; char nm[256], kd[8]; int N, K; unsigned long long off, nb;
    while (fscanf(mf, "%255s %7s %d %d %llu %llu", nm, kd, &N, &K, &off, &nb) == 6) ents[nm] = {kd, N, K, (size_t)off, (size_t)nb};
    fclose(mf);
    FILE* bf = fopen((prefix + ".bin").c_str(), "rb"); if (!bf) { perror("bin"); exit(1); }
    auto read_host = [&](const std::string& name, std::vector<char>& buf) -> const Ent& {
      const Ent& e = ents.at(name); buf.resize(e.nb);
      fseek(bf, (long)e.off, SEEK_SET); if (fread(buf.data(), 1, e.nb, bf) != e.nb) { fprintf(stderr, "short read %s\n", name.c_str()); exit(1); }
      return e;
    };
    auto vec = [&](const std::string& name) { std::vector<char> buf; const Ent& e = read_host(name, buf); return (float*)dev_upload(buf.data(), e.nb); };
    auto lin_pair = [&](const std::string& name, BMat& bm, Mat& qm) {
      std::vector<char> buf; const Ent& e = read_host(name, buf);
      if (use_q8) qm = q80_from_bf16_tiles((const uint16_t*)buf.data(), e.N, e.K);
      else { bm.N = e.N; bm.K = e.K; bm.w = (uint4*)dev_upload(buf.data(), e.nb); }
    };
    for (int l = 0; l < D_DL; l++) {
      const std::string p = "layers." + std::to_string(l) + ".";
      DraftLayer d{};
      lin_pair(p + "self_attn.q_proj.weight", d.q, d.qq); lin_pair(p + "self_attn.k_proj.weight", d.k, d.kq); lin_pair(p + "self_attn.v_proj.weight", d.v, d.vq); lin_pair(p + "self_attn.o_proj.weight", d.o, d.oq);
      lin_pair(p + "mlp.gate_proj.weight", d.gate, d.gateq); lin_pair(p + "mlp.up_proj.weight", d.up, d.upq); lin_pair(p + "mlp.down_proj.weight", d.down, d.downq);
      lin_pair(p + "attention_conv.kernel_projection.weight", d.ckp, d.ckpq); lin_pair(p + "mlp_conv.kernel_projection.weight", d.mkp, d.mkpq);
      d.in = vec(p + "input_layernorm.weight"); d.post = vec(p + "post_attention_layernorm.weight"); d.qn = vec(p + "self_attn.q_norm.weight"); d.kn = vec(p + "self_attn.k_norm.weight");
      d.cbase = vec(p + "attention_conv.base_kernel"); d.mbase = vec(p + "mlp_conv.base_kernel");
      const size_t kv = (size_t)D_NKV * maxctx * HD * sizeof(half);
      CK(cudaMalloc(&d.Kc, kv)); CK(cudaMalloc(&d.Vc, kv)); CK(cudaMalloc(&d.Kb, D_NKV * 16 * HD * 2)); CK(cudaMalloc(&d.Vb, D_NKV * 16 * HD * 2));
      L.push_back(d);
    }
    lin_pair("fc.weight", fc, fcq); hnorm = vec("hidden_norm.weight"); fnorm = vec("norm.weight"); fclose(bf);
    const char* es = getenv("GGUFLASH_SELECTOR");
    const bool want_sel = es ? (atoi(es) != 0) : Cfg::DEFAULT_SEL;
    if (want_sel) { FILE* tf = fopen((prefix + "sel.manifest").c_str(), "r"); if (tf) { fclose(tf); load_selector(prefix + "sel"); } else if (es) load_selector(prefix + "sel"); }
    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    F(&hc, (size_t)MAXR * D_H); F(&kc, (size_t)MAXR * D_KVD); F(&vc, (size_t)MAXR * D_KVD); F(&nf, (size_t)MAXR * D_H);
    F(&xr, 16 * D_H); F(&dx, 16 * D_H); F(&dyn, 16 * D_DYN);
    F(&dq, 16 * D_QD); F(&dk, 16 * D_KVD); F(&dv, 16 * D_KVD); F(&ao, 16 * D_H); F(&g1, 16 * D_FF); F(&g2, 16 * D_FF);
    if (use_q8) {
      const size_t maxk = std::max<size_t>(std::max<size_t>(D_TAPW, D_QD), std::max<size_t>(D_FF, D_H));
      CK(cudaMalloc(&dB, (size_t)MAXR * maxk)); CK(cudaMemset(dB, 0, (size_t)MAXR * maxk));
      CK(cudaMalloc(&dsc, (size_t)MAXR * (maxk / 32) * sizeof(float2))); CK(cudaMemset(dsc, 0, (size_t)MAXR * (maxk / 32) * sizeof(float2)));
    } else {
      auto U = [&](uint16_t** p, size_t ksteps) { const size_t n = (size_t)8 * ksteps * 32 * 8; CK(cudaMalloc(p, n)); CK(cudaMemset(*p, 0, n)); };
      U(&tapb, D_TAPW / 16); U(&xb5, D_H / 16); U(&xb4, D_QD / 16); U(&xb17, D_FF / 16);
    }
    CK(cudaMalloc(&dctl, sizeof(DCtl))); CK(cudaMalloc(&dout, 16 * 4)); CK(cudaMemset(dctl, 0, sizeof(DCtl)));
    for (int i = 0; i < 64; i++) CK(cudaMallocHost(&ring[i], sizeof(DCtl)));
    CK(cudaDeviceSynchronize());
  }

  void set_ctl(cudaStream_t st, int ctx_pos0, int c, int start, int nctx, int anchor) {
    DCtl* h = ring[ri++ & 63]; h->ctx_pos0 = ctx_pos0; h->c = c; h->start = start; h->nctx = nctx; h->tok[0] = anchor; for (int i = 1; i < 16; i++) h->tok[i] = mask_id;
    CK(cudaMemcpyAsync(dctl, h, sizeof(DCtl), cudaMemcpyHostToDevice, st));
  }

  void enqueue_ctx(Eng& e, int cb, cudaStream_t st) {
    if (use_q8) {
      constexpr int QNT = DRAFT_QNW(Dd) * 32;
      g_kid = 9; launch(tap_q8<Dd>, dim3(cb, D_TAPW / 256), 256, st, (const float*)e.b.taps, dB, dsc);
      gemv(cb, dB, dsc, D_TAPW, {mkseg(fcq, hc, D_H, 0)}, st);
      g_kid = 9; launch(rms_q8_f<Dd>, cb, QNT, st, (const float*)hc, (const float*)hnorm, nf, dB, dsc, eps);
      for (int l = 0; l < D_DL; l++) {
        gemv(cb, dB, dsc, D_H, {mkseg(L[l].kq, kc, D_KVD, 0), mkseg(L[l].vq, vc, D_KVD, 0)}, st);
        g_kid = 9; launch((dctx_store_t<D_NKV>), dim3(cb, 2 * D_NKV), 128, st, (const float*)kc, (const float*)vc, (const float*)L[l].kn, L[l].Kc, L[l].Vc, (const DCtl*)dctl, maxctx, base, eps);
      }
      return;
    }
    g_kid = 9; launch(tap_bfrag<Dd>, dim3(cb, D_TAPW / 256), 256, st, (const float*)e.b.taps, tapb);
    gemvb(cb, tapb, D_TAPW, {bseg(fc, hc, D_H, 0)}, st);
    g_kid = 9; launch(rms_bf_f<Dd>, cb, D_NT, st, (const float*)hc, (const float*)hnorm, nf, xb5, eps);
    for (int l = 0; l < D_DL; l++) {
      gemvb(cb, xb5, D_H, {bseg(L[l].k, kc, D_KVD, 0), bseg(L[l].v, vc, D_KVD, 0)}, st);
      g_kid = 9; launch((dctx_store_t<D_NKV>), dim3(cb, 2 * D_NKV), 128, st, (const float*)kc, (const float*)vc, (const float*)L[l].kn, L[l].Kc, L[l].Vc, (const DCtl*)dctl, maxctx, base, eps);
    }
  }

  void enqueue_block(Eng& e, int B, cudaStream_t st) {
    const Mod& m = e.m; const Buf& b = e.b; const int nprop = B - 1;
    g_kid = 9; Cfg::embed_toks(m, dctl, dx, st, B);
    if (use_q8) {
      constexpr int QNT = DRAFT_QNW(Dd) * 32;
      g_kid = 9; launch(rms_q8_f<Dd>, B, QNT, st, (const float*)dx, (const float*)L[0].in, nf, dB, dsc, eps);
      for (int l = 0; l < D_DL; l++) {
        DraftLayer& d = L[l];
        gemv(B, dB, dsc, D_H, {mkseg(d.ckpq, dyn, D_DYN, 0)}, st);
        g_kid = 9; launch(dconv0_q8<Dd>, B, QNT, st, (const float*)nf, (const float*)d.cbase, (const float*)dyn, dB, dsc);
        gemv(B, dB, dsc, D_H, {mkseg(d.qq, dq, D_QD, 0), mkseg(d.kq, dk, D_KVD, 0), mkseg(d.vq, dv, D_KVD, 0)}, st);
        g_kid = 9; launch((dblk_qkrope_t<D_NH, D_NKV>), dim3(B, D_NH + 2 * D_NKV), 128, st, dq, (const float*)dk, (const float*)dv, (const float*)d.qn, (const float*)d.kn, d.Kb, d.Vb, (const DCtl*)dctl, base, eps);
        g_kid = 9; launch((dattn2_split_t<D_NH, D_NKV, D_CAUSAL, D_SW>), dim3(NSPL, D_NH / 4, B), 128, st, (const float*)dq, (const half*)d.Kc, (const half*)d.Vc, (const half*)d.Kb, (const half*)d.Vb, b.part, b.ml, (const DCtl*)dctl, maxctx, B);
        g_kid = 9; launch((dattn2_combine_q8_t<D_NH, D_CAUSAL, D_SW>), dim3(D_NH, B), 128, st, (const float*)b.part, (const float*)b.ml, dB, dsc, (const DCtl*)dctl, B);
        gemv(B, dB, dsc, D_QD, {mkseg(d.oq, ao, D_H, 0)}, st);
        g_kid = 9; launch(dconv1_rms_q8_f<Dd>, B, QNT, st, (const float*)ao, (const float*)d.cbase, (const float*)dyn, (const float*)dx, xr, (const float*)d.post, nf, dB, dsc, eps, 0);
        gemv(B, dB, dsc, D_H, {mkseg(d.mkpq, dyn, D_DYN, 0)}, st);
        g_kid = 9; launch(dconv0_q8<Dd>, B, QNT, st, (const float*)nf, (const float*)d.mbase, (const float*)dyn, dB, dsc);
        gemv(B, dB, dsc, D_H, {mkseg(d.gateq, g1, D_FF, 0), mkseg(d.upq, g2, D_FF, 0)}, st);
        g_kid = 9; launch(silu_quant, dim3(B, D_FF / 128), 128, st, (const float*)g1, (const float*)g2, dB, dsc, D_FF);
        gemv(B, dB, dsc, D_FF, {mkseg(d.downq, ao, D_H, 0)}, st);
        if (l + 1 < D_DL) {
          g_kid = 9; launch(dconv1_rms_q8_f<Dd>, B, QNT, st, (const float*)ao, (const float*)d.mbase, (const float*)dyn, (const float*)xr, dx, (const float*)L[l + 1].in, nf, dB, dsc, eps, 0);
        } else {
          g_kid = 9; launch(dconv1_rms_q8_f<Dd>, B, QNT, st, (const float*)ao, (const float*)d.mbase, (const float*)dyn, (const float*)xr, dx, (const float*)fnorm, (float*)nullptr, b.xB, b.xsc, eps, 1);
        }
      }
    } else {
      for (int l = 0; l < D_DL; l++) {
        DraftLayer& d = L[l];
        g_kid = 9; launch(rms_bf_f<Dd>, B, D_NT, st, (const float*)dx, (const float*)d.in, nf, xb5, eps);
        gemvb(B, xb5, D_H, {bseg(d.ckp, dyn, D_DYN, 0)}, st);
        g_kid = 9; launch(dconv<Dd, 0>, B, D_NT, st, (const float*)nf, (const float*)d.cbase, (const float*)dyn, (const float*)nullptr, (float*)nullptr, xb5);
        gemvb(B, xb5, D_H, {bseg(d.q, dq, D_QD, 0), bseg(d.k, dk, D_KVD, 0), bseg(d.v, dv, D_KVD, 0)}, st);
        g_kid = 9; launch((dblk_qkrope_t<D_NH, D_NKV>), dim3(B, D_NH + 2 * D_NKV), 128, st, dq, (const float*)dk, (const float*)dv, (const float*)d.qn, (const float*)d.kn, d.Kb, d.Vb, (const DCtl*)dctl, base, eps);
        g_kid = 9; launch((dattn2_split_t<D_NH, D_NKV, D_CAUSAL, D_SW>), dim3(NSPL, D_NH / 4, B), 128, st, (const float*)dq, (const half*)d.Kc, (const half*)d.Vc, (const half*)d.Kb, (const half*)d.Vb, b.part, b.ml, (const DCtl*)dctl, maxctx, B);
        g_kid = 9; launch((dattn2_combine_t<D_NH, D_CAUSAL, D_SW>), dim3(D_NH, B), 128, st, (const float*)b.part, (const float*)b.ml, xb4, (const DCtl*)dctl, B);
        gemvb(B, xb4, D_QD, {bseg(d.o, ao, D_H, 0)}, st);
        g_kid = 9; launch(dconv<Dd, 1>, B, D_NT, st, (const float*)ao, (const float*)d.cbase, (const float*)dyn, (const float*)dx, xr, (uint16_t*)nullptr);
        g_kid = 9; launch(rms_bf_f<Dd>, B, D_NT, st, (const float*)xr, (const float*)d.post, nf, xb5, eps);
        gemvb(B, xb5, D_H, {bseg(d.mkp, dyn, D_DYN, 0)}, st);
        g_kid = 9; launch(dconv<Dd, 0>, B, D_NT, st, (const float*)nf, (const float*)d.mbase, (const float*)dyn, (const float*)nullptr, (float*)nullptr, xb5);
        gemvb(B, xb5, D_H, {bseg(d.gate, g1, D_FF, 0), bseg(d.up, g2, D_FF, 0)}, st);
        g_kid = 9; launch(silu_bfrag<Dd>, dim3(B, D_FF / 128), 128, st, (const float*)g1, (const float*)g2, xb17);
        gemvb(B, xb17, D_FF, {bseg(d.down, ao, D_H, 0)}, st);
        g_kid = 9; launch(dconv<Dd, 1>, B, D_NT, st, (const float*)ao, (const float*)d.mbase, (const float*)dyn, (const float*)xr, dx, (uint16_t*)nullptr);
      }
      if constexpr (D_H % 1024 == 0) { g_kid = 1; launch(rmsnorm_quant<D_H / 1024>, nprop, 1024, st, (const float*)(dx + D_H), (const float*)fnorm, b.xB, b.xsc, eps); }
      else { constexpr int NW = (D_H / 256 <= 32) ? (D_H / 256) : 16; g_kid = 1; launch(rmsnorm_quant_n<NW, (D_H / 32) / NW>, nprop, NW * 32, st, (const float*)(dx + D_H), (const float*)fnorm, b.xB, b.xsc, eps); }
    }
    const int Vlim = df_vlim_tr<Cfg, Mod>::get(m);
    gemv(nprop, b.xB, b.xsc, D_H, {mkseg(m.head, b.logits + m.V, m.V, 0)}, st);
    if (!sel) {
      g_kid = 7; launch(argmax1_strided, dim3(nprop, NB), 256, st, (const float*)(b.logits + m.V), Vlim, m.V, b.pb, NB);
      g_kid = 8; launch(argmax2, nprop, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0);
      g_kid = 9; launch(dflash_finish_from0, 1, 32, st, (const int*)b.out, b.ctl, dout, nprop);
    } else {
      float lscale = 1.f, lcap = 0.f; Cfg::logit_xform(m, lscale, lcap);
      g_kid = 9; launch(sel_hs<Dd>, dim3(nprop, 8), 1024, st, (const float*)(dx + D_H), (const float*)fnorm, (const float*)selW, selhs + 256, eps);
      g_kid = 9; launch(sel_top16_part, dim3(nprop, SELSH), 512, st, (const float*)b.logits, Vlim, m.V, selpv, selpi);
      g_kid = 9; launch(sel_top16_merge, nprop, 512, st, (const float*)selpv, (const int*)selpi, selcand, selcandv);
      g_kid = 9; launch(sel_chain, 1, 512, st, (const int*)selcand, (const float*)selcandv, (const float*)selhs, (const uint16_t*)selPred, (const uint16_t*)selSucc, b.ctl, dout, selstat, nprop, lscale, lcap);
    }
  }

  cudaGraphExec_t make(std::function<void()> fn, cudaStream_t st) {
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal)); fn();
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr)); return ex;
  }
  void ctx_update(Eng& e, int ctx_pos0, int c) {
    set_ctl(e.st, ctx_pos0, c, 0, 0, 0);
    const int cb = bucket(c);
    if (!ctxg.count(cb)) ctxg[cb] = make([&] { enqueue_ctx(e, cb, e.st); }, e.st);
    CK(cudaGraphLaunch(ctxg[cb], e.st));
  }
  void run_block(Eng& e, int start, int anchor, int B_run = -1) {
    const int B = (B_run > 0) ? B_run : blk;
    set_ctl(e.st, 0, 0, start, start, anchor);
    if (!blkg) blkgs.clear();
    if (B == blk) {
      if (!blkg) blkg = make([&] { enqueue_block(e, B, e.st); }, e.st);
      CK(cudaGraphLaunch(blkg, e.st));
    } else {
      if (!blkgs.count(B)) blkgs[B] = make([&] { enqueue_block(e, B, e.st); }, e.st);
      CK(cudaGraphLaunch(blkgs[B], e.st));
    }
  }
};
