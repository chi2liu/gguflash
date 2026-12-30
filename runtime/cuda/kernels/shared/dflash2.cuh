#pragma once
// DFlash2 draft network (block-parallel, bf16 or int8 Q8_0 tensor-core path, dynamic 2-tap channel-group convolutions), shared by qwen35, qwen35moe, and muse_glimmer.
struct DraftDims27  { static constexpr int D_H = 5120, D_FF = 17408, D_DL = 5, D_NTAP = 5, D_BLK = 8; };   // 5 layers, taps of layers 5,19,33,47,61
struct DraftDimsMoe { static constexpr int D_H = 2048, D_FF = 6144,  D_DL = 6, D_NTAP = 8, D_BLK = 8; };   // 6 layers, taps of layers 1,6,11,16,22,27,32,37
#define DRAFT_NT(Dd) ((Dd::D_H % 1024 == 0) ? 1024 : ((Dd::D_H % 512 == 0) ? 512 : 256))
#define DRAFT_QNW(Dd) (((Dd::D_H / 128) <= 20) ? (Dd::D_H / 128) : ((Dd::D_H / 128) / 2))
#define DRAFT_QF4(Dd) ((Dd::D_H / 128) / DRAFT_QNW(Dd))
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
  constexpr int D_H = Dd::D_H, D_H4 = D_H / 4, QNW = DRAFT_QNW(Dd), QF4 = DRAFT_QF4(Dd), NG = D_H / 32;
  const int tid = threadIdx.x, r = blockIdx.x, warp = tid >> 5, lane = tid & 31, s4 = lane >> 3, l8 = lane & 7;
  pdl_trigger();
  const float4* w4 = (const float4*)w;
  float4 wv[QF4];
#pragma unroll
  for (int i = 0; i < QF4; i++) { const int grp = (warp * QF4 + i) * 4 + s4; wv[i] = w4[grp * 8 + l8]; }
  pdl_wait();
  const float4* x4 = (const float4*)x + (size_t)r * D_H4;
  float4* nf4 = (float4*)nf + (size_t)r * D_H4;
  float4 v[QF4]; float ss = 0.f;
#pragma unroll
  for (int i = 0; i < QF4; i++) {
    const int grp = (warp * QF4 + i) * 4 + s4;
    float4 xi = x4[grp * 8 + l8]; v[i] = xi;
    ss += xi.x * xi.x + xi.y * xi.y + xi.z * xi.z + xi.w * xi.w;
  }
  ss = warp_sum(ss);
  __shared__ float red[QNW];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(lane < QNW ? red[lane] : 0.f) / (float)D_H + eps);
#pragma unroll
  for (int i = 0; i < QF4; i++) {
    const int grp = (warp * QF4 + i) * 4 + s4, c4 = grp * 8 + l8;
    float4 o = make_float4(v[i].x * rs * wv[i].x, v[i].y * rs * wv[i].y, v[i].z * rs * wv[i].z, v[i].w * rs * wv[i].w);
    nf4[c4] = o;
    quant_store4(o, r, grp, NG, dB, dsc, l8);
  }
}

template <class Dd>
__global__ void __launch_bounds__(64) dconv0_q8(const float* in, const float* base, const float* dyn, int8_t* dB, float2* dsc) {
  constexpr int D_H = Dd::D_H, D_H4 = D_H / 4, D_DYN = 4 * (D_H / 16), NG = D_H / 32;
  pdl_trigger();
  const int r = blockIdx.x, sub = threadIdx.x >> 3, l8 = threadIdx.x & 7, grp = blockIdx.y * 8 + sub;
  if (grp >= NG) { pdl_wait(); return; }
  const int c4 = grp * 8 + l8, d16 = (grp << 1) + (l8 >> 2);
  const float4* b4 = (const float4*)base;
  const float4 w0 = b4[c4];
  const float4 w1 = r > 0 ? b4[D_H4 + c4] : make_float4(0.f, 0.f, 0.f, 0.f);
  pdl_wait();
  const float4* in4 = (const float4*)in;
  const float4 x0 = in4[(size_t)r * D_H4 + c4];
  const float4 x1 = r > 0 ? in4[(size_t)(r - 1) * D_H4 + c4] : make_float4(0.f, 0.f, 0.f, 0.f);
  const float dy0 = dyn[r * D_DYN + d16];
  const float dy1 = r > 0 ? dyn[r * D_DYN + (D_H / 16) + d16] : 0.f;
  float4 o = make_float4(x0.x * (w0.x + dy0), x0.y * (w0.y + dy0), x0.z * (w0.z + dy0), x0.w * (w0.w + dy0));
  if (r > 0) { o.x += x1.x * (w1.x + dy1); o.y += x1.y * (w1.y + dy1); o.z += x1.z * (w1.z + dy1); o.w += x1.w * (w1.w + dy1); }
  quant_store4(o, r, grp, NG, dB, dsc, l8);
}

// Fused Split-K reduce (SK>=1) + dconv<FIN=1> + residual + next RMSNorm + Q8_1 quant (float4 + quant_store4).
template <class Dd, int SK = 1>
__global__ void __launch_bounds__(DRAFT_QNW(Dd) * 32) dconv1_rms_q8_f(
    const float* in, const float* base, const float* dyn, const float* res, float* outf,
    const float* next_w, float* nf, int8_t* dB, float2* dsc, float eps, int row_shift, int B_sk = 0) {
  constexpr int D_H = Dd::D_H, D_H4 = D_H / 4, D_DYN = 4 * (D_H / 16), QNW = DRAFT_QNW(Dd), QF4 = DRAFT_QF4(Dd), NG = D_H / 32;
  pdl_trigger();
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, s4 = lane >> 3, l8 = lane & 7;
  const float4* w4 = (const float4*)next_w; const float4* r4 = (const float4*)res + (size_t)r * D_H4; const float4* b4 = (const float4*)base;
  float4 wv[QF4], rv[QF4], b0v[QF4], b1v[QF4];
#pragma unroll
  for (int i = 0; i < QF4; i++) {
    const int grp = (warp * QF4 + i) * 4 + s4, c4 = grp * 8 + l8, d16 = (grp << 1) + (l8 >> 2);
    if (next_w) wv[i] = w4[c4];
    rv[i] = r4[c4];
    const float dy0 = dyn[r * D_DYN + 2 * (D_H / 16) + d16];
    const float4 bb0 = b4[2 * D_H4 + c4];
    b0v[i] = make_float4(bb0.x + dy0, bb0.y + dy0, bb0.z + dy0, bb0.w + dy0);
    if (r > 0) {
      const float dy1 = dyn[r * D_DYN + 3 * (D_H / 16) + d16];
      const float4 bb1 = b4[3 * D_H4 + c4];
      b1v[i] = make_float4(bb1.x + dy1, bb1.y + dy1, bb1.z + dy1, bb1.w + dy1);
    } else b1v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  pdl_wait();
  const float4* in4 = (const float4*)in; float4* out4 = (float4*)outf + (size_t)r * D_H4;
  float4 xv[QF4]; float ss = 0.f;
#pragma unroll
  for (int i = 0; i < QF4; i++) {
    const int grp = (warp * QF4 + i) * 4 + s4, c4 = grp * 8 + l8;
    float4 in0 = make_float4(0.f, 0.f, 0.f, 0.f), in1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (SK == 1) {
      in0 = in4[(size_t)r * D_H4 + c4];
      if (r > 0) in1 = in4[(size_t)(r - 1) * D_H4 + c4];
    } else {
#pragma unroll
      for (int sk = 0; sk < SK; sk++) {
        const float4 t0 = in4[((size_t)sk * B_sk + r) * D_H4 + c4];
        in0.x += t0.x; in0.y += t0.y; in0.z += t0.z; in0.w += t0.w;
        if (r > 0) {
          const float4 t1 = in4[((size_t)sk * B_sk + (r - 1)) * D_H4 + c4];
          in1.x += t1.x; in1.y += t1.y; in1.z += t1.z; in1.w += t1.w;
        }
      }
    }
    float4 v = make_float4(
      in0.x * b0v[i].x + in1.x * b1v[i].x + rv[i].x,
      in0.y * b0v[i].y + in1.y * b1v[i].y + rv[i].y,
      in0.z * b0v[i].z + in1.z * b1v[i].z + rv[i].z,
      in0.w * b0v[i].w + in1.w * b1v[i].w + rv[i].w);
    out4[c4] = v;
    xv[i] = v;
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  if (!next_w || r < row_shift) return;
  ss = warp_sum(ss);
  __shared__ float red[QNW];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(lane < QNW ? red[lane] : 0.f) / (float)D_H + eps);
  const int qr = r - row_shift;
  float4* nf4 = nf ? ((float4*)nf + (size_t)r * D_H4) : nullptr;
#pragma unroll
  for (int i = 0; i < QF4; i++) {
    const int grp = (warp * QF4 + i) * 4 + s4, c4 = grp * 8 + l8;
    float4 o = make_float4(xv[i].x * rs * wv[i].x, xv[i].y * rs * wv[i].y, xv[i].z * rs * wv[i].z, xv[i].w * rs * wv[i].w);
    if (nf4) nf4[c4] = o;
    quant_store4(o, qr, grp, NG, dB, dsc, l8);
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
// Batched FP16 sel_hs: reads 2.6 MB selW_h ONCE across all nprop rows using pre-normalized nf (15-30x less HBM3!).
template <class Dd, int NR>
__global__ void __launch_bounds__(64) sel_hs_h16(const float* __restrict__ nf, const half* __restrict__ Wh, float* __restrict__ hs) {
  DRAFT_DIMS(Dd);
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int o = blockIdx.x * 2 + warp;
  const uint4* w8 = (const uint4*)(Wh + (size_t)o * D_H);
  float acc[NR];
#pragma unroll
  for (int r = 0; r < NR; r++) acc[r] = 0.f;
  uint4 wn = ld_cs_u4(w8 + lane);
  pdl_wait();
  const int nstep = D_H >> 8; // D_H / (32 * 8)
  for (int st = 0; st < nstep; st++) {
    const uint4 wv = wn;
    if (st + 1 < nstep) wn = ld_cs_u4(w8 + (st + 1) * 32 + lane);
    const float2 f0 = __half22float2(*(const half2*)&wv.x);
    const float2 f1 = __half22float2(*(const half2*)&wv.y);
    const float2 f2 = __half22float2(*(const half2*)&wv.z);
    const float2 f3 = __half22float2(*(const half2*)&wv.w);
    const int d4 = (st * 32 + lane) * 2;
#pragma unroll
    for (int r = 0; r < NR; r++) {
      const float4* xr = (const float4*)(nf + (size_t)(r + 1) * D_H);
      const float4 x0 = xr[d4], x1 = xr[d4 + 1];
      acc[r] = fmaf(x0.x, f0.x, fmaf(x0.y, f0.y, fmaf(x0.z, f1.x, fmaf(x0.w, f1.y,
               fmaf(x1.x, f2.x, fmaf(x1.y, f2.y, fmaf(x1.z, f3.x, fmaf(x1.w, f3.y, acc[r]))))))));
    }
  }
#pragma unroll
  for (int r = 0; r < NR; r++) {
    const float v = warp_sum(acc[r]);
    if (lane == 0) hs[r * 256 + o] = bf16_round_f(v);
  }
}


// Single-pass register-cached top-16 logits per shard: float4 coalesced read + 1-winning-warp incremental update (bit-exact).
static constexpr int SELSH = 32;
__global__ void __launch_bounds__(512) sel_top16_part(const float* logits, int Vlim, int Vstride, float* pv, int* pi) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x + 1, sh = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int lo = (int)((long long)Vlim * sh / SELSH), hi = (int)((long long)Vlim * (sh + 1) / SELSH);
  const float* L = logits + (size_t)r * Vstride;
  __shared__ float wv[16]; __shared__ int wi[16]; __shared__ int win_i, win_w, win_tid;
  float lv[16]; int li[16];
  float bv = -INFINITY; int bi = 0x7fffffff;
  if (((lo | hi | Vstride) & 3) == 0) {
    const float4* L4 = (const float4*)(L + lo);
    const int n4 = (hi - lo) >> 2;
#pragma unroll
    for (int m = 0; m < 4; m++) {
      const int j4 = tid + m * 512;
      const float4 f = (j4 < n4) ? L4[j4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
      const int bidx = lo + (j4 << 2);
      const float vs[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int idx = bidx + q;
        lv[m * 4 + q] = vs[q]; li[m * 4 + q] = idx;
        if (j4 < n4 && better(vs[q], idx, bv, bi)) { bv = vs[q]; bi = idx; }
      }
    }
  } else {
#pragma unroll
    for (int m = 0; m < 16; m++) {
      const int idx = lo + tid + m * 512;
      const float v = (idx < hi) ? L[idx] : -INFINITY;
      lv[m] = v; li[m] = idx;
      if (idx < hi && better(v, idx, bv, bi)) { bv = v; bi = idx; }
    }
  }
  {
    float v = bv; int i = bi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, i, o); if (better(ov, oi, v, i)) { v = ov; i = oi; } }
    if (lane == 0) { wv[warp] = v; wi[warp] = i; }
  }
  __syncthreads();
  for (int k = 0; k < 16; k++) {
    if (warp == 0) {
      float v2 = (lane < 16) ? wv[lane] : -INFINITY;
      int i2 = (lane < 16) ? wi[lane] : 0x7fffffff;
      int w2 = lane;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v2, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i2, o);
        const int ow = __shfl_xor_sync(0xffffffffu, w2, o);
        if (better(ov, oi, v2, i2)) { v2 = ov; i2 = oi; w2 = ow; }
      }
      if (lane == 0) {
        win_i = i2; win_w = w2;
        win_tid = (((lo | hi | Vstride) & 3) == 0) ? (((i2 - lo) >> 2) & 511) : ((i2 - lo) & 511);
        pv[((size_t)r * SELSH + sh) * 16 + k] = v2; pi[((size_t)r * SELSH + sh) * 16 + k] = i2;
      }
    }
    __syncthreads();
    if (k + 1 < 16) {
      if (warp == win_w) {
        if (tid == win_tid) {
          bv = -INFINITY; bi = 0x7fffffff;
#pragma unroll
          for (int m = 0; m < 16; m++) {
            if (li[m] == win_i) lv[m] = -INFINITY;
            if (li[m] < hi && lv[m] > -INFINITY && better(lv[m], li[m], bv, bi)) { bv = lv[m]; bi = li[m]; }
          }
        }
        float v = bv; int i = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, i, o); if (better(ov, oi, v, i)) { v = ov; i = oi; } }
        if (lane == 0) { wv[warp] = v; wi[warp] = i; }
      }
      __syncthreads();
    }
  }
}

// 1-warp (32-lane) 32-way sorted merge: zero SMEM, zero __syncthreads(), ~1 us (30x faster, bit-exact).
__global__ void __launch_bounds__(32) sel_top16_merge(const float* pv, const int* pi, int* cand, float* candv) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x + 1, lane = threadIdx.x;
  const size_t base = ((size_t)r * SELSH + lane) * 16;
  int ptr = 0;
  float v = pv[base]; int idx = pi[base];
#pragma unroll
  for (int k = 0; k < 16; k++) {
    float bv = v; int bi = idx; int bw = lane;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      const int ow = __shfl_xor_sync(0xffffffffu, bw, o);
      if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; bw = ow; }
    }
    if (lane == 0) { cand[r * 16 + k] = bi; candv[r * 16 + k] = bv; }
    if (lane == bw) {
      ptr++;
      if (ptr < 16) { v = pv[base + ptr]; idx = pi[base + ptr]; }
      else          { v = -INFINITY; idx = 0x7fffffff; }
    }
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

// High-precision load-time Q4_K / Q5_K quantization from BF16 draft tiles (uses full 8-bit meta scale/min precision).
static Mat qk_from_bf16_tiles(const uint16_t* wp, int N, int K, bool is_q5) {
  Mat m{}; m.fmt = is_q5 ? F_Q5K : F_Q4K; m.N = N; m.K = K;
  const int nt = N / 16, nsb = K / 256, S = K / 16, QMAX = is_q5 ? 31 : 15;
  std::vector<uint32_t> qs((size_t)nt * nsb * 4 * 32 * 4, 0);
  std::vector<uint32_t> qhp(is_q5 ? (size_t)nt * nsb * 4 * 32 : 1, 0);
  std::vector<uint8_t> meta((size_t)nt * nsb * 16 * 16, 0);
  std::vector<uint16_t> dd((size_t)nt * nsb * 16 * 2, 0);
#pragma omp parallel for schedule(static)
  for (int tl = 0; tl < nt; tl++) {
    for (int sb = 0; sb < nsb; sb++) {
      const size_t base = (size_t)tl * nsb + sb;
      float r256[16][256];
      for (int grp = 0; grp < 8; grp++) {
        for (int sp = 0; sp < 2; sp++) {
          const int s = (sb * 8 + grp) * 2 + sp;
          for (int g = 0; g < 8; g++) for (int t4 = 0; t4 < 4; t4++) for (int kh = 0; kh < 2; kh++) for (int rs = 0; rs < 2; rs++) for (int e = 0; e < 2; e++) {
            const uint16_t bits = wp[(((((size_t)tl * S + s) * 8 + g) * 4 + t4) * 2 + kh) * 4 + rs * 2 + e];
            const uint32_t u32 = (uint32_t)bits << 16;
            float val; memcpy(&val, &u32, 4);
            r256[rs * 8 + g][grp * 32 + sp * 16 + kh * 8 + t4 * 2 + e] = val;
          }
        }
      }
      uint8_t q[16][256];
      for (int mi = 0; mi < 16; mi++) {
        float scf[8], mnf[8], max_sc = 0.f, max_mn = 0.f;
        for (int j = 0; j < 8; j++) {
          float lo = 0.f, hi = 0.f;
          for (int c = 0; c < 32; c++) { float v = r256[mi][j * 32 + c]; if (v < lo) lo = v; if (v > hi) hi = v; }
          mnf[j] = -lo; scf[j] = (hi - lo) / (float)QMAX;
          if (scf[j] > max_sc) max_sc = scf[j];
          if (mnf[j] > max_mn) max_mn = mnf[j];
        }
        const __half dh_v = __float2half(max_sc / 255.f), dm_v = __float2half(max_mn / 255.f);
        const float df = __half2float(dh_v), dmf = __half2float(dm_v);
        memcpy(&dd[(base * 16 + mi) * 2 + 0], &dh_v, 2);
        memcpy(&dd[(base * 16 + mi) * 2 + 1], &dm_v, 2);
        for (int j = 0; j < 8; j++) {
          int isc = df > 0.f ? (int)lrintf(scf[j] / df) : 0; isc = isc < 0 ? 0 : (isc > 255 ? 255 : isc);
          int imn = dmf > 0.f ? (int)lrintf(mnf[j] / dmf) : 0; imn = imn < 0 ? 0 : (imn > 255 ? 255 : imn);
          meta[(base * 16 + mi) * 16 + j] = (uint8_t)isc;
          meta[(base * 16 + mi) * 16 + 8 + j] = (uint8_t)imn;
          const float Af = df * (float)isc, Bf = dmf * (float)imn, inv = Af > 0.f ? (1.f / Af) : 0.f;
          for (int c = 0; c < 32; c++) {
            int qi = (int)lrintf((r256[mi][j * 32 + c] + Bf) * inv);
            q[mi][j * 32 + c] = (uint8_t)(qi < 0 ? 0 : (qi > QMAX ? QMAX : qi));
          }
        }
      }
      // Pack into GPU Q4_K / Q5_K tile layout matching repack_native(12/13)
      for (int k = 0; k < 4; k++) for (int lane = 0; lane < 32; lane++) {
        const int gg = lane >> 2, t4 = lane & 3;
        uint32_t* o = &qs[((base * 4 + k) * 32 + lane) * 4];
        auto pack4 = [&](int row, int kh) -> uint32_t {
          uint32_t w = 0;
          for (int i = 0; i < 4; i++) {
            int c0 = (2 * k) * 32 + kh * 16 + t4 * 4 + i;
            int c1 = (2 * k + 1) * 32 + kh * 16 + t4 * 4 + i;
            uint8_t b = (uint8_t)((q[row][c0] & 0xF) | ((q[row][c1] & 0xF) << 4));
            w |= (uint32_t)b << (8 * i);
          }
          return w;
        };
        o[0] = pack4(gg, 0); o[1] = pack4(gg, 1); o[2] = pack4(gg + 8, 0); o[3] = pack4(gg + 8, 1);
        if (is_q5) {
          uint32_t bits = 0;
          for (int hl = 0; hl < 2; hl++) for (int rs = 0; rs < 2; rs++) for (int kh = 0; kh < 2; kh++) {
            const int row = gg + 8 * rs;
            uint32_t nib = 0;
            for (int i = 0; i < 4; i++) nib |= (uint32_t)((q[row][(2 * k + hl) * 32 + kh * 16 + t4 * 4 + i] >> 4) & 1) << i;
            bits |= nib << (4 * (hl * 4 + rs * 2 + kh));
          }
          qhp[(base * 4 + k) * 32 + lane] = bits;
        }
      }
    }
  }
  m.p[0] = dev_upload(qs.data(), qs.size() * 4);
  m.p[1] = dev_upload(meta.data(), meta.size());
  m.p[2] = dev_upload(dd.data(), dd.size() * 2);
  if (is_q5) m.p[3] = dev_upload(qhp.data(), qhp.size() * 4);
  return m;
}

// Fast (<5ms) GPU-side Q6_K -> Q4_K (8-bit meta scales) converter for draft-only lm_head.
__global__ void __launch_bounds__(256) q6k_to_q4k_gpu(
    const uint4* ql, const uint2* qh, const uint4* scp, const half* dp,
    uint32_t* o_qs, uint8_t* o_meta, uint16_t* o_dd, int nsb) {
  const int tile = blockIdx.x, sb = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t base = (size_t)tile * nsb + sb;
  __shared__ float r256[16][256];
  __shared__ uint8_t qsh[16][256];
  if (warp == 0) {
    const int g = lane >> 2, t4 = lane & 3;
    const uint4 sG = scp[base * 16 + g], sG8 = scp[base * 16 + g + 8];
    const float dG = __half2float(dp[base * 16 + g]), dG8 = __half2float(dp[base * 16 + g + 8]);
    for (int q4 = 0; q4 < 4; q4++) {
      const uint4 W = ql[(base * 4 + q4) * 32 + lane];
      const uint2 H = qh[(base * 4 + q4) * 32 + lane];
      for (int u = 0; u < 4; u++) {
        const int st = q4 * 4 + u;
        for (int rs = 0; rs < 2; rs++) {
          const uint32_t a = rs ? unpack6(u, W.z, W.w, H.y) : unpack6(u, W.x, W.y, H.x);
          const float R = (rs ? dG8 : dG) * (float)(int8_t)sel_byte(rs ? sG8 : sG, st);
          float* dst = &r256[g + 8 * rs][st * 16 + t4 * 4];
          dst[0] = R * (float)(int8_t)(a);
          dst[1] = R * (float)(int8_t)(a >> 8);
          dst[2] = R * (float)(int8_t)(a >> 16);
          dst[3] = R * (float)(int8_t)(a >> 24);
        }
      }
    }
  }
  __syncthreads();
  for (int rw = 0; rw < 2; rw++) {
    const int mi = warp * 2 + rw;
    float scf[8], mnf[8], max_sc = 0.f, max_mn = 0.f;
    for (int j = 0; j < 8; j++) {
      float v = r256[mi][j * 32 + lane];
      float lo = fminf(0.f, v), hi = fmaxf(0.f, v);
      for (int off = 16; off > 0; off >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, off));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, off));
      }
      mnf[j] = -lo; scf[j] = (hi - lo) * (1.f / 15.f);
      if (scf[j] > max_sc) max_sc = scf[j];
      if (mnf[j] > max_mn) max_mn = mnf[j];
    }
    const __half dh_v = __float2half(max_sc * (1.f / 255.f)), dm_v = __float2half(max_mn * (1.f / 255.f));
    const float df = __half2float(dh_v), dmf = __half2float(dm_v);
    if (lane == 0) {
      o_dd[(base * 16 + mi) * 2 + 0] = *(const uint16_t*)&dh_v;
      o_dd[(base * 16 + mi) * 2 + 1] = *(const uint16_t*)&dm_v;
    }
    for (int j = 0; j < 8; j++) {
      int isc = df > 0.f ? __float2int_rn(scf[j] / df) : 0; isc = isc < 0 ? 0 : (isc > 255 ? 255 : isc);
      int imn = dmf > 0.f ? __float2int_rn(mnf[j] / dmf) : 0; imn = imn < 0 ? 0 : (imn > 255 ? 255 : imn);
      if (lane == 0) {
        o_meta[(base * 16 + mi) * 16 + j] = (uint8_t)isc;
        o_meta[(base * 16 + mi) * 16 + 8 + j] = (uint8_t)imn;
      }
      const float Af = df * (float)isc, Bf = dmf * (float)imn, inv = Af > 0.f ? (1.f / Af) : 0.f;
      int qi = __float2int_rn((r256[mi][j * 32 + lane] + Bf) * inv);
      qsh[mi][j * 32 + lane] = (uint8_t)(qi < 0 ? 0 : (qi > 15 ? 15 : qi));
    }
  }
  __syncthreads();
  if (warp < 4) {
    const int k = warp, gg = lane >> 2, t4 = lane & 3;
    uint32_t* o = &o_qs[((base * 4 + k) * 32 + lane) * 4];
    auto pack4 = [&](int row, int kh) -> uint32_t {
      uint32_t w = 0;
      for (int i = 0; i < 4; i++) {
        int c0 = (2 * k) * 32 + kh * 16 + t4 * 4 + i;
        int c1 = (2 * k + 1) * 32 + kh * 16 + t4 * 4 + i;
        uint8_t b = (uint8_t)((qsh[row][c0] & 0xF) | ((qsh[row][c1] & 0xF) << 4));
        w |= (uint32_t)b << (8 * i);
      }
      return w;
    };
    o[0] = pack4(gg, 0); o[1] = pack4(gg, 1); o[2] = pack4(gg + 8, 0); o[3] = pack4(gg + 8, 1);
  }
}

static Mat q4k_from_q6k_mat(const Mat& src) {
  Mat dst{}; dst.fmt = F_Q4K; dst.N = src.N; dst.K = src.K;
  const int nt = src.N / 16, nsb = src.K / 256;
  CK(cudaMalloc(&dst.p[0], (size_t)nt * nsb * 4 * 32 * 4 * sizeof(uint32_t)));
  CK(cudaMalloc(&dst.p[1], (size_t)nt * nsb * 16 * 16));
  CK(cudaMalloc(&dst.p[2], (size_t)nt * nsb * 16 * 2 * sizeof(uint16_t)));
  q6k_to_q4k_gpu<<<dim3(nt, nsb), 256>>>(
      (const uint4*)src.p[0], (const uint2*)src.p[1], (const uint4*)src.p[2], (const half*)src.p[3],
      (uint32_t*)dst.p[0], (uint8_t*)dst.p[1], (uint16_t*)dst.p[2], nsb);
  CK(cudaDeviceSynchronize());
  return dst;
}

// Fast (<3ms) GPU-side Q8_0 -> Q4_K (8-bit meta scales) converter for draft-only lm_head.
__global__ void __launch_bounds__(256) q80_to_q4k_gpu(
    const uint4* wq, const uint4* dp,
    uint32_t* o_qs, uint8_t* o_meta, uint16_t* o_dd, int nsb) {
  const int tile = blockIdx.x, sb = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t base = (size_t)tile * nsb + sb;
  __shared__ float r256[16][256];
  __shared__ uint8_t qsh[16][256];
  if (warp == 0) {
    const int g = lane >> 2, t4 = lane & 3;
    const uint4 dAv = dp[base * 16 + g], dBv = dp[base * 16 + g + 8];
    const uint32_t dA4[4] = {dAv.x, dAv.y, dAv.z, dAv.w}, dB4[4] = {dBv.x, dBv.y, dBv.z, dBv.w};
    for (int j = 0; j < 8; j++) {
      const uint4 W = wq[(base * 8 + j) * 32 + lane];
      for (int rs = 0; rs < 2; rs++) {
        const uint32_t* d4 = rs ? dB4 : dA4;
        const float d = __half2float(__ushort_as_half((unsigned short)(d4[j >> 1] >> ((j & 1) * 16))));
        for (int kh = 0; kh < 2; kh++) {
          const uint32_t word = rs ? (kh ? W.w : W.z) : (kh ? W.y : W.x);
          float* dst = &r256[g + 8 * rs][j * 32 + kh * 16 + t4 * 4];
          dst[0] = d * (float)(int8_t)(word);
          dst[1] = d * (float)(int8_t)(word >> 8);
          dst[2] = d * (float)(int8_t)(word >> 16);
          dst[3] = d * (float)(int8_t)(word >> 24);
        }
      }
    }
  }
  __syncthreads();
  for (int rw = 0; rw < 2; rw++) {
    const int mi = warp * 2 + rw;
    float scf[8], mnf[8], max_sc = 0.f, max_mn = 0.f;
    for (int j = 0; j < 8; j++) {
      float v = r256[mi][j * 32 + lane];
      float lo = fminf(0.f, v), hi = fmaxf(0.f, v);
      for (int off = 16; off > 0; off >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, off));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, off));
      }
      mnf[j] = -lo; scf[j] = (hi - lo) * (1.f / 15.f);
      if (scf[j] > max_sc) max_sc = scf[j];
      if (mnf[j] > max_mn) max_mn = mnf[j];
    }
    const __half dh_v = __float2half(max_sc * (1.f / 255.f)), dm_v = __float2half(max_mn * (1.f / 255.f));
    const float df = __half2float(dh_v), dmf = __half2float(dm_v);
    if (lane == 0) {
      o_dd[(base * 16 + mi) * 2 + 0] = *(const uint16_t*)&dh_v;
      o_dd[(base * 16 + mi) * 2 + 1] = *(const uint16_t*)&dm_v;
    }
    for (int j = 0; j < 8; j++) {
      int isc = df > 0.f ? __float2int_rn(scf[j] / df) : 0; isc = isc < 0 ? 0 : (isc > 255 ? 255 : isc);
      int imn = dmf > 0.f ? __float2int_rn(mnf[j] / dmf) : 0; imn = imn < 0 ? 0 : (imn > 255 ? 255 : imn);
      if (lane == 0) {
        o_meta[(base * 16 + mi) * 16 + j] = (uint8_t)isc;
        o_meta[(base * 16 + mi) * 16 + 8 + j] = (uint8_t)imn;
      }
      const float Af = df * (float)isc, Bf = dmf * (float)imn, inv = Af > 0.f ? (1.f / Af) : 0.f;
      int qi = __float2int_rn((r256[mi][j * 32 + lane] + Bf) * inv);
      qsh[mi][j * 32 + lane] = (uint8_t)(qi < 0 ? 0 : (qi > 15 ? 15 : qi));
    }
  }
  __syncthreads();
  if (warp < 4) {
    const int k = warp, gg = lane >> 2, t4 = lane & 3;
    uint32_t* o = &o_qs[((base * 4 + k) * 32 + lane) * 4];
    auto pack4 = [&](int row, int kh) -> uint32_t {
      uint32_t w = 0;
      for (int i = 0; i < 4; i++) {
        int c0 = (2 * k) * 32 + kh * 16 + t4 * 4 + i;
        int c1 = (2 * k + 1) * 32 + kh * 16 + t4 * 4 + i;
        uint8_t b = (uint8_t)((qsh[row][c0] & 0xF) | ((qsh[row][c1] & 0xF) << 4));
        w |= (uint32_t)b << (8 * i);
      }
      return w;
    };
    o[0] = pack4(gg, 0); o[1] = pack4(gg, 1); o[2] = pack4(gg + 8, 0); o[3] = pack4(gg + 8, 1);
  }
}
static Mat q4k_from_q80_mat(const Mat& src) {
  Mat dst{}; dst.fmt = F_Q4K; dst.N = src.N; dst.K = src.K;
  const int nt = src.N / 16, nsb = src.K / 256;
  CK(cudaMalloc(&dst.p[0], (size_t)nt * nsb * 4 * 32 * 4 * sizeof(uint32_t)));
  CK(cudaMalloc(&dst.p[1], (size_t)nt * nsb * 16 * 16));
  CK(cudaMalloc(&dst.p[2], (size_t)nt * nsb * 16 * 2 * sizeof(uint16_t)));
  q80_to_q4k_gpu<<<dim3(nt, nsb), 256>>>(
      (const uint4*)src.p[0], (const uint4*)src.p[1],
      (uint32_t*)dst.p[0], (uint8_t*)dst.p[1], (uint16_t*)dst.p[2], nsb);
  CK(cudaDeviceSynchronize());
  return dst;
}

// Generic lossless confidence-adaptive verification width kernel for DFlash2 selector chains.
__global__ void __launch_bounds__(512) df_adaptive_kv(
    const int* __restrict__ cand, const float* __restrict__ candv, const float* __restrict__ hs,
    const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ,
    Ctl* __restrict__ tctl, const int* __restrict__ dout, int* __restrict__ kv_out,
    int nprop, int kv_min, float tau, float lscale, float softcap) {
  pdl_trigger(); pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float w[256];
  __shared__ float sc[16];
  __shared__ int s_stop;
  if (tid == 0) s_stop = 1 + nprop;
  float cum = 1.f;
  for (int p = 0; p < nprop; p++) {
    const int r = p + 1;
    const int utok = (p == 0) ? tctl->tok[0] : dout[p - 1];
    __syncthreads();
    if (tid < 256) w[tid] = bf16_bits_f(pred[(size_t)utok * 256 + tid]) * hs[r * 256 + tid];
    __syncthreads();
    const int tokc = cand[r * 16 + warp];
    float a = 0.f;
    for (int d = lane; d < 256; d += 32) a += w[d] * bf16_bits_f(succ[(size_t)tokc * 256 + d]);
    a = warp_sum(a);
    if (lane == 0) {
      float u = candv[r * 16 + warp] * lscale;
      float v = u + a;
      if (softcap > 0.f) v = softcap * tanhf(v / softcap);
      sc[warp] = v;
    }
    __syncthreads();
    if (tid == 0) {
      int best = 0;
      for (int c = 1; c < 16; c++) if (sc[c] > sc[best]) best = c;
      const float mx = sc[best];
      float se = 0.f;
      for (int c = 0; c < 16; c++) se += __expf(sc[c] - mx);
      const float prob = 1.f / se;
      cum *= prob;
      if (1 + p >= kv_min && cum < tau && s_stop == 1 + nprop) s_stop = 1 + p;
    }
    __syncthreads();
    if (s_stop <= 1 + p) break;
  }
  if (tid == 0) {
    const int kv = max(kv_min, min(1 + nprop, s_stop));
    tctl->nrows = kv;
    *kv_out = kv;
  }
}


// Zero-Extra-Draft-Cost Adaptive Multi-Fork Selector Tree Builder (R=16, STACK:0, ~6 us)
template <class TC>
__global__ void __launch_bounds__(512) sel_tree_build(
    const int* __restrict__ cand, const float* __restrict__ candv, const float* __restrict__ hs,
    const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ,
    Ctl* __restrict__ tctl, TC* __restrict__ tc, int* __restrict__ flag_out,
    float tree_thr, float lscale, float lcap) {
  pdl_trigger(); pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float w[256], sc[16], p_node[16];
  __shared__ int s_tok[16], s_par[16], s_dep[16];
  __shared__ float pool_p[96];
  __shared__ int pool_par[96], pool_dep[96], pool_tok[96];
  __shared__ int8_t s_ch[16][16], s_ch_cnt[16], s_sub[16], s_du[16], s_dci[16], s_dsl[16];
  __shared__ int pool_n, s_utok, s_step, s_do_tree, s_exp_r;
  if (tid == 0) {
    pool_n = 0; s_do_tree = 0;
    p_node[0] = 1.f;
    s_tok[0] = tctl->tok[0]; s_par[0] = -1; s_dep[0] = 0;
    for (int p = 0; p < 7; p++) {
      s_tok[1 + p] = tctl->tok[1 + p]; s_par[1 + p] = p; s_dep[1 + p] = 1 + p;
    }
  }
  __syncthreads();
  auto score_step = [&](int utok, int r) {
    __syncthreads();
    const int tokc = cand[r * 16 + warp];
    const uint4 s4 = ((const uint4*)(succ + (size_t)tokc * 256))[lane];
    if (tid < 32) {
      const uint4 p4 = ((const uint4*)(pred + (size_t)utok * 256))[tid];
      const float4 h0 = ((const float4*)(hs + r * 256))[tid * 2];
      const float4 h1 = ((const float4*)(hs + r * 256))[tid * 2 + 1];
      ((float4*)w)[tid * 2] = make_float4(__uint_as_float(p4.x << 16) * h0.x, __uint_as_float(p4.x & 0xFFFF0000u) * h0.y,
                                          __uint_as_float(p4.y << 16) * h0.z, __uint_as_float(p4.y & 0xFFFF0000u) * h0.w);
      ((float4*)w)[tid * 2 + 1] = make_float4(__uint_as_float(p4.z << 16) * h1.x, __uint_as_float(p4.z & 0xFFFF0000u) * h1.y,
                                              __uint_as_float(p4.w << 16) * h1.z, __uint_as_float(p4.w & 0xFFFF0000u) * h1.w);
    }
    __syncthreads();
    const float4 w0 = ((const float4*)w)[lane * 2], w1 = ((const float4*)w)[lane * 2 + 1];
    float a = fmaf(w0.x, __uint_as_float(s4.x << 16), fmaf(w0.y, __uint_as_float(s4.x & 0xFFFF0000u),
              fmaf(w0.z, __uint_as_float(s4.y << 16), fmaf(w0.w, __uint_as_float(s4.y & 0xFFFF0000u),
              fmaf(w1.x, __uint_as_float(s4.z << 16), fmaf(w1.y, __uint_as_float(s4.z & 0xFFFF0000u),
              fmaf(w1.z, __uint_as_float(s4.w << 16), w1.w * __uint_as_float(s4.w & 0xFFFF0000u))))))));
    a = warp_sum(a);
    if (lane == 0) {
      float u = candv[r * 16 + warp] * lscale;
      if (lcap > 0.f) u = lcap * tanhf(u / lcap);
      sc[warp] = u + a;
    }
    __syncthreads();
  };
  for (int p = 0; p < 7; p++) {
    const int r = p + 1;
    score_step(s_tok[p], r);
    if (tid == 0) {
      float mx = sc[0]; int best = 0;
      for (int c = 1; c < 16; c++) if (sc[c] > mx) { mx = sc[c]; best = c; }
      float se = 0.f;
      for (int c = 0; c < 16; c++) { sc[c] = __expf(sc[c] - mx); se += sc[c]; }
      const float inv = 1.f / se, pp = p_node[p];
      p_node[r] = pp * (sc[best] * inv);
      for (int c = 0; c < 16; c++) {
        if (c == best) continue;
        const float pr = pp * (sc[c] * inv);
        if (pr >= 0.015f && pool_n < 96) {
          pool_p[pool_n] = pr; pool_par[pool_n] = p; pool_dep[pool_n] = r; pool_tok[pool_n] = cand[r * 16 + c]; pool_n++;
        }
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    s_do_tree = (pool_n > 0 && tree_thr < 50.f) ? 1 : 0;
    if (!s_do_tree) { tc->use_tree = 0; tc->nrows = 8; *flag_out = 0; }
  }
  __syncthreads();
  if (!s_do_tree) return;
  for (int r = 8; r < 16; r++) {
    if (tid == 0) {
      int bi = -1; float bp = -1.f;
      for (int i = 0; i < pool_n; i++) if (pool_p[i] > bp) { bp = pool_p[i]; bi = i; }
      if (bi >= 0 && bp > 0.f) {
        s_tok[r] = pool_tok[bi]; s_par[r] = pool_par[bi]; s_dep[r] = pool_dep[bi]; p_node[r] = bp;
        pool_p[bi] = -1.f; s_utok = s_tok[r]; s_step = s_dep[r] + 1; s_exp_r = (s_step <= 7) ? 1 : 0;
      } else {
        s_tok[r] = cand[16 + (r - 8)]; s_par[r] = 0; s_dep[r] = 1; p_node[r] = 0.f; s_exp_r = 0;
      }
    }
    __syncthreads();
    if (s_exp_r) {
      score_step(s_utok, s_step);
      if (tid == 0) {
        float mx = sc[0];
        for (int c = 1; c < 16; c++) if (sc[c] > mx) mx = sc[c];
        float se = 0.f;
        for (int c = 0; c < 16; c++) { sc[c] = __expf(sc[c] - mx); se += sc[c]; }
        const float inv = 1.f / se, pp = p_node[r];
        unsigned um = 0u;
        for (int k = 0; k < 3; k++) {
          int bc = -1; float bv = 0.f;
          for (int c = 0; c < 16; c++) if (!(um & (1u << c)) && sc[c] > bv) { bv = sc[c]; bc = c; }
          if (bc < 0) break;
          um |= (1u << bc);
          const float pr = pp * (bv * inv);
          if (pr >= 0.01f && pool_n < 96) {
            pool_p[pool_n] = pr; pool_par[pool_n] = r; pool_dep[pool_n] = s_step; pool_tok[pool_n] = cand[s_step * 16 + bc]; pool_n++;
          }
        }
      }
      __syncthreads();
    }
  }
  if (tid == 0) {
    float e_chain = 1.f, e_bonus = 0.f;
    for (int r = 1; r < 8; r++) e_chain += p_node[r];
    for (int r = 8; r < 16; r++) e_bonus += p_node[r];
    if (e_bonus <= tree_thr * e_chain) { tc->use_tree = 0; tc->nrows = 8; *flag_out = 0; return; }
    const int pos0 = tctl->pos0, seq0 = tctl->seq0;
    tc->pos0 = pos0; tc->seq0 = seq0; tc->nrows = 16; tc->use_tree = 1;
    tctl->batched = 1; tctl->nrows = 16;
    for (int r = 0; r < 16; r++) {
      tc->tok[r] = s_tok[r]; tc->parent[r] = (int8_t)s_par[r]; tc->depth[r] = (int8_t)s_dep[r];
      tctl->tok[r] = s_tok[r]; tctl->pos[r] = pos0 + s_dep[r];
      int cur = r;
      for (int d = s_dep[r]; d >= 0; d--) { tc->anc[r][d] = (int8_t)cur; cur = s_par[cur]; }
      for (int d = s_dep[r] + 1; d < 16; d++) tc->anc[r][d] = 0;
      for (int j = 0; j < 4; j++) { const int k = s_dep[r] + j; tc->conv_src[r][j] = (k < 3) ? (int8_t)(-(3 - k)) : tc->anc[r][k - 3]; }
    }
    for (int r = 0; r < 16; r++) { s_ch_cnt[r] = 0; s_sub[r] = 1; }
    for (int r = 15; r >= 1; r--) { const int p = s_par[r]; s_ch[p][s_ch_cnt[p]++] = (int8_t)r; s_sub[p] = (int8_t)(s_sub[p] + s_sub[r]); }
    for (int u = 0; u < 16; u++)
      for (int i = 0; i < s_ch_cnt[u]; i++)
        for (int j = i + 1; j < s_ch_cnt[u]; j++)
          if (s_sub[s_ch[u][j]] < s_sub[s_ch[u][i]]) { int8_t tmp = s_ch[u][i]; s_ch[u][i] = s_ch[u][j]; s_ch[u][j] = tmp; }
    int top = 0, step = 0, sp = 0;
    s_du[0] = 0; s_dci[0] = 0; s_dsl[0] = -1; top = 1;
    tc->order[0] = 0; tc->load_slot[0] = -1;
    if (s_ch_cnt[0] >= 2) { tc->save_slot[0] = (int8_t)sp; s_dsl[0] = (int8_t)sp++; } else tc->save_slot[0] = -1;
    step = 1;
    while (top > 0) {
      int u = s_du[top - 1], ci = s_dci[top - 1];
      if (ci >= s_ch_cnt[u]) { top--; continue; }
      const int v = s_ch[u][ci];
      const bool is_first = (ci == 0), is_last = (ci == s_ch_cnt[u] - 1);
      s_dci[top - 1] = (int8_t)(ci + 1);
      tc->order[step] = (int8_t)v;
      tc->load_slot[step] = is_first ? -1 : s_dsl[top - 1];
      if (is_last && s_dsl[top - 1] >= 0) sp--;
      int v_slot = -1;
      if (s_ch_cnt[v] >= 2) { v_slot = sp++; tc->save_slot[step] = (int8_t)v_slot; } else tc->save_slot[step] = -1;
      step++;
      if (s_ch_cnt[v] > 0) { s_du[top] = (int8_t)v; s_dci[top] = 0; s_dsl[top] = (int8_t)v_slot; top++; }
    }
    *flag_out = 1;
  }
}

// Zero-Extra-GEMV-Cost R=8 Best-First Selector Tree Builder (STACK:0, ~6 us):
// Fits inside R=8 (NT=1, ZERO wave-quantization cliff!) by replacing low-prob tail positions (d=5,6,7)
// with high-prob runner-up forks & continuations at d=1..4. Falls back to standard R=8 chain if linear is best.
template <class TC>
__global__ void __launch_bounds__(512) sel_tree_build8(
    const int* __restrict__ cand, const float* __restrict__ candv, const float* __restrict__ hs,
    const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ,
    Ctl* __restrict__ tctl, TC* __restrict__ tc, int* __restrict__ flag_out,
    float tree_thr, float lscale, float lcap, float inv_temp = 1.f, int k1 = 4, int k2 = 3, float min_pr = 0.015f) {
  pdl_trigger(); pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float w[256], sc[16], p_node[8], e_chain_s, c_prob[7][16];
  __shared__ int s_tok[8], s_par[8], s_dep[8], c_tok[8];
  __shared__ float pool_p[64];
  __shared__ int pool_par[64], pool_dep[64], pool_tok[64];
  __shared__ int8_t s_ch[8][8], s_ch_cnt[8], s_sub[8], s_du[8], s_dci[8], s_dsl[8];
  __shared__ int pool_n, s_utok, s_step, s_exp_r;
  if (tid == 0) {
    pool_n = 0; e_chain_s = 1.f;
    p_node[0] = 1.f;
    s_tok[0] = tctl->tok[0]; s_par[0] = -1; s_dep[0] = 0;
    c_tok[0] = tctl->tok[0];
  }
  __syncthreads();
  if (tree_thr >= 50.f) {
    if (tid == 0) { tc->use_tree = 0; tc->nrows = 8; *flag_out = 0; }
    return;
  }
  auto score_step = [&](int utok, int r) {
    __syncthreads();
    const int tokc = cand[r * 16 + warp];
    const uint4 s4 = ((const uint4*)(succ + (size_t)tokc * 256))[lane];
    if (tid < 32) {
      const uint4 p4 = ((const uint4*)(pred + (size_t)utok * 256))[tid];
      const float4 h0 = ((const float4*)(hs + r * 256))[tid * 2];
      const float4 h1 = ((const float4*)(hs + r * 256))[tid * 2 + 1];
      ((float4*)w)[tid * 2] = make_float4(__uint_as_float(p4.x << 16) * h0.x, __uint_as_float(p4.x & 0xFFFF0000u) * h0.y,
                                          __uint_as_float(p4.y << 16) * h0.z, __uint_as_float(p4.y & 0xFFFF0000u) * h0.w);
      ((float4*)w)[tid * 2 + 1] = make_float4(__uint_as_float(p4.z << 16) * h1.x, __uint_as_float(p4.z & 0xFFFF0000u) * h1.y,
                                              __uint_as_float(p4.w << 16) * h1.z, __uint_as_float(p4.w & 0xFFFF0000u) * h1.w);
    }
    __syncthreads();
    const float4 w0 = ((const float4*)w)[lane * 2], w1 = ((const float4*)w)[lane * 2 + 1];
    float a = fmaf(w0.x, __uint_as_float(s4.x << 16), fmaf(w0.y, __uint_as_float(s4.x & 0xFFFF0000u),
              fmaf(w0.z, __uint_as_float(s4.y << 16), fmaf(w0.w, __uint_as_float(s4.y & 0xFFFF0000u),
              fmaf(w1.x, __uint_as_float(s4.z << 16), fmaf(w1.y, __uint_as_float(s4.z & 0xFFFF0000u),
              fmaf(w1.z, __uint_as_float(s4.w << 16), w1.w * __uint_as_float(s4.w & 0xFFFF0000u))))))));
    a = warp_sum(a);
    if (lane == 0) {
      float u = candv[r * 16 + warp] * lscale;
      if (lcap > 0.f) u = lcap * tanhf(u / lcap);
      sc[warp] = u + a;
    }
    __syncthreads();
  };
  const int p_lim = (tree_thr <= 0.f) ? 1 : 7;
  if (tid == 0 && tree_thr <= 0.f) { for (int k = 1; k < 8; k++) c_tok[k] = -1; }
  float cp = 1.f;
  for (int p = 0; p < p_lim; p++) {
    const int r = p + 1;
    score_step(c_tok[p], r);
    if (tid == 0) {
      float mx = sc[0]; int best = 0;
      for (int c = 1; c < 16; c++) if (sc[c] > mx) { mx = sc[c]; best = c; }
      if (tree_thr > 0.f) { c_tok[1 + p] = cand[r * 16 + best]; tctl->tok[1 + p] = c_tok[1 + p]; }
      float se = 0.f;
      for (int c = 0; c < 16; c++) { sc[c] = __expf((sc[c] - mx) * inv_temp); se += sc[c]; }
      const float inv = 1.f / se;
      for (int c = 0; c < 16; c++) c_prob[p][c] = sc[c] * inv;
      cp *= c_prob[p][best];
      e_chain_s += cp;
      if (p == 0) {
        unsigned um = 0u;
        for (int k = 0; k < k1; k++) {
          int bc = -1; float bv = 0.f;
          for (int c = 0; c < 16; c++) if (!(um & (1u << c)) && sc[c] > bv) { bv = sc[c]; bc = c; }
          if (bc < 0) break;
          um |= (1u << bc);
          const float pr = bv * inv;
          if ((k == 0 || pr >= min_pr) && pool_n < 64) {
            pool_p[pool_n] = pr; pool_par[pool_n] = 0; pool_dep[pool_n] = 1; pool_tok[pool_n] = cand[16 + bc]; pool_n++;
          }
        }
      }
    }
    __syncthreads();
  }
  for (int r = 1; r < 8; r++) {
    if (tid == 0) {
      int bi = -1; float bp = -1.f;
      for (int i = 0; i < pool_n; i++) if (pool_p[i] > bp) { bp = pool_p[i]; bi = i; }
      if (bi >= 0 && bp > 0.f) {
        s_tok[r] = pool_tok[bi]; s_par[r] = pool_par[bi]; s_dep[r] = pool_dep[bi]; p_node[r] = bp;
        pool_p[bi] = -1.f; s_utok = s_tok[r]; s_step = s_dep[r] + 1; s_exp_r = (s_step <= 7 && r < 7) ? 1 : 0;
      } else {
        s_tok[r] = cand[16 + r]; s_par[r] = 0; s_dep[r] = 1; p_node[r] = 0.f; s_exp_r = 0;
      }
    }
    __syncthreads();
    if (s_exp_r) {
      const bool hit_chain = (s_utok == c_tok[s_step - 1]);
      if (!hit_chain) score_step(s_utok, s_step);
      if (tid == 0) {
        float probs[16];
        if (hit_chain) {
          for (int c = 0; c < 16; c++) probs[c] = c_prob[s_step - 1][c];
        } else {
          float mx = sc[0];
          for (int c = 1; c < 16; c++) if (sc[c] > mx) mx = sc[c];
          float se = 0.f;
          for (int c = 0; c < 16; c++) { sc[c] = __expf((sc[c] - mx) * inv_temp); se += sc[c]; }
          const float inv = 1.f / se;
          for (int c = 0; c < 16; c++) probs[c] = sc[c] * inv;
        }
        const float pp = p_node[r];
        unsigned um = 0u;
        for (int k = 0; k < k2; k++) {
          int bc = -1; float bv = 0.f;
          for (int c = 0; c < 16; c++) if (!(um & (1u << c)) && probs[c] > bv) { bv = probs[c]; bc = c; }
          if (bc < 0) break;
          um |= (1u << bc);
          const float pr = pp * bv;
          if ((k == 0 || pr >= min_pr) && pool_n < 64) {
            pool_p[pool_n] = pr; pool_par[pool_n] = r; pool_dep[pool_n] = s_step; pool_tok[pool_n] = cand[s_step * 16 + bc]; pool_n++;
          }
        }
      }
      __syncthreads();
    }
  }
  if (tid == 0) {
    bool is_chain = true;
    float e_tree = 1.f;
    for (int r = 1; r < 8; r++) { e_tree += p_node[r]; if (s_par[r] != r - 1) is_chain = false; }
    if (tree_thr > 0.f && (is_chain || (e_tree - e_chain_s) <= tree_thr * e_chain_s)) {
      for (int r = 0; r < 8; r++) { s_tok[r] = c_tok[r]; s_par[r] = r - 1; s_dep[r] = r; }
      *flag_out = 0;
    } else {
      *flag_out = 1;
    }
    const int pos0 = tctl->pos0, seq0 = tctl->seq0;
    tc->pos0 = pos0; tc->seq0 = seq0; tc->nrows = 8; tc->use_tree = 1;
    tctl->batched = 1; tctl->nrows = 8;
    for (int r = 0; r < 8; r++) {
      tc->tok[r] = s_tok[r]; tc->parent[r] = (int8_t)s_par[r]; tc->depth[r] = (int8_t)s_dep[r];
      tctl->tok[r] = s_tok[r]; tctl->pos[r] = pos0 + s_dep[r];
      int cur = r;
      for (int d = s_dep[r]; d >= 0; d--) { tc->anc[r][d] = (int8_t)cur; cur = s_par[cur]; }
      for (int d = s_dep[r] + 1; d < 16; d++) tc->anc[r][d] = 0;
      for (int j = 0; j < 4; j++) { const int k = s_dep[r] + j; tc->conv_src[r][j] = (k < 3) ? (int8_t)(-(3 - k)) : tc->anc[r][k - 3]; }
    }
    for (int r = 0; r < 8; r++) { s_ch_cnt[r] = 0; s_sub[r] = 1; }
    for (int r = 7; r >= 1; r--) { const int p = s_par[r]; s_ch[p][s_ch_cnt[p]++] = (int8_t)r; s_sub[p] = (int8_t)(s_sub[p] + s_sub[r]); }
    for (int u = 0; u < 8; u++)
      for (int i = 0; i < s_ch_cnt[u]; i++)
        for (int j = i + 1; j < s_ch_cnt[u]; j++)
          if (s_sub[s_ch[u][j]] < s_sub[s_ch[u][i]]) { int8_t tmp = s_ch[u][i]; s_ch[u][i] = s_ch[u][j]; s_ch[u][j] = tmp; }
    int top = 0, step = 0, sp = 0;
    s_du[0] = 0; s_dci[0] = 0; s_dsl[0] = -1; top = 1;
    tc->order[0] = 0; tc->load_slot[0] = -1;
    if (s_ch_cnt[0] >= 2) { tc->save_slot[0] = (int8_t)sp; s_dsl[0] = (int8_t)sp++; } else tc->save_slot[0] = -1;
    step = 1;
    while (top > 0) {
      int u = s_du[top - 1], ci = s_dci[top - 1];
      if (ci >= s_ch_cnt[u]) { top--; continue; }
      const int v = s_ch[u][ci];
      const bool is_first = (ci == 0), is_last = (ci == s_ch_cnt[u] - 1);
      s_dci[top - 1] = (int8_t)(ci + 1);
      tc->order[step] = (int8_t)v;
      tc->load_slot[step] = is_first ? -1 : s_dsl[top - 1];
      if (is_last && s_dsl[top - 1] >= 0) sp--;
      int v_slot = -1;
      if (s_ch_cnt[v] >= 2) { v_slot = sp++; tc->save_slot[step] = (int8_t)v_slot; } else tc->save_slot[step] = -1;
      step++;
      if (s_ch_cnt[v] > 0) { s_du[top] = (int8_t)v; s_dci[top] = 0; s_dsl[top] = (int8_t)v_slot; top++; }
    }
    *flag_out = 1;
  }
}


// Adaptive Deep R=8 vs R=16 Best-First Selector Tree Builder (STACK:0, ~9 us):
// Uses all nprop=15 draft positions (depth up to 15!) from DF->run_block(B=16):
// grows best-first tree up to 16 nodes; compares E_16 / E_8 against r16_ratio (default 1.28f).
// Because nodes are added in decreasing p_node order, nodes 0..7 ALWAYS form a valid rooted subtree!
template <class TC>
__global__ void __launch_bounds__(512) sel_tree_build_adapt(
    const int* __restrict__ cand, const float* __restrict__ candv, const float* __restrict__ hs,
    const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ,
    Ctl* __restrict__ tctl, TC* __restrict__ tc, int* __restrict__ flag_out,
    float r16_ratio, float lscale, float lcap, float inv_temp = 1.f, int k1 = 4, int k2 = 3, float min_pr = 0.015f, float r16_delta = 0.f) {
  pdl_trigger(); pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float w[256], sc[16], p_node[16];
  __shared__ int s_tok[16], s_par[16], s_dep[16];
  __shared__ float pool_p[96];
  __shared__ int pool_par[96], pool_dep[96], pool_tok[96];
  __shared__ int8_t s_ch[16][16], s_ch_cnt[16], s_sub[16], s_du[16], s_dci[16], s_dsl[16];
  __shared__ int pool_n, s_utok, s_step, s_exp_r;
  if (tid == 0) {
    pool_n = 0; p_node[0] = 1.f;
    s_tok[0] = tctl->tok[0]; s_par[0] = -1; s_dep[0] = 0;
  }
  __syncthreads();
  auto score_step = [&](int utok, int r) {
    __syncthreads();
    const int tokc = cand[r * 16 + warp];
    const uint4 s4 = ((const uint4*)(succ + (size_t)tokc * 256))[lane];
    if (tid < 32) {
      const uint4 p4 = ((const uint4*)(pred + (size_t)utok * 256))[tid];
      const float4 h0 = ((const float4*)(hs + r * 256))[tid * 2];
      const float4 h1 = ((const float4*)(hs + r * 256))[tid * 2 + 1];
      ((float4*)w)[tid * 2] = make_float4(__uint_as_float(p4.x << 16) * h0.x, __uint_as_float(p4.x & 0xFFFF0000u) * h0.y,
                                          __uint_as_float(p4.y << 16) * h0.z, __uint_as_float(p4.y & 0xFFFF0000u) * h0.w);
      ((float4*)w)[tid * 2 + 1] = make_float4(__uint_as_float(p4.z << 16) * h1.x, __uint_as_float(p4.z & 0xFFFF0000u) * h1.y,
                                              __uint_as_float(p4.w << 16) * h1.z, __uint_as_float(p4.w & 0xFFFF0000u) * h1.w);
    }
    __syncthreads();
    const float4 w0 = ((const float4*)w)[lane * 2], w1 = ((const float4*)w)[lane * 2 + 1];
    float a = fmaf(w0.x, __uint_as_float(s4.x << 16), fmaf(w0.y, __uint_as_float(s4.x & 0xFFFF0000u),
              fmaf(w0.z, __uint_as_float(s4.y << 16), fmaf(w0.w, __uint_as_float(s4.y & 0xFFFF0000u),
              fmaf(w1.x, __uint_as_float(s4.z << 16), fmaf(w1.y, __uint_as_float(s4.z & 0xFFFF0000u),
              fmaf(w1.z, __uint_as_float(s4.w << 16), w1.w * __uint_as_float(s4.w & 0xFFFF0000u))))))));
    a = warp_sum(a);
    if (lane == 0) {
      float u = candv[r * 16 + warp] * lscale;
      if (lcap > 0.f) u = lcap * tanhf(u / lcap);
      sc[warp] = u + a;
    }
    __syncthreads();
  };
  // Seed depth 1 from anchor (s_tok[0])
  score_step(s_tok[0], 1);
  if (tid == 0) {
    float mx = sc[0];
    for (int c = 1; c < 16; c++) if (sc[c] > mx) mx = sc[c];
    float se = 0.f;
    for (int c = 0; c < 16; c++) { sc[c] = __expf((sc[c] - mx) * inv_temp); se += sc[c]; }
    const float inv = 1.f / se;
    unsigned um = 0u;
    for (int k = 0; k < k1; k++) {
      int bc = -1; float bv = 0.f;
      for (int c = 0; c < 16; c++) if (!(um & (1u << c)) && sc[c] > bv) { bv = sc[c]; bc = c; }
      if (bc < 0) break;
      um |= (1u << bc);
      const float pr = bv * inv;
      if ((k == 0 || pr >= min_pr) && pool_n < 96) {
        pool_p[pool_n] = pr; pool_par[pool_n] = 0; pool_dep[pool_n] = 1; pool_tok[pool_n] = cand[16 + bc]; pool_n++;
      }
    }
  }
  __syncthreads();
  for (int r = 1; r < 16; r++) {
    if (tid == 0) {
      int bi = -1; float bp = -1.f;
      for (int i = 0; i < pool_n; i++) if (pool_p[i] > bp) { bp = pool_p[i]; bi = i; }
      if (bi >= 0 && bp > 0.f) {
        s_tok[r] = pool_tok[bi]; s_par[r] = pool_par[bi]; s_dep[r] = pool_dep[bi]; p_node[r] = bp;
        pool_p[bi] = -1.f; s_utok = s_tok[r]; s_step = s_dep[r] + 1; s_exp_r = (s_step <= 15 && r < 15) ? 1 : 0;
      } else {
        s_tok[r] = cand[16 + (r & 15)]; s_par[r] = 0; s_dep[r] = 1; p_node[r] = 0.f; s_exp_r = 0;
      }
    }
    __syncthreads();
    if (s_exp_r) {
      score_step(s_utok, s_step);
      if (tid == 0) {
        float mx = sc[0];
        for (int c = 1; c < 16; c++) if (sc[c] > mx) mx = sc[c];
        float se = 0.f;
        for (int c = 0; c < 16; c++) { sc[c] = __expf((sc[c] - mx) * inv_temp); se += sc[c]; }
        const float inv = 1.f / se, pp = p_node[r];
        unsigned um = 0u;
        for (int k = 0; k < k2; k++) {
          int bc = -1; float bv = 0.f;
          for (int c = 0; c < 16; c++) if (!(um & (1u << c)) && sc[c] > bv) { bv = sc[c]; bc = c; }
          if (bc < 0) break;
          um |= (1u << bc);
          const float pr = pp * (bv * inv);
          if ((k == 0 || pr >= min_pr) && pool_n < 96) {
            pool_p[pool_n] = pr; pool_par[pool_n] = r; pool_dep[pool_n] = s_step; pool_tok[pool_n] = cand[s_step * 16 + bc]; pool_n++;
          }
        }
      }
      __syncthreads();
    }
  }
  if (tid == 0) {
    float e8 = 1.f, e16 = 1.f;
    for (int r = 1; r < 8; r++) e8 += p_node[r];
    e16 = e8;
    for (int r = 8; r < 16; r++) e16 += p_node[r];
    const int NR = (r16_delta > 0.f) ? ((e16 - e8) > r16_delta ? 16 : 8) : ((e16 > r16_ratio * e8) ? 16 : 8);
    const int pos0 = tctl->pos0, seq0 = tctl->seq0;
    tc->pos0 = pos0; tc->seq0 = seq0; tc->nrows = NR; tc->use_tree = 1;
    tctl->batched = 1; tctl->nrows = NR;
    for (int r = 0; r < NR; r++) {
      tc->tok[r] = s_tok[r]; tc->parent[r] = (int8_t)s_par[r]; tc->depth[r] = (int8_t)s_dep[r];
      tctl->tok[r] = s_tok[r]; tctl->pos[r] = pos0 + s_dep[r];
      int cur = r;
      for (int d = s_dep[r]; d >= 0; d--) { tc->anc[r][d] = (int8_t)cur; cur = s_par[cur]; }
      for (int d = s_dep[r] + 1; d < 16; d++) tc->anc[r][d] = 0;
      for (int j = 0; j < 4; j++) { const int k = s_dep[r] + j; tc->conv_src[r][j] = (k < 3) ? (int8_t)(-(3 - k)) : tc->anc[r][k - 3]; }
    }
    for (int r = 0; r < NR; r++) { s_ch_cnt[r] = 0; s_sub[r] = 1; }
    for (int r = NR - 1; r >= 1; r--) { const int p = s_par[r]; s_ch[p][s_ch_cnt[p]++] = (int8_t)r; s_sub[p] = (int8_t)(s_sub[p] + s_sub[r]); }
    for (int u = 0; u < NR; u++)
      for (int i = 0; i < s_ch_cnt[u]; i++)
        for (int j = i + 1; j < s_ch_cnt[u]; j++)
          if (s_sub[s_ch[u][j]] < s_sub[s_ch[u][i]]) { int8_t tmp = s_ch[u][i]; s_ch[u][i] = s_ch[u][j]; s_ch[u][j] = tmp; }
    int top = 0, step = 0, sp = 0;
    s_du[0] = 0; s_dci[0] = 0; s_dsl[0] = -1; top = 1;
    tc->order[0] = 0; tc->load_slot[0] = -1;
    if (s_ch_cnt[0] >= 2) { tc->save_slot[0] = (int8_t)sp; s_dsl[0] = (int8_t)sp++; } else tc->save_slot[0] = -1;
    step = 1;
    while (top > 0) {
      int u = s_du[top - 1], ci = s_dci[top - 1];
      if (ci >= s_ch_cnt[u]) { top--; continue; }
      const int v = s_ch[u][ci];
      const bool is_first = (ci == 0), is_last = (ci == s_ch_cnt[u] - 1);
      s_dci[top - 1] = (int8_t)(ci + 1);
      tc->order[step] = (int8_t)v;
      tc->load_slot[step] = is_first ? -1 : s_dsl[top - 1];
      if (is_last && s_dsl[top - 1] >= 0) sp--;
      int v_slot = -1;
      if (s_ch_cnt[v] >= 2) { v_slot = sp++; tc->save_slot[step] = (int8_t)v_slot; } else tc->save_slot[step] = -1;
      step++;
      if (s_ch_cnt[v] > 0) { s_du[top] = (int8_t)v; s_dci[top] = 0; s_dsl[top] = (int8_t)v_slot; top++; }
    }
    *flag_out = NR;
  }
}

#if CUDART_VERSION >= 12040
// Zero-host-sync CUDA 12.4+ device-conditional adaptive R=8/R=16 tree builder
template <class TC>
__global__ void __launch_bounds__(512) sel_tree_build_adapt_cond(
    const int* __restrict__ cand, const float* __restrict__ candv, const float* __restrict__ hs,
    const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ,
    Ctl* __restrict__ tctl, TC* __restrict__ tc, cudaGraphConditionalHandle cond_r16,
    float r16_ratio, float lscale, float lcap, float inv_temp = 1.f, int k1 = 4, int k2 = 3, float min_pr = 0.015f, float r16_delta = 0.f) {
  pdl_trigger(); pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float w[256], sc[16], p_node[16];
  __shared__ int s_tok[16], s_par[16], s_dep[16];
  __shared__ float pool_p[96];
  __shared__ int pool_par[96], pool_dep[96], pool_tok[96];
  __shared__ int8_t s_ch[16][16], s_ch_cnt[16], s_sub[16], s_du[16], s_dci[16], s_dsl[16];
  __shared__ int pool_n, s_utok, s_step, s_exp_r;
  if (tid == 0) {
    pool_n = 0; p_node[0] = 1.f;
    s_tok[0] = tctl->tok[0]; s_par[0] = -1; s_dep[0] = 0;
  }
  __syncthreads();
  auto score_step = [&](int utok, int r) {
    __syncthreads();
    const int tokc = cand[r * 16 + warp];
    const uint4 s4 = ((const uint4*)(succ + (size_t)tokc * 256))[lane];
    if (tid < 32) {
      const uint4 p4 = ((const uint4*)(pred + (size_t)utok * 256))[tid];
      const float4 h0 = ((const float4*)(hs + r * 256))[tid * 2];
      const float4 h1 = ((const float4*)(hs + r * 256))[tid * 2 + 1];
      ((float4*)w)[tid * 2] = make_float4(__uint_as_float(p4.x << 16) * h0.x, __uint_as_float(p4.x & 0xFFFF0000u) * h0.y,
                                          __uint_as_float(p4.y << 16) * h0.z, __uint_as_float(p4.y & 0xFFFF0000u) * h0.w);
      ((float4*)w)[tid * 2 + 1] = make_float4(__uint_as_float(p4.z << 16) * h1.x, __uint_as_float(p4.z & 0xFFFF0000u) * h1.y,
                                              __uint_as_float(p4.w << 16) * h1.z, __uint_as_float(p4.w & 0xFFFF0000u) * h1.w);
    }
    __syncthreads();
    const float4 w0 = ((const float4*)w)[lane * 2], w1 = ((const float4*)w)[lane * 2 + 1];
    float a = fmaf(w0.x, __uint_as_float(s4.x << 16), fmaf(w0.y, __uint_as_float(s4.x & 0xFFFF0000u),
              fmaf(w0.z, __uint_as_float(s4.y << 16), fmaf(w0.w, __uint_as_float(s4.y & 0xFFFF0000u),
              fmaf(w1.x, __uint_as_float(s4.z << 16), fmaf(w1.y, __uint_as_float(s4.z & 0xFFFF0000u),
              fmaf(w1.z, __uint_as_float(s4.w << 16), w1.w * __uint_as_float(s4.w & 0xFFFF0000u))))))));
    a = warp_sum(a);
    if (lane == 0) {
      float u = candv[r * 16 + warp] * lscale;
      if (lcap > 0.f) u = lcap * tanhf(u / lcap);
      sc[warp] = u + a;
    }
    __syncthreads();
  };
  score_step(s_tok[0], 1);
  if (tid == 0) {
    float mx = sc[0];
    for (int c = 1; c < 16; c++) if (sc[c] > mx) mx = sc[c];
    float se = 0.f;
    for (int c = 0; c < 16; c++) { sc[c] = __expf((sc[c] - mx) * inv_temp); se += sc[c]; }
    const float inv = 1.f / se;
    unsigned um = 0u;
    for (int k = 0; k < k1; k++) {
      int bc = -1; float bv = 0.f;
      for (int c = 0; c < 16; c++) if (!(um & (1u << c)) && sc[c] > bv) { bv = sc[c]; bc = c; }
      if (bc < 0) break;
      um |= (1u << bc);
      const float pr = bv * inv;
      if ((k == 0 || pr >= min_pr) && pool_n < 96) {
        pool_p[pool_n] = pr; pool_par[pool_n] = 0; pool_dep[pool_n] = 1; pool_tok[pool_n] = cand[16 + bc]; pool_n++;
      }
    }
  }
  __syncthreads();
  for (int r = 1; r < 16; r++) {
    if (tid == 0) {
      int bi = -1; float bp = -1.f;
      for (int i = 0; i < pool_n; i++) if (pool_p[i] > bp) { bp = pool_p[i]; bi = i; }
      if (bi >= 0 && bp > 0.f) {
        s_tok[r] = pool_tok[bi]; s_par[r] = pool_par[bi]; s_dep[r] = pool_dep[bi]; p_node[r] = bp;
        pool_p[bi] = -1.f; s_utok = s_tok[r]; s_step = s_dep[r] + 1; s_exp_r = (s_step <= 15 && r < 15) ? 1 : 0;
      } else {
        s_tok[r] = cand[16 + (r & 15)]; s_par[r] = 0; s_dep[r] = 1; p_node[r] = 0.f; s_exp_r = 0;
      }
    }
    __syncthreads();
    if (s_exp_r) {
      score_step(s_utok, s_step);
      if (tid == 0) {
        float mx = sc[0];
        for (int c = 1; c < 16; c++) if (sc[c] > mx) mx = sc[c];
        float se = 0.f;
        for (int c = 0; c < 16; c++) { sc[c] = __expf((sc[c] - mx) * inv_temp); se += sc[c]; }
        const float inv = 1.f / se, pp = p_node[r];
        unsigned um = 0u;
        for (int k = 0; k < k2; k++) {
          int bc = -1; float bv = 0.f;
          for (int c = 0; c < 16; c++) if (!(um & (1u << c)) && sc[c] > bv) { bv = sc[c]; bc = c; }
          if (bc < 0) break;
          um |= (1u << bc);
          const float pr = pp * (bv * inv);
          if ((k == 0 || pr >= min_pr) && pool_n < 96) {
            pool_p[pool_n] = pr; pool_par[pool_n] = r; pool_dep[pool_n] = s_step; pool_tok[pool_n] = cand[s_step * 16 + bc]; pool_n++;
          }
        }
      }
      __syncthreads();
    }
  }
  if (tid == 0) {
    float e8 = 1.f, e16 = 1.f;
    for (int r = 1; r < 8; r++) e8 += p_node[r];
    e16 = e8;
    for (int r = 8; r < 16; r++) e16 += p_node[r];
    const int NR = (r16_delta > 0.f) ? ((e16 - e8) > r16_delta ? 16 : 8) : ((e16 > r16_ratio * e8) ? 16 : 8);
    const int pos0 = tctl->pos0, seq0 = tctl->seq0;
    tc->pos0 = pos0; tc->seq0 = seq0; tc->nrows = NR; tc->use_tree = 1;
    tctl->batched = 1; tctl->nrows = NR;
    for (int r = 0; r < NR; r++) {
      tc->tok[r] = s_tok[r]; tc->parent[r] = (int8_t)s_par[r]; tc->depth[r] = (int8_t)s_dep[r];
      tctl->tok[r] = s_tok[r]; tctl->pos[r] = pos0 + s_dep[r];
      int cur = r;
      for (int d = s_dep[r]; d >= 0; d--) { tc->anc[r][d] = (int8_t)cur; cur = s_par[cur]; }
      for (int d = s_dep[r] + 1; d < 16; d++) tc->anc[r][d] = 0;
      for (int j = 0; j < 4; j++) { const int k = s_dep[r] + j; tc->conv_src[r][j] = (k < 3) ? (int8_t)(-(3 - k)) : tc->anc[r][k - 3]; }
    }
    for (int r = 0; r < NR; r++) { s_ch_cnt[r] = 0; s_sub[r] = 1; }
    for (int r = NR - 1; r >= 1; r--) { const int p = s_par[r]; s_ch[p][s_ch_cnt[p]++] = (int8_t)r; s_sub[p] = (int8_t)(s_sub[p] + s_sub[r]); }
    for (int u = 0; u < NR; u++)
      for (int i = 0; i < s_ch_cnt[u]; i++)
        for (int j = i + 1; j < s_ch_cnt[u]; j++)
          if (s_sub[s_ch[u][j]] < s_sub[s_ch[u][i]]) { int8_t tmp = s_ch[u][i]; s_ch[u][i] = s_ch[u][j]; s_ch[u][j] = tmp; }
    int top = 0, step = 0, sp = 0;
    s_du[0] = 0; s_dci[0] = 0; s_dsl[0] = -1; top = 1;
    tc->order[0] = 0; tc->load_slot[0] = -1;
    if (s_ch_cnt[0] >= 2) { tc->save_slot[0] = (int8_t)sp; s_dsl[0] = (int8_t)sp++; } else tc->save_slot[0] = -1;
    step = 1;
    while (top > 0) {
      int u = s_du[top - 1], ci = s_dci[top - 1];
      if (ci >= s_ch_cnt[u]) { top--; continue; }
      const int v = s_ch[u][ci];
      const bool is_first = (ci == 0), is_last = (ci == s_ch_cnt[u] - 1);
      s_dci[top - 1] = (int8_t)(ci + 1);
      tc->order[step] = (int8_t)v;
      tc->load_slot[step] = is_first ? -1 : s_dsl[top - 1];
      if (is_last && s_dsl[top - 1] >= 0) sp--;
      int v_slot = -1;
      if (s_ch_cnt[v] >= 2) { v_slot = sp++; tc->save_slot[step] = (int8_t)v_slot; } else tc->save_slot[step] = -1;
      step++;
      if (s_ch_cnt[v] > 0) { s_du[top] = (int8_t)v; s_dci[top] = 0; s_dsl[top] = (int8_t)v_slot; top++; }
    }
    cudaGraphSetConditional(cond_r16, (unsigned int)(NR == 16));
  }
}
#endif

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
template <class T, class = void> struct df_q4_tr { static constexpr bool v = false; };
template <class T> struct df_q4_tr<T, std::void_t<decltype(T::Q4_DRAFT)>> { static constexpr bool v = T::Q4_DRAFT; };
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
__device__ __forceinline__ void dmma_f16_16x8x16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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
  const int g = lane >> 2, t4 = lane & 3;
  __shared__ __align__(16) half Qs[8][HD + 8];
  __shared__ __align__(16) half Ks[32][HD + 8];
  __shared__ __align__(16) half Vs[32][HD + 8];
  __shared__ float sm_qk[2][32][8];
  __shared__ __align__(16) half Ps[8][32 + 8];
  __shared__ float scs[8];
  const float sm = rsqrtf((float)HD);
  for (int i = tid; i < 8 * 64; i += 128) {
    const int h = i >> 6, d2 = (i & 63) * 2;
    half2 hv = make_half2(__float2half(0.f), __float2half(0.f));
    if (h < 4) {
      const float* qp = q + (size_t)r * (D_NH * HD) + (hg * 4 + h) * HD + d2;
      hv = __floats2half2_rn(qp[0] * sm, qp[1] * sm);
    }
    *(half2*)&Qs[h][d2] = hv;
  }
  __syncthreads();
  const int th = w >> 1, kh = w & 1;
  uint32_t qb[4][2];
#pragma unroll
  for (int ki = 0; ki < 4; ki++) {
    const int kbase = kh * 64 + ki * 16;
    qb[ki][0] = *(const uint32_t*)&Qs[g][kbase + t4 * 2];
    qb[ki][1] = *(const uint32_t*)&Qs[g][kbase + 8 + t4 * 2];
  }
  const half* Kg = Kc + (size_t)kvh * maxctx * HD; const half* Vg = Vc + (size_t)kvh * maxctx * HD;
  const half* Kbl = Kb + (size_t)kvh * 16 * HD; const half* Vbl = Vb + (size_t)kvh * 16 * HD;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float m_s = -INFINITY, l_s = 0.f;
  for (int tile = start; tile < end; tile += 32) {
#pragma unroll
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
    float qk[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ki = 0; ki < 4; ki++) {
      const int kbase = kh * 64 + ki * 16;
      const uint32_t a0 = *(const uint32_t*)&Ks[th * 16 + g][kbase + t4 * 2];
      const uint32_t a1 = *(const uint32_t*)&Ks[th * 16 + g + 8][kbase + t4 * 2];
      const uint32_t a2 = *(const uint32_t*)&Ks[th * 16 + g][kbase + 8 + t4 * 2];
      const uint32_t a3 = *(const uint32_t*)&Ks[th * 16 + g + 8][kbase + 8 + t4 * 2];
      dmma_f16_16x8x16(qk, a0, a1, a2, a3, qb[ki][0], qb[ki][1]);
    }
    sm_qk[kh][th * 16 + g][t4 * 2] = qk[0];
    sm_qk[kh][th * 16 + g][t4 * 2 + 1] = qk[1];
    sm_qk[kh][th * 16 + g + 8][t4 * 2] = qk[2];
    sm_qk[kh][th * 16 + g + 8][t4 * 2 + 1] = qk[3];
    __syncthreads();
    {
      const bool valid = tile + lane < end;
      const float sv = valid ? (sm_qk[0][lane][w] + sm_qk[1][lane][w]) : -INFINITY;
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
        dmma_f16_16x8x16(acc[m], *(uint32_t*)&h_a0, *(uint32_t*)&h_a1, *(uint32_t*)&h_a2, *(uint32_t*)&h_a3, b0, b1);
      }
    }
    __syncthreads();
  }
  if (lane == 0) {
    const size_t idx = ((size_t)r * D_NH + hg * 4 + w) * NSPL + s;
    ml[idx * 2] = m_s; ml[idx * 2 + 1] = l_s;
  }
  const int h0 = t4 * 2, h1 = t4 * 2 + 1;
#pragma unroll
  for (int m = 0; m < 2; m++) {
    const int d0 = w * 32 + m * 16 + g, d1 = d0 + 8;
    if (h0 < 4) { const size_t idx0 = ((size_t)r * D_NH + hg * 4 + h0) * NSPL + s; part[idx0 * HD + d0] = acc[m][0]; part[idx0 * HD + d1] = acc[m][2]; }
    if (h1 < 4) { const size_t idx1 = ((size_t)r * D_NH + hg * 4 + h1) * NSPL + s; part[idx1 * HD + d0] = acc[m][1]; part[idx1 * HD + d1] = acc[m][3]; }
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
  std::vector<DraftLayer> L; BMat fc; Mat fcq; Mat draft_head{}; bool draft_head_init = false; bool skip_chain = false; float *hnorm, *fnorm;
  float *hc, *kc, *vc, *nf, *xr, *dyn, *dq, *dk, *dv, *ao, *g1, *g2, *dx;
  uint16_t *tapb = nullptr, *xb5 = nullptr, *xb4 = nullptr, *xb17 = nullptr;
  int8_t *dB = nullptr; float2 *dsc = nullptr;
  DCtl* dctl; DCtl* ring[64]; int ri = 0; int* dout; int maxctx = 4096; float eps = Cfg::EPS, base = Cfg::BASE; int mask_id = Cfg::MASK_ID;
  std::map<int, cudaGraphExec_t> ctxg; std::map<std::pair<int, int>, cudaGraphExec_t> blkgs; cudaGraphExec_t blkg = nullptr;
  bool sel = false; float *selW = nullptr, *selhs = nullptr, *selcandv = nullptr, *selpv = nullptr; half *selW_h = nullptr; uint16_t *selPred = nullptr, *selSucc = nullptr; int *selcand = nullptr, *selstat = nullptr, *selpi = nullptr;

  void load_selector(const std::string& prefix) {
    FILE* mf = fopen((prefix + ".manifest").c_str(), "r"); if (!mf) { fprintf(stderr, "selector: %s.manifest not found (export it with install/export_draft.py --kind selector)\n", prefix.c_str()); exit(1); }
    struct Ent { int N, K; size_t off, nb; }; std::map<std::string, Ent> ents; char nm[256], kd[8]; int N, K; unsigned long long off, nb;
    while (fscanf(mf, "%255s %7s %d %d %llu %llu", nm, kd, &N, &K, &off, &nb) == 6) ents[nm] = {N, K, (size_t)off, (size_t)nb};
    fclose(mf);
    FILE* bf = fopen((prefix + ".bin").c_str(), "rb"); if (!bf) { perror("selector bin"); exit(1); }
    auto get = [&](const std::string& name) -> void* { const Ent& en = ents.at(name); std::vector<char> buf(en.nb); fseek(bf, (long)en.off, SEEK_SET);
      if (fread(buf.data(), 1, en.nb, bf) != en.nb) { fprintf(stderr, "short read %s\n", name.c_str()); exit(1); } return dev_upload(buf.data(), en.nb); };
    selW = (float*)get("hidden_projection"); selPred = (uint16_t*)get("predecessor_codebook"); selSucc = (uint16_t*)get("successor_codebook");
    { const Ent& en = ents.at("hidden_projection"); std::vector<float> hw(en.nb / 4); fseek(bf, (long)en.off, SEEK_SET);
      if (fread(hw.data(), 1, en.nb, bf) == en.nb) { std::vector<half> hh(hw.size()); for (size_t i = 0; i < hw.size(); i++) hh[i] = __float2half(hw[i]); selW_h = (half*)dev_upload(hh.data(), hh.size() * 2); } }
    fclose(bf);
    CK(cudaMalloc(&selhs, 16 * 256 * 4)); CK(cudaMalloc(&selcandv, 16 * 16 * 4)); CK(cudaMalloc(&selcand, 16 * 16 * 4)); CK(cudaMalloc(&selstat, 32 * 4));
    CK(cudaMalloc(&selpv, 16 * SELSH * 16 * 4)); CK(cudaMalloc(&selpi, 16 * SELSH * 16 * 4)); CK(cudaMemset(selstat, 0, 32 * 4));
    sel = true; CK(cudaDeviceSynchronize());
  }

  void load(const std::string& prefix, int maxctx_) {
    maxctx = maxctx_; if (const char* eb = getenv("GGUFLASH_BLK")) blk = atoi(eb);
    const bool draft_q4 = (df_q4_tr<Cfg>::v && !getenv("GGUFLASH_DRAFT_BF16") && !getenv("GGUFLASH_DRAFT_Q8") && !getenv("GGUFLASH_DRAFT_Q5")) || (getenv("GGUFLASH_DRAFT_Q4") != nullptr);
    const bool draft_q5 = getenv("GGUFLASH_DRAFT_Q5") != nullptr;
    use_q8 = draft_q4 || draft_q5 || (Cfg::Q8_DRAFT ? (getenv("GGUFLASH_DRAFT_BF16") == nullptr) : (getenv("GGUFLASH_DRAFT_Q8") != nullptr));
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
    const bool draft_qkv_q4  = getenv("GGUFLASH_DRAFT_QKV_Q4") ? (atoi(getenv("GGUFLASH_DRAFT_QKV_Q4")) != 0) : (D_H == 5120 && D_DL == 5);
    const bool draft_all_q4  = getenv("GGUFLASH_DRAFT_ALL_Q4") && atoi(getenv("GGUFLASH_DRAFT_ALL_Q4")) != 0;
    auto lin_pair = [&](const std::string& name, BMat& bm, Mat& qm) {
      std::vector<char> buf; const Ent& e = read_host(name, buf);
      if (use_q8) {
        const bool is_kv = (name.find("self_attn.k_proj") != std::string::npos || name.find("self_attn.v_proj") != std::string::npos);
        if ((draft_q4 || draft_q5) && (e.K % 256) == 0 && ((e.N >= 2048 && e.K >= 2048) || (draft_qkv_q4 && is_kv) || (draft_all_q4 && e.N >= 1024))) qm = qk_from_bf16_tiles((const uint16_t*)buf.data(), e.N, e.K, draft_q5);
        else qm = q80_from_bf16_tiles((const uint16_t*)buf.data(), e.N, e.K);
      }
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

  void enqueue_block(Eng& e, int B, cudaStream_t st, int dspl = NSPL) {
    const Mod& m = e.m; const Buf& b = e.b; const int nprop = B - 1;
    g_kid = 9; Cfg::embed_toks(m, dctl, dx, st, B);
    if (use_q8) {
      constexpr int QNT = DRAFT_QNW(Dd) * 32;
      g_kid = 9; launch(rms_q8_f<Dd>, B, QNT, st, (const float*)dx, (const float*)L[0].in, nf, dB, dsc, eps);
      for (int l = 0; l < D_DL; l++) {
        DraftLayer& d = L[l];
        gemv(B, dB, dsc, D_H, {mkseg(d.ckpq, dyn, D_DYN, 0)}, st);
        g_kid = 9; launch(dconv0_q8<Dd>, dim3(B, (D_H / 32 + 7) / 8), 64, st, (const float*)nf, (const float*)d.cbase, (const float*)dyn, dB, dsc);
        if (d.qq.fmt != d.kq.fmt) {
          gemv(B, dB, dsc, D_H, {mkseg(d.qq, dq, D_QD, 0)}, st);
          gemv(B, dB, dsc, D_H, {mkseg(d.kq, dk, D_KVD, 0), mkseg(d.vq, dv, D_KVD, 0)}, st);
        } else {
          gemv(B, dB, dsc, D_H, {mkseg(d.qq, dq, D_QD, 0), mkseg(d.kq, dk, D_KVD, 0), mkseg(d.vq, dv, D_KVD, 0)}, st);
        }
        g_kid = 9; launch((dblk_qkrope_t<D_NH, D_NKV>), dim3(B, D_NH + 2 * D_NKV), 128, st, dq, (const float*)dk, (const float*)dv, (const float*)d.qn, (const float*)d.kn, d.Kb, d.Vb, (const DCtl*)dctl, base, eps);
        g_kid = 9; launch((dattn2_split_t<D_NH, D_NKV, D_CAUSAL, D_SW>), dim3(dspl, D_NH / 4, B), 128, st, (const float*)dq, (const half*)d.Kc, (const half*)d.Vc, (const half*)d.Kb, (const half*)d.Vb, b.part, b.ml, (const DCtl*)dctl, maxctx, B);
        g_kid = 9; launch((dattn2_combine_q8_t<D_NH, D_CAUSAL, D_SW>), dim3(D_NH, B), 128, st, (const float*)b.part, (const float*)b.ml, dB, dsc, (const DCtl*)dctl, B);
        gemv(B, dB, dsc, D_QD, {mkseg(d.oq, ao, D_H, 0)}, st);
        g_kid = 9; launch(dconv1_rms_q8_f<Dd, 1>, B, QNT, st, (const float*)ao, (const float*)d.cbase, (const float*)dyn, (const float*)dx, xr, (const float*)d.post, nf, dB, dsc, eps, 0, B);
        gemv(B, dB, dsc, D_H, {mkseg(d.mkpq, dyn, D_DYN, 0)}, st);
        g_kid = 9; launch(dconv0_q8<Dd>, dim3(B, (D_H / 32 + 7) / 8), 64, st, (const float*)nf, (const float*)d.mbase, (const float*)dyn, dB, dsc);
        gemv(B, dB, dsc, D_H, {mkseg(d.gateq, g1, D_FF, 0), mkseg(d.upq, g2, D_FF, 0)}, st);
        if constexpr (D_FF % 256 == 0) { g_kid = 9; launch(silu_quant4, dim3(B, D_FF / 256), 64, st, (const float*)g1, (const float*)g2, dB, dsc, D_FF); } else { g_kid = 9; launch(silu_quant, dim3(B, D_FF / 128), 128, st, (const float*)g1, (const float*)g2, dB, dsc, D_FF); }
        const float* nxt_w = (l + 1 < D_DL) ? (const float*)L[l + 1].in : (const float*)fnorm;
        float* nxt_nf = (l + 1 < D_DL) ? nf : (sel ? nf : (float*)nullptr);
        int8_t* nxt_B = (l + 1 < D_DL) ? dB : b.xB;
        float2* nxt_sc = (l + 1 < D_DL) ? dsc : b.xsc;
        const int rsh = (l + 1 < D_DL) ? 0 : 1;
        const int dsk = (d.downq.fmt == F_Q80) ? 4 : 3;
        float* skb = get_sk_buf(st);
        const int dnw = (D_FF == 19968 && D_H == 6656 && dsk == 3) ? 2 : 4;
        if (skb && D_H <= 8192 && D_FF >= 6144 && gemv_sk_raw(B, dB, dsc, D_FF, mkseg(d.downq, ao, D_H, 0), dsk, skb, st, dnw)) {
          if (dsk == 4) { g_kid = 9; launch(dconv1_rms_q8_f<Dd, 4>, B, QNT, st, (const float*)skb, (const float*)d.mbase, (const float*)dyn, (const float*)xr, dx, nxt_w, nxt_nf, nxt_B, nxt_sc, eps, rsh, B); }
          else          { g_kid = 9; launch(dconv1_rms_q8_f<Dd, 3>, B, QNT, st, (const float*)skb, (const float*)d.mbase, (const float*)dyn, (const float*)xr, dx, nxt_w, nxt_nf, nxt_B, nxt_sc, eps, rsh, B); }
        } else {
          gemv(B, dB, dsc, D_FF, {mkseg(d.downq, ao, D_H, 0)}, st);
          g_kid = 9; launch(dconv1_rms_q8_f<Dd, 1>, B, QNT, st, (const float*)ao, (const float*)d.mbase, (const float*)dyn, (const float*)xr, dx, nxt_w, nxt_nf, nxt_B, nxt_sc, eps, rsh, B);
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
        g_kid = 9; launch((dattn2_split_t<D_NH, D_NKV, D_CAUSAL, D_SW>), dim3(dspl, D_NH / 4, B), 128, st, (const float*)dq, (const half*)d.Kc, (const half*)d.Vc, (const half*)d.Kb, (const half*)d.Vb, b.part, b.ml, (const DCtl*)dctl, maxctx, B);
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
    const Mat& hmat = (draft_head.p[0] != nullptr) ? draft_head : m.head;
    if (sel) {
      g_kid = 9;
      if (use_q8 && selW_h && (D_H % 256) == 0 && nprop == 7)       launch(sel_hs_h16<Dd, 7>,  128, 64, st, (const float*)nf, (const half*)selW_h, selhs + 256);
      else if (use_q8 && selW_h && (D_H % 256) == 0 && nprop == 15) launch(sel_hs_h16<Dd, 15>, 128, 64, st, (const float*)nf, (const half*)selW_h, selhs + 256);
      else launch(sel_hs<Dd>, dim3(nprop, 8), 1024, st, (const float*)(dx + D_H), (const float*)fnorm, (const float*)selW, selhs + 256, eps);
    }
    gemv(nprop, b.xB, b.xsc, D_H, {mkseg(hmat, b.logits + m.V, m.V, 0)}, st);
    if (!sel) {
      g_kid = 7; launch(argmax1_strided, dim3(nprop, NB), 256, st, (const float*)(b.logits + m.V), Vlim, m.V, b.pb, NB);
      g_kid = 8; launch(argmax2, nprop, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0);
      g_kid = 9; launch(dflash_finish_from0, 1, 32, st, (const int*)b.out, b.ctl, dout, nprop);
    } else {
      float lscale = 1.f, lcap = 0.f; Cfg::logit_xform(m, lscale, lcap);
      g_kid = 9; launch(sel_top16_part, dim3(nprop, SELSH), 512, st, (const float*)b.logits, Vlim, m.V, selpv, selpi);
      g_kid = 9; launch(sel_top16_merge, nprop, 32, st, (const float*)selpv, (const int*)selpi, selcand, selcandv);
      if (!skip_chain) { g_kid = 9; launch(sel_chain, 1, 512, st, (const int*)selcand, (const float*)selcandv, (const float*)selhs, (const uint16_t*)selPred, (const uint16_t*)selSucc, b.ctl, dout, selstat, nprop, lscale, lcap); }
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
    const int max_len = (D_SW > 0 ? std::min(start, D_SW) : start) + B;
    const int dspl = nspl_for(max_len);
    if (!blkg) blkgs.clear();
    if (!draft_head_init) {
      draft_head_init = true;
      (void)get_sk_buf();
      const bool use_q4_head = (df_q4_tr<Cfg>::v && !getenv("GGUFLASH_DRAFT_HEAD_ORIG") && !getenv("GGUFLASH_DRAFT_BF16")) || (getenv("GGUFLASH_DRAFT_HEAD_Q4") != nullptr);
      if (e.m.head.fmt == F_Q6K && use_q4_head) draft_head = q4k_from_q6k_mat(e.m.head);
      else if (e.m.head.fmt == F_Q80 && use_q4_head) draft_head = q4k_from_q80_mat(e.m.head);
    }
    auto key = std::make_pair(B, dspl);
    if (!blkgs.count(key)) blkgs[key] = make([&] { enqueue_block(e, B, e.st, dspl); }, e.st);
    blkg = blkgs[key];
    CK(cudaGraphLaunch(blkg, e.st));
  }
  void warmup_graphs(Eng& e, bool with_b16) {
    if (!draft_head_init) {
      draft_head_init = true;
      (void)get_sk_buf();
      const bool use_q4_head = (df_q4_tr<Cfg>::v && !getenv("GGUFLASH_DRAFT_HEAD_ORIG") && !getenv("GGUFLASH_DRAFT_BF16")) || (getenv("GGUFLASH_DRAFT_HEAD_Q4") != nullptr);
      if (e.m.head.fmt == F_Q6K && use_q4_head) draft_head = q4k_from_q6k_mat(e.m.head);
      else if (e.m.head.fmt == F_Q80 && use_q4_head) draft_head = q4k_from_q80_mat(e.m.head);
    }
    for (int cb : {1, 2, 4, 8, 16}) {
      if (!ctxg.count(cb)) ctxg[cb] = make([&] { enqueue_ctx(e, cb, e.st); }, e.st);
    }
    for (int sp : {8, 16, 32, 64}) {
      auto k8 = std::make_pair(blk, sp);
      if (!blkgs.count(k8)) blkgs[k8] = make([&] { enqueue_block(e, blk, e.st, sp); }, e.st);
      if (with_b16) {
        const int alt = (blk == 16) ? 8 : 16;
        auto ka = std::make_pair(alt, sp);
        if (!blkgs.count(ka)) blkgs[ka] = make([&] { enqueue_block(e, alt, e.st, sp); }, e.st);
      }
    }
    blkg = blkgs[std::make_pair(blk, 8)];
  }
};
