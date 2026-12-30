#pragma once
// ================================================================== DFlash draft (bf16 tensor-core path)
struct DCtl { int ctx_pos0, c, start, nctx; int tok[16]; };
struct BSeg { int N, block0, ldo, mode; const uint4* w; float* out; };
struct BArgs { const uint16_t* xb; int K, R, nseg; BSeg seg[3]; };

__device__ __forceinline__ void mma_bf16(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// bf16 activation B-fragments: [ntile][kstep][lane][kh][2 x bf16];  element (row r, k)
__device__ __forceinline__ void bfrag_put(uint16_t* xb, int r, int k, int ksteps, float v) {
  const int nt = r >> 3, g = r & 7, st = k >> 4, kk = k & 15;
  const size_t idx = ((((size_t)nt * ksteps + st) * 32 + g * 4 + ((kk & 7) >> 1)) * 2 + (kk >> 3)) * 2 + (kk & 1);
  xb[idx] = __bfloat16_as_ushort(__float2bfloat16(v));
}

template <int NT, int NW>
__global__ void __launch_bounds__(NW * 32) gemv_bf16(BArgs a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  const int bid = blockIdx.x;
  BSeg s = a.seg[0];
  if (a.nseg > 1 && bid >= a.seg[1].block0) s = a.seg[1];
  if (a.nseg > 2 && bid >= a.seg[2].block0) s = a.seg[2];
  const int tile = bid - s.block0, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int ksteps = a.K >> 4;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  pdl_trigger();
  const uint4* wp = s.w + (size_t)tile * ksteps * 32 + lane;
  bool first = true;
  for (int s0 = warp * 4; s0 < ksteps; s0 += NW * 4) {
    uint4 w[4];
#pragma unroll
    for (int i = 0; i < 4; i++) w[i] = __ldg(wp + (size_t)(s0 + i) * 32);
    if (first) { pdl_wait(); first = false; }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const uint2 b = *((const uint2*)a.xb + ((size_t)n * ksteps + s0 + i) * 32 + lane);
        mma_bf16(acc[n], w[i], b.x, b.y);
      }
  }
  if (first) pdl_wait();
#pragma unroll
  for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
    for (int n = 0; n < NTS; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[warp][n * 4 + e][lane] = acc[pass * NTS + n][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
      const int e = idx >> 5, l = idx & 31;
      float v = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) v += red[w2][e][l];
      const int n = pass * NTS + (e >> 2), ei = e & 3, lg = l >> 2, lt = l & 3;
      const int row = tile * 16 + lg + (ei >> 1) * 8;
      const int col = n * 8 + lt * 2 + (ei & 1);
      if (col < a.R) { float* o = s.out + (size_t)col * s.ldo + row; if (s.mode == 0) *o = v; else *o += v; }
    }
    __syncthreads();
  }
}

// RMSNorm over 4096 -> bf16 fragments (K=4096).  grid R, block 1024
__global__ void __launch_bounds__(1024) rms_bfrag(const float* x, const float* w, uint16_t* xb, float eps) {
  constexpr int K = 4096;
  const int tid = threadIdx.x, r = blockIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_trigger();
  float wv[4];
#pragma unroll
  for (int i = 0; i < 4; i++) wv[i] = w[tid * 4 + i];
  pdl_wait();
  float v[4], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) { v[i] = x[(size_t)r * K + tid * 4 + i]; ss += v[i] * v[i]; }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) / K + eps);
#pragma unroll
  for (int i = 0; i < 4; i++) bfrag_put(xb, r, tid * 4 + i, K / 16, v[i] * rs * wv[i]);
}
// taps [R][20480] fp32 -> bf16 fragments (K=20480).  grid (R, 20), block 1024
__global__ void tap_bfrag(const float* taps, uint16_t* xb) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, k = blockIdx.y * 1024 + threadIdx.x;
  bfrag_put(xb, r, k, 20480 / 16, taps[(size_t)r * 20480 + k]);
}
__global__ void copy_tap(const float* x, float* taps, int slot) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < HID_T; i += blockDim.x) taps[(size_t)r * 20480 + slot * HID_T + i] = x[(size_t)r * HID_T + i];
}
// context K/V of newly committed rows -> persistent draft cache.  grid (R, 16): 0..7 K heads, 8..15 V heads
__global__ void dctx_store(const float* kc, const float* vc, const float* kn, half* Kc, half* Vc, const DCtl* dc, int maxctx, float base, float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  if (r >= dc->c) return;
  const int pos = dc->ctx_pos0 + r;
  if (hh >= 8) { Vc[((size_t)(hh - 8) * maxctx + pos) * HD + d] = __float2half(vc[(size_t)r * 1024 + (hh - 8) * HD + d]); return; }
  float x = kc[(size_t)r * 1024 + hh * HD + d];
  float ss = warp_sum(x * x);
  __shared__ float red[4]; __shared__ float xs[HD];
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / HD + eps);
  xs[d] = x * rs * kn[d];
  __syncthreads();
  if (d < 64) {
    float freq = powf(base, -2.0f * d / HD), sn, cs; sincosf((float)pos * freq, &sn, &cs);
    float x0 = xs[d], x1 = xs[d + 64];
    half* dst = Kc + ((size_t)hh * maxctx + pos) * HD;
    dst[d] = __float2half(x0 * cs - x1 * sn); dst[d + 64] = __float2half(x1 * cs + x0 * sn);
  }
}
// block rows: q (in place), k and v into the per-layer block buffers.  grid (16, 48)
__global__ void dblk_qkrope(float* q, const float* kk, const float* vv, const float* qn, const float* kn, half* Kb, half* Vb, const DCtl* dc, float base, float eps) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  const int pos = dc->start + r;
  if (hh >= 40) { int h = hh - 40; Vb[((size_t)h * 16 + r) * HD + d] = __float2half(vv[(size_t)r * 1024 + h * HD + d]); return; }
  const bool isq = hh < 32;
  const float x = isq ? q[(size_t)r * 4096 + hh * HD + d] : kk[(size_t)r * 1024 + (hh - 32) * HD + d];
  const float* nw = isq ? qn : kn;
  float ss = warp_sum(x * x);
  __shared__ float red[4]; __shared__ float xs[HD];
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / HD + eps);
  xs[d] = x * rs * nw[d];
  __syncthreads();
  if (d < 64) {
    float freq = powf(base, -2.0f * d / HD), sn, cs; sincosf((float)pos * freq, &sn, &cs);
    float x0 = xs[d], x1 = xs[d + 64], o0 = x0 * cs - x1 * sn, o1 = x1 * cs + x0 * sn;
    if (isq) { float* dst = q + (size_t)r * 4096 + hh * HD; dst[d] = o0; dst[d + 64] = o1; }
    else { half* dst = Kb + ((size_t)(hh - 32) * 16 + r) * HD; dst[d] = __float2half(o0); dst[d + 64] = __float2half(o1); }
  }
}
// non-causal attention of the 16 block rows over [context cache | block keys].  grid (NSPL, 8, 16)
__global__ void __launch_bounds__(128) dattn_split(const float* q, const half* Kc, const half* Vc, const half* Kb, const half* Vb, float* part, float* ml, const DCtl* dc, int maxctx) {
  pdl_trigger(); pdl_wait();
  const int s = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
  const int nctx = dc->nctx, len = nctx + 16;
  const int chunk = chunk_for(len), start = s * chunk;
  if (start >= len) return;
  const int end = min(len, start + chunk);
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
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
      int row = j >> 4, c = j & 15, tt = tile + row;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (tt < end) {
        const half* kp = tt < nctx ? Kg + (size_t)tt * HD : Kbl + (size_t)(tt - nctx) * HD;
        const half* vp = tt < nctx ? Vg + (size_t)tt * HD : Vbl + (size_t)(tt - nctx) * HD;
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
    bool valid = tile + lane < end;
    float sv = valid ? sc : -INFINITY;
    float mn = fmaxf(m, warp_max(sv));
    float p = valid ? __expf(sv - mn) : 0.f, alpha = __expf(m - mn);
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
    size_t idx = ((size_t)r * 32 + kvh * 4 + h) * NSPL + s;
    part[idx * HD + tid] = acc[h];
    if (tid == 0) { ml[idx * 2] = mlsh[h][0]; ml[idx * 2 + 1] = mlsh[h][1]; }
  }
}
__global__ void dattn_combine_bf(const float* part, const float* ml, uint16_t* xb, const DCtl* dc) {
  pdl_trigger(); pdl_wait();
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int len = dc->nctx + 16, chunk = chunk_for(len), nact = (len + chunk - 1) / chunk;
  size_t base = ((size_t)r * 32 + head) * NSPL;
  float M = -INFINITY;
  for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nact; s++) { float wgt = __expf(ml[(base + s) * 2] - M); L += ml[(base + s) * 2 + 1] * wgt; O += part[(base + s) * HD + d] * wgt; }
  bfrag_put(xb, r, head * HD + d, 4096 / 16, O / L);
}
__global__ void dattn_combine_q8(const float* part, const float* ml, int8_t* xB, float2* xsc, const DCtl* dc) {
  pdl_trigger(); pdl_wait();
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int len = dc->nctx + 16, chunk = chunk_for(len), nact = (len + chunk - 1) / chunk;
  size_t base = ((size_t)r * 32 + head) * NSPL;
  float M = -INFINITY;
  for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nact; s++) { float wgt = __expf(ml[(base + s) * 2] - M); L += ml[(base + s) * 2 + 1] * wgt; O += part[(base + s) * HD + d] * wgt; }
  quant_store(O / L, r, head * 4 + (d >> 5), 4096 / 32, xB, xsc, d & 31);
}
__global__ void __launch_bounds__(256) tap_q8_v1(const float* taps, int8_t* xB, float2* xsc) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, gi = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  quant_store(taps[(size_t)r * 20480 + gi * 32 + lane], r, gi, 20480 / 32, xB, xsc, lane);
}
__global__ void silu_bfrag(const float* gate, const float* up, uint16_t* xb) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, k = blockIdx.y * 128 + threadIdx.x;
  float g = gate[(size_t)r * 12288 + k], u = up[(size_t)r * 12288 + k];
  bfrag_put(xb, r, k, 12288 / 16, g / (1.f + __expf(-g)) * u);
}
__global__ void embed_toks_q4k(const uint8_t* emb, const DCtl* dc, float* x, int K) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x; const int nsb = K >> 8;
  const uint8_t* row = emb + (size_t)dc->tok[r] * nsb * 144;
  for (int e = threadIdx.x; e < K; e += blockDim.x) {
    int sb = e >> 8, w = e & 255, k = w >> 6, sub = (w >> 5) & 1, j = w & 31;
    const uint8_t* b = row + sb * 144;
    float d = __half2float(*(const half*)b), dm = __half2float(*(const half*)(b + 2));
    int sc, mn; scale_min_k4(2 * k + sub, b + 4, sc, mn);
    uint8_t byte = b[16 + k * 32 + j];
    x[(size_t)r * K + e] = d * sc * (sub ? (byte >> 4) : (byte & 15)) - dm * mn;
  }
}
// draft tokens = argmax rows 1..15 of the block head -> verify ctl rows 1..15, and a host-visible copy
__global__ void dflash_finish(const int* out, Ctl* tctl, int* dout) {
  pdl_trigger(); pdl_wait();
  if (threadIdx.x == 0) tctl->nrows = 16;
  if (threadIdx.x < 15) { tctl->tok[1 + threadIdx.x] = out[1 + threadIdx.x]; dout[threadIdx.x] = out[1 + threadIdx.x]; }
}



__global__ void dflash_finish_from0(const int* out, Ctl* tctl, int* dout, int nprop) {
  pdl_trigger(); pdl_wait();
  if (threadIdx.x == 0) tctl->nrows = 1 + nprop;
  if ((int)threadIdx.x < nprop) { tctl->tok[1 + threadIdx.x] = out[threadIdx.x]; dout[threadIdx.x] = out[threadIdx.x]; }
}

