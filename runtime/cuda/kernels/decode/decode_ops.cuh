#pragma once
// ------------------------------------------------------------------ small kernels
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
  if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
  else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

__device__ __forceinline__ int v6d(const uint8_t* b, int e) {
  const int n = e >> 7, w = e & 127, q = w >> 5, l = w & 31;
  const uint8_t* ql = b + n * 64; const uint8_t* qh = b + 128 + n * 32;
  switch (q) {
    case 0: return (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
    case 1: return (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
    case 2: return (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
    default: return (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
  }
}
__global__ void embed_q6k(const uint8_t* emb, const Ctl* ctl, float* x, int K) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x; const int nsb = K >> 8;
  const uint8_t* row = emb + (size_t)ctl->tok[r] * nsb * 210;
  for (int e = threadIdx.x; e < K; e += blockDim.x) {
    const uint8_t* b = row + (e >> 8) * 210; int w = e & 255;
    float d = __half2float(*(const half*)(b + 208));
    x[(size_t)r * K + e] = d * (int)(int8_t)b[192 + (w >> 4)] * (v6d(b, w) - 32);
  }
}
__global__ void embed_q4k(const uint8_t* emb, const Ctl* ctl, float* x, int K) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x;
  const int nsb = K >> 8;
  const uint8_t* row = emb + (size_t)ctl->tok[r] * nsb * 144;
  for (int e = threadIdx.x; e < K; e += blockDim.x) {
    int sb = e >> 8, w = e & 255, k = w >> 6, sub = (w >> 5) & 1, j = w & 31;
    const uint8_t* b = row + sb * 144;
    float d = __half2float(*(const half*)b), dm = __half2float(*(const half*)(b + 2));
    int sc, m;
    scale_min_k4(2 * k + sub, b + 4, sc, m);
    uint8_t byte = b[16 + k * 32 + j];
    int q = sub ? (byte >> 4) : (byte & 15);
    x[(size_t)r * K + e] = d * sc * q - dm * m;
  }
}

// y = rmsnorm(x) * w -> B-fragment int8.  one block per row, 1024 threads (32 warps), K=4096
template <int GPW>
__global__ void __launch_bounds__(1024) rmsnorm_quant(const float* x, const float* w, int8_t* xB, float2* xsc, float eps) {
  pdl_trigger();
  const float wprefetch = w[threadIdx.x * (GPW * 1024 / 1024) % (GPW * 1024)]; (void)wprefetch;
  pdl_wait();
  constexpr int K = GPW * 1024, NG = K / 32;
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* xr = x + (size_t)r * K;
  float v[GPW], wv[GPW]; float ss = 0.f;
#pragma unroll
  for (int i = 0; i < GPW; i++) {
    int gi = warp * GPW + i;
    v[i] = xr[gi * 32 + lane]; wv[i] = w[gi * 32 + lane]; ss += v[i] * v[i];
  }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float tot = warp_sum(red[lane]);
  float rs = rsqrtf(tot / K + eps);
#pragma unroll
  for (int i = 0; i < GPW; i++) quant_store(v[i] * rs * wv[i], r, warp * GPW + i, NG, xB, xsc, lane);
}

// per-head q/k rmsnorm + rope + kv write.  grid (R, 48): 0..31 q, 32..39 k, 40..47 v.  block 128
template <class C = Ctl>   // C: Ctl or LCtl (lanes)
__global__ void qkrope_kernel(float* q, const float* kk, const float* vv, const float* qn, const float* kn,
                              half* Kc, half* Vc, const C* ctl, KvAddr ka, float base, float eps, int NH, int NKV) {
  const int QD = NH * HD, KVD = NKV * HD;
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  pdl_trigger(); pdl_wait();
  const int pos = row_pos(ctl, r);
  const int seq = row_seq(ctl, r);
  if (hh >= NH + NKV) {
    int h = hh - NH - NKV;
    Vc[kv_row(ka, seq, NKV, h, pos, HD) + d] = __float2half(vv[(size_t)r * KVD + h * HD + d]);
    return;
  }
  const bool isq = hh < NH;
  const float* src = isq ? q + (size_t)r * QD + hh * HD : kk + (size_t)r * KVD + (hh - NH) * HD;
  const float* nw = isq ? qn : kn;
  float x = src[d];
  float ss = warp_sum(x * x);
  __shared__ float red[4]; __shared__ float xs[HD];
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / HD + eps);
  xs[d] = x * rs * nw[d];
  __syncthreads();
  if (d < 64) {
    float freq = powf(base, -2.0f * d / HD);
    float sn, cs; sincosf((float)pos * freq, &sn, &cs);
    float x0 = xs[d], x1 = xs[d + 64];
    float o0 = x0 * cs - x1 * sn, o1 = x1 * cs + x0 * sn;
    if (isq) { float* dst = q + (size_t)r * QD + hh * HD; dst[d] = o0; dst[d + 64] = o1; }
    else { half* dst = Kc + kv_row(ka, seq, NKV, hh - NH, pos, HD); dst[d] = __float2half(o0); dst[d + 64] = __float2half(o1); }
  }
}

// flash-decode split kernel. grid (NSPL, 8 kv heads, R), block 128 (warp = q head of the GQA group)
template <int G, class C = Ctl>
__global__ void __launch_bounds__(128) attn_split(const float* q, const half* Kc, const half* Vc, float* part, float* ml,
                                                  const C* ctl, KvAddr ka, int NH, int NKV) {
  const int QD = NH * HD;
  const int s = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
  pdl_trigger(); pdl_wait();
  const int len = row_pos(ctl, r) + 1;
  const int chunk = chunk_for(len);
  const int start = s * chunk;
  if (start >= len) return;
  const int end = min(len, start + chunk);
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  __shared__ float qs[G][HD];
  __shared__ __align__(16) half Ks[32][HD + 8];
  __shared__ __align__(16) half Vs[32][HD];
  __shared__ float ps[G][32]; __shared__ float scs[G]; __shared__ float mlsh[G][2];
  const float sm = rsqrtf((float)HD);
#pragma unroll
  for (int h = 0; h < G; h++) qs[h][tid] = q[(size_t)r * QD + (kvh * G + h) * HD + tid] * sm;
  const int seq = row_seq(ctl, r);
  float m = -INFINITY, l = 0.f, acc[G];
#pragma unroll
  for (int h = 0; h < G; h++) acc[h] = 0.f;
  for (int tile = start; tile < end; tile += 32) {
    const size_t tb = kv_row(ka, seq, NKV, kvh, tile, HD); const half* Kp = Kc + tb; const half* Vp = Vc + tb;   // the 32 rows of a tile are consecutive
    for (int j = tid; j < 512; j += 128) {
      int row = j >> 4, c = j & 15;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (tile + row < end) {
        kv = *((const uint4*)(Kp + (size_t)row * HD) + c);
        vv = *((const uint4*)(Vp + (size_t)row * HD) + c);
      }
      *(uint4*)&Ks[row][c * 8] = kv; *(uint4*)&Vs[row][c * 8] = vv;
    }
    __syncthreads();
    if (w < G) {
      float sc = 0.f;
#pragma unroll
      for (int c = 0; c < 16; c++) {
        uint4 kv = *(const uint4*)&Ks[lane][c * 8];
        const half2* k2 = (const half2*)&kv;
#pragma unroll
        for (int i = 0; i < 4; i++) { float2 kf = __half22float2(k2[i]); sc += kf.x * qs[w][c * 8 + 2 * i] + kf.y * qs[w][c * 8 + 2 * i + 1]; }
      }
      bool valid = tile + lane < end;
      float sv = valid ? sc : -INFINITY;
      float mn = fmaxf(m, warp_max(sv));
      float p = valid ? __expf(sv - mn) : 0.f;
      float alpha = __expf(m - mn);
      l = l * alpha + warp_sum(p);
      m = mn;
      ps[w][lane] = p;
      if (lane == 0) scs[w] = alpha;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < G; h++) {
      float a2 = acc[h] * scs[h];
#pragma unroll 8
      for (int t = 0; t < 32; t++) a2 += ps[h][t] * __half2float(Vs[t][tid]);
      acc[h] = a2;
    }
    __syncthreads();
  }
  if (w < G && lane == 0) { mlsh[w][0] = m; mlsh[w][1] = l; }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < G; h++) {
    size_t idx = ((size_t)r * NH + kvh * G + h) * NSPL + s;
    part[idx * HD + tid] = acc[h];
    if (tid == 0) { ml[idx * 2] = mlsh[h][0]; ml[idx * 2 + 1] = mlsh[h][1]; }
  }
}

// ordered merge of the splits; quantize result for the o-projection. grid (32 heads, R), block 128
template <class C = Ctl>   // C: Ctl or LCtl (lanes)
__global__ void attn_combine(const float* part, const float* ml, int8_t* aB, float2* asc, const C* ctl, int NH) {
  const int QD = NH * HD;
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  pdl_trigger(); pdl_wait();
  const int len = row_pos(ctl, r) + 1;
  const int nact = (len + chunk_for(len) - 1) / chunk_for(len);
  size_t base = ((size_t)r * NH + head) * NSPL;
  float M = -INFINITY;
  for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nact; s++) {
    float wgt = __expf(ml[(base + s) * 2] - M);
    L += ml[(base + s) * 2 + 1] * wgt;
    O += part[(base + s) * HD + d] * wgt;
  }
  quant_store(O / L, r, head * 4 + (d >> 5), QD / 32, aB, asc, d & 31);
}

// silu(gate)*up -> B-fragment int8.  grid (R, FFN/128), block 128
__global__ void silu_quant(const float* gate, const float* up, int8_t* fB, float2* fsc, int FFN) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x;
  const int gi = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  size_t o = (size_t)r * FFN + gi * 32 + lane;
  float g = gate[o], u = up[o];
  quant_store(g / (1.f + __expf(-g)) * u, r, gi, FFN / 32, fB, fsc, lane);
}

struct Best { float v; int i; };
__global__ void copy_drafts(const int* dhist, Ctl* tctl, int k) {
  if (threadIdx.x < k) tctl->tok[1 + threadIdx.x] = dhist[(size_t)threadIdx.x * MAXR];
}
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }
__global__ void argmax1_strided(const float* logits, int Vlim, int Vstride, Best* pb, int nb) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, b = blockIdx.y;
  float bv = -INFINITY; int bi = 0x7fffffff;
  for (int i = b * blockDim.x + threadIdx.x; i < Vlim; i += nb * blockDim.x) {
    float v = logits[(size_t)r * Vstride + i];
    if (better(v, i, bv, bi)) { bv = v; bi = i; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[32]; __shared__ int si[32];
  if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < (int)(blockDim.x >> 5); i++) if (better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; }
    pb[r * nb + b] = {bv, bi};
  }
}
__global__ void argmax1(const float* logits, int V, Best* pb, int nb) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, b = blockIdx.y;
  float bv = -INFINITY; int bi = 0x7fffffff;
  for (int i = b * blockDim.x + threadIdx.x; i < V; i += nb * blockDim.x) {
    float v = logits[(size_t)r * V + i];
    if (better(v, i, bv, bi)) { bv = v; bi = i; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[32]; __shared__ int si[32];
  if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < (int)(blockDim.x >> 5); i++) if (better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; }
    pb[r * nb + b] = {bv, bi};
  }
}
// plain: batched decode, token fed back on device, history appended per row
__global__ void argmax2(const Best* pb, int nb, int* out, Ctl* ctl, int* hist, int plain) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x;
  float bv = -INFINITY; int bi = 0x7fffffff;
  for (int i = threadIdx.x; i < nb; i += blockDim.x) {
    Best b = pb[r * nb + i];
    if (better(b.v, b.i, bv, bi)) { bv = b.v; bi = b.i; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (threadIdx.x == 0) {
    out[r] = bi;
    if (plain == 1) { hist[(size_t)ctl->stepr[r] * MAXR + r] = bi; ctl->tok[r] = bi; ctl->pos[r] += 1; ctl->stepr[r] += 1; }
    else if (plain == 2 && r == ctl->nrows - 1) {   // chain: continue as a single batched row from the last valid position
      int np = ctl->pos0 + ctl->nrows;
      hist[(size_t)ctl->stepr[0] * MAXR] = bi; ctl->stepr[0] += 1;
      ctl->tok[0] = bi; ctl->pos[0] = np; ctl->batched = 1;
    }
  }
}



template <int NW, int GPW>
__global__ void __launch_bounds__(NW * 32) rmsnorm_quant_n(const float* x, const float* w, int8_t* xB, float2* xsc, float eps) {
  pdl_trigger(); pdl_wait();
  constexpr int K = NW * GPW * 32, NG = K / 32;
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* xr = x + (size_t)r * K;
  float v[GPW], wv[GPW]; float ss = 0.f;
#pragma unroll
  for (int i = 0; i < GPW; i++) {
    int gi = warp * GPW + i;
    v[i] = xr[gi * 32 + lane]; wv[i] = w[gi * 32 + lane]; ss += v[i] * v[i];
  }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float tot = warp_sum(lane < NW ? red[lane] : 0.f);
  float rs = rsqrtf(tot / K + eps);
#pragma unroll
  for (int i = 0; i < GPW; i++) quant_store(v[i] * rs * wv[i], r, warp * GPW + i, NG, xB, xsc, lane);
}

__global__ void __launch_bounds__(256) scale_softcap_logits(float* lg, size_t n, float scale, float cap) {
  pdl_trigger(); pdl_wait();
  const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (idx >= n) return;
  float v = lg[idx] * scale;
  if (cap > 0.f) v = cap * tanhf(v / cap);
  lg[idx] = v;
}
