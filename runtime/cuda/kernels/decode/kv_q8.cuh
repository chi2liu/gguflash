#pragma once
// int8 KV cache (--kv q8), dense family: symmetric codes, one fp32 scale per (kv head, position) for K and for V (scale = max|x| / 127,
// code = rint(x * 127 / max)). Addressing (contiguous or paged) as for the fp16 cache (cuda/abi/kv.cuh); the scale of a row is at kv_row / HD.
// Decode layout: QK with thread = (key, quarter of the head dim) reading codes from global memory, PV with thread = (16-dim chunk, key group);
// a row's result does not depend on the other rows, so verification stays identical to single-token decoding. The draft's own KV stays fp16.
// block max over 128 threads (4 warps)
__device__ __forceinline__ float block_max128(float v, float* red4) {
  v = warp_max(v); if ((threadIdx.x & 31) == 0) red4[threadIdx.x >> 5] = v; __syncthreads();
  return fmaxf(fmaxf(red4[0], red4[1]), fmaxf(red4[2], red4[3]));
}
// qkrope with the int8 cache write.  grid (R, NH+2*NKV), block 128.  Kq/Vq: int8 rows, Ksc/Vsc: one fp32 scale per row (cuda/abi/kv.cuh addressing)
template <class C = Ctl>
__global__ void qkrope_q8(float* q, const float* kk, const float* vv, const float* qn, const float* kn,
                          int8_t* Kq, int8_t* Vq, float* Ksc, float* Vsc, const C* ctl, KvAddr ka, float base, float eps, int NH, int NKV) {
  const int QD = NH * HD, KVD = NKV * HD;
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  pdl_trigger(); pdl_wait();
  const int pos = row_pos(ctl, r), seq = row_seq(ctl, r);
  __shared__ float red[4]; __shared__ float xs[HD]; __shared__ float red2[4];
  if (hh >= NH + NKV) {
    const int h = hh - NH - NKV;
    const float x = vv[(size_t)r * KVD + h * HD + d];
    const float mx = block_max128(fabsf(x), red2);
    const size_t row = kv_row(ka, seq, NKV, h, pos, HD);
    Vq[row + d] = kv_code(x, mx);
    if (d == 0) Vsc[row / HD] = mx == 0.f ? 0.f : mx / 127.f;
    return;
  }
  const bool isq = hh < NH;
  const float* src = isq ? q + (size_t)r * QD + hh * HD : kk + (size_t)r * KVD + (hh - NH) * HD;
  const float* nw = isq ? qn : kn;
  float x = src[d];
  float ss = warp_sum(x * x);
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / HD + eps);
  xs[d] = x * rs * nw[d];
  __syncthreads();
  float o0 = 0.f, o1 = 0.f;
  if (d < 64) {
    float freq = powf(base, -2.0f * d / HD);
    float sn, cs; sincosf((float)pos * freq, &sn, &cs);
    float x0 = xs[d], x1 = xs[d + 64];
    o0 = x0 * cs - x1 * sn; o1 = x1 * cs + x0 * sn;
    if (isq) { float* dst = q + (size_t)r * QD + hh * HD; dst[d] = o0; dst[d + 64] = o1; }
  }
  if (!isq) {
    const int h = hh - NH;
    const float mx = block_max128(fmaxf(fabsf(o0), fabsf(o1)), red2);
    if (d < 64) {
      int8_t* dst = Kq + kv_row(ka, seq, NKV, h, pos, HD);
      dst[d] = kv_code(o0, mx); dst[d + 64] = kv_code(o1, mx);
    }
    if (d == 0) Ksc[kv_row(ka, seq, NKV, h, pos, HD) / HD] = mx == 0.f ? 0.f : mx / 127.f;
  }
}

template <int G, class C = Ctl>
__global__ void __launch_bounds__(128) attn_split_q8(const float* q, const int8_t* Kq, const int8_t* Vq, const float* Ksc, const float* Vsc, float* part, float* ml,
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
  __shared__ __align__(16) float qs[G][HD + 16];            // dim d at d + 4*(d>>5): the four quarters fall on different banks
  __shared__ float sc_s[G][32], ps[G][32], scs[G], mlsh[G][2];
  __shared__ __align__(16) float red[16][G][HD];
  const float sm = rsqrtf((float)HD);
#pragma unroll
  for (int h = 0; h < G; h++) qs[h][tid + 4 * (tid >> 5)] = q[(size_t)r * QD + (kvh * G + h) * HD + tid] * sm;
  const int seq = row_seq(ctl, r);
  const int key = tid >> 2, quarter = tid & 3, dc = tid & 7, kg = tid >> 3;
  float m = -INFINITY, l = 0.f, acc[G][16];
#pragma unroll
  for (int h = 0; h < G; h++)
#pragma unroll
    for (int i = 0; i < 16; i++) acc[h][i] = 0.f;
  __syncthreads();
  for (int tile = start; tile < end; tile += 32) {
    // issue all global loads of the tile first
    const size_t tb = kv_row(ka, seq, NKV, kvh, tile, HD);       // the 32 rows of a tile are consecutive (codes) and so are their scales
    const int8_t* Kg = Kq + tb; const int8_t* Vg = Vq + tb; const float* Ksg = Ksc + tb / HD; const float* Vsg = Vsc + tb / HD;
    const int kk = tile + key;
    uint4 k0 = make_uint4(0, 0, 0, 0), k1 = k0; float ks = 0.f;
    if (kk < end) { const uint4* kp = (const uint4*)(Kg + (size_t)key * HD) + quarter * 2; k0 = kp[0]; k1 = kp[1]; ks = Ksg[key]; }
    const int va = tile + kg, vb = tile + kg + 16;
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
    if (va < end) v0 = *((const uint4*)(Vg + (size_t)kg * HD) + dc);
    if (vb < end) v1 = *((const uint4*)(Vg + (size_t)(kg + 16) * HD) + dc);
    float vsl = (tile + lane < end) ? Vsg[lane] : 0.f;
    // scores: partial dot over this thread's 32 dims for every head of the group
    float a[G];
#pragma unroll
    for (int h = 0; h < G; h++) a[h] = 0.f;
    {
      const int8_t* kb0 = (const int8_t*)&k0; const int8_t* kb1 = (const int8_t*)&k1;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int8_t* kb = (j < 4) ? kb0 + 4 * j : kb1 + 4 * (j - 4);
        const float c0 = (float)kb[0], c1 = (float)kb[1], c2 = (float)kb[2], c3 = (float)kb[3];
#pragma unroll
        for (int h = 0; h < G; h++) {
          const float4 qv = *(const float4*)&qs[h][quarter * 36 + 4 * j];
          a[h] += c0 * qv.x + c1 * qv.y + c2 * qv.z + c3 * qv.w;
        }
      }
    }
#pragma unroll
    for (int h = 0; h < G; h++) {
      a[h] += __shfl_xor_sync(0xffffffffu, a[h], 1); a[h] += __shfl_xor_sync(0xffffffffu, a[h], 2);
      if (quarter == 0) sc_s[h][key] = a[h] * ks;
    }
    __syncthreads();
    if (w < G) {
      const bool valid = tile + lane < end;
      const float sv = valid ? sc_s[w][lane] : -INFINITY;
      const float mn = fmaxf(m, warp_max(sv));
      const float p = valid ? __expf(sv - mn) : 0.f;
      const float alpha = __expf(m - mn);
      l = l * alpha + warp_sum(p);
      m = mn;
      ps[w][lane] = p * vsl;                                  // the value scale is folded into the weight
      if (lane == 0) scs[w] = alpha;
    }
    __syncthreads();
    {
      const int8_t* vb0 = (const int8_t*)&v0; const int8_t* vb1 = (const int8_t*)&v1;
#pragma unroll
      for (int h = 0; h < G; h++) {
        const float al = scs[h], pa = ps[h][kg], pb = ps[h][kg + 16];
#pragma unroll
        for (int i = 0; i < 16; i++) acc[h][i] = acc[h][i] * al + pa * (float)vb0[i] + pb * (float)vb1[i];
      }
    }
    __syncthreads();
  }
  if (w < G && lane == 0) { mlsh[w][0] = m; mlsh[w][1] = l; }
#pragma unroll
  for (int h = 0; h < G; h++)
#pragma unroll
    for (int i = 0; i < 16; i++) red[kg][h][dc * 16 + i] = acc[h][i];
  __syncthreads();
#pragma unroll
  for (int h = 0; h < G; h++) {
    float t = 0.f;
#pragma unroll
    for (int g2 = 0; g2 < 16; g2++) t += red[g2][h][tid];
    const size_t idx = ((size_t)r * NH + kvh * G + h) * NSPL + s;
    part[idx * HD + tid] = t;
    if (tid == 0) { ml[idx * 2] = mlsh[h][0]; ml[idx * 2 + 1] = mlsh[h][1]; }
  }
}
