#pragma once
// int8 KV cache (--kv q8) for the hybrid families: same format and addressing as the dense family (cuda/kernels/decode/kv_q8.cuh), templated on the model shape.
// QK: thread = (key = tid>>3, eighth of the 256 dims); PV: thread = (16-dim chunk, key group), two keys per tile, the 16 key groups summed in a fixed order.
#include "cuda/kernels/shared/qwen35_kernels.cuh"
__device__ __forceinline__ float block_max256(float v, float* red8) {
  v = warp_max(v); if ((threadIdx.x & 31) == 0) red8[threadIdx.x >> 5] = v; __syncthreads();
  float m = red8[0];
#pragma unroll
  for (int i = 1; i < 8; i++) m = fmaxf(m, red8[i]);
  return m;
}
template <class Dm, class C = Ctl>
__global__ void qkrope35_q8(const float* qg, const float* kk, const float* vv, const float* qnw, const float* knw, float* qout, float* gout,
                            int8_t* Kq, int8_t* Vq, float* Ksc, float* Vsc, const C* ctl, KvAddr ka, float base, float eps, const RopeAux* ra) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
  const int pos = row_pos(ctl, r), seq = row_seq(ctl, r);
  __shared__ float red[8]; __shared__ float xs[Q_HD]; __shared__ float red2[8];
  if (hh >= Q_NH + Q_NKV) {
    const int h = hh - (Q_NH + Q_NKV); const float x = vv[(size_t)r * Q_KVD + h * Q_HD + d];
    const float mx = block_max256(fabsf(x), red2);
    const size_t row = kv_row(ka, seq, Q_NKV, h, pos, Q_HD);
    Vq[row + d] = kv_code(x, mx);
    if (d == 0) Vsc[row / Q_HD] = mx == 0.f ? 0.f : mx / 127.f;
    return;
  }
  const bool isq = hh < Q_NH;
  float x;
  if (isq) { x = qg[(size_t)r * (2 * Q_QD) + hh * 512 + d]; gout[((size_t)r * Q_NH + hh) * Q_HD + d] = qg[(size_t)r * (2 * Q_QD) + hh * 512 + 256 + d]; }
  else x = kk[(size_t)r * Q_KVD + (hh - Q_NH) * Q_HD + d];
  float ss = warp_sum(x * x);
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
  if (isq) { qout[((size_t)r * Q_NH + hh) * Q_HD + d] = o; return; }
  const int h = hh - Q_NH;
  const float mx = block_max256(fabsf(o), red2);
  const size_t row = kv_row(ka, seq, Q_NKV, h, pos, Q_HD);
  Kq[row + d] = kv_code(o, mx);
  if (d == 0) Ksc[row / Q_HD] = mx == 0.f ? 0.f : mx / 127.f;
}
// split-K flash-decode on the int8 cache, GQA HPK:1, head_dim 256, block 256.
// QK: thread = (key = tid>>3, eighth = tid&7 of the 256 dims) reading 32 codes straight from global memory; PV: thread = (16-dim chunk = tid&15, key group = tid>>4), two keys per tile.
template <class Dm, class C = Ctl>
__global__ void __launch_bounds__(256) attn35_split_q8(const float* q, const int8_t* Kq, const int8_t* Vq, const float* Ksc, const float* Vsc, float* part, float* ml, const C* ctl, KvAddr ka) {
  QWEN35_DIMS(Dm);
  pdl_trigger(); pdl_wait();
  const int s = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
  const int len = row_pos(ctl, r) + 1, chunk = chunk_for(len), start = s * chunk;
  if (start >= len) return;
  const int end = min(len, start + chunk), tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  __shared__ __align__(16) float qs[HPK][Q_HD + 32];          // dim d at d + 4*(d>>5)
  __shared__ float sc_s[HPK][32], ps[HPK][32], scs[HPK], mlsh[HPK][2];
  __shared__ __align__(16) float red[16][Q_HD];
  for (int h = 0; h < HPK; h++) qs[h][tid + 4 * (tid >> 5)] = q[((size_t)r * Q_NH + kvh * HPK + h) * Q_HD + tid] * 0.0625f;
  const int seq = row_seq(ctl, r);
  const int key = tid >> 3, eighth = tid & 7, dc = tid & 15, kg = tid >> 4;
  float m = -INFINITY, l = 0.f, acc[HPK][16];
#pragma unroll
  for (int h = 0; h < HPK; h++)
#pragma unroll
    for (int i = 0; i < 16; i++) acc[h][i] = 0.f;
  __syncthreads();
  for (int tile = start; tile < end; tile += 32) {
    const size_t tb = kv_row(ka, seq, Q_NKV, kvh, tile, Q_HD);   // the 32 rows of a tile are consecutive (codes) and so are their scales
    const int8_t* Kg = Kq + tb; const int8_t* Vg = Vq + tb; const float* Ksg = Ksc + tb / Q_HD; const float* Vsg = Vsc + tb / Q_HD;
    const int kk = tile + key;
    uint4 k0 = make_uint4(0, 0, 0, 0), k1 = k0; float ks = 0.f;
    if (kk < end) { const uint4* kp = (const uint4*)(Kg + (size_t)key * Q_HD) + eighth * 2; k0 = kp[0]; k1 = kp[1]; ks = Ksg[key]; }
    const int va = tile + kg, vb = tile + kg + 16;
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
    if (va < end) v0 = *((const uint4*)(Vg + (size_t)kg * Q_HD) + dc);
    if (vb < end) v1 = *((const uint4*)(Vg + (size_t)(kg + 16) * Q_HD) + dc);
    const float vsl = (tile + lane < end) ? Vsg[lane] : 0.f;
    float a[HPK] = {0, 0, 0, 0, 0, 0};
    {
      const int8_t* kb0 = (const int8_t*)&k0; const int8_t* kb1 = (const int8_t*)&k1;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int8_t* kb = (j < 4) ? kb0 + 4 * j : kb1 + 4 * (j - 4);
        const float c0 = (float)kb[0], c1 = (float)kb[1], c2 = (float)kb[2], c3 = (float)kb[3];
#pragma unroll
        for (int h = 0; h < HPK; h++) {
          const float4 qv = *(const float4*)&qs[h][eighth * 36 + 4 * j];
          a[h] += c0 * qv.x + c1 * qv.y + c2 * qv.z + c3 * qv.w;
        }
      }
    }
#pragma unroll
    for (int h = 0; h < HPK; h++) {
      a[h] += __shfl_xor_sync(0xffffffffu, a[h], 1); a[h] += __shfl_xor_sync(0xffffffffu, a[h], 2); a[h] += __shfl_xor_sync(0xffffffffu, a[h], 4);
      if (eighth == 0) sc_s[h][key] = a[h] * ks;
    }
    __syncthreads();
    if (w < HPK) {
      const bool valid = tile + lane < end;
      const float sv = valid ? sc_s[w][lane] : -INFINITY, mn = fmaxf(m, warp_max(sv));
      const float p = valid ? __expf(sv - mn) : 0.f, alpha = __expf(m - mn);
      l = l * alpha + warp_sum(p); m = mn;
      ps[w][lane] = p * vsl; if (lane == 0) scs[w] = alpha;
    }
    __syncthreads();
    {
      const int8_t* vb0 = (const int8_t*)&v0; const int8_t* vb1 = (const int8_t*)&v1;
#pragma unroll
      for (int h = 0; h < HPK; h++) {
        const float al = scs[h], pa = ps[h][kg], pb = ps[h][kg + 16];
#pragma unroll
        for (int i = 0; i < 16; i++) acc[h][i] = acc[h][i] * al + pa * (float)vb0[i] + pb * (float)vb1[i];
      }
    }
    __syncthreads();
  }
  if (w < HPK && lane == 0) { mlsh[w][0] = m; mlsh[w][1] = l; }
#pragma unroll
  for (int h = 0; h < HPK; h++) {
#pragma unroll
    for (int i = 0; i < 16; i++) red[kg][dc * 16 + i] = acc[h][i];
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int g2 = 0; g2 < 16; g2++) t += red[g2][tid];
    const size_t idx = ((size_t)r * Q_NH + kvh * HPK + h) * Q_SPL + s;
    part[idx * Q_HD + tid] = t;
    if (tid == 0) { ml[idx * 2] = mlsh[h][0]; ml[idx * 2 + 1] = mlsh[h][1]; }
    __syncthreads();
  }
}
