#pragma once
// DeepSeek-V4.1-Flash & DSpark GPU kernels (strictly row-invariant across R, CUDA-Graph safe).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include "model/deepseek41/dims.cuh"
#include "model/deepseek41/qmat_mma.cuh"
#include "model/deepseek41/p2p.cuh"

// ================================================================== Engram Device Descriptor
struct EngramDev {
  int ple_type;                         // 13 (Q5_K, 176B), 8 (Q8_0, 272B), 20 (IQ4_NL, 144B), 14 (Q6_K, 210B)
  int row_bytes;
  uint64_t rows_per_gpu;
  const uint8_t* shards[D_MAX_NG];      // NVLink P2P GPU shards or zero-copy pinned CPU shards
  const int* tok_map;                   // [D_VOC]
  const uint64_t* mults;                // [D_ENG_NL * D_ENG_NGRAM]
  const uint32_t* offs;                 // [D_ENG_NL * D_ENG_NH]
  const uint32_t* primes;               // [D_ENG_NL * D_ENG_NH]
  int pad_cid;
};

// ================================================================== Token Embedding -> 4-Stream HC Init + History Update
__global__ void tok_embd_hc_init_k(const uint8_t* __restrict__ embd_raw, int embd_type,
                                   const int* __restrict__ toks, const int* __restrict__ pos_dev,
                                   int* __restrict__ tok_hist, float* __restrict__ H_cur, int R) {
  const int r = blockIdx.y;
  const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= R || g >= (D_H >> 5)) return;
  const int tok = toks[r];
  if (g == 0 && lane == 0 && tok_hist != nullptr) {
    tok_hist[pos_dev[r]] = tok;
  }
  const int col = g * 32 + lane;
  float v = 0.0f;
  if (embd_type == 8) { // Q8_0 (34 B per 32 elems)
    const uint8_t* blk = embd_raw + ((size_t)tok * (D_H >> 5) + g) * 34;
    const uint16_t dh = qm_ld_u16(blk);
    v = __half2float(*(const half*)&dh) * (float)(int8_t)blk[2 + lane];
  } else if (embd_type == 14) { // Q6_K (210 B per 256 elems)
    const int sb = col >> 8, e = col & 255;
    const uint8_t* blk = embd_raw + ((size_t)tok * (D_H >> 8) + sb) * 210;
    const uint16_t dh = qm_ld_u16(blk + 208);
    const float d = __half2float(*(const half*)&dh);
    v = d * (float)(int8_t)blk[192 + (e >> 4)] * (float)(qm_v6(blk, e) - 32);
  } else if (embd_type == 13) { // Q5_K (176 B per 256 elems)
    const int sb = col >> 8, j = (col >> 5) & 7, l = col & 31, pair = j >> 1, hi = j & 1;
    const uint8_t* blk = embd_raw + ((size_t)tok * (D_H >> 8) + sb) * 176;
    const uint16_t dh = qm_ld_u16(blk), dmh = qm_ld_u16(blk + 2);
    const float d = __half2float(*(const half*)&dh), dmin = __half2float(*(const half*)&dmh);
    uint8_t sc, mn; qm_get_sc_min_k4(blk + 4, j, sc, mn);
    const uint8_t qlb = blk[48 + pair * 32 + l];
    const int q4 = hi ? (qlb >> 4) : (qlb & 0xFu);
    const int q5 = ((blk[16 + l] >> j) & 1u) << 4;
    v = (d * (float)sc) * (float)(q4 + q5) - (dmin * (float)mn);
  } else if (embd_type == 12) { // Q4_K (144 B per 256 elems)
    const int sb = col >> 8, j = (col >> 5) & 7, l = col & 31, pair = j >> 1, hi = j & 1;
    const uint8_t* blk = embd_raw + ((size_t)tok * (D_H >> 8) + sb) * 144;
    const uint16_t dh = qm_ld_u16(blk), dmh = qm_ld_u16(blk + 2);
    const float d = __half2float(*(const half*)&dh), dmin = __half2float(*(const half*)&dmh);
    uint8_t sc, mn; qm_get_sc_min_k4(blk + 4, j, sc, mn);
    const uint8_t qlb = blk[16 + pair * 32 + l];
    const int q4 = hi ? (qlb >> 4) : (qlb & 0xFu);
    v = (d * (float)sc) * (float)q4 - (dmin * (float)mn);
  }
#pragma unroll
  for (int hc = 0; hc < D_HC; hc++) {
    H_cur[((size_t)r * D_HC + hc) * D_H + col] = v;
  }
}

// ================================================================== Engram P2P Lookup (Q5_K / Q8_0) + Quantize into xB/xsc
// Grid: dim3(D_ENG_NH, R), Block: 256 (1 thread per element of D_ENG_HD = 256)
__global__ void engram_lookup_quant_k(EngramDev ed, int eidx,
                                      const int* __restrict__ pos_dev, const int* __restrict__ tok_hist,
                                      int8_t* __restrict__ xB, float* __restrict__ xsc) {
  const int head = blockIdx.x; // 0..23
  const int r    = blockIdx.y;
  const int tid  = threadIdx.x; // 0..255
  __shared__ uint64_t s_row_id;
  if (tid == 0) {
    const int pos = pos_dev[r];
    uint64_t ctoks[D_ENG_NGRAM];
    bool blocked = false;
    for (int s = 0; s < D_ENG_NGRAM; s++) {
      int c = -1;
      if (pos - s >= 0) {
        const int t = tok_hist[pos - s];
        if (t >= 0 && t < D_VOC) c = ed.tok_map[t];
      }
      if (c < 0) blocked = true;
      ctoks[s] = (uint64_t)(blocked ? ed.pad_cid : c);
    }
    const uint64_t* m = ed.mults + eidx * D_ENG_NGRAM;
    const int o_target = 1 + (head / D_ENG_HPN); // 1, 2, or 3
    uint64_t rolling = ctoks[0] * m[0];
    for (int o = 1; o <= o_target; o++) rolling ^= ctoks[o] * m[o];
    const int ci = eidx * D_ENG_NH + head;
    s_row_id = (rolling % (uint64_t)ed.primes[ci]) + (uint64_t)ed.offs[ci];
  }
  __syncthreads();
  const uint64_t rid = s_row_id;
  const int owner = (int)(rid / ed.rows_per_gpu);
  const uint64_t lrow = rid - (uint64_t)owner * ed.rows_per_gpu;
  const uint8_t* raw = ed.shards[owner] + lrow * (uint64_t)ed.row_bytes;

  float v = 0.0f;
  if (ed.ple_type == 13) { // Q5_K (176 B per 256 elems)
    const uint16_t dh = qm_ld_u16(raw), dmh = qm_ld_u16(raw + 2);
    const float d = __half2float(*(const half*)&dh), dmin = __half2float(*(const half*)&dmh);
    const uint8_t* scales = raw + 4;
    const uint8_t* qh = raw + 16;
    const uint8_t* qs = raw + 48;
    const int j = tid >> 5, l = tid & 31, pair = j >> 1, hi = j & 1;
    uint8_t sc, mn;
    if (j < 4) { sc = scales[j] & 63u; mn = scales[j + 4] & 63u; }
    else { sc = (scales[j + 4] & 0xFu) | ((scales[j - 4] >> 6) << 4); mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4); }
    const uint8_t qlb = qs[pair * 32 + l];
    const int q4 = hi ? (qlb >> 4) : (qlb & 0xFu);
    const int q5 = ((qh[l] >> j) & 1u) << 4;
    v = (d * (float)sc) * (float)(q4 + q5) - (dmin * (float)mn);
  } else if (ed.ple_type == 20) { // IQ4_NL (8 blocks of 18 B = 144 B per 256 elems)
    const int j = tid >> 5, l = tid & 31;
    const uint8_t* blk = raw + j * 18;
    const uint16_t dh = qm_ld_u16(blk);
    const float d = __half2float(*(const half*)&dh);
    const int q = (l < 16) ? (blk[2 + l] & 0xFu) : (blk[2 + l - 16] >> 4);
    v = d * (float)D_KVALUES_IQ4NL[q];
  } else if (ed.ple_type == 14) { // Q6_K (210 B per 256 elems)
    const uint16_t dh = qm_ld_u16(raw + 208);
    const float d = __half2float(*(const half*)&dh);
    v = d * (float)(int8_t)raw[192 + (tid >> 4)] * (float)(qm_v6(raw, tid) - 32);
  } else { // Q8_0 (8 blocks of 34 B = 272 B)
    const int j = tid >> 5, l = tid & 31;
    const uint8_t* blk = raw + j * 34;
    const uint16_t dh = qm_ld_u16(blk);
    v = __half2float(*(const half*)&dh) * (float)(int8_t)blk[2 + l];
  }
  const int group = head * 8 + (tid >> 5);
  qm_quant_store32(v, r, group, D_ENG_DIM >> 5, xB, xsc, tid & 31);
}

// Engram gate + residual add: Grid dim3(D_HC, R), Block 256
__global__ void engram_gate_add_k(float* __restrict__ H_cur, const float* __restrict__ eng_kv,
                                  const float* __restrict__ egate) {
  const int hc = blockIdx.x, r = blockIdx.y;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  float* x = H_cur + ((size_t)r * D_HC + hc) * D_H;
  const float* key = eng_kv + (size_t)r * D_ENG_KV + (size_t)hc * D_H;
  const float* val = eng_kv + (size_t)r * D_ENG_KV + (size_t)D_HC * D_H;
  const float* eg  = egate + (size_t)hc * D_H;

  float sx = 0.0f, sk = 0.0f;
  for (int i = threadIdx.x; i < D_H; i += 256) {
    float xv = x[i], kv = key[i];
    sx += xv * xv; sk += kv * kv;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { sx += __shfl_xor_sync(0xffffffffu, sx, o); sk += __shfl_xor_sync(0xffffffffu, sk, o); }
  __shared__ float wsx[8], wsk[8], s_rx, s_rk, s_gate;
  if (lid == 0) { wsx[warp] = sx; wsk[warp] = sk; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float tx = 0.f, tk = 0.f;
    for (int w = 0; w < 8; w++) { tx += wsx[w]; tk += wsk[w]; }
    s_rx = rsqrtf(tx * (1.0f / (float)D_H) + D_RMS_EPS);
    s_rk = rsqrtf(tk * (1.0f / (float)D_H) + D_RMS_EPS);
  }
  __syncthreads();
  const float rx = s_rx, rk = s_rk;
  float dot = 0.0f;
  for (int i = threadIdx.x; i < D_H; i += 256) {
    dot += (x[i] * rx) * (key[i] * rk) * eg[i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
  if (lid == 0) wsx[warp] = dot;
  __syncthreads();
  if (threadIdx.x == 0) {
    float td = 0.f;
    for (int w = 0; w < 8; w++) td += wsx[w];
    td *= rsqrtf((float)D_H);
    const float mag = sqrtf(fmaxf(fabsf(td), 1e-6f));
    const float sgn = (td < 0.0f) ? -1.0f : 1.0f;
    s_gate = 1.0f / (1.0f + expf(-(mag * sgn)));
  }
  __syncthreads();
  const float g = s_gate;
  for (int i = threadIdx.x; i < D_H; i += 256) x[i] += val[i] * g;
}

// ================================================================== Single-Pass mHC (Exact 20-iter Sinkhorn-Knopp)
// Step 1 (L0 initial + post-Engram): float4 flat RMSNorm sum-of-squares -> ss_part[r*5 + 0..4]
__global__ void hc_flat_rms_k(const float* __restrict__ H, float* __restrict__ ss_part) {
  const int r = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const float4* h4 = (const float4*)(H + (size_t)r * D_HCF);
  float ss = 0.0f;
  constexpr int N4 = D_HCF >> 2;
  for (int i = threadIdx.x; i < N4; i += 256) {
    float4 v = h4[i];
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  __shared__ float ws[8];
  if (lid == 0) ws[warp] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = ws[0] + ws[1] + ws[2] + ws[3] + ws[4] + ws[5] + ws[6] + ws[7];
    ss_part[r * 5 + 0] = t;
    ss_part[r * 5 + 1] = 0.0f; ss_part[r * 5 + 2] = 0.0f; ss_part[r * 5 + 3] = 0.0f; ss_part[r * 5 + 4] = 0.0f;
  }
}

// Step 2: float4 split-K=4 mix projection consuming deterministic 5-partial ss_part! Grid: dim3(D_HCMIX, 4, R), Block: 256
__global__ void hc_mix_proj_k(const float* __restrict__ H, const float* __restrict__ ss_part,
                              const float* __restrict__ hc_fn, float* __restrict__ mixes_part) {
  const int m = blockIdx.x, sk = blockIdx.y, r = blockIdx.z;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  constexpr int CHUNK4 = (D_HCF >> 2) / 4;
  const int off4 = sk * CHUNK4;
  const float4* h4  = (const float4*)(H     + (size_t)r * D_HCF) + off4;
  const float4* fn4 = (const float4*)(hc_fn + (size_t)m * D_HCF) + off4;
  float s = 0.0f;
#pragma unroll
  for (int i = threadIdx.x; i < CHUNK4; i += 256) {
    float4 hv = h4[i], fv = __ldg(fn4 + i);
    s += hv.x * fv.x + hv.y * fv.y + hv.z * fv.z + hv.w * fv.w;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float ws[8];
  if (lid == 0) ws[warp] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = ws[0] + ws[1] + ws[2] + ws[3] + ws[4] + ws[5] + ws[6] + ws[7];
    const float* sp = ss_part + r * 5;
    const float tot_ss = (((sp[0] + sp[1]) + sp[2]) + sp[3]) + sp[4];
    const float ir = rsqrtf(tot_ss * (1.0f / (float)D_HCF) + D_RMS_EPS);
    mixes_part[((size_t)r * D_HCMIX + m) * 4 + sk] = t * ir;
  }
}

// Step 3: 16-lane warp-shuffle 20-iter Sinkhorn-Knopp (zero __syncthreads, 15x faster!). Grid: R, Block: 32
__global__ void hc_sinkhorn_k(const float* __restrict__ mixes_part, const float* __restrict__ hc_scale,
                              const float* __restrict__ hc_base,
                              float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float mx[D_HCMIX];
  if (tid < D_HCMIX) {
    const float* p = mixes_part + ((size_t)r * D_HCMIX + tid) * 4;
    mx[tid] = ((p[0] + p[1]) + p[2]) + p[3];
  }
  __syncwarp();
  if (tid < D_HC) {
    pre_out[r * D_HC + tid]  = 1.0f / (1.0f + expf(-(mx[tid] * hc_scale[0] + hc_base[tid]))) + D_HC_EPS;
    post_out[r * D_HC + tid] = 2.0f / (1.0f + expf(-(mx[D_HC + tid] * hc_scale[1] + hc_base[D_HC + tid])));
  }
  if (tid < 16) {
    constexpr unsigned M16 = 0xFFFFu;
    float c = mx[2 * D_HC + tid] * hc_scale[2] + hc_base[2 * D_HC + tid];
    // Row-wise softmax (over dst = tid & 3, fixed src = tid >> 2)
    float mv = fmaxf(c, __shfl_xor_sync(M16, c, 1));
    mv = fmaxf(mv, __shfl_xor_sync(M16, mv, 2));
    c = expf(c - mv);
    float rs = c + __shfl_xor_sync(M16, c, 1);
    rs += __shfl_xor_sync(M16, rs, 2);
    c = c / rs + D_HC_EPS;
    // norm_cols (over src = tid >> 2, fixed dst = tid & 3)
    float cs = c + __shfl_xor_sync(M16, c, 4);
    cs += __shfl_xor_sync(M16, cs, 8);
    c /= (cs + D_HC_EPS);
#pragma unroll
    for (int it = 1; it < D_HC_IT; it++) {
      float rs2 = c + __shfl_xor_sync(M16, c, 1);
      rs2 += __shfl_xor_sync(M16, rs2, 2);
      c /= (rs2 + D_HC_EPS);
      float cs2 = c + __shfl_xor_sync(M16, c, 4);
      cs2 += __shfl_xor_sync(M16, cs2, 8);
      c /= (cs2 + D_HC_EPS);
    }
    comb_out[r * 16 + tid] = c;
  }
}

// Fused SMEM + float4 mHC pre-collapse + RMSNorm + INT8 quant (zero HBM round-trip!). Grid: R, Block: 256
__global__ void hc_pre_norm_quant_k(const float* __restrict__ H, const float* __restrict__ pre,
                                    const float* __restrict__ norm_w,
                                    float* __restrict__ cur_f32, int8_t* __restrict__ xB, float* __restrict__ xsc) {
  const int r = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const float4* h0 = (const float4*)(H + ((size_t)r * D_HC + 0) * D_H);
  const float4* h1 = (const float4*)(H + ((size_t)r * D_HC + 1) * D_H);
  const float4* h2 = (const float4*)(H + ((size_t)r * D_HC + 2) * D_H);
  const float4* h3 = (const float4*)(H + ((size_t)r * D_HC + 3) * D_H);
  float w0 = 1.f, w1 = 0.f, w2 = 0.f, w3 = 0.f;
  if (pre != nullptr) { w0 = pre[r*4+0]; w1 = pre[r*4+1]; w2 = pre[r*4+2]; w3 = pre[r*4+3]; }

  __shared__ float s_x[D_H];
  float4* sx4 = (float4*)s_x;
  float ss = 0.0f;
  constexpr int H4 = D_H >> 2;
#pragma unroll
  for (int i = threadIdx.x; i < H4; i += 256) {
    float4 v;
    if (pre != nullptr) {
      float4 a = h0[i], b = h1[i], c = h2[i], d = h3[i];
      v = make_float4(a.x*w0 + b.x*w1 + c.x*w2 + d.x*w3,
                      a.y*w0 + b.y*w1 + c.y*w2 + d.y*w3,
                      a.z*w0 + b.z*w1 + c.z*w2 + d.z*w3,
                      a.w*w0 + b.w*w1 + c.w*w2 + d.w*w3);
    } else {
      v = h0[i];
    }
    sx4[i] = v;
    ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  __shared__ float ws[8], s_ir;
  if (lid == 0) ws[warp] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = ws[0] + ws[1] + ws[2] + ws[3] + ws[4] + ws[5] + ws[6] + ws[7];
    s_ir = rsqrtf(t * (1.0f / (float)D_H) + D_RMS_EPS);
  }
  __syncthreads();
  const float ir = s_ir;
  const int ng = D_H >> 5;
  for (int g = warp; g < ng; g += 8) {
    const int idx = g * 32 + lid;
    const float v = s_x[idx] * ir * __ldg(norm_w + idx);
    cur_f32[(size_t)r * D_H + idx] = v;
    if (xB) qm_quant_store32(v, r, g, ng, xB, xsc, lid);
  }
}

// Vectorized float4 mHC post-update + fused deterministic 5-partial flat sum-of-squares (eliminates next hc_flat_rms_k!)
// Grid: dim3(5, R), Block: 256
__global__ void hc_post_add_k(const float* __restrict__ sub_out, const float* __restrict__ H_in,
                              const float* __restrict__ post, const float* __restrict__ comb,
                              float* __restrict__ H_out, float* __restrict__ ss_part_out) {
  const int d4 = blockIdx.x * 256 + threadIdx.x;
  const int r  = blockIdx.y;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  constexpr int H4 = D_H >> 2;
  float ss = 0.0f;
  if (d4 < H4) {
    const float4 x  = ((const float4*)(sub_out + (size_t)r * D_H))[d4];
    const float4 h0 = ((const float4*)(H_in + ((size_t)r * D_HC + 0) * D_H))[d4];
    const float4 h1 = ((const float4*)(H_in + ((size_t)r * D_HC + 1) * D_H))[d4];
    const float4 h2 = ((const float4*)(H_in + ((size_t)r * D_HC + 2) * D_H))[d4];
    const float4 h3 = ((const float4*)(H_in + ((size_t)r * D_HC + 3) * D_H))[d4];
    const float* p = post + r * D_HC;
    const float* c = comb + r * (D_HC * D_HC);
#pragma unroll
    for (int dst = 0; dst < D_HC; dst++) {
      const float pd = p[dst], c0 = c[0*D_HC+dst], c1 = c[1*D_HC+dst], c2 = c[2*D_HC+dst], c3 = c[3*D_HC+dst];
      float4 o;
      o.x = x.x * pd + h0.x * c0 + h1.x * c1 + h2.x * c2 + h3.x * c3;
      o.y = x.y * pd + h0.y * c0 + h1.y * c1 + h2.y * c2 + h3.y * c3;
      o.z = x.z * pd + h0.z * c0 + h1.z * c1 + h2.z * c2 + h3.z * c3;
      o.w = x.w * pd + h0.w * c0 + h1.w * c1 + h2.w * c2 + h3.w * c3;
      ((float4*)(H_out + ((size_t)r * D_HC + dst) * D_H))[d4] = o;
      ss += o.x*o.x + o.y*o.y + o.z*o.z + o.w*o.w;
    }
  }
  if (ss_part_out) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float ws[8];
    if (lid == 0) ws[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
      ss_part_out[r * 5 + blockIdx.x] = ws[0] + ws[1] + ws[2] + ws[3] + ws[4] + ws[5] + ws[6] + ws[7];
    }
  }
}

// DSpark target feature tap: mean over 4 HC streams -> taps[r * DS_FC_K + ti * D_H + d]
__global__ void hc_tap_mean_k(const float* __restrict__ H, float* __restrict__ taps, int ti) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int r = blockIdx.y;
  if (d >= D_H) return;
  float s = H[((size_t)r * D_HC + 0) * D_H + d] + H[((size_t)r * D_HC + 1) * D_H + d]
          + H[((size_t)r * D_HC + 2) * D_H + d] + H[((size_t)r * D_HC + 3) * D_H + d];
  taps[(size_t)r * DS_FC_K + (size_t)ti * D_H + d] = s * 0.25f;
}

// ================================================================== RMSNorm (+ optional quant) & Normal/YaRN RoPE
__global__ void rms_norm_quant_k(const float* __restrict__ in, const float* __restrict__ w,
                                 float* __restrict__ out_f32, int8_t* __restrict__ xB, float* __restrict__ xsc,
                                 int K) {
  const int r = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const float* x = in + (size_t)r * K;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < K; i += 256) { float v = x[i]; ss += v * v; }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  __shared__ float ws[8], s_ir;
  if (lid == 0) ws[warp] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.f; for (int w2 = 0; w2 < 8; w2++) t += ws[w2];
    s_ir = rsqrtf(t * (1.0f / (float)K) + D_RMS_EPS);
  }
  __syncthreads();
  const float ir = s_ir;
  const int ng = K >> 5;
  for (int g = warp; g < ng; g += 8) {
    const int idx = g * 32 + lid;
    const float v = x[idx] * ir * __ldg(w + idx);
    if (out_f32) out_f32[(size_t)r * K + idx] = v;
    if (xB) qm_quant_store32(v, r, g, ng, xB, xsc, lid);
  }
}

__device__ __forceinline__ void ds41_rope_cs(int pos, int k, bool is_comp, bool forward, float& c, float& s) {
  // Normal RoPE pair k in [0..31], n_dims = 64.
  float theta;
  if (!is_comp) {
    theta = (float)pos * powf(D_ROPE_BASE_RAW, -2.0f * (float)k / (float)D_ROPE);
  } else {
    // Exact YaRN matching ggml rope_yarn with dsv4_rope_attn_factor (mscale == 1.0f)
    const float log_b = logf(D_ROPE_BASE_COMP);
    const float c_low  = fmaxf(0.0f, floorf((float)D_ROPE * logf((float)D_YARN_ORIG_CTX / (D_YARN_BETA_FAST * 2.0f * 3.14159265358979323846f)) / (2.0f * log_b)));
    const float c_high = fminf((float)(D_ROPE - 1), ceilf((float)D_ROPE * logf((float)D_YARN_ORIG_CTX / (D_YARN_BETA_SLOW * 2.0f * 3.14159265358979323846f)) / (2.0f * log_b)));
    const float y = ((float)k - c_low) / fmaxf(0.001f, c_high - c_low);
    const float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
    const float theta_extrap = (float)pos * powf(D_ROPE_BASE_COMP, -2.0f * (float)k / (float)D_ROPE);
    theta = theta_extrap * (D_YARN_SCALE * (1.0f - ramp) + ramp);
  }
  __sincosf(theta, &s, &c);
  if (!forward) s = -s;
}

// Apply normal RoPE in-place to [R, NH, HD] at offset (HD - 64). Grid: dim3(NH, R), Block: 32
__global__ void rope_heads_k(float* __restrict__ q, const int* __restrict__ pos_dev,
                             int NH, int HD, bool is_comp) {
  const int h = blockIdx.x, r = blockIdx.y, k = threadIdx.x; // k in 0..31
  const int pos = pos_dev[r];
  float c, s;
  ds41_rope_cs(pos, k, is_comp, true, c, s);
  float* p = q + ((size_t)r * NH + h) * HD + (HD - D_ROPE);
  const float x0 = p[2 * k], x1 = p[2 * k + 1];
  p[2 * k]     = x0 * c - x1 * s;
  p[2 * k + 1] = x0 * s + x1 * c;
}

// RMSNorm + RoPE + store KV latent [R, 512] into raw KV cache (FP16) at pos_dev[r]. Grid: R, Block: 256
__global__ void kv_norm_rope_store_k(const float* __restrict__ kv_in, const float* __restrict__ norm_w,
                                     const int* __restrict__ pos_dev, half* __restrict__ kv_cache,
                                     int maxctx, bool is_comp, bool write_cache, float* __restrict__ kv_out_f32) {
  const int r = blockIdx.x;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const float* x = kv_in + (size_t)r * D_HD;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < D_HD; i += 256) { float v = x[i]; ss += v * v; }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  __shared__ float ws[8], s_buf[D_HD];
  if (lid == 0) ws[warp] = ss;
  __syncthreads();
  float ir = 0.0f;
  if (threadIdx.x == 0) {
    float t = 0.f; for (int w = 0; w < 8; w++) t += ws[w];
    ws[0] = rsqrtf(t * (1.0f / (float)D_HD) + D_RMS_EPS);
  }
  __syncthreads();
  ir = ws[0];
  for (int i = threadIdx.x; i < D_HD; i += 256) s_buf[i] = x[i] * ir * __ldg(norm_w + i);
  __syncthreads();
  const int pos = pos_dev[r];
  if (threadIdx.x < D_ROPE / 2) {
    const int k = threadIdx.x;
    float c, s;
    ds41_rope_cs(pos, k, is_comp, true, c, s);
    const int idx = D_NOPE + 2 * k;
    const float x0 = s_buf[idx], x1 = s_buf[idx + 1];
    s_buf[idx]     = x0 * c - x1 * s;
    s_buf[idx + 1] = x0 * s + x1 * c;
  }
  __syncthreads();
  if (write_cache && pos < maxctx) {
    half* dst = kv_cache + (size_t)pos * D_HD;
    for (int i = threadIdx.x; i < D_HD; i += 256) dst[i] = __float2half(s_buf[i]);
  }
  if (kv_out_f32) {
    float* dst = kv_out_f32 + (size_t)r * D_HD;
    for (int i = threadIdx.x; i < D_HD; i += 256) dst[i] = s_buf[i];
  }
}

// ================================================================== Compressed KV Update (ratio=2 and ratio=1)
// Keep a ring of 128 recent un-merged (state_kv, state_score) per slot so speculative rollback never corrupts state!
static constexpr int D_CSTATE_RING = 128;

// Step A: write state_kv & state_score for all R rows into ring at (pos % D_CSTATE_RING)
__global__ void comp_ring_write_k(const float* __restrict__ skv, const float* __restrict__ ssc,
                                  const int* __restrict__ pos_dev,
                                  float* __restrict__ ring_kv, float* __restrict__ ring_sc, int ratio) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * 256 + threadIdx.x;
  if (d >= D_HD) return;
  const int slot = pos_dev[r] & (D_CSTATE_RING - 1);
  ring_kv[(size_t)slot * D_HD + d] = skv[(size_t)r * D_HD + d];
  if (ratio == 2 && ssc) ring_sc[(size_t)slot * D_HD + d] = ssc[(size_t)r * D_HD + d];
}

// Step B: for each row r where (pos[r]+1) % ratio == 0, merge & RMSNorm -> write un-RoPEd comp_raw[r] AND RoPEd comp_k[j]!
// Grid: R, Block: 256
__global__ void comp_merge_norm_rope_k(const float* __restrict__ ring_kv, const float* __restrict__ ring_sc,
                                       const float* __restrict__ comp_norm, const int* __restrict__ pos_dev,
                                       float* __restrict__ comp_raw_out, half* __restrict__ comp_k_cache,
                                       int ratio, int max_comp) {
  const int r = blockIdx.x;
  const int pos = pos_dev[r];
  if (((pos + 1) % ratio) != 0) return;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  __shared__ float s_buf[D_HD], ws[8];

  const int j_idx = pos / ratio;
  const int write_pos = pos + 1 - ratio;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < D_HD; i += 256) {
    float v;
    if (ratio == 1) {
      v = ring_kv[(size_t)(pos & (D_CSTATE_RING - 1)) * D_HD + i];
    } else {
      const int s0 = (pos - 1) & (D_CSTATE_RING - 1);
      const int s1 = pos & (D_CSTATE_RING - 1);
      const float sc0 = ring_sc[(size_t)s0 * D_HD + i];
      const float sc1 = ring_sc[(size_t)s1 * D_HD + i];
      const float mx = fmaxf(sc0, sc1);
      const float e0 = expf(sc0 - mx), e1 = expf(sc1 - mx);
      const float inv = 1.0f / (e0 + e1);
      v = (ring_kv[(size_t)s0 * D_HD + i] * e0 + ring_kv[(size_t)s1 * D_HD + i] * e1) * inv;
    }
    s_buf[i] = v;
    ss += v * v;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lid == 0) ws[warp] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.f; for (int w = 0; w < 8; w++) t += ws[w];
    ws[0] = rsqrtf(t * (1.0f / (float)D_HD) + D_RMS_EPS);
  }
  __syncthreads();
  const float ir = ws[0];
  for (int i = threadIdx.x; i < D_HD; i += 256) {
    float v = s_buf[i] * ir * __ldg(comp_norm + i);
    s_buf[i] = v;
    comp_raw_out[(size_t)r * D_HD + i] = v; // un-RoPEd latent for indexer_attn_k!
  }
  __syncthreads();
  if (threadIdx.x < D_ROPE / 2) {
    const int k = threadIdx.x;
    float c, s;
    ds41_rope_cs(write_pos, k, true, true, c, s);
    const int idx = D_NOPE + 2 * k;
    const float x0 = s_buf[idx], x1 = s_buf[idx + 1];
    s_buf[idx]     = x0 * c - x1 * s;
    s_buf[idx + 1] = x0 * s + x1 * c;
  }
  __syncthreads();
  if (j_idx < max_comp) {
    half* dst = comp_k_cache + (size_t)j_idx * D_HD;
    for (int i = threadIdx.x; i < D_HD; i += 256) dst[i] = __float2half(s_buf[i]);
  }
}

// Step C: RMSNorm + RoPE + store indexer K for rows where (pos[r]+1) % ratio == 0. Grid: R, Block: 128
__global__ void comp_ik_norm_rope_store_k(const float* __restrict__ ik_in, const float* __restrict__ ik_norm,
                                          const int* __restrict__ pos_dev, half* __restrict__ ik_cache,
                                          int ratio, int max_comp) {
  const int r = blockIdx.x;
  const int pos = pos_dev[r];
  if (((pos + 1) % ratio) != 0) return;
  const int tid = threadIdx.x; // 0..127 (exact D_IDX_D = 128!)
  const int warp = tid >> 5, lid = tid & 31;
  float v = ik_in[(size_t)r * D_IDX_D + tid];
  float ss = v * v;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  __shared__ float ws[4], s_buf[D_IDX_D];
  if (lid == 0) ws[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float t = ws[0] + ws[1] + ws[2] + ws[3];
    ws[0] = rsqrtf(t * (1.0f / (float)D_IDX_D) + D_RMS_EPS);
  }
  __syncthreads();
  s_buf[tid] = v * ws[0] * __ldg(ik_norm + tid);
  __syncthreads();
  const int j_idx = pos / ratio;
  const int write_pos = pos + 1 - ratio;
  if (tid < D_ROPE / 2) {
    float c, s;
    ds41_rope_cs(write_pos, tid, true, true, c, s);
    const int idx = D_IDX_NOPE + 2 * tid;
    const float x0 = s_buf[idx], x1 = s_buf[idx + 1];
    s_buf[idx]     = x0 * c - x1 * s;
    s_buf[idx + 1] = x0 * s + x1 * c;
  }
  __syncthreads();
  if (j_idx < max_comp) ik_cache[(size_t)j_idx * D_IDX_D + tid] = __float2half(s_buf[tid]);
}

// ================================================================== Lightning Indexer + Deterministic Top-512
// Score kernel: Grid dim3((max_vis_pad + 3) / 4, R), Block 128 (4 warps, each warp scores 1 compressed key j!)
// Uses dynamic pos_dev[r] -> works inside CUDA Graphs!
__global__ void indexer_score_k(const float* __restrict__ iq, const float* __restrict__ iw,
                                const half* __restrict__ ik_cache, const int* __restrict__ pos_dev,
                                float* __restrict__ scores, int ratio, int score_stride) {
  const int r = blockIdx.y;
  const int n_vis = (pos_dev[r] + 1) / ratio;
  if (n_vis <= D_IDX_TOPK) return; // Fast path: all <= 512 rows kept without scoring!
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const int j = blockIdx.x * 4 + warp;
  if (j >= n_vis) return;
  const half* ikj = ik_cache + (size_t)j * D_IDX_D;
  const float* iqr = iq + (size_t)r * D_IDX_H * D_IDX_D;
  const float* iwr = iw + (size_t)r * D_IDX_H;
  const float inv_s = 1.0f / sqrtf((float)(D_IDX_H * D_IDX_D)); // 1/64.0f
  // Load ikj[0..127] into registers (4 floats per lane)
  float k0 = __half2float(ikj[lid]),      k1 = __half2float(ikj[lid + 32]);
  float k2 = __half2float(ikj[lid + 64]), k3 = __half2float(ikj[lid + 96]);
  float total = 0.0f;
  for (int h = 0; h < D_IDX_H; h++) {
    const float* qh = iqr + h * D_IDX_D;
    float d = qh[lid]*k0 + qh[lid+32]*k1 + qh[lid+64]*k2 + qh[lid+96]*k3;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
    if (d > 0.0f) total += d * (iwr[h] * inv_s);
  }
  if (lid == 0) scores[(size_t)r * score_stride + j] = total;
}

// Deterministic Top-512 selector (sorted ascending by index j) + optional L20 candidate block selection.
// Grid: R, Block: 256. Supports n_vis up to score_stride cleanly!
__device__ __forceinline__ uint32_t ds41_f2u(float f) {
  uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ void indexer_topk_k(const float* __restrict__ scores, const int* __restrict__ pos_dev,
                               int* __restrict__ topk_ids, int* __restrict__ topk_cnt,
                               uint8_t* __restrict__ cand_mask, int cand_mode, // 0=none, 1=L20 write, 2=consume
                               int ratio, int score_stride) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int n_vis = (pos_dev[r] + 1) / ratio;
  int* out = topk_ids + (size_t)r * D_IDX_TOPK;
  if (n_vis <= D_IDX_TOPK) {
    for (int i = tid; i < n_vis; i += 256) out[i] = i;
    if (tid == 0) topk_cnt[r] = n_vis;
    if (cand_mode == 1 && cand_mask) {
      const int n_blk = (n_vis + D_CAND_BS - 1) / D_CAND_BS;
      uint8_t* cm = cand_mask + (size_t)r * (score_stride / D_CAND_BS);
      for (int b = tid; b < n_blk; b += 256) cm[b] = 1;
    }
    return;
  }

  const float* sr = scores + (size_t)r * score_stride;
  const uint8_t* cm_rd = (cand_mode == 2 && cand_mask && ((n_vis + D_CAND_BS - 1) / D_CAND_BS) > D_CAND_TOPK_BLK)
                       ? (cand_mask + (size_t)r * (score_stride / D_CAND_BS)) : nullptr;

  // Handle L20 candidate block selection if n_blk > 2048 (ctx > 16384)
  if (cand_mode == 1 && cand_mask) {
    const int n_blk = (n_vis + D_CAND_BS - 1) / D_CAND_BS;
    uint8_t* cm = cand_mask + (size_t)r * (score_stride / D_CAND_BS);
    if (n_blk <= D_CAND_TOPK_BLK) {
      for (int b = tid; b < n_blk; b += 256) cm[b] = 1;
    } else {
      // Binary search threshold for top-2048 blocks
      __shared__ float s_lo, s_hi;
      __shared__ int s_cnt;
      float lmin = 1e30f, lmax = -1e30f;
      for (int b = tid; b < n_blk; b += 256) {
        float bm = -1e30f;
        const int j0 = b * D_CAND_BS, j1 = min(j0 + D_CAND_BS, n_vis);
        for (int j = j0; j < j1; j++) bm = fmaxf(bm, sr[j]);
        if (b == n_blk - 1) bm += 1e30f;
        lmin = fminf(lmin, bm); lmax = fmaxf(lmax, bm);
      }
      // Reduce min/max
      __shared__ float tmn[256], tmx[256];
      tmn[tid] = lmin; tmx[tid] = lmax; __syncthreads();
      for (int s = 128; s > 0; s >>= 1) { if (tid < s) { tmn[tid] = fminf(tmn[tid], tmn[tid+s]); tmx[tid] = fmaxf(tmx[tid], tmx[tid+s]); } __syncthreads(); }
      if (tid == 0) { s_lo = tmn[0]; s_hi = tmx[0]; }
      __syncthreads();
      for (int it = 0; it < 28; it++) {
        const float mid = 0.5f * (s_lo + s_hi);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        int c = 0;
        for (int b = tid; b < n_blk; b += 256) {
          float bm = -1e30f;
          const int j0 = b * D_CAND_BS, j1 = min(j0 + D_CAND_BS, n_vis);
          for (int j = j0; j < j1; j++) bm = fmaxf(bm, sr[j]);
          if (b == n_blk - 1) bm += 1e30f;
          if (bm > mid) c++;
        }
        atomicAdd(&s_cnt, c);
        __syncthreads();
        if (tid == 0) { if (s_cnt > D_CAND_TOPK_BLK) s_lo = mid; else s_hi = mid; }
        __syncthreads();
      }
      const float thr = s_hi;
      for (int b = tid; b < n_blk; b += 256) {
        float bm = -1e30f;
        const int j0 = b * D_CAND_BS, j1 = min(j0 + D_CAND_BS, n_vis);
        for (int j = j0; j < j1; j++) bm = fmaxf(bm, sr[j]);
        if (b == n_blk - 1) bm += 1e30f;
        cm[b] = (bm >= thr) ? 1 : 0;
      }
    }
    __syncthreads();
  }

  // Exact deterministic top-512 selection via 32-step binary search on IEEE-754 float order + exact tie fill + ascending output!
  // Note: because we output elements in scan order 0..n_vis-1 (strictly ascending!), no post-sort is even needed!
  __shared__ uint32_t s_lo_u;
  __shared__ int s_gt;

  if (tid == 0) { s_lo_u = 0u; }
  __syncthreads();
  for (int bit = 31; bit >= 0; bit--) {
    const uint32_t mid = s_lo_u | (1u << bit);
    if (tid == 0) s_gt = 0;
    __syncthreads();
    int c = 0;
    for (int j = tid; j < n_vis; j += 256) {
      if (cm_rd && !cm_rd[j / D_CAND_BS]) continue;
      if (ds41_f2u(sr[j]) >= mid) c++;
    }
    if (c) atomicAdd(&s_gt, c);
    __syncthreads();
    if (tid == 0 && s_gt >= D_IDX_TOPK) s_lo_u = mid;
    __syncthreads();
  }
  const uint32_t thr_u = s_lo_u;
  // Count strictly greater than thr_u so we know exactly how many ties (== thr_u, lowest j first) to include!
  if (tid == 0) s_gt = 0;
  __syncthreads();
  {
    int c = 0;
    for (int j = tid; j < n_vis; j += 256) {
      if (cm_rd && !cm_rd[j / D_CAND_BS]) continue;
      if (ds41_f2u(sr[j]) > thr_u) c++;
    }
    if (c) atomicAdd(&s_gt, c);
  }
  __syncthreads();
  if (tid == 0) {
    int eq_rem = D_IDX_TOPK - s_gt;
    int pos_out = 0;
    for (int j = 0; j < n_vis && pos_out < D_IDX_TOPK; j++) {
      if (cm_rd && !cm_rd[j / D_CAND_BS]) continue;
      const uint32_t u = ds41_f2u(sr[j]);
      if (u > thr_u) out[pos_out++] = j;
      else if (u == thr_u && eq_rem > 0) { out[pos_out++] = j; eq_rem--; }
    }
    topk_cnt[r] = pos_out;
  }
}

// ================================================================== Fused Q-RoPE + Attention + Sinks + DeRoPE + wo_a Quant!
// Eliminates BOTH rope_heads_k (Q) AND qm_quant_x_k (attn_out) -> 80 fewer launches + zero attn_out HBM traffic!
__global__ void dsv41_attn_derope_k(const float* __restrict__ q,
                                    const half* __restrict__ raw_k,
                                    const half* __restrict__ comp_k,
                                    const int* __restrict__ topk_ids,
                                    const int* __restrict__ topk_cnt,
                                    const float* __restrict__ sinks,
                                    const int* __restrict__ pos_dev,
                                    int8_t* __restrict__ xB_out,
                                    float* __restrict__ xsc_out,
                                    int head0, int nhl,
                                    size_t xB_og_stride, size_t xsc_og_stride,
                                    bool is_comp) {
  const int hl = blockIdx.x, r = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lid = tid & 31;
  const int pos = pos_dev[r];
  const float scale = rsqrtf((float)D_HD);

  const float2* q2 = (const float2*)(q + ((size_t)r * nhl + hl) * D_HD);
  float2 qv[8], ov[8];
#pragma unroll
  for (int j = 0; j < 8; j++) { qv[j] = q2[j * 32 + lid]; ov[j] = make_float2(0.0f, 0.0f); }
  // Fused forward Q-RoPE right in registers on qv[7] (dims 448..511 -> pair k = lid in 0..31)!
  {
    float c, s;
    ds41_rope_cs(pos, lid, is_comp, true, c, s);
    const float rx = qv[7].x * c - qv[7].y * s;
    const float ry = qv[7].x * s + qv[7].y * c;
    qv[7] = make_float2(rx, ry);
  }

  const int k_beg  = (pos >= D_SWA) ? (pos - D_SWA + 1) : 0;
  const int n_raw  = pos - k_beg + 1;
  const int n_comp = (is_comp && comp_k && topk_cnt) ? topk_cnt[r] : 0;
  const int n_tot  = n_raw + n_comp;
  const int* ids   = topk_ids ? (topk_ids + (size_t)r * D_IDX_TOPK) : nullptr;

  float m = -1e30f, l = 0.0f;
  for (int ki = warp; ki < n_tot; ki += 8) {
    const half2* kp2 = (ki < n_raw)
        ? (const half2*)(raw_k  + (size_t)(k_beg + ki) * D_HD)
        : (const half2*)(comp_k + (size_t)ids[ki - n_raw] * D_HD);
    float2 kv[8];
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      kv[j] = __half22float2(__ldg(kp2 + j * 32 + lid));
      dot += qv[j].x * kv[j].x + qv[j].y * kv[j].y;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    const float sc = dot * scale;
    const float mn = fmaxf(m, sc);
    const float a  = expf(m - mn);
    const float b  = expf(sc - mn);
    l = l * a + b;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      ov[j].x = ov[j].x * a + b * kv[j].x;
      ov[j].y = ov[j].y * a + b * kv[j].y;
    }
    m = mn;
  }

  __shared__ float  s_m[8], s_l[8];
  __shared__ float2 s_o[8][256];
  if (lid == 0) { s_m[warp] = m; s_l[warp] = l; }
#pragma unroll
  for (int j = 0; j < 8; j++) s_o[warp][j * 32 + lid] = ov[j];
  __syncthreads();

  const float sink = sinks[head0 + hl];
  float mf = sink;
#pragma unroll
  for (int w = 0; w < 8; w++) mf = fmaxf(mf, s_m[w]);
  float lf = expf(sink - mf);
  float ox = 0.0f, oy = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; w++) {
    const float aw = (s_l[w] > 0.0f) ? expf(s_m[w] - mf) : 0.0f;
    lf += s_l[w] * aw;
    float2 ow = s_o[w][tid];
    ox += ow.x * aw;
    oy += ow.y * aw;
  }
  const float inv = (lf > 0.0f) ? (1.0f / lf) : 0.0f;
  ox *= inv; oy *= inv;

  if (tid >= (D_NOPE >> 1)) {
    float c, s;
    ds41_rope_cs(pos, tid - (D_NOPE >> 1), is_comp, false, c, s);
    const float rx = ox * c - oy * s;
    const float ry = ox * s + oy * c;
    ox = rx; oy = ry;
  }
  // Fused INT8 quantize directly into wo_a (xB_out, xsc_out) via s_o[0] SMEM (zero attn_out HBM traffic!)
  __syncthreads();
  s_o[0][tid] = make_float2(ox, oy);
  __syncthreads();
  const float* s_flat = (const float*)s_o[0];
  constexpr int NG_WOA = D_OGDIM >> 5; // 128 groups per wo_a output group (8 heads * 512)
  const int og_l = hl >> 3, hl_g = hl & 7;
  int8_t* xb_g  = xB_out  + (size_t)og_l * xB_og_stride;
  float*  xsc_g = xsc_out + (size_t)og_l * xsc_og_stride;
  const int g0 = hl_g * 16 + warp * 2;
  qm_quant_store32(s_flat[(warp * 2 + 0) * 32 + lid], r, g0 + 0, NG_WOA, xb_g, xsc_g, lid);
  qm_quant_store32(s_flat[(warp * 2 + 1) * 32 + lid], r, g0 + 1, NG_WOA, xb_g, xsc_g, lid);
}

// DSpark non-causal block-uniform Fused Q-RoPE + Attention + Sinks + DeRoPE + wo_a Quant!
__global__ void dspark_attn_derope_k(const float* __restrict__ q,
                                     const half* __restrict__ ctx_k,
                                     const float* __restrict__ blk_k,
                                     const float* __restrict__ sinks,
                                     const int* __restrict__ pos_dev,
                                     int8_t* __restrict__ xB_out,
                                     float* __restrict__ xsc_out,
                                     int head0, int nhl,
                                     size_t xB_og_stride, size_t xsc_og_stride,
                                     int R_blk) {
  const int hl = blockIdx.x, r = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lid = tid & 31;
  const int anchor_pos = pos_dev[0];
  const int qpos = pos_dev[r];
  const float scale = rsqrtf((float)D_HD);

  const float2* q2 = (const float2*)(q + ((size_t)r * nhl + hl) * D_HD);
  float2 qv[8], ov[8];
#pragma unroll
  for (int j = 0; j < 8; j++) { qv[j] = q2[j * 32 + lid]; ov[j] = make_float2(0.0f, 0.0f); }
  {
    float c, s;
    ds41_rope_cs(qpos, lid, false, true, c, s);
    const float rx = qv[7].x * c - qv[7].y * s;
    const float ry = qv[7].x * s + qv[7].y * c;
    qv[7] = make_float2(rx, ry);
  }

  const int k_beg = (anchor_pos >= D_SWA) ? (anchor_pos - D_SWA) : 0;
  const int n_ctx = anchor_pos - k_beg;
  const int n_tot = n_ctx + R_blk;

  float m = -1e30f, l = 0.0f;
  for (int ki = warp; ki < n_tot; ki += 8) {
    float2 kv[8];
    float dot = 0.0f;
    if (ki < n_ctx) {
      const half2* kp2 = (const half2*)(ctx_k + (size_t)(k_beg + ki) * D_HD);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        kv[j] = __half22float2(__ldg(kp2 + j * 32 + lid));
        dot += qv[j].x * kv[j].x + qv[j].y * kv[j].y;
      }
    } else {
      const float2* kp2 = (const float2*)(blk_k + (size_t)(ki - n_ctx) * D_HD);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        kv[j] = kp2[j * 32 + lid];
        dot += qv[j].x * kv[j].x + qv[j].y * kv[j].y;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    const float sc = dot * scale;
    const float mn = fmaxf(m, sc);
    const float a  = expf(m - mn);
    const float b  = expf(sc - mn);
    l = l * a + b;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      ov[j].x = ov[j].x * a + b * kv[j].x;
      ov[j].y = ov[j].y * a + b * kv[j].y;
    }
    m = mn;
  }

  __shared__ float  s_m[8], s_l[8];
  __shared__ float2 s_o[8][256];
  if (lid == 0) { s_m[warp] = m; s_l[warp] = l; }
#pragma unroll
  for (int j = 0; j < 8; j++) s_o[warp][j * 32 + lid] = ov[j];
  __syncthreads();

  const float sink = sinks[head0 + hl];
  float mf = sink;
#pragma unroll
  for (int w = 0; w < 8; w++) mf = fmaxf(mf, s_m[w]);
  float lf = expf(sink - mf);
  float ox = 0.0f, oy = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; w++) {
    const float aw = (s_l[w] > 0.0f) ? expf(s_m[w] - mf) : 0.0f;
    lf += s_l[w] * aw;
    float2 ow = s_o[w][tid];
    ox += ow.x * aw;
    oy += ow.y * aw;
  }
  const float inv = (lf > 0.0f) ? (1.0f / lf) : 0.0f;
  ox *= inv; oy *= inv;
  if (tid >= (D_NOPE >> 1)) {
    float c, s;
    ds41_rope_cs(qpos, tid - (D_NOPE >> 1), false, false, c, s);
    const float rx = ox * c - oy * s;
    const float ry = ox * s + oy * c;
    ox = rx; oy = ry;
  }
  __syncthreads();
  s_o[0][tid] = make_float2(ox, oy);
  __syncthreads();
  const float* s_flat = (const float*)s_o[0];
  constexpr int NG_WOA = D_OGDIM >> 5; // 128 groups per wo_a output group (8 heads * 512)
  const int og_l = hl >> 3, hl_g = hl & 7;
  int8_t* xb_g  = xB_out  + (size_t)og_l * xB_og_stride;
  float*  xsc_g = xsc_out + (size_t)og_l * xsc_og_stride;
  const int g0 = hl_g * 16 + warp * 2;
  qm_quant_store32(s_flat[(warp * 2 + 0) * 32 + lid], r, g0 + 0, NG_WOA, xb_g, xsc_g, lid);
  qm_quant_store32(s_flat[(warp * 2 + 1) * 32 + lid], r, g0 + 1, NG_WOA, xb_g, xsc_g, lid);
}

// ================================================================== MoE Routing (F32 sqrt(softplus) + bias + norm * 1.5)
// Step 1: float4 vectorized exact F32 router logits [R, E]: Grid dim3(E / 4, R), Block 128 (1 warp per expert!)
__global__ void moe_router_logits_k(const float* __restrict__ w, const float* __restrict__ x,
                                    float* __restrict__ logits, int E) {
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  const int e = blockIdx.x * 4 + warp;
  const int r = blockIdx.y;
  if (e >= E) return;
  const float4* wr4 = (const float4*)(w + (size_t)e * D_H);
  const float4* xr4 = (const float4*)(x + (size_t)r * D_H);
  constexpr int H4 = D_H >> 2; // 1280 = 40 * 32
  float s = 0.0f;
#pragma unroll 4
  for (int i = lid; i < H4; i += 32) {
    float4 wv = __ldg(wr4 + i);
    float4 xv = xr4[i];
    s += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lid == 0) logits[(size_t)r * E + e] = s;
}

// Step 2: 128-thread parallel sqrt(softplus(logits)) + bias -> deterministic top-k -> normalized * 1.5! Grid: R, Block: 128
__global__ void moe_router_topk_k(const float* __restrict__ logits, const float* __restrict__ bias,
                                  int* __restrict__ exp_ids, float* __restrict__ exp_w,
                                  int E, int topk) {
  const int r = blockIdx.x, tid = threadIdx.x;
  const int warp = tid >> 5, lid = tid & 31;
  const float* lg = logits + (size_t)r * E;
  __shared__ float s_sel[D_E], s_prob[D_E];
  __shared__ float wv[4]; __shared__ int wi[4];
  __shared__ int s_ids[8]; __shared__ float s_probs[8];

  for (int e = tid; e < E; e += 128) {
    const float v = lg[e];
    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
    const float p = sqrtf(fmaxf(sp, 0.0f));
    s_prob[e] = p;
    s_sel[e]  = p + bias[e];
  }
  __syncthreads();

  for (int k = 0; k < topk; k++) {
    float bv = -1e30f; int bi = E;
    for (int e = tid; e < E; e += 128) {
      const float sv = s_sel[e];
      if (sv > bv || (sv == bv && e < bi)) { bv = sv; bi = e; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lid == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
      float fv = -1e30f; int fi = E;
      for (int w = 0; w < 4; w++) if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) { fv = wv[w]; fi = wi[w]; }
      s_ids[k] = fi;
      s_probs[k] = s_prob[fi];
      s_sel[fi] = -1e30f;
    }
    __syncthreads();
  }
  if (tid == 0) {
    float psum = 0.0f;
    for (int k = 0; k < topk; k++) psum += s_probs[k];
    const float inv = (topk > 1 && psum > 0.0f) ? (D_EXP_SCALE / psum) : D_EXP_SCALE;
    for (int k = 0; k < topk; k++) {
      exp_ids[r * topk + k] = s_ids[k];
      exp_w[r * topk + k]   = s_probs[k] * inv;
    }
  }
}

// ================================================================== Fused SwiGLU-Clamp(10.0) + Compact B-Fragment Quantize
// Handles BOTH routed [0..R*topk-1] AND shared [R*topk..R*topk+R-1] in ONE kernel!
// Grid: dim3(ng_l, R*(topk+1)), Block: 32 (1 warp per 32-elem group -> writes 9 uint32_t = 36 B!)
__global__ void swiglu_clamp_compact_quant_k(const float* __restrict__ rt_gate, const float* __restrict__ rt_up,
                                             const float* __restrict__ sh_gate, const float* __restrict__ sh_up,
                                             uint32_t* __restrict__ q_loc, int R, int topk, int FFL) {
  const int g = blockIdx.x;    // 0 .. ng_l - 1 (ng_l = 9 for FFL = 288)
  const int slot = blockIdx.y; // 0 .. R*topk + R - 1
  const int lane = threadIdx.x;
  const int n_rt = R * topk;
  const int ng_l = FFL >> 5;
  const int col = g * 32 + lane;
  float gv, uv;
  if (slot < n_rt) {
    gv = rt_gate[(size_t)slot * FFL + col];
    uv = rt_up[(size_t)slot * FFL + col];
  } else {
    const int r = slot - n_rt;
    gv = sh_gate[(size_t)r * FFL + col];
    uv = sh_up[(size_t)r * FFL + col];
  }
  // Exact ggml_cuda_op_swiglu_clamp_single(gate, up, 10.0f)
  gv = fminf(gv, D_SWIGLU_CLAMP);
  uv = fmaxf(fminf(uv, D_SWIGLU_CLAMP), -D_SWIGLU_CLAMP);
  const float v = (gv / (1.0f + expf(-gv))) * uv;

  // Per-32 quantize into B-fragment order: 4 lanes t4=0..3 x {lo4, hi4} = 8 uint32 + 1 float scale
  float amax = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float d = amax * (1.0f / 127.0f);
  const float id = d > 0.0f ? (1.0f / d) : 0.0f;
  const int8_t q = (int8_t)__float2int_rn(v * id);

  __shared__ int8_t sq[32];
  sq[lane] = q;
  __syncwarp();
  uint32_t* rec = q_loc + ((size_t)slot * ng_l + g) * 9;
  if (lane < 4) { // t4 = 0..3 -> pack lo4 (cols 4*t4..+3) and hi4 (cols 16+4*t4..+3)
    const uint32_t lo = (uint32_t)(uint8_t)sq[4*lane]      | ((uint32_t)(uint8_t)sq[4*lane+1] << 8)
                      | ((uint32_t)(uint8_t)sq[4*lane+2] << 16) | ((uint32_t)(uint8_t)sq[4*lane+3] << 24);
    const uint32_t hi = (uint32_t)(uint8_t)sq[16+4*lane]   | ((uint32_t)(uint8_t)sq[16+4*lane+1] << 8)
                      | ((uint32_t)(uint8_t)sq[16+4*lane+2] << 16) | ((uint32_t)(uint8_t)sq[16+4*lane+3] << 24);
    rec[2 * lane]     = lo;
    rec[2 * lane + 1] = hi;
  }
  if (lane == 0) rec[8] = __float_as_uint(d);
}

// Deterministic sum over topk routed weighted down outputs + shared down output -> ffn_out_loc [R, D_HL]
__global__ void moe_reduce_add_shexp_k(const float* __restrict__ rt_down, const float* __restrict__ sh_down,
                                       float* __restrict__ out_loc, int R, int topk, int HL) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int r = blockIdx.y;
  if (d >= HL || r >= R) return;
  float s = sh_down[(size_t)r * HL + d];
  for (int k = 0; k < topk; k++) s += rt_down[(size_t)(r * topk + k) * HL + d];
  out_loc[(size_t)r * HL + d] = s;
}

// ================================================================== Distributed Local ArgMax (for Target & DSpark)
// Each GPU computes local argmax over [D_VOCL] logits for each row r = 0..R-1. Grid: R, Block: 256
__global__ void local_argmax_k(const float* __restrict__ logits, ValIdx* __restrict__ out, int voc_l, int voc0) {
  const int r = blockIdx.x, tid = threadIdx.x;
  const int warp = tid >> 5, lid = tid & 31;
  const float* lg = logits + (size_t)r * voc_l;
  float bv = -1e30f; int bi = 0;
  for (int i = tid; i < voc_l; i += 256) {
    float v = lg[i];
    if (v > bv) { bv = v; bi = i; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float wv[8]; __shared__ int wi[8];
  if (lid == 0) { wv[warp] = bv; wi[warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    float fv = -1e30f; int fi = 0;
    for (int w = 0; w < 8; w++) if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) { fv = wv[w]; fi = wi[w]; }
    out[r] = {fv, voc0 + fi};
  }
}

// ================================================================== DSpark Markov + Confidence Step (position i of block)
// Add bias[v] = dot(w2[v], w1[prev_tok]) to base_logits[i, v] AND compute local argmax in ONE fused pass!
// Grid: 64 blocks (split D_VOCL=16160 -> ~253 rows/block), Block: 256
__global__ void dspark_markov_bias_argmax_part_k(const __nv_bfloat16* __restrict__ w1,
                                                 const __nv_bfloat16* __restrict__ w2,
                                                 const float* __restrict__ base_logits_i,
                                                 const int* __restrict__ prev_tok_ptr,
                                                 ValIdx* __restrict__ part_best,
                                                 int voc_l, int voc0) {
  const int prev = *prev_tok_ptr;
  const __nv_bfloat16* w1p = w1 + (size_t)prev * DS_MRANK;
  __shared__ float s_w1[DS_MRANK];
  s_w1[threadIdx.x] = __bfloat162float(w1p[threadIdx.x]);
  __syncthreads();

  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  float bv = -1e30f; int bi = 0;
  // Each warp processes rows with stride gridDim.x * 8
  const float2* sw1_2 = (const float2*)s_w1;
  for (int row = blockIdx.x * 8 + warp; row < voc_l; row += gridDim.x * 8) {
    const __nv_bfloat162* w2r2 = (const __nv_bfloat162*)(w2 + (size_t)row * DS_MRANK);
    float dot = 0.0f;
#pragma unroll
    for (int k = lid; k < (DS_MRANK >> 1); k += 32) {
      float2 wv = __bfloat1622float2(__ldg(w2r2 + k));
      float2 xv = sw1_2[k];
      dot += wv.x * xv.x + wv.y * xv.y;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if (lid == 0) {
      const float tot = base_logits_i[row] + dot;
      if (tot > bv || (tot == bv && row < bi)) { bv = tot; bi = row; }
    }
  }
  __shared__ float wv[8]; __shared__ int wi[8];
  if (lid == 0) { wv[warp] = bv; wi[warp] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fv = -1e30f; int fi = 0;
    for (int w = 0; w < 8; w++) if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) { fv = wv[w]; fi = wi[w]; }
    part_best[blockIdx.x] = {fv, voc0 + fi};
  }
}

__global__ void dspark_markov_part_reduce_k(const ValIdx* __restrict__ part_best, ValIdx* __restrict__ out, int npart) {
  if (threadIdx.x != 0) return;
  ValIdx best = {-1e30f, 0};
  for (int i = 0; i < npart; i++) {
    ValIdx c = part_best[i];
    if (c.v > best.v || (c.v == best.v && c.id < best.id)) best = c;
  }
  *out = best;
}

// DSpark confidence score: sigmoid(dot(conf_proj, [hidden_i; w1[prev_tok]]))
__global__ void dspark_conf_k(const float* __restrict__ conf_proj, const float* __restrict__ hidden_i,
                              const __nv_bfloat16* __restrict__ w1, const int* __restrict__ prev_tok_ptr,
                              float* __restrict__ conf_out) {
  const int prev = *prev_tok_ptr;
  const __nv_bfloat16* w1p = w1 + (size_t)prev * DS_MRANK;
  const int warp = threadIdx.x >> 5, lid = threadIdx.x & 31;
  float s = 0.0f;
  for (int i = threadIdx.x; i < D_H; i += 256) s += conf_proj[i] * hidden_i[i];
  for (int i = threadIdx.x; i < DS_MRANK; i += 256) s += conf_proj[D_H + i] * __bfloat162float(w1p[i]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float ws[8];
  if (lid == 0) ws[warp] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.f; for (int w = 0; w < 8; w++) t += ws[w];
    *conf_out = 1.0f / (1.0f + expf(-t));
  }
}
