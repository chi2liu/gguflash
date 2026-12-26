#pragma once
// High-throughput multi-CTA float4 NVLink P2P collectives for TP=4 / TP=8 (100% CUDA-Graph safe, deterministic).
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include "model/deepseek41/dims.cuh"

static constexpr size_t D_P2P_BUF_BYTES = 16ull * 1024 * 1024; // 16 MiB per slot (double-buffered)

struct ValIdx { float v; int id; };

struct P2PDev {
  int rank;
  int ng;                         // runtime TP degree (4 or 8)
  void*     buf0[D_MAX_NG];
  void*     buf1[D_MAX_NG];
  uint32_t* flags[D_MAX_NG];      // flags[peer] points to peer's [ng] flag array
  uint32_t* d_sense;              // monotonic barrier counter (device)
  uint32_t* d_arr;                // intra-GPU multi-CTA arrival counter
  uint32_t* d_go;                 // intra-GPU multi-CTA release sense
};

__device__ __forceinline__ uint32_t p2p_ld_acq_sys(const uint32_t* p) {
  uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void p2p_st_rel_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t p2p_ld_acq_gpu(const uint32_t* p) {
  uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void p2p_st_rel_gpu(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t p2p_barrier_cta(const P2PDev& pd) {
  __shared__ uint32_t s_sense;
  if (threadIdx.x == 0) {
    uint32_t s = *pd.d_sense + 1u;
    *pd.d_sense = s;
    s_sense = s;
  }
  __syncthreads();
  const uint32_t s = s_sense;
  __threadfence_system();
  if (threadIdx.x < pd.ng) {
    p2p_st_rel_sys(pd.flags[threadIdx.x] + pd.rank, s);
  }
  if (threadIdx.x < pd.ng) {
    uint32_t* my_flag = pd.flags[pd.rank] + threadIdx.x;
    while (p2p_ld_acq_sys(my_flag) < s) {}
  }
  __syncthreads();
  return s;
}

__device__ __forceinline__ uint32_t p2p_barrier_multi(const P2PDev& pd, uint32_t s) {
  __syncthreads();
  if (gridDim.x == 1) return p2p_barrier_cta(pd);
  __threadfence_system();
  if (threadIdx.x == 0) atomicAdd(pd.d_arr, 1u);
  if (blockIdx.x == 0) {
    if (threadIdx.x == 0) {
      while (p2p_ld_acq_gpu(pd.d_arr) < (uint32_t)gridDim.x) {}
      *pd.d_arr = 0u;
    }
    __syncthreads();
    p2p_barrier_cta(pd);
    if (threadIdx.x == 0) p2p_st_rel_gpu(pd.d_go, s);
  } else {
    if (threadIdx.x == 0) {
      while (p2p_ld_acq_gpu(pd.d_go) < s) {}
    }
  }
  __syncthreads();
  return s;
}

// ================================================================== Multi-CTA float4 AllReduce (Fixed Rank Order 0..ng-1)
__global__ void p2p_allreduce_f4_k(P2PDev pd, const float* __restrict__ in, float* __restrict__ out, int n) {
  const uint32_t sn = *pd.d_sense + 1u;
  const int n4 = n >> 2;
  const float4* in4 = (const float4*)in;
  float4* dst4 = (float4*)((sn & 1u) ? pd.buf1[pd.rank] : pd.buf0[pd.rank]);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int i = tid; i < n4; i += stride) dst4[i] = in4[i];
  const uint32_t s = p2p_barrier_multi(pd, sn);
  const int sl = s & 1u;
  const float4* p0 = (const float4*)(sl ? pd.buf1[0] : pd.buf0[0]);
  const float4* p1 = (const float4*)(sl ? pd.buf1[1] : pd.buf0[1]);
  const float4* p2 = (const float4*)(sl ? pd.buf1[2] : pd.buf0[2]);
  const float4* p3 = (const float4*)(sl ? pd.buf1[3] : pd.buf0[3]);
  float4* out4 = (float4*)out;
  if (pd.ng == 8) {
    const float4* p4 = (const float4*)(sl ? pd.buf1[4] : pd.buf0[4]);
    const float4* p5 = (const float4*)(sl ? pd.buf1[5] : pd.buf0[5]);
    const float4* p6 = (const float4*)(sl ? pd.buf1[6] : pd.buf0[6]);
    const float4* p7 = (const float4*)(sl ? pd.buf1[7] : pd.buf0[7]);
    for (int i = tid; i < n4; i += stride) {
      float4 a = __ldcg(p0 + i), b = __ldcg(p1 + i), c = __ldcg(p2 + i), d = __ldcg(p3 + i);
      float4 e = __ldcg(p4 + i), f = __ldcg(p5 + i), g = __ldcg(p6 + i), h = __ldcg(p7 + i);
      float4 r;
      r.x = ((((((a.x + b.x) + c.x) + d.x) + e.x) + f.x) + g.x) + h.x;
      r.y = ((((((a.y + b.y) + c.y) + d.y) + e.y) + f.y) + g.y) + h.y;
      r.z = ((((((a.z + b.z) + c.z) + d.z) + e.z) + f.z) + g.z) + h.z;
      r.w = ((((((a.w + b.w) + c.w) + d.w) + e.w) + f.w) + g.w) + h.w;
      out4[i] = r;
    }
  } else {
    for (int i = tid; i < n4; i += stride) {
      float4 a = __ldcg(p0 + i), b = __ldcg(p1 + i), c = __ldcg(p2 + i), d = __ldcg(p3 + i);
      float4 r;
      r.x = ((a.x + b.x) + c.x) + d.x;
      r.y = ((a.y + b.y) + c.y) + d.y;
      r.z = ((a.z + b.z) + c.z) + d.z;
      r.w = ((a.w + b.w) + c.w) + d.w;
      out4[i] = r;
    }
  }
}

static inline void launch_p2p_ar(const P2PDev& pd, const float* in, float* out, int n, cudaStream_t st) {
  int nb = (n >= 20480) ? 16 : ((n >= 5120) ? 8 : 1);
  p2p_allreduce_f4_k<<<nb, 256, 0, st>>>(pd, in, out, n);
}

// ================================================================== Multi-CTA float4 2D Row-wise AllGather
__global__ void p2p_ag2d_f4_k(P2PDev pd, const float* __restrict__ in, float* __restrict__ out, int R, int cols_l) {
  const uint32_t sn = *pd.d_sense + 1u;
  const int cl4 = cols_l >> 2;
  const int nloc4 = R * cl4;
  const float4* in4 = (const float4*)in;
  float4* dst4 = (float4*)((sn & 1u) ? pd.buf1[pd.rank] : pd.buf0[pd.rank]);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int i = tid; i < nloc4; i += stride) dst4[i] = in4[i];
  const uint32_t s = p2p_barrier_multi(pd, sn);
  const int sl = s & 1u;
  const int cf4 = pd.ng * cl4;
  const int ntot4 = R * cf4;
  float4* out4 = (float4*)out;
  for (int idx = tid; idx < ntot4; idx += stride) {
    const int r  = idx / cf4;
    const int c4 = idx - r * cf4;
    const int p  = c4 / cl4;
    const int l4 = c4 - p * cl4;
    const float4* pb = (const float4*)(sl ? pd.buf1[p] : pd.buf0[p]);
    out4[idx] = __ldcg(pb + r * cl4 + l4);
  }
}

static inline void launch_p2p_ag_2d(const P2PDev& pd, const float* in, float* out, int R, int cols_l, cudaStream_t st) {
  const int ntot = R * pd.ng * cols_l;
  int nb = (ntot >= 20480) ? 16 : ((ntot >= 5120) ? 8 : 1);
  p2p_ag2d_f4_k<<<nb, 256, 0, st>>>(pd, in, out, R, cols_l);
}

// ================================================================== Multi-CTA Compact MoE Quantized-Activation AllGather
__global__ void p2p_ag_moe_compact_multi_k(P2PDev pd, const uint32_t* __restrict__ q_loc,
                                           uint2* __restrict__ xB_moe, float* __restrict__ xsc_moe,
                                           uint2* __restrict__ xB_sh,  float* __restrict__ xsc_sh,
                                           int R, int topk, int ng_l) {
  const int n_rt = R * topk, n_tot = n_rt + R;
  const int rec_w = 9;
  const int loc_w = n_tot * ng_l * rec_w;
  const uint32_t sn = *pd.d_sense + 1u;
  uint32_t* dst = (uint32_t*)((sn & 1u) ? pd.buf1[pd.rank] : pd.buf0[pd.rank]);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int i = tid; i < loc_w; i += stride) dst[i] = q_loc[i];
  const uint32_t s = p2p_barrier_multi(pd, sn);
  const int sl = s & 1u;
  const int ng_full = pd.ng * ng_l;
  const int n_groups_all = n_tot * ng_full;
  for (int idx = tid; idx < n_groups_all; idx += stride) {
    const int slot_id = idx / ng_full;
    const int g_full  = idx - slot_id * ng_full;
    const int p       = g_full / ng_l;
    const int gl      = g_full - p * ng_l;
    const uint32_t* pb = (const uint32_t*)(sl ? pd.buf1[p] : pd.buf0[p]);
    const uint32_t* rec = pb + ((size_t)slot_id * ng_l + gl) * rec_w;
    const uint32_t w0 = __ldcg(rec + 0), w1 = __ldcg(rec + 1), w2 = __ldcg(rec + 2), w3 = __ldcg(rec + 3);
    const uint32_t w4 = __ldcg(rec + 4), w5 = __ldcg(rec + 5), w6 = __ldcg(rec + 6), w7 = __ldcg(rec + 7);
    const float sc = __uint_as_float(__ldcg(rec + 8));
    if (slot_id < n_rt) {
      const size_t xbase = ((size_t)slot_id * ng_full + g_full) * 32;
      xB_moe[xbase + 0] = make_uint2(w0, w1);
      xB_moe[xbase + 1] = make_uint2(w2, w3);
      xB_moe[xbase + 2] = make_uint2(w4, w5);
      xB_moe[xbase + 3] = make_uint2(w6, w7);
      xsc_moe[((size_t)slot_id * ng_full + g_full) * 8] = sc;
    } else {
      const int r = slot_id - n_rt;
      const int nt = r >> 3, col = r & 7;
      const size_t xbase = ((size_t)nt * ng_full + g_full) * 32 + col * 4;
      xB_sh[xbase + 0] = make_uint2(w0, w1);
      xB_sh[xbase + 1] = make_uint2(w2, w3);
      xB_sh[xbase + 2] = make_uint2(w4, w5);
      xB_sh[xbase + 3] = make_uint2(w6, w7);
      xsc_sh[((size_t)nt * ng_full + g_full) * 8 + col] = sc;
    }
  }
}

static inline void launch_p2p_ag_moe_compact(const P2PDev& pd, const uint32_t* q_loc,
                                             int8_t* xB_moe, float* xsc_moe,
                                             int8_t* xB_sh,  float* xsc_sh,
                                             int R, int topk, int ng_l, cudaStream_t st) {
  int nb = (R >= 4) ? 8 : ((R >= 2) ? 4 : 1);
  p2p_ag_moe_compact_multi_k<<<nb, 256, 0, st>>>(pd, q_loc, (uint2*)xB_moe, xsc_moe, (uint2*)xB_sh, xsc_sh, R, topk, ng_l);
}

// ================================================================== Distributed ArgMax AllReduce (R <= 64)
__global__ void p2p_argmax_1cta_k(P2PDev pd, const ValIdx* __restrict__ local_best, int* __restrict__ out_ids, int R) {
  const uint32_t sn = *pd.d_sense + 1u;
  ValIdx* dst = (ValIdx*)((sn & 1u) ? pd.buf1[pd.rank] : pd.buf0[pd.rank]);
  if (threadIdx.x < R) dst[threadIdx.x] = local_best[threadIdx.x];
  __syncthreads();
  const uint32_t s = p2p_barrier_cta(pd);
  const int sl = s & 1u;
  if (threadIdx.x < R) {
    const int r = threadIdx.x;
    ValIdx best = {-1e30f, 0};
    for (int p = 0; p < pd.ng; p++) {
      const ValIdx* pb = (const ValIdx*)(sl ? pd.buf1[p] : pd.buf0[p]);
      ValIdx c = pb[r];
      if (c.v > best.v || (c.v == best.v && c.id < best.id)) best = c;
    }
    out_ids[r] = best.id;
  }
}

// Fused MoE weighted-reduce + shared-expert add + float4 AllGather [R, ng * HL]
__global__ void p2p_moe_reduce_ag_f4_k(P2PDev pd, const float* __restrict__ rt_down, const float* __restrict__ sh_down,
                                       float* __restrict__ out, int R, int topk, int HL) {
  const uint32_t sn = *pd.d_sense + 1u;
  const int hl4 = HL >> 2;
  const int nloc4 = R * hl4;
  float4* dst4 = (float4*)((sn & 1u) ? pd.buf1[pd.rank] : pd.buf0[pd.rank]);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int idx = tid; idx < nloc4; idx += stride) {
    const int r = idx / hl4;
    const int d4 = idx - r * hl4;
    float4 acc = ((const float4*)(sh_down + (size_t)r * HL))[d4];
    for (int k = 0; k < topk; k++) {
      float4 v = ((const float4*)(rt_down + (size_t)(r * topk + k) * HL))[d4];
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    dst4[idx] = acc;
  }
  const uint32_t s = p2p_barrier_multi(pd, sn);
  const int sl = s & 1u;
  const int cf4 = pd.ng * hl4;
  const int ntot4 = R * cf4;
  float4* out4 = (float4*)out;
  for (int idx = tid; idx < ntot4; idx += stride) {
    const int r  = idx / cf4;
    const int c4 = idx - r * cf4;
    const int p  = c4 / hl4;
    const int l4 = c4 - p * hl4;
    const float4* pb = (const float4*)(sl ? pd.buf1[p] : pd.buf0[p]);
    out4[idx] = __ldcg(pb + r * hl4 + l4);
  }
}

static inline void launch_p2p_moe_reduce_ag(const P2PDev& pd, const float* rt_down, const float* sh_down,
                                            float* out, int R, int topk, int HL, cudaStream_t st) {
  const int ntot = R * pd.ng * HL;
  int nb = (ntot >= 20480) ? 16 : ((ntot >= 5120) ? 8 : 1);
  p2p_moe_reduce_ag_f4_k<<<nb, 256, 0, st>>>(pd, rt_down, sh_down, out, R, topk, HL);
}

// Fused partial-argmax reduce + P2P ArgMax
__global__ void p2p_reduce_argmax_1cta_k(P2PDev pd, const ValIdx* __restrict__ part_best, int npart, int* __restrict__ out_id) {
  const uint32_t sn = *pd.d_sense + 1u;
  ValIdx* dst = (ValIdx*)((sn & 1u) ? pd.buf1[pd.rank] : pd.buf0[pd.rank]);
  if (threadIdx.x == 0) {
    ValIdx best = {-1e30f, 0};
    for (int i = 0; i < npart; i++) {
      ValIdx c = part_best[i];
      if (c.v > best.v || (c.v == best.v && c.id < best.id)) best = c;
    }
    dst[0] = best;
  }
  __syncthreads();
  const uint32_t s = p2p_barrier_cta(pd);
  const int sl = s & 1u;
  if (threadIdx.x == 0) {
    ValIdx best = {-1e30f, 0};
    for (int p = 0; p < pd.ng; p++) {
      ValIdx c = ((const ValIdx*)(sl ? pd.buf1[p] : pd.buf0[p]))[0];
      if (c.v > best.v || (c.v == best.v && c.id < best.id)) best = c;
    }
    *out_id = best.id;
  }
}

struct P2PCtx {
  int ng = 8;
  P2PDev dev[D_MAX_NG];
  void init(int tp_ng) {
    ng = tp_ng;
    if (ng != 4 && ng != 8) { fprintf(stderr, "ds41: unsupported TP=%d (expected 4 or 8)\n", ng); exit(1); }
    int n = 0; cudaGetDeviceCount(&n);
    if (n < ng) { fprintf(stderr, "ds41: requires %d GPUs (found %d)\n", ng, n); exit(1); }
    for (int g = 0; g < ng; g++) {
      cudaSetDevice(g);
      for (int p = 0; p < ng; p++) {
        if (p == g) continue;
        int can = 0; cudaDeviceCanAccessPeer(&can, g, p);
        if (!can) { fprintf(stderr, "ds41: no P2P between GPU %d and %d\n", g, p); exit(1); }
        cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
          fprintf(stderr, "ds41: EnablePeerAccess(%d->%d): %s\n", g, p, cudaGetErrorString(e)); exit(1);
        }
        cudaGetLastError();
      }
    }
    void *b0[D_MAX_NG] = {}, *b1[D_MAX_NG] = {}; uint32_t *fl[D_MAX_NG] = {};
    for (int g = 0; g < ng; g++) {
      cudaSetDevice(g);
      cudaMalloc(&b0[g], D_P2P_BUF_BYTES);
      cudaMalloc(&b1[g], D_P2P_BUF_BYTES);
      cudaMalloc(&fl[g], ng * sizeof(uint32_t));
      cudaMemset(fl[g], 0, ng * sizeof(uint32_t));
      cudaMalloc(&dev[g].d_sense, sizeof(uint32_t)); cudaMemset(dev[g].d_sense, 0, sizeof(uint32_t));
      cudaMalloc(&dev[g].d_arr,   sizeof(uint32_t)); cudaMemset(dev[g].d_arr,   0, sizeof(uint32_t));
      cudaMalloc(&dev[g].d_go,    sizeof(uint32_t)); cudaMemset(dev[g].d_go,    0, sizeof(uint32_t));
    }
    for (int g = 0; g < ng; g++) {
      dev[g].rank = g;
      dev[g].ng = ng;
      for (int p = 0; p < D_MAX_NG; p++) {
        dev[g].buf0[p]  = (p < ng) ? b0[p] : nullptr;
        dev[g].buf1[p]  = (p < ng) ? b1[p] : nullptr;
        dev[g].flags[p] = (p < ng) ? fl[p] : nullptr;
      }
    }
  }
};
