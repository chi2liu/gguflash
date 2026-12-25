#pragma once
// DFlash2 draft specialization for Inkling-2-Mini (5 non-causal SWA=2048 layers, 4 target taps [5,23,41,48], RoPE base=10000, tok_norm on anchor/mask embeddings, candidate selector)
#include "cuda/kernels/shared/dflash2.cuh"

struct DraftDimsInk {
  static constexpr int D_DL = 5, D_H = I_H, D_NH = 32, D_NKV = 8, D_QD = D_NH * I_HD, D_KVD = D_NKV * I_HD;
  static constexpr int D_FF = 6912, D_NTAP = I_NTAP, D_BLK = 8, D_TAPW = TAPW;
  static constexpr int D_CK = 2, D_CG = 16, D_NG = D_H / D_CG, D_DYN = 2 * D_NG * D_CK;   // 2304/16 = 144, D_DYN = 576
  static constexpr int D_CAUSAL = 0, D_SW = 2048;
  static constexpr int S_RANK = 256, S_K = 16;
};

__global__ void __launch_bounds__(256) ink_embed_dctl(const uint8_t* emb, const float* tok_norm, const DCtl* dctl, float* dx, float eps) {
  pdl_trigger(); pdl_wait();
  const int b = blockIdx.x, tid = threadIdx.x;
  const int tok = dctl->tok[b];
  const uint8_t* row = emb + (size_t)tok * (I_H / 32) * 34;
  float vals[9], ss = 0.f;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = tid + u * 256;
    const uint8_t* blk = row + (i >> 5) * 34;
    const float d = __half2float(*(const half*)blk);
    const float v = d * (float)((const int8_t*)(blk + 2))[i & 31];
    vals[u] = v; ss += v * v;
  }
  __shared__ float ws[8];
  ss = warp_sum(ss);
  if ((tid & 31) == 0) ws[tid >> 5] = ss;
  __syncthreads();
  float tot = (tid < 8) ? ws[tid] : 0.f;
  tot = warp_sum(tot);
  if (tid == 0) ws[0] = rsqrtf(tot * (1.f / (float)I_H) + eps);
  __syncthreads();
  const float inv = ws[0];
  float* dst = dx + (size_t)b * I_H;
#pragma unroll
  for (int u = 0; u < 9; u++) {
    const int i = tid + u * 256;
    dst[i] = vals[u] * inv * tok_norm[i];
  }
}

struct DraftInkCfg {
  using Dd = DraftDimsInk; using Eng = EInk; using Mod = MInk; using Buf = BInk;
  static constexpr int D_NH = Dd::D_NH, D_NKV = Dd::D_NKV, D_CAUSAL = Dd::D_CAUSAL, D_SW = Dd::D_SW;
  static constexpr float EPS = 1e-6f, BASE = 10000.f;
  static constexpr int MASK_ID = 200056;
  static constexpr bool Q8_DRAFT = true, DEFAULT_SEL = true;
  // selector_softcap_after_correction = true in Inkling-2-Mini-DFlash2: selector consumes raw un-softcapped logits; post-correction 30*tanh(x/30) is monotone
  static void logit_xform(const Mod&, float& ls, float& lc) { ls = 1.f; lc = 0.f; }
  static void embed_toks(const Mod& m, const DCtl* dctl, float* dx, cudaStream_t st, int B = 8) {
    launch(ink_embed_dctl, B, 256, st, (const uint8_t*)m.emb, (const float*)m.tok_norm, dctl, dx, m.eps);
  }
};
using DFInk = DFlash2<DraftInkCfg>;

// Lossless confidence-adaptive verification width for 48-visit sparse MoE:
// Evaluates exact post-selector softcapped (30*tanh(x/30)) candidate probabilities along the drafted chain
// and truncates target verification width KV in [kv_min, 1+nprop] when cumulative survival probability drops below tau.
// Target verification remains 100% greedy/rejection-exact (bit-identical output to plain decode).
__global__ void __launch_bounds__(512) ink_adaptive_kv(
    const int* __restrict__ cand, const float* __restrict__ candv, const float* __restrict__ hs,
    const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ,
    Ctl* __restrict__ tctl, const int* __restrict__ dout, int* __restrict__ kv_out,
    int nprop, int kv_min, float tau, float softcap) {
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
      float v = candv[r * 16 + warp] + a;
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
      if (1 + p >= kv_min && cum < tau && s_stop == 1 + nprop) {
        s_stop = 1 + p;
      }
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
