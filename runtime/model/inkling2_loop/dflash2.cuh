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
  static constexpr bool Q8_DRAFT = true, Q4_DRAFT = true, DEFAULT_SEL = true;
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


// Dynamic R=kv_min..8 Best-First Selector Tree Builder for Inkling-2-Mini (STACK:0, ~6 us):
// Expands highest-probability tree nodes (using exact post-selector softcapped probabilities) until next node < tau or R=8.
// Automatically emits pure-chain meta (is_tree=0) when chosen nodes form a linear chain (ZERO tree overhead!).
__global__ void __launch_bounds__(512) sel_tree_build_ink(
    const int* __restrict__ cand, const float* __restrict__ candv, const float* __restrict__ hs,
    const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ,
    Ctl* __restrict__ tctl, InkTreeCtl* __restrict__ tc, int* __restrict__ dout_out, int* __restrict__ meta_out,
    int max_r, int kv_min, float tau, float softcap) {
  pdl_trigger(); pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float w[256], sc[16], p_node[8];
  __shared__ int s_tok[8], s_par[8], s_dep[8];
  __shared__ float pool_p[64];
  __shared__ int pool_par[64], pool_dep[64], pool_tok[64];
  __shared__ int pool_n, s_utok, s_step, s_exp_r, s_nr;
  if (tid == 0) {
    pool_n = 0; p_node[0] = 1.f; s_nr = 1;
    s_tok[0] = tctl->tok[0]; s_par[0] = -1; s_dep[0] = 0;
  }
  __syncthreads();
  auto score_step = [&](int utok, int r) {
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
  };
  const int lim = min(max_r, 8);
  score_step(s_tok[0], 1);
  if (tid == 0) {
    float mx = sc[0];
    for (int c = 1; c < 16; c++) if (sc[c] > mx) mx = sc[c];
    float se = 0.f;
    for (int c = 0; c < 16; c++) { sc[c] = __expf(sc[c] - mx); se += sc[c]; }
    const float inv = 1.f / se;
    unsigned um = 0u;
    for (int k = 0; k < 4; k++) {
      int bc = -1; float bv = 0.f;
      for (int c = 0; c < 16; c++) if (!(um & (1u << c)) && sc[c] > bv) { bv = sc[c]; bc = c; }
      if (bc < 0) break;
      um |= (1u << bc);
      const float pr = bv * inv;
      if ((k == 0 || pr >= 0.02f) && pool_n < 64) {
        pool_p[pool_n] = pr; pool_par[pool_n] = 0; pool_dep[pool_n] = 1; pool_tok[pool_n] = cand[16 + bc]; pool_n++;
      }
    }
  }
  __syncthreads();
  for (int r = 1; r < lim; r++) {
    if (tid == 0) {
      int bi = -1; float bp = -1.f;
      for (int i = 0; i < pool_n; i++) if (pool_p[i] > bp) { bp = pool_p[i]; bi = i; }
      if (bi >= 0 && (r < kv_min || bp >= tau)) {
        s_tok[r] = pool_tok[bi]; s_par[r] = pool_par[bi]; s_dep[r] = pool_dep[bi]; p_node[r] = bp;
        pool_p[bi] = -1.f; s_nr = r + 1;
        s_utok = s_tok[r]; s_step = s_dep[r] + 1; s_exp_r = (s_step <= 7 && r + 1 < lim) ? 1 : 0;
      } else {
        s_exp_r = -1;
      }
    }
    __syncthreads();
    if (s_exp_r < 0) break;
    if (s_exp_r > 0) {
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
          if ((k == 0 || pr >= 0.02f) && pool_n < 64) {
            pool_p[pool_n] = pr; pool_par[pool_n] = r; pool_dep[pool_n] = s_step; pool_tok[pool_n] = cand[s_step * 16 + bc]; pool_n++;
          }
        }
      }
      __syncthreads();
    }
  }
  if (tid == 0) {
    const int nr = max(kv_min, s_nr);
    bool is_chain = true;
    for (int r = 1; r < nr; r++) if (s_par[r] != r - 1) is_chain = false;
    const int pos0 = tctl->pos0, seq0 = tctl->seq0;
    if (is_chain) {
      tctl->batched = 0; tctl->nrows = nr;
      for (int r = 0; r < nr; r++) tctl->tok[r] = s_tok[r];
      for (int r = 1; r < nr; r++) dout_out[r - 1] = s_tok[r];
      meta_out[0] = nr; meta_out[1] = 0;
    } else {
      tc->pos0 = pos0; tc->seq0 = seq0; tc->nrows = nr;
      tctl->batched = 1; tctl->nrows = nr;
      for (int r = 0; r < nr; r++) {
        tc->tok[r] = s_tok[r]; tc->parent[r] = (int8_t)s_par[r]; tc->depth[r] = (int8_t)s_dep[r];
        tctl->tok[r] = s_tok[r]; tctl->pos[r] = pos0 + s_dep[r];
        int cur = r;
        for (int d = s_dep[r]; d >= 0; d--) { tc->anc[r][d] = (int8_t)cur; cur = s_par[cur]; }
        for (int d = s_dep[r] + 1; d < 8; d++) tc->anc[r][d] = 0;
        for (int j = 0; j < 4; j++) { const int k = s_dep[r] + j; tc->conv_src[r][j] = (k < 3) ? (int8_t)(-(3 - k)) : tc->anc[r][k - 3]; }
      }
      meta_out[0] = nr; meta_out[1] = 1;
    }
  }
}
