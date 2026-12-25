#pragma once

// ------------------------------------------------------------------ tensor loaders & expert repacking
static float* load_any_f32_ink(const Gguf& g, const std::string& name) {
  const Tensor& t = g.tensors.at(name);
  size_t n = 1; for (uint64_t d : t.dims) n *= d;
  const uint8_t* raw = g.base + g.data_start + t.off;
  if (t.type == 0) return (float*)dev_upload(raw, n * 4);
  std::vector<float> h(n);
  if (t.type == 30) {
    const uint16_t* p = (const uint16_t*)raw;
    for (size_t i = 0; i < n; i++) { uint32_t u = (uint32_t)p[i] << 16; float f; memcpy(&f, &u, 4); h[i] = f; }
  } else if (t.type == 1) {
    const uint16_t* p = (const uint16_t*)raw;
    for (size_t i = 0; i < n; i++) h[i] = f16_to_f32(p[i]);
  } else {
    fprintf(stderr, "unsupported float tensor type %d for %s\n", t.type, name.c_str()); exit(1);
  }
  return (float*)dev_upload(h.data(), n * 4);
}

// Transpose [ne0=64, ne1=2304] (GGUF dims=[64, 2304]) -> [64][2304] for coalesced warp reads in ink_msg_control
static float* load_ctrl_T_ink(const Gguf& g, const std::string& name) {
  const Tensor& t = g.tensors.at(name);
  if (t.dims.size() != 2 || (int)t.dims[0] != I_CTRL || (int)t.dims[1] != I_H || t.type != 0) {
    fprintf(stderr, "unexpected ctrl shape/type for %s\n", name.c_str()); exit(1);
  }
  const float* src = (const float*)(g.base + g.data_start + t.off);
  std::vector<float> tr((size_t)I_CTRL * I_H);
  for (int i = 0; i < I_H; i++)
    for (int k = 0; k < I_CTRL; k++)
      tr[(size_t)k * I_H + i] = src[(size_t)i * I_CTRL + k];
  return (float*)dev_upload(tr.data(), tr.size() * 4);
}

struct XExpInk { Mat m; long es[4] = {0, 0, 0, 0}; float* escale = nullptr; };
static XExpInk repack_exps_ink(const Gguf& g, const std::string& name, int K_pad = 0) {
  const Tensor& t = g.tensors.at(name);
  if (t.dims.size() != 3) { fprintf(stderr, "expected 3-D expert tensor: %s\n", name.c_str()); exit(1); }
  const int K = (int)t.dims[0], Ne = (int)t.dims[1], E = (int)t.dims[2];
  if (t.type != 8 && t.type != 12 && t.type != 13 && t.type != 14 && t.type != 40) {
    fprintf(stderr, "unsupported expert type %d for %s\n", t.type, name.c_str()); exit(1);
  }
  const size_t before = g_upsz.size();
  const uint8_t* raw = g.base + g.data_start + t.off;
  XExpInk x;
  x.m = (K_pad > K) ? repack_rows_padK(g, name, 0, Ne * E, K_pad)
                    : repack_native(t.type, raw, Ne * E, K, name.c_str());
  const size_t nt_total = (size_t)Ne * E / 16;
  for (int i = 0; i < 4; i++) if (x.m.p[i]) {
    const size_t sz = g_upsz.at(before + i);
    if (sz % nt_total) { fprintf(stderr, "tile stride not integral for %s ptr %d\n", name.c_str(), i); exit(1); }
    x.es[i] = (long)(sz / nt_total * (size_t)(Ne / 16));
  }
  if (t.type == 40) {
    const std::string pfx = name.size() > 7 ? name.substr(0, name.size() - 7) : name;
    if (g.tensors.count(pfx + ".scale")) x.escale = load_any_f32_ink(g, pfx + ".scale");
    else if (g.tensors.count(name + "_scale_2")) x.escale = load_any_f32_ink(g, name + "_scale_2");
  }
  return x;
}

// ------------------------------------------------------------------ model structures
struct PLInk {
  bool is_swa = true;
  Mat wq, wk, wv, wo, wgate, wrel;
  float *attn_norm = nullptr, *q_inp_norm = nullptr, *k_inp_norm = nullptr, *v_inp_norm = nullptr;
  float *q_clip = nullptr, *rel_clip = nullptr, *rel_bias = nullptr, *sink_proj = nullptr;
  float *k_conv = nullptr, *v_conv = nullptr, *attn_post_conv = nullptr, *ffn_post_conv = nullptr;
  float *k_conv_proj = nullptr, *v_conv_proj = nullptr;
  float *attn_res_query = nullptr, *ffn_res_query = nullptr;
  float *ffn_norm = nullptr, *router = nullptr, *exp_bias = nullptr;
  XExpInk gu_exps, down_exps;
  LoopCtrlPtrs lc{};
};

// Per-visit KV cache slot (48 slots; lin = false so ServeHybrid / Lanes snapshot all 48 KV caches uniformly)
struct SlotInk {
  bool lin = false;
  void *Kc = nullptr, *Vc = nullptr;
  float *Ksc = nullptr, *Vsc = nullptr;
  struct { float *S = nullptr, *convh = nullptr; } gp;
};

struct MInk {
  int V = 0, Vlim = 0, maxctx = 0, nseq = 1, ngdn = 0;
  float eps = 1e-6f, qk_clip = 22.62741661f, rel_clip = 8.f;
  float tau_floor = 8192.f, tau_alpha = 0.1f;
  float w_scale = 8.f, situ_beta = 4.f, situ_lb = 25.f, softcap = 30.f;
  std::vector<PLInk> PL;     // 24 physical layers
  std::vector<SlotInk> L;    // 48 KV cache slots
  float* convh = nullptr;    // [nseq, 48, 3, 6656] short-conv history
  uint8_t* emb = nullptr;
  float *tok_norm = nullptr, *onorm = nullptr, *out_res_query = nullptr;
  Mat head;
  const int* pt = nullptr; int maxp = 0, npages = 0; bool kvq8 = false;
  KvAddr ka() const { return {pt, maxp, maxctx}; }
};

static std::string bn_ink(int l, const char* s) { return "blk." + std::to_string(l) + "." + s; }

static MInk load_ink(const Gguf& g, int maxctx, int nseq = 1, bool paged = false, size_t pool_mb = 0, bool q8 = false) {
  MInk m; m.maxctx = maxctx; m.nseq = nseq; m.kvq8 = q8;
  if (g.sval.at("general.architecture") != "inkling2_loop") { fprintf(stderr, "not an inkling2_loop GGUF\n"); exit(1); }
  const int nl = (int)g.nval.at("inkling2_loop.block_count");
  if (nl != I_PL || (int)g.nval.at("inkling2_loop.embedding_length") != I_H ||
      (int)g.nval.at("inkling2_loop.expert_count") != I_NE || (int)g.nval.at("inkling2_loop.expert_used_count") != I_TOPK ||
      (int)g.nval.at("inkling2_loop.loop.count") != I_LPASS || (int)g.nval.at("inkling2_loop.loop.start") != I_PRE ||
      (int)g.nval.at("inkling2_loop.loop.end") != I_PRE + I_LOOP) {
    fprintf(stderr, "unexpected Inkling-2-Mini shapes in GGUF\n"); exit(1);
  }
  m.eps       = (float)g.nval.at("inkling2_loop.attention.layer_norm_rms_epsilon");
  m.qk_clip   = (float)g.nval.at("inkling2_loop.attention.qk_clip");
  m.rel_clip  = (float)g.nval.at("inkling2_loop.attention.relative_clip");
  m.tau_floor = (float)g.nval.at("inkling2_loop.attention.log_scale_floor");
  m.tau_alpha = (float)g.nval.at("inkling2_loop.attention.log_scale_alpha");
  if (g.nval.count("inkling2_loop.expert_weights_scale")) m.w_scale = (float)g.nval.at("inkling2_loop.expert_weights_scale");
  if (g.nval.count("inkling2_loop.activation.situ_beta")) m.situ_beta = (float)g.nval.at("inkling2_loop.activation.situ_beta");
  if (g.nval.count("inkling2_loop.activation.situ_linear_beta")) m.situ_lb = (float)g.nval.at("inkling2_loop.activation.situ_linear_beta");
  if (g.nval.count("inkling2_loop.final_logit_softcapping")) m.softcap = (float)g.nval.at("inkling2_loop.final_logit_softcapping");

  const Tensor& te = g.tensors.at("token_embd.weight");
  if (te.type != 8) { fprintf(stderr, "token_embd.weight must be Q8_0\n"); exit(1); }
  m.V    = (int)te.dims[1];
  m.Vlim = g.nval.count("inkling2_loop.vocab_size_unpadded") ? (int)g.nval.at("inkling2_loop.vocab_size_unpadded") : m.V;
  m.emb  = (uint8_t*)dev_upload(g.base + g.data_start + te.off, (size_t)m.V * (I_H / 32) * 34);
  m.tok_norm      = load_any_f32_ink(g, "token_embd_norm.weight");
  m.onorm         = load_any_f32_ink(g, "output_norm.weight");
  m.out_res_query = load_any_f32_ink(g, "output_res_query.weight");
  m.head          = repack(g, "output.weight");

  if (paged) {
    m.maxp = (maxctx + KV_PAGE - 1) / KV_PAGE + 2;
    m.npages = kv_pool_pages(pool_mb, (size_t)I_VL * 2 * I_NKV * KV_PAGE * (q8 ? I_HD + 4 : I_HD * 2), nseq, m.maxp);
  }

  for (int l = 0; l < I_PL; l++) {
    PLInk P;
    P.is_swa = g.tensors.count(bn_ink(l, "attn_norm.weight")) > 0;
    P.wq    = repack(g, bn_ink(l, "attn_q.weight"));
    P.wk    = repack(g, bn_ink(l, "attn_k.weight"));
    P.wv    = repack(g, bn_ink(l, "attn_v.weight"));
    P.wo    = repack(g, bn_ink(l, "attn_output.weight"));
    P.wgate = repack(g, bn_ink(l, "attn_gate.weight"));
    P.wrel  = repack(g, bn_ink(l, "attn_rel.weight"));

    P.q_clip    = load_any_f32_ink(g, bn_ink(l, "attn_q_clip.weight"));
    P.rel_clip  = load_any_f32_ink(g, bn_ink(l, "attn_rel_clip.weight"));
    P.rel_bias  = load_any_f32_ink(g, bn_ink(l, "attn_rel_bias.weight"));
    P.sink_proj = load_any_f32_ink(g, bn_ink(l, "attn_sink_proj.weight"));

    P.k_conv         = load_any_f32_ink(g, bn_ink(l, "attn_k_conv.weight"));
    P.v_conv         = load_any_f32_ink(g, bn_ink(l, "attn_v_conv.weight"));
    P.attn_post_conv = load_any_f32_ink(g, bn_ink(l, "attn_post_conv.weight"));
    P.ffn_post_conv  = load_any_f32_ink(g, bn_ink(l, "ffn_post_conv.weight"));

    if (P.is_swa) {
      P.attn_norm = load_any_f32_ink(g, bn_ink(l, "attn_norm.weight"));
    } else {
      P.q_inp_norm  = load_any_f32_ink(g, bn_ink(l, "attn_q_inp_norm.weight"));
      P.k_inp_norm  = load_any_f32_ink(g, bn_ink(l, "attn_k_inp_norm.weight"));
      P.v_inp_norm  = load_any_f32_ink(g, bn_ink(l, "attn_v_inp_norm.weight"));
      P.k_conv_proj = load_any_f32_ink(g, bn_ink(l, "attn_k_conv_proj.weight"));
      P.v_conv_proj = load_any_f32_ink(g, bn_ink(l, "attn_v_conv_proj.weight"));
    }

    if (l > 0) P.attn_res_query = load_any_f32_ink(g, bn_ink(l, "attn_res_query.weight"));
    P.ffn_res_query = load_any_f32_ink(g, bn_ink(l, "ffn_res_query.weight"));
    P.ffn_norm      = load_any_f32_ink(g, bn_ink(l, "ffn_norm.weight"));
    P.router        = load_any_f32_ink(g, bn_ink(l, "ffn_gate_inp.weight"));
    if (g.tensors.count(bn_ink(l, "exp_probs_b.bias"))) P.exp_bias = load_any_f32_ink(g, bn_ink(l, "exp_probs_b.bias"));

    P.gu_exps   = repack_exps_ink(g, bn_ink(l, "ffn_gate_up_exps.weight"), 0);
    P.down_exps = repack_exps_ink(g, bn_ink(l, "ffn_down_exps.weight"), I_FF_PAD);

    if (l >= I_PRE && l < I_PRE + I_LOOP) {
      P.lc.msg_query = load_any_f32_ink(g, bn_ink(l, "loop_msg_query.weight"));
      static const char* cname[4] = {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"};
      for (int c = 0; c < 4; c++) {
        const std::string pfx = bn_ink(l, cname[c]);
        P.lc.down[c]     = load_any_f32_ink(g, pfx + "_down.weight");
        P.lc.gain_T[c]   = load_ctrl_T_ink(g, pfx + "_gain.weight");
        P.lc.forget_T[c] = load_ctrl_T_ink(g, pfx + "_forget.weight");
      }
    }

    m.PL.push_back(P);
    if (l % 6 == 5) fprintf(stderr, "  loaded %d/%d physical layers\n", l + 1, I_PL);
  }

  const size_t rows = paged ? (size_t)m.npages * I_NKV * KV_PAGE : (size_t)nseq * I_NKV * maxctx;
  const size_t kv_bytes = rows * I_HD * (q8 ? 1 : sizeof(half));
  m.L.resize(I_VL);
  for (int il = 0; il < I_VL; il++) {
    CK(cudaMalloc(&m.L[il].Kc, kv_bytes)); CK(cudaMalloc(&m.L[il].Vc, kv_bytes));
    if (q8) {
      CK(cudaMalloc(&m.L[il].Ksc, rows * 4)); CK(cudaMalloc(&m.L[il].Vsc, rows * 4));
      CK(cudaMemset(m.L[il].Ksc, 0, rows * 4)); CK(cudaMemset(m.L[il].Vsc, 0, rows * 4));
    }
  }
  const size_t conv_floats = (size_t)nseq * I_VL * I_CONV_H * I_CONV_CH;
  CK(cudaMalloc(&m.convh, conv_floats * 4)); CK(cudaMemset(m.convh, 0, conv_floats * 4));
  return m;
}

// ------------------------------------------------------------------ Zero-tail Q8_0 multi-input GEMV (NW=9 for K=2304, NW=6 for K=3072)
struct MSegQ80Ink {
  const void *p0, *p1;
  const int8_t* xB;
  const float2* xsc;
  float* out;
  int N, ldo, mode, block0;
};
struct MArgsQ80Ink {
  int K, R, nseg;
  MSegQ80Ink seg[5];
};

template <int NT, int NW, int BM = 1>
__global__ void __launch_bounds__(NW * 32, (NT <= 2 && BM == 1) ? 4 : 2) gemv_q80_ink(MArgsQ80Ink a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  const int bid = blockIdx.x * BM;
  MSegQ80Ink s = a.seg[0];
  if (a.nseg > 1 && bid >= a.seg[1].block0) s = a.seg[1];
  if (a.nseg > 2 && bid >= a.seg[2].block0) s = a.seg[2];
  if (a.nseg > 3 && bid >= a.seg[3].block0) s = a.seg[3];
  if (a.nseg > 4 && bid >= a.seg[4].block0) s = a.seg[4];
  const int tile = bid - s.block0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nsb = a.K >> 8, ngroups = a.K >> 5;
  float acc[BM][NT][4];
#pragma unroll
  for (int m = 0; m < BM; m++)
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;
  pdl_trigger();
  const uint4* wq = (const uint4*)s.p0;
  const uint4* dp = (const uint4*)s.p1;
  bool first = true;
  if constexpr (NT <= 2) {
    for (int sb = warp; sb < nsb; sb += NW) {
      uint4 dAv[BM], dBv[BM], W[BM][4];
#pragma unroll
      for (int m = 0; m < BM; m++) {
        const size_t base = (size_t)(tile + m) * nsb + sb;
        dAv[m] = __ldg(dp + base * 16 + g); dBv[m] = __ldg(dp + base * 16 + g + 8);
#pragma unroll
        for (int j = 0; j < 4; j++) W[m][j] = __ldg(wq + (base * 8 + j) * 32 + lane);
      }
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint4 U[BM][4];
#pragma unroll
        for (int m = 0; m < BM; m++) {
          const size_t base = (size_t)(tile + m) * nsb + sb;
          if (h == 0) {
#pragma unroll
            for (int j = 0; j < 4; j++) U[m][j] = W[m][j];
          } else {
#pragma unroll
            for (int j = 0; j < 4; j++) U[m][j] = __ldg(wq + (base * 8 + 4 + j) * 32 + lane);
          }
        }
#pragma unroll
        for (int j2 = 0; j2 < 4; j2++) {
          const int j = h * 4 + j2;
          const int group = sb * 8 + j;
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint2 b = *((const uint2*)s.xB + ((size_t)n * ngroups + group) * 32 + lane);
            const float4 xv = *((const float4*)s.xsc + ((size_t)n * ngroups + group) * 4 + t4);
#pragma unroll
            for (int m = 0; m < BM; m++) {
              const float Af = sel_f16(dAv[m], j), Ag = sel_f16(dBv[m], j);
              int c[4];
              mma_k32_s8(c, U[m][j2].x, U[m][j2].z, U[m][j2].y, U[m][j2].w, b.x, b.y);
              acc[m][n][0] += xv.x * Af * (float)c[0];
              acc[m][n][1] += xv.z * Af * (float)c[1];
              acc[m][n][2] += xv.x * Ag * (float)c[2];
              acc[m][n][3] += xv.z * Ag * (float)c[3];
            }
          }
        }
      }
    }
  } else {
    for (int sb = warp; sb < nsb; sb += NW) {
      uint4 dAv[BM], dBv[BM], W0[BM];
#pragma unroll
      for (int m = 0; m < BM; m++) {
        const size_t base = (size_t)(tile + m) * nsb + sb;
        dAv[m] = __ldg(dp + base * 16 + g); dBv[m] = __ldg(dp + base * 16 + g + 8);
        W0[m] = __ldg(wq + (base * 8) * 32 + lane);
      }
      if (first) { pdl_wait(); first = false; }
#pragma unroll 1
      for (int j = 0; j < 8; j++) {
        uint4 U[BM];
#pragma unroll
        for (int m = 0; m < BM; m++) U[m] = (j == 0) ? W0[m] : __ldg(wq + (((size_t)(tile + m) * nsb + sb) * 8 + j) * 32 + lane);
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)s.xB + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)s.xsc + ((size_t)n * ngroups + group) * 4 + t4);
#pragma unroll
          for (int m = 0; m < BM; m++) {
            const float Af = sel_f16(dAv[m], j), Ag = sel_f16(dBv[m], j);
            int c[4];
            mma_k32_s8(c, U[m].x, U[m].z, U[m].y, U[m].w, b.x, b.y);
            acc[m][n][0] += xv.x * Af * (float)c[0];
            acc[m][n][1] += xv.z * Af * (float)c[1];
            acc[m][n][2] += xv.x * Ag * (float)c[2];
            acc[m][n][3] += xv.z * Ag * (float)c[3];
          }
        }
      }
    }
  }
  if (first) pdl_wait();
#pragma unroll
  for (int m = 0; m < BM; m++) {
#pragma unroll
    for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
      for (int n = 0; n < NTS; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) red[warp][n * 4 + e][lane] = acc[m][pass * NTS + n][e];
      __syncthreads();
      for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
        const int e = idx >> 5, l = idx & 31;
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) v += red[w][e][l];
        const int n = pass * NTS + (e >> 2), ei = e & 3, lg = l >> 2, lt = l & 3;
        const int row = (tile + m) * 16 + lg + (ei >> 1) * 8;
        const int col = n * 8 + lt * 2 + (ei & 1);
        if (col < a.R) { float* o = s.out + (size_t)col * s.ldo + row; if (s.mode == 0) *o = v; else *o += v; }
      }
      __syncthreads();
    }
  }
}

static MSegQ80Ink mkseg_q80_ink(const Mat& m, const int8_t* xB, const float2* xsc, float* out, int ldo, int mode = 0) {
  return MSegQ80Ink{m.p[0], m.p[1], xB, xsc, out, m.N, ldo, mode, 0};
}

template <int NW, int BM = 1>
static void launch_q80_ink(int R, int K, std::initializer_list<MSegQ80Ink> segs, cudaStream_t st) {
  MArgsQ80Ink a{}; a.K = K; a.R = R; a.nseg = 0;
  int tot = 0;
  for (auto s : segs) { s.block0 = tot; tot += s.N / 16; a.seg[a.nseg++] = s; }
  const int grid = tot / BM, blk = NW * 32;
  if      (R <= 8)  launch(gemv_q80_ink<1, NW, BM>, grid, blk, st, a);
  else if (R <= 16) launch(gemv_q80_ink<2, NW, BM>, grid, blk, st, a);
  else if (R <= 32) launch(gemv_q80_ink<4, NW, BM>, grid, blk, st, a);
  else              launch(gemv_q80_ink<8, NW, BM>, grid, blk, st, a);
}

// ------------------------------------------------------------------ MoE MMA kernels (NW=9 zero-tail: 9*256=2304 for gu, 9*128=1152 for down)
template <int NT, int NW, bool HALF_SB>
__global__ void __launch_bounds__(NW * 32, 4) gemv_mma_x_ink(MArgsX a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  pdl_wait();
  const int bid = blockIdx.x, j = blockIdx.y;
  const MSegX& sx = a.seg[0];
  const int e = sx.eidx[j];
  const char* p0 = (const char*)sx.p0 + (size_t)e * sx.es[0];
  const char* p1 = (const char*)sx.p1 + (size_t)e * sx.es[1];
  const char* p2 = (const char*)sx.p2 + (size_t)e * sx.es[2];
  const char* p3 = (const char*)sx.p3 + (size_t)e * sx.es[3];
  const float esc = sx.escale ? sx.escale[e] : 1.f;
  const int8_t* xBp  = a.xB  + (size_t)(j / sx.xdiv) * sx.xoff;
  const float2* xscp = a.xsc + (size_t)(j / sx.xdiv) * sx.soff;
  float* outp = sx.out + (size_t)j * sx.ooff;

  const int tile = bid - sx.block0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int K = a.K, nsb = K >> 8, ngroups = K >> 5;
  const int nchunks = HALF_SB ? (I_FF / 128) : nsb;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int q = 0; q < 4; q++) acc[n][q] = 0.f;

  pdl_trigger();
  if (sx.fmt == F_NVFP4) {
    const uint4* qs = (const uint4*)p0; const uint4* dp = (const uint4*)p1;
    for (int ch = warp; ch < nchunks; ch += NW) {
      const int sb = HALF_SB ? (ch >> 1) : ch;
      const int q4_0 = HALF_SB ? ((ch & 1) * 2) : 0;
      const int q4_1 = HALF_SB ? (q4_0 + 2) : 4;
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = __ldg(dp + base * 16 + g), sG8 = __ldg(dp + base * 16 + g + 8);
#pragma unroll
      for (int q4 = q4_0; q4 < q4_1; q4++) {
        const uint4 W = __ldg(qs + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int up = 0; up < 2; up++) {
          const int2 av = tab16_nvfp4(up ? W.z : W.x), bv = tab16_nvfp4(up ? W.w : W.y);
          const int group = sb * 8 + q4 * 2 + up;
          uint2 bvec[NT]; float4 xvec[NT];
#pragma unroll
          for (int n = 0; n < NT; n++) {
            bvec[n] = *((const uint2*)xBp + ((size_t)n * ngroups + group) * 32 + lane);
            xvec[n] = *((const float4*)xscp + ((size_t)n * ngroups + group) * 4 + t4);
          }
#pragma unroll
          for (int hl = 0; hl < 2; hl++) {
            const int st = q4 * 4 + up * 2 + hl;
            const uint32_t a0 = (uint32_t)(hl ? av.y : av.x), a1 = (uint32_t)(hl ? bv.y : bv.x);
            const float Rg = esc * ue4m3_f((uint8_t)sel_byte(sG, st)), Rg8 = esc * ue4m3_f((uint8_t)sel_byte(sG8, st));
#pragma unroll
            for (int n = 0; n < NT; n++) {
              const uint32_t b = hl ? bvec[n].y : bvec[n].x;
              const float4 xv = xvec[n];
              int c[4]; mma_k16(c, a0, a1, b);
              acc[n][0] += xv.x * Rg * (float)c[0]; acc[n][1] += xv.z * Rg * (float)c[1];
              acc[n][2] += xv.x * Rg8 * (float)c[2]; acc[n][3] += xv.z * Rg8 * (float)c[3];
            }
          }
        }
      }
    }
  } else if (sx.fmt == F_Q4K || sx.fmt == F_Q5K) {
    const bool q5 = (sx.fmt == F_Q5K);
    const uint4* qs = (const uint4*)p0; const uint4* meta = (const uint4*)p1; const uint32_t* dd = (const uint32_t*)p2; const uint32_t* qhp = (const uint32_t*)p3;
    for (int ch = warp; ch < nchunks; ch += NW) {
      const int sb = HALF_SB ? (ch >> 1) : ch;
      const int k0 = HALF_SB ? ((ch & 1) * 2) : 0, k1 = HALF_SB ? (k0 + 2) : 4;
      const int j0 = k0 * 2, j1 = k1 * 2;
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4]; uint32_t qhw[4] = {0, 0, 0, 0};
#pragma unroll
      for (int k = k0; k < k1; k++) { w[k] = __ldg(qs + base * 128 + k * 32 + lane); if (q5) qhw[k] = __ldg(qhp + base * 128 + k * 32 + lane); }
      const uint4 mA = __ldg(meta + base * 16 + g), mB = __ldg(meta + base * 16 + g + 8);
      const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
#pragma unroll
      for (int jj = j0; jj < j1; jj++) {
        const int k = jj >> 1, hl = jj & 1, sh = hl * 4;
        const uint32_t m = 0x0F0F0F0Fu, qq = qhw[k];
        uint32_t a0 = (w[k].x >> sh) & m, a2 = (w[k].y >> sh) & m, a1 = (w[k].z >> sh) & m, a3 = (w[k].w >> sh) & m;
        if (q5) {
          a0 |= spread4((qq >> (4 * (hl * 4 + 0))) & 15) << 4; a2 |= spread4((qq >> (4 * (hl * 4 + 1))) & 15) << 4;
          a1 |= spread4((qq >> (4 * (hl * 4 + 2))) & 15) << 4; a3 |= spread4((qq >> (4 * (hl * 4 + 3))) & 15) << 4;
        }
        const float Af = dA.x * (float)sel_byte(mA, jj), Bf = dA.y * (float)sel_byte(mA, 8 + jj);
        const float Ag = dB.x * (float)sel_byte(mB, jj), Bg = dB.y * (float)sel_byte(mB, 8 + jj);
        const int group = sb * 8 + jj;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)xBp + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)xscp + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4]; mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y); acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y); acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else if (sx.fmt == F_Q80) {
    const uint4* wq = (const uint4*)p0; const uint4* dp = (const uint4*)p1;
    for (int ch = warp; ch < nchunks; ch += NW) {
      const int sb = HALF_SB ? (ch >> 1) : ch;
      const int j0 = HALF_SB ? ((ch & 1) * 4) : 0, j1 = HALF_SB ? (j0 + 4) : 8;
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 dAv = __ldg(dp + base * 16 + g), dBv = __ldg(dp + base * 16 + g + 8);
#pragma unroll
      for (int jj = j0; jj < j1; jj++) {
        const uint4 U = __ldg(wq + (base * 8 + jj) * 32 + lane);
        const float Af = sel_f16(dAv, jj), Ag = sel_f16(dBv, jj);
        const int group = sb * 8 + jj;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)xBp + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)xscp + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4]; mma_k32_s8(c, U.x, U.z, U.y, U.w, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    }
  } else {
    const uint4* ql = (const uint4*)p0; const uint2* qh = (const uint2*)p1; const uint4* scp = (const uint4*)p2; const half* dp = (const half*)p3;
    for (int ch = warp; ch < nchunks; ch += NW) {
      const int sb = HALF_SB ? (ch >> 1) : ch;
      const int q4_0 = HALF_SB ? ((ch & 1) * 2) : 0, q4_1 = HALF_SB ? (q4_0 + 2) : 4;
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = __ldg(scp + base * 16 + g), sG8 = __ldg(scp + base * 16 + g + 8);
      const float dG = __half2float(dp[base * 16 + g]), dG8 = __half2float(dp[base * 16 + g + 8]);
#pragma unroll
      for (int q4 = q4_0; q4 < q4_1; q4++) {
        const uint4 W = __ldg(ql + (base * 4 + q4) * 32 + lane);
        const uint2 H = __ldg(qh + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int uu = 0; uu < 4; uu++) {
          const int st = q4 * 4 + uu;
          const uint32_t a0 = unpack6(uu, W.x, W.y, H.x), a1 = unpack6(uu, W.z, W.w, H.y);
          const float Rg = dG * (float)(int8_t)sel_byte(sG, st), Rg8 = dG8 * (float)(int8_t)sel_byte(sG8, st);
          const int group = sb * 8 + (st >> 1);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint32_t b = *((const uint32_t*)xBp + (((size_t)n * ngroups + group) * 32 + lane) * 2 + (st & 1));
            const float4 xv = *((const float4*)xscp + ((size_t)n * ngroups + group) * 4 + t4);
            int c[4]; mma_k16(c, a0, a1, b);
            acc[n][0] += xv.x * Rg * (float)c[0]; acc[n][1] += xv.z * Rg * (float)c[1];
            acc[n][2] += xv.x * Rg8 * (float)c[2]; acc[n][3] += xv.z * Rg8 * (float)c[3];
          }
        }
      }
    }
  }

#pragma unroll
  for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
    for (int n = 0; n < NTS; n++)
#pragma unroll
      for (int q = 0; q < 4; q++) red[warp][n * 4 + q][lane] = acc[pass * NTS + n][q];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
      const int q = idx >> 5, l = idx & 31;
      float v = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) v += red[w2][q][l];
      const int n = pass * NTS + (q >> 2), ei = q & 3, lg = l >> 2, lt = l & 3;
      const int row = tile * 16 + lg + (ei >> 1) * 8;
      const int col = n * 8 + lt * 2 + (ei & 1);
      if (col < a.R) outp[(size_t)col * sx.ldo + row] = v;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(128) moe_group_ink(const int* eid, int n, int* gu) {
  pdl_trigger(); pdl_wait();
  __shared__ int s_e[64], s_rank[64], s_unit[I_NE], s_cnt[64], s_nu;
  const int j = threadIdx.x;
  if (j < 64) s_cnt[j] = 0;
  if (j < n) {
    const int e = eid[j]; s_e[j] = e;
    int rk = 0; for (int i = 0; i < j; i++) rk += (eid[i] == e);
    s_rank[j] = rk;
  }
  __syncthreads();
  if (j == 0) {
    int u = 0;
    for (int i = 0; i < n; i++) if (s_rank[i] == 0) { s_unit[s_e[i]] = u; gu[16 + u] = s_e[i]; u++; }
    s_nu = u; gu[0] = u;
  }
  __syncthreads();
  if (j < n) { const int u = s_unit[s_e[j]]; gu[272 + 16 * u + s_rank[j]] = j; atomicAdd(&s_cnt[u], 1); }
  __syncthreads();
  if (j < s_nu) gu[144 + j] = s_cnt[j];
}

template <int TSHIFT>
__global__ void __launch_bounds__(256) moe_sched_ink(const int* eid, int n, int* tp) {
  constexpr int TILE = 1 << TSHIFT;
  pdl_trigger(); pdl_wait();
  __shared__ int cnt[I_NE], off[I_NE], tbase[I_NE], sorted[MAXR * I_TOPK];
  const int tid = threadIdx.x;
  if (tid < I_NE) cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < n; i += 256) atomicAdd(&cnt[eid[i]], 1);
  __syncthreads();
  if (tid == 0) {
    int roff = 0, ut = 0;
    for (int e = 0; e < I_NE; e++) {
      off[e] = roff; tbase[e] = ut;
      const int c = cnt[e], nt = (c + TILE - 1) >> TSHIFT;
      for (int k = 0; k < nt; k++) {
        tp[16 + ut + k] = e;
        tp[528 + ut + k] = min(TILE, c - k * TILE);
      }
      roff += c; ut += nt;
    }
    tp[0] = ut;
  }
  __syncthreads();
  if (tid < I_NE && cnt[tid] > 0) {
    int pos = off[tid];
    for (int j = 0; j < n; j++) if (eid[j] == tid) sorted[pos++] = j;
  }
  __syncthreads();
  if (tid < I_NE && cnt[tid] > 0) {
    const int c = cnt[tid], base_r = off[tid], base_u = tbase[tid];
    for (int i = 0; i < c; i++) tp[1040 + TILE * (base_u + (i >> TSHIFT)) + (i & (TILE - 1))] = sorted[base_r + i];
  }
}

struct MArgsGInk {
  const int8_t* xB; const float2* xsc;
  int K, rshift;
  MSegX sx;
  const int* tab;
  int e_off, cnt_off, lst_off, lst_stride;
};

template <int NT, int NW, int MINB, bool HALF_SB>
__global__ void __launch_bounds__(NW * 32, MINB) gemv_mma_g_ink(MArgsGInk a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  pdl_wait();
  const int u = blockIdx.y;
  if (u >= a.tab[0]) return;
  const int tile = blockIdx.x;
  const MSegX& sx = a.sx;
  const int e = a.tab[a.e_off + u], cnt = a.tab[a.cnt_off + u];
  const int* lst = a.tab + a.lst_off + a.lst_stride * u;
  const char* p0 = (const char*)sx.p0 + (size_t)e * sx.es[0];
  const char* p1 = (const char*)sx.p1 + (size_t)e * sx.es[1];
  const char* p2 = (const char*)sx.p2 + (size_t)e * sx.es[2];
  const char* p3 = (const char*)sx.p3 + (size_t)e * sx.es[3];
  const float esc = sx.escale ? sx.escale[e] : 1.f;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int K = a.K, nsb = K >> 8, ngroups = K >> 5;
  const int nchunks = HALF_SB ? (I_FF / 128) : nsb;

  int srcb[NT], src0[NT], src1[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) {
    const int cb = n * 8 + g, c0 = n * 8 + 2 * t4;
    srcb[n] = cb < cnt ? (lst[cb] >> a.rshift) : -1;
    src0[n] = c0 < cnt ? (lst[c0] >> a.rshift) : -1;
    src1[n] = (c0 + 1) < cnt ? (lst[c0 + 1] >> a.rshift) : -1;
  }

  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int q = 0; q < 4; q++) acc[n][q] = 0.f;

  auto ldb = [&](int n, int group) -> uint2 {
    const int s = srcb[n]; if (s < 0) return make_uint2(0u, 0u);
    return *((const uint2*)a.xB + ((size_t)(s >> 3) * ngroups + group) * 32 + (s & 7) * 4 + t4);
  };
  auto ldb1 = [&](int n, int group, int half) -> uint32_t {
    const int s = srcb[n]; if (s < 0) return 0u;
    return *((const uint32_t*)a.xB + (((size_t)(s >> 3) * ngroups + group) * 32 + (s & 7) * 4 + t4) * 2 + half);
  };
  auto ldx = [&](int n, int group) -> float4 {
    float2 x0 = make_float2(0.f, 0.f), x1 = x0;
    const int s0 = src0[n], s1 = src1[n];
    if (s0 >= 0) x0 = a.xsc[((size_t)(s0 >> 3) * ngroups + group) * 8 + (s0 & 7)];
    if (s1 >= 0) x1 = a.xsc[((size_t)(s1 >> 3) * ngroups + group) * 8 + (s1 & 7)];
    return make_float4(x0.x, x0.y, x1.x, x1.y);
  };

  pdl_trigger();
  if (sx.fmt == F_NVFP4) {
    const uint4* qs = (const uint4*)p0; const uint4* dp = (const uint4*)p1;
    for (int ch = warp; ch < nchunks; ch += NW) {
      const int sb = HALF_SB ? (ch >> 1) : ch;
      const int q4_0 = HALF_SB ? ((ch & 1) * 2) : 0, q4_1 = HALF_SB ? (q4_0 + 2) : 4;
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = __ldg(dp + base * 16 + g), sG8 = __ldg(dp + base * 16 + g + 8);
#pragma unroll
      for (int q4 = q4_0; q4 < q4_1; q4++) {
        const uint4 W = __ldg(qs + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int up = 0; up < 2; up++) {
          const int2 av = tab16_nvfp4(up ? W.z : W.x), bv = tab16_nvfp4(up ? W.w : W.y);
          const int group = sb * 8 + q4 * 2 + up;
          uint2 bvec[NT]; float4 xvec[NT];
#pragma unroll
          for (int n = 0; n < NT; n++) { bvec[n] = ldb(n, group); xvec[n] = ldx(n, group); }
#pragma unroll
          for (int hl = 0; hl < 2; hl++) {
            const int st = q4 * 4 + up * 2 + hl;
            const uint32_t a0 = (uint32_t)(hl ? av.y : av.x), a1 = (uint32_t)(hl ? bv.y : bv.x);
            const float Rg = esc * ue4m3_f((uint8_t)sel_byte(sG, st)), Rg8 = esc * ue4m3_f((uint8_t)sel_byte(sG8, st));
#pragma unroll
            for (int n = 0; n < NT; n++) {
              const uint32_t b = hl ? bvec[n].y : bvec[n].x; const float4 xv = xvec[n];
              int c[4]; mma_k16(c, a0, a1, b);
              acc[n][0] += xv.x * Rg * (float)c[0]; acc[n][1] += xv.z * Rg * (float)c[1];
              acc[n][2] += xv.x * Rg8 * (float)c[2]; acc[n][3] += xv.z * Rg8 * (float)c[3];
            }
          }
        }
      }
    }
  } else if (sx.fmt == F_Q4K || sx.fmt == F_Q5K) {
    const bool q5 = (sx.fmt == F_Q5K);
    const uint4* qs = (const uint4*)p0; const uint4* meta = (const uint4*)p1; const uint32_t* dd = (const uint32_t*)p2; const uint32_t* qhp = (const uint32_t*)p3;
    for (int ch = warp; ch < nchunks; ch += NW) {
      const int sb = HALF_SB ? (ch >> 1) : ch;
      const int k0 = HALF_SB ? ((ch & 1) * 2) : 0, k1 = HALF_SB ? (k0 + 2) : 4;
      const int j0 = k0 * 2, j1 = k1 * 2;
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4]; uint32_t qhw[4] = {0, 0, 0, 0};
#pragma unroll
      for (int k = k0; k < k1; k++) { w[k] = __ldg(qs + base * 128 + k * 32 + lane); if (q5) qhw[k] = __ldg(qhp + base * 128 + k * 32 + lane); }
      const uint4 mA = __ldg(meta + base * 16 + g), mB = __ldg(meta + base * 16 + g + 8);
      const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
#pragma unroll
      for (int jj = j0; jj < j1; jj++) {
        const int k = jj >> 1, hl = jj & 1, sh = hl * 4;
        const uint32_t m = 0x0F0F0F0Fu, qq = qhw[k];
        uint32_t a0 = (w[k].x >> sh) & m, a2 = (w[k].y >> sh) & m, a1 = (w[k].z >> sh) & m, a3 = (w[k].w >> sh) & m;
        if (q5) {
          a0 |= spread4((qq >> (4 * (hl * 4 + 0))) & 15) << 4; a2 |= spread4((qq >> (4 * (hl * 4 + 1))) & 15) << 4;
          a1 |= spread4((qq >> (4 * (hl * 4 + 2))) & 15) << 4; a3 |= spread4((qq >> (4 * (hl * 4 + 3))) & 15) << 4;
        }
        const float Af = dA.x * (float)sel_byte(mA, jj), Bf = dA.y * (float)sel_byte(mA, 8 + jj);
        const float Ag = dB.x * (float)sel_byte(mB, jj), Bg = dB.y * (float)sel_byte(mB, 8 + jj);
        const int group = sb * 8 + jj;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = ldb(n, group); const float4 xv = ldx(n, group);
          int c[4]; mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y); acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y); acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else if (sx.fmt == F_Q80) {
    const uint4* wq = (const uint4*)p0; const uint4* dp = (const uint4*)p1;
    for (int ch = warp; ch < nchunks; ch += NW) {
      const int sb = HALF_SB ? (ch >> 1) : ch;
      const int j0 = HALF_SB ? ((ch & 1) * 4) : 0, j1 = HALF_SB ? (j0 + 4) : 8;
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 dAv = __ldg(dp + base * 16 + g), dBv = __ldg(dp + base * 16 + g + 8);
#pragma unroll
      for (int jj = j0; jj < j1; jj++) {
        const uint4 U = __ldg(wq + (base * 8 + jj) * 32 + lane);
        const float Af = sel_f16(dAv, jj), Ag = sel_f16(dBv, jj);
        const int group = sb * 8 + jj;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = ldb(n, group); const float4 xv = ldx(n, group);
          int c[4]; mma_k32_s8(c, U.x, U.z, U.y, U.w, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    }
  } else {
    const uint4* ql = (const uint4*)p0; const uint2* qh = (const uint2*)p1; const uint4* scp = (const uint4*)p2; const half* dp = (const half*)p3;
    for (int ch = warp; ch < nchunks; ch += NW) {
      const int sb = HALF_SB ? (ch >> 1) : ch;
      const int q4_0 = HALF_SB ? ((ch & 1) * 2) : 0, q4_1 = HALF_SB ? (q4_0 + 2) : 4;
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = __ldg(scp + base * 16 + g), sG8 = __ldg(scp + base * 16 + g + 8);
      const float dG = __half2float(dp[base * 16 + g]), dG8 = __half2float(dp[base * 16 + g + 8]);
#pragma unroll
      for (int q4 = q4_0; q4 < q4_1; q4++) {
        const uint4 W = __ldg(ql + (base * 4 + q4) * 32 + lane);
        const uint2 H = __ldg(qh + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int uu = 0; uu < 4; uu++) {
          const int st = q4 * 4 + uu;
          const uint32_t a0 = unpack6(uu, W.x, W.y, H.x), a1 = unpack6(uu, W.z, W.w, H.y);
          const float Rg = dG * (float)(int8_t)sel_byte(sG, st), Rg8 = dG8 * (float)(int8_t)sel_byte(sG8, st);
          const int group = sb * 8 + (st >> 1);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint32_t b = ldb1(n, group, st & 1); const float4 xv = ldx(n, group);
            int c[4]; mma_k16(c, a0, a1, b);
            acc[n][0] += xv.x * Rg * (float)c[0]; acc[n][1] += xv.z * Rg * (float)c[1];
            acc[n][2] += xv.x * Rg8 * (float)c[2]; acc[n][3] += xv.z * Rg8 * (float)c[3];
          }
        }
      }
    }
  }

#pragma unroll
  for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
    for (int n = 0; n < NTS; n++)
#pragma unroll
      for (int q = 0; q < 4; q++) red[warp][n * 4 + q][lane] = acc[pass * NTS + n][q];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
      const int q = idx >> 5, l = idx & 31;
      float v = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) v += red[w2][q][l];
      const int n = pass * NTS + (q >> 2), ei = q & 3, lg = l >> 2, lt = l & 3;
      const int row = tile * 16 + lg + (ei >> 1) * 8;
      const int col = n * 8 + lt * 2 + (ei & 1);
      if (col < cnt) sx.out[(size_t)lst[col] * sx.ooff + row] = v;
    }
    __syncthreads();
  }
}

static MSegX mkseg_moe_ink(const XExpInk& x, int Nexp, const int* eidx, float* out, int ooff, int K, int xdiv) {
  MSegX s{}; s.fmt = x.m.fmt; s.N = Nexp; s.ldo = Nexp; s.mode = 0; s.block0 = 0;
  s.p0 = x.m.p[0]; s.p1 = x.m.p[1]; s.p2 = x.m.p[2]; s.p3 = x.m.p[3]; s.out = out;
  s.eidx = eidx; for (int i = 0; i < 4; i++) s.es[i] = x.es[i];
  s.xoff = (xdiv > 1) ? 0L : (long)(K / 32) * 256;
  s.soff = (xdiv > 1) ? 0L : (long)(K / 32) * 8;
  s.ooff = ooff; s.xdiv = xdiv; s.escale = x.escale; return s;
}

static void gemv_moe_r1_ink(int routes, const int8_t* xB, const float2* xsc, int K, const MSegX& sx, cudaStream_t st) {
  MArgsX a{}; a.xB = xB; a.xsc = xsc; a.K = K; a.R = 1; a.nseg = 1; a.seg[0] = sx;
  if (K == I_FF_PAD) launch(gemv_mma_x_ink<1, 9, true>,  dim3(sx.N / 16, routes), 288, st, a);
  else               launch(gemv_mma_x_ink<1, 9, false>, dim3(sx.N / 16, routes), 288, st, a);
}

static void gemv_moe_g8_ink(int units, const int8_t* xB, const float2* xsc, int K, int rshift, const MSegX& sx, const int* gu, cudaStream_t st) {
  MArgsGInk a{xB, xsc, K, rshift, sx, gu, 16, 144, 272, 16};
  if (K == I_FF_PAD) launch(gemv_mma_g_ink<1, 9, 4, true>,  dim3(sx.N / 16, units), 288, st, a);
  else               launch(gemv_mma_g_ink<1, 9, 4, false>, dim3(sx.N / 16, units), 288, st, a);
}

static void gemv_moe_g16_ink(int units, const int8_t* xB, const float2* xsc, int K, int rshift, const MSegX& sx, const int* gu, cudaStream_t st) {
  MArgsGInk a{xB, xsc, K, rshift, sx, gu, 16, 144, 272, 16};
  if (K == I_FF_PAD) launch(gemv_mma_g_ink<2, 9, 3, true>,  dim3(sx.N / 16, units), 288, st, a);
  else               launch(gemv_mma_g_ink<2, 9, 3, false>, dim3(sx.N / 16, units), 288, st, a);
}

static void gemv_moe_p8_ink(int max_tiles, const int8_t* xB, const float2* xsc, int K, int rshift, const MSegX& sx, const int* tp, cudaStream_t st) {
  MArgsGInk a{xB, xsc, K, rshift, sx, tp, 16, 528, 1040, 8};
  if (K == I_FF_PAD) launch(gemv_mma_g_ink<1, 9, 4, true>,  dim3(sx.N / 16, max_tiles), 288, st, a);
  else               launch(gemv_mma_g_ink<1, 9, 4, false>, dim3(sx.N / 16, max_tiles), 288, st, a);
}

static void gemv_moe_p16_ink(int max_tiles, const int8_t* xB, const float2* xsc, int K, int rshift, const MSegX& sx, const int* tp, cudaStream_t st) {
  MArgsGInk a{xB, xsc, K, rshift, sx, tp, 16, 528, 1040, 16};
  if (K == I_FF_PAD) launch(gemv_mma_g_ink<2, 9, 3, true>,  dim3(sx.N / 16, max_tiles), 288, st, a);
  else               launch(gemv_mma_g_ink<2, 9, 3, false>, dim3(sx.N / 16, max_tiles), 288, st, a);
}

static void gemv_moe_p32_ink(int max_tiles, const int8_t* xB, const float2* xsc, int K, int rshift, const MSegX& sx, const int* tp, cudaStream_t st) {
  MArgsGInk a{xB, xsc, K, rshift, sx, tp, 16, 528, 1040, 32};
  if (K == I_FF_PAD) launch(gemv_mma_g_ink<4, 9, 2, true>,  dim3(sx.N / 16, max_tiles), 288, st, a);
  else               launch(gemv_mma_g_ink<4, 9, 2, false>, dim3(sx.N / 16, max_tiles), 288, st, a);
}

// ------------------------------------------------------------------ workspace & forward pass
static bool g_taps_ink = false;
static const float* g_img_emb_ink = nullptr;
static const int*   g_img_map_ink = nullptr;

struct BInk {
  float *x, *prelude_x, *ffn_in, *blk_norm, *mix_buf, *ctrl_buf, *ctrl_cat, *ctrl_gate;
  float *hn_q, *hn_k, *hn_v;
  float *q_raw, *k_raw, *v_raw, *r_raw, *gate, *sinks, *dyn_k, *dyn_v;
  float *q, *rq, *part, *ml, *wo_out;
  float *lg, *wt, *gu_out, *yR;
  float *conv_raw, *logits, *taps;
  int *eid, *gu;
  int8_t *xB, *xB1, *xB2, *aB, *fB;
  float2 *xsc, *xsc1, *xsc2, *asc, *fsc;
  Best* pb; int *out, *hist; Ctl* ctl; SParams* sp; RopeAux* ra;
};

static void run_loop_ctrl_ink(const BInk& b, int slot_b2_prev, const float* cur_in, size_t in_stride,
                              const LoopCtrlPtrs& lcp, int ctrl_base, int nctrl, float* out, int R, float eps, cudaStream_t st) {
  launch(ink_ctrl_prep,  dim3(R, nctrl),          256, st, (const float*)b.blk_norm, slot_b2_prev, cur_in, in_stride, lcp.msg_query, ctrl_base, b.ctrl_cat, R, eps);
  launch(ink_ctrl_down<1>,  dim3(I_CTRL, nctrl, R),  128, st, (const float*)b.ctrl_cat, lcp, ctrl_base, b.ctrl_gate, R);
  launch(ink_ctrl_apply<1>, dim3(I_H / 32, nctrl, R), 32, st, cur_in, in_stride, (const float*)b.ctrl_cat, (const float*)b.ctrl_gate, lcp, ctrl_base, out, R);
}

static void enqueue_ink(const MInk& m, const BInk& b, int R, int mode, bool commit, cudaStream_t st,
                        bool skip_head = false, bool bat = false, const LCtl* lc = nullptr, int nlanes = 0) {
  (void)bat; (void)nlanes;
  g_kid = 0;
  launch(ink_embed_norm, R, 256, st, (const uint8_t*)m.emb, (const float*)m.tok_norm,
         (const Ctl*)b.ctl, b.x, m.eps, g_img_emb_ink, g_img_map_ink);

  int slots[4] = {0, 0, 0, 0}, nb = 0;
  int slot_b2_prev = SLOT_B2_EVEN;

  for (int v = 0; v < I_VL; v++) {
    const InkVisit iv = ink_visit_map(v);
    const PLInk& P = m.PL[iv.ip];
    const SlotInk& S = m.L[iv.il];
    const bool is_swa = P.is_swa;
    const bool has_ctrl = (iv.pass > 0);

    // Cross-pass state handoff at start of loop passes 1 and 2 (fused norm of end-of-loop x + reload of prelude_x -> x, zero D2D memcpy!)
    if (v == I_PRE + I_LOOP || v == I_PRE + 2 * I_LOOP) {
      slot_b2_prev = (iv.pass == 1) ? SLOT_B2_EVEN : SLOT_B2_ODD;
      g_kid = 1;
      launch(ink_rms_noweight, R, 256, st, (const float*)b.x, b.blk_norm + (size_t)SLOT_BANK_OUT * MAXR * I_H, m.eps,
             (const float*)b.prelude_x, b.x);
      nb = 1; slots[0] = SLOT_B0;
    }

    // DFlash2 target taps (visits 5, 23, 41 at layer entry)
    if (g_taps_ink) {
      if (v == 5)  { g_kid = 9; launch(ink_copy_tap, R, 256, st, (const float*)b.x, b.taps, 0); }
      if (v == 23) { g_kid = 9; launch(ink_copy_tap, R, 256, st, (const float*)b.x, b.taps, 1); }
      if (v == 41) { g_kid = 9; launch(ink_copy_tap, R, 256, st, (const float*)b.x, b.taps, 2); }
    }

    // b.x is read-only throughout attention; use it directly as inpSA (eliminates 48 cudaMemcpyAsync nodes per token!)
    const float* mix_out = b.x;
    size_t mix_stride = 0;
    if (P.attn_res_query) {
      const int nq = is_swa ? 1 : 3;
      g_kid = 1;
      launch(ink_mix, dim3(R, nq), 256, st, (const float*)b.blk_norm, slots[0], slots[1], slots[2], slots[3], nb,
             (const float*)b.x, (const float*)P.attn_res_query, b.mix_buf, R, m.eps);
      mix_out = b.mix_buf;
      mix_stride = is_swa ? 0 : (size_t)R * I_H;
    }

    if (has_ctrl) {
      g_kid = 1;
      run_loop_ctrl_ink(b, slot_b2_prev, mix_out, mix_stride, P.lc, 0, 3, b.ctrl_buf, R, m.eps, st);
    }

    const bool qkv_q80 = (P.wq.fmt == F_Q80 && P.wgate.fmt == F_Q80 && P.wrel.fmt == F_Q80 && P.wk.fmt == F_Q80 && P.wv.fmt == F_Q80);
    if (is_swa && !has_ctrl) {
      g_kid = 1;
      launch(ink_rms_quant, R, 288, st, mix_out, (const float*)P.attn_norm, b.xB, b.xsc, b.hn_q, m.eps);
      if (qkv_q80) {
        launch_q80_ink<9, 1>(R, I_H, {
          mkseg_q80_ink(P.wq,    b.xB, b.xsc, b.q_raw, I_QD,  0),
          mkseg_q80_ink(P.wgate, b.xB, b.xsc, b.gate,  I_QD,  0),
          mkseg_q80_ink(P.wrel,  b.xB, b.xsc, b.r_raw, I_RQD, 0),
          mkseg_q80_ink(P.wk,    b.xB, b.xsc, b.k_raw, I_KVD, 0),
          mkseg_q80_ink(P.wv,    b.xB, b.xsc, b.v_raw, I_KVD, 0),
        }, st);
      } else {
        gemv(R, b.xB, b.xsc, I_H, {mkseg(P.wq, b.q_raw, I_QD, 0), mkseg(P.wgate, b.gate, I_QD, 0), mkseg(P.wrel, b.r_raw, I_RQD, 0)}, st);
        gemv(R, b.xB, b.xsc, I_H, {mkseg(P.wk, b.k_raw, I_KVD, 0), mkseg(P.wv, b.v_raw, I_KVD, 0)}, st);
      }
      g_kid = 2;
      launch(ink_aux_proj<1>, dim3(I_NH, R), 128, st, (const float*)P.sink_proj, (const float*)nullptr, (const float*)nullptr,
             (const float*)b.hn_q, (const float*)nullptr, (const float*)nullptr, b.sinks, (float*)nullptr, (float*)nullptr, R);
    } else {
      const float* in0 = has_ctrl ? b.ctrl_buf : mix_out;
      const float* in1 = has_ctrl ? (b.ctrl_buf + (size_t)R * I_H) : (mix_out + mix_stride);
      const float* in2 = has_ctrl ? (b.ctrl_buf + (size_t)2 * R * I_H) : (mix_out + 2 * mix_stride);
      const float* nq = is_swa ? P.attn_norm : P.q_inp_norm;
      const float* nk = is_swa ? P.attn_norm : P.k_inp_norm;
      const float* nv = is_swa ? P.attn_norm : P.v_inp_norm;
      g_kid = 1;
      launch(ink_rms_quant3, dim3(R, 3), 288, st, in0, in1, in2, nq, nk, nv,
             b.xB,  b.xsc,  b.hn_q,
             b.xB1, b.xsc1, is_swa ? (float*)nullptr : b.hn_k,
             b.xB2, b.xsc2, is_swa ? (float*)nullptr : b.hn_v, m.eps);
      if (qkv_q80) {
        launch_q80_ink<9, 1>(R, I_H, {
          mkseg_q80_ink(P.wq,    b.xB,  b.xsc,  b.q_raw, I_QD,  0),
          mkseg_q80_ink(P.wgate, b.xB,  b.xsc,  b.gate,  I_QD,  0),
          mkseg_q80_ink(P.wrel,  b.xB,  b.xsc,  b.r_raw, I_RQD, 0),
          mkseg_q80_ink(P.wk,    b.xB1, b.xsc1, b.k_raw, I_KVD, 0),
          mkseg_q80_ink(P.wv,    b.xB2, b.xsc2, b.v_raw, I_KVD, 0),
        }, st);
      } else {
        gemv(R, b.xB,  b.xsc,  I_H, {mkseg(P.wq, b.q_raw, I_QD, 0), mkseg(P.wgate, b.gate, I_QD, 0), mkseg(P.wrel, b.r_raw, I_RQD, 0)}, st);
        gemv(R, b.xB1, b.xsc1, I_H, {mkseg(P.wk, b.k_raw, I_KVD, 0)}, st);
        gemv(R, b.xB2, b.xsc2, I_H, {mkseg(P.wv, b.v_raw, I_KVD, 0)}, st);
      }
      g_kid = 2;
      const int aux_rows = is_swa ? I_NH : (I_NH + 2 * I_NKV * I_CONV_K);
      launch(ink_aux_proj<1>, dim3(aux_rows, R), 128, st, (const float*)P.sink_proj, (const float*)P.k_conv_proj, (const float*)P.v_conv_proj,
             (const float*)b.hn_q, (const float*)b.hn_k, (const float*)b.hn_v, b.sinks, b.dyn_k, b.dyn_v, R);
    }

    // ---- ShortConv on K & V + Q/K/V/R prep + Attention + Combine/Gate
    const float* dk = is_swa ? nullptr : (const float*)b.dyn_k;
    const float* dv = is_swa ? nullptr : (const float*)b.dyn_v;
    if (lc) {
      g_kid = 3;
      launch(ink_conv_kv<LCtl>, 8, 256, st, b.k_raw, b.v_raw, (const float*)P.k_conv, (const float*)P.v_conv, dk, dv, m.convh, b.conv_raw, iv.il, false, lc);
      if (m.kvq8) {
        if (is_swa) {
          launch(ink_qkvr_prep<true, true, LCtl>, dim3(R, I_NH + 2 * I_NKV), 128, st, b.q_raw, b.k_raw, b.v_raw, b.r_raw, P.q_clip, P.rel_clip, b.q, b.rq, S.Kc, S.Vc, S.Ksc, S.Vsc, lc, m.ka(), m.qk_clip, m.rel_clip, m.eps, m.tau_floor, m.tau_alpha);
          g_kid = 4; launch(ink_attn_split<true, true, LCtl>, dim3(I_SPL, I_NKV, R), 256, st, b.q, b.rq, P.rel_bias, S.Kc, S.Vc, S.Ksc, S.Vsc, b.part, b.ml, lc, m.ka());
        } else {
          launch(ink_qkvr_prep<true, false, LCtl>, dim3(R, I_NH + 2 * I_NKV), 128, st, b.q_raw, b.k_raw, b.v_raw, b.r_raw, P.q_clip, P.rel_clip, b.q, b.rq, S.Kc, S.Vc, S.Ksc, S.Vsc, lc, m.ka(), m.qk_clip, m.rel_clip, m.eps, m.tau_floor, m.tau_alpha);
          g_kid = 4; launch(ink_attn_split<true, false, LCtl>, dim3(I_SPL, I_NKV, R), 256, st, b.q, b.rq, P.rel_bias, S.Kc, S.Vc, S.Ksc, S.Vsc, b.part, b.ml, lc, m.ka());
        }
      } else {
        if (is_swa) {
          launch(ink_qkvr_prep<false, true, LCtl>, dim3(R, I_NH + 2 * I_NKV), 128, st, b.q_raw, b.k_raw, b.v_raw, b.r_raw, P.q_clip, P.rel_clip, b.q, b.rq, S.Kc, S.Vc, S.Ksc, S.Vsc, lc, m.ka(), m.qk_clip, m.rel_clip, m.eps, m.tau_floor, m.tau_alpha);
          g_kid = 4; launch(ink_attn_split<false, true, LCtl>, dim3(I_SPL, I_NKV, R), 256, st, b.q, b.rq, P.rel_bias, S.Kc, S.Vc, S.Ksc, S.Vsc, b.part, b.ml, lc, m.ka());
        } else {
          launch(ink_qkvr_prep<false, false, LCtl>, dim3(R, I_NH + 2 * I_NKV), 128, st, b.q_raw, b.k_raw, b.v_raw, b.r_raw, P.q_clip, P.rel_clip, b.q, b.rq, S.Kc, S.Vc, S.Ksc, S.Vsc, lc, m.ka(), m.qk_clip, m.rel_clip, m.eps, m.tau_floor, m.tau_alpha);
          g_kid = 4; launch(ink_attn_split<false, false, LCtl>, dim3(I_SPL, I_NKV, R), 256, st, b.q, b.rq, P.rel_bias, S.Kc, S.Vc, S.Ksc, S.Vsc, b.part, b.ml, lc, m.ka());
        }
      }
      g_kid = 5;
      launch(ink_attn_combine_gate<LCtl>, dim3(I_NH, R), 128, st, b.part, b.ml, b.sinks, b.gate, b.aB, b.asc, lc);
    } else {
      g_kid = 3;
      launch(ink_conv_kv<Ctl>, 8, 256, st, b.k_raw, b.v_raw, (const float*)P.k_conv, (const float*)P.v_conv, dk, dv, m.convh, b.conv_raw, iv.il, commit, (const Ctl*)b.ctl);
      if (m.kvq8) {
        if (is_swa) {
          launch(ink_qkvr_prep<true, true, Ctl>, dim3(R, I_NH + 2 * I_NKV), 128, st, b.q_raw, b.k_raw, b.v_raw, b.r_raw, P.q_clip, P.rel_clip, b.q, b.rq, S.Kc, S.Vc, S.Ksc, S.Vsc, (const Ctl*)b.ctl, m.ka(), m.qk_clip, m.rel_clip, m.eps, m.tau_floor, m.tau_alpha);
          g_kid = 4; launch(ink_attn_split<true, true, Ctl>, dim3(I_SPL, I_NKV, R), 256, st, b.q, b.rq, P.rel_bias, S.Kc, S.Vc, S.Ksc, S.Vsc, b.part, b.ml, (const Ctl*)b.ctl, m.ka());
        } else {
          launch(ink_qkvr_prep<true, false, Ctl>, dim3(R, I_NH + 2 * I_NKV), 128, st, b.q_raw, b.k_raw, b.v_raw, b.r_raw, P.q_clip, P.rel_clip, b.q, b.rq, S.Kc, S.Vc, S.Ksc, S.Vsc, (const Ctl*)b.ctl, m.ka(), m.qk_clip, m.rel_clip, m.eps, m.tau_floor, m.tau_alpha);
          g_kid = 4; launch(ink_attn_split<true, false, Ctl>, dim3(I_SPL, I_NKV, R), 256, st, b.q, b.rq, P.rel_bias, S.Kc, S.Vc, S.Ksc, S.Vsc, b.part, b.ml, (const Ctl*)b.ctl, m.ka());
        }
      } else {
        if (is_swa) {
          launch(ink_qkvr_prep<false, true, Ctl>, dim3(R, I_NH + 2 * I_NKV), 128, st, b.q_raw, b.k_raw, b.v_raw, b.r_raw, P.q_clip, P.rel_clip, b.q, b.rq, S.Kc, S.Vc, S.Ksc, S.Vsc, (const Ctl*)b.ctl, m.ka(), m.qk_clip, m.rel_clip, m.eps, m.tau_floor, m.tau_alpha);
          g_kid = 4; launch(ink_attn_split<false, true, Ctl>, dim3(I_SPL, I_NKV, R), 256, st, b.q, b.rq, P.rel_bias, S.Kc, S.Vc, S.Ksc, S.Vsc, b.part, b.ml, (const Ctl*)b.ctl, m.ka());
        } else {
          launch(ink_qkvr_prep<false, false, Ctl>, dim3(R, I_NH + 2 * I_NKV), 128, st, b.q_raw, b.k_raw, b.v_raw, b.r_raw, P.q_clip, P.rel_clip, b.q, b.rq, S.Kc, S.Vc, S.Ksc, S.Vsc, (const Ctl*)b.ctl, m.ka(), m.qk_clip, m.rel_clip, m.eps, m.tau_floor, m.tau_alpha);
          g_kid = 4; launch(ink_attn_split<false, false, Ctl>, dim3(I_SPL, I_NKV, R), 256, st, b.q, b.rq, P.rel_bias, S.Kc, S.Vc, S.Ksc, S.Vsc, b.part, b.ml, (const Ctl*)b.ctl, m.ka());
        }
      }
      g_kid = 5;
      launch(ink_attn_combine_gate<Ctl>, dim3(I_NH, R), 128, st, b.part, b.ml, b.sinks, b.gate, b.aB, b.asc, (const Ctl*)b.ctl);
    }

    // ---- Output projection (NW=6 zero-tail for K=3072 -> nsb=12) + attn_post_conv + block residual push
    if (P.wo.fmt == F_Q80) launch_q80_ink<6, 1>(R, I_QD, {mkseg_q80_ink(P.wo, b.aB, b.asc, b.wo_out, I_H, 0)}, st);
    else                  gemv(R, b.aB, b.asc, I_QD, {mkseg(P.wo, b.wo_out, I_H, 0)}, st);

    const bool new_blk = (iv.ip % I_SUB == 0);
    if (new_blk) {
      int ps = SLOT_B0;
      if (iv.ip == 0)       { ps = SLOT_B0; slots[0] = ps; nb = 1; }
      else if (iv.ip == 6)  { ps = SLOT_B1; slots[1] = ps; nb = 2; }
      else if (iv.ip == 12) { ps = (iv.pass & 1) ? SLOT_B2_ODD : SLOT_B2_EVEN; slots[2] = ps; nb = 3; }
      else if (iv.ip == 18) { ps = SLOT_B3; slots[3] = ps; nb = 4; }
      g_kid = 1;
      launch(ink_rms_noweight, R, 256, st, (const float*)b.x, b.blk_norm + (size_t)ps * MAXR * I_H, m.eps, (const float*)nullptr, (float*)nullptr);
    }

    g_kid = 3;
    const float* attn_res = new_blk ? nullptr : (const float*)b.x;
    if (lc) launch(ink_conv_vec<I_CA_OFF, LCtl>, 9, 256, st, (const float*)b.wo_out, attn_res, b.ffn_in, (const float*)P.attn_post_conv, m.convh, b.conv_raw, iv.il, false, lc);
    else    launch(ink_conv_vec<I_CA_OFF, Ctl>,  9, 256, st, (const float*)b.wo_out, attn_res, b.ffn_in, (const float*)P.attn_post_conv, m.convh, b.conv_raw, iv.il, commit, (const Ctl*)b.ctl);

    // ---- MoE FFN
    g_kid = 1;
    launch(ink_mix, dim3(R, 1), 256, st, (const float*)b.blk_norm, slots[0], slots[1], slots[2], slots[3], nb,
           (const float*)b.ffn_in, (const float*)P.ffn_res_query, b.mix_buf, R, m.eps);
    const float* ffn_in_post = b.mix_buf;
    if (has_ctrl) {
      run_loop_ctrl_ink(b, slot_b2_prev, (const float*)b.mix_buf, 0, P.lc, 3, 1, b.ctrl_buf, R, m.eps, st);
      ffn_in_post = b.ctrl_buf;
    }
    launch(ink_rms_quant, R, 288, st, ffn_in_post, (const float*)P.ffn_norm, b.xB, b.xsc, b.hn_q, m.eps);
    g_kid = 2;
    launch(ink_dense_f32_4w<1>, dim3(I_NE, R), 128, st, (const float*)P.router, (const float*)b.hn_q, b.lg, I_NE, R);

    const int routes = R * I_TOPK;
    if (R == 1) {
      launch(ink_moe_route, 1, 32, st, (const float*)b.lg, (const float*)P.exp_bias, b.eid, b.wt, m.w_scale);
      gemv_moe_r1_ink(routes, b.xB, b.xsc, I_H, mkseg_moe_ink(P.gu_exps, I_GU, b.eid, b.gu_out, I_GU, I_H, I_TOPK), st);
      g_kid = 6;
      launch(ink_situ_quant<true>, dim3(routes, I_FF_PAD / 128), 128, st, (const float*)b.gu_out, b.fB, b.fsc, m.situ_beta, m.situ_lb);
      gemv_moe_r1_ink(routes, b.fB, b.fsc, I_FF_PAD, mkseg_moe_ink(P.down_exps, I_H, b.eid, b.yR, I_H, I_FF_PAD, 1), st);
    } else if (R <= 8 && !getenv("GGUFLASH_MOE_NOGROUP")) {
      g_kid = 2;
      launch(ink_moe_route_group, 1, 512, st, (const float*)b.lg, (const float*)P.exp_bias, b.eid, b.wt, b.gu, R, m.w_scale);
      const int max_units = std::min(routes, I_NE);
      gemv_moe_g8_ink(max_units, b.xB, b.xsc, I_H, 3, mkseg_moe_ink(P.gu_exps, I_GU, nullptr, b.gu_out, I_GU, I_H, I_TOPK), b.gu, st);
      g_kid = 6;
      launch(ink_situ_quant<false>, dim3(routes, I_FF_PAD / 128), 128, st, (const float*)b.gu_out, b.fB, b.fsc, m.situ_beta, m.situ_lb);
      gemv_moe_g8_ink(max_units, b.fB, b.fsc, I_FF_PAD, 0, mkseg_moe_ink(P.down_exps, I_H, nullptr, b.yR, I_H, I_FF_PAD, 1), b.gu, st);
    } else if (!getenv("GGUFLASH_MOE_P16")) {
      launch(ink_moe_route, R, 32, st, (const float*)b.lg, (const float*)P.exp_bias, b.eid, b.wt, m.w_scale);
      g_kid = 2;
      launch(moe_sched_ink<3>, 1, 256, st, (const int*)b.eid, routes, b.gu);
      const int max_tiles = I_NE + (routes + 7) / 8;
      gemv_moe_p8_ink(max_tiles, b.xB, b.xsc, I_H, 3, mkseg_moe_ink(P.gu_exps, I_GU, nullptr, b.gu_out, I_GU, I_H, I_TOPK), b.gu, st);
      g_kid = 6;
      launch(ink_situ_quant<false>, dim3(routes, I_FF_PAD / 128), 128, st, (const float*)b.gu_out, b.fB, b.fsc, m.situ_beta, m.situ_lb);
      gemv_moe_p8_ink(max_tiles, b.fB, b.fsc, I_FF_PAD, 0, mkseg_moe_ink(P.down_exps, I_H, nullptr, b.yR, I_H, I_FF_PAD, 1), b.gu, st);
    } else {
      launch(ink_moe_route, R, 32, st, (const float*)b.lg, (const float*)P.exp_bias, b.eid, b.wt, m.w_scale);
      g_kid = 2;
      launch(moe_sched_ink<4>, 1, 256, st, (const int*)b.eid, routes, b.gu);
      const int max_tiles = I_NE + (routes + 15) / 16;
      gemv_moe_p16_ink(max_tiles, b.xB, b.xsc, I_H, 3, mkseg_moe_ink(P.gu_exps, I_GU, nullptr, b.gu_out, I_GU, I_H, I_TOPK), b.gu, st);
      g_kid = 6;
      launch(ink_situ_quant<false>, dim3(routes, I_FF_PAD / 128), 128, st, (const float*)b.gu_out, b.fB, b.fsc, m.situ_beta, m.situ_lb);
      gemv_moe_p16_ink(max_tiles, b.fB, b.fsc, I_FF_PAD, 0, mkseg_moe_ink(P.down_exps, I_H, nullptr, b.yR, I_H, I_FF_PAD, 1), b.gu, st);
    }

    g_kid = 3;
    float* pre_out = (v == I_PRE - 1) ? b.prelude_x : nullptr;
    if (lc) launch(ink_moe_combine_conv<I_CF_OFF, LCtl>, 9, 256, st, (const float*)b.yR, (const float*)b.wt, (const float*)b.ffn_in, b.x, pre_out, (const float*)P.ffn_post_conv, m.convh, b.conv_raw, iv.il, false, lc);
    else    launch(ink_moe_combine_conv<I_CF_OFF, Ctl>,  9, 256, st, (const float*)b.yR, (const float*)b.wt, (const float*)b.ffn_in, b.x, pre_out, (const float*)P.ffn_post_conv, m.convh, b.conv_raw, iv.il, commit, (const Ctl*)b.ctl);
  }

  // ---- Final output mix + output_norm (+ tap 3 at visit 48)
  g_kid = 1;
  launch(ink_mix, dim3(R, 1), 256, st, (const float*)b.blk_norm, slots[0], slots[1], slots[2], slots[3], nb,
         (const float*)b.x, (const float*)m.out_res_query, b.mix_buf, R, m.eps);
  launch(ink_rms_quant, R, 288, st, (const float*)b.mix_buf, (const float*)m.onorm, b.xB, b.xsc, g_taps_ink ? b.hn_q : (float*)nullptr, m.eps);
  if (g_taps_ink) { g_kid = 9; launch(ink_copy_tap, R, 256, st, (const float*)b.hn_q, b.taps, 3); }
  if (skip_head) return;

  if (m.head.fmt == F_Q80) launch_q80_ink<9, 2>(R, I_H, {mkseg_q80_ink(m.head, b.xB, b.xsc, b.logits, m.V, 0)}, st);
  else                     gemv(R, b.xB, b.xsc, I_H, {mkseg(m.head, b.logits, m.V, 0)}, st);
  g_kid = 7;
  launch(ink_softcap_mask_logits, dim3((m.V + 255) / 256, R), 256, st, b.logits, m.Vlim, m.V, m.softcap);

  if (b.sp && lc) { g_kid = 8; launch(sample_rows<LCtl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, (LCtl*)lc, b.out, b.hist, 0, 0); return; }
  if (b.sp)       { g_kid = 8; launch(sample_rows<Ctl>,  R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.ctl, b.out, b.hist, mode, 0); return; }
  g_kid = 7; launch(argmax1, dim3(R, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB);
  g_kid = 8; launch(argmax2, R, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, mode);
}

// ------------------------------------------------------------------ engine struct EInk
struct EInk {
  RopeAux hra{0, 0, nullptr}; int* ovr_dev = nullptr; int cur_delta = 0; bool force_big = false;
  void set_ra(int delta, bool use_ovr) {
    hra.delta = delta; hra.use_ovr = use_ovr; hra.ovr = ovr_dev;
    CK(cudaMemcpyAsync(b.ra, &hra, sizeof(RopeAux), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st)); cur_delta = delta;
  }
  MInk m; BInk b{}; cudaStream_t st; Ctl* ctl_ring[64]; int ci = 0; Ctl* ch; int seq = 0; int prefill_start = 0;
  std::map<std::pair<int, int>, cudaGraphExec_t> graphs;
  cudaGraphExec_t fold_graph = nullptr;

  void init(const MInk& mm) {
    m = mm;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    if (m.npages) { pool.init(m.npages, m.nseq, m.maxp); m.pt = pool.d_pt; }
    CK(cudaMalloc(&b.ra, sizeof(RopeAux))); CK(cudaMalloc(&ovr_dev, 3 * 4096 * sizeof(int))); set_ra(0, 0);

    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    F(&b.x,         (size_t)MAXR * I_H);
    F(&b.prelude_x, (size_t)MAXR * I_H);
    F(&b.ffn_in,    (size_t)MAXR * I_H);
    F(&b.blk_norm,  (size_t)I_NSLOTS * MAXR * I_H);
    F(&b.mix_buf,   (size_t)3 * MAXR * I_H);
    F(&b.ctrl_buf,  (size_t)3 * MAXR * I_H);
    F(&b.ctrl_cat,  (size_t)3 * MAXR * 3 * I_H);
    F(&b.ctrl_gate, (size_t)3 * MAXR * I_CTRL);
    F(&b.hn_q,      (size_t)MAXR * I_H);
    F(&b.hn_k,      (size_t)MAXR * I_H);
    F(&b.hn_v,      (size_t)MAXR * I_H);
    F(&b.q_raw,     (size_t)MAXR * I_QD);
    F(&b.k_raw,     (size_t)MAXR * I_KVD);
    F(&b.v_raw,     (size_t)MAXR * I_KVD);
    F(&b.r_raw,     (size_t)MAXR * I_RQD);
    F(&b.gate,      (size_t)MAXR * I_QD);
    F(&b.sinks,     (size_t)MAXR * I_NH);
    F(&b.dyn_k,     (size_t)MAXR * I_NKV * I_CONV_K);
    F(&b.dyn_v,     (size_t)MAXR * I_NKV * I_CONV_K);
    F(&b.q,         (size_t)MAXR * I_QD);
    F(&b.rq,        (size_t)MAXR * I_RQD);
    // Use max(I_NH=24, D_NH=32) = 32 so DFlash2 draft attention safely shares b.part & b.ml
    F(&b.part,      (size_t)MAXR * 32 * I_SPL * I_HD);
    F(&b.ml,        (size_t)MAXR * 32 * I_SPL * 2);
    F(&b.wo_out,    (size_t)MAXR * I_H);
    F(&b.lg,        (size_t)MAXR * I_NE);
    F(&b.wt,        (size_t)MAXR * I_TOPK);
    F(&b.gu_out,    (size_t)MAXR * I_TOPK * I_GU);
    F(&b.yR,        (size_t)MAXR * I_TOPK * I_H);
    F(&b.conv_raw,  (size_t)I_VL * MAXR * I_CONV_CH);
    F(&b.logits,    (size_t)MAXR * m.V);
    F(&b.taps,      (size_t)MAXR * TAPW);

    CK(cudaMalloc(&b.eid, (size_t)MAXR * I_TOPK * 4)); CK(cudaMemset(b.eid, 0, (size_t)MAXR * I_TOPK * 4));
    CK(cudaMalloc(&b.gu,  32768 * 4));                  CK(cudaMemset(b.gu, 0, 32768 * 4));

    // Activation B-fragments: xB/xB1/xB2/aB cover up to K=4096 across MAXR rows; fB covers MAXR*I_TOPK routes at K=1280
    const size_t XB = (size_t)(MAXR / 8) * (4096 / 32) * 256;
    const size_t XS = (size_t)(MAXR / 8) * (4096 / 32) * 8 * sizeof(float2);
    for (int8_t** p : {&b.xB, &b.xB1, &b.xB2, &b.aB}) { CK(cudaMalloc(p, XB)); CK(cudaMemset(*p, 0, XB)); }
    for (float2** p : {&b.xsc, &b.xsc1, &b.xsc2, &b.asc}) { CK(cudaMalloc(p, XS)); CK(cudaMemset(*p, 0, XS)); }

    // fB/fsc: holds both R==1 single-tile-per-route (8 tiles) and packed route rows (MAXR*I_TOPK = 512 rows -> 64 tiles)
    const size_t FB = (size_t)(MAXR * I_TOPK / 8) * (I_FF_PAD / 32) * 256;
    const size_t FS = (size_t)(MAXR * I_TOPK / 8) * (I_FF_PAD / 32) * 8 * sizeof(float2);
    CK(cudaMalloc(&b.fB, FB)); CK(cudaMemset(b.fB, 0, FB));
    CK(cudaMalloc(&b.fsc, FS)); CK(cudaMemset(b.fsc, 0, FS));

    CK(cudaMalloc(&b.pb, MAXR * NB * sizeof(Best)));
    CK(cudaMalloc(&b.out, MAXR * 4));
    CK(cudaMalloc(&b.hist, (size_t)4 << 20));
    CK(cudaMalloc(&b.ctl, sizeof(Ctl))); CK(cudaMemset(b.ctl, 0, sizeof(Ctl)));
    b.sp = nullptr;
    for (int i = 0; i < 64; i++) CK(cudaMallocHost(&ctl_ring[i], sizeof(Ctl)));
    ch = ctl_ring[0];
    CK(cudaDeviceSynchronize());
  }

  void enable_sampling(float temp, int top_k, float top_p, unsigned long long seed) {
    SParams h; h.temp = temp; h.top_p = top_p; h.top_k = top_k; h.pad = 0; h.seed = seed;
    SParams* d; CK(cudaMalloc(&d, sizeof(SParams))); CK(cudaMemcpy(d, &h, sizeof(SParams), cudaMemcpyHostToDevice)); b.sp = d;
  }

  cudaGraphExec_t graph(int R, int mode) {
    auto key = std::make_pair(R, mode);
    auto it = graphs.find(key);
    if (it != graphs.end()) return it->second;
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    enqueue_ink(m, b, R, mode & 7, !(mode & 8), st, (mode & 16) != 0, (mode & 32) != 0);
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&ex, gr, 0));
    CK(cudaGraphUpload(ex, st));
    CK(cudaGraphDestroy(gr));
    graphs[key] = ex;
    return ex;
  }

  Ctl* next() { ch = ctl_ring[ci++ & 63]; memset(ch, 0, sizeof(Ctl)); return ch; }
  void ctl_consecutive(int pos0, const int* toks, int n) {
    next(); ch->batched = 0; ch->pos0 = pos0; ch->seq0 = seq; ch->nrows = n;
    for (int i = 0; i < n; i++) ch->tok[i] = toks[i];
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void ctl_plain(int tok, int pos) {
    next(); ch->batched = 1; ch->nrows = 1; ch->tok[0] = tok; ch->pos[0] = pos;
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void ctl_batched(const int* toks, const int* pos, int n) {
    next(); ch->batched = 1; ch->nrows = n;
    for (int i = 0; i < n; i++) { ch->tok[i] = toks[i]; ch->pos[i] = pos[i]; }
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void run_rows(int pos0, const int* toks, int n, int* out, int mode = 0) {
    const int R = bucket(n); ctl_consecutive(pos0, toks, n);
    CK(cudaGraphLaunch(graph(R, mode), st));
    CK(cudaMemcpyAsync(out, b.out, R * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
  }

  std::function<int(const std::vector<int>&, std::function<void(int, int)>)> big_prefill;
  PagePool pool; int kv_extra = 64;
  void kv_begin(int slot, int ntok) { if (m.pt) { pool.release(st, slot); pool.ensure(st, slot, ntok); } }

  int prefill(const std::vector<int>& prompt, std::function<void(int, int)> on_chunk = nullptr) {
    if (m.pt) { if (prefill_start == 0) pool.release(st, seq); pool.ensure(st, seq, (int)prompt.size() + kv_extra); }
    if (big_prefill && (force_big || (int)prompt.size() - prefill_start >= 128)) return big_prefill(prompt, on_chunk);
    return prefill_small(prompt, on_chunk, prefill_start);
  }
  int dbg_taps_small = 0;
  int prefill_small(const std::vector<int>& prompt, std::function<void(int, int)> on_chunk, int start) {
    int pos = start, last = -1; const int n = (int)prompt.size();
    while (pos < n) {
      const int c = std::min(PREFILL_CHUNK, n - pos); int out[MAXR]; const bool lastc = pos + c >= n;
      run_rows(pos, &prompt[pos], c, out, lastc ? 0 : 16);
      if (on_chunk) on_chunk(pos, c);
      if (lastc) last = out[c - 1];
      if (lastc && getenv("GGUFLASH_DBG_TAPS") && start == 0) dbg_taps_small = c;
      pos += c;
    }
    return last;
  }

  void fold(int n) {
    CK(cudaMemcpyAsync(&b.ctl->fold_n, &n, 4, cudaMemcpyHostToDevice, st));
    if (!fold_graph) {
      cudaGraph_t gr;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      launch(ink_fold_conv, dim3(I_CONV_CH / 256, I_VL), 256, st, m.convh, (const float*)b.conv_raw, (const Ctl*)b.ctl);
      CK(cudaStreamEndCapture(st, &gr));
      CK(cudaGraphInstantiate(&fold_graph, gr, 0));
      CK(cudaGraphDestroy(gr));
    }
    CK(cudaGraphLaunch(fold_graph, st));
  }

  void reset_state() {
    set_ra(0, 0);
    CK(cudaMemsetAsync(m.convh + (size_t)seq * I_VL * I_CONV_H * I_CONV_CH, 0,
                       (size_t)I_VL * I_CONV_H * I_CONV_CH * 4, st));
    CK(cudaStreamSynchronize(st));
  }

  // Per-slot short-conv history snapshot hooks for ServeHybrid & LanesServe
  size_t extra_snap_bytes(int /*L*/) const {
    return (size_t)I_VL * I_CONV_H * I_CONV_CH * sizeof(float);
  }
  void extra_copy_state(char*& p, int /*L*/, bool to_snap, int slot) {
    const size_t cb = (size_t)I_VL * I_CONV_H * I_CONV_CH * sizeof(float);
    float* chp = m.convh + (size_t)slot * I_VL * I_CONV_H * I_CONV_CH;
    if (to_snap) CK(cudaMemcpyAsync(p, chp, cb, cudaMemcpyDeviceToDevice, st));
    else         CK(cudaMemcpyAsync(chp, p, cb, cudaMemcpyDeviceToDevice, st));
    p += cb;
  }
};
