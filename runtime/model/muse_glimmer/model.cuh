#pragma once
struct LMuse {
  bool lin = false;                  // always false (all 52 layers are attention; kept for ServeHybrid)
  bool slide = true;                 // true on l % 4 != 3 (2048 window + RoPE), false on l % 4 == 3 (full + no RoPE)
  Mat q, gate, k, v, o;
  Mat fg, fu, fd;
  float *an = nullptr, *pan = nullptr, *fn = nullptr, *pfn = nullptr, *qn = nullptr, *kn = nullptr;
  half *Kc = nullptr, *Vc = nullptr; float *Ksc = nullptr, *Vsc = nullptr;
  half *Kb_tree = nullptr, *Vb_tree = nullptr;
  GdnPtrs gp{};
};

struct MMuse {
  int V = 0, maxctx = 0, nseq = 1, ngdn = 0;
  float eps = 1e-5f, post_eps = 1e-8f, base = 500000.f, logit_scale = 0.19611613513818404f, softcap = 20.f;
  std::vector<LMuse> L;
  float* onorm = nullptr; Mat head; uint8_t* emb = nullptr;
  GdnPtrs* gptrs = nullptr;
  KvTreePtrs* kvptrs = nullptr;
  const int* pt = nullptr; int maxp = 0, npages = 0; bool kvq8 = false;
  KvAddr ka() const { return {pt, maxp, maxctx}; }
};

static std::string bn_m(int l, const char* s) { return "blk." + std::to_string(l) + "." + s; }

static MMuse load_muse(const Gguf& g, int maxctx, int nseq = 1, bool paged = false, size_t pool_mb = 0, bool q8 = false) {
  MMuse m; m.maxctx = maxctx; m.nseq = nseq; m.kvq8 = q8;
  if (g.sval.at("general.architecture") != "muse-glimmer") { fprintf(stderr, "not a muse-glimmer GGUF\n"); exit(1); }
  const int nl = (int)g.nval.at("muse-glimmer.block_count");
  if (nl != M_L || (int)g.nval.at("muse-glimmer.embedding_length") != M_H || (int)g.nval.at("muse-glimmer.attention.head_count") != M_NH) {
    fprintf(stderr, "this build is specialized for Muse-Glimmer-1.5-30B shapes\n"); exit(1);
  }
  if (paged) {
    m.maxp = (maxctx + KV_PAGE - 1) / KV_PAGE + 2;
    m.npages = kv_pool_pages(pool_mb, (size_t)M_L * 2 * M_NKV * KV_PAGE * (q8 ? M_HD + 4 : M_HD * 2), nseq, m.maxp);
  }
  if (g.nval.count("muse-glimmer.attention.layer_norm_rms_epsilon")) m.eps = (float)g.nval.at("muse-glimmer.attention.layer_norm_rms_epsilon");
  if (g.nval.count("muse-glimmer.rope.freq_base_swa")) m.base = (float)g.nval.at("muse-glimmer.rope.freq_base_swa");
  else if (g.nval.count("muse-glimmer.rope.freq_base")) m.base = (float)g.nval.at("muse-glimmer.rope.freq_base");
  if (g.nval.count("muse-glimmer.logit_scale")) m.logit_scale = (float)g.nval.at("muse-glimmer.logit_scale");
  if (g.nval.count("muse-glimmer.final_logit_softcapping")) m.softcap = (float)g.nval.at("muse-glimmer.final_logit_softcapping");

  const auto sw_it = g.aval.find("muse-glimmer.attention.sliding_window_pattern");
  const Tensor& te = g.tensors.at("token_embd.weight");
  if (te.type != 12) { fprintf(stderr, "muse-glimmer: token_embd.weight must be Q4_K (got type %d)\n", te.type); exit(1); }
  m.V = (int)te.dims[1];
  m.emb = (uint8_t*)dev_upload(g.base + g.data_start + te.off, (size_t)m.V * (M_H / 256) * 144);
  m.onorm = load_f32(g, "output_norm.weight");
  m.head = repack(g, "output.weight");

  for (int l = 0; l < nl; l++) {
    LMuse L;
    L.slide = (sw_it != g.aval.end() && l < (int)sw_it->second.size()) ? (sw_it->second[l] != 0) : (l % 4 != 3);
    L.an = load_f32(g, bn_m(l, "attn_norm.weight"));
    L.pan = load_f32(g, bn_m(l, "post_attention_norm.weight"));
    L.fn = load_f32(g, bn_m(l, "ffn_norm.weight"));
    L.pfn = load_f32(g, bn_m(l, "post_ffw_norm.weight"));
    L.q = repack(g, bn_m(l, "attn_q.weight"));
    L.gate = repack(g, bn_m(l, "attn_gate.weight"));
    L.k = repack(g, bn_m(l, "attn_k.weight"));
    L.v = repack(g, bn_m(l, "attn_v.weight"));
    L.o = repack(g, bn_m(l, "attn_output.weight"));
    L.qn = load_f32(g, bn_m(l, "attn_q_norm.weight"));
    L.kn = load_f32(g, bn_m(l, "attn_k_norm.weight"));
    L.fg = repack(g, bn_m(l, "ffn_gate.weight"));
    L.fu = repack(g, bn_m(l, "ffn_up.weight"));
    L.fd = repack(g, bn_m(l, "ffn_down.weight"));

    const size_t rows = paged ? (size_t)m.npages * M_NKV * KV_PAGE : (size_t)nseq * M_NKV * maxctx;
    const size_t kv = rows * M_HD * (q8 ? 1 : sizeof(half));
    CK(cudaMalloc(&L.Kc, kv)); CK(cudaMalloc(&L.Vc, kv));
    if (q8) { CK(cudaMalloc(&L.Ksc, rows * 4)); CK(cudaMalloc(&L.Vsc, rows * 4)); CK(cudaMemset(L.Ksc, 0, rows * 4)); CK(cudaMemset(L.Vsc, 0, rows * 4)); }
    else {
      const size_t tsz = (size_t)M_NKV * 16 * M_HD * sizeof(half);
      CK(cudaMalloc(&L.Kb_tree, tsz)); CK(cudaMalloc(&L.Vb_tree, tsz));
      CK(cudaMemset(L.Kb_tree, 0, tsz)); CK(cudaMemset(L.Vb_tree, 0, tsz));
    }
    m.L.push_back(L);
    if (l % 13 == 12) fprintf(stderr, "  loaded %d/%d layers\n", l + 1, nl);
  }
  if (!q8) {
    std::vector<KvTreePtrs> kvp(nl);
    for (int l = 0; l < nl; l++) kvp[l] = {m.L[l].Kc, m.L[l].Vc, m.L[l].Kb_tree, m.L[l].Vb_tree};
    m.kvptrs = (KvTreePtrs*)dev_upload(kvp.data(), kvp.size() * sizeof(KvTreePtrs));
  }
  return m;
}

struct BMuse {
  float *x, *sub, *skbuf, *qraw, *kk, *vv, *q, *gate, *part, *ml, *g1, *g2, *logits, *taps, *taps_tree;
  int8_t *xB, *aB, *fB; float2 *xsc, *asc, *fsc;
  Best* pb; int *out, *hist; Ctl* ctl; SParams* sp; RopeAux* ra; TreeCtl* tctl; TreePathRes* pres;
};
static bool g_taps_muse = false;
static bool g_keep_logits_muse = false;

__host__ __forceinline__ int muse_nspl_for(int max_len) {
  if (max_len < 1) max_len = 1;
  const int ntiles = (max_len + 31) / 32;
  const int tps = std::max(2, (ntiles + M_SPL - 1) / M_SPL);
  const int n = (ntiles + tps - 1) / tps;
  return n <= 16 ? 16 : (n <= 36 ? 36 : (n <= 72 ? 72 : M_SPL));
}
static void enqueue_muse_spl(const MMuse& m, const BMuse& b, int R, int mode, bool commit, cudaStream_t st, bool skip_head, bool bat, const LCtl* lc, int nlanes, int spl) {
  (void)commit; (void)bat; (void)nlanes;
  g_kid = 0; launch(muse_embed_q4k_rms_quant<Ctl>, R, 26 * 32, st, (const uint8_t*)m.emb, (const Ctl*)b.ctl, b.x, (const float*)m.L[0].an, b.xB, b.xsc, m.eps);

  static const int tl[5] = {1, 13, 25, 37, 49};
  for (int l = 0; l < M_L; l++) {
    const LMuse& L = m.L[l];
    const int sl = L.slide ? 1 : 0;
    gemv(R, b.xB, b.xsc, M_H, {mkseg(L.q, b.qraw, M_QD, 0), mkseg(L.k, b.kk, M_KVD, 0), mkseg(L.v, b.vv, M_KVD, 0), mkseg(L.gate, b.gate, M_QD, 0)}, st);
    if (lc) {
      g_kid = 3;
      if (m.kvq8) launch(muse_qkrope<LCtl, true>, dim3(R, M_NH + 2 * M_NKV), 128, st, (const float*)b.qraw, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, L.Kc, L.Vc, L.Ksc, L.Vsc, lc, m.ka(), m.base, m.eps, sl, (const RopeAux*)nullptr);
      else launch(muse_qkrope<LCtl, false>, dim3(R, M_NH + 2 * M_NKV), 128, st, (const float*)b.qraw, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, L.Kc, L.Vc, L.Ksc, L.Vsc, lc, m.ka(), m.base, m.eps, sl, (const RopeAux*)nullptr);
      g_kid = 4;
      if (m.kvq8) launch(muse_attn_split<LCtl, true>, dim3(spl, M_NKV, (R + 3) / 4), 128, st, (const float*)b.q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, lc, m.ka(), sl, R);
      else launch(muse_attn_split<LCtl, false>, dim3(spl, M_NKV, (R + 3) / 4), 128, st, (const float*)b.q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, lc, m.ka(), sl, R);
      g_kid = 5; launch(muse_attn_combine<LCtl>, dim3(M_NH, R), 128, st, (const float*)b.part, (const float*)b.ml, (const float*)b.gate, b.aB, b.asc, lc, sl);
    } else {
      g_kid = 3;
      if (m.kvq8) launch(muse_qkrope<Ctl, true>, dim3(R, M_NH + 2 * M_NKV), 128, st, (const float*)b.qraw, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, L.Kc, L.Vc, L.Ksc, L.Vsc, (const Ctl*)b.ctl, m.ka(), m.base, m.eps, sl, (const RopeAux*)b.ra);
      else launch(muse_qkrope<Ctl, false>, dim3(R, M_NH + 2 * M_NKV), 128, st, (const float*)b.qraw, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, L.Kc, L.Vc, L.Ksc, L.Vsc, (const Ctl*)b.ctl, m.ka(), m.base, m.eps, sl, (const RopeAux*)b.ra);
      g_kid = 4;
      if (m.kvq8) launch(muse_attn_split<Ctl, true>, dim3(spl, M_NKV, (R + 3) / 4), 128, st, (const float*)b.q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, (const Ctl*)b.ctl, m.ka(), sl, R);
      else launch(muse_attn_split<Ctl, false>, dim3(spl, M_NKV, (R + 3) / 4), 128, st, (const float*)b.q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, (const Ctl*)b.ctl, m.ka(), sl, R);
      g_kid = 5; launch(muse_attn_combine<Ctl>, dim3(M_NH, R), 128, st, (const float*)b.part, (const float*)b.ml, (const float*)b.gate, b.aB, b.asc, (const Ctl*)b.ctl, sl);
    }
    if (gemv_sk_raw(R, b.aB, b.asc, M_QD, mkseg(L.o, b.sub, M_H, 0), 2, b.skbuf, st, 4)) {
      g_kid = 5; launch(muse_sk_post_add_prenorm_quant<2>, R, 26 * 32, st, b.x, (const float*)b.skbuf, R, (const float*)L.pan, m.post_eps, (const float*)L.fn, b.xB, b.xsc, m.eps, (float*)nullptr, -1);
    } else {
      gemv(R, b.aB, b.asc, M_QD, {mkseg(L.o, b.sub, M_H, 0)}, st);
      g_kid = 5; launch(muse_post_add_prenorm_quant, R, 26 * 32, st, b.x, (const float*)b.sub, (const float*)L.pan, m.post_eps, (const float*)L.fn, b.xB, b.xsc, m.eps, (float*)nullptr, -1);
    }

    gemv(R, b.xB, b.xsc, M_H, {mkseg(L.fg, b.g1, M_FF, 0), mkseg(L.fu, b.g2, M_FF, 0)}, st);
    g_kid = 6; launch(silu_quant4, dim3(R, M_FF / 256), 64, st, (const float*)b.g1, (const float*)b.g2, b.fB, b.fsc, M_FF);

    int tap_idx = -1;
    if (g_taps_muse) { for (int t = 0; t < 5; t++) if (l == tl[t]) tap_idx = t; }
    const float* next_w = (l + 1 < M_L) ? m.L[l + 1].an : (skip_head ? nullptr : m.onorm);
    if (gemv_sk_raw(R, b.fB, b.fsc, M_FF, mkseg(L.fd, b.sub, M_H, 0), 3, b.skbuf, st, 2)) {
      g_kid = 6; launch(muse_sk_post_add_prenorm_quant<3>, R, 26 * 32, st, b.x, (const float*)b.skbuf, R, (const float*)L.pfn, m.post_eps, next_w, b.xB, b.xsc, m.eps, b.taps, tap_idx);
    } else {
      gemv(R, b.fB, b.fsc, M_FF, {mkseg(L.fd, b.sub, M_H, 0)}, st);
      g_kid = 6; launch(muse_post_add_prenorm_quant, R, 26 * 32, st, b.x, (const float*)b.sub, (const float*)L.pfn, m.post_eps, next_w, b.xB, b.xsc, m.eps, b.taps, tap_idx);
    }
  }
  if (skip_head) return;
  gemv(R, b.xB, b.xsc, M_H, {mkseg(m.head, b.logits, m.V, 0)}, st);
  if (b.sp || g_keep_logits_muse) {
    g_kid = 7; launch(scale_softcap_logits, (unsigned)(((size_t)R * m.V + 255) / 256), 256, st, b.logits, (size_t)R * m.V, m.logit_scale, m.softcap);
    if (b.sp && lc) { g_kid = 8; launch(sample_rows<LCtl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, (LCtl*)lc, b.out, b.hist, 0, 0); return; }
    if (b.sp) { g_kid = 8; launch(sample_rows<Ctl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.ctl, b.out, b.hist, mode, 0); return; }
    g_kid = 7; launch(argmax1, dim3(R, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB);
  } else {
    g_kid = 7; launch(muse_argmax1_softcap, dim3(R, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB, m.logit_scale, m.softcap);
  }
  g_kid = 8; launch(argmax2, R, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, mode);
}
static void enqueue_muse(const MMuse& m, const BMuse& b, int R, int mode, bool commit, cudaStream_t st, bool skip_head = false, bool bat = false, const LCtl* lc = nullptr, int nlanes = 0) {
  enqueue_muse_spl(m, b, R, mode, commit, st, skip_head, bat, lc, nlanes, M_SPL);
}

template <int R>
static void enqueue_muse_tree_spl(const MMuse& m, const BMuse& b, int spl, cudaStream_t st) {
  g_kid = 0; launch(muse_embed_q4k_rms_quant<TreeCtl>, R, 26 * 32, st, (const uint8_t*)m.emb, (const TreeCtl*)b.tctl, b.x, (const float*)m.L[0].an, b.xB, b.xsc, m.eps);

  static const int tl[5] = {1, 13, 25, 37, 49};
  for (int l = 0; l < M_L; l++) {
    const LMuse& L = m.L[l];
    const int sl = L.slide ? 1 : 0;
    gemv(R, b.xB, b.xsc, M_H, {mkseg(L.q, b.qraw, M_QD, 0), mkseg(L.k, b.kk, M_KVD, 0), mkseg(L.v, b.vv, M_KVD, 0), mkseg(L.gate, b.gate, M_QD, 0)}, st);
    g_kid = 3; launch(muse_qkrope_tree, dim3(R, M_NH + 2 * M_NKV), 128, st, (const float*)b.qraw, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, L.Kb_tree, L.Vb_tree, (const TreeCtl*)b.tctl, m.base, m.eps, sl, (const RopeAux*)b.ra);
    g_kid = 4; launch(muse_attn_split_tree, dim3(spl, M_NKV, (R + 3) / 4), 128, st, (const float*)b.q, (const half*)L.Kc, (const half*)L.Vc, (const half*)L.Kb_tree, (const half*)L.Vb_tree, b.part, b.ml, (const TreeCtl*)b.tctl, m.ka(), sl, R);
    g_kid = 5; launch(muse_attn_combine<TreeCtl>, dim3(M_NH, R), 128, st, (const float*)b.part, (const float*)b.ml, (const float*)b.gate, b.aB, b.asc, (const TreeCtl*)b.tctl, sl);
    if (gemv_sk_raw(R, b.aB, b.asc, M_QD, mkseg(L.o, b.sub, M_H, 0), 2, b.skbuf, st, 4)) {
      g_kid = 5; launch(muse_sk_post_add_prenorm_quant<2>, R, 26 * 32, st, b.x, (const float*)b.skbuf, R, (const float*)L.pan, m.post_eps, (const float*)L.fn, b.xB, b.xsc, m.eps, (float*)nullptr, -1);
    } else {
      gemv(R, b.aB, b.asc, M_QD, {mkseg(L.o, b.sub, M_H, 0)}, st);
      g_kid = 5; launch(muse_post_add_prenorm_quant, R, 26 * 32, st, b.x, (const float*)b.sub, (const float*)L.pan, m.post_eps, (const float*)L.fn, b.xB, b.xsc, m.eps, (float*)nullptr, -1);
    }
    gemv(R, b.xB, b.xsc, M_H, {mkseg(L.fg, b.g1, M_FF, 0), mkseg(L.fu, b.g2, M_FF, 0)}, st);
    g_kid = 6; launch(silu_quant4, dim3(R, M_FF / 256), 64, st, (const float*)b.g1, (const float*)b.g2, b.fB, b.fsc, M_FF);
    int tap_idx = -1;
    if (g_taps_muse) { for (int t = 0; t < 5; t++) if (l == tl[t]) tap_idx = t; }
    const float* next_w = (l + 1 < M_L) ? m.L[l + 1].an : m.onorm;
    if (gemv_sk_raw(R, b.fB, b.fsc, M_FF, mkseg(L.fd, b.sub, M_H, 0), 3, b.skbuf, st, 2)) {
      g_kid = 6; launch(muse_sk_post_add_prenorm_quant<3>, R, 26 * 32, st, b.x, (const float*)b.skbuf, R, (const float*)L.pfn, m.post_eps, next_w, b.xB, b.xsc, m.eps, b.taps_tree, tap_idx);
    } else {
      gemv(R, b.fB, b.fsc, M_FF, {mkseg(L.fd, b.sub, M_H, 0)}, st);
      g_kid = 6; launch(muse_post_add_prenorm_quant, R, 26 * 32, st, b.x, (const float*)b.sub, (const float*)L.pfn, m.post_eps, next_w, b.xB, b.xsc, m.eps, b.taps_tree, tap_idx);
    }
  }
  gemv(R, b.xB, b.xsc, M_H, {mkseg(m.head, b.logits, m.V, 0)}, st);
  if (b.sp) {
    g_kid = 7; launch(scale_softcap_logits, (unsigned)(((size_t)R * m.V + 255) / 256), 256, st, b.logits, (size_t)R * m.V, m.logit_scale, m.softcap);
    g_kid = 8; launch(sample_rows<TreeCtl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.tctl, b.out, b.hist, 0, 0);
  } else {
    g_kid = 7; launch(muse_argmax1_softcap, dim3(R, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB, m.logit_scale, m.softcap);
    g_kid = 8; launch(argmax2, R, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0);
  }
  g_kid = 9; launch(tree_walk_path<TreeCtl>, 1, 32, st, (const int*)b.out, (const TreeCtl*)b.tctl, b.pres);
  if (m.kvptrs) launch(kv_commit_path_dev<DmMuse>, dim3(R, M_NKV, M_L), M_HD, st, (const KvTreePtrs*)m.kvptrs, (const TreePathRes*)b.pres, (const TreeCtl*)b.tctl, m.ka());
  if (g_taps_muse) launch(gather_taps_path_dev<DmMuse>, dim3(R, M_NTAP), 1024, st, (const float*)b.taps_tree, b.taps, (const TreePathRes*)b.pres);
}


struct EMuse {
  RopeAux hra{0, 0, nullptr}; int* ovr_dev = nullptr; int cur_delta = 0; bool force_big = false;
  void set_ra(int delta, bool use_ovr) { hra.delta = delta; hra.use_ovr = use_ovr; hra.ovr = ovr_dev; CK(cudaMemcpyAsync(b.ra, &hra, sizeof(RopeAux), cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st)); cur_delta = delta; }
  MMuse m; BMuse b; cudaStream_t st; Ctl* ctl_ring[64]; int ci = 0; Ctl* ch; int seq = 0;
  std::map<std::pair<int, int>, cudaGraphExec_t> graphs;
  std::map<std::pair<int, int>, cudaGraphExec_t> tree_graphs;
  std::map<int, cudaGraphExec_t> adapt_tree_graphs;
  std::map<int, cudaGraphExec_t> build8_tree_graphs;

  void init(const MMuse& mm) {
    m = mm; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    if (m.npages) { pool.init(m.npages, m.nseq, m.maxp); m.pt = pool.d_pt; }
    CK(cudaMalloc(&b.ra, sizeof(RopeAux))); CK(cudaMalloc(&ovr_dev, 3 * 4096 * sizeof(int))); set_ra(0, 0);
    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    F(&b.x, (size_t)MAXR * M_H); F(&b.sub, (size_t)MAXR * M_H); F(&b.skbuf, (size_t)4 * MAXR * M_H); (void)get_sk_buf();
    F(&b.qraw, (size_t)MAXR * M_QD); F(&b.kk, (size_t)MAXR * M_KVD); F(&b.vv, (size_t)MAXR * M_KVD);
    F(&b.q, (size_t)MAXR * M_QD); F(&b.gate, (size_t)MAXR * M_QD);
    F(&b.part, (size_t)MAXR * M_NH * M_SPL * M_HD); F(&b.ml, (size_t)MAXR * M_NH * M_SPL * 2);
    F(&b.g1, (size_t)MAXR * M_FF); F(&b.g2, (size_t)MAXR * M_FF);
    F(&b.logits, (size_t)MAXR * m.V); F(&b.taps, (size_t)MAXR * M_TAPW); F(&b.taps_tree, (size_t)16 * M_TAPW);
    CK(cudaMalloc(&b.tctl, sizeof(TreeCtl))); CK(cudaMemset(b.tctl, 0, sizeof(TreeCtl)));
    CK(cudaMalloc(&b.pres, sizeof(TreePathRes))); CK(cudaMemset(b.pres, 0, sizeof(TreePathRes)));

    const size_t KB = 20480;   // >= M_FF (19968), multiple of 256
    CK(cudaMalloc(&b.xB, MAXR * KB)); CK(cudaMalloc(&b.aB, MAXR * KB)); CK(cudaMalloc(&b.fB, MAXR * KB));
    const size_t SB = (MAXR / 8) * (KB / 32) * 8 * sizeof(float2);
    CK(cudaMalloc(&b.xsc, SB)); CK(cudaMalloc(&b.asc, SB)); CK(cudaMalloc(&b.fsc, SB));
    CK(cudaMemset(b.xB, 0, MAXR * KB)); CK(cudaMemset(b.aB, 0, MAXR * KB)); CK(cudaMemset(b.fB, 0, MAXR * KB));
    CK(cudaMemset(b.xsc, 0, SB)); CK(cudaMemset(b.asc, 0, SB)); CK(cudaMemset(b.fsc, 0, SB));
    CK(cudaMalloc(&b.pb, MAXR * NB * sizeof(Best))); CK(cudaMalloc(&b.out, MAXR * 4)); CK(cudaMalloc(&b.hist, (size_t)4 << 20));
    CK(cudaMalloc(&b.ctl, sizeof(Ctl))); CK(cudaMemset(b.ctl, 0, sizeof(Ctl)));
    b.sp = nullptr;
    for (int i = 0; i < 64; i++) CK(cudaMallocHost(&ctl_ring[i], sizeof(Ctl)));
    ch = ctl_ring[0]; CK(cudaDeviceSynchronize());
  }

  void enable_sampling(float temp, int top_k, float top_p, unsigned long long seed) {
    SParams h; h.temp = temp; h.top_p = top_p; h.top_k = top_k; h.pad = 0; h.seed = seed;
    SParams* d; CK(cudaMalloc(&d, sizeof(SParams))); CK(cudaMemcpy(d, &h, sizeof(SParams), cudaMemcpyHostToDevice)); b.sp = d;
  }

  cudaGraphExec_t graph(int R, int mode, int spl = M_SPL) {
    auto key = std::make_pair(R, mode | (spl << 8)); auto it = graphs.find(key); if (it != graphs.end()) return it->second;
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    enqueue_muse_spl(m, b, R, mode & 7, !(mode & 8), st, (mode & 16) != 0, (mode & 32) != 0, nullptr, 0, spl);
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr));
    graphs[key] = ex; return ex;
  }
  template <class BuildFn>
  cudaGraphExec_t graph_tree_build8(int spl, BuildFn&& emit_build8) {
    auto it = build8_tree_graphs.find(spl); if (it != build8_tree_graphs.end()) return it->second;
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    emit_build8();
    enqueue_muse_tree_spl<8>(m, b, spl, st);
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr));
    build8_tree_graphs[spl] = ex; return ex;
  }
  cudaGraphExec_t graph_tree(int R, int spl = M_SPL) {
    auto key = std::make_pair(R, spl);
    auto it = tree_graphs.find(key); if (it != tree_graphs.end()) return it->second;
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    if (R == 8) enqueue_muse_tree_spl<8>(m, b, spl, st);
    else        enqueue_muse_tree_spl<16>(m, b, spl, st);
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr));
    tree_graphs[key] = ex; return ex;
  }
#if CUDART_VERSION >= 12080
  template <class BuildFn>
  cudaGraphExec_t graph_tree_adapt(int spl, BuildFn&& emit_builder) {
    auto it = adapt_tree_graphs.find(spl);
    if (it != adapt_tree_graphs.end()) return it->second;
    cudaGraph_t gr; CK(cudaGraphCreate(&gr, 0));
    cudaGraphConditionalHandle cond{};
    CK(cudaGraphConditionalHandleCreate(&cond, gr, 0, cudaGraphCondAssignDefault));
    CK(cudaStreamBeginCaptureToGraph(st, gr, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
    emit_builder(cond);
    cudaGraph_t dummy = nullptr;
    CK(cudaStreamEndCapture(st, &dummy));
    size_t nn = 0; CK(cudaGraphGetNodes(gr, nullptr, &nn));
    std::vector<cudaGraphNode_t> nodes(nn);
    CK(cudaGraphGetNodes(gr, nodes.data(), &nn));
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = cond;
    np.conditional.type = cudaGraphCondTypeIf;
    np.conditional.size = 2;
    cudaGraphNode_t cnode = nullptr;
#if CUDART_VERSION >= 13000
    CK(cudaGraphAddNode(&cnode, gr, nodes.data(), nullptr, nn, &np));
#else
    CK(cudaGraphAddNode(&cnode, gr, nodes.data(), nn, &np));
#endif
    CK(cudaStreamBeginCaptureToGraph(st, np.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
    enqueue_muse_tree_spl<16>(m, b, spl, st);
    CK(cudaStreamEndCapture(st, &dummy));
    CK(cudaStreamBeginCaptureToGraph(st, np.conditional.phGraph_out[1], nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
    enqueue_muse_tree_spl<8>(m, b, spl, st);
    CK(cudaStreamEndCapture(st, &dummy));
    cudaGraphExec_t ex = nullptr;
    CK(cudaGraphInstantiate(&ex, gr, 0));
    CK(cudaGraphDestroy(gr));
    adapt_tree_graphs[spl] = ex;
    return ex;
  }
#endif


  Ctl* next() { ch = ctl_ring[ci++ & 63]; memset(ch, 0, sizeof(Ctl)); return ch; }
  void ctl_consecutive(int pos0, const int* toks, int n) {
    next(); ch->batched = 0; ch->pos0 = pos0; ch->seq0 = seq; ch->nrows = n; for (int i = 0; i < n; i++) ch->tok[i] = toks[i];
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void ctl_plain(int tok, int pos) {
    next(); ch->batched = 1; ch->nrows = 1; ch->tok[0] = tok; ch->pos[0] = pos;
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void run_rows(int pos0, const int* toks, int n, int* out, int mode = 0) {
    const int R = bucket(n); ctl_consecutive(pos0, toks, n);
    CK(cudaGraphLaunch(graph(R, mode, muse_nspl_for(pos0 + R)), st));
    CK(cudaMemcpyAsync(out, b.out, R * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
  }
  std::function<int(const std::vector<int>&, std::function<void(int, int)>)> big_prefill;
  void ctl_rows(int pos0, int n) { next(); ch->batched = 0; ch->pos0 = pos0; ch->seq0 = seq; ch->nrows = n; CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st)); }
  int prefill_start = 0;
  PagePool pool; int kv_extra = 64;
  void kv_begin(int slot, int ntok) { if (m.pt) { pool.release(st, slot); pool.ensure(st, slot, ntok); } }
  int prefill(const std::vector<int>& prompt, std::function<void(int, int)> on_chunk = nullptr) {
    if (m.pt) { if (prefill_start == 0) pool.release(st, seq); pool.ensure(st, seq, (int)prompt.size() + kv_extra); }
    if (big_prefill && (force_big || (int)prompt.size() - prefill_start >= 128)) return big_prefill(prompt, on_chunk);
    return prefill_small(prompt, on_chunk, prefill_start);
  }
  int prefill_small(const std::vector<int>& prompt, std::function<void(int, int)> on_chunk, int start) {
    int pos = start, last = -1; const int n = (int)prompt.size();
    while (pos < n) { const int c = std::min(PREFILL_CHUNK, n - pos); int out[MAXR]; const bool lastc = pos + c >= n; run_rows(pos, &prompt[pos], c, out, lastc ? 0 : 16); if (on_chunk) on_chunk(pos, c); if (lastc) last = out[c - 1]; pos += c; }
    return last;
  }
  void ctl_batched(const int* toks, const int* pos, int n) {
    next(); ch->batched = 1; ch->nrows = n; for (int i = 0; i < n; i++) { ch->tok[i] = toks[i]; ch->pos[i] = pos[i]; }
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void reset_state() { set_ra(0, 0); CK(cudaDeviceSynchronize()); }
  void fold(int n) { (void)n; }  // pure attention decoder: KV at rejected positions is overwritten on next step
};
