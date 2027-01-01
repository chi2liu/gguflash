#pragma once
// ------------------------------------------------------------------ model
struct L35 {
  bool lin = false;
  Mat qkv, gate, beta, alpha, ssm_out;                 // GDN
  Mat q, k, v, o;                                      // full attention
  Mat fg, fu, fd;                                      // FFN
  float *an = nullptr, *pn = nullptr, *convw = nullptr, *dtb = nullptr, *ssma = nullptr, *ssmn = nullptr, *qn = nullptr, *kn = nullptr;
  half *Kc = nullptr, *Vc = nullptr, *Kb_tree = nullptr, *Vb_tree = nullptr; float *Ksc = nullptr, *Vsc = nullptr;   // --kv q8: Kc / Vc hold int8 codes, Ksc / Vsc the per-row scales
  GdnPtrs gp{};
};
struct M35 {
  int V = 0, maxctx = 0, nseq = 1; float eps = 1e-6f, base = 1e7f;
  std::vector<L35> L; float* onorm = nullptr; Mat head; uint8_t* emb = nullptr;
  GdnPtrs* gptrs = nullptr; int ngdn = 0; KvTreePtrs* kvptrs = nullptr; int nattn = 0;
  const int* pt = nullptr; int maxp = 0, npages = 0; bool kvq8 = false;              // KV addressing: page table (nullptr: contiguous slots of maxctx positions), see cuda/abi/kv.cuh
  KvAddr ka() const { return {pt, maxp, maxctx}; }
};
static std::string bn(int l, const char* s) { return "blk." + std::to_string(l) + "." + s; }
static M35 load35(const Gguf& g, int maxctx, int nseq = 1, bool paged = false, size_t pool_mb = 0, bool q8 = false) {
  M35 m; m.maxctx = maxctx; m.nseq = nseq; m.kvq8 = q8;
  if (paged) { int nattn = 0; for (int l = 0; l < Q_L; l++) nattn += ((l + 1) % 4 == 0); m.maxp = (maxctx + KV_PAGE - 1) / KV_PAGE + 2; m.npages = kv_pool_pages(pool_mb, (size_t)nattn * 2 * Q_NKV * KV_PAGE * (q8 ? Q_HD + 4 : Q_HD * 2), nseq, m.maxp); }
  if (g.sval.at("general.architecture") != "qwen35") { fprintf(stderr, "not a qwen35 GGUF\n"); exit(1); }
  const int nl = (int)g.nval.at("qwen35.block_count") - (g.nval.count("qwen35.nextn_predict_layers") ? (int)g.nval.at("qwen35.nextn_predict_layers") : 0);
  const int interval = (int)g.nval.at("qwen35.full_attention_interval");
  if (nl != Q_L || interval != 4 || (int)g.nval.at("qwen35.embedding_length") != Q_H || (int)g.nval.at("qwen35.attention.head_count") != Q_NH) { fprintf(stderr, "this build is specialized for the 27B shapes\n"); exit(1); }
  m.eps = (float)g.nval.at("qwen35.attention.layer_norm_rms_epsilon"); m.base = (float)g.nval.at("qwen35.rope.freq_base");
  const Tensor& te = g.tensors.at("token_embd.weight");
  if (te.type != 12) { fprintf(stderr, "embedding must be Q4_K\n"); exit(1); }
  m.V = (int)te.dims[1];
  m.emb = (uint8_t*)dev_upload(g.base + g.data_start + te.off, (size_t)m.V * (Q_H / 256) * 144);
  m.onorm = load_f32(g, "output_norm.weight"); m.head = repack(g, "output.weight");
  std::vector<GdnPtrs> gp; std::vector<KvTreePtrs> kvp;
  for (int l = 0; l < nl; l++) {
    L35 L; L.lin = ((l + 1) % interval) != 0;
    L.an = load_f32(g, bn(l, "attn_norm.weight")); L.pn = load_f32(g, bn(l, "post_attention_norm.weight"));
    L.fg = repack(g, bn(l, "ffn_gate.weight")); L.fu = repack(g, bn(l, "ffn_up.weight")); L.fd = repack(g, bn(l, "ffn_down.weight"));
    if (L.lin) {
      L.qkv = repack(g, bn(l, "attn_qkv.weight")); L.gate = repack(g, bn(l, "attn_gate.weight"));
      L.beta = repack(g, bn(l, "ssm_beta.weight")); L.alpha = repack(g, bn(l, "ssm_alpha.weight")); L.ssm_out = repack(g, bn(l, "ssm_out.weight"));
      L.convw = load_f32(g, bn(l, "ssm_conv1d.weight")); L.dtb = load_f32(g, bn(l, "ssm_dt.bias")); L.ssma = load_f32(g, bn(l, "ssm_a")); L.ssmn = load_f32(g, bn(l, "ssm_norm.weight"));
      GdnPtrs p{};
      CK(cudaMalloc(&p.S, (size_t)nseq * G_HV * 128 * 128 * 4)); CK(cudaMemset(p.S, 0, (size_t)nseq * G_HV * 128 * 128 * 4));
      CK(cudaMalloc(&p.convh, (size_t)nseq * G_CH * 3 * 4)); CK(cudaMemset(p.convh, 0, (size_t)nseq * G_CH * 3 * 4));
      CK(cudaMalloc(&p.tkn, (size_t)MAXR * G_HK * G_D * 4)); CK(cudaMalloc(&p.tv, (size_t)MAXR * G_HV * G_D * 4));
      CK(cudaMalloc(&p.tg, (size_t)MAXR * G_HV * 4)); CK(cudaMalloc(&p.tb, (size_t)MAXR * G_HV * 4)); CK(cudaMalloc(&p.traw, (size_t)MAXR * G_CH * 4));
      L.gp = p; gp.push_back(p);
    } else {
      L.q = repack(g, bn(l, "attn_q.weight")); L.k = repack(g, bn(l, "attn_k.weight")); L.v = repack(g, bn(l, "attn_v.weight")); L.o = repack(g, bn(l, "attn_output.weight"));
      L.qn = load_f32(g, bn(l, "attn_q_norm.weight")); L.kn = load_f32(g, bn(l, "attn_k_norm.weight"));
      const size_t rows = paged ? (size_t)m.npages * Q_NKV * KV_PAGE : (size_t)nseq * Q_NKV * maxctx, kv = rows * Q_HD * (q8 ? 1 : sizeof(half));
      CK(cudaMalloc(&L.Kc, kv)); CK(cudaMalloc(&L.Vc, kv));
      if (q8) { CK(cudaMalloc(&L.Ksc, rows * 4)); CK(cudaMalloc(&L.Vsc, rows * 4)); CK(cudaMemset(L.Ksc, 0, rows * 4)); CK(cudaMemset(L.Vsc, 0, rows * 4)); }
      else { CK(cudaMalloc(&L.Kb_tree, (size_t)Q_NKV * 16 * Q_HD * sizeof(half))); CK(cudaMalloc(&L.Vb_tree, (size_t)Q_NKV * 16 * Q_HD * sizeof(half))); kvp.push_back({L.Kc, L.Vc, L.Kb_tree, L.Vb_tree}); }
    }
    m.L.push_back(L);
    if (l % 8 == 7) fprintf(stderr, "  loaded %d/%d layers\n", l + 1, nl);
  }
  m.ngdn = (int)gp.size(); m.gptrs = (GdnPtrs*)dev_upload(gp.data(), gp.size() * sizeof(GdnPtrs));
  m.nattn = (int)kvp.size(); if (m.nattn) m.kvptrs = (KvTreePtrs*)dev_upload(kvp.data(), kvp.size() * sizeof(KvTreePtrs));
  return m;
}

struct B35 {
  float *x, *qkv, *z, *braw, *araw, *qn, *o, *qg, *kk, *vv, *q, *gate, *part, *ml, *g1, *g2, *logits, *taps, *taps_tree, *skbuf;
  TreeCtl* tctl; TreePathRes* pres;
  int8_t *xB, *aB, *fB; float2 *xsc, *asc, *fsc;
  Best* pb; int *out, *hist; Ctl* ctl; SParams* sp; RopeAux* ra;
};
static bool g_taps35 = false;
static void gemv5(int R, const int8_t* xB, const float2* xsc, int K, std::vector<MSeg> segs, cudaStream_t st) { gemv(R, xB, xsc, K, std::move(segs), st); }

// lc != nullptr: lanes pass (rows of nlanes sequences packed, see cuda/kernels/shared/qwen35_lanes.cuh); no commit, the accepted rows are folded per lane afterwards
static void enqueue35_spl(const M35& m, const B35& b, int R, int mode, bool commit, cudaStream_t st, bool skip_head, bool bat, const LCtl* lc, int nlanes, int spl) {
  const int H = Q_H;
  g_kid = 0; launch(embed_q4k, R, 256, st, (const uint8_t*)m.emb, (const Ctl*)b.ctl, b.x, H);
  auto norm = [&](const float* w) { g_kid = 1; launch(rmsnorm_quant<5>, R, 1024, st, (const float*)b.x, w, b.xB, b.xsc, m.eps); };
  auto sk_norm = [&](int sk, const float* w, float* tap_dst, int tap_idx) {
    g_kid = 1;
    if (sk == 4)      launch(sk_add_rmsnorm_quant<5, 4>, R, 640, st, b.x, (const float*)b.skbuf, w, b.xB, b.xsc, m.eps, R, tap_dst, tap_idx);
    else if (sk == 3) launch(sk_add_rmsnorm_quant<5, 3>, R, 640, st, b.x, (const float*)b.skbuf, w, b.xB, b.xsc, m.eps, R, tap_dst, tap_idx);
    else              launch(sk_add_rmsnorm_quant<5, 2>, R, 640, st, b.x, (const float*)b.skbuf, w, b.xB, b.xsc, m.eps, R, tap_dst, tap_idx);
  };
  norm(m.L[0].an);
  for (int l = 0; l < Q_L; l++) {
    const L35& L = m.L[l];
    if (L.lin) {
      gemv5(R, b.xB, b.xsc, H, {mkseg(L.qkv, b.qkv, G_CH, 0), mkseg(L.gate, b.z, G_INNER, 0), mkseg(L.beta, b.braw, G_HV, 0), mkseg(L.alpha, b.araw, G_HV, 0)}, st);
      if (lc) {
        g_kid = 3; launch(gdn_prep_L<Dm>, dim3(R, G_CH / 128), 128, st, (const float*)b.qkv, (const float*)L.convw, (const float*)L.gp.convh, (const float*)b.braw, (const float*)b.araw, (const float*)L.dtb, (const float*)L.ssma,
                          b.qn, L.gp.tkn, L.gp.tv, L.gp.tg, L.gp.tb, L.gp.traw, lc);
        g_kid = 4; launch(gdn_rec_L<Dm>, dim3(G_HV, 16, nlanes), 128, st, (const float*)L.gp.S, (const float*)b.qn, (const float*)L.gp.tkn, (const float*)L.gp.tv, (const float*)L.gp.tg, (const float*)L.gp.tb, b.o, lc);
      } else {
      g_kid = 3; launch(gdn_prep<Dm>, dim3(R, G_CH / 128), 128, st, (const float*)b.qkv, (const float*)L.convw, L.gp.convh, (const float*)b.braw, (const float*)b.araw, (const float*)L.dtb, (const float*)L.ssma,
                        b.qn, L.gp.tkn, L.gp.tv, L.gp.tg, L.gp.tb, L.gp.traw, (const Ctl*)b.ctl, bat ? 1 : 0, commit ? 1 : 0);
      g_kid = 4; launch(gdn_rec<Dm>, dim3(G_HV, 16, bat ? R : 1), 128, st, L.gp.S, (const float*)b.qn, (const float*)L.gp.tkn, (const float*)L.gp.tv, (const float*)L.gp.tg, (const float*)L.gp.tb, b.o, (const Ctl*)b.ctl, R, commit ? 1 : 0, bat ? 1 : 0);
      }
      g_kid = 5; launch(gdn_post4<Dm>, dim3(R, G_HV), 32, st, (const float*)b.o, (const float*)b.z, (const float*)L.ssmn, b.aB, b.asc);
      if (gemv_sk_raw(R, b.aB, b.asc, G_INNER, mkseg(L.ssm_out, b.x, H, 1), 3, b.skbuf, st)) sk_norm(3, L.pn, nullptr, 0);
      else { gemv5(R, b.aB, b.asc, G_INNER, {mkseg(L.ssm_out, b.x, H, 1)}, st); norm(L.pn); }
    } else {
      gemv5(R, b.xB, b.xsc, H, {mkseg(L.q, b.qg, 12288, 0), mkseg(L.k, b.kk, Q_KVD, 0), mkseg(L.v, b.vv, Q_KVD, 0)}, st);
      if (lc) {
        g_kid = 3; if (m.kvq8) launch(qkrope35_q8<Dm, LCtl>, dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, lc, m.ka(), m.base, m.eps, (const RopeAux*)nullptr); else launch(qkrope35<Dm, LCtl>, dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, L.Kc, L.Vc, lc, m.ka(), m.base, m.eps, (const RopeAux*)nullptr);
        g_kid = 4; if (m.kvq8) launch(attn35_split_q8<Dm, LCtl>, dim3(spl, Q_NKV, R), 256, st, (const float*)b.q, (const int8_t*)L.Kc, (const int8_t*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, lc, m.ka()); else launch(attn35_split<Dm, LCtl>, dim3(spl, Q_NKV, R), 256, st, (const float*)b.q, (const half*)L.Kc, (const half*)L.Vc, b.part, b.ml, lc, m.ka());
        g_kid = 5; launch(attn35_combine<Dm, LCtl>, dim3(Q_NH, R), 256, st, (const float*)b.part, (const float*)b.ml, (const float*)b.gate, b.aB, b.asc, lc);
      } else {
      g_kid = 3; if (m.kvq8) launch(qkrope35_q8<Dm>, dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, (const Ctl*)b.ctl, m.ka(), m.base, m.eps, (const RopeAux*)b.ra); else launch(qkrope35<Dm>, dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, L.Kc, L.Vc, (const Ctl*)b.ctl, m.ka(), m.base, m.eps, (const RopeAux*)b.ra);
      g_kid = 4; if (m.kvq8) launch(attn35_split_q8<Dm>, dim3(spl, Q_NKV, R), 256, st, (const float*)b.q, (const int8_t*)L.Kc, (const int8_t*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, (const Ctl*)b.ctl, m.ka()); else launch(attn35_split<Dm>, dim3(spl, Q_NKV, R), 256, st, (const float*)b.q, (const half*)L.Kc, (const half*)L.Vc, b.part, b.ml, (const Ctl*)b.ctl, m.ka());
      g_kid = 5; launch(attn35_combine<Dm>, dim3(Q_NH, R), 256, st, (const float*)b.part, (const float*)b.ml, (const float*)b.gate, b.aB, b.asc, (const Ctl*)b.ctl);
      }
      if (gemv_sk_raw(R, b.aB, b.asc, Q_QD, mkseg(L.o, b.x, H, 1), 3, b.skbuf, st)) sk_norm(3, L.pn, nullptr, 0);
      else { gemv5(R, b.aB, b.asc, Q_QD, {mkseg(L.o, b.x, H, 1)}, st); norm(L.pn); }
    }
    gemv5(R, b.xB, b.xsc, H, {mkseg(L.fg, b.g1, Q_FF, 0), mkseg(L.fu, b.g2, Q_FF, 0)}, st);
    g_kid = 6; launch(silu_quant4, dim3(R, Q_FF / 256), 64, st, (const float*)b.g1, (const float*)b.g2, b.fB, b.fsc, Q_FF);
    const int fd_sk = (L.fd.fmt == F_Q80) ? 4 : 3;
    const int fd_nw = 4;
    int tap_idx = -1;
    if (g_taps35) { static const int tl[5] = {5, 19, 33, 47, 61}; for (int t = 0; t < 5; t++) if (l == tl[t]) tap_idx = t; }
    const bool has_next_norm = (l + 1 < Q_L) || !skip_head;
    const float* next_nw = (l + 1 < Q_L) ? m.L[l + 1].an : m.onorm;
    if (has_next_norm && gemv_sk_raw(R, b.fB, b.fsc, Q_FF, mkseg(L.fd, b.x, H, 1), fd_sk, b.skbuf, st, fd_nw)) {
      sk_norm(fd_sk, next_nw, tap_idx >= 0 ? b.taps : nullptr, tap_idx >= 0 ? tap_idx : 0);
    } else {
      gemv5(R, b.fB, b.fsc, Q_FF, {mkseg(L.fd, b.x, H, 1)}, st);
      if (tap_idx >= 0) { g_kid = 9; launch(copy_tap<Dm>, R, 1024, st, (const float*)b.x, b.taps, tap_idx); }
      if (has_next_norm) norm(next_nw);
    }
  }
  if (commit && !bat) { g_kid = 9; launch(gdn_fold_conv<Dm>, dim3(G_CH / 256, m.ngdn), 256, st, (const GdnPtrs*)m.gptrs, (const Ctl*)b.ctl, 1); }
  if (skip_head) return;                       // prefill chunks other than the last need neither the head nor a sampled token
  gemv5(R, b.xB, b.xsc, H, {mkseg(m.head, b.logits, m.V, 0)}, st);
  if (b.sp && lc) { g_kid = 8; launch(sample_rows<LCtl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, (LCtl*)lc, b.out, b.hist, 0, 0); return; }
  if (b.sp) { g_kid = 8; launch(sample_rows<Ctl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.ctl, b.out, b.hist, mode, 0); return; }
  g_kid = 7; launch(argmax1, dim3(R, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB);
  g_kid = 8; launch(argmax2, R, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, mode);
}
static void enqueue35(const M35& m, const B35& b, int R, int mode, bool commit, cudaStream_t st, bool skip_head = false, bool bat = false, const LCtl* lc = nullptr, int nlanes = 0) {
  enqueue35_spl(m, b, R, mode, commit, st, skip_head, bat, lc, nlanes, Q_SPL);
}


// Zero-Extra-Draft-Cost Selector Tree Verification forward pass (R=8 or R=16, 100% bit-exact to R=1 plain decode)
template <int R>
static void enqueue35_tree_spl(const M35& m, const B35& b, int spl, cudaStream_t st) {
  const int H = Q_H;
  g_kid = 0; launch(embed_q4k, R, 256, st, (const uint8_t*)m.emb, (const Ctl*)b.ctl, b.x, H);
  auto norm = [&](const float* w) { g_kid = 1; launch(rmsnorm_quant<5>, R, 1024, st, (const float*)b.x, w, b.xB, b.xsc, m.eps); };
  auto sk_norm = [&](int sk, const float* w, float* tap_dst, int tap_idx) {
    g_kid = 1;
    if (sk == 4)      launch(sk_add_rmsnorm_quant<5, 4>, R, 640, st, b.x, (const float*)b.skbuf, w, b.xB, b.xsc, m.eps, R, tap_dst, tap_idx);
    else if (sk == 3) launch(sk_add_rmsnorm_quant<5, 3>, R, 640, st, b.x, (const float*)b.skbuf, w, b.xB, b.xsc, m.eps, R, tap_dst, tap_idx);
    else              launch(sk_add_rmsnorm_quant<5, 2>, R, 640, st, b.x, (const float*)b.skbuf, w, b.xB, b.xsc, m.eps, R, tap_dst, tap_idx);
  };
  norm(m.L[0].an);
  for (int l = 0; l < Q_L; l++) {
    const L35& L = m.L[l];
    if (L.lin) {
      gemv5(R, b.xB, b.xsc, H, {mkseg(L.qkv, b.qkv, G_CH, 0), mkseg(L.gate, b.z, G_INNER, 0), mkseg(L.beta, b.braw, G_HV, 0), mkseg(L.alpha, b.araw, G_HV, 0)}, st);
      g_kid = 3; launch(gdn_prep_tree<Dm>, dim3(R, G_CH / 128), 128, st, (const float*)b.qkv, (const float*)L.convw, (const float*)L.gp.convh, (const float*)b.braw, (const float*)b.araw, (const float*)L.dtb, (const float*)L.ssma,
                        b.qn, L.gp.tkn, L.gp.tv, L.gp.tg, L.gp.tb, L.gp.traw, (const TreeCtl*)b.tctl);
      g_kid = 4; launch(gdn_rec_tree<Dm, R>, dim3(G_HV, 16), 256, st, (const float*)L.gp.S, (const float*)b.qn, (const float*)L.gp.tkn, (const float*)L.gp.tv, (const float*)L.gp.tg, (const float*)L.gp.tb, b.o, (const TreeCtl*)b.tctl);
      g_kid = 5; launch(gdn_post4<Dm>, dim3(R, G_HV), 32, st, (const float*)b.o, (const float*)b.z, (const float*)L.ssmn, b.aB, b.asc);
      if (gemv_sk_raw(R, b.aB, b.asc, G_INNER, mkseg(L.ssm_out, b.x, H, 1), 3, b.skbuf, st)) sk_norm(3, L.pn, nullptr, 0);
      else { gemv5(R, b.aB, b.asc, G_INNER, {mkseg(L.ssm_out, b.x, H, 1)}, st); norm(L.pn); }
    } else {
      gemv5(R, b.xB, b.xsc, H, {mkseg(L.q, b.qg, 12288, 0), mkseg(L.k, b.kk, Q_KVD, 0), mkseg(L.v, b.vv, Q_KVD, 0)}, st);
      g_kid = 3; launch(qkrope35_tree<Dm>, dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, L.Kb_tree, L.Vb_tree, (const TreeCtl*)b.tctl, m.base, m.eps, (const RopeAux*)b.ra);
      g_kid = 4; launch(attn35_split_tree<Dm>, dim3(spl, Q_NKV, R), 256, st, (const float*)b.q, (const half*)L.Kc, (const half*)L.Vc, (const half*)L.Kb_tree, (const half*)L.Vb_tree, b.part, b.ml, (const TreeCtl*)b.tctl, m.ka());
      g_kid = 5; launch(attn35_combine<Dm>, dim3(Q_NH, R), 256, st, (const float*)b.part, (const float*)b.ml, (const float*)b.gate, b.aB, b.asc, (const Ctl*)b.ctl);
      if (gemv_sk_raw(R, b.aB, b.asc, Q_QD, mkseg(L.o, b.x, H, 1), 3, b.skbuf, st)) sk_norm(3, L.pn, nullptr, 0);
      else { gemv5(R, b.aB, b.asc, Q_QD, {mkseg(L.o, b.x, H, 1)}, st); norm(L.pn); }
    }
    gemv5(R, b.xB, b.xsc, H, {mkseg(L.fg, b.g1, Q_FF, 0), mkseg(L.fu, b.g2, Q_FF, 0)}, st);
    g_kid = 6; launch(silu_quant4, dim3(R, Q_FF / 256), 64, st, (const float*)b.g1, (const float*)b.g2, b.fB, b.fsc, Q_FF);
    const int fd_sk = (L.fd.fmt == F_Q80) ? 4 : 3;
    const int fd_nw = 4;
    int tap_idx = -1;
    if (g_taps35) { static const int tl[5] = {5, 19, 33, 47, 61}; for (int t = 0; t < 5; t++) if (l == tl[t]) tap_idx = t; }
    const float* next_nw = (l + 1 < Q_L) ? m.L[l + 1].an : m.onorm;
    if (gemv_sk_raw(R, b.fB, b.fsc, Q_FF, mkseg(L.fd, b.x, H, 1), fd_sk, b.skbuf, st, fd_nw)) {
      sk_norm(fd_sk, next_nw, tap_idx >= 0 ? b.taps_tree : nullptr, tap_idx >= 0 ? tap_idx : 0);
    } else {
      gemv5(R, b.fB, b.fsc, Q_FF, {mkseg(L.fd, b.x, H, 1)}, st);
      if (tap_idx >= 0) { g_kid = 9; launch(copy_tap<Dm>, R, 1024, st, (const float*)b.x, b.taps_tree, tap_idx); }
      norm(next_nw);
    }
  }
  gemv5(R, b.xB, b.xsc, H, {mkseg(m.head, b.logits, m.V, 0)}, st);
  if (b.sp) {
    g_kid = 8; launch(sample_rows<TreeCtl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.tctl, b.out, b.hist, 0, 0);
  } else {
    g_kid = 7; launch(argmax1, dim3(R, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB);
    g_kid = 8; launch(argmax2, R, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0);
  }
  g_kid = 9; launch(tree_walk_path<TreeCtl>, 1, 32, st, (const int*)b.out, (const TreeCtl*)b.tctl, b.pres);
  if (m.nattn) launch(kv_commit_path_dev<Dm>, dim3(R, Q_NKV, m.nattn), Q_HD, st, (const KvTreePtrs*)m.kvptrs, (const TreePathRes*)b.pres, (const TreeCtl*)b.tctl, m.ka());
  if (g_taps35) launch(gather_taps_path_dev<Dm>, dim3(R, 5), 1024, st, (const float*)b.taps_tree, b.taps, (const TreePathRes*)b.pres);
}

struct E35 {
  RopeAux hra{0, 0, nullptr}; int* ovr_dev = nullptr; int cur_delta = 0; bool force_big = false;   // image input: rope delta of the current sequence, per-row (t,h,w) overrides, image prompts always take the big prefill
  void set_ra(int delta, bool use_ovr) { hra.delta = delta; hra.use_ovr = use_ovr; hra.ovr = ovr_dev; CK(cudaMemcpyAsync(b.ra, &hra, sizeof(RopeAux), cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st)); cur_delta = delta; }
  M35 m; B35 b; cudaStream_t st; Ctl* ctl_ring[64]; int ci = 0; Ctl* ch; int seq = 0;   // seq: sequence slot used by non-batched passes (prefill)
  std::map<std::pair<int, int>, cudaGraphExec_t> graphs;
  std::map<std::pair<int, int>, cudaGraphExec_t> tree_graphs;
  std::map<int, cudaGraphExec_t> adapt_tree_graphs;
  std::map<int, cudaGraphExec_t> build8_tree_graphs;
  cudaStream_t st_fold = nullptr; cudaEvent_t ev_fold = nullptr; bool fold_pending = false;
  void init(const M35& mm) {
    m = mm;
    int plo = 0, phi = 0; CK(cudaDeviceGetStreamPriorityRange(&plo, &phi));
    CK(cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, phi));
    CK(cudaStreamCreateWithPriority(&st_fold, cudaStreamNonBlocking, plo));
    CK(cudaEventCreateWithFlags(&ev_fold, cudaEventDisableTiming)); if (m.npages) { pool.init(m.npages, m.nseq, m.maxp); m.pt = pool.d_pt; }
    CK(cudaMalloc(&b.ra, sizeof(RopeAux))); CK(cudaMalloc(&ovr_dev, 3 * 4096 * sizeof(int))); set_ra(0, 0);
    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    F(&b.x, (size_t)MAXR * Q_H); F(&b.qkv, (size_t)MAXR * G_CH); F(&b.z, (size_t)MAXR * G_INNER); F(&b.braw, MAXR * G_HV); F(&b.araw, MAXR * G_HV);
    F(&b.qn, (size_t)MAXR * G_HK * G_D); F(&b.o, (size_t)MAXR * G_HV * G_D); F(&b.qg, (size_t)MAXR * 12288); F(&b.kk, (size_t)MAXR * Q_KVD); F(&b.vv, (size_t)MAXR * Q_KVD);
    F(&b.q, (size_t)MAXR * Q_QD); F(&b.gate, (size_t)MAXR * Q_QD); F(&b.part, (size_t)MAXR * Q_NH * Q_SPL * Q_HD); F(&b.ml, (size_t)MAXR * Q_NH * Q_SPL * 2);
    F(&b.g1, (size_t)MAXR * Q_FF); F(&b.g2, (size_t)MAXR * Q_FF); F(&b.logits, (size_t)MAXR * m.V); F(&b.taps, (size_t)MAXR * 25600); F(&b.taps_tree, (size_t)16 * 25600); F(&b.skbuf, (size_t)4 * MAXR * Q_H); CK(cudaMalloc(&b.tctl, sizeof(TreeCtl))); CK(cudaMemset(b.tctl, 0, sizeof(TreeCtl))); CK(cudaMalloc(&b.pres, sizeof(TreePathRes))); CK(cudaMemset(b.pres, 0, sizeof(TreePathRes)));
    (void)get_sk_buf();
    const size_t KB = 17408;
    CK(cudaMalloc(&b.xB, MAXR * KB)); CK(cudaMalloc(&b.aB, MAXR * KB)); CK(cudaMalloc(&b.fB, MAXR * KB));
    const size_t SB = (MAXR / 8) * (KB / 32) * 8 * sizeof(float2);
    CK(cudaMalloc(&b.xsc, SB)); CK(cudaMalloc(&b.asc, SB)); CK(cudaMalloc(&b.fsc, SB));
    CK(cudaMemset(b.xB, 0, MAXR * KB)); CK(cudaMemset(b.aB, 0, MAXR * KB)); CK(cudaMemset(b.fB, 0, MAXR * KB));
    CK(cudaMemset(b.xsc, 0, SB)); CK(cudaMemset(b.asc, 0, SB)); CK(cudaMemset(b.fsc, 0, SB));
    CK(cudaMalloc(&b.pb, MAXR * NB * sizeof(Best))); CK(cudaMalloc(&b.out, MAXR * 4)); CK(cudaMalloc(&b.hist, (size_t)4 << 20)); CK(cudaMalloc(&b.ctl, sizeof(Ctl))); CK(cudaMemset(b.ctl, 0, sizeof(Ctl)));
    b.sp = nullptr;
    for (int i = 0; i < 64; i++) CK(cudaMallocHost(&ctl_ring[i], sizeof(Ctl)));
    ch = ctl_ring[0]; CK(cudaDeviceSynchronize());
  }
  void enable_sampling(float temp, int top_k, float top_p, unsigned long long seed) {
    SParams h; h.temp = temp; h.top_p = top_p; h.top_k = top_k; h.pad = 0; h.seed = seed;
    SParams* d; CK(cudaMalloc(&d, sizeof(SParams))); CK(cudaMemcpy(d, &h, sizeof(SParams), cudaMemcpyHostToDevice)); b.sp = d;
  }
  // mode: 0 normal (commits GDN state), 1 plain decode (token fed back on device), 8: verify (no GDN state commit)
  cudaGraphExec_t graph(int R, int mode, int spl = Q_SPL) {
    auto key = std::make_pair(R, mode | (spl << 8)); auto it = graphs.find(key); if (it != graphs.end()) return it->second;
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    enqueue35_spl(m, b, R, mode & 7, !(mode & 8), st, (mode & 16) != 0, (mode & 32) != 0, nullptr, 0, spl);
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr));
    graphs[key] = ex; return ex;
  }
  Ctl* next() { ch = ctl_ring[ci++ & 63]; memset(ch, 0, sizeof(Ctl)); return ch; }
  void ctl_consecutive(int pos0, const int* toks, int n) {
    next(); ch->batched = 0; ch->pos0 = pos0; ch->seq0 = seq; ch->nrows = n; for (int i = 0; i < n; i++) ch->tok[i] = toks[i];
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void ctl_plain(int tok, int pos) {
    next(); ch->batched = 1; ch->nrows = 1; ch->tok[0] = tok; ch->pos[0] = pos;
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void wait_fold() {
    if (fold_pending) { CK(cudaStreamWaitEvent(st, ev_fold, 0)); fold_pending = false; }
  }
  template <class BuildFn>
  cudaGraphExec_t graph_tree_build8(int spl, BuildFn&& emit_build8) {
    auto it = build8_tree_graphs.find(spl); if (it != build8_tree_graphs.end()) return it->second;
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    emit_build8();
    enqueue35_tree_spl<8>(m, b, spl, st);
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr));
    build8_tree_graphs[spl] = ex; return ex;
  }
  cudaGraphExec_t graph_tree(int R, int spl = Q_SPL) {
    auto key = std::make_pair(R, spl);
    auto it = tree_graphs.find(key); if (it != tree_graphs.end()) return it->second;
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    if (R == 8) enqueue35_tree_spl<8>(m, b, spl, st);
    else        enqueue35_tree_spl<16>(m, b, spl, st);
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
    enqueue35_tree_spl<16>(m, b, spl, st);
    CK(cudaStreamEndCapture(st, &dummy));
    CK(cudaStreamBeginCaptureToGraph(st, np.conditional.phGraph_out[1], nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
    enqueue35_tree_spl<8>(m, b, spl, st);
    CK(cudaStreamEndCapture(st, &dummy));
    cudaGraphExec_t ex = nullptr;
    CK(cudaGraphInstantiate(&ex, gr, 0));
    CK(cudaGraphDestroy(gr));
    adapt_tree_graphs[spl] = ex;
    return ex;
  }
#endif
  void commit_tree_path(uint64_t path_packed, int pos0, int n) {
    if (m.nattn) launch(kv_commit_path<Dm>, dim3(n, Q_NKV, m.nattn), Q_HD, st, (const KvTreePtrs*)m.kvptrs, path_packed, pos0, seq, m.ka());
    if (g_taps35) launch(gather_taps_path<Dm>, dim3(n, 5), 1024, st, (const float*)b.taps_tree, b.taps, path_packed);
  }
  void fold_path_async(uint64_t path_packed, int n) {
    launch(gdn_fold_state_path<Dm>, dim3(G_HV, 16, m.ngdn), 256, st_fold, (const GdnPtrs*)m.gptrs, path_packed, n, seq);
    launch(gdn_fold_conv_path<Dm>, dim3(G_CH / 256, m.ngdn), 256, st_fold, (const GdnPtrs*)m.gptrs, path_packed, n, seq);
    CK(cudaEventRecord(ev_fold, st_fold));
    fold_pending = true;
  }
  void fold_async(int n) {
    launch(gdn_fold_state_n<Dm>, dim3(G_HV, 16, m.ngdn), 128, st_fold, (const GdnPtrs*)m.gptrs, n, seq);
    launch(gdn_fold_conv_n<Dm>, dim3(G_CH / 256, m.ngdn), 256, st_fold, (const GdnPtrs*)m.gptrs, n, seq);
    CK(cudaEventRecord(ev_fold, st_fold));
    fold_pending = true;
  }
  void run_rows(int pos0, const int* toks, int n, int* out, int mode = 0) {
    wait_fold();
    const int R = bucket(n); ctl_consecutive(pos0, toks, n);
    CK(cudaGraphLaunch(graph(R, mode, nspl_for(pos0 + R)), st));
    CK(cudaMemcpyAsync(out, b.out, R * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
  }
  std::function<int(const std::vector<int>&, std::function<void(int, int)>)> big_prefill;   // large-batch path (set when enabled)
  void ctl_rows(int pos0, int n) { next(); ch->batched = 0; ch->pos0 = pos0; ch->seq0 = seq; ch->nrows = n; CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st)); }
  int prefill_start = 0;       // serve mode: positions [0, prefill_start) are already in the cache (restored prefix); 0 for every CLI mode
  PagePool pool; int kv_extra = 64;      // paged KV: pool of this engine's target cache; kv_extra = positions reserved past the prompt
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
  // B independent sequences decoded together: row r = sequence slot r (token toks[r] at position pos[r]); device-side feedback (graph mode 1|32)
  void ctl_batched(const int* toks, const int* pos, int n) {
    next(); ch->batched = 1; ch->nrows = n; for (int i = 0; i < n; i++) { ch->tok[i] = toks[i]; ch->pos[i] = pos[i]; }
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void reset_state() {      // new sequence: zero recurrent state and conv history (slot e.seq)
    if (fold_pending) { CK(cudaStreamSynchronize(st_fold)); fold_pending = false; }
    set_ra(0, 0);
    for (auto& L : m.L) if (L.lin) { CK(cudaMemset(L.gp.S + (size_t)seq * G_HV * 128 * 128, 0, (size_t)G_HV * 128 * 128 * 4)); CK(cudaMemset(L.gp.convh + (size_t)seq * G_CH * 3, 0, (size_t)G_CH * 3 * 4)); }
    CK(cudaDeviceSynchronize());
  }
  // after a verify pass: fold the first n rows of the tape into the committed recurrent state and conv history
  void fold(int n) {
    CK(cudaMemcpyAsync(&b.ctl->fold_n, &n, 4, cudaMemcpyHostToDevice, st));
    static cudaGraphExec_t fg = nullptr;
    if (!fg) { cudaGraph_t gr; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      launch(gdn_fold_state<Dm>, dim3(G_HV, 16, m.ngdn), 128, st, (const GdnPtrs*)m.gptrs, (const Ctl*)b.ctl);
      launch(gdn_fold_conv<Dm>, dim3(G_CH / 256, m.ngdn), 256, st, (const GdnPtrs*)m.gptrs, (const Ctl*)b.ctl, 0);
      CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&fg, gr, 0)); CK(cudaGraphDestroy(gr)); }
    CK(cudaGraphLaunch(fg, st));
  }
};


