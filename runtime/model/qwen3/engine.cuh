#pragma once
// lc != nullptr: lanes pass (rows of several sequences packed; engine/lanes.cuh)
static void enqueue_forward_spl(const Model& m, const Bufs& b, int R, int mode, cudaStream_t st, const LCtl* lc, int spl) {
  const int H = m.H, QD = m.QD, KVD = m.KVD, FFN = m.FF;
  float* skbuf = get_sk_buf(st);
  g_kid = 0;
  if (m.emb_fmt == F_Q4K) launch(embed_q4k, R, 256, st, (const uint8_t*)m.emb, (const Ctl*)b.ctl, b.x, H); else launch(embed_q6k, R, 256, st, (const uint8_t*)m.emb, (const Ctl*)b.ctl, b.x, H);
  auto norm = [&](const float* w) { g_kid = 1; if (H == 4096) launch(rmsnorm_quant<4>, R, 1024, st, (const float*)b.x, w, b.xB, b.xsc, m.eps); else launch(rmsnorm_quant<1>, R, 1024, st, (const float*)b.x, w, b.xB, b.xsc, m.eps); };
  norm(m.layers[0].an);
  for (int l = 0; l < m.L; l++) {
    const Layer& L = m.layers[l];
    gemv(R, b.xB, b.xsc, H, {mkseg(L.q, b.q, QD, 0), mkseg(L.k, b.k, KVD, 0), mkseg(L.v, b.v, KVD, 0)}, st);
    if (lc) {
    g_kid = 3; if (m.kvq8) launch(qkrope_q8<LCtl>, dim3(R, m.NH + 2 * m.NKV), 128, st, b.q, (const float*)b.k, (const float*)b.v, (const float*)L.qn, (const float*)L.kn, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, lc, m.ka(), m.base, m.eps, m.NH, m.NKV); else launch(qkrope_kernel<LCtl>, dim3(R, m.NH + 2 * m.NKV), 128, st, b.q, (const float*)b.k, (const float*)b.v, (const float*)L.qn, (const float*)L.kn, L.Kc, L.Vc, lc, m.ka(), m.base, m.eps, m.NH, m.NKV);
    g_kid = 4;
    if (m.G == 4) { if (m.kvq8) launch(attn_split_q8<4, LCtl>, dim3(spl, m.NKV, R), 128, st, (const float*)b.q, (const int8_t*)L.Kc, (const int8_t*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, lc, m.ka(), m.NH, m.NKV); else launch(attn_split<4, LCtl>, dim3(spl, m.NKV, R), 128, st, (const float*)b.q, (const half*)L.Kc, (const half*)L.Vc, b.part, b.ml, lc, m.ka(), m.NH, m.NKV); }
    else { if (m.kvq8) launch(attn_split_q8<2, LCtl>, dim3(spl, m.NKV, R), 128, st, (const float*)b.q, (const int8_t*)L.Kc, (const int8_t*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, lc, m.ka(), m.NH, m.NKV); else launch(attn_split<2, LCtl>, dim3(spl, m.NKV, R), 128, st, (const float*)b.q, (const half*)L.Kc, (const half*)L.Vc, b.part, b.ml, lc, m.ka(), m.NH, m.NKV); }
    g_kid = 5; launch(attn_combine<LCtl>, dim3(m.NH, R), 128, st, (const float*)b.part, (const float*)b.ml, b.aB, b.asc, lc, m.NH);
    } else {
    g_kid = 3; if (m.kvq8) launch(qkrope_q8<Ctl>, dim3(R, m.NH + 2 * m.NKV), 128, st, b.q, (const float*)b.k, (const float*)b.v, (const float*)L.qn, (const float*)L.kn, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, (const Ctl*)b.ctl, m.ka(), m.base, m.eps, m.NH, m.NKV); else launch(qkrope_kernel<Ctl>, dim3(R, m.NH + 2 * m.NKV), 128, st, b.q, (const float*)b.k, (const float*)b.v, (const float*)L.qn, (const float*)L.kn, L.Kc, L.Vc, (const Ctl*)b.ctl, m.ka(), m.base, m.eps, m.NH, m.NKV);
    g_kid = 4;
    if (m.G == 4) { if (m.kvq8) launch(attn_split_q8<4>, dim3(spl, m.NKV, R), 128, st, (const float*)b.q, (const int8_t*)L.Kc, (const int8_t*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, (const Ctl*)b.ctl, m.ka(), m.NH, m.NKV); else launch(attn_split<4>, dim3(spl, m.NKV, R), 128, st, (const float*)b.q, (const half*)L.Kc, (const half*)L.Vc, b.part, b.ml, (const Ctl*)b.ctl, m.ka(), m.NH, m.NKV); }
    else { if (m.kvq8) launch(attn_split_q8<2>, dim3(spl, m.NKV, R), 128, st, (const float*)b.q, (const int8_t*)L.Kc, (const int8_t*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, (const Ctl*)b.ctl, m.ka(), m.NH, m.NKV); else launch(attn_split<2>, dim3(spl, m.NKV, R), 128, st, (const float*)b.q, (const half*)L.Kc, (const half*)L.Vc, b.part, b.ml, (const Ctl*)b.ctl, m.ka(), m.NH, m.NKV); }
    g_kid = 5; launch(attn_combine<Ctl>, dim3(m.NH, R), 128, st, (const float*)b.part, (const float*)b.ml, b.aB, b.asc, (const Ctl*)b.ctl, m.NH);
    }
    if (H == 4096 && skbuf && gemv_sk_raw(R, b.aB, b.asc, QD, mkseg(L.o, b.x, H, 1), 2, skbuf, st, 4)) {
      g_kid = 1; launch(sk_add_rmsnorm_quant<4, 2>, R, 512, st, b.x, (const float*)skbuf, (const float*)L.fn, b.xB, b.xsc, m.eps, R, (float*)nullptr, 0);
    } else {
      gemv(R, b.aB, b.asc, QD, {mkseg(L.o, b.x, H, 1)}, st);
      norm(L.fn);
    }
    gemv(R, b.xB, b.xsc, H, {mkseg(L.gate, b.gate, FFN, 0), mkseg(L.up, b.up, FFN, 0)}, st);
    g_kid = 6; launch(silu_quant, dim3(R, FFN / 128), 128, st, (const float*)b.gate, (const float*)b.up, b.fB, b.fsc, FFN);
    int tap_idx = -1;
    if (g_taps) { static const int tl[5] = {1, 9, 17, 25, 33}; for (int t = 0; t < 5; t++) if (l == tl[t]) tap_idx = t; }
    const float* next_nw = (l + 1 < m.L) ? m.layers[l + 1].an : m.onorm;
    if (H == 4096 && FFN == 12288 && skbuf && gemv_sk_raw(R, b.fB, b.fsc, FFN, mkseg(L.down, b.x, H, 1), 3, skbuf, st, 4)) {
      g_kid = 1; launch(sk_add_rmsnorm_quant<4, 3>, R, 512, st, b.x, (const float*)skbuf, next_nw, b.xB, b.xsc, m.eps, R, tap_idx >= 0 ? b.taps : (float*)nullptr, tap_idx >= 0 ? tap_idx : 0);
    } else {
      gemv(R, b.fB, b.fsc, FFN, {mkseg(L.down, b.x, H, 1)}, st);
      if (tap_idx >= 0) { g_kid = 9; launch(copy_tap, R, 1024, st, (const float*)b.x, b.taps, tap_idx); }
      norm(next_nw);
    }
  }
  gemv(R, b.xB, b.xsc, H, {mkseg(m.head, b.logits, m.V, 0)}, st);
  if (b.sp && lc) { g_kid = 8; launch(sample_rows<LCtl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, (LCtl*)lc, b.out, b.hist, 0, 0); return; }
  if (b.sp) { g_kid = 8; launch(sample_rows<Ctl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.ctl, b.out, b.hist, mode, 0); return; }
  g_kid = 7; launch(argmax1, dim3(R, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB);
  g_kid = 8; launch(argmax2, R, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, mode);
}
static void enqueue_forward(const Model& m, const Bufs& b, int R, int mode, cudaStream_t st, const LCtl* lc = nullptr) {
  enqueue_forward_spl(m, b, R, mode, st, lc, NSPL);
}

struct Engine {
  Model m; Bufs b; cudaStream_t st;
  std::map<std::pair<int, int>, cudaGraphExec_t> graphs;
  Ctl* ctl_ring[64]; int ctl_i = 0; Ctl* ctl_h;
  Ctl* next_ctl() { ctl_h = ctl_ring[ctl_i++ & 63]; return ctl_h; }
  void init(const Model& mm, cudaStream_t ext = nullptr) {
    m = mm; if (m.npages) { pool.init(m.npages, m.seqs, m.maxp); m.pt = pool.d_pt; }
    if (ext) st = ext; else CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int HID = m.H, QD = m.QD, KVD = m.KVD, FFN = m.FF;
    (void)get_sk_buf();
    CK(cudaMalloc(&b.x, MAXR * HID * 4)); CK(cudaMalloc(&b.q, MAXR * QD * 4));
    CK(cudaMalloc(&b.k, MAXR * KVD * 4)); CK(cudaMalloc(&b.v, MAXR * KVD * 4));
    CK(cudaMalloc(&b.gate, (size_t)MAXR * FFN * 4)); CK(cudaMalloc(&b.up, (size_t)MAXR * FFN * 4));
    CK(cudaMalloc(&b.logits, (size_t)MAXR * m.V * 4));
    CK(cudaMalloc(&b.part, (size_t)MAXR * m.NH * NSPL * HD * 4)); CK(cudaMalloc(&b.ml, (size_t)MAXR * m.NH * NSPL * 2 * 4));
    CK(cudaMalloc(&b.xB, MAXR * HID)); CK(cudaMalloc(&b.xsc, (MAXR / 8) * (HID / 32) * 8 * sizeof(float2)));
    CK(cudaMalloc(&b.aB, MAXR * QD)); CK(cudaMalloc(&b.asc, (MAXR / 8) * (QD / 32) * 8 * sizeof(float2)));
    CK(cudaMalloc(&b.fB, (size_t)MAXR * FFN)); CK(cudaMalloc(&b.fsc, (MAXR / 8) * (size_t)(FFN / 32) * 8 * sizeof(float2)));
    CK(cudaMemset(b.xB, 0, MAXR * HID)); CK(cudaMemset(b.xsc, 0, (MAXR / 8) * (HID / 32) * 8 * sizeof(float2)));
    CK(cudaMemset(b.aB, 0, MAXR * QD)); CK(cudaMemset(b.asc, 0, (MAXR / 8) * (QD / 32) * 8 * sizeof(float2)));
    CK(cudaMemset(b.fB, 0, (size_t)MAXR * FFN)); CK(cudaMemset(b.fsc, 0, (MAXR / 8) * (size_t)(FFN / 32) * 8 * sizeof(float2)));
    CK(cudaMalloc(&b.taps, (size_t)MAXR * 20480 * 4)); CK(cudaMemset(b.taps, 0, (size_t)MAXR * 20480 * 4));
    b.sp = nullptr;
    CK(cudaMalloc(&b.pb, MAXR * NB * sizeof(Best))); CK(cudaMalloc(&b.out, MAXR * 4));
    CK(cudaMalloc(&b.hist, (size_t)4 << 20)); CK(cudaMalloc(&b.ctl, sizeof(Ctl)));
    CK(cudaMemset(b.ctl, 0, sizeof(Ctl)));
    for (int i = 0; i < 64; i++) CK(cudaMallocHost(&ctl_ring[i], sizeof(Ctl)));
    ctl_h = ctl_ring[0];
    CK(cudaDeviceSynchronize());
  }
  void enable_sampling(float temp, int top_k, float top_p, unsigned long long seed) {   // before any graph is built
    SParams h; h.temp = temp; h.top_p = top_p; h.top_k = top_k; h.pad = 0; h.seed = seed;
    SParams* d; CK(cudaMalloc(&d, sizeof(SParams))); CK(cudaMemcpy(d, &h, sizeof(SParams), cudaMemcpyHostToDevice)); b.sp = d;
  }
  cudaGraphExec_t graph(int R, int plain, int spl = NSPL) {
    auto key = std::make_pair(R, plain | (spl << 8));
    auto it = graphs.find(key); if (it != graphs.end()) return it->second;
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    enqueue_forward_spl(m, b, R, plain, st, nullptr, spl);
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&ex, gr, 0));
    CK(cudaGraphDestroy(gr));
    graphs[key] = ex; return ex;
  }
  void ctl_consecutive(int seq, int pos0, const int* toks, int n) {
    next_ctl(); memset(ctl_h, 0, sizeof(Ctl)); ctl_h->batched = 0; ctl_h->pos0 = pos0; ctl_h->seq0 = seq; ctl_h->nrows = n;
    for (int i = 0; i < n; i++) ctl_h->tok[i] = toks[i];
    CK(cudaMemcpyAsync(b.ctl, ctl_h, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void ctl_batched(const int* toks, const int* pos, int n) {
    next_ctl(); memset(ctl_h, 0, sizeof(Ctl)); ctl_h->batched = 1; ctl_h->nrows = n;
    for (int i = 0; i < n; i++) { ctl_h->tok[i] = toks[i]; ctl_h->pos[i] = pos[i]; }
    CK(cudaMemcpyAsync(b.ctl, ctl_h, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void run_rows(int seq, int pos0, const int* toks, int n, int* out) {
    int R = bucket(n);
    ctl_consecutive(seq, pos0, toks, n);
    CK(cudaGraphLaunch(graph(R, 0, nspl_for(pos0 + R)), st));
    CK(cudaMemcpyAsync(out, b.out, R * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
  }
  std::function<int(int, const std::vector<int>&, std::function<void(int, int)>)> big_prefill;   // large-batch path (Qwen3-8B)
  void ctl_rows(int seq, int pos0, int n) { next_ctl(); memset(ctl_h, 0, sizeof(Ctl)); ctl_h->batched = 0; ctl_h->pos0 = pos0; ctl_h->seq0 = seq; ctl_h->nrows = n; CK(cudaMemcpyAsync(b.ctl, ctl_h, sizeof(Ctl), cudaMemcpyHostToDevice, st)); }
  int prefill_start = 0;       // serve mode: positions [0, prefill_start) are already cached; 0 in every CLI mode
  PagePool pool; int kv_extra = 64;      // paged KV: pool of this engine's target cache; kv_extra = positions reserved past the prompt
  void kv_begin(int slot, int ntok) { if (m.pt) { pool.release(st, slot); pool.ensure(st, slot, ntok); } }
  int prefill(int seq, const std::vector<int>& prompt, std::function<void(int, int)> on_chunk = nullptr) {
    if (m.pt) { if (prefill_start == 0) pool.release(st, seq); pool.ensure(st, seq, (int)prompt.size() + kv_extra); }
    if (big_prefill && (int)prompt.size() - prefill_start >= 128) return big_prefill(seq, prompt, on_chunk);
    return prefill_small(seq, prompt, on_chunk, prefill_start);
  }
  int prefill_small(int seq, const std::vector<int>& prompt, std::function<void(int, int)> on_chunk, int start) {
    int pos = start, last = -1; int n = (int)prompt.size();
    while (pos < n) {
      int c = std::min(PREFILL_CHUNK, n - pos); int out[MAXR];
      run_rows(seq, pos, &prompt[pos], c, out);
      if (on_chunk) on_chunk(pos, c);
      last = out[c - 1]; pos += c;
    }
    return last;
  }
};


