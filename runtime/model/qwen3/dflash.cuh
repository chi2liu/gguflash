#pragma once
struct DFLayer { BMat q, k, v, o, gate, up, down; float *in, *post, *qn, *kn; half *Kc, *Vc, *Kb, *Vb; };
struct DFlash {
  std::vector<DFLayer> L; BMat fc; float *hnorm, *fnorm;
  float *hc, *kc, *vc, *dq, *dk, *dv, *dx, *dgate, *dup;
  uint16_t *tapb, *xb4, *xb12;
  DCtl* dctl; DCtl* ring[64]; int ri = 0; int* dout;
  int maxctx; float eps = 1e-6f, base = 1e6f; int mask_id = 151669;
  std::map<int, cudaGraphExec_t> ctxg; cudaGraphExec_t blkg = nullptr;

  void load(const std::string& prefix, int maxctx_) {
    maxctx = maxctx_;
    FILE* mf = fopen((prefix + ".manifest").c_str(), "r"); if (!mf) { perror("manifest"); exit(1); }
    struct Ent { std::string kind; int N, K; size_t off, nb; };
    std::map<std::string, Ent> ents; char nm[256], kd[8]; int N, K; unsigned long long off, nb;
    while (fscanf(mf, "%255s %7s %d %d %llu %llu", nm, kd, &N, &K, &off, &nb) == 6) ents[nm] = {kd, N, K, (size_t)off, (size_t)nb};
    fclose(mf);
    FILE* bf = fopen((prefix + ".bin").c_str(), "rb"); if (!bf) { perror("bin"); exit(1); }
    auto get = [&](const std::string& name, bool linear) -> void* {
      const Ent& e = ents.at(name); std::vector<char> buf(e.nb);
      fseek(bf, (long)e.off, SEEK_SET); if (fread(buf.data(), 1, e.nb, bf) != e.nb) { fprintf(stderr, "short read %s\n", name.c_str()); exit(1); }
      return dev_upload(buf.data(), e.nb);
    };
    auto lin = [&](const std::string& name) { BMat m; const Ent& e = ents.at(name); m.N = e.N; m.K = e.K; m.w = (uint4*)get(name, true); return m; };
    auto vec = [&](const std::string& name) { return (float*)get(name, false); };
    for (int l = 0; l < 5; l++) {
      std::string p = "layers." + std::to_string(l) + ".";
      DFLayer d;
      d.q = lin(p + "self_attn.q_proj.weight"); d.k = lin(p + "self_attn.k_proj.weight"); d.v = lin(p + "self_attn.v_proj.weight"); d.o = lin(p + "self_attn.o_proj.weight");
      d.gate = lin(p + "mlp.gate_proj.weight"); d.up = lin(p + "mlp.up_proj.weight"); d.down = lin(p + "mlp.down_proj.weight");
      d.in = vec(p + "input_layernorm.weight"); d.post = vec(p + "post_attention_layernorm.weight"); d.qn = vec(p + "self_attn.q_norm.weight"); d.kn = vec(p + "self_attn.k_norm.weight");
      size_t kv = (size_t)8 * maxctx * HD * sizeof(half);
      CK(cudaMalloc(&d.Kc, kv)); CK(cudaMalloc(&d.Vc, kv)); CK(cudaMalloc(&d.Kb, 8 * 16 * HD * 2)); CK(cudaMalloc(&d.Vb, 8 * 16 * HD * 2));
      L.push_back(d);
    }
    fc = lin("fc.weight"); hnorm = vec("hidden_norm.weight"); fnorm = vec("norm.weight");
    fclose(bf);
    CK(cudaMalloc(&hc, MAXR * 4096 * 4)); CK(cudaMalloc(&kc, MAXR * 1024 * 4)); CK(cudaMalloc(&vc, MAXR * 1024 * 4));
    CK(cudaMalloc(&dq, 16 * 4096 * 4)); CK(cudaMalloc(&dk, 16 * 1024 * 4)); CK(cudaMalloc(&dv, 16 * 1024 * 4)); CK(cudaMalloc(&dx, 16 * 4096 * 4));
    CK(cudaMalloc(&dgate, 16 * 12288 * 4)); CK(cudaMalloc(&dup, 16 * 12288 * 4));
    CK(cudaMalloc(&tapb, (size_t)8 * 1280 * 32 * 8)); CK(cudaMalloc(&xb4, (size_t)8 * 256 * 32 * 8)); CK(cudaMalloc(&xb12, (size_t)8 * 768 * 32 * 8));
    CK(cudaMemset(tapb, 0, (size_t)8 * 1280 * 32 * 8)); CK(cudaMemset(xb4, 0, (size_t)8 * 256 * 32 * 8)); CK(cudaMemset(xb12, 0, (size_t)8 * 768 * 32 * 8));
    CK(cudaMalloc(&dctl, sizeof(DCtl))); CK(cudaMalloc(&dout, 16 * 4)); CK(cudaMemset(dctl, 0, sizeof(DCtl)));
    for (int i = 0; i < 64; i++) CK(cudaMallocHost(&ring[i], sizeof(DCtl)));
    CK(cudaDeviceSynchronize());
  }
  void set_ctl(cudaStream_t st, int ctx_pos0, int c, int start, int nctx, int anchor) {
    DCtl* h = ring[ri++ & 63]; h->ctx_pos0 = ctx_pos0; h->c = c; h->start = start; h->nctx = nctx;
    h->tok[0] = anchor; for (int i = 1; i < 16; i++) h->tok[i] = mask_id;
    CK(cudaMemcpyAsync(dctl, h, sizeof(DCtl), cudaMemcpyHostToDevice, st));
  }
  // ctx update: fold the taps of rows [0,c) (positions ctx_pos0..) into the draft's context K/V cache
  void enqueue_ctx(Engine& e, int cb, cudaStream_t st) {
    launch(tap_bfrag, dim3(cb, 20), 1024, st, (const float*)e.b.taps, tapb);
    gemvb(cb, tapb, 20480, {bseg(fc, hc, 4096, 0)}, st);
    g_kid = 9; launch(rms_bfrag, cb, 1024, st, (const float*)hc, (const float*)hnorm, xb4, eps);
    for (int l = 0; l < 5; l++) {
      gemvb(cb, xb4, 4096, {bseg(L[l].k, kc, 1024, 0), bseg(L[l].v, vc, 1024, 0)}, st);
      g_kid = 9; launch(dctx_store, dim3(cb, 16), 128, st, (const float*)kc, (const float*)vc, (const float*)L[l].kn, L[l].Kc, L[l].Vc, (const DCtl*)dctl, maxctx, base, eps);
    }
  }
  void enqueue_block(Engine& e, cudaStream_t st) {
    const Model& m = e.m; const Bufs& b = e.b;
    g_kid = 9; if (m.emb_fmt == F_Q4K) launch(embed_toks_q4k, 16, 256, st, (const uint8_t*)m.emb, (const DCtl*)dctl, dx, 4096); else launch(embed_toks_q6k, 16, 256, st, (const uint8_t*)m.emb, (const DCtl*)dctl, dx, 4096);
    for (int l = 0; l < 5; l++) {
      DFLayer& d = L[l];
      g_kid = 9; launch(rms_bfrag, 16, 1024, st, (const float*)dx, (const float*)d.in, xb4, eps);
      gemvb(16, xb4, 4096, {bseg(d.q, dq, 4096, 0), bseg(d.k, dk, 1024, 0), bseg(d.v, dv, 1024, 0)}, st);
      g_kid = 9; launch(dblk_qkrope, dim3(16, 48), 128, st, dq, (const float*)dk, (const float*)dv, (const float*)d.qn, (const float*)d.kn, d.Kb, d.Vb, (const DCtl*)dctl, base, eps);
      g_kid = 9; launch(dattn_split, dim3(NSPL, 8, 16), 128, st, (const float*)dq, (const half*)d.Kc, (const half*)d.Vc, (const half*)d.Kb, (const half*)d.Vb, b.part, b.ml, (const DCtl*)dctl, maxctx);
      g_kid = 9; launch(dattn_combine_bf, dim3(32, 16), 128, st, (const float*)b.part, (const float*)b.ml, xb4, (const DCtl*)dctl);
      gemvb(16, xb4, 4096, {bseg(d.o, dx, 4096, 1)}, st);
      g_kid = 9; launch(rms_bfrag, 16, 1024, st, (const float*)dx, (const float*)d.post, xb4, eps);
      gemvb(16, xb4, 4096, {bseg(d.gate, dgate, 12288, 0), bseg(d.up, dup, 12288, 0)}, st);
      g_kid = 9; launch(silu_bfrag, dim3(16, 96), 128, st, (const float*)dgate, (const float*)dup, xb12);
      gemvb(16, xb12, 12288, {bseg(d.down, dx, 4096, 1)}, st);
    }
    g_kid = 1; launch(rmsnorm_quant<4>, 16, 1024, st, (const float*)dx, (const float*)fnorm, b.xB, b.xsc, eps);
    gemv(16, b.xB, b.xsc, 4096, {mkseg(m.head, b.logits, m.V, 0)}, st);
    g_kid = 7; launch(argmax1, dim3(16, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB);
    g_kid = 8; launch(argmax2, 16, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0);
    g_kid = 9; launch(dflash_finish, 1, 32, st, (const int*)b.out, b.ctl, dout);
  }
  cudaGraphExec_t make(std::function<void()> fn, cudaStream_t st) {
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal)); fn();
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr)); return ex;
  }
  void ctx_update(Engine& e, int ctx_pos0, int c) {
    set_ctl(e.st, ctx_pos0, c, 0, 0, 0);
    int cb = bucket(c);
    if (!ctxg.count(cb)) ctxg[cb] = make([&] { enqueue_ctx(e, cb, e.st); }, e.st);
    CK(cudaGraphLaunch(ctxg[cb], e.st));
  }
  void run_block(Engine& e, int start, int anchor) {
    set_ctl(e.st, 0, 0, start, start, anchor);
    if (!blkg) blkg = make([&] { enqueue_block(e, e.st); }, e.st);
    CK(cudaGraphLaunch(blkg, e.st));
  }
};


// ================================================================== large-batch prefill (Qwen3-8B): dequantize each matrix to fp16, cuBLAS GEMMs, flash attention
struct PF8 {
  int RB = 1024; cublasHandle_t cb;
  half *W, *xh, *ah, *fh; float *x, *q, *k, *v, *g1, *g2, *taps; int* toks;
  void init(int rb) {
    RB = rb; CB(cublasCreate(&cb)); const size_t R = RB;
    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    auto H = [&](half** p, size_t n) { CK(cudaMalloc(p, n * 2)); CK(cudaMemset(*p, 0, n * 2)); };
    H(&W, (size_t)12288 * 4096); H(&xh, R * 4096); H(&ah, R * 4096); H(&fh, R * 12288);
    F(&x, R * 4096); F(&q, R * 4096); F(&k, R * 1024); F(&v, R * 1024); F(&g1, R * 12288); F(&g2, R * 12288); F(&taps, R * 20480); CK(cudaMalloc(&toks, R * 4)); CK(cudaDeviceSynchronize());
  }
  void gemm(Engine& e, const Mat& m, const half* X, float* Y, int ldo, int R, bool add) {
    dequant_half(m, W, e.st); const float one = 1.f, zero = 0.f;
    CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.N, R, m.K, &one, W, CUDA_R_16F, m.K, X, CUDA_R_16F, m.K, add ? &one : &zero, Y, CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  void forward(Engine& e, int seq, int pos0, const int* th, int R) {
    const Model& m = e.m; const int saved_pdl = g_pdl; g_pdl = 0;
    CB(cublasSetStream(cb, e.st));
    CK(cudaMemcpyAsync(toks, th, (size_t)R * 4, cudaMemcpyHostToDevice, e.st)); e.ctl_rows(seq, pos0, R);
    if (m.emb_fmt == F_Q4K) launch(embed_q4k_tok, R, 256, e.st, (const uint8_t*)m.emb, (const int*)toks, x, 4096); else launch(embed_q6k_tok, R, 256, e.st, (const uint8_t*)m.emb, (const int*)toks, x, 4096);
    for (int l = 0; l < m.L; l++) {
      const Layer& L = m.layers[l];
      launch(rms_half4, R, 1024, e.st, (const float*)x, (const float*)L.an, xh, m.eps);
      gemm(e, L.q, xh, q, 4096, R, false); gemm(e, L.k, xh, k, 1024, R, false); gemm(e, L.v, xh, v, 1024, R, false);
      if (m.kvq8) launch(qkrope_q8<Ctl>, dim3(R, 48), 128, e.st, q, (const float*)k, (const float*)v, (const float*)L.qn, (const float*)L.kn, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, (const Ctl*)e.b.ctl, m.ka(), m.base, m.eps, m.NH, m.NKV); else launch(qkrope_kernel<Ctl>, dim3(R, 48), 128, e.st, q, (const float*)k, (const float*)v, (const float*)L.qn, (const float*)L.kn, L.Kc, L.Vc, (const Ctl*)e.b.ctl, m.ka(), m.base, m.eps, m.NH, m.NKV);
      if (m.kvq8) attn_flash8<true><<<dim3((R + 15) / 16, 8), 128, 2 * 32 * 136 * 2, e.st>>>((const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, ah, seq, pos0, R, m.ka()); else attn_flash8<false><<<dim3((R + 15) / 16, 8), 128, 2 * 32 * 136 * 2, e.st>>>((const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, ah, seq, pos0, R, m.ka());
      gemm(e, L.o, ah, x, 4096, R, true);
      launch(rms_half4, R, 1024, e.st, (const float*)x, (const float*)L.fn, xh, m.eps);
      gemm(e, L.gate, xh, g1, 12288, R, false); gemm(e, L.up, xh, g2, 12288, R, false);
      launch(silu_half12, dim3(R, 48), 256, e.st, (const float*)g1, (const float*)g2, fh);
      gemm(e, L.down, fh, x, 4096, R, true);
      if (g_taps) { static const int tl[5] = {1, 9, 17, 25, 33}; for (int t = 0; t < 5; t++) if (l == tl[t]) launch(copy_tap, R, 1024, e.st, (const float*)x, taps, t); }
    }
    g_pdl = saved_pdl;
  }
  int head_token(Engine& e, int seq, int R, int pos0) {
    const Model& m = e.m; const Bufs& b = e.b; const int saved_pdl = g_pdl; g_pdl = 0;
    launch(copy_row4096, 1, 1024, e.st, (const float*)x, R - 1, b.x); e.ctl_rows(seq, pos0 + R - 1, 1);
    launch(rmsnorm_quant<4>, 1, 1024, e.st, (const float*)b.x, (const float*)m.onorm, b.xB, b.xsc, m.eps);
    gemv(1, b.xB, b.xsc, 4096, {mkseg(m.head, b.logits, m.V, 0)}, e.st);
    if (b.sp) launch(sample_rows<Ctl>, 1, 1024, e.st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.ctl, b.out, b.hist, 0, 0);
    else { launch(argmax1, dim3(1, NB), 256, e.st, (const float*)b.logits, m.V, b.pb, NB); launch(argmax2, 1, 32, e.st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0); }
    int out; CK(cudaMemcpyAsync(&out, b.out, 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st)); g_pdl = saved_pdl; return out;
  }
};

