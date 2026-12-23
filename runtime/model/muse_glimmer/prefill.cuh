#pragma once
// Large-batch prefill for Muse-Glimmer-1.5-30B: dequantizes weights to fp16 per layer and runs cuBLAS GEMMs.
struct PFMuse {
  const float* img_emb = nullptr; const int* rowmap_h = nullptr; const int* ovr_h = nullptr; int* rowmap_d = nullptr;
  int RB = 2048; cublasHandle_t cb;
  half *W, *xh, *ah, *fh;
  float *x, *sub, *qraw, *kk, *vv, *q, *gate, *part, *ml, *g1, *g2, *taps;
  int* toks;

  void init(int rb) {
    RB = rb; CB(cublasCreate(&cb));
    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    auto H = [&](half** p, size_t n) { CK(cudaMalloc(p, n * 2)); CK(cudaMemset(*p, 0, n * 2)); };
    const size_t R = RB;
    H(&W, (size_t)M_FF * M_H); H(&xh, R * M_H); H(&ah, R * M_QD); H(&fh, R * M_FF);
    F(&x, R * M_H); F(&sub, R * M_H);
    F(&qraw, R * M_QD); F(&kk, R * M_KVD); F(&vv, R * M_KVD); F(&q, R * M_QD); F(&gate, R * M_QD);
    F(&part, R * M_NH * M_SPL * M_HD); F(&ml, R * M_NH * M_SPL * 2);
    F(&g1, R * M_FF); F(&g2, R * M_FF); F(&taps, R * M_TAPW);
    CK(cudaMalloc(&toks, R * 4)); CK(cudaMalloc(&rowmap_d, R * 4)); CK(cudaDeviceSynchronize());
  }

  void gemm(EMuse& e, const Mat& m, const half* X, float* Y, int ldo, int R, bool add) {
    dequant_half(m, W, e.st);
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.N, R, m.K, &one, W, CUDA_R_16F, m.K, X, CUDA_R_16F, m.K, add ? &one : &zero, Y, CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  void forward(EMuse& e, int pos0, const int* th, int R) {
    const MMuse& m = e.m; const int saved_pdl = g_pdl; g_pdl = 0;
    CB(cublasSetStream(cb, e.st));
    CK(cudaMemcpyAsync(toks, th, (size_t)R * 4, cudaMemcpyHostToDevice, e.st)); e.ctl_rows(pos0, R);
    launch(embed_q4k_tok, R, 256, e.st, (const uint8_t*)m.emb, (const int*)toks, x, M_H);
    if (rowmap_h) {
      CK(cudaMemcpyAsync(rowmap_d, rowmap_h, (size_t)R * 4, cudaMemcpyHostToDevice, e.st));
      launch(scatter_rows, R, 256, e.st, x, img_emb, (const int*)rowmap_d, M_H);
    }
    if (ovr_h) { CK(cudaMemcpyAsync(e.ovr_dev, ovr_h, (size_t)R * 12, cudaMemcpyHostToDevice, e.st)); e.set_ra(0, 1); }
    // Both text embeddings and replaced image rows pass unweighted RMSNorm before layer 0
    launch(muse_rms_unweighted_inplace, R, 1024, e.st, x, m.eps);

    for (int l = 0; l < M_L; l++) {
      const LMuse& L = m.L[l];
      const int sl = L.slide ? 1 : 0;
      launch(muse_rms_half, R, 1024, e.st, (const float*)x, (const float*)L.an, xh, m.eps);
      gemm(e, L.q, xh, qraw, M_QD, R, false);
      gemm(e, L.k, xh, kk, M_KVD, R, false);
      gemm(e, L.v, xh, vv, M_KVD, R, false);
      gemm(e, L.gate, xh, gate, M_QD, R, false);

      if (m.kvq8) launch(muse_qkrope<Ctl, true>, dim3(R, M_NH + 2 * M_NKV), 128, e.st, (const float*)qraw, (const float*)kk, (const float*)vv, (const float*)L.qn, (const float*)L.kn, q, L.Kc, L.Vc, L.Ksc, L.Vsc, (const Ctl*)e.b.ctl, m.ka(), m.base, m.eps, sl, (const RopeAux*)e.b.ra);
      else launch(muse_qkrope<Ctl, false>, dim3(R, M_NH + 2 * M_NKV), 128, e.st, (const float*)qraw, (const float*)kk, (const float*)vv, (const float*)L.qn, (const float*)L.kn, q, L.Kc, L.Vc, L.Ksc, L.Vsc, (const Ctl*)e.b.ctl, m.ka(), m.base, m.eps, sl, (const RopeAux*)e.b.ra);

      if (!getenv("GGUFLASH_NOFLASH")) {
        if (m.kvq8) muse_attn_flash<true><<<dim3((R + 15) / 16, M_NKV), 512, 2 * 32 * 136 * 2, e.st>>>((const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const float*)gate, ah, e.seq, pos0, R, m.ka(), sl);
        else muse_attn_flash<false><<<dim3((R + 15) / 16, M_NKV), 512, 2 * 32 * 136 * 2, e.st>>>((const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const float*)gate, ah, e.seq, pos0, R, m.ka(), sl);
      } else {
        if (m.kvq8) launch(muse_attn_split<Ctl, true>, dim3(M_SPL, M_NKV, (R + 3) / 4), 128, e.st, (const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, part, ml, (const Ctl*)e.b.ctl, m.ka(), sl, R);
        else launch(muse_attn_split<Ctl, false>, dim3(M_SPL, M_NKV, (R + 3) / 4), 128, e.st, (const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, part, ml, (const Ctl*)e.b.ctl, m.ka(), sl, R);
        launch(muse_attn_combine_h, dim3(M_NH, R), 128, e.st, (const float*)part, (const float*)ml, (const float*)gate, ah, (const Ctl*)e.b.ctl, sl);
      }
      gemm(e, L.o, ah, sub, M_H, R, false);
      launch(muse_post_rms_add, R, 1024, e.st, x, (const float*)sub, (const float*)L.pan, m.post_eps);

      launch(muse_rms_half, R, 1024, e.st, (const float*)x, (const float*)L.fn, xh, m.eps);
      gemm(e, L.fg, xh, g1, M_FF, R, false);
      gemm(e, L.fu, xh, g2, M_FF, R, false);
      launch(muse_silu_half, dim3(R, M_FF / 256), 256, e.st, (const float*)g1, (const float*)g2, fh);
      gemm(e, L.fd, fh, sub, M_H, R, false);
      launch(muse_post_rms_add, R, 1024, e.st, x, (const float*)sub, (const float*)L.pfn, m.post_eps);

      if (g_taps_muse) {
        static const int tl[5] = {1, 13, 25, 37, 49};
        for (int t = 0; t < 5; t++) if (l == tl[t]) launch(copy_tap<Dm>, R, 1024, e.st, (const float*)x, taps, t);
      }
    }
    g_pdl = saved_pdl;
  }

  int head_token(EMuse& e, int R, int pos0) {
    const MMuse& m = e.m; const BMuse& b = e.b; const int saved_pdl = g_pdl; g_pdl = 0;
    launch(copy_row<Dm>, 1, 1024, e.st, (const float*)x, R - 1, b.x);
    e.ctl_rows(pos0 + R - 1, 1);
    launch(rmsnorm_quant_n<26, 8>, 1, 26 * 32, e.st, (const float*)b.x, (const float*)m.onorm, b.xB, b.xsc, m.eps);
    gemv(1, b.xB, b.xsc, M_H, {mkseg(m.head, b.logits, m.V, 0)}, e.st);
    launch(scale_softcap_logits, (unsigned)((m.V + 255) / 256), 256, e.st, b.logits, (size_t)m.V, m.logit_scale, m.softcap);
    if (b.sp) launch(sample_rows<Ctl>, 1, 1024, e.st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.ctl, b.out, b.hist, 0, 0);
    else { launch(argmax1, dim3(1, NB), 256, e.st, (const float*)b.logits, m.V, b.pb, NB); launch(argmax2, 1, 32, e.st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0); }
    int out; CK(cudaMemcpyAsync(&out, b.out, 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st));
    g_pdl = saved_pdl; return out;
  }
};
