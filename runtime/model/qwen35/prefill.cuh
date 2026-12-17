#pragma once
// ================================================================== large-batch prefill: dequantize each matrix to fp16 and use cuBLAS for the GEMMs
#include "cuda/kernels/prefill/chunk_gdn.cuh"
struct PF35 {
  const float* img_emb = nullptr; const int* rowmap_h = nullptr; const int* ovr_h = nullptr; int* rowmap_d = nullptr;   // image input: per-row source row in img_emb (or -1) and per-row (t,h,w) rope positions
  int RB = 512; cublasHandle_t cb;
  half *W, *xh, *ah, *fh; float *x, *qkv, *z, *braw, *araw, *qn, *o, *qg, *kk, *vv, *q, *gate, *part, *ml, *g1, *g2, *taps, *tkn, *tv, *tg, *tb, *traw; int* toks;
  void init(int rb) {
    RB = rb; CB(cublasCreate(&cb));
    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    auto H = [&](half** p, size_t n) { CK(cudaMalloc(p, n * 2)); CK(cudaMemset(*p, 0, n * 2)); };
    const size_t R = RB;
    H(&W, (size_t)Q_FF * Q_H); H(&xh, R * Q_H); H(&ah, R * Q_QD); H(&fh, R * Q_FF);
    F(&x, R * Q_H); F(&qkv, R * G_CH); F(&z, R * G_INNER); F(&braw, R * G_HV); F(&araw, R * G_HV); F(&qn, R * G_HK * G_D); F(&o, R * G_HV * G_D);
    F(&qg, R * 12288); F(&kk, R * Q_KVD); F(&vv, R * Q_KVD); F(&q, R * Q_QD); F(&gate, R * Q_QD); F(&part, R * Q_NH * Q_SPL * Q_HD); F(&ml, R * Q_NH * Q_SPL * 2);
    F(&g1, R * Q_FF); F(&g2, R * Q_FF); F(&taps, R * 25600); F(&tkn, R * G_HK * G_D); F(&tv, R * G_HV * G_D); F(&tg, R * G_HV); F(&tb, R * G_HV); F(&traw, R * G_CH);
    CK(cudaMalloc(&toks, R * 4)); CK(cudaMalloc(&rowmap_d, R * 4)); CK(cudaDeviceSynchronize());
  }
  void gemm(E35& e, const Mat& m, const half* X, float* Y, int ldo, int R, bool add) {
    dequant_half(m, W, e.st);
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.N, R, m.K, &one, W, CUDA_R_16F, m.K, X, CUDA_R_16F, m.K, add ? &one : &zero, Y, CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  // one chunk of R <= RB consecutive prompt rows starting at pos0 (commits all state)
  void forward(E35& e, int pos0, const int* th, int R) {
    const M35& m = e.m; const int saved_pdl = g_pdl; g_pdl = 0;
    CB(cublasSetStream(cb, e.st));
    CK(cudaMemcpyAsync(toks, th, (size_t)R * 4, cudaMemcpyHostToDevice, e.st)); e.ctl_rows(pos0, R);
    launch(embed_q4k_tok, R, 256, e.st, (const uint8_t*)m.emb, (const int*)toks, x, Q_H);
    if (rowmap_h) { CK(cudaMemcpyAsync(rowmap_d, rowmap_h, (size_t)R * 4, cudaMemcpyHostToDevice, e.st)); launch(scatter_rows, R, 256, e.st, x, img_emb, (const int*)rowmap_d, Q_H); }
    if (ovr_h) { CK(cudaMemcpyAsync(e.ovr_dev, ovr_h, (size_t)R * 12, cudaMemcpyHostToDevice, e.st)); e.set_ra(0, 1); }
    for (int l = 0; l < Q_L; l++) {
      const L35& L = m.L[l];
      launch(rms_half5, R, 1024, e.st, (const float*)x, (const float*)L.an, xh, m.eps);
      if (L.lin) {
        gemm(e, L.qkv, xh, qkv, G_CH, R, false); gemm(e, L.gate, xh, z, G_INNER, R, false); gemm(e, L.beta, xh, braw, G_HV, R, false); gemm(e, L.alpha, xh, araw, G_HV, R, false);
        launch(gdn_prep<Dm>, dim3(R, G_CH / 128), 128, e.st, (const float*)qkv, (const float*)L.convw, L.gp.convh, (const float*)braw, (const float*)araw, (const float*)L.dtb, (const float*)L.ssma, qn, tkn, tv, tg, tb, traw, (const Ctl*)e.b.ctl, 0, 0);
        launch(gdn_conv_commit<Dm>, G_CH / 256, 256, e.st, L.gp.convh, (const float*)traw, (const Ctl*)e.b.ctl);
        if (cgdn::mode() && R >= 128)            // chunked (WY) recurrence for large chunks; the sequential kernel for the rest and when GGUFLASH_GDN_CHUNK=0
          cgdn::prefill<G_HV>(L.gp.S + (size_t)e.seq * G_HV * 128 * 128, qn, tkn, tv, tg, tb, o, R, e.st, [&](float* Sx, float* ox) {
            launch(gdn_rec<Dm>, dim3(G_HV, 16), 128, e.st, Sx, (const float*)qn, (const float*)tkn, (const float*)tv, (const float*)tg, (const float*)tb, ox, (const Ctl*)e.b.ctl, R, 1, 0); });
        else
          launch(gdn_rec<Dm>, dim3(G_HV, 16), 128, e.st, L.gp.S, (const float*)qn, (const float*)tkn, (const float*)tv, (const float*)tg, (const float*)tb, o, (const Ctl*)e.b.ctl, R, 1, 0);
        launch(gdn_post_h<Dm>, dim3(R, G_HV), 128, e.st, (const float*)o, (const float*)z, (const float*)L.ssmn, ah);
        gemm(e, L.ssm_out, ah, x, Q_H, R, true);
      } else {
        gemm(e, L.q, xh, qg, 12288, R, false); gemm(e, L.k, xh, kk, Q_KVD, R, false); gemm(e, L.v, xh, vv, Q_KVD, R, false);
        if (m.kvq8) launch(qkrope35_q8<Dm>, dim3(R, Q_NH + 2 * Q_NKV), 256, e.st, (const float*)qg, (const float*)kk, (const float*)vv, (const float*)L.qn, (const float*)L.kn, q, gate, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, (const Ctl*)e.b.ctl, m.ka(), m.base, m.eps, (const RopeAux*)e.b.ra); else launch(qkrope35<Dm>, dim3(R, Q_NH + 2 * Q_NKV), 256, e.st, (const float*)qg, (const float*)kk, (const float*)vv, (const float*)L.qn, (const float*)L.kn, q, gate, L.Kc, L.Vc, (const Ctl*)e.b.ctl, m.ka(), m.base, m.eps, (const RopeAux*)e.b.ra);
        if (!getenv("GGUFLASH_NOFLASH")) { if (m.kvq8) attn_flash<Dm, true><<<dim3((R + 15) / 16, Q_NKV), 32 * (Q_NH / Q_NKV), 2 * 32 * 264 * 2, e.st>>>((const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const float*)gate, ah, e.seq, pos0, R, m.ka()); else attn_flash<Dm><<<dim3((R + 15) / 16, Q_NKV), 32 * (Q_NH / Q_NKV), 2 * 32 * 264 * 2, e.st>>>((const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const float*)gate, ah, e.seq, pos0, R, m.ka()); }
        else {
          if (m.kvq8) launch(attn35_split_q8<Dm>, dim3(Q_SPL, Q_NKV, R), 256, e.st, (const float*)q, (const int8_t*)L.Kc, (const int8_t*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, part, ml, (const Ctl*)e.b.ctl, m.ka()); else launch(attn35_split<Dm>, dim3(Q_SPL, Q_NKV, R), 256, e.st, (const float*)q, (const half*)L.Kc, (const half*)L.Vc, part, ml, (const Ctl*)e.b.ctl, m.ka());
          launch(attn35_combine_h<Dm>, dim3(Q_NH, R), 256, e.st, (const float*)part, (const float*)ml, (const float*)gate, ah, (const Ctl*)e.b.ctl);
        }
        gemm(e, L.o, ah, x, Q_H, R, true);
      }
      launch(rms_half5, R, 1024, e.st, (const float*)x, (const float*)L.pn, xh, m.eps);
      gemm(e, L.fg, xh, g1, Q_FF, R, false); gemm(e, L.fu, xh, g2, Q_FF, R, false);
      launch(silu_half, dim3(R, Q_FF / 256), 256, e.st, (const float*)g1, (const float*)g2, fh);
      gemm(e, L.fd, fh, x, Q_H, R, true);
      if (g_taps35) { static const int tl[5] = {5, 19, 33, 47, 61}; for (int t = 0; t < 5; t++) if (l == tl[t]) launch(copy_tap<Dm>, R, 1024, e.st, (const float*)x, taps, t); }
    }
    g_pdl = saved_pdl;
  }
  // logits and the next token for row R-1 of the chunk that was just processed
  int head_token(E35& e, int R, int pos0) {
    const M35& m = e.m; const B35& b = e.b; const int saved_pdl = g_pdl; g_pdl = 0;
    launch(copy_row<Dm>, 1, 1024, e.st, (const float*)x, R - 1, b.x);
    e.ctl_rows(pos0 + R - 1, 1);
    launch(rmsnorm_quant<5>, 1, 1024, e.st, (const float*)b.x, (const float*)m.onorm, b.xB, b.xsc, m.eps);
    gemv(1, b.xB, b.xsc, Q_H, {mkseg(m.head, b.logits, m.V, 0)}, e.st);
    if (b.sp) launch(sample_rows<Ctl>, 1, 1024, e.st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.ctl, b.out, b.hist, 0, 0);
    else { launch(argmax1, dim3(1, NB), 256, e.st, (const float*)b.logits, m.V, b.pb, NB); launch(argmax2, 1, 32, e.st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0); }
    int out; CK(cudaMemcpyAsync(&out, b.out, 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st));
    g_pdl = saved_pdl; return out;
  }
};


