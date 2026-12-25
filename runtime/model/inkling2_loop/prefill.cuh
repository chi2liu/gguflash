#pragma once
// Chunked CUDA-Graph / multimodal prefill wrapper for Inkling-2-Mini (inkling2_loop):
// - Executes 64-row Tensor-Core / grouped-MoE chunks without computing the 201k-vocab LM head on intermediate rows
// - Supports arbitrary context lengths, prefix-cache resume (prefill_start), DFlash2 tap capture, and Inkling2V image row injection

struct PFInk {
  int RB = 4096;
  float* taps = nullptr;       // [RB, TAPW]
  float* last_h = nullptr;     // [I_H] final pre-norm mixed state of the last prompt token
  int* d_rowmap = nullptr;     // [RB] image row indices (-1 for text tokens)
  const float* img_emb = nullptr;
  const int* rowmap_h = nullptr;
  const int* ovr_h = nullptr;
  int last_tok = 0;

  void init(int rb = 4096) {
    RB = rb;
    CK(cudaMalloc(&taps, (size_t)RB * TAPW * sizeof(float)));
    CK(cudaMalloc(&last_h, (size_t)I_H * sizeof(float)));
    CK(cudaMalloc(&d_rowmap, (size_t)(RB + PREFILL_CHUNK) * sizeof(int)));
  }

  void forward(EInk& e, int pos, const int* toks, int c) {
    const bool has_img = (rowmap_h != nullptr && img_emb != nullptr);
    if (has_img) {
      CK(cudaMemcpyAsync(d_rowmap, rowmap_h, (size_t)c * sizeof(int), cudaMemcpyHostToDevice, e.st));
      CK(cudaMemsetAsync(d_rowmap + c, 0xff, (size_t)PREFILL_CHUNK * sizeof(int), e.st));
    }
    for (int off = 0; off < c; off += PREFILL_CHUNK) {
      const int cc = std::min(PREFILL_CHUNK, c - off);
      const int R = bucket(cc);
      e.ctl_consecutive(pos + off, toks + off, cc);
      if (has_img) {
        g_img_emb_ink = img_emb;
        g_img_map_ink = d_rowmap + off;
        enqueue_ink(e.m, e.b, R, 0, true, e.st, /*skip_head=*/true, false);
        g_img_emb_ink = nullptr;
        g_img_map_ink = nullptr;
      } else {
        CK(cudaGraphLaunch(e.graph(R, 16), e.st));
      }
      if (g_taps_ink) {
        CK(cudaMemcpyAsync(taps + (size_t)off * TAPW, e.b.taps, (size_t)cc * TAPW * sizeof(float), cudaMemcpyDeviceToDevice, e.st));
      }
      if (off + cc >= c) {
        last_tok = toks[c - 1];
        CK(cudaMemcpyAsync(last_h, e.b.mix_buf + (size_t)(cc - 1) * I_H, (size_t)I_H * sizeof(float), cudaMemcpyDeviceToDevice, e.st));
      }
    }
  }

  int head_token(EInk& e, int c, int pos) {
    e.ctl_consecutive(pos + c - 1, &last_tok, 1);
    launch(ink_rms_quant, 1, 288, e.st, (const float*)last_h, (const float*)e.m.onorm, e.b.xB, e.b.xsc, (float*)nullptr, e.m.eps);
    gemv(1, e.b.xB, e.b.xsc, I_H, {mkseg(e.m.head, e.b.logits, e.m.V, 0)}, e.st);
    launch(ink_softcap_mask_logits, dim3((e.m.V + 255) / 256, 1), 256, e.st, e.b.logits, e.m.Vlim, e.m.V, e.m.softcap);
    if (e.b.sp) {
      launch(sample_rows<Ctl>, 1, 1024, e.st, (const float*)e.b.logits, e.m.V, (size_t)e.m.V, (const SParams*)e.b.sp, e.b.ctl, e.b.out, e.b.hist, 0, 0);
    } else {
      launch(argmax1, dim3(1, NB), 256, e.st, (const float*)e.b.logits, e.m.V, e.b.pb, NB);
      launch(argmax2, 1, 32, e.st, (const Best*)e.b.pb, NB, e.b.out, e.b.ctl, e.b.hist, 0);
    }
    int tok = 0;
    CK(cudaMemcpyAsync(&tok, e.b.out, sizeof(int), cudaMemcpyDeviceToHost, e.st));
    CK(cudaStreamSynchronize(e.st));
    return tok;
  }
};
