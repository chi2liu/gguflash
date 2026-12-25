#pragma once
// Multi-lane speculative batching & serving hooks for Inkling-2-Mini (inkling2_loop):
// 48 KV cache slots + 48-visit 4-tap short-conv histories + 5-layer DFlash2 draft KV per lane

struct LanesInk {
  static constexpr int BLOCK = 7;
  static constexpr bool POLICY_ONE_LANE = false;
  static constexpr int TAPW = I_NTAP * I_H;

  static LanePolicy policy() {
    LanePolicy p;
    p.cost = {{1, 5.46}, {2, 6.94}, {4, 8.67}, {8, 11.41}, {16, 17.46}, {32, 28.5}, {64, 46.0}};
    p.ovh0 = 0.5; p.ovh1 = 0.95;
    return p;
  }
  static Ctl* next_ctl(EInk& e) { return e.next(); }
  static void enqueue(EInk& e, const LCtl* lc, int R, int nl) { enqueue_ink(e.m, e.b, R, 0, false, e.st, false, false, lc, nl); }
  static int admit(EInk& e, int lane, const std::vector<int>& pr, std::function<void(int, int)> cb) {
    e.seq = lane; e.reset_state(); const int first = e.prefill(pr, cb); CK(cudaStreamSynchronize(e.st)); e.seq = 0; return first;
  }
  static void block(EInk& e, DFInk& d, int pos, int anchor) { e.ctl_consecutive(pos, &anchor, 1); d.run_block(e, pos, anchor); }
  static int lookup(const std::vector<int>& seq, int* d) { return ngram_draft(seq, 7, 6, d); }
  static void reset(EInk& e, int lane) { e.seq = lane; e.reset_state(); e.seq = 0; }
  static int prefill_from(EInk& e, int lane, const std::vector<int>& P, int start, std::function<void(int, int)> cb) {
    e.seq = lane; e.prefill_start = start; const int first = e.prefill(P, cb); e.prefill_start = 0; e.seq = 0; return first;
  }
  static void fold(EInk& e, int slot, int first, int n) {
    launch(ink_fold_conv_L, dim3(I_CONV_CH / 256, I_VL), 256, e.st, e.m.convh, (const float*)e.b.conv_raw, slot, first, n);
  }
  static size_t snap_bytes(const EInk& e, const DFInk& D, int L) {
    return (size_t)I_VL * 2 * kv_snap_bytes(e.m.kvq8, I_NKV, I_HD, L)
         + D.L.size() * 2 * (size_t)DFInk::NKV * L * HD * 2
         + e.extra_snap_bytes(L);
  }
  static void copy_state(EInk& e, DFInk& D, char* buf, int L, bool to_snap, int slot, int maxctx) {
    char* p = buf; const cudaMemcpyKind k = cudaMemcpyDeviceToDevice;
    auto kv = [&](char* model, size_t heads, size_t hd_elems) {
      const size_t w = (size_t)L * hd_elems * 2, mp = (size_t)maxctx * hd_elems * 2;
      if (to_snap) CK(cudaMemcpy2DAsync(p, w, model, mp, w, heads, k, e.st));
      else         CK(cudaMemcpy2DAsync(model, mp, p, w, w, heads, k, e.st));
      p += w * heads;
    };
    for (auto& Ly : e.m.L) {
      kv_copy_layer(e.m.ka(), Ly.Kc, Ly.Ksc, e.m.kvq8, slot, I_NKV, I_HD, L, L, p, to_snap, e.st);
      kv_copy_layer(e.m.ka(), Ly.Vc, Ly.Vsc, e.m.kvq8, slot, I_NKV, I_HD, L, L, p, to_snap, e.st);
    }
    for (auto& dl : D.L) { kv((char*)dl.Kc, DFInk::NKV, HD); kv((char*)dl.Vc, DFInk::NKV, HD); }
    e.extra_copy_state(p, L, to_snap, slot);
  }
};
