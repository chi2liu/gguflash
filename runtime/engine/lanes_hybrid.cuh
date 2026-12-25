#pragma once
// Lanes hooks shared by the hybrid GDN families (qwen35, qwen35moe): per-lane GDN state slots, fold of the accepted rows per lane, DFlash2 block drafts.
// Needs the family's Dm / G_HV / G_CH and cuda/kernels/shared/qwen35_lanes.cuh.
template <class E, class DF, void (*ENQ)(const decltype(E::m)&, const decltype(E::b)&, int, int, bool, cudaStream_t, bool, bool, const LCtl*, int)>
struct HybridLanes {
  static constexpr int BLOCK = 7;                 // DFlash2: 8-row blocks = anchor + 7 drafts
  static constexpr bool POLICY_ONE_LANE = false;  // one lane: all rows (1-2% faster than the cost model)
  static Ctl* next_ctl(E& e) { return e.next(); }
  static void enqueue(E& e, const LCtl* lc, int R, int nl) { ENQ(e.m, e.b, R, 0, false, e.st, false, false, lc, nl); }
  static int admit(E& e, int lane, const std::vector<int>& pr, std::function<void(int, int)> cb) {
    e.seq = lane; e.reset_state(); const int first = e.prefill(pr, cb); CK(cudaStreamSynchronize(e.st)); e.seq = 0; return first;
  }
  static void block(E& e, DF& d, int pos, int anchor) { e.ctl_consecutive(pos, &anchor, 1); d.run_block(e, pos, anchor); }
  static int lookup(const std::vector<int>& seq, int* d) { return ngram_draft(seq, 7, 6, d); }
  // lanes serve: per-slot state (attention KV of the lane's slot, GDN state + conv history, the lane's draft KV)
  static size_t snap_bytes(const E& e, const DF& D, int L) {
    return (size_t)(Q_L - e.m.ngdn) * 2 * kv_snap_bytes(e.m.kvq8, Q_NKV, Q_HD, L) + D.L.size() * 2 * (size_t)DF::NKV * L * HD * 2 + (size_t)e.m.ngdn * ((size_t)G_HV * 128 * 128 * 4 + (size_t)G_CH * 3 * 4);
  }
  static void copy_state(E& e, DF& D, char* buf, int L, bool to_snap, int slot, int maxctx) {
    char* p = buf; const cudaMemcpyKind k = cudaMemcpyDeviceToDevice;
    auto kv = [&](char* model, size_t heads, size_t hd_elems) {
      const size_t w = (size_t)L * hd_elems * 2, mp = (size_t)maxctx * hd_elems * 2;
      if (to_snap) CK(cudaMemcpy2DAsync(p, w, model, mp, w, heads, k, e.st)); else CK(cudaMemcpy2DAsync(model, mp, p, w, w, heads, k, e.st));
      p += w * heads;
    };
    for (auto& Ly : e.m.L) if (!Ly.lin) { kv_copy_layer(e.m.ka(), Ly.Kc, Ly.Ksc, e.m.kvq8, slot, Q_NKV, Q_HD, L, L, p, to_snap, e.st); kv_copy_layer(e.m.ka(), Ly.Vc, Ly.Vsc, e.m.kvq8, slot, Q_NKV, Q_HD, L, L, p, to_snap, e.st); }   // target KV (format + addressing)
    for (auto& Ly : e.m.L) if (Ly.lin) {
      const size_t sb = (size_t)G_HV * 128 * 128 * 4, cb = (size_t)G_CH * 3 * 4;
      float* S = Ly.gp.S + (size_t)slot * G_HV * 128 * 128; float* ch = Ly.gp.convh + (size_t)slot * G_CH * 3;
      if (to_snap) { CK(cudaMemcpyAsync(p, S, sb, k, e.st)); p += sb; CK(cudaMemcpyAsync(p, ch, cb, k, e.st)); p += cb; }
      else { CK(cudaMemcpyAsync(S, p, sb, k, e.st)); p += sb; CK(cudaMemcpyAsync(ch, p, cb, k, e.st)); p += cb; }
    }
    for (auto& dl : D.L) { kv((char*)dl.Kc, DF::NKV, HD); kv((char*)dl.Vc, DF::NKV, HD); }
  }
  static void reset(E& e, int lane) { e.seq = lane; e.reset_state(); e.seq = 0; }
  static int prefill_from(E& e, int lane, const std::vector<int>& P, int start, std::function<void(int, int)> cb) {
    e.seq = lane; e.prefill_start = start; const int first = e.prefill(P, cb); e.prefill_start = 0; e.seq = 0; return first;
  }
  static void fold(E& e, int slot, int first, int n) {
    launch(gdn_fold_state_L<Dm>, dim3(G_HV, 16, e.m.ngdn), 128, e.st, (const GdnPtrs*)e.m.gptrs, slot, first, n);
    launch(gdn_fold_conv_L<Dm>, dim3(G_CH / 256, e.m.ngdn), 256, e.st, (const GdnPtrs*)e.m.gptrs, slot, first, n);
  }
};
