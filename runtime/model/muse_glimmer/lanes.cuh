#pragma once
// Lanes traits of Muse-Glimmer-1.5-30B (pure attention decoder: KV only, no GDN state to fold).
struct LanesMuse {
  static constexpr int BLOCK = 15;
  static constexpr bool POLICY_ONE_LANE = false;
  static constexpr int TAPW = M_TAPW;
  static LanePolicy policy() { LanePolicy p; p.cost = {{1, 7.66}, {2, 7.77}, {4, 7.91}, {8, 7.83}, {16, 9.60}, {32, 17.06}, {64, 29.33}}; p.ovh0 = 0.25; p.ovh1 = 1.45; return p; }
  static Ctl* next_ctl(EMuse& e) { return e.next(); }
  static void enqueue(EMuse& e, const LCtl* lc, int R, int nl) { enqueue_muse(e.m, e.b, R, 0, false, e.st, false, false, lc, nl); }
  static int admit(EMuse& e, int lane, const std::vector<int>& pr, std::function<void(int, int)> cb) {
    e.seq = lane; e.reset_state(); const int first = e.prefill(pr, cb); CK(cudaStreamSynchronize(e.st)); e.seq = 0; return first;
  }
  static void block(EMuse& e, DFMuse& d, int pos, int anchor) { e.ctl_consecutive(pos, &anchor, 1); d.run_block(e, pos, anchor); }
  static int lookup(const std::vector<int>& seq, int* d) { return ngram_draft(seq, 15, 10, d); }
  static size_t snap_bytes(const EMuse& e, const DFMuse& D, int L) {
    return (size_t)M_L * 2 * kv_snap_bytes(e.m.kvq8, M_NKV, M_HD, L) + D.L.size() * 2 * (size_t)8 * L * HD * 2;
  }
  static void copy_state(EMuse& e, DFMuse& D, char* buf, int L, bool to_snap, int slot, int maxctx) {
    char* p = buf; const cudaMemcpyKind k = cudaMemcpyDeviceToDevice;
    auto kv = [&](char* model, size_t heads, size_t hd_elems) {
      const size_t w = (size_t)L * hd_elems * 2, mp = (size_t)maxctx * hd_elems * 2;
      if (to_snap) CK(cudaMemcpy2DAsync(p, w, model, mp, w, heads, k, e.st)); else CK(cudaMemcpy2DAsync(model, mp, p, w, w, heads, k, e.st));
      p += w * heads;
    };
    for (auto& Ly : e.m.L) {
      kv_copy_layer(e.m.ka(), Ly.Kc, Ly.Ksc, e.m.kvq8, slot, M_NKV, M_HD, L, L, p, to_snap, e.st);
      kv_copy_layer(e.m.ka(), Ly.Vc, Ly.Vsc, e.m.kvq8, slot, M_NKV, M_HD, L, L, p, to_snap, e.st);
    }
    for (auto& dl : D.L) { kv((char*)dl.Kc, 8, HD); kv((char*)dl.Vc, 8, HD); }
  }
  static void reset(EMuse& e, int lane) { e.seq = lane; e.reset_state(); e.seq = 0; }
  static int prefill_from(EMuse& e, int lane, const std::vector<int>& P, int start, std::function<void(int, int)> cb) {
    e.seq = lane; e.prefill_start = start; const int first = e.prefill(P, cb); e.prefill_start = 0; e.seq = 0; return first;
  }
  static void fold(EMuse& e, int slot, int first, int n) { (void)e; (void)slot; (void)first; (void)n; }
};
