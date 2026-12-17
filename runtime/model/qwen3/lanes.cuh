#pragma once
// Lanes traits of the qwen3 family (engine/lanes.cuh). A lane is a KV slot (+ its draft KV): no recurrent state, so nothing to fold.
// DFlash v1 block drafts of 15 candidates; lookup chain with the --dfng minimum match. Pass-cost defaults: H100 (flat up to 8 rows).
struct Lanes8 {
  static constexpr int BLOCK = 15, TAPW = 20480;
  static constexpr bool POLICY_ONE_LANE = true;
  static inline int dfng = 4;
  static LanePolicy policy() { LanePolicy p; p.cost = {{1, 2.85}, {2, 2.77}, {4, 2.90}, {8, 3.08}, {16, 4.47}, {32, 7.97}, {64, 13.28}}; p.ovh0 = 0.6; p.ovh1 = 1.3; return p; }
  static Ctl* next_ctl(Engine& e) { Ctl* c = e.next_ctl(); memset(c, 0, sizeof(Ctl)); return c; }
  static void enqueue(Engine& e, const LCtl* lc, int R, int) { enqueue_forward(e.m, e.b, R, 0, e.st, lc); }
  static int admit(Engine& e, int lane, const std::vector<int>& pr, std::function<void(int, int)> cb) { const int first = e.prefill(lane, pr, cb); CK(cudaStreamSynchronize(e.st)); return first; }
  static void block(Engine& e, DFlash& d, int pos, int anchor) { d.run_block(e, pos, anchor); }
  static int lookup(const std::vector<int>& seq, int* d) { return dfng > 0 ? ngram_draft(seq, 15, dfng, d) : 0; }
  static void fold(Engine&, int, int, int) {}
  // lanes serve: per-slot state = attention KV of the lane's slot + the lane's draft KV
  static size_t snap_bytes(const Engine& e, const DFlash& D, int L) { return (size_t)e.m.L * 2 * kv_snap_bytes(e.m.kvq8, e.m.NKV, HD, L) + D.L.size() * 2 * 8 * (size_t)L * HD * 2; }
  static void copy_state(Engine& e, DFlash& D, char* buf, int L, bool to_snap, int slot, int maxctx) {
    char* p = buf; const cudaMemcpyKind k = cudaMemcpyDeviceToDevice;
    auto kv = [&](char* model, int heads) {
      const size_t w = (size_t)L * HD * 2, mp = (size_t)maxctx * HD * 2;
      if (to_snap) CK(cudaMemcpy2DAsync(p, w, model, mp, w, heads, k, e.st)); else CK(cudaMemcpy2DAsync(model, mp, p, w, w, heads, k, e.st));
      p += w * heads;
    };
    for (auto& Ly : e.m.layers) { kv_copy_layer(e.m.ka(), Ly.Kc, Ly.Ksc, e.m.kvq8, slot, e.m.NKV, HD, L, L, p, to_snap, e.st); kv_copy_layer(e.m.ka(), Ly.Vc, Ly.Vsc, e.m.kvq8, slot, e.m.NKV, HD, L, L, p, to_snap, e.st); }   // target KV (format + addressing)
    for (auto& dl : D.L) { kv((char*)dl.Kc, 8); kv((char*)dl.Vc, 8); }
  }
  static void reset(Engine&, int) {}
  static int prefill_from(Engine& e, int lane, const std::vector<int>& P, int start, std::function<void(int, int)> cb) {
    e.prefill_start = start; const int first = e.prefill(lane, P, cb); e.prefill_start = 0; return first;
  }
};
