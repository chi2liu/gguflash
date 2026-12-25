#pragma once
// Lanes hooks for Qwen4-35B-A3B (qwen4exp): extends HybridLanes with Layer-1 PLE conv history fold & PLE/QSA snapshot state
#include "engine/lanes_hybrid.cuh"

struct Lanes40 : HybridLanes<E40, DF40, enqueue40> {
  using Base = HybridLanes<E40, DF40, enqueue40>;
  static constexpr int TAPW = D_NTAP_Q4 * Q_H;
  static LanePolicy policy() {
    LanePolicy p;
    p.cost = {{1, 3.10}, {2, 3.60}, {4, 4.40}, {8, 6.00}, {16, 9.80}, {32, 17.2}, {64, 31.0}};
    p.ovh0 = 0.5; p.ovh1 = 0.95;
    return p;
  }
  static void fold(E40& e, int slot, int first, int n) {
    Base::fold(e, slot, first, n);
    launch(ple_fold_conv_L, HC_W / 256, 256, e.st, e.m.ple_convh, (const float*)e.b.ple_traw, slot, first, n);
  }
  static size_t snap_bytes(const E40& e, const DF40& D, int L) {
    return Base::snap_bytes(e, D, L) + e.extra_snap_bytes(L);
  }
  static void copy_state(E40& e, DF40& D, char* buf, int L, bool to_snap, int slot, int maxctx) {
    Base::copy_state(e, D, buf, L, to_snap, slot, maxctx);
    char* p = buf + Base::snap_bytes(e, D, L);
    e.extra_copy_state(p, L, to_snap, slot);
  }
};
