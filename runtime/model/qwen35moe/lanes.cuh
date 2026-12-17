#pragma once
// Lanes traits of the qwen35moe family (engine/lanes.cuh); hooks shared with qwen35 (engine/lanes_hybrid.cuh). A route never depends on the other rows,
// so packed MoE passes stay row-invariant. Pass-cost defaults: H100 (8 rows cost 1.95x one row: each verification row reads its own experts).
#include "engine/lanes_hybrid.cuh"
struct Lanes36 : HybridLanes<E36, DF36, enqueue36> {
  static constexpr int TAPW = 8 * Q_H;     // 8 tap layers per row
  static LanePolicy policy() { LanePolicy p; p.cost = {{1, 2.95}, {2, 3.41}, {4, 4.17}, {8, 5.75}, {16, 9.46}, {32, 16.6}, {64, 30.1}}; p.ovh0 = 0.5; p.ovh1 = 0.95; return p; }
};
