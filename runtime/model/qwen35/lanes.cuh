#pragma once
// Lanes traits of the qwen35 family (engine/lanes.cuh). Pass-cost defaults: H100, one lane, rows in one lane (GGUFLASH_LANE_BENCHROWS=1).
#include "engine/lanes_hybrid.cuh"
struct Lanes35 : HybridLanes<E35, DF27, enqueue35> {
  static constexpr int TAPW = 5 * Q_H;
  static LanePolicy policy() { LanePolicy p; p.cost = {{1, 8.78}, {2, 8.75}, {4, 9.06}, {8, 9.35}, {16, 13.4}, {32, 22.9}, {64, 36.1}}; p.ovh0 = 0.8; p.ovh1 = 1.8; return p; }
};
