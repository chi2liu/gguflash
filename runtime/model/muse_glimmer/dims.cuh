#pragma once
// Muse-Glimmer-1.5-30B shapes ("muse-glimmer"): 52 attention layers, GQA 32:2 (HD=128), SwiGLU 19968, DFlash2 5 taps.
static constexpr int M_H = 6656, M_L = 52, M_NH = 32, M_NKV = 2, M_HD = 128, M_FF = 19968;
static constexpr int M_QD = M_NH * M_HD, M_KVD = M_NKV * M_HD, M_HPK = M_NH / M_NKV, M_WIN = 2048, M_SPL = NSPL, M_NTAP = 5;
static constexpr int M_TAPW = M_NTAP * M_H;

// Aliases consumed by ServeHybrid / copy_tap / copy_row
struct DmMuse {
  static constexpr int Q_H = M_H, Q_L = M_L, Q_NH = M_NH, Q_NKV = M_NKV, Q_HD = M_HD, Q_FF = M_FF, Q_QD = M_QD, Q_KVD = M_KVD;
  static constexpr int G_HK = 0, G_HV = 0, G_D = 128, G_CH = 0, G_INNER = 0, NTAP = M_NTAP;
};
using Dm = DmMuse;
static constexpr int Q_H = M_H, Q_L = M_L, Q_NH = M_NH, Q_NKV = M_NKV, Q_HD = M_HD, Q_FF = M_FF, Q_QD = M_QD, Q_KVD = M_KVD;
static constexpr int G_HV = 0, G_CH = 0, Q_SPL = M_SPL;

struct DraftDimsMuse {
  static constexpr int D_H = M_H, D_FF = M_FF, D_DL = 5, D_NTAP = M_NTAP, D_BLK = 16;
};
