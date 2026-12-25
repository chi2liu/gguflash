#pragma once
// Qwen4-35B-A3B (general.architecture = "qwen4exp"):
// 40 backbone layers (block_count=41 minus 1 MTP layer; 30 linear GDN + 10 QSA full attention at l % 4 == 3),
// 4-stream DeepSeek-V4 Hyper-Connections (HC, width 4*2048=8192, low-rank=256),
// Layer-1 Per-Layer Embedding (PLE, 3-gram x 8 heads x 128 dim, IQ4_NL table),
// 256 routed experts (top-8, ffn=512) + 1 sigmoid-gated shared expert (ffn=512), vocab 248320.
#include "cuda/kernels/shared/qwen35_dims.cuh"
struct Dims40 {
  static constexpr int Q_H = 2048, Q_L = 40, Q_NH = 16, Q_NKV = 2, Q_HD = 256, Q_QD = 4096, Q_KVD = 512;
  static constexpr int G_HK = 16, G_HV = 32, G_D = 128, G_CH = 8192, G_INNER = 4096;
  static constexpr int NTAP = 5;
  static constexpr int X_NE = 256, X_TOPK = 8, X_FF = 512;
};
using Dm = Dims40;

static constexpr int Q_L = 40, Q_H = 2048, Q_NH = 16, Q_NKV = 2, Q_HD = 256, Q_QD = Q_NH * Q_HD, Q_KVD = Q_NKV * Q_HD, Q_ROT = 64;
static constexpr int G_HK = 16, G_HV = 32, G_D = 128, G_INNER = G_HV * G_D, G_CH = (2 * G_HK + G_HV) * G_D;
static constexpr int X_NE = 256, X_TOPK = 8, X_FF = 512;

// 4-stream Hyper-Connections (DSV4 HC)
static constexpr int HC_N = 4, HC_W = HC_N * Q_H, HC_R = 256, HC_DI = HC_R + HC_N, HC_DI_PAD = 272;

// Layer-1 Per-Layer Embedding (PLE)
static constexpr int PLE_LAYER = 1, PLE_NG = 3, PLE_HPG = 8, PLE_NH = (PLE_NG - 1) * PLE_HPG, PLE_HD = 128;
static constexpr int PLE_CONV_K = 4, PLE_HIST = (PLE_CONV_K - 1) * PLE_NG;  // dilated-by-3 causal conv (K=4, dil=3 -> 9 history slots)

// QSA Indexer & 4-cell block-pooled top-512 sparse attention
static constexpr int IX_NH = 4, IX_HD = 128, IX_Q = IX_NH * IX_HD, IX_ROT = 64;
static constexpr int QSA_BLOCK = 4, QSA_TOPK = 512, QSA_THRESH = QSA_TOPK * QSA_BLOCK + (QSA_BLOCK - 1), QSA_MAX_ATT = QSA_TOPK * QSA_BLOCK + QSA_BLOCK;
static constexpr int Q_SPL = 32, Q_MINC = 64, HC_SK = 8;

// DFlash2 draft for Qwen4-35B-A3B: 5 causal sliding-window layers, 5 target taps (mean of 4 HC streams after layers 19, 23, 27, 31, 35)
static constexpr int D_NTAP_Q4 = 5, TAPW = D_NTAP_Q4 * Q_H;
static bool g_taps40 = false;

struct DraftDims40 { static constexpr int D_H = 2048, D_FF = 6144, D_DL = 5, D_NTAP = 5, D_BLK = 8, D_NH = 16, D_NKV = 2, D_CAUSAL = 1, D_SW = 2048; };
