#pragma once
#include "cuda/kernels/shared/qwen35_dims.cuh"
using Dm = DimsMoe;
static constexpr int Q_H = Dm::Q_H;
static constexpr int Q_L = Dm::Q_L;
static constexpr int Q_NH = Dm::Q_NH;
static constexpr int Q_NKV = Dm::Q_NKV;
static constexpr int Q_HD = Dm::Q_HD;
static constexpr int Q_QD = Dm::Q_QD;
static constexpr int Q_KVD = Dm::Q_KVD;
static constexpr int G_HK = Dm::G_HK;
static constexpr int G_HV = Dm::G_HV;
static constexpr int G_D = Dm::G_D;
static constexpr int G_CH = Dm::G_CH;
static constexpr int G_INNER = Dm::G_INNER;
static constexpr int X_NE = Dm::X_NE;
static constexpr int X_TOPK = Dm::X_TOPK;
static constexpr int X_FF = Dm::X_FF;
static constexpr int Q_SPL = NSPL;
