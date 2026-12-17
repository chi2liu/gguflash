#pragma once
// Model shapes of the Gated-DeltaNet hybrid families. A shape is a struct of compile-time constants; the shared kernels take it as `Dm`.
struct Dims27 {        // Qwen3.5 / 3.6 / 3.8 27B-class dense hybrid ("qwen35"): 64 layers, every 4th layer full attention
  static constexpr int Q_H = 5120, Q_L = 64, Q_NH = 24, Q_NKV = 4, Q_HD = 256, Q_FF = 17408, Q_QD = 6144, Q_KVD = 1024;
  static constexpr int G_HK = 16, G_HV = 48, G_D = 128, G_CH = 10240, G_INNER = 6144;
  static constexpr int NTAP = 5;                    // DFlash2 tap layers
};
struct DimsMoe {       // Qwen3.6-35B-A3B ("qwen35moe"): 40 layers, 256-expert top-8 MoE FFN + shared expert
  static constexpr int Q_H = 2048, Q_L = 40, Q_NH = 16, Q_NKV = 2, Q_HD = 256, Q_QD = 4096, Q_KVD = 512;
  static constexpr int G_HK = 16, G_HV = 32, G_D = 128, G_CH = 8192, G_INNER = 4096;
  static constexpr int NTAP = 8;
  static constexpr int X_NE = 256, X_TOPK = 8, X_FF = 512;
};
// brings the dimensions of Dm into a kernel body under the names the kernels have always used
#define QWEN35_DIMS(Dm) \
  constexpr int Q_H = Dm::Q_H, Q_NH = Dm::Q_NH, Q_NKV = Dm::Q_NKV, Q_HD = Dm::Q_HD, Q_QD = Dm::Q_QD, Q_KVD = Dm::Q_KVD; \
  constexpr int G_HK = Dm::G_HK, G_HV = Dm::G_HV, G_D = Dm::G_D, G_CH = Dm::G_CH, G_INNER = Dm::G_INNER; \
  constexpr int HPK = Dm::Q_NH / Dm::Q_NKV, NTAP = Dm::NTAP, Q_SPL = NSPL; \
  (void)Q_H; (void)Q_NH; (void)Q_NKV; (void)Q_HD; (void)Q_QD; (void)Q_KVD; (void)G_HK; (void)G_HV; (void)G_D; (void)G_CH; (void)G_INNER; (void)HPK; (void)NTAP; (void)Q_SPL
