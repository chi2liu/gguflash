#pragma once
// Inkling-2-Mini (inkling2_loop): 24 physical layers unrolled to 48 visits (6 prelude + 3x12 loop + 6 coda),
// 128 experts (top-8 sigmoid + SiTU), 4-tap short convolutions, clipped Q/K/R + relative bias + learned sinks.
constexpr int I_PL       = 24;
constexpr int I_VL       = 48;
constexpr int I_PRE      = 6;
constexpr int I_LOOP     = 12;
constexpr int I_LPASS    = 3;
constexpr int I_CODA     = 6;
constexpr int I_SUB      = 6;

constexpr int I_H        = 2304;
constexpr int I_NH       = 24;
constexpr int I_NKV      = 8;
constexpr int I_GQA      = I_NH / I_NKV;   // 3
constexpr int I_HD       = 128;
constexpr int I_RD       = 16;
constexpr int I_QD       = I_NH * I_HD;    // 3072
constexpr int I_KVD      = I_NKV * I_HD;   // 1024
constexpr int I_RQD      = I_NH * I_RD;    // 384
constexpr int I_SWA      = 1024;
constexpr int I_SPL      = 32;

// Short-conv channel layout per visit slot [0..6655]: K(1024) | V(1024) | attn_post(2304) | ffn_post(2304)
constexpr int I_CK_OFF   = 0;
constexpr int I_CV_OFF   = I_KVD;                  // 1024
constexpr int I_CA_OFF   = 2 * I_KVD;              // 2048
constexpr int I_CF_OFF   = 2 * I_KVD + I_H;        // 4352
constexpr int I_CONV_CH  = 2 * I_KVD + 2 * I_H;    // 6656 = 26 * 256
constexpr int I_CONV_K   = 4;
constexpr int I_CONV_H   = I_CONV_K - 1;           // 3 history steps

constexpr int I_NE       = 128;
constexpr int I_TOPK     = 8;
constexpr int I_FF       = 1152;
constexpr int I_FF_PAD   = 1280;                   // padded to multiple of 256 for MMA down_exps
constexpr int I_GU       = 2 * I_FF;               // 2304 (fused gate_up_exps)

constexpr int I_CTRL     = 64;
constexpr int I_CTRL_IN  = 2 * I_H;                // 4608

constexpr int I_NTAP     = 4;
constexpr int TAPW       = I_NTAP * I_H;           // 9216 (visits 5, 23, 41, 48)

// Compatibility aliases used by ServeHybrid / Lanes templates
constexpr int Q_L        = I_VL;
constexpr int Q_H        = I_H;
constexpr int Q_NKV      = I_NKV;
constexpr int Q_HD       = I_HD;
constexpr int G_HV       = 0;
constexpr int G_CH       = 0;

// Normalized block-residual slots in BInk::blk_norm [6, MAXR, I_H]
constexpr int SLOT_B0       = 0;
constexpr int SLOT_B1       = 1;
constexpr int SLOT_B2_EVEN  = 2;
constexpr int SLOT_B2_ODD   = 3;
constexpr int SLOT_B3       = 4;
constexpr int SLOT_BANK_OUT = 5;
constexpr int I_NSLOTS      = 6;

struct InkVisit { int ip, il, pass; };
static inline InkVisit ink_visit_map(int v) {
  if (v < I_PRE) return {v, v, -1};
  if (v < I_PRE + I_LPASS * I_LOOP) {
    const int p = (v - I_PRE) / I_LOOP, off = (v - I_PRE) % I_LOOP, ip = I_PRE + off;
    const int il = (p == 0) ? ip : (I_PL + (p - 1) * I_LOOP + off);
    return {ip, il, p};
  }
  const int ip = I_PRE + I_LOOP + (v - (I_PRE + I_LPASS * I_LOOP));
  return {ip, ip, -1};
}
