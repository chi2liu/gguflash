#pragma once
// Model constants & layer topology for DeepSeek-V4.1-Flash (748B-A16B) + DSpark draft (TP=4 or TP=8).
#include <cstdint>

static constexpr int D_MAX_NG  = 8;      // max TP degree (supports TP=4 and TP=8)
static constexpr int D_NL      = 40;     // target layers
static constexpr int D_H       = 5120;   // embedding_length
static constexpr int D_HC      = 4;      // hyper_connection.count
static constexpr int D_HCF     = D_HC * D_H;              // 20480
static constexpr int D_HCMIX   = (2 + D_HC) * D_HC;       // 24
static constexpr int D_HC_IT   = 20;     // sinkhorn iterations
static constexpr float D_HC_EPS = 1e-6f;
static constexpr float D_RMS_EPS = 1e-20f;

static constexpr int D_NH      = 64;     // attention.head_count
static constexpr int D_HD      = 512;    // key_length = value_length
static constexpr int D_ROPE    = 64;     // rope.dimension_count
static constexpr int D_NOPE    = D_HD - D_ROPE;           // 448
static constexpr int D_QLORA   = 1280;   // attention.q_lora_rank
static constexpr int D_OG      = 8;      // output_group_count (8 heads per wo_a group)
static constexpr int D_OG_H    = D_NH / D_OG;             // 8 heads per wo_a group
static constexpr int D_OLORA   = 1024;   // output_lora_rank (per group)
static constexpr int D_OGDIM   = D_OG_H * D_HD;           // 4096 (= wo_a input dim per group)
static constexpr int D_SWA     = 128;    // sliding_window

static constexpr int D_IDX_H   = 32;     // indexer.head_count
static constexpr int D_IDX_D   = 128;    // indexer.key_length
static constexpr int D_IDX_NOPE = D_IDX_D - D_ROPE;       // 64
static constexpr int D_IDX_TOPK = 512;   // indexer.top_k
static constexpr int D_CAND_SRC = 20;    // indexer.candidate_source_layer
static constexpr int D_CAND_BS  = 8;     // indexer.candidate_block_size
static constexpr int D_CAND_TOPK_BLK = 2048;

static constexpr int D_E       = 384;    // expert_count
static constexpr int D_TOPK    = 6;      // expert_used_count
static constexpr int D_FF      = 2304;   // expert_feed_forward_length
static constexpr float D_EXP_SCALE = 1.5f;
static constexpr float D_SWIGLU_CLAMP = 10.0f;

static constexpr int D_VOC     = 129280;

// RoPE parameters
static constexpr float D_ROPE_BASE_RAW  = 10000.0f;
static constexpr float D_ROPE_BASE_COMP = 160000.0f;
static constexpr float D_YARN_SCALE     = 1.0f / 16.0f;
static constexpr int   D_YARN_ORIG_CTX  = 65536;
static constexpr float D_YARN_BETA_FAST = 32.0f;
static constexpr float D_YARN_BETA_SLOW = 1.0f;

// Engram (layers 1 and 14)
static constexpr int D_ENG_NL  = 2;
static constexpr int D_ENG_NGRAM = 4;
static constexpr int D_ENG_HPN = 8;
static constexpr int D_ENG_NH  = (D_ENG_NGRAM - 1) * D_ENG_HPN; // 24 heads per engram layer
static constexpr int D_ENG_HD  = 256;
static constexpr int D_ENG_DIM = D_ENG_NH * D_ENG_HD;     // 6144 (= 24 * 256)
static constexpr int D_ENG_KV  = D_H * (D_HC + 1);        // 25600
static constexpr int D_ENG_PAD = 2;

// DSpark draft constants
static constexpr int DS_NL      = 3;
static constexpr int DS_E       = 128;
static constexpr int DS_TOPK    = 3;
static constexpr int DS_BLOCK   = 5;     // anchor + 4 mask tokens -> 5 drafted tokens -> R=6 verify!
static constexpr int DS_NOISE   = 128799;
static constexpr int DS_NTAPS   = 3;     // target layers {37, 38, 39}
static constexpr int DS_FC_K    = DS_NTAPS * D_H;         // 15360 (= 60 * 256)
static constexpr int DS_MRANK   = 256;
static constexpr int DS_CONF_K  = D_H + DS_MRANK;         // 5376

static constexpr int DS_BLK       = DS_BLOCK;
static constexpr int DS_NOISE_TOK = DS_NOISE;
static constexpr int D_MAX_VERIFY = DS_BLOCK + 1;
static constexpr int D_MAX_R      = 64;    // prefill chunk max rows

// Layer topology helpers
__host__ __device__ __forceinline__ int ds41_ratio(int il) {
  return (il < 2) ? 0 : (il < 20 ? 2 : 1);
}
__host__ __device__ __forceinline__ int ds41_kv_src(int il) {
  if (il < 2) return -1;
  if (il < 8) return 2;
  if (il < 14) return 8;
  if (il < 20) return 14;
  return 20;
}
__host__ __device__ __forceinline__ int ds41_kv_slot(int il) {
  int s = ds41_kv_src(il);
  return s == 2 ? 0 : s == 8 ? 1 : s == 14 ? 2 : s == 20 ? 3 : -1;
}
__host__ __device__ __forceinline__ int ds41_topk_src(int il) {
  if (il < 2) return -1;
  if (il < 8) return 2;
  if (il < 14) return 8;
  if (il < 20) return 14;
  return 20 + ((il - 20) & ~3); // 20, 24, 28, 32, 36
}
__host__ __device__ __forceinline__ int ds41_eng_idx(int il) {
  return il == 1 ? 0 : (il == 14 ? 1 : -1);
}
__host__ __device__ __forceinline__ int ds41_tap_idx(int il) {
  return (il >= 37 && il <= 39) ? (il - 37) : -1;
}
