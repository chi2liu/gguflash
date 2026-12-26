#pragma once
// TP=8 DeepSeek-V4.1-Flash + DSpark model loader, execution engine, and CUDA Graph runner.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <omp.h>
#include "model/deepseek41/dims.cuh"
#include "model/deepseek41/qmat_mma.cuh"
#include "model/deepseek41/p2p.cuh"
#include "model/deepseek41/kernels.cuh"

namespace ds41 {

static constexpr int MAX_PREFILL_CHUNK = 32;
static constexpr int SCORE_BUCKETS[4]  = {0, 1024, 4096, 16384}; // graph buckets for indexer n_vis

static inline float* upload_f32(const Gguf& g, const std::string& name) {
  auto it = g.tensors.find(name);
  if (it == g.tensors.end()) { fprintf(stderr, "ds41: missing F32 tensor %s\n", name.c_str()); exit(1); }
  const Tensor& t = it->second;
  size_t ne = 1; for (auto d : t.dims) ne *= d;
  float* d = nullptr; CK(cudaMalloc(&d, ne * sizeof(float)));
  if (t.type == 0) {
    CK(cudaMemcpy(d, g.tdata(t), ne * sizeof(float), cudaMemcpyHostToDevice));
  } else if (t.type == 30) { // BF16 -> F32
    const uint16_t* src = reinterpret_cast<const uint16_t*>(g.tdata(t));
    std::vector<float> tmp(ne);
    for (size_t i = 0; i < ne; i++) {
      uint32_t u = (uint32_t)src[i] << 16;
      memcpy(&tmp[i], &u, 4);
    }
    CK(cudaMemcpy(d, tmp.data(), ne * sizeof(float), cudaMemcpyHostToDevice));
  } else if (t.type == 1) { // F16 -> F32
    const __half* src = reinterpret_cast<const __half*>(g.tdata(t));
    std::vector<float> tmp(ne);
    for (size_t i = 0; i < ne; i++) tmp[i] = __half2float(src[i]);
    CK(cudaMemcpy(d, tmp.data(), ne * sizeof(float), cudaMemcpyHostToDevice));
  } else {
    fprintf(stderr, "ds41: expected F32/BF16/F16 for %s, got type %d\n", name.c_str(), t.type); exit(1);
  }
  return d;
}

static inline QMat upload_q2d(const Gguf& g, const std::string& name, int row0, int N, int k0, int K,
                              uint8_t*& stage, size_t& cap, cudaStream_t st) {
  auto it = g.tensors.find(name);
  if (it == g.tensors.end()) { fprintf(stderr, "ds41: missing 2D tensor %s\n", name.c_str()); exit(1); }
  const Tensor& t = it->second;
  const int K_full = (int)t.dims[0], N_full = (int)t.dims[1];
  return qm_upload_2d(t.type, g.tdata(t), N_full, K_full, row0, N, k0, K, stage, cap, st);
}

static inline QMat upload_q3d(const Gguf& g, const std::string& name, int row0, int N, int k0, int K,
                              uint8_t*& stage, size_t& cap, cudaStream_t st) {
  auto it = g.tensors.find(name);
  if (it == g.tensors.end()) { fprintf(stderr, "ds41: missing 3D tensor %s\n", name.c_str()); exit(1); }
  const Tensor& t = it->second;
  const int K_full = (int)t.dims[0], N_full = (int)t.dims[1], E = (int)t.dims[2];
  return qm_upload_3d(t.type, g.tdata(t), E, N_full, K_full, row0, N, k0, K, stage, cap, st);
}

// ================================================================== Target Layer Weights (Per GPU)
struct TargetLayerW {
  // Norms / biases / sinks / mHC / router (F32)
  float *attn_norm = nullptr, *q_a_norm = nullptr, *kv_a_norm = nullptr, *attn_sinks = nullptr;
  float *ffn_norm = nullptr, *gate_inp = nullptr, *exp_probs_b = nullptr;
  float *hc_attn_fn = nullptr, *hc_attn_base = nullptr, *hc_attn_scale = nullptr;
  float *hc_ffn_fn  = nullptr, *hc_ffn_base  = nullptr, *hc_ffn_scale  = nullptr;

  // Dense / Attention / MoE QMats
  QMat wq_a, wq_b, wkv, wo_a[2], wo_b;
  QMat gate_exps, up_exps, down_exps;
  QMat gate_shexp, up_shexp, down_shexp;

  // Optional Engram (L1, L14)
  bool has_engram = false;
  int engram_idx = -1;
  float* engram_gate = nullptr; // [4, 5120]
  QMat engram_kv;               // [3200, 6144] (row-sharded 25600 / 8)

  // Optional KV Compressor (L2, L8, L14, L20) & Lightning Indexer (L2, 8, 14, 20, 24, 28, 32, 36)
  int ratio = 0;       // 0, 2, or 1
  int kv_slot = -1;    // 0..3 for KV source/consumer
  bool is_kv_src = false;
  bool is_idx_src = false;
  QMat comp_kv, comp_gate; // BF16 [512, 5120]
  float* comp_norm = nullptr; // F32 [512]
  QMat idx_k, idx_qb, idx_proj; // BF16
  float* idx_k_norm = nullptr;  // F32 [128]
};

// ================================================================== DSpark Layer Weights (Per GPU)
struct DSparkLayerW {
  float *attn_norm = nullptr, *q_a_norm = nullptr, *kv_a_norm = nullptr, *attn_sinks = nullptr;
  float *ffn_norm = nullptr, *gate_inp = nullptr, *exp_probs_b = nullptr;
  float *hc_attn_fn = nullptr, *hc_attn_base = nullptr, *hc_attn_scale = nullptr;
  float *hc_ffn_fn  = nullptr, *hc_ffn_base  = nullptr, *hc_ffn_scale  = nullptr;
  QMat wq_a, wq_b, wkv, wo_a[2], wo_b;
  QMat gate_exps, up_exps, down_exps;
  QMat gate_shexp, up_shexp, down_shexp;
};

// ================================================================== Per-GPU Runtime State & Scratch
struct GpuState {
  int rank = 0;
  cudaStream_t st = nullptr, st2 = nullptr;
  cudaEvent_t ev_a = nullptr, ev_b = nullptr;

  // Target weights
  uint8_t* embd_raw = nullptr;  // [D_VOC, D_H] Q8_0/Q6_K/Q5_K/Q4_K (replicated)
  int embd_type = 8;
  QMat lm_head;                 // [vocl, D_H] (row-sharded)
  float* out_norm = nullptr;    // [D_H] F32
  uint8_t* ple_shard = nullptr; // P2P-sharded Engram table
  EngramDev edev{};
  TargetLayerW tl[D_NL];

  // DSpark weights (optional)
  bool has_dspark = false;
  QMat ds_fc;                        // [hl, DS_FC_K] row-sharded 5120 / 8 = 640
  float* ds_enc_norm = nullptr;      // [D_H]
  float* ds_out_norm = nullptr;      // [D_H]
  __nv_bfloat16* ds_w1 = nullptr;    // [D_VOC, DS_MRANK] replicated
  __nv_bfloat16* ds_w2 = nullptr;    // [vocl, DS_MRANK] row-sharded
  float* ds_conf_proj = nullptr;     // [D_H + DS_MRANK]
  DSparkLayerW dl[DS_NL];

  // KV caches (all FP16 for 2x bandwidth, strictly row-invariant)
  int maxctx = 16384;
  int max_comp = 16384;
  half* raw_k[D_NL] = {};            // [maxctx, D_HD]
  half* comp_k[4]   = {};            // [max_comp, D_HD]
  half* comp_ik[4]  = {};            // [max_comp, D_IDX_D]
  float* comp_ring_kv[4] = {};       // [D_CSTATE_RING, D_HD]
  float* comp_ring_sc[4] = {};       // [D_CSTATE_RING, D_HD]
  half* ds_ctx_k[DS_NL] = {};        // [maxctx, D_HD]

  // Token history for Engram (device)
  int* tok_hist = nullptr;           // [maxctx + 32]

  // Dynamic input buffers (for CUDA Graph compatibility)
  int* d_toks = nullptr;             // [MAX_PREFILL_CHUNK]
  int* d_pos  = nullptr;             // [MAX_PREFILL_CHUNK]

  // Shared activation workspace (sized for MAX_PREFILL_CHUNK)
  float *H_a = nullptr, *H_b = nullptr;            // [R, 4, D_H]
  float *hc_inv_rms = nullptr, *hc_mix = nullptr;  // [R], [R, 24]
  float *hc_pre_a = nullptr, *hc_pre_b = nullptr;  // [R, 4] (lagged ping-pong)
  float *hc_post = nullptr, *hc_comb = nullptr;    // [R, 4], [R, 16]
  float *cur_f32 = nullptr;                        // [R, D_H]
  float *q_a = nullptr, *q_b = nullptr;            // [R, 1280], [R, 4096]
  float *kv_tmp = nullptr, *attn_out = nullptr;    // [R, 512], [R, 4096]
  float *wo_a_out = nullptr, *wo_b_part = nullptr; // [R, 1024], [R, 5120]
  float *sub_out = nullptr;                        // [R, 5120]
  float *eng_loc = nullptr, *eng_full = nullptr;   // [R, 3200], [R, 25600]
  float *comp_skv = nullptr, *comp_ssc = nullptr;  // [R, 512]
  float *comp_raw = nullptr, *comp_ik_tmp = nullptr; // [R, 512], [R, 128]
  float *idx_q = nullptr, *idx_w = nullptr;        // [R, 4096], [R, 32]
  float *idx_scores = nullptr;                     // [R, max_comp]
  int   *topk_ids = nullptr, *topk_cnt = nullptr;  // [R, 512], [R]
  uint8_t *cand_mask = nullptr;                    // [R, max_comp / 8]

  // MoE workspace
  float *router_lg = nullptr;                      // [R, D_E]
  int   *exp_ids = nullptr;                        // [R * D_TOPK]
  float *exp_w   = nullptr;                        // [R * D_TOPK]
  float *rt_gate = nullptr, *rt_up = nullptr;      // [R * D_TOPK, ffl]
  float *sh_gate = nullptr, *sh_up = nullptr;      // [R, ffl]
  uint32_t *q_moe_loc = nullptr;                   // [R*(D_TOPK+1), 9 * 9]
  float *rt_down = nullptr, *sh_down = nullptr;    // [R * D_TOPK, hl], [R, hl]
  float *ffn_out_loc = nullptr;                    // [R, hl]

  // Quantized activation buffers (sized for max K = 15360 and max MoE slots)
  int8_t *xB_dense = nullptr; float *xsc_dense = nullptr;
  int8_t *xB_moe   = nullptr; float *xsc_moe   = nullptr;
  int8_t *xB_sh    = nullptr; float *xsc_sh    = nullptr;

  // Target taps [MAX_PREFILL_CHUNK, DS_FC_K] + Logits [MAX_PREFILL_CHUNK, vocl]
  float *taps = nullptr;
  float *logits_loc = nullptr;
  ValIdx *local_vi = nullptr;
  int *argmax_out = nullptr;                       // [MAX_PREFILL_CHUNK]

  // DSpark scratch
  float *ds_fc_loc = nullptr, *ds_main_x = nullptr; // [MAX_PREFILL_CHUNK, hl], [MAX_PREFILL_CHUNK, D_H]
  float *ds_blk_k = nullptr;                        // [DS_BLK, D_HD]
  float *ds_hidden = nullptr;                       // [DS_BLK, D_H] (un-normed collapsed)
  ValIdx *ds_markov_part = nullptr;                 // [64]
  int *ds_draft_toks = nullptr;                     // [DS_BLK + 1] (slot 0 = anchor, slots 1..5 = drafted!)
  float *ds_confs = nullptr;                        // [DS_BLK]

  // CUDA Graphs: target[R 1..6][score_bucket 0..3], inject[R 1..6], draft
  cudaGraphExec_t g_target[D_MAX_VERIFY + 1][4] = {};
  cudaGraphExec_t g_inject[D_MAX_VERIFY + 1] = {};
  cudaGraphExec_t g_draft = nullptr;
};

struct Engine {
  P2PCtx p2p;
  GpuState gs[D_MAX_NG];
  int tp = 8;
  int nhl = 8, nog_l = 1, qbl = 4096, olora_l = 1024;
  int ffl = 288, hl = 640, vocl = 16160, eng_kvl = 3200;
  size_t xB_og_stride = 0, xsc_og_stride = 0;
  int maxctx = 16384;
  bool has_dspark = false;
  bool use_graphs = true;
  bool ple_cpu = false;
  void* h_ple_chunks[D_MAX_NG] = {};
  // Shared host staging for fast multi-GPU sync
  int* h_toks_pin = nullptr;
  int* h_pos_pin  = nullptr;
  int* h_inj_pos_pin = nullptr;
  int* h_out_pin  = nullptr;
  float* h_conf_pin = nullptr;
  int pad_cid = 0;

  void init(const char* target_path, const char* dspark_path, int ctx_len,
            int req_tp = 0, int ple_mode = 0, const char* ple_gguf_path = nullptr) {
    maxctx = ctx_len;
    int ndev = 0; CK(cudaGetDeviceCount(&ndev));
    tp = (req_tp > 0) ? req_tp : ((ndev >= 8) ? 8 : 4);
    if (tp != 4 && tp != 8) { fprintf(stderr, "[ds41] ERROR: --tp must be 4 or 8 (got %d)\n", tp); exit(1); }
    nhl     = D_NH / tp;
    nog_l   = D_OG / tp;
    qbl     = nhl * D_HD;
    olora_l = nog_l * D_OLORA;
    ffl     = D_FF / tp;
    hl      = D_H / tp;
    vocl    = D_VOC / tp;
    eng_kvl = D_ENG_KV / tp;
    const int max_nt_s = (MAX_PREFILL_CHUNK + 7) / 8;
    xB_og_stride  = (size_t)max_nt_s * (D_OGDIM >> 5) * 32 * 8;
    xsc_og_stride = (size_t)max_nt_s * (D_OGDIM >> 5) * 8;

    p2p.init(tp);
    CK(cudaSetDevice(0));
    CK(cudaMallocHost(&h_toks_pin, MAX_PREFILL_CHUNK * sizeof(int)));
    CK(cudaMallocHost(&h_pos_pin,  MAX_PREFILL_CHUNK * sizeof(int)));
    CK(cudaMallocHost(&h_inj_pos_pin, MAX_PREFILL_CHUNK * sizeof(int)));
    CK(cudaMallocHost(&h_out_pin,  MAX_PREFILL_CHUNK * sizeof(int)));
    CK(cudaMallocHost(&h_conf_pin, DS_BLK * sizeof(float)));

    fprintf(stderr, "[ds41] Loading target GGUF: %s\n", target_path);
    Gguf tg = load_gguf(target_path);
    if (tg.sval["general.architecture"] != "deepseek41") {
      fprintf(stderr, "[ds41] WARNING: architecture is '%s' (expected 'deepseek41')\n", tg.sval["general.architecture"].c_str());
    }
    Gguf dg;
    if (dspark_path && dspark_path[0]) {
      fprintf(stderr, "[ds41] Loading DSpark GGUF: %s\n", dspark_path);
      dg = load_gguf(dspark_path);
      has_dspark = true;
    }

    // Extract Engram metadata
    const auto& tok_map_v = tg.aval.at("deepseek41.engram.token_map");
    const auto& mults_v   = tg.uaval.at("deepseek41.ple.layer_multipliers");
    const auto& offs_v    = tg.uaval.at("deepseek41.ple.head_offsets");
    const auto& primes_v  = tg.uaval.at("deepseek41.ple.head_vocab_sizes");
    const int pad_tid     = (int)tg.nval.at("deepseek41.engram.pad_token_id");
    pad_cid = tok_map_v.at(pad_tid);
    std::vector<uint32_t> offs_u32(offs_v.size()), primes_u32(primes_v.size());
    for (size_t i = 0; i < offs_v.size(); i++) { offs_u32[i] = (uint32_t)offs_v[i]; primes_u32[i] = (uint32_t)primes_v[i]; }

    Gguf pg;
    const Gguf* ple_g = &tg;
    if (ple_gguf_path && ple_gguf_path[0]) {
      fprintf(stderr, "[ds41] Loading separate Engram PLE GGUF: %s\n", ple_gguf_path);
      pg = load_gguf(ple_gguf_path);
      ple_g = &pg;
    }
    auto pit = ple_g->tensors.find("per_layer_token_embd.weight");
    if (pit == ple_g->tensors.end()) {
      fprintf(stderr, "[ds41] ERROR: missing per_layer_token_embd.weight (pass --ple-gguf for split Engram models)\n");
      exit(1);
    }
    const Tensor& ple_t = pit->second;
    const int ple_type = ple_t.type;
    const int ple_row_bytes = (ple_type == 13) ? 176 : (ple_type == 20) ? 144 : (ple_type == 14) ? 210 : (ple_type == 8) ? 272 : 0;
    const char* ple_tname   = (ple_type == 13) ? "Q5_K" : (ple_type == 20) ? "IQ4_NL" : (ple_type == 14) ? "Q6_K" : (ple_type == 8) ? "Q8_0" : "UNKNOWN";
    if (!ple_row_bytes) { fprintf(stderr, "[ds41] ERROR: unsupported PLE type %d\n", ple_type); exit(1); }
    const uint64_t ple_rows = ple_t.dims[1];
    const uint64_t ple_rpg  = (ple_rows + tp - 1) / tp;
    const double ple_gib = (double)ple_rows * ple_row_bytes / (1024.0*1024.0*1024.0);

    // Estimate non-PLE weight footprint to auto-enable --ple-cpu when TP=4 would exceed VRAM
    size_t tot_file_bytes = 0;
    for (size_t sz : tg.sizes) tot_file_bytes += sz;
    double non_ple_gib = (double)tot_file_bytes / (1024.0*1024.0*1024.0);
    if (ple_g == &tg) non_ple_gib = std::max(0.0, non_ple_gib - ple_gib);
    size_t free_b0 = 0, tot_b0 = 0;
    CK(cudaSetDevice(0)); CK(cudaMemGetInfo(&free_b0, &tot_b0));
    const double gpu_gib = (double)tot_b0 / (1024.0*1024.0*1024.0);
    const double est_gpu_with_ple = (non_ple_gib + ple_gib) / tp + 6.0;
    if (ple_mode == 1) ple_cpu = true;
    else if (ple_mode == 2) ple_cpu = false;
    else ple_cpu = (est_gpu_with_ple > gpu_gib - 4.0);

    fprintf(stderr, "[ds41] TP=%d | Engram PLE: type=%d (%s) rows=%llu (%.2f GiB total) | placement=%s%s\n",
            tp, ple_type, ple_tname, (unsigned long long)ple_rows, ple_gib,
            ple_cpu ? "CPU-ZeroCopy(PCIe)" : "GPU-HBM(NVLink)",
            (ple_mode == 0 && ple_cpu) ? " [auto for VRAM fit]" : "");

    // Prepare CPU zero-copy pinned Engram chunks if ple_cpu
    double t0 = omp_get_wtime();
    if (ple_cpu) {
      const uint8_t* ple_src = ple_g->tdata(ple_t);
#pragma omp parallel for num_threads(tp)
      for (int p = 0; p < tp; p++) {
        const uint64_t r0 = (uint64_t)p * ple_rpg;
        const uint64_t rc = (r0 < ple_rows) ? std::min(ple_rpg, ple_rows - r0) : 0;
        const size_t cbytes = (size_t)ple_rpg * ple_row_bytes;
        void* ptr = nullptr;
        if (posix_memalign(&ptr, 4096, cbytes) != 0 || !ptr) {
          fprintf(stderr, "[ds41] ERROR: posix_memalign(%.2f GiB) failed for PLE chunk %d\n", cbytes / 1073741824.0, p);
          exit(1);
        }
        if (rc) memcpy(ptr, ple_src + r0 * ple_row_bytes, (size_t)rc * ple_row_bytes);
        h_ple_chunks[p] = ptr;
      }
      CK(cudaSetDevice(0));
      for (int p = 0; p < tp; p++) {
        const size_t cbytes = (size_t)ple_rpg * ple_row_bytes;
        cudaError_t er = cudaHostRegister(h_ple_chunks[p], cbytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (er != cudaSuccess) {
          fprintf(stderr, "[ds41] ERROR: cudaHostRegister(PLE chunk %d, %.2f GiB) failed: %s (check ulimit -l)\n",
                  p, cbytes / 1073741824.0, cudaGetErrorString(er));
          exit(1);
        }
      }
    }

    // Parallel load across all TP GPUs!
#pragma omp parallel for num_threads(tp)
    for (int g = 0; g < tp; g++) {
      CK(cudaSetDevice(g));
      GpuState& s = gs[g];
      s.rank = g;
      s.maxctx = maxctx;
      s.max_comp = maxctx;
      s.has_dspark = has_dspark;
      CK(cudaStreamCreateWithFlags(&s.st, cudaStreamNonBlocking));
      CK(cudaStreamCreateWithFlags(&s.st2, cudaStreamNonBlocking));
      CK(cudaEventCreateWithFlags(&s.ev_a, cudaEventDisableTiming));
      CK(cudaEventCreateWithFlags(&s.ev_b, cudaEventDisableTiming));

      uint8_t* stage = nullptr; size_t stage_cap = 0;

      // 1) Token embedding (replicated Q8_0/Q6_K/Q5_K/Q4_K) + lm_head (row-sharded) + output_norm
      {
        const Tensor& te = tg.tensors.at("token_embd.weight");
        int bby = 0, bel = 0; qm_ggml_geom(te.type, bby, bel);
        if (te.type != 8 && te.type != 14 && te.type != 13 && te.type != 12) {
          fprintf(stderr, "ds41: unsupported token_embd type %d\n", te.type); exit(1);
        }
        s.embd_type = te.type;
        const size_t sz = (size_t)D_VOC * (D_H / bel) * bby;
        CK(cudaMalloc(&s.embd_raw, sz));
        CK(cudaMemcpyAsync(s.embd_raw, tg.tdata(te), sz, cudaMemcpyHostToDevice, s.st));
        s.lm_head  = upload_q2d(tg, "output.weight", g * vocl, vocl, 0, D_H, stage, stage_cap, s.st);
        s.out_norm = upload_f32(tg, "output_norm.weight");
      }

      // 2) Engram PLE shard (GPU HBM or CPU zero-copy)
      {
        if (!ple_cpu) {
          const uint64_t r0 = (uint64_t)g * ple_rpg;
          const uint64_t rc = (r0 < ple_rows) ? std::min(ple_rpg, ple_rows - r0) : 0;
          CK(cudaMalloc(&s.ple_shard, (size_t)ple_rpg * ple_row_bytes));
          if (rc) CK(cudaMemcpyAsync(s.ple_shard, ple_g->tdata(ple_t) + r0 * ple_row_bytes,
                                     (size_t)rc * ple_row_bytes, cudaMemcpyHostToDevice, s.st));
        }
        int* d_tmap = nullptr; uint64_t* d_mults = nullptr; uint32_t *d_offs = nullptr, *d_pr = nullptr;
        CK(cudaMalloc(&d_tmap,  tok_map_v.size() * sizeof(int)));
        CK(cudaMalloc(&d_mults, mults_v.size()   * sizeof(uint64_t)));
        CK(cudaMalloc(&d_offs,  offs_u32.size()  * sizeof(uint32_t)));
        CK(cudaMalloc(&d_pr,    primes_u32.size()* sizeof(uint32_t)));
        CK(cudaMemcpyAsync(d_tmap,  tok_map_v.data(),  tok_map_v.size() * sizeof(int),      cudaMemcpyHostToDevice, s.st));
        CK(cudaMemcpyAsync(d_mults, mults_v.data(),    mults_v.size()   * sizeof(uint64_t), cudaMemcpyHostToDevice, s.st));
        CK(cudaMemcpyAsync(d_offs,  offs_u32.data(),   offs_u32.size()  * sizeof(uint32_t), cudaMemcpyHostToDevice, s.st));
        CK(cudaMemcpyAsync(d_pr,    primes_u32.data(), primes_u32.size()* sizeof(uint32_t), cudaMemcpyHostToDevice, s.st));
        s.edev.ple_type = ple_type; s.edev.row_bytes = ple_row_bytes; s.edev.rows_per_gpu = ple_rpg;
        s.edev.tok_map = d_tmap; s.edev.mults = d_mults; s.edev.offs = d_offs; s.edev.primes = d_pr; s.edev.pad_cid = pad_cid;
      }

      // 3) 40 Target Layers
      for (int il = 0; il < D_NL; il++) {
        TargetLayerW& w = s.tl[il];
        char pfx[32]; snprintf(pfx, sizeof pfx, "blk.%d.", il);
        std::string P(pfx);
        w.attn_norm   = upload_f32(tg, P + "attn_norm.weight");
        w.q_a_norm    = upload_f32(tg, P + "attn_q_a_norm.weight");
        w.kv_a_norm   = upload_f32(tg, P + "attn_kv_a_norm.weight");
        w.attn_sinks  = upload_f32(tg, P + "attn_sinks.weight");
        w.ffn_norm    = upload_f32(tg, P + "ffn_norm.weight");
        w.gate_inp    = upload_f32(tg, P + "ffn_gate_inp.weight");
        w.exp_probs_b = upload_f32(tg, P + "exp_probs_b.bias");
        w.hc_attn_fn    = upload_f32(tg, P + "hc_attn_fn.weight");
        w.hc_attn_base  = upload_f32(tg, P + "hc_attn_base.weight");
        w.hc_attn_scale = upload_f32(tg, P + "hc_attn_scale.weight");
        w.hc_ffn_fn     = upload_f32(tg, P + "hc_ffn_fn.weight");
        w.hc_ffn_base   = upload_f32(tg, P + "hc_ffn_base.weight");
        w.hc_ffn_scale  = upload_f32(tg, P + "hc_ffn_scale.weight");

        w.wq_a = upload_q2d(tg, P + "attn_q_a.weight",      0,           D_QLORA, 0,           D_H,     stage, stage_cap, s.st);
        w.wq_b = upload_q2d(tg, P + "attn_q_b.weight",      g * qbl,     qbl,     0,           D_QLORA, stage, stage_cap, s.st);
        w.wkv  = upload_q2d(tg, P + "attn_kv.weight",       0,           D_HD,    0,           D_H,     stage, stage_cap, s.st);
        for (int og = 0; og < nog_l; og++)
          w.wo_a[og] = upload_q2d(tg, P + "attn_output_a.weight", (g * nog_l + og) * D_OLORA, D_OLORA, 0, D_OGDIM, stage, stage_cap, s.st);
        w.wo_b = upload_q2d(tg, P + "attn_output_b.weight", 0,           D_H,     g * olora_l, olora_l, stage, stage_cap, s.st);

        w.gate_exps  = upload_q3d(tg, P + "ffn_gate_exps.weight",  g * ffl, ffl, 0, D_H,  stage, stage_cap, s.st);
        w.up_exps    = upload_q3d(tg, P + "ffn_up_exps.weight",    g * ffl, ffl, 0, D_H,  stage, stage_cap, s.st);
        w.down_exps  = upload_q3d(tg, P + "ffn_down_exps.weight",  g * hl,  hl,  0, D_FF, stage, stage_cap, s.st);
        w.gate_shexp = upload_q2d(tg, P + "ffn_gate_shexp.weight", g * ffl, ffl, 0, D_H,  stage, stage_cap, s.st);
        w.up_shexp   = upload_q2d(tg, P + "ffn_up_shexp.weight",   g * ffl, ffl, 0, D_H,  stage, stage_cap, s.st);
        w.down_shexp = upload_q2d(tg, P + "ffn_down_shexp.weight", g * hl,  hl,  0, D_FF, stage, stage_cap, s.st);

        // Engram
        w.engram_idx = ds41_eng_idx(il);
        if (w.engram_idx >= 0) {
          w.has_engram = true;
          w.engram_gate = upload_f32(tg, P + "engram_gate.weight");
          w.engram_kv   = upload_q2d(tg, P + "engram_kv.weight", g * eng_kvl, eng_kvl, 0, D_ENG_DIM, stage, stage_cap, s.st);
        }

        // Compressed KV + Lightning Indexer
        w.ratio   = ds41_ratio(il);
        w.kv_slot = ds41_kv_slot(il);
        w.is_kv_src  = (ds41_kv_src(il) == il);
        w.is_idx_src = (ds41_topk_src(il) == il);
        if (w.is_kv_src) {
          w.comp_kv   = upload_q2d(tg, P + "attn_compressor_kv.weight", 0, D_HD, 0, D_H, stage, stage_cap, s.st);
          if (w.ratio == 2)
            w.comp_gate = upload_q2d(tg, P + "attn_compressor_gate.weight", 0, D_HD, 0, D_H, stage, stage_cap, s.st);
          w.comp_norm  = upload_f32(tg, P + "attn_compressor_norm.weight");
          w.idx_k      = upload_q2d(tg, P + "indexer.attn_k.weight", 0, D_IDX_D, 0, D_HD, stage, stage_cap, s.st);
          w.idx_k_norm = upload_f32(tg, P + "indexer.k_norm.weight");
        }
        if (w.is_idx_src) {
          w.idx_qb   = upload_q2d(tg, P + "indexer.attn_q_b.weight", 0, D_IDX_H * D_IDX_D, 0, D_QLORA, stage, stage_cap, s.st);
          w.idx_proj = upload_q2d(tg, P + "indexer.proj.weight",     0, D_IDX_H,           0, D_H,     stage, stage_cap, s.st);
        }
      }

      // 4) Optional DSpark weights (3 layers + fc + markov + conf)
      if (has_dspark) {
        s.ds_fc        = upload_q2d(dg, "fc.weight", g * hl, hl, 0, DS_FC_K, stage, stage_cap, s.st);
        s.ds_enc_norm  = upload_f32(dg, "enc.output_norm.weight");
        s.ds_out_norm  = upload_f32(dg, "output_norm.weight");
        s.ds_conf_proj = upload_f32(dg, "conf_proj.weight");
        {
          const Tensor& tw1 = dg.tensors.at("markov_w1.weight");
          const size_t sz1 = (size_t)D_VOC * DS_MRANK * 2;
          CK(cudaMalloc(&s.ds_w1, sz1));
          CK(cudaMemcpyAsync(s.ds_w1, dg.tdata(tw1), sz1, cudaMemcpyHostToDevice, s.st));
          const Tensor& tw2 = dg.tensors.at("markov_w2.weight");
          const size_t sz2 = (size_t)vocl * DS_MRANK * 2;
          CK(cudaMalloc(&s.ds_w2, sz2));
          CK(cudaMemcpyAsync(s.ds_w2, dg.tdata(tw2) + (size_t)g * vocl * DS_MRANK * 2, sz2, cudaMemcpyHostToDevice, s.st));
        }
        for (int il = 0; il < DS_NL; il++) {
          DSparkLayerW& w = s.dl[il];
          char pfx[32]; snprintf(pfx, sizeof pfx, "blk.%d.", il);
          std::string P(pfx);
          w.attn_norm   = upload_f32(dg, P + "attn_norm.weight");
          w.q_a_norm    = upload_f32(dg, P + "attn_q_a_norm.weight");
          w.kv_a_norm   = upload_f32(dg, P + "attn_kv_a_norm.weight");
          w.attn_sinks  = upload_f32(dg, P + "attn_sinks.weight");
          w.ffn_norm    = upload_f32(dg, P + "ffn_norm.weight");
          w.gate_inp    = upload_f32(dg, P + "ffn_gate_inp.weight");
          w.exp_probs_b = upload_f32(dg, P + "exp_probs_b.bias");
          w.hc_attn_fn    = upload_f32(dg, P + "hc_attn_fn.weight");
          w.hc_attn_base  = upload_f32(dg, P + "hc_attn_base.weight");
          w.hc_attn_scale = upload_f32(dg, P + "hc_attn_scale.weight");
          w.hc_ffn_fn     = upload_f32(dg, P + "hc_ffn_fn.weight");
          w.hc_ffn_base   = upload_f32(dg, P + "hc_ffn_base.weight");
          w.hc_ffn_scale  = upload_f32(dg, P + "hc_ffn_scale.weight");

          w.wq_a = upload_q2d(dg, P + "attn_q_a.weight",      0,           D_QLORA, 0,           D_H,     stage, stage_cap, s.st);
          w.wq_b = upload_q2d(dg, P + "attn_q_b.weight",      g * qbl,     qbl,     0,           D_QLORA, stage, stage_cap, s.st);
          w.wkv  = upload_q2d(dg, P + "attn_kv.weight",       0,           D_HD,    0,           D_H,     stage, stage_cap, s.st);
          for (int og = 0; og < nog_l; og++)
            w.wo_a[og] = upload_q2d(dg, P + "attn_output_a.weight", (g * nog_l + og) * D_OLORA, D_OLORA, 0, D_OGDIM, stage, stage_cap, s.st);
          w.wo_b = upload_q2d(dg, P + "attn_output_b.weight", 0,           D_H,     g * olora_l, olora_l, stage, stage_cap, s.st);

          w.gate_exps  = upload_q3d(dg, P + "ffn_gate_exps.weight",  g * ffl, ffl, 0, D_H,  stage, stage_cap, s.st);
          w.up_exps    = upload_q3d(dg, P + "ffn_up_exps.weight",    g * ffl, ffl, 0, D_H,  stage, stage_cap, s.st);
          w.down_exps  = upload_q3d(dg, P + "ffn_down_exps.weight",  g * hl,  hl,  0, D_FF, stage, stage_cap, s.st);
          w.gate_shexp = upload_q2d(dg, P + "ffn_gate_shexp.weight", g * ffl, ffl, 0, D_H,  stage, stage_cap, s.st);
          w.up_shexp   = upload_q2d(dg, P + "ffn_up_shexp.weight",   g * ffl, ffl, 0, D_H,  stage, stage_cap, s.st);
          w.down_shexp = upload_q2d(dg, P + "ffn_down_shexp.weight", g * hl,  hl,  0, D_FF, stage, stage_cap, s.st);
        }
      }

      if (stage) CK(cudaFree(stage));

      // 5) Allocate KV caches & workspace
      for (int il = 0; il < D_NL; il++) CK(cudaMalloc(&s.raw_k[il], (size_t)maxctx * D_HD * sizeof(half)));
      for (int cs = 0; cs < 4; cs++) {
        CK(cudaMalloc(&s.comp_k[cs],       (size_t)s.max_comp * D_HD    * sizeof(half)));
        CK(cudaMalloc(&s.comp_ik[cs],      (size_t)s.max_comp * D_IDX_D * sizeof(half)));
        CK(cudaMalloc(&s.comp_ring_kv[cs], (size_t)D_CSTATE_RING * D_HD * sizeof(float)));
        CK(cudaMalloc(&s.comp_ring_sc[cs], (size_t)D_CSTATE_RING * D_HD * sizeof(float)));
      }
      if (has_dspark) {
        for (int il = 0; il < DS_NL; il++) CK(cudaMalloc(&s.ds_ctx_k[il], (size_t)maxctx * D_HD * sizeof(half)));
      }
      CK(cudaMalloc(&s.tok_hist, (size_t)(maxctx + 32) * sizeof(int)));
      CK(cudaMalloc(&s.d_toks, MAX_PREFILL_CHUNK * sizeof(int)));
      CK(cudaMalloc(&s.d_pos,  MAX_PREFILL_CHUNK * sizeof(int)));

      const int MR = MAX_PREFILL_CHUNK;
      CK(cudaMalloc(&s.H_a,       (size_t)MR * D_HCF * sizeof(float)));
      CK(cudaMalloc(&s.H_b,       (size_t)MR * D_HCF * sizeof(float)));
      CK(cudaMalloc(&s.hc_inv_rms,(size_t)MR * 5 * sizeof(float)));
      CK(cudaMalloc(&s.hc_mix,    (size_t)MR * D_HCMIX * 4 * sizeof(float)));
      CK(cudaMalloc(&s.hc_pre_a,  (size_t)MR * D_HC * sizeof(float)));
      CK(cudaMalloc(&s.hc_pre_b,  (size_t)MR * D_HC * sizeof(float)));
      CK(cudaMalloc(&s.hc_post,   (size_t)MR * D_HC * sizeof(float)));
      CK(cudaMalloc(&s.hc_comb,   (size_t)MR * D_HC * D_HC * sizeof(float)));
      CK(cudaMalloc(&s.cur_f32,   (size_t)MR * D_H * sizeof(float)));
      CK(cudaMalloc(&s.q_a,       (size_t)MR * D_QLORA * sizeof(float)));
      CK(cudaMalloc(&s.q_b,       (size_t)MR * qbl * sizeof(float)));
      CK(cudaMalloc(&s.kv_tmp,    (size_t)MR * D_HD * sizeof(float)));
      CK(cudaMalloc(&s.attn_out,  (size_t)MR * qbl * sizeof(float)));
      CK(cudaMalloc(&s.wo_a_out,  (size_t)MR * olora_l * sizeof(float)));
      CK(cudaMalloc(&s.wo_b_part, (size_t)MR * D_H * sizeof(float)));
      CK(cudaMalloc(&s.sub_out,   (size_t)MR * D_H * sizeof(float)));
      CK(cudaMalloc(&s.eng_loc,   (size_t)MR * eng_kvl * sizeof(float)));
      CK(cudaMalloc(&s.eng_full,  (size_t)MR * D_ENG_KV * sizeof(float)));
      CK(cudaMalloc(&s.comp_skv,  (size_t)MR * D_HD * sizeof(float)));
      CK(cudaMalloc(&s.comp_ssc,  (size_t)MR * D_HD * sizeof(float)));
      CK(cudaMalloc(&s.comp_raw,  (size_t)MR * D_HD * sizeof(float)));
      CK(cudaMalloc(&s.comp_ik_tmp,(size_t)MR * D_IDX_D * sizeof(float)));
      CK(cudaMalloc(&s.idx_q,     (size_t)MR * D_IDX_H * D_IDX_D * sizeof(float)));
      CK(cudaMalloc(&s.idx_w,     (size_t)MR * D_IDX_H * sizeof(float)));
      CK(cudaMalloc(&s.idx_scores,(size_t)MR * s.max_comp * sizeof(float)));
      CK(cudaMalloc(&s.topk_ids,  (size_t)MR * D_IDX_TOPK * sizeof(int)));
      CK(cudaMalloc(&s.topk_cnt,  (size_t)MR * sizeof(int)));
      CK(cudaMalloc(&s.cand_mask, (size_t)MR * (s.max_comp / D_CAND_BS + 8)));

      CK(cudaMalloc(&s.router_lg,   (size_t)MR * D_E * sizeof(float)));
      CK(cudaMalloc(&s.exp_ids,     (size_t)MR * D_TOPK * sizeof(int)));
      CK(cudaMalloc(&s.exp_w,       (size_t)MR * D_TOPK * sizeof(float)));
      CK(cudaMalloc(&s.rt_gate,     (size_t)MR * D_TOPK * ffl * sizeof(float)));
      CK(cudaMalloc(&s.rt_up,       (size_t)MR * D_TOPK * ffl * sizeof(float)));
      CK(cudaMalloc(&s.sh_gate,     (size_t)MR * ffl * sizeof(float)));
      CK(cudaMalloc(&s.sh_up,       (size_t)MR * ffl * sizeof(float)));
      CK(cudaMalloc(&s.q_moe_loc,   (size_t)MR * (D_TOPK + 1) * (ffl / 32) * 9 * sizeof(uint32_t)));
      CK(cudaMalloc(&s.rt_down,     (size_t)MR * D_TOPK * hl * sizeof(float)));
      CK(cudaMalloc(&s.sh_down,     (size_t)MR * hl * sizeof(float)));
      CK(cudaMalloc(&s.ffn_out_loc, (size_t)MR * hl * sizeof(float)));

      const int max_nt = (MR + 7) / 8;
      const int max_ng = DS_FC_K / 32; // 480 (covers D_ENG_DIM=6144 and DS_FC_K=15360!)
      CK(cudaMalloc(&s.xB_dense,  (size_t)max_nt * max_ng * 32 * 8));
      CK(cudaMalloc(&s.xsc_dense, (size_t)max_nt * max_ng * 8 * sizeof(float)));
      CK(cudaMemset(s.xB_dense, 0, (size_t)max_nt * max_ng * 32 * 8));
      CK(cudaMemset(s.xsc_dense, 0, (size_t)max_nt * max_ng * 8 * sizeof(float)));

      const int ng_ff = D_FF / 32; // 72
      CK(cudaMalloc(&s.xB_moe,  (size_t)MR * D_TOPK * ng_ff * 32 * 8));
      CK(cudaMalloc(&s.xsc_moe, (size_t)MR * D_TOPK * ng_ff * 8 * sizeof(float)));
      CK(cudaMemset(s.xB_moe, 0, (size_t)MR * D_TOPK * ng_ff * 32 * 8));
      CK(cudaMemset(s.xsc_moe, 0, (size_t)MR * D_TOPK * ng_ff * 8 * sizeof(float)));
      CK(cudaMalloc(&s.xB_sh,  (size_t)max_nt * ng_ff * 32 * 8));
      CK(cudaMalloc(&s.xsc_sh, (size_t)max_nt * ng_ff * 8 * sizeof(float)));
      CK(cudaMemset(s.xB_sh, 0, (size_t)max_nt * ng_ff * 32 * 8));
      CK(cudaMemset(s.xsc_sh, 0, (size_t)max_nt * ng_ff * 8 * sizeof(float)));

      CK(cudaMalloc(&s.taps,       (size_t)MR * DS_FC_K * sizeof(float)));
      CK(cudaMalloc(&s.logits_loc, (size_t)MR * vocl * sizeof(float)));
      CK(cudaMalloc(&s.local_vi,   (size_t)MR * sizeof(ValIdx)));
      CK(cudaMalloc(&s.argmax_out, (size_t)MR * sizeof(int)));

      CK(cudaMalloc(&s.ds_fc_loc,     (size_t)MR * hl * sizeof(float)));
      CK(cudaMalloc(&s.ds_main_x,     (size_t)MR * D_H * sizeof(float)));
      CK(cudaMalloc(&s.ds_blk_k,      (size_t)DS_BLK * D_HD * sizeof(float)));
      CK(cudaMalloc(&s.ds_hidden,     (size_t)DS_BLK * D_H * sizeof(float)));
      CK(cudaMalloc(&s.ds_markov_part, 64 * sizeof(ValIdx)));
      CK(cudaMalloc(&s.ds_draft_toks, (DS_BLK + 1) * sizeof(int)));
      CK(cudaMalloc(&s.ds_confs,       DS_BLK * sizeof(float)));

      CK(cudaStreamSynchronize(s.st));
    }

    // Wire Engram shard pointers (NVLink P2P HBM or PCIe zero-copy pinned DRAM)
    for (int g = 0; g < tp; g++) {
      CK(cudaSetDevice(g));
      for (int p = 0; p < tp; p++) {
        if (ple_cpu) {
          void* dp = nullptr;
          CK(cudaHostGetDevicePointer(&dp, h_ple_chunks[p], 0));
          gs[g].edev.shards[p] = (const uint8_t*)dp;
        } else {
          gs[g].edev.shards[p] = gs[p].ple_shard;
        }
      }
    }

    size_t free_b = 0, tot_b = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemGetInfo(&free_b, &tot_b));
    fprintf(stderr, "[ds41] Loaded (TP=%d, ple=%s) in %.1f s | GPU0 VRAM: %.2f / %.2f GiB used (maxctx=%d, dspark=%s)\n", tp, ple_cpu ? "CPU" : "GPU",
            omp_get_wtime() - t0, (tot_b - free_b) / (1024.0*1024.0*1024.0), tot_b / (1024.0*1024.0*1024.0),
            maxctx, has_dspark ? "yes" : "no");
  }

  // ================================================================== Single-GPU Target Forward (stream-recordable!)
  void enqueue_target_gpu(int g, int R, int score_cap, bool record_taps, bool do_lm_head) {
    GpuState& s = gs[g];
    const P2PDev& pd = p2p.dev[g];
    cudaStream_t st = s.st;

    // 1) Token embedding -> H_a[r, 0..3, 0..5119] + initial flat RMS (subsequent 79 sublayers fused into hc_post_add_k!)
    tok_embd_hc_init_k<<<dim3((D_H / 32 + 7) / 8, R), 256, 0, st>>>(s.embd_raw, s.embd_type, s.d_toks, s.d_pos, s.tok_hist, s.H_a, R);
    hc_flat_rms_k<<<R, 256, 0, st>>>(s.H_a, s.hc_inv_rms);

    float* H_cur = s.H_a;
    float* H_nxt = s.H_b;
    float* pre_prev = nullptr; // L0 attn uses identity copy 0
    float* pre_cur  = s.hc_pre_a;
    float* pre_alt  = s.hc_pre_b;

    for (int il = 0; il < D_NL; il++) {
      const TargetLayerW& w = s.tl[il];

      // Target feature tap for DSpark BEFORE layer {37, 38, 39}
      if (record_taps) {
        const int ti = ds41_tap_idx(il);
        if (ti >= 0) hc_tap_mean_k<<<dim3(D_H / 256, R), 256, 0, st>>>(H_cur, s.taps, ti);
      }

      // Optional Engram (L1, L14) BEFORE mHC attention!
      if (w.has_engram) {
        engram_lookup_quant_k<<<dim3(D_ENG_NH, R), 256, 0, st>>>(s.edev, w.engram_idx, s.d_pos, s.tok_hist, s.xB_dense, s.xsc_dense);
        launch_qmat_dense(w.engram_kv, s.xB_dense, s.xsc_dense, nullptr, s.eng_loc, R, eng_kvl, 0, st);
        launch_p2p_ag_2d(pd, s.eng_loc, s.eng_full, R, eng_kvl, st);
        engram_gate_add_k<<<dim3(D_HC, R), 256, 0, st>>>(H_cur, s.eng_full, w.engram_gate);
        hc_flat_rms_k<<<R, 256, 0, st>>>(H_cur, s.hc_inv_rms);
      }

      // ---- Attention Sublayer (Multi-Stream DAG: overlap mHC mix+Sinkhorn on st2 behind Attention!) ----
      CK(cudaEventRecord(s.ev_a, st));
      CK(cudaStreamWaitEvent(s.st2, s.ev_a, 0));
      hc_mix_proj_k<<<dim3(D_HCMIX, 4, R), 256, 0, s.st2>>>(H_cur, s.hc_inv_rms, w.hc_attn_fn, s.hc_mix);
      hc_sinkhorn_k<<<R, 32, 0, s.st2>>>(s.hc_mix, w.hc_attn_scale, w.hc_attn_base, pre_cur, s.hc_post, s.hc_comb);
      CK(cudaEventRecord(s.ev_b, s.st2));

      // Lagged pre-collapse + attn_norm + INT8 quantize (uses pre_prev, completely independent of st2!)
      hc_pre_norm_quant_k<<<R, 256, 0, st>>>(H_cur, pre_prev, w.attn_norm, s.cur_f32, s.xB_dense, s.xsc_dense);

      // Fused Q_a + KV latent in 1 kernel launch!
      launch_qmat_dense_dual(w.wq_a, w.wkv, s.xB_dense, s.xsc_dense, s.cur_f32, s.q_a, s.kv_tmp, R, D_QLORA, D_HD, st);
      kv_norm_rope_store_k<<<R, 256, 0, st>>>(s.kv_tmp, w.kv_a_norm, s.d_pos, s.raw_k[il], s.maxctx, (w.ratio > 0), true, nullptr);

      // Optional KV Compressor update (BF16 on cur_f32!)
      if (w.is_kv_src) {
        launch_qmat_dense(w.comp_kv, nullptr, nullptr, s.cur_f32, s.comp_skv, R, D_HD, 0, st);
        if (w.ratio == 2) launch_qmat_dense(w.comp_gate, nullptr, nullptr, s.cur_f32, s.comp_ssc, R, D_HD, 0, st);
        comp_ring_write_k<<<dim3(D_HD / 256, R), 256, 0, st>>>(s.comp_skv, w.ratio == 2 ? s.comp_ssc : nullptr,
                                                               s.d_pos, s.comp_ring_kv[w.kv_slot], s.comp_ring_sc[w.kv_slot], w.ratio);
        comp_merge_norm_rope_k<<<R, 256, 0, st>>>(s.comp_ring_kv[w.kv_slot], s.comp_ring_sc[w.kv_slot], w.comp_norm,
                                                  s.d_pos, s.comp_raw, s.comp_k[w.kv_slot], w.ratio, s.max_comp);
        launch_qmat_dense(w.idx_k, nullptr, nullptr, s.comp_raw, s.comp_ik_tmp, R, D_IDX_D, 0, st);
        comp_ik_norm_rope_store_k<<<R, 128, 0, st>>>(s.comp_ik_tmp, w.idx_k_norm, s.d_pos, s.comp_ik[w.kv_slot], w.ratio, s.max_comp);
      }

      // Now RMSNorm + quant q_a (writes q_a in-place + xB_dense for wq_b!)
      rms_norm_quant_k<<<R, 256, 0, st>>>(s.q_a, w.q_a_norm, s.q_a, s.xB_dense, s.xsc_dense, D_QLORA);
      launch_qmat_dense(w.wq_b, s.xB_dense, s.xsc_dense, s.q_a, s.q_b, R, qbl, 0, st);

      // Optional Lightning Indexer + Top-512 selection
      if (w.is_idx_src) {
        if (score_cap > 0) {
          launch_qmat_dense(w.idx_qb,   nullptr, nullptr, s.q_a,     s.idx_q, R, D_IDX_H * D_IDX_D, 0, st);
          rope_heads_k<<<dim3(D_IDX_H, R), 32, 0, st>>>(s.idx_q, s.d_pos, D_IDX_H, D_IDX_D, true);
          launch_qmat_dense(w.idx_proj, nullptr, nullptr, s.cur_f32, s.idx_w, R, D_IDX_H, 0, st);
          indexer_score_k<<<dim3((score_cap + 3) / 4, R), 128, 0, st>>>(
              s.idx_q, s.idx_w, s.comp_ik[w.kv_slot], s.d_pos, s.idx_scores, w.ratio, s.max_comp);
        }
        const int cand_mode = (il == D_CAND_SRC) ? 1 : (il > D_CAND_SRC ? 2 : 0);
        indexer_topk_k<<<R, 256, 0, st>>>(s.idx_scores, s.d_pos, s.topk_ids, s.topk_cnt,
                                          s.cand_mask, cand_mode, w.ratio, s.max_comp);
      }

      // Fused Q-RoPE + Row-invariant Attention + Sinks + DeRoPE + wo_a INT8 Quant!
      dsv41_attn_derope_k<<<dim3(nhl, R), 256, 0, st>>>(
          s.q_b, s.raw_k[il], (w.kv_slot >= 0 ? s.comp_k[w.kv_slot] : nullptr),
          s.topk_ids, s.topk_cnt, w.attn_sinks, s.d_pos, s.xB_dense, s.xsc_dense,
          g * nhl, nhl, xB_og_stride, xsc_og_stride, (w.ratio > 0));
      if (nog_l == 2) {
        launch_qmat_dense_dual_x(w.wo_a[0], w.wo_a[1], s.xB_dense, s.xsc_dense,
                                 s.xB_dense + xB_og_stride, s.xsc_dense + xsc_og_stride,
                                 s.wo_a_out, s.wo_a_out + D_OLORA, R, olora_l, st);
      } else {
        launch_qmat_dense(w.wo_a[0], s.xB_dense, s.xsc_dense, nullptr, s.wo_a_out, R, olora_l, 0, st);
      }
      qm_quant_x_k<<<dim3(olora_l / 32, R), 32, 0, st>>>(s.wo_a_out, s.xB_dense, s.xsc_dense, olora_l, R);
      launch_qmat_dense(w.wo_b, s.xB_dense, s.xsc_dense, s.wo_a_out, s.wo_b_part, R, D_H, 0, st);
      launch_p2p_ar(pd, s.wo_b_part, s.sub_out, R * D_H, st);

      // Join st2 (mHC post/comb ready) -> mHC post-update -> H_nxt
      CK(cudaStreamWaitEvent(st, s.ev_b, 0));
      hc_post_add_k<<<dim3(5, R), 256, 0, st>>>(s.sub_out, H_cur, s.hc_post, s.hc_comb, H_nxt, s.hc_inv_rms);
      std::swap(H_cur, H_nxt);
      pre_prev = pre_cur; std::swap(pre_cur, pre_alt);

      // ---- MoE FFN Sublayer (Multi-Stream DAG: overlap shexp_gu behind router+moe_gu, and mHC+shexp_down behind moe_down!) ----
      hc_pre_norm_quant_k<<<R, 256, 0, st>>>(H_cur, pre_prev, w.ffn_norm, s.cur_f32, s.xB_dense, s.xsc_dense);
      CK(cudaEventRecord(s.ev_a, st));
      CK(cudaStreamWaitEvent(s.st2, s.ev_a, 0));
      // st2: shared gate+up + mHC mix/Sinkhorn run completely concurrently with router + routed gate+up!
      launch_qmat_dense_dual(w.gate_shexp, w.up_shexp, s.xB_dense, s.xsc_dense, s.cur_f32, s.sh_gate, s.sh_up, R, ffl, ffl, s.st2);
      CK(cudaEventRecord(s.ev_b, s.st2));

      // st: Router + Routed Gate+Up
      moe_router_logits_k<<<dim3(D_E / 4, R), 128, 0, st>>>(w.gate_inp, s.cur_f32, s.router_lg, D_E);
      moe_router_topk_k<<<R, 128, 0, st>>>(s.router_lg, w.exp_probs_b, s.exp_ids, s.exp_w, D_E, D_TOPK);
      launch_qmat_moe_gu(w.gate_exps, w.up_exps, s.xB_dense, s.xsc_dense, s.exp_ids, s.rt_gate, s.rt_up, R, D_TOPK, ffl, st);

      // Join st2 (sh_gate/sh_up ready) -> SwiGLU-Clamp + Compact P2P AllGather
      CK(cudaStreamWaitEvent(st, s.ev_b, 0));
      swiglu_clamp_compact_quant_k<<<dim3(ffl / 32, R * (D_TOPK + 1)), 32, 0, st>>>(
          s.rt_gate, s.rt_up, s.sh_gate, s.sh_up, s.q_moe_loc, R, D_TOPK, ffl);
      launch_p2p_ag_moe_compact(pd, s.q_moe_loc, s.xB_moe, s.xsc_moe, s.xB_sh, s.xsc_sh, R, D_TOPK, ffl / 32, st);

      // Fork st2: run down_shexp + FFN mHC mix/Sinkhorn concurrently with routed down_exps!
      CK(cudaEventRecord(s.ev_a, st));
      CK(cudaStreamWaitEvent(s.st2, s.ev_a, 0));
      launch_qmat_dense(w.down_shexp, s.xB_sh, s.xsc_sh, nullptr, s.sh_down, R, hl, 0, s.st2);
      hc_mix_proj_k<<<dim3(D_HCMIX, 4, R), 256, 0, s.st2>>>(H_cur, s.hc_inv_rms, w.hc_ffn_fn, s.hc_mix);
      hc_sinkhorn_k<<<R, 32, 0, s.st2>>>(s.hc_mix, w.hc_ffn_scale, w.hc_ffn_base, pre_cur, s.hc_post, s.hc_comb);
      CK(cudaEventRecord(s.ev_b, s.st2));

      // st: Routed Down -> join st2 -> Fused MoE reduce + P2P AllGather -> mHC post-update!
      launch_qmat_moe(w.down_exps, s.xB_moe, s.xsc_moe, s.exp_ids, s.exp_w, s.rt_down, R, D_TOPK, 1, hl, 1, st);
      CK(cudaStreamWaitEvent(st, s.ev_b, 0));
      launch_p2p_moe_reduce_ag(pd, s.rt_down, s.sh_down, s.sub_out, R, D_TOPK, hl, st);
      hc_post_add_k<<<dim3(5, R), 256, 0, st>>>(s.sub_out, H_cur, s.hc_post, s.hc_comb, H_nxt, s.hc_inv_rms);
      std::swap(H_cur, H_nxt);
      pre_prev = pre_cur; std::swap(pre_cur, pre_alt);
    }

    if (do_lm_head) {
      // Final single-pass mHC collapse (using L39 FFN pre_prev) + output_norm + quant + distributed lm_head + P2P argmax!
      hc_pre_norm_quant_k<<<R, 256, 0, st>>>(H_cur, pre_prev, s.out_norm, s.cur_f32, s.xB_dense, s.xsc_dense);
      launch_qmat_dense(s.lm_head, s.xB_dense, s.xsc_dense, s.cur_f32, s.logits_loc, R, vocl, 0, st);
      local_argmax_k<<<R, 256, 0, st>>>(s.logits_loc, s.local_vi, vocl, g * vocl);
      p2p_argmax_1cta_k<<<1, 32, 0, st>>>(pd, s.local_vi, s.argmax_out, R);
    }
  }

  // ================================================================== Single-GPU DSpark KV Injection (stream-recordable!)
  void enqueue_dspark_inject_gpu(int g, int R_acc) {
    GpuState& s = gs[g];
    const P2PDev& pd = p2p.dev[g];
    cudaStream_t st = s.st;
    // taps[0..R_acc-1, 15360] -> quant -> fc [640, 15360] -> AllGather [R_acc, 5120] -> enc.output_norm + quant
    qm_quant_x_k<<<dim3(DS_FC_K / 32, R_acc), 32, 0, st>>>(s.taps, s.xB_dense, s.xsc_dense, DS_FC_K, R_acc);
    launch_qmat_dense(s.ds_fc, s.xB_dense, s.xsc_dense, s.taps, s.ds_fc_loc, R_acc, hl, 0, st);
    launch_p2p_ag_2d(pd, s.ds_fc_loc, s.ds_main_x, R_acc, hl, st);
    rms_norm_quant_k<<<R_acc, 256, 0, st>>>(s.ds_main_x, s.ds_enc_norm, s.ds_main_x, s.xB_dense, s.xsc_dense, D_H);
    for (int il = 0; il < DS_NL; il++) {
      launch_qmat_dense(s.dl[il].wkv, s.xB_dense, s.xsc_dense, s.ds_main_x, s.kv_tmp, R_acc, D_HD, 0, st);
      kv_norm_rope_store_k<<<R_acc, 256, 0, st>>>(s.kv_tmp, s.dl[il].kv_a_norm, s.d_pos, s.ds_ctx_k[il], s.maxctx, false, true, nullptr);
    }
  }

  // ================================================================== Single-GPU DSpark Block Draft (stream-recordable!)
  void enqueue_dspark_draft_gpu(int g) {
    GpuState& s = gs[g];
    const P2PDev& pd = p2p.dev[g];
    cudaStream_t st = s.st;
    constexpr int R = DS_BLK; // 5

    // Embed [anchor, noise, noise, noise, noise] + initial flat RMS
    tok_embd_hc_init_k<<<dim3((D_H / 32 + 7) / 8, R), 256, 0, st>>>(s.embd_raw, s.embd_type, s.d_toks, s.d_pos, nullptr, s.H_a, R);
    hc_flat_rms_k<<<R, 256, 0, st>>>(s.H_a, s.hc_inv_rms);

    float* H_cur = s.H_a;
    float* H_nxt = s.H_b;
    float* pre_prev = nullptr;
    float* pre_cur  = s.hc_pre_a;
    float* pre_alt  = s.hc_pre_b;

    for (int il = 0; il < DS_NL; il++) {
      const DSparkLayerW& w = s.dl[il];
      // ---- Attention (Multi-Stream DAG) ----
      CK(cudaEventRecord(s.ev_a, st));
      CK(cudaStreamWaitEvent(s.st2, s.ev_a, 0));
      hc_mix_proj_k<<<dim3(D_HCMIX, 4, R), 256, 0, s.st2>>>(H_cur, s.hc_inv_rms, w.hc_attn_fn, s.hc_mix);
      hc_sinkhorn_k<<<R, 32, 0, s.st2>>>(s.hc_mix, w.hc_attn_scale, w.hc_attn_base, pre_cur, s.hc_post, s.hc_comb);
      CK(cudaEventRecord(s.ev_b, s.st2));

      hc_pre_norm_quant_k<<<R, 256, 0, st>>>(H_cur, pre_prev, w.attn_norm, s.cur_f32, s.xB_dense, s.xsc_dense);
      launch_qmat_dense_dual(w.wq_a, w.wkv, s.xB_dense, s.xsc_dense, s.cur_f32, s.q_a, s.kv_tmp, R, D_QLORA, D_HD, st);
      kv_norm_rope_store_k<<<R, 256, 0, st>>>(s.kv_tmp, w.kv_a_norm, s.d_pos, nullptr, s.maxctx, false, false, s.ds_blk_k);

      rms_norm_quant_k<<<R, 256, 0, st>>>(s.q_a, w.q_a_norm, s.q_a, s.xB_dense, s.xsc_dense, D_QLORA);
      launch_qmat_dense(w.wq_b, s.xB_dense, s.xsc_dense, s.q_a, s.q_b, R, qbl, 0, st);

      dspark_attn_derope_k<<<dim3(nhl, R), 256, 0, st>>>(
          s.q_b, s.ds_ctx_k[il], s.ds_blk_k, w.attn_sinks, s.d_pos, s.xB_dense, s.xsc_dense,
          g * nhl, nhl, xB_og_stride, xsc_og_stride, R);
      if (nog_l == 2) {
        launch_qmat_dense_dual_x(w.wo_a[0], w.wo_a[1], s.xB_dense, s.xsc_dense,
                                 s.xB_dense + xB_og_stride, s.xsc_dense + xsc_og_stride,
                                 s.wo_a_out, s.wo_a_out + D_OLORA, R, olora_l, st);
      } else {
        launch_qmat_dense(w.wo_a[0], s.xB_dense, s.xsc_dense, nullptr, s.wo_a_out, R, olora_l, 0, st);
      }
      qm_quant_x_k<<<dim3(olora_l / 32, R), 32, 0, st>>>(s.wo_a_out, s.xB_dense, s.xsc_dense, olora_l, R);
      launch_qmat_dense(w.wo_b, s.xB_dense, s.xsc_dense, s.wo_a_out, s.wo_b_part, R, D_H, 0, st);
      launch_p2p_ar(pd, s.wo_b_part, s.sub_out, R * D_H, st);

      CK(cudaStreamWaitEvent(st, s.ev_b, 0));
      hc_post_add_k<<<dim3(5, R), 256, 0, st>>>(s.sub_out, H_cur, s.hc_post, s.hc_comb, H_nxt, s.hc_inv_rms);
      std::swap(H_cur, H_nxt);
      pre_prev = pre_cur; std::swap(pre_cur, pre_alt);

      // ---- MoE FFN (E=128, TOPK=3, Multi-Stream DAG) ----
      hc_pre_norm_quant_k<<<R, 256, 0, st>>>(H_cur, pre_prev, w.ffn_norm, s.cur_f32, s.xB_dense, s.xsc_dense);
      CK(cudaEventRecord(s.ev_a, st));
      CK(cudaStreamWaitEvent(s.st2, s.ev_a, 0));
      launch_qmat_dense_dual(w.gate_shexp, w.up_shexp, s.xB_dense, s.xsc_dense, s.cur_f32, s.sh_gate, s.sh_up, R, ffl, ffl, s.st2);
      CK(cudaEventRecord(s.ev_b, s.st2));

      moe_router_logits_k<<<dim3(DS_E / 4, R), 128, 0, st>>>(w.gate_inp, s.cur_f32, s.router_lg, DS_E);
      moe_router_topk_k<<<R, 128, 0, st>>>(s.router_lg, w.exp_probs_b, s.exp_ids, s.exp_w, DS_E, DS_TOPK);
      launch_qmat_moe_gu(w.gate_exps, w.up_exps, s.xB_dense, s.xsc_dense, s.exp_ids, s.rt_gate, s.rt_up, R, DS_TOPK, ffl, st);

      CK(cudaStreamWaitEvent(st, s.ev_b, 0));
      swiglu_clamp_compact_quant_k<<<dim3(ffl / 32, R * (DS_TOPK + 1)), 32, 0, st>>>(
          s.rt_gate, s.rt_up, s.sh_gate, s.sh_up, s.q_moe_loc, R, DS_TOPK, ffl);
      launch_p2p_ag_moe_compact(pd, s.q_moe_loc, s.xB_moe, s.xsc_moe, s.xB_sh, s.xsc_sh, R, DS_TOPK, ffl / 32, st);

      CK(cudaEventRecord(s.ev_a, st));
      CK(cudaStreamWaitEvent(s.st2, s.ev_a, 0));
      launch_qmat_dense(w.down_shexp, s.xB_sh, s.xsc_sh, nullptr, s.sh_down, R, hl, 0, s.st2);
      hc_mix_proj_k<<<dim3(D_HCMIX, 4, R), 256, 0, s.st2>>>(H_cur, s.hc_inv_rms, w.hc_ffn_fn, s.hc_mix);
      hc_sinkhorn_k<<<R, 32, 0, s.st2>>>(s.hc_mix, w.hc_ffn_scale, w.hc_ffn_base, pre_cur, s.hc_post, s.hc_comb);
      CK(cudaEventRecord(s.ev_b, s.st2));

      launch_qmat_moe(w.down_exps, s.xB_moe, s.xsc_moe, s.exp_ids, s.exp_w, s.rt_down, R, DS_TOPK, 1, hl, 1, st);
      CK(cudaStreamWaitEvent(st, s.ev_b, 0));
      launch_p2p_moe_reduce_ag(pd, s.rt_down, s.sh_down, s.sub_out, R, DS_TOPK, hl, st);

      hc_post_add_k<<<dim3(5, R), 256, 0, st>>>(s.sub_out, H_cur, s.hc_post, s.hc_comb, H_nxt, s.hc_inv_rms);
      std::swap(H_cur, H_nxt);
      pre_prev = pre_cur; std::swap(pre_cur, pre_alt);
    }

    // Save un-normed collapsed hidden [DS_BLK, D_H] for confidence head, then output_norm + shared lm_head
    hc_pre_only_k_helper(H_cur, pre_prev, s.ds_hidden, R, st);
    rms_norm_quant_k<<<R, 256, 0, st>>>(s.ds_hidden, s.ds_out_norm, s.cur_f32, s.xB_dense, s.xsc_dense, D_H);
    launch_qmat_dense(s.lm_head, s.xB_dense, s.xsc_dense, s.cur_f32, s.logits_loc, R, vocl, 0, st);

    // Chained 5-step Markov + Confidence (overlap conf_k on st2 while markov runs on st!)
    for (int i = 0; i < DS_BLK; i++) {
      const int* prev_ptr = (i == 0) ? s.d_toks : (s.ds_draft_toks + i);
      if (g == 0) {
        CK(cudaEventRecord(s.ev_a, st));
        CK(cudaStreamWaitEvent(s.st2, s.ev_a, 0));
        dspark_conf_k<<<1, 256, 0, s.st2>>>(s.ds_conf_proj, s.ds_hidden + (size_t)i * D_H, s.ds_w1, prev_ptr, s.ds_confs + i);
      }
      dspark_markov_bias_argmax_part_k<<<64, 256, 0, st>>>(
          s.ds_w1, s.ds_w2, s.logits_loc + (size_t)i * vocl, prev_ptr, s.ds_markov_part, vocl, g * vocl);
      p2p_reduce_argmax_1cta_k<<<1, 32, 0, st>>>(pd, s.ds_markov_part, 64, s.ds_draft_toks + 1 + i);
    }
    if (g == 0) {
      CK(cudaEventRecord(s.ev_b, s.st2));
      CK(cudaStreamWaitEvent(st, s.ev_b, 0));
    }
  }

  // Helper kernel launcher for un-normed collapse (defined below)
  static void hc_pre_only_k_helper(const float* H, const float* pre, float* out, int R, cudaStream_t st);

  // ================================================================== High-Level Multi-GPU Calls
  int pick_score_bucket(int max_pos) const {
    if (max_pos < D_IDX_TOPK) return 0; // n_vis <= 512 even for ratio=1!
    for (int b = 1; b < 4; b++) if (max_pos < SCORE_BUCKETS[b]) return b;
    return -1; // fallback eager for ctx >= 16384
  }

  // Run target on R tokens at [pos0 .. pos0+R-1]. Writes greedy tokens to greedy_out[0..R-1] (if do_lm_head).
  void run_target(const int* toks, int pos0, int R, bool record_taps, bool do_lm_head, int* greedy_out,
                  float* logits_host_out = nullptr) {
    for (int r = 0; r < R; r++) { h_toks_pin[r] = toks[r]; h_pos_pin[r] = pos0 + r; }
    const int sb = pick_score_bucket(pos0 + R - 1);
    const bool graph_ok = use_graphs && do_lm_head && (R >= 1 && R <= D_MAX_VERIFY) && (sb >= 0);

    // Lazy-capture CUDA Graph on all 8 GPUs simultaneously!
    if (graph_ok && gs[0].g_target[R][sb] == nullptr) {
      // Warmup once eagerly first? No, capture directly with Relaxed mode after H2D!
      for (int g = 0; g < tp; g++) {
        CK(cudaSetDevice(g));
        CK(cudaMemcpyAsync(gs[g].d_toks, h_toks_pin, R * sizeof(int), cudaMemcpyHostToDevice, gs[g].st));
        CK(cudaMemcpyAsync(gs[g].d_pos,  h_pos_pin,  R * sizeof(int), cudaMemcpyHostToDevice, gs[g].st));
      }
#pragma omp parallel for num_threads(tp)
      for (int g = 0; g < tp; g++) {
        CK(cudaSetDevice(g));
        cudaGraph_t gr = nullptr;
        CK(cudaStreamBeginCapture(gs[g].st, cudaStreamCaptureModeRelaxed));
        enqueue_target_gpu(g, R, SCORE_BUCKETS[sb], has_dspark, true);
        CK(cudaStreamEndCapture(gs[g].st, &gr));
        CK(cudaGraphInstantiate(&gs[g].g_target[R][sb], gr, 0));
        CK(cudaGraphDestroy(gr));
      }
    }

    if (graph_ok) {
#pragma omp parallel for num_threads(tp)
      for (int g = 0; g < tp; g++) {
        CK(cudaSetDevice(g));
        CK(cudaMemcpyAsync(gs[g].d_toks, h_toks_pin, R * sizeof(int), cudaMemcpyHostToDevice, gs[g].st));
        CK(cudaMemcpyAsync(gs[g].d_pos,  h_pos_pin,  R * sizeof(int), cudaMemcpyHostToDevice, gs[g].st));
        CK(cudaGraphLaunch(gs[g].g_target[R][sb], gs[g].st));
      }
    } else {
      const int score_cap = (pos0 + R - 1 < D_IDX_TOPK) ? 0 : (pos0 + R);
#pragma omp parallel for num_threads(tp)
      for (int g = 0; g < tp; g++) {
        CK(cudaSetDevice(g));
        CK(cudaMemcpyAsync(gs[g].d_toks, h_toks_pin, R * sizeof(int), cudaMemcpyHostToDevice, gs[g].st));
        CK(cudaMemcpyAsync(gs[g].d_pos,  h_pos_pin,  R * sizeof(int), cudaMemcpyHostToDevice, gs[g].st));
        enqueue_target_gpu(g, R, score_cap, record_taps, do_lm_head);
      }
    }

    if (do_lm_head && greedy_out) {
      CK(cudaSetDevice(0));
      CK(cudaMemcpyAsync(h_out_pin, gs[0].argmax_out, R * sizeof(int), cudaMemcpyDeviceToHost, gs[0].st));
    }
    if (do_lm_head && logits_host_out) {
#pragma omp parallel for num_threads(tp)
      for (int g = 0; g < tp; g++) {
        CK(cudaSetDevice(g));
        for (int r = 0; r < R; r++) {
          CK(cudaMemcpyAsync(logits_host_out + (size_t)r * D_VOC + (size_t)g * vocl,
                             gs[g].logits_loc + (size_t)r * vocl, vocl * sizeof(float), cudaMemcpyDeviceToHost, gs[g].st));
        }
      }
    }
    for (int g = 0; g < tp; g++) { CK(cudaSetDevice(g)); CK(cudaStreamSynchronize(gs[g].st)); }
    if (do_lm_head && greedy_out) memcpy(greedy_out, h_out_pin, R * sizeof(int));
  }

  // Inject target taps[0..R_acc-1] (already on GPUs from run_target!) into DSpark's ctx_k at [pos0 .. pos0+R_acc-1]
  void run_dspark_inject(int pos0, int R_acc) {
    if (!has_dspark || R_acc <= 0) return;
    for (int r = 0; r < R_acc; r++) h_inj_pos_pin[r] = pos0 + r;
    const bool graph_ok = use_graphs && (R_acc >= 1 && R_acc <= D_MAX_VERIFY);
    if (graph_ok && gs[0].g_inject[R_acc] == nullptr) {
#pragma omp parallel for num_threads(tp)
      for (int g = 0; g < tp; g++) {
        CK(cudaSetDevice(g));
        cudaGraph_t gr = nullptr;
        CK(cudaStreamBeginCapture(gs[g].st, cudaStreamCaptureModeRelaxed));
        enqueue_dspark_inject_gpu(g, R_acc);
        CK(cudaStreamEndCapture(gs[g].st, &gr));
        CK(cudaGraphInstantiate(&gs[g].g_inject[R_acc], gr, 0));
        CK(cudaGraphDestroy(gr));
      }
    }
#pragma omp parallel for num_threads(tp)
    for (int g = 0; g < tp; g++) {
      CK(cudaSetDevice(g));
      CK(cudaMemcpyAsync(gs[g].d_pos, h_inj_pos_pin, R_acc * sizeof(int), cudaMemcpyHostToDevice, gs[g].st));
      if (graph_ok) CK(cudaGraphLaunch(gs[g].g_inject[R_acc], gs[g].st));
      else enqueue_dspark_inject_gpu(g, R_acc);
    }
    // Wait: we don't even have to host-sync before run_dspark_draft because both run on the same gs[g].st stream!
    // Sync only if called standalone (prefill).
  }

  void sync_all() {
    for (int g = 0; g < tp; g++) { CK(cudaSetDevice(g)); CK(cudaStreamSynchronize(gs[g].st)); }
  }

  // Draft DS_BLK = 5 tokens from anchor_tok at pos0 (after run_dspark_inject has queued on gs[g].st!)
  void run_dspark_draft(int anchor_tok, int pos0, int draft_out[DS_BLK], float conf_out[DS_BLK]) {
    h_toks_pin[0] = anchor_tok;
    for (int i = 1; i < DS_BLK; i++) h_toks_pin[i] = DS_NOISE_TOK;
    for (int i = 0; i < DS_BLK; i++) h_pos_pin[i] = pos0 + i;

    if (use_graphs && gs[0].g_draft == nullptr) {
#pragma omp parallel for num_threads(tp)
      for (int g = 0; g < tp; g++) {
        CK(cudaSetDevice(g));
        cudaGraph_t gr = nullptr;
        CK(cudaStreamBeginCapture(gs[g].st, cudaStreamCaptureModeRelaxed));
        enqueue_dspark_draft_gpu(g);
        CK(cudaStreamEndCapture(gs[g].st, &gr));
        CK(cudaGraphInstantiate(&gs[g].g_draft, gr, 0));
        CK(cudaGraphDestroy(gr));
      }
    }
#pragma omp parallel for num_threads(tp)
    for (int g = 0; g < tp; g++) {
      CK(cudaSetDevice(g));
      CK(cudaMemcpyAsync(gs[g].d_toks, h_toks_pin, DS_BLK * sizeof(int), cudaMemcpyHostToDevice, gs[g].st));
      CK(cudaMemcpyAsync(gs[g].d_pos,  h_pos_pin,  DS_BLK * sizeof(int), cudaMemcpyHostToDevice, gs[g].st));
      if (use_graphs) CK(cudaGraphLaunch(gs[g].g_draft, gs[g].st));
      else enqueue_dspark_draft_gpu(g);
    }
    CK(cudaSetDevice(0));
    CK(cudaMemcpyAsync(h_out_pin,  gs[0].ds_draft_toks + 1, DS_BLK * sizeof(int),   cudaMemcpyDeviceToHost, gs[0].st));
    CK(cudaMemcpyAsync(h_conf_pin, gs[0].ds_confs,          DS_BLK * sizeof(float), cudaMemcpyDeviceToHost, gs[0].st));
    sync_all();
    memcpy(draft_out, h_out_pin,  DS_BLK * sizeof(int));
    memcpy(conf_out,  h_conf_pin, DS_BLK * sizeof(float));
  }
};

// Tiny un-normed mHC collapse kernel (for DSpark confidence head input)
__global__ void ds41_hc_pre_only_k(const float* __restrict__ H, const float* __restrict__ pre,
                                   float* __restrict__ out) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int r = blockIdx.y;
  if (d >= D_H) return;
  const float* p = pre + r * D_HC;
  out[(size_t)r * D_H + d] =
      H[((size_t)r * D_HC + 0) * D_H + d] * p[0] + H[((size_t)r * D_HC + 1) * D_H + d] * p[1] +
      H[((size_t)r * D_HC + 2) * D_H + d] * p[2] + H[((size_t)r * D_HC + 3) * D_H + d] * p[3];
}

inline void Engine::hc_pre_only_k_helper(const float* H, const float* pre, float* out, int R, cudaStream_t st) {
  ds41_hc_pre_only_k<<<dim3(D_H / 256, R), 256, 0, st>>>(H, pre, out);
}

} // namespace ds41
