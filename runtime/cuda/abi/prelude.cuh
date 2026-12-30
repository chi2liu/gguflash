// GGUFlash core: error macros, constants, per-step control block (Ctl), PDL helpers, warp reductions.
#pragma once
// Design notes (shared by all model families):
//  * weights repacked at load into planar, lane-ordered tiles so that each lane's 16-byte load is
//    exactly its tensor-core (mma.m16n8k32 / m16n8k16, int8) A-fragment; scale/min planes are separate
//  * activations are quantized by their producer straight into B-fragment order (+ per-group scale/sum),
//    so the same weight bytes serve 1..16 rows (decode, speculative verify, batched serving)
//  * K split across the warps of a block with a fixed-order reduction (deterministic)
//  * split-K flash-decode attention with serial ordered merge, GQA group fused into one CTA
//  * whole step captured once as a CUDA graph; all dynamic state (positions, tokens) lives in a device
//    control block, sampled tokens never leave the GPU in plain/batched decode
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); exit(1);} } while (0)

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)

static constexpr int MAXR = 64;
static int PREFILL_CHUNK = 64;
static constexpr int HD = 128;
static constexpr int HID_T = 4096;
#ifndef NSPL_VAL
#define NSPL_VAL 128
#endif
static constexpr int NSPL = NSPL_VAL;
static constexpr int MINCHUNK = 32;
__host__ __device__ __forceinline__ int chunk_for(int len) { int c = (len + NSPL - 1) / NSPL; c = (c + 31) & ~31; return c < MINCHUNK ? MINCHUNK : c; }
__host__ __device__ __forceinline__ int nspl_for(int max_len) {
  if (max_len < 1) max_len = 1;
  int c = chunk_for(max_len), n = (max_len + c - 1) / c;
  return n <= 8 ? 8 : (n <= 36 ? 36 : (n <= 72 ? 72 : NSPL));
}
enum { F_Q4K = 0, F_Q6K = 1, F_Q5K = 2, F_Q80 = 3, F_IQ4XS = 4, F_NVFP4 = 5, F_IQ4NL = 6 };
#include "cuda/kernels/common/ggml_tables.inc"
#include "cuda/abi/kv.cuh"

struct Ctl {
  int nrows;          // valid rows (chain mode / commit)
  int fold_n;         // GDN: rows of the last verify to fold into the recurrent state
  int batched;        // 1: row r is its own sequence (slot r, position pos[r]); 0: rows are consecutive positions of seq0
  int pos0, seq0;
  int tok[MAXR];
  int pos[MAXR];
  int stepr[MAXR];
};
__device__ __forceinline__ int row_pos(const Ctl* c, int r) { return c->batched ? c->pos[r] : c->pos0 + r; }
__device__ __forceinline__ int row_seq(const Ctl* c, int r) { return c->batched ? r : c->seq0; }

// Lane layout (speculation x batching): rows of several sequences packed into one pass. Row r belongs to lane lane_of[r], lives in KV / state slot slot[r] at position pos[r].
// Lane i owns packed rows [first[i], first[i] + n[i]); its recurrent state is slot slotl[i]. dj[r] >= 0: the token of row r is dsrc[lane][dj[r]] (a block-draft token read on the device).
struct SParams { float temp, top_p; int top_k, pad; unsigned long long seed; };   // sampling parameters (ops/sampling.cuh)
struct LCtl {
  int total, nl, own_sp;      // own_sp: per-lane sampling parameters sp[] (lanes serve) instead of the engine-wide ones
  SParams sp[16];
  int first[16], n[16], slotl[16];
  unsigned long long salt[16];
  const int* dsrc[16];
  int lane_of[MAXR], slot[MAXR], pos[MAXR], dj[MAXR];
};
__device__ __forceinline__ int row_pos(const LCtl* c, int r) { return c->pos[r]; }
__device__ __forceinline__ int row_seq(const LCtl* c, int r) { return c->slot[r]; }

// programmatic dependent launch (PDL): griddepcontrol exists from sm_90 on; below it both are no-ops (PDL only overlaps launches, results are unchanged)
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

