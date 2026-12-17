#pragma once
// KV-cache addressing shared by every attention kernel. One layer's cache holds the K (or V) rows of all sequence slots.
//   contiguous (pt == nullptr): row (seq, kv head, pos) at ((seq * nkv + kvh) * maxctx + pos) * hd
//   paged      (pt != nullptr): pages of KV_PAGE positions, page = [kv head][KV_PAGE][hd]; pt[seq * maxp + pos / KV_PAGE] is the page id.
//                               Page 0 is the null / scratch page (unallocated entries, padded rows).
// Rows inside one KV_PAGE-aligned tile are consecutive in both layouts, so the attention kernels resolve one address per 32-key tile.
// The element format (fp16, or int8 codes + one fp32 scale per (kv head, position) for --kv q8) is independent of the addressing:
// the scale of a row lives at kv_row(...) / hd in the scale plane.
static constexpr int KV_PAGE = 32;
struct KvAddr { const int* pt; int maxp; int maxctx; };
__host__ __device__ __forceinline__ size_t kv_row(const KvAddr& a, int seq, int nkv, int kvh, int pos, int hd) {
  if (a.pt) { const int pi = pos / KV_PAGE; const int pg = pi < a.maxp ? a.pt[(size_t)seq * a.maxp + pi] : 0; return (((size_t)pg * nkv + kvh) * KV_PAGE + (pos % KV_PAGE)) * hd; }
  return (((size_t)seq * nkv + kvh) * a.maxctx + pos) * hd;
}

// int8 KV format (--kv q8): code of x for a row whose max |value| is mx, and the dequantizing tile load of the prefill flash kernels (16 codes -> 16 halves)
__device__ __forceinline__ int8_t kv_code(float x, float mx) { return mx == 0.f ? (int8_t)0 : (int8_t)max(-127, min(127, __float2int_rn(x * (127.f / mx)))); }
__device__ __forceinline__ void deq16(const uint4 c, float sc, half* dst) {
  const int8_t* b = (const int8_t*)&c; __half2 o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = __floats2half2_rn((float)b[2 * i] * sc, (float)b[2 * i + 1] * sc);
  *(uint4*)dst = *(const uint4*)&o[0]; *(uint4*)(dst + 8) = *(const uint4*)&o[4];
}
