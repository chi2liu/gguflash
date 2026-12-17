#pragma once
// ================================================================== sampling (temperature / top-k<=64 / top-p)
// The token at absolute position t is a deterministic function of (logits of row t-1, seed, t): speculative verification and plain decoding
// therefore produce identical sequences, and draft proposals (deterministic argmax) are accepted iff they equal the sampled token (lossless).
__device__ __forceinline__ unsigned f2key(float f) { unsigned b = __float_as_uint(f); return b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u); }
__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31);
}
static constexpr int SCAP = 256;
// one block per row. testmode: every block samples the same logits row (rstride 0) with position key = blockIdx.x
// position / stream salt / device feedback of a sampled row, for one sequence or batch (Ctl) and for lanes (LCtl)
__device__ __forceinline__ unsigned long long sample_salt(const Ctl* c, int r) { return c->batched ? ((unsigned long long)r << 40) : 0ull; }   // independent streams per batched sequence; row 0 == single-sequence stream
__device__ __forceinline__ unsigned long long sample_salt(const LCtl* c, int r) { return c->salt[c->lane_of[r]]; }
__device__ __forceinline__ void sample_feedback(Ctl* c, int* hist, int r, int tok) { hist[(size_t)c->stepr[r] * MAXR + r] = tok; c->tok[r] = tok; c->pos[r] += 1; c->stepr[r] += 1; }
__device__ __forceinline__ void sample_feedback(LCtl*, int*, int, int) {}
__device__ __forceinline__ SParams sample_params(const SParams* sp, const Ctl*, int) { return *sp; }
__device__ __forceinline__ SParams sample_params(const SParams* sp, const LCtl* c, int r) { return c->own_sp ? c->sp[c->lane_of[r]] : *sp; }   // lanes serve: per-request parameters
template <class C = Ctl>
__global__ void __launch_bounds__(1024) sample_rows(const float* logits, int V, size_t rstride, const SParams* sp, C* ctl, int* out, int* hist, int mode, int testmode) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* lg = logits + (size_t)r * rstride;
  __shared__ unsigned h256[256]; __shared__ unsigned s_prefix, s_rem; __shared__ int s_n;
  __shared__ unsigned long long ck[SCAP];
  const SParams p = sample_params(sp, ctl, r);
  const int K = p.top_k > 0 ? min(p.top_k, 64) : 64;
  unsigned prefix = 0, rem = K;
  for (int pass = 0; pass < 4; pass++) {                // radix-select the key of the K-th largest logit
    const int shift = 24 - 8 * pass;
    const unsigned himask = pass == 0 ? 0u : (0xFFFFFFFFu << (32 - 8 * pass));
    if (tid < 256) h256[tid] = 0;
    __syncthreads();
    for (int i = tid; i < V; i += 1024) { unsigned k = f2key(lg[i]); if ((k & himask) == prefix) atomicAdd(&h256[(k >> shift) & 255], 1u); }
    __syncthreads();
    if (tid == 0) {
      unsigned acc = 0; int d = 255;
      for (; d > 0; d--) { if (acc + h256[d] >= rem) break; acc += h256[d]; }
      s_prefix = prefix | ((unsigned)d << shift); s_rem = rem - acc;
    }
    __syncthreads();
    prefix = s_prefix; rem = s_rem;
  }
  if (tid == 0) s_n = 0;
  __syncthreads();
  for (int i = tid; i < V; i += 1024) {
    unsigned k = f2key(lg[i]);
    if (k >= prefix) { int slot = atomicAdd(&s_n, 1); if (slot < SCAP) ck[slot] = ((unsigned long long)k << 32) | (unsigned)(~(unsigned)i); }
  }
  __syncthreads();
  const int n = min(s_n, SCAP);
  if (tid < SCAP && tid >= n) ck[tid] = 0ull;
  __syncthreads();
  for (int k = 2; k <= SCAP; k <<= 1)                    // bitonic sort, descending by (logit, lower index first)
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < SCAP) {
        int ixj = tid ^ j;
        if (ixj > tid) {
          unsigned long long a = ck[tid], b = ck[ixj];
          bool dsc = (tid & k) == 0;
          if (dsc ? (a < b) : (a > b)) { ck[tid] = b; ck[ixj] = a; }
        }
      }
      __syncthreads();
    }
  if (tid == 0) {
    const int m = min(n, K);
    int tok = (int)(~(unsigned)(ck[0] & 0xFFFFFFFFull));
    if (p.temp > 0.f) {
      float probs[64]; const float l0 = lg[tok]; float Z = 0.f;
      for (int i = 0; i < m; i++) { int ix = (int)(~(unsigned)(ck[i] & 0xFFFFFFFFull)); probs[i] = __expf((lg[ix] - l0) / p.temp); Z += probs[i]; }
      int mm = m;
      if (p.top_p < 1.f) { float cum = 0.f; for (int i = 0; i < m; i++) { cum += probs[i] / Z; if (cum >= p.top_p) { mm = i + 1; break; } } }
      float Z2 = 0.f; for (int i = 0; i < mm; i++) Z2 += probs[i];
      const long long pos = testmode ? (long long)r : (long long)(row_pos(ctl, r) + 1);
      const unsigned long long salt = testmode ? 0ull : sample_salt(ctl, r);
      const float u = (float)(splitmix64(p.seed ^ splitmix64((unsigned long long)pos + salt)) >> 40) * (1.0f / 16777216.0f) * Z2;
      float acc = 0.f; int pick = mm - 1;
      for (int i = 0; i < mm; i++) { acc += probs[i]; if (u < acc) { pick = i; break; } }
      tok = (int)(~(unsigned)(ck[pick] & 0xFFFFFFFFull));
    }
    out[r] = tok;
    if (!testmode && mode == 1) sample_feedback(ctl, hist, r, tok);
  }
}

__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }
__global__ void embed_q4k_tok(const uint8_t* emb, const int* toks, float* x, int K) {
  const int r = blockIdx.x, nsb = K >> 8; const uint8_t* row = emb + (size_t)toks[r] * nsb * 144;
  for (int e = threadIdx.x; e < K; e += blockDim.x) {
    const int sb = e >> 8, w = e & 255, k = w >> 6, sub = (w >> 5) & 1, j = w & 31; const uint8_t* b = row + sb * 144;
    const float d = __half2float(*(const half*)b), dm = __half2float(*(const half*)(b + 2)); int sc, mn; scale_min_k4(2 * k + sub, b + 4, sc, mn);
    const uint8_t byte = b[16 + k * 32 + j]; x[(size_t)r * K + e] = d * sc * (sub ? (byte >> 4) : (byte & 15)) - dm * mn;
  }
}

