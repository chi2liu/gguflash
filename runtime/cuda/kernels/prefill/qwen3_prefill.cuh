#pragma once
// ================================================================== Qwen3-8B large-batch prefill kernels (head_dim 128, GQA 4:1, K = 4096 / 12288)
__global__ void __launch_bounds__(1024) rms_half4(const float* x, const float* w, half* xh, float eps) {   // K = 4096
  const int tid = threadIdx.x, r = blockIdx.x, warp = tid >> 5, lane = tid & 31;
  float v[4], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) { v[i] = x[(size_t)r * 4096 + tid * 4 + i]; ss += v[i] * v[i]; }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) / 4096.f + eps);
#pragma unroll
  for (int i = 0; i < 4; i++) xh[(size_t)r * 4096 + tid * 4 + i] = __float2half(v[i] * rs * w[tid * 4 + i]);
}
__global__ void silu_half12(const float* g1, const float* g2, half* fh) {   // K = 12288
  const size_t i = (size_t)blockIdx.x * 12288 + blockIdx.y * 256 + threadIdx.x; const float g = g1[i], u = g2[i];
  fh[i] = __float2half(g / (1.f + __expf(-g)) * u);
}
// Q6_K token-embedding variants (a Hugging Face checkpoint quantized on load in q8 mode stores the embedding as Q6_K)
__global__ void embed_toks_q6k(const uint8_t* emb, const DCtl* dc, float* x, int K) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x; const int nsb = K >> 8; const uint8_t* row = emb + (size_t)dc->tok[r] * nsb * 210;
  for (int e = threadIdx.x; e < K; e += blockDim.x) { const uint8_t* b = row + (e >> 8) * 210; int w = e & 255; float d = __half2float(*(const half*)(b + 208)); x[(size_t)r * K + e] = d * (int)(int8_t)b[192 + (w >> 4)] * (v6d(b, w) - 32); }
}
__global__ void embed_q6k_tok(const uint8_t* emb, const int* toks, float* x, int K) {
  const int r = blockIdx.x; const int nsb = K >> 8; const uint8_t* row = emb + (size_t)toks[r] * nsb * 210;
  for (int e = threadIdx.x; e < K; e += blockDim.x) { const uint8_t* b = row + (e >> 8) * 210; int w = e & 255; float d = __half2float(*(const half*)(b + 208)); x[(size_t)r * K + e] = d * (int)(int8_t)b[192 + (w >> 4)] * (v6d(b, w) - 32); }
}
__global__ void copy_row4096(const float* x, int row, float* dst) { for (int i = threadIdx.x; i < 4096; i += blockDim.x) dst[i] = x[(size_t)row * 4096 + i]; }
// causal flash attention, 16 rows x 4 heads per block (4 warps), K/V tiles of 32 keys shared through smem. grid (ceil(R/16), 8 kv heads)
// Q8: the cache holds int8 codes + per-row fp32 scales (--kv q8); each 32-key tile is dequantized to half in shared memory, then the same MMA path runs
template <bool Q8 = false>
__global__ void __launch_bounds__(128, 2) attn_flash8(const float* q, const void* Kc, const void* Vc, const float* Ksc, const float* Vsc, half* ah, int seq, int pos0, int R, KvAddr ka) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  half (*Ks)[136] = (half(*)[136])smem_raw; half (*Vs)[136] = (half(*)[136])(smem_raw + 32 * 136 * 2);
  const int rt = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int row0 = rt * 16, mA = w * 16 + g, mB = mA + 8;
  const int rowA = row0 + mA / 4, rowB = row0 + mB / 4, hA = mA % 4, hB = mB % 4;
  const bool vA = rowA < R, vB = rowB < R; const int posA = pos0 + rowA, posB = pos0 + rowB;
  uint32_t qf[8][4];
  const float sm = 0.08838834764831845f;
#pragma unroll
  for (int st = 0; st < 8; st++) {
    const int d = st * 16 + t4 * 2;
    const float* qa = q + ((size_t)rowA * 32 + kvh * 4 + hA) * 128 + d; const float* qb = q + ((size_t)rowB * 32 + kvh * 4 + hB) * 128 + d;
    float2 a0 = vA ? *(const float2*)qa : make_float2(0.f, 0.f), a2 = vA ? *(const float2*)(qa + 8) : make_float2(0.f, 0.f);
    float2 b0 = vB ? *(const float2*)qb : make_float2(0.f, 0.f), b2 = vB ? *(const float2*)(qb + 8) : make_float2(0.f, 0.f);
    qf[st][0] = pack_h2(a0.x * sm, a0.y * sm); qf[st][1] = pack_h2(b0.x * sm, b0.y * sm); qf[st][2] = pack_h2(a2.x * sm, a2.y * sm); qf[st][3] = pack_h2(b2.x * sm, b2.y * sm);
  }
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
  float mA_ = -INFINITY, mB_ = -INFINITY, lA = 0.f, lB = 0.f;
  const int lastrow = min(row0 + 15, R - 1), pos_last = pos0 + lastrow, ntiles = (pos_last + 1 + 31) / 32;
  for (int kt = 0; kt < ntiles; kt++) {
    const size_t tb = kv_row(ka, seq, 8, kvh, kt * 32, 128);   // the 32 rows of a tile are consecutive
    __syncthreads();
    if constexpr (Q8) {
      const int8_t* Kp = (const int8_t*)Kc + tb; const int8_t* Vp = (const int8_t*)Vc + tb; const float* Ksp = Ksc + tb / 128; const float* Vsp = Vsc + tb / 128;
      for (int j = tid; j < 32 * 8; j += 128) {
        const int key = j >> 3, c = j & 7, kk = kt * 32 + key; uint4 kv = make_uint4(0, 0, 0, 0), vv = kv; float ks = 0.f, vs = 0.f;
        if (kk <= pos_last) { kv = *((const uint4*)(Kp + (size_t)key * 128) + c); vv = *((const uint4*)(Vp + (size_t)key * 128) + c); ks = Ksp[key]; vs = Vsp[key]; }
        deq16(kv, ks, &Ks[key][c * 16]); deq16(vv, vs, &Vs[key][c * 16]);
      }
    } else {
      const half* Kp = (const half*)Kc + tb; const half* Vp = (const half*)Vc + tb;
      for (int j = tid; j < 32 * 16; j += 128) {
        const int key = j >> 4, c = j & 15, kk = kt * 32 + key; uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
        if (kk <= pos_last) { kv = *((const uint4*)(Kp + (size_t)key * 128) + c); vv = *((const uint4*)(Vp + (size_t)key * 128) + c); }
        *(uint4*)&Ks[key][c * 8] = kv; *(uint4*)&Vs[key][c * 8] = vv;
      }
    }
    __syncthreads();
    float sc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int st = 0; st < 8; st++) { uint32_t b0, b1; const int lr = lane & 15; ldsm_x2(b0, b1, &Ks[nt * 8 + (lr & 7)][st * 16 + (lr >> 3) * 8]); mma_f16(sc[nt], qf[st][0], qf[st][1], qf[st][2], qf[st][3], b0, b1); }
    float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int kk = kt * 32 + nt * 8 + t4 * 2;
      if (kk > posA) sc[nt][0] = -INFINITY; if (kk + 1 > posA) sc[nt][1] = -INFINITY; if (kk > posB) sc[nt][2] = -INFINITY; if (kk + 1 > posB) sc[nt][3] = -INFINITY;
      mxA = fmaxf(mxA, fmaxf(sc[nt][0], sc[nt][1])); mxB = fmaxf(mxB, fmaxf(sc[nt][2], sc[nt][3]));
    }
    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
    const float nmA = fmaxf(mA_, mxA), nmB = fmaxf(mB_, mxB);
    const float scA = (nmA == -INFINITY) ? 1.f : __expf(mA_ - nmA), scB = (nmB == -INFINITY) ? 1.f : __expf(mB_ - nmB);
    float sA = 0.f, sB = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      sc[nt][0] = (nmA == -INFINITY) ? 0.f : __expf(sc[nt][0] - nmA); sc[nt][1] = (nmA == -INFINITY) ? 0.f : __expf(sc[nt][1] - nmA);
      sc[nt][2] = (nmB == -INFINITY) ? 0.f : __expf(sc[nt][2] - nmB); sc[nt][3] = (nmB == -INFINITY) ? 0.f : __expf(sc[nt][3] - nmB);
      sA += sc[nt][0] + sc[nt][1]; sB += sc[nt][2] + sc[nt][3];
    }
    sA += __shfl_xor_sync(0xffffffffu, sA, 1); sA += __shfl_xor_sync(0xffffffffu, sA, 2); sB += __shfl_xor_sync(0xffffffffu, sB, 1); sB += __shfl_xor_sync(0xffffffffu, sB, 2);
    lA = lA * scA + sA; lB = lB * scB + sB; mA_ = nmA; mB_ = nmB;
#pragma unroll
    for (int i = 0; i < 16; i++) { o[i][0] *= scA; o[i][1] *= scA; o[i][2] *= scB; o[i][3] *= scB; }
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const uint32_t a0 = pack_h2(sc[2 * j][0], sc[2 * j][1]), a1 = pack_h2(sc[2 * j][2], sc[2 * j][3]), a2 = pack_h2(sc[2 * j + 1][0], sc[2 * j + 1][1]), a3 = pack_h2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
#pragma unroll
      for (int nd = 0; nd < 16; nd++) { uint32_t b0, b1; const int lr = lane & 15; ldsm_x2_t(b0, b1, &Vs[j * 16 + (lr & 7) + (lr >> 3) * 8][nd * 8]); mma_f16(o[nd], a0, a1, a2, a3, b0, b1); }
    }
  }
  const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
#pragma unroll
  for (int nd = 0; nd < 16; nd++) {
    const int d = nd * 8 + t4 * 2;
    if (vA) *(__half2*)(ah + (size_t)rowA * 4096 + (kvh * 4 + hA) * 128 + d) = __floats2half2_rn(o[nd][0] * iA, o[nd][1] * iA);
    if (vB) *(__half2*)(ah + (size_t)rowB * 4096 + (kvh * 4 + hB) * 128 + d) = __floats2half2_rn(o[nd][2] * iB, o[nd][3] * iB);
  }
}

