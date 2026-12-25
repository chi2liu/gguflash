#pragma once
// Large-batch prefill (PF40) for Qwen4-35B-A3B:
// - cuBLAS FP16 Tensor Core GEMMs for 4-stream HC, GDN, and QSA projections
// - Native cuBLAS BF16 Tensor Core GEMMs directly on PLE key/val and QSA Indexer q_proj/k_proj
// - Dense FlashAttention below QSA_THRESH (2051) + exact causal QSA top-512 block sparse attention at >= 2051
// - WGMMA / FGEMM2 fused-dequant MoE for Q4_K/Q5_K layers + async st2 overlapped dequant + cuBLAS grouped GEMM for IQ4_XS layers

__global__ void silu_mul_hh(const half* g, const half* u, half* out, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  const float a = __half2float(g[i]); out[i] = __float2half(a / (1.f + __expf(-a)) * __half2float(u[i]));
}
__global__ void silu_mul_h(const float* g, const float* u, half* out, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  const float a = g[i]; out[i] = __float2half(a / (1.f + __expf(-a)) * u[i]);
}

__global__ void __launch_bounds__(1024) moe_sort(const int* eid, int n, int* cnt, int* perm, int* inv) {
  const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ int rlt[32], req[32], wsum[32]; __shared__ int s_base, s_run;
  int lt = 0, eq = 0;
  for (int i = tid; i < n; i += 1024) { const int v = eid[i]; lt += v < e; eq += v == e; }
  for (int o = 16; o > 0; o >>= 1) { lt += __shfl_xor_sync(0xffffffffu, lt, o); eq += __shfl_xor_sync(0xffffffffu, eq, o); }
  if (lane == 0) { rlt[warp] = lt; req[warp] = eq; }
  __syncthreads();
  if (tid == 0) { int a = 0, b = 0; for (int w = 0; w < 32; w++) { a += rlt[w]; b += req[w]; } s_base = a; s_run = 0; cnt[e] = b; }
  __syncthreads();
  const int base = s_base;
  for (int i0 = 0; i0 < n; i0 += 1024) {
    const int i = i0 + tid; const bool pred = i < n && eid[i] == e;
    const unsigned bal = __ballot_sync(0xffffffffu, pred);
    if (lane == 0) wsum[warp] = __popc(bal);
    __syncthreads();
    int woff = 0; for (int w = 0; w < warp; w++) woff += wsum[w];
    if (pred) { const int pos = base + s_run + woff + __popc(bal & ((1u << lane) - 1u)); perm[pos] = i; inv[i] = pos; }
    __syncthreads();
    if (tid == 0) { int t = 0; for (int w = 0; w < 32; w++) t += wsum[w]; s_run += t; }
    __syncthreads();
  }
}

__global__ void moe_gather(const half* xh, const int* perm, half* xg) {
  const int j = blockIdx.x; const int tok = perm[j] / X_TOPK;
  *((uint4*)(xg + (size_t)j * Q_H) + threadIdx.x) = *((const uint4*)(xh + (size_t)tok * Q_H) + threadIdx.x);
}

static void dbg_print_taps(const float* dev_taps, int row, const char* tag) {
  std::vector<float> h(TAPW); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h.data(), dev_taps + (size_t)row * TAPW, TAPW * 4, cudaMemcpyDeviceToHost));
  for (int t = 0; t < D_NTAP_Q4; t++) {
    double ss = 0, sm = 0; float mx = 0;
    for (int i = 0; i < Q_H; i++) { const float v = h[t * Q_H + i]; ss += (double)v * v; sm += v; mx = std::max(mx, fabsf(v)); }
    fprintf(stderr, "DBG %s tap%d: norm %.3f sum %.3f max %.1f x0..3 %.4f %.4f %.4f %.4f\n", tag, t, sqrt(ss), sm, mx, h[t * Q_H], h[t * Q_H + 1], h[t * Q_H + 2], h[t * Q_H + 3]);
  }
}

__global__ void __launch_bounds__(128) deq_q4k_w4(const uint4* qs, const uint4* meta, const uint32_t* dd, const uint32_t* qhp, half* out, int K, int nsb, int has_qh) {
  const int tile = blockIdx.x * 4 + (threadIdx.x >> 5), sb = blockIdx.y, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const size_t base = (size_t)tile * nsb + sb;
  uint4 w[4]; uint32_t qh[4] = {0, 0, 0, 0};
  for (int k = 0; k < 4; k++) { w[k] = qs[base * 128 + k * 32 + lane]; if (has_qh) qh[k] = qhp[base * 128 + k * 32 + lane]; }
  const uint4 mA = meta[base * 16 + g], mB = meta[base * 16 + g + 8];
  const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int k = j >> 1, hl = j & 1, sh = hl * 4;
#pragma unroll
    for (int rs = 0; rs < 2; rs++) {
      const uint4& mm = rs ? mB : mA; const float2 dv = rs ? dB : dA;
      const float Af = dv.x * (float)sel_byte(mm, j), Bf = dv.y * (float)sel_byte(mm, 8 + j);
#pragma unroll
      for (int kh = 0; kh < 2; kh++) {
        const uint32_t word = rs ? (kh ? w[k].w : w[k].z) : (kh ? w[k].y : w[k].x);
        const uint32_t nib = has_qh ? ((qh[k] >> (4 * (hl * 4 + rs * 2 + kh))) & 15) : 0;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; i++) { const int q = ((word >> (sh + 8 * i)) & 15) | (((nib >> i) & 1) << 4); v[i] = Af * q - Bf; }
        st4h(out + (size_t)(tile * 16 + g + 8 * rs) * K + sb * 256 + j * 32 + kh * 16 + t4 * 4, v[0], v[1], v[2], v[3]);
      }
    }
  }
}

static void dequant_half_fast(const Mat& m, half* out, cudaStream_t st) {
  const int nsb = m.K / 256;
  if ((m.fmt == F_Q4K || m.fmt == F_Q5K) && (m.N / 16) % 4 == 0) {
    dim3 grid(m.N / 64, nsb);
    deq_q4k_w4<<<grid, 128, 0, st>>>((const uint4*)m.p[0], (const uint4*)m.p[1], (const uint32_t*)m.p[2], m.fmt == F_Q5K ? (const uint32_t*)m.p[3] : nullptr, out, m.K, nsb, m.fmt == F_Q5K ? 1 : 0);
  } else dequant_half(m, out, st);
}

#include "cuda/kernels/prefill/moe_fused_gemm.cuh"
#include "cuda/kernels/prefill/moe_fused_gemm2.cuh"
#include "cuda/kernels/prefill/moe_wgmma.cuh"
#include "cuda/kernels/prefill/chunk_gdn.cuh"

struct PF40 {
  const float* img_emb = nullptr; const int* rowmap_h = nullptr; const int* ovr_h = nullptr; int* rowmap_d = nullptr;
  int RB = 1024; cublasHandle_t cb;
  half *W, *WE[2][3], *hch, *hcloh, *xh, *ah, *xg, *Fg, *sfh, *g1, *g2, *Yd;
  __nv_bfloat16 *xbf;
  float *x, *hc, *hcf, *hcdi, *hcgate, *hpost, *sub_out;
  float *ple_raw, *ple_q, *ple_v, *ple_traw;
  float *ix_qraw, *ix_kraw_tmp, *ix_q;
  float *hn, *qkv, *z, *braw, *araw, *qn, *o, *qg, *kk, *vv, *q, *gate, *lg, *wt, *sgate, *ys, *sg1, *sg2, *taps, *tkn, *tv, *tg, *tb, *traw;
  int *toks, *eid, *cnt, *perm, *inv;
  void **dA[2], **dB[2], **dC[2]; const void **hA[2], **hB[2]; void **hC[2];
  cudaEvent_t ev; int* hcnt;
  cudaStream_t st2; cudaEvent_t evDeq[Q_L], evFree[2];

  bool fgemm = true; int fg_maxt = 0; int *fg_off = nullptr, *fg_tiles = nullptr, *fg_nt = nullptr;
  int smem_optin = 0; bool f2_ok[5] = {}, f3_ok[3] = {};
  bool fg3 = false, fg2 = true; int fg2_ng = 0; int *fg2_off = nullptr, *fg2_tiles = nullptr, *fg2_nt = nullptr;
  bool wg = true; WgMat wgm[Q_L][3]; bool wgm_ok[Q_L] = {};

  static bool q45(int f) { return f == F_Q4K || f == F_Q5K; }
  bool fused2_ok(const L40& L) const { return fgemm && fg2 && q45(L.eg.m.fmt) && L.eu.m.fmt == L.eg.m.fmt && (q45(L.ed.m.fmt) || L.ed.m.fmt == F_Q6K); }
  bool fused_ok(const L40& L) const { return fgemm && q45(L.eg.m.fmt) && L.eu.m.fmt == L.eg.m.fmt && q45(L.ed.m.fmt); }
  bool any_fused(const L40& L) const { return fused2_ok(L) || fused_ok(L); }

  void init(int rb) {
    RB = rb; CB(cublasCreate(&cb));
    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    auto H = [&](half** p, size_t n)  { CK(cudaMalloc(p, n * 2)); CK(cudaMemset(*p, 0, n * 2)); };
    const size_t R = RB, NR = (size_t)RB * X_TOPK;
    H(&W, (size_t)2 * Q_QD * Q_H);
    const size_t EXP = (size_t)X_NE * X_FF * Q_H;
    for (int i = 0; i < 2; i++) for (int j = 0; j < 3; j++) H(&WE[i][j], EXP);
    H(&hch, R * HC_W); H(&hcloh, R * HC_R); H(&xh, R * Q_H); H(&ah, R * Q_QD);
    H(&xg, NR * Q_H); H(&Fg, NR * X_FF); H(&sfh, R * X_FF); H(&g1, NR * X_FF); H(&g2, NR * X_FF); H(&Yd, NR * Q_H);
    CK(cudaMalloc(&xbf, R * Q_H * sizeof(__nv_bfloat16))); CK(cudaMemset(xbf, 0, R * Q_H * sizeof(__nv_bfloat16)));

    F(&x, R * Q_H); F(&hc, R * HC_W); F(&hcf, R * HC_W); F(&hcdi, R * HC_DI_PAD); F(&hcgate, R * HC_W); F(&hpost, R * HC_N); F(&sub_out, R * Q_H);
    F(&ple_raw, R * HC_W); F(&ple_q, R * HC_W); F(&ple_v, R * Q_H); F(&ple_traw, R * HC_W);
    F(&ix_qraw, R * IX_Q); F(&ix_kraw_tmp, R * IX_HD); F(&ix_q, R * IX_Q);
    F(&hn, R * Q_H); F(&qkv, R * G_CH); F(&z, R * G_INNER); F(&braw, R * G_HV); F(&araw, R * G_HV); F(&qn, R * G_HK * G_D); F(&o, R * G_HV * G_D);
    F(&qg, R * 2 * Q_QD); F(&kk, R * Q_KVD); F(&vv, R * Q_KVD); F(&q, R * Q_QD); F(&gate, R * Q_QD);
    F(&lg, R * X_NE); F(&wt, NR); F(&sgate, R); F(&ys, R * Q_H); F(&sg1, R * X_FF); F(&sg2, R * X_FF);
    F(&taps, R * TAPW); F(&tkn, R * G_HK * G_D); F(&tv, R * G_HV * G_D); F(&tg, R * G_HV); F(&tb, R * G_HV); F(&traw, R * G_CH);

    CK(cudaMalloc(&toks, R * 4)); CK(cudaMalloc(&rowmap_d, R * 4)); CK(cudaMalloc(&eid, NR * 4));
    CK(cudaMalloc(&cnt, X_NE * 4)); CK(cudaMalloc(&perm, NR * 4)); CK(cudaMalloc(&inv, NR * 4));
    for (int i = 0; i < 2; i++) {
      CK(cudaMalloc(&dA[i], 2 * X_NE * sizeof(void*))); CK(cudaMalloc(&dB[i], 2 * X_NE * sizeof(void*))); CK(cudaMalloc(&dC[i], 2 * X_NE * sizeof(void*)));
      CK(cudaMallocHost(&hA[i], 2 * X_NE * sizeof(void*))); CK(cudaMallocHost(&hB[i], 2 * X_NE * sizeof(void*))); CK(cudaMallocHost(&hC[i], 2 * X_NE * sizeof(void*)));
    }
    CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
    for (int i = 0; i < Q_L; i++) CK(cudaEventCreateWithFlags(&evDeq[i], cudaEventDisableTiming));
    for (int i = 0; i < 2; i++)   CK(cudaEventCreateWithFlags(&evFree[i], cudaEventDisableTiming));
    CK(cudaMallocHost(&hcnt, X_NE * 4)); CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));

    fgemm = !(getenv("GGUFLASH_FGEMM") && atoi(getenv("GGUFLASH_FGEMM")) == 0);
    fg_maxt = X_NE + (int)((NR + FG_TM - 1) / FG_TM);
    CK(cudaMalloc(&fg_off, X_NE * 4)); CK(cudaMalloc(&fg_tiles, fg_maxt * 4)); CK(cudaMalloc(&fg_nt, 4));
    CK(cudaFuncSetAttribute(moe_gu_fused<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, FG_SMEM));
    CK(cudaFuncSetAttribute(moe_gu_fused<true, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, FG_SMEM));
    CK(cudaFuncSetAttribute(moe_down_fused<false>,      cudaFuncAttributeMaxDynamicSharedMemorySize, FG_SMEM));
    CK(cudaFuncSetAttribute(moe_down_fused<true>,       cudaFuncAttributeMaxDynamicSharedMemorySize, FG_SMEM));

    fg2 = !(getenv("GGUFLASH_FGEMM2") && atoi(getenv("GGUFLASH_FGEMM2")) == 0);
    fg2_ng = getenv("GGUFLASH_FG2_NG") ? atoi(getenv("GGUFLASH_FG2_NG")) : 0;
    CK(cudaMalloc(&fg2_off, X_NE * 4)); CK(cudaMalloc(&fg2_tiles, fg_maxt * 4)); CK(cudaMalloc(&fg2_nt, 4));
    { int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)); }
    f2_ok[1] = f2_attrs<1>(); f2_ok[2] = f2_attrs<2>(); f2_ok[4] = f2_attrs<4>();
    f3_ok[1] = f3_attrs<1>(); f3_ok[2] = f3_attrs<2>();
    fg2 = fg2 && f2_ok[1];
    fg3 = getenv("GGUFLASH_FG3") && atoi(getenv("GGUFLASH_FG3")) == 1 && f3_ok[1] && f3_ok[2];
    wg = !(getenv("GGUFLASH_WGMMA") && atoi(getenv("GGUFLASH_WGMMA")) == 0) && wg_supported();
    if (wg) {
      CK(cudaFuncSetAttribute(moe_wg<2, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, wg_smem(2)));
      CK(cudaFuncSetAttribute(moe_wg<2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, wg_smem(2)));
      CK(cudaFuncSetAttribute(moe_wg<1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, wg_smem(1)));
      CK(cudaFuncSetAttribute(moe_wg<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, wg_smem(1)));
      CK(cudaFuncSetAttribute(moe_wg<1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, wg_smem(1)));
    }
    CK(cudaDeviceSynchronize());
  }

  void gemm(E40& e, const Mat& m, const half* X, float* Y, int ldo, int R, bool add) {
    dequant_half_fast(m, W, e.st);
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.N, R, m.K, &one, W, CUDA_R_16F, m.K, X, CUDA_R_16F, m.K, add ? &one : &zero, Y, CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  void gemm_bf16(const __nv_bfloat16* Wbf, int N, int K, const __nv_bfloat16* X, float* Y, int ldo, int R) {
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, R, K, &one, Wbf, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &zero, Y, CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  void hc_pre(E40& e, const float* w_norm, const Mat& w_di, const Mat& w_up, int R) {
    launch(hc_rms_half, dim3(R, HC_N), 1024, e.st, (const float*)hc, w_norm, hch, hcf, e.m.eps);
    gemm(e, w_di, hch, hcdi, HC_DI_PAD, R, false);
    launch(hc_di_act_h, R, 256, e.st, (const float*)hcdi, HC_DI_PAD, hcloh, hpost);
    gemm(e, w_up, hcloh, hcgate, HC_W, R, false);
    launch(hc_mix_pf, R, 1024, e.st, (const float*)hcf, (const float*)hcgate, xh, hn);
  }

  void grouped(int which, const std::vector<int>& M, const std::vector<int>& N, const std::vector<int>& Kk, const std::vector<int>& lda, const std::vector<int>& ldb, const std::vector<int>& ldc, cudaStream_t st) {
    const int G = (int)M.size(); if (G == 0) return;
    CK(cudaMemcpyAsync(dA[which], hA[which], G * sizeof(void*), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(dB[which], hB[which], G * sizeof(void*), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(dC[which], hC[which], G * sizeof(void*), cudaMemcpyHostToDevice, st));
    std::vector<cublasOperation_t> ta(G, CUBLAS_OP_T), tb2(G, CUBLAS_OP_N); std::vector<float> al(G, 1.f), be(G, 0.f); std::vector<int> gs(G, 1);
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120500
    CB(cublasGemmGroupedBatchedEx(cb, ta.data(), tb2.data(), M.data(), N.data(), Kk.data(), al.data(), (const void* const*)dA[which], CUDA_R_16F, lda.data(), (const void* const*)dB[which], CUDA_R_16F, ldb.data(),
                                  be.data(), (void* const*)dC[which], CUDA_R_16F, ldc.data(), G, gs.data(), CUBLAS_COMPUTE_32F));
#else
    for (int i = 0; i < G; i++)
      CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, M[i], N[i], Kk[i], &al[i], hA[which][i], CUDA_R_16F, lda[i], hB[which][i], CUDA_R_16F, ldb[i], &be[i], hC[which][i], CUDA_R_16F, ldc[i], CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
#endif
  }

  void deq_layer(const M40& m, int l) {
    const int set = l % 2; const L40& L = m.L[l];
    CK(cudaStreamWaitEvent(st2, evFree[set], 0));
    dequant_half_fast(L.eg.m, WE[set][0], st2); dequant_half_fast(L.eu.m, WE[set][1], st2); dequant_half_fast(L.ed.m, WE[set][2], st2);
    CK(cudaEventRecord(evDeq[l], st2));
  }

  template <int NG> bool f3_attrs() const {
    if (f3_smem(2, NG) > smem_optin) return false;
    CK(cudaFuncSetAttribute(moe_fg3<2, NG, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, f3_smem(2, NG)));
    CK(cudaFuncSetAttribute(moe_fg3<2, NG, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, f3_smem(2, NG)));
    CK(cudaFuncSetAttribute(moe_fg3<1, NG, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, f3_smem(1, NG)));
    CK(cudaFuncSetAttribute(moe_fg3<1, NG, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, f3_smem(1, NG)));
    CK(cudaFuncSetAttribute(moe_fg3<1, NG, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, f3_smem(1, NG)));
    return true;
  }
  template <int NG> bool f2_attrs() const {
    if (f2_smem(2, NG) > smem_optin) return false;
    CK(cudaFuncSetAttribute(moe_fg2<2, NG, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, f2_smem(2, NG)));
    CK(cudaFuncSetAttribute(moe_fg2<2, NG, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, f2_smem(2, NG)));
    CK(cudaFuncSetAttribute(moe_fg2<1, NG, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, f2_smem(1, NG)));
    CK(cudaFuncSetAttribute(moe_fg2<1, NG, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, f2_smem(1, NG)));
    CK(cudaFuncSetAttribute(moe_fg2<1, NG, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, f2_smem(1, NG)));
    return true;
  }
  static F2Mat f2m(const Mat& m) { return F2Mat{m.p[0], m.p[1], m.p[2], m.p[3]}; }

  template <int NG> void f3_run(E40& e, const L40& L, int n) {
    const int maxt = X_NE + (n + NG * 64 - 1) / (NG * 64);
    moe_tiles2<<<1, X_NE, 0, e.st>>>((const int*)cnt, fg2_off, fg2_tiles, fg2_nt, maxt, NG * 64);
    const Mat& G = L.eg.m; const Mat& U = L.eu.m; const Mat& D = L.ed.m;
    constexpr int NTH = (NG * 4 * F3_RB + F3_NP) * 32;
    auto gu = G.fmt == F_Q5K ? moe_fg3<2, NG, 1> : moe_fg3<2, NG, 0>;
    gu<<<F2_SWAP ? dim3(X_FF / (64 * F3_RB), maxt) : dim3(maxt, X_FF / (64 * F3_RB)), NTH, f3_smem(2, NG), e.st>>>(f2m(G), f2m(U), (const half*)xh, (const int*)perm, (const int*)cnt, (const int*)fg2_off, (const int*)fg2_tiles, (const int*)fg2_nt, Fg);
    auto dn = D.fmt == F_Q6K ? moe_fg3<1, NG, 2> : D.fmt == F_Q5K ? moe_fg3<1, NG, 1> : moe_fg3<1, NG, 0>;
    dn<<<F2_SWAP ? dim3(Q_H / (64 * F3_RB), maxt) : dim3(maxt, Q_H / (64 * F3_RB)), NTH, f3_smem(1, NG), e.st>>>(f2m(D), f2m(D), (const half*)Fg, (const int*)perm, (const int*)cnt, (const int*)fg2_off, (const int*)fg2_tiles, (const int*)fg2_nt, Yd);
    CK(cudaGetLastError());
  }

  template <int NG> void f2_run(E40& e, const L40& L, int n) {
    const int maxt = X_NE + (n + NG * 64 - 1) / (NG * 64);
    moe_tiles2<<<1, X_NE, 0, e.st>>>((const int*)cnt, fg2_off, fg2_tiles, fg2_nt, maxt, NG * 64);
    const Mat& G = L.eg.m; const Mat& U = L.eu.m; const Mat& D = L.ed.m;
    auto gu = G.fmt == F_Q5K ? moe_fg2<2, NG, 1> : moe_fg2<2, NG, 0>;
    gu<<<F2_SWAP ? dim3(X_FF / 64, maxt) : dim3(maxt, X_FF / 64), NG * 128, f2_smem(2, NG), e.st>>>(f2m(G), f2m(U), (const half*)xh, (const int*)perm, (const int*)cnt, (const int*)fg2_off, (const int*)fg2_tiles, (const int*)fg2_nt, Fg);
    auto dn = D.fmt == F_Q6K ? moe_fg2<1, NG, 2> : D.fmt == F_Q5K ? moe_fg2<1, NG, 1> : moe_fg2<1, NG, 0>;
    dn<<<F2_SWAP ? dim3(Q_H / 64, maxt) : dim3(maxt, Q_H / 64), NG * 128, f2_smem(1, NG), e.st>>>(f2m(D), f2m(D), (const half*)Fg, (const int*)perm, (const int*)cnt, (const int*)fg2_off, (const int*)fg2_tiles, (const int*)fg2_nt, Yd);
    CK(cudaGetLastError());
  }

  void wg_run(E40& e, const L40& L, int n, int l) {
    const Mat& G = L.eg.m; const Mat& U = L.eu.m; const Mat& D = L.ed.m;
    const int gf = G.fmt == F_Q5K ? 1 : 0, df = D.fmt == F_Q6K ? 2 : D.fmt == F_Q5K ? 1 : 0;
    if (!wgm_ok[l]) {
      wgm[l][0] = wg_wmat(f2m(G), gf, (size_t)X_NE * X_FF, Q_H); wgm[l][1] = wg_wmat(f2m(U), gf, (size_t)X_NE * X_FF, Q_H);
      wgm[l][2] = wg_wmat(f2m(D), df, (size_t)X_NE * Q_H, X_FF); wgm_ok[l] = true;
    }
    const int maxt = X_NE + (n + WG_TM - 1) / WG_TM;
    moe_tiles2<<<1, X_NE, 0, e.st>>>((const int*)cnt, fg2_off, fg2_tiles, fg2_nt, maxt, WG_TM);
    moe_gather<<<n, 256, 0, e.st>>>((const half*)xh, (const int*)perm, xg);
    const CUtensorMap tx = wg_tmap(xg, Q_H, n), tf = wg_tmap(Fg, X_FF, n);
    auto gu = gf ? moe_wg<2, 1> : moe_wg<2, 0>;
    gu<<<dim3(X_FF / WG_M, maxt), WG_THREADS, wg_smem(2), e.st>>>(tx, wgm[l][0], wgm[l][1], (const int*)cnt, (const int*)fg2_off, (const int*)fg2_tiles, (const int*)fg2_nt, Fg);
    auto dn = df == 2 ? moe_wg<1, 2> : df == 1 ? moe_wg<1, 1> : moe_wg<1, 0>;
    dn<<<dim3(Q_H / WG_M, maxt), WG_THREADS, wg_smem(1), e.st>>>(tf, wgm[l][2], wgm[l][2], (const int*)cnt, (const int*)fg2_off, (const int*)fg2_tiles, (const int*)fg2_nt, Yd);
    CK(cudaGetLastError());
  }

  void moe_ffn(E40& e, const L40& L, int R, int l, float* x_mean_out) {
    const int n = R * X_TOPK, set = l % 2;
    { const float one = 1.f, zero = 0.f; CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, X_NE, R, Q_H, &one, L.router, Q_H, hn, Q_H, &zero, lg, X_NE)); }
    launch(moe_route, R, 32, e.st, (const float*)lg, (const float*)hn, (const float*)L.sgw, eid, wt, sgate);
    moe_sort<<<X_NE, 1024, 0, e.st>>>((const int*)eid, n, cnt, perm, inv);

    if (fused2_ok(L)) {
      gemm(e, L.sg, xh, sg1, X_FF, R, false); gemm(e, L.su, xh, sg2, X_FF, R, false);
      launch(silu_mul_h, (unsigned)(((size_t)R * X_FF + 255) / 256), 256, e.st, (const float*)sg1, (const float*)sg2, sfh, (size_t)R * X_FF);
      gemm(e, L.sd, sfh, ys, Q_H, R, false);
      const int mean = n / X_NE; int ngs = fg2_ng ? fg2_ng : (mean <= 48 ? 1 : 2);
      while (ngs > 1 && !f2_ok[ngs]) ngs >>= 1;
      if (wg) wg_run(e, L, n, l);
      else if (fg3) { if (ngs == 1) f3_run<1>(e, L, n); else f3_run<2>(e, L, n); }
      else if (ngs == 1) f2_run<1>(e, L, n); else if (ngs == 2) f2_run<2>(e, L, n); else f2_run<4>(e, L, n);
      CK(cudaEventRecord(evFree[set], e.st));
      launch(moe_combine_hc_pf, R, 256, e.st, hc, x_mean_out, (const half*)Yd, (const int*)inv, (const float*)ys, (const float*)wt, (const float*)sgate, (const float*)hpost);
      return;
    }

    if (fused_ok(L)) {
      moe_tiles<<<1, X_NE, 0, e.st>>>((const int*)cnt, fg_off, fg_tiles, fg_nt, fg_maxt);
      gemm(e, L.sg, xh, sg1, X_FF, R, false); gemm(e, L.su, xh, sg2, X_FF, R, false);
      launch(silu_mul_h, (unsigned)(((size_t)R * X_FF + 255) / 256), 256, e.st, (const float*)sg1, (const float*)sg2, sfh, (size_t)R * X_FF);
      gemm(e, L.sd, sfh, ys, Q_H, R, false);
      const int maxt = X_NE + (n + FG_TM - 1) / FG_TM;
      const Mat& G = L.eg.m; const Mat& U = L.eu.m; const Mat& D = L.ed.m;
      auto gu = (G.fmt == F_Q5K) ? moe_gu_fused<true, true> : moe_gu_fused<false, false>;
      gu<<<dim3(maxt, X_FF / 64), 128, FG_SMEM, e.st>>>((const uint4*)G.p[0], (const uint4*)G.p[1], (const uint32_t*)G.p[2], G.fmt == F_Q5K ? (const uint32_t*)G.p[3] : nullptr,
          (const uint4*)U.p[0], (const uint4*)U.p[1], (const uint32_t*)U.p[2], U.fmt == F_Q5K ? (const uint32_t*)U.p[3] : nullptr,
          (const half*)xh, (const int*)perm, (const int*)cnt, (const int*)fg_off, (const int*)fg_tiles, (const int*)fg_nt, Fg);
      auto dn = (D.fmt == F_Q5K) ? moe_down_fused<true> : moe_down_fused<false>;
      dn<<<dim3(maxt, Q_H / 64), 128, FG_SMEM, e.st>>>((const uint4*)D.p[0], (const uint4*)D.p[1], (const uint32_t*)D.p[2], D.fmt == F_Q5K ? (const uint32_t*)D.p[3] : nullptr,
          (const half*)Fg, (const int*)cnt, (const int*)fg_off, (const int*)fg_tiles, (const int*)fg_nt, Yd);
      CK(cudaGetLastError());
      CK(cudaEventRecord(evFree[set], e.st));
      launch(moe_combine_hc_pf, R, 256, e.st, hc, x_mean_out, (const half*)Yd, (const int*)inv, (const float*)ys, (const float*)wt, (const float*)sgate, (const float*)hpost);
      return;
    }

    // Overlapped async dequantization + cuBLAS grouped GEMM (handles IQ4_XS & mixed quantization layers seamlessly)
    CK(cudaMemcpyAsync(hcnt, cnt, X_NE * 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaEventRecord(ev, e.st));
    launch(moe_gather, n, 256, e.st, (const half*)xh, (const int*)perm, xg);
    gemm(e, L.sg, xh, sg1, X_FF, R, false); gemm(e, L.su, xh, sg2, X_FF, R, false);
    launch(silu_mul_h, (unsigned)(((size_t)R * X_FF + 255) / 256), 256, e.st, (const float*)sg1, (const float*)sg2, sfh, (size_t)R * X_FF);
    gemm(e, L.sd, sfh, ys, Q_H, R, false);
    CK(cudaEventSynchronize(ev));
    std::vector<int> M, N, Kk, lda, ldb, ldc;
    std::vector<int> off(X_NE + 1, 0); for (int i = 0; i < X_NE; i++) off[i + 1] = off[i] + hcnt[i];
    int G = 0;
    for (int pass = 0; pass < 2; pass++)
      for (int ex = 0; ex < X_NE; ex++) if (hcnt[ex]) {
        M.push_back(X_FF); N.push_back(hcnt[ex]); Kk.push_back(Q_H); lda.push_back(Q_H); ldb.push_back(Q_H); ldc.push_back(X_FF);
        hA[0][G] = WE[set][pass] + (size_t)ex * X_FF * Q_H; hB[0][G] = xg + (size_t)off[ex] * Q_H; hC[0][G] = (pass ? g2 : g1) + (size_t)off[ex] * X_FF; G++;
      }
    CK(cudaStreamWaitEvent(e.st, evDeq[l], 0));
    grouped(0, M, N, Kk, lda, ldb, ldc, e.st);
    launch(silu_mul_hh, (unsigned)(((size_t)n * X_FF + 255) / 256), 256, e.st, (const half*)g1, (const half*)g2, Fg, (size_t)n * X_FF);
    M.clear(); N.clear(); Kk.clear(); lda.clear(); ldb.clear(); ldc.clear(); G = 0;
    for (int ex = 0; ex < X_NE; ex++) if (hcnt[ex]) {
      M.push_back(Q_H); N.push_back(hcnt[ex]); Kk.push_back(X_FF); lda.push_back(X_FF); ldb.push_back(X_FF); ldc.push_back(Q_H);
      hA[1][G] = WE[set][2] + (size_t)ex * Q_H * X_FF; hB[1][G] = Fg + (size_t)off[ex] * X_FF; hC[1][G] = Yd + (size_t)off[ex] * Q_H; G++;
    }
    grouped(1, M, N, Kk, lda, ldb, ldc, e.st);
    CK(cudaEventRecord(evFree[set], e.st));
    launch(moe_combine_hc_pf, R, 256, e.st, hc, x_mean_out, (const half*)Yd, (const int*)inv, (const float*)ys, (const float*)wt, (const float*)sgate, (const float*)hpost);
  }

  void forward(E40& e, int pos0, const int* th, int R) {
    const M40& m = e.m; const int saved_pdl = g_pdl; g_pdl = 0;
    CB(cublasSetStream(cb, e.st));
    CK(cudaMemcpyAsync(toks, th, (size_t)R * 4, cudaMemcpyHostToDevice, e.st)); e.ctl_rows(pos0, R);
    launch(embed_tok_generic_pf, R, 256, e.st, (const uint8_t*)m.emb, m.emb_type, (const int*)toks, x, Q_H);
    if (rowmap_h) { CK(cudaMemcpyAsync(rowmap_d, rowmap_h, (size_t)R * 4, cudaMemcpyHostToDevice, e.st)); launch(scatter_rows, R, 256, e.st, x, img_emb, (const int*)rowmap_d, Q_H); }
    if (ovr_h)    { CK(cudaMemcpyAsync(e.ovr_dev, ovr_h, (size_t)R * 12, cudaMemcpyHostToDevice, e.st)); e.set_ra(0, 1); }
    launch(hc_init_from_x, R, 256, e.st, (const float*)x, hc);

    if (!any_fused(m.L[0])) deq_layer(m, 0);
    for (int l = 0; l < Q_L; l++) {
      const L40& L = m.L[l];
      if (l + 1 < Q_L && !any_fused(m.L[l + 1])) deq_layer(m, l + 1);

      // ---- Layer-1 PLE applied to res_hc BEFORE hc_attn_norm (qwen4exp.cpp:544-546)
      if (l == PLE_LAYER) {
        launch(ple_lookup, dim3(R, PLE_NH), 128, e.st, (const uint8_t*)m.ple_tab, (const int*)toks, (const int*)m.ple_toks, (const Ctl*)e.b.ctl, (const LCtl*)nullptr, (float*)nullptr, xbf, m.maxctx, m.ple_type, m.ple_scale, 1);
        gemm_bf16(m.ple_key, HC_W, Q_H, xbf, ple_q, HC_W, R);
        gemm_bf16(m.ple_val, Q_H,  Q_H, xbf, ple_v, Q_H,  R);
        launch(ple_gate_norm, dim3(R, HC_N), 512, e.st, (const float*)ple_q, (const float*)hc, (const float*)ple_v, (const float*)m.ple_nk, (const float*)m.ple_nq, (const float*)m.ple_nc, (const int*)toks, m.ple_toks, (const Ctl*)e.b.ctl, (const LCtl*)nullptr, ple_raw, ple_traw, m.maxctx, m.eps, 1);
        launch(ple_conv_apply, dim3(R, HC_W / 256), 256, e.st, (const float*)ple_traw, (const float*)m.ple_convh, (const float*)m.ple_convw, (const float*)ple_raw, (const Ctl*)e.b.ctl, (const LCtl*)nullptr, hc, 1);
        launch(ple_commit_conv, HC_W / 256, 256, e.st, m.ple_convh, (const float*)ple_traw, (const Ctl*)e.b.ctl, 0, 1);
      }

      // ---- Attention HC pre-mix
      hc_pre(e, L.hca_norm, L.hca_di, L.hca_up, R);

      // ---- Linear GDN or QSA Full Attention
      if (L.lin) {
        gemm(e, L.qkv, xh, qkv, G_CH, R, false); gemm(e, L.gate, xh, z, G_INNER, R, false);
        { const float one = 1.f, zero = 0.f;
          CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, G_HV, R, Q_H, &one, L.beta,  Q_H, hn, Q_H, &zero, braw, G_HV));
          CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, G_HV, R, Q_H, &one, L.alpha, Q_H, hn, Q_H, &zero, araw, G_HV)); }
        launch(gdn_prep<Dm>, dim3(R, G_CH / 128), 128, e.st, (const float*)qkv, (const float*)L.convw, L.gp.convh, (const float*)braw, (const float*)araw, (const float*)L.dtb, (const float*)L.ssma, qn, tkn, tv, tg, tb, traw, (const Ctl*)e.b.ctl, 0, 0);
        launch(gdn_conv_commit<Dm>, G_CH / 256, 256, e.st, L.gp.convh, (const float*)traw, (const Ctl*)e.b.ctl);
        if (cgdn::mode() && R >= 128)
          cgdn::prefill<G_HV>(L.gp.S + (size_t)e.seq * G_HV * 128 * 128, qn, tkn, tv, tg, tb, o, R, e.st, [&](float*, float* ox) {
            launch(gdn_rec<Dm>, dim3(G_HV, 16), 128, e.st, L.gp.S, (const float*)qn, (const float*)tkn, (const float*)tv, (const float*)tg, (const float*)tb, ox, (const Ctl*)e.b.ctl, R, 1, 0); });
        else
          launch(gdn_rec<Dm>, dim3(G_HV, 16), 128, e.st, L.gp.S, (const float*)qn, (const float*)tkn, (const float*)tv, (const float*)tg, (const float*)tb, o, (const Ctl*)e.b.ctl, R, 1, 0);
        launch((gdn_post_h<Dm, true>), dim3(R, G_HV), 128, e.st, (const float*)o, (const float*)z, (const float*)L.ssmn, ah);
        gemm(e, L.ssm_out, ah, sub_out, Q_H, R, false);
      } else {
        gemm(e, L.q, xh, qg, 2 * Q_QD, R, false); gemm(e, L.k, xh, kk, Q_KVD, R, false); gemm(e, L.v, xh, vv, Q_KVD, R, false);
        if (m.kvq8) launch(qkrope35_q8<Dm>, dim3(R, Q_NH + 2 * Q_NKV), 256, e.st, (const float*)qg, (const float*)kk, (const float*)vv, (const float*)L.qn, (const float*)L.kn, q, gate, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, (const Ctl*)e.b.ctl, m.ka(), m.base, m.eps, (const RopeAux*)e.b.ra);
        else        launch(qkrope35<Dm>,    dim3(R, Q_NH + 2 * Q_NKV), 256, e.st, (const float*)qg, (const float*)kk, (const float*)vv, (const float*)L.qn, (const float*)L.kn, q, gate, L.Kc, L.Vc, (const Ctl*)e.b.ctl, m.ka(), m.base, m.eps, (const RopeAux*)e.b.ra);

        // QSA Indexer write + 4-cell pool
        launch(f32_to_bf16_vec, (unsigned)(((size_t)R * Q_H / 2 + 255) / 256), 256, e.st, (const float*)hn, xbf, (size_t)R * Q_H);
        gemm_bf16(L.ix_wq, IX_Q,  Q_H, xbf, ix_qraw,     IX_Q,  R);
        gemm_bf16(L.ix_wk, IX_HD, Q_H, xbf, ix_kraw_tmp, IX_HD, R);
        launch(qsa_ix_write, dim3(R, IX_NH + 1), 128, e.st, (const float*)ix_qraw, (const float*)ix_kraw_tmp, (const float*)L.ix_qn, ix_q, L.ix_kraw, L.ix_pos, (const Ctl*)e.b.ctl, (const LCtl*)nullptr, (const RopeAux*)e.b.ra, m.maxctx, m.base, m.eps, 1);
        launch(qsa_ix_pool, R, 128, e.st, (const __nv_bfloat16*)L.ix_kraw, (const int3*)L.ix_pos, (const float*)L.ix_kn, L.ix_kpool, (const Ctl*)e.b.ctl, (const LCtl*)nullptr, m.maxctx, m.max_pools, m.base, m.eps, 1);

        const int r_dense = std::min(R, std::max(0, QSA_THRESH - pos0));
        if (r_dense > 0) {
          if (m.kvq8) attn_flash<Dm, true><<<dim3((r_dense + 15) / 16, Q_NKV), 32 * (Q_NH / Q_NKV), 2 * 32 * 264 * 2, e.st>>>((const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const float*)gate, ah, e.seq, pos0, r_dense, m.ka());
          else        attn_flash<Dm><<<dim3((r_dense + 15) / 16, Q_NKV), 32 * (Q_NH / Q_NKV), 2 * 32 * 264 * 2, e.st>>>((const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const float*)gate, ah, e.seq, pos0, r_dense, m.ka());
        }
        if (r_dense < R) {
          for (int off = r_dense; off < R; off += MAXR) {
            const int c = std::min(MAXR, R - off);
            e.ctl_rows(pos0 + off, c);
            launch(qsa_ix_score, c, 256, e.st, (const float*)(ix_q + (size_t)off * IX_Q), (const __nv_bfloat16*)L.ix_kpool, e.b.qsa_scores, e.b.qsa_idx, e.b.qsa_cnt, (const Ctl*)e.b.ctl, (const LCtl*)nullptr, m.max_pools, 1);
            if (m.kvq8) launch(attn_qsa_split<true>,  dim3(Q_SPL, Q_NKV, c), 256, e.st, (const float*)(q + (size_t)off * Q_QD), (const void*)L.Kc, (const void*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const int*)e.b.qsa_idx, (const int*)e.b.qsa_cnt, e.b.part, e.b.ml, (const Ctl*)e.b.ctl, (const LCtl*)nullptr, m.ka(), 1);
            else        launch(attn_qsa_split<false>, dim3(Q_SPL, Q_NKV, c), 256, e.st, (const float*)(q + (size_t)off * Q_QD), (const void*)L.Kc, (const void*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const int*)e.b.qsa_idx, (const int*)e.b.qsa_cnt, e.b.part, e.b.ml, (const Ctl*)e.b.ctl, (const LCtl*)nullptr, m.ka(), 1);
            launch(attn_qsa_combine_h, dim3(Q_NH, c), 256, e.st, (const float*)e.b.part, (const float*)e.b.ml, (const float*)(gate + (size_t)off * Q_QD), ah + (size_t)off * Q_QD);
          }
          e.ctl_rows(pos0, R);
        }
        gemm(e, L.o, ah, sub_out, Q_H, R, false);
      }
      launch(hc_post_add, R, 512, e.st, hc, (const float*)sub_out, (const float*)hpost);

      // ---- MoE FFN HC pre-mix + MoE + HC post-inject
      hc_pre(e, L.hcf_norm, L.hcf_di, L.hcf_up, R);
      int tap_slot = -1;
      if (g_taps40) {
        static const int tl[D_NTAP_Q4] = {19, 23, 27, 31, 35};
        for (int t = 0; t < D_NTAP_Q4; t++) if (l == tl[t]) tap_slot = t;
      }
      moe_ffn(e, L, R, l, tap_slot >= 0 ? x : nullptr);
      if (tap_slot >= 0) launch(copy_tap40, R, 1024, e.st, (const float*)x, taps, tap_slot);
    }
    g_pdl = saved_pdl;
  }

  int head_token(E40& e, int R, int pos0) {
    const M40& m = e.m; const B40& b = e.b; const int saved_pdl = g_pdl; g_pdl = 0;
    const float* last_hc = hc + (size_t)(R - 1) * HC_W;
    e.ctl_rows(pos0 + R - 1, 1);
    launch(hc_rms_quant, dim3(1, HC_N), 1024, e.st, last_hc, (const float*)m.ohc_norm, b.hc_norm, b.hcB, b.hcsc, m.eps);
    gemv(1, b.hcB, b.hcsc, HC_W, {mkseg(m.ohc_down, b.hc_di, HC_R, 0)}, e.st);
    launch(hc_di_act, 1, 256, e.st, (const float*)b.hc_di, HC_R, b.loB, b.losc, (float*)nullptr);
    gemv(1, b.loB, b.losc, HC_R, {mkseg(m.ohc_up, b.hc_gate, HC_W, 0)}, e.st);
    launch(hc_mix, 1, 1024, e.st, (const float*)b.hc_norm, (const float*)b.hc_gate, (float*)nullptr, b.xB, b.xsc, (int8_t*)nullptr, (float2*)nullptr);
    gemv(1, b.xB, b.xsc, Q_H, {mkseg(m.head, b.logits, m.V, 0)}, e.st);
    if (b.sp) launch(sample_rows<Ctl>, 1, 1024, e.st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.ctl, b.out, b.hist, 0, 0);
    else { launch(argmax1, dim3(1, NB), 256, e.st, (const float*)b.logits, m.V, b.pb, NB); launch(argmax2, 1, 32, e.st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0); }
    int out; CK(cudaMemcpyAsync(&out, b.out, 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st));
    g_pdl = saved_pdl; return out;
  }
};
