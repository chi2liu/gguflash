#pragma once
// Chunked (WY form) Gated-DeltaNet recurrence for the large-batch prefill of the hybrid families (on by default; GGUFLASH_GDN_CHUNK=0: sequential kernel).
// Included by model/<family>/prefill.cuh (needs the family's G_HK, CK, CB, cuBLAS). Decode, verify and fold keep the sequential explicit-fma kernels.
//
// Recurrence (per value head h, key head kh = h % G_HK, state S[c][i], c = value dim, i = key dim, rows t):
//   m = S k_t ; d_t = b_t (v_t - g_t m) ; S <- g_t S + d_t k_t^T ; o_t = scale * S q_t          (g_t = exp(tg_t), b_t = beta)
// Chunk of n <= C rows with incoming state S0; L_t = sum_{j<=t} tg_j inside the chunk, gamma_t = exp(L_t):
//   S_t = gamma_t S0 + sum_{j<=t} exp(L_t - L_j) d_j k_j^T                                   (unrolling S <- g S + d k^T)
//   d_j = b_j v_j - b_j gamma_j S0 k_j - sum_{l<j} b_j exp(L_j - L_l) (k_j.k_l) d_l           (insert S_{j-1} into d_j)
//   => (I + A) D = diag(b) V - diag(b gamma) K S0^T,  A_jl = b_j exp(L_j - L_l)(k_j.k_l), l < j
//   T = (I + A)^-1 (unit lower triangular, forward substitution);  Tw = T diag(b gamma), Tu = T diag(b)
//   W = Tw K,  U = Tu V,  D = U - W S0^T
//   O = scale * ( diag(gamma) Q S0^T + M D ),  M_tj = exp(L_t - L_j)(q_t.k_j) for j <= t
//   S_n = gamma_n S0 + D^T Kd,  Kd = diag(exp(L_n - L_j)) K
//       = gamma_n S0 - S0 W^T Kd + U^T Kd  =  gamma_n S0 + S0 A'_c + B_c,  A'_c = -W^T Kd, B_c = U^T Kd
// So everything except the state chain S_{c+1} = gamma S_c + S_c A'_c + B_c is parallel over (head, chunk): it runs as fp32 batched GEMMs
// (cuBLAS), the chain runs in one kernel (scan), the outputs again as batched GEMMs from the saved S_c.
// Rows past the end of a partial chunk: b = 0 and exp-scales 0 (tg = 0), so their columns of Tw/Tu and rows of Kd/Qg are zero and they change nothing;
// their output rows (inside the prefill buffer, past R) are garbage and never read.

namespace cgdn {
constexpr int C = 64, D = 128, PC = C + 1;
constexpr float SCALE = 0.088388347648318f;

// per (h, ch): L, b, masks -> M, Tw, Tu, Qg, Kd, gamma_n.  grid (HV, nch), block 256
template <int HV>
__global__ void __launch_bounds__(256) prep(const float* __restrict__ qn, const float* __restrict__ tkn, const float* __restrict__ tg, const float* __restrict__ tb, int R, int nch,
                                            const float* __restrict__ KK, const float* __restrict__ QK, float* __restrict__ M, float* __restrict__ Tw, float* __restrict__ Tu,
                                            float* __restrict__ Qg, float* __restrict__ Kd, float* __restrict__ gn) {
  __shared__ float sA[C * PC], sT[C * PC], sL[C], sB[C];
  const int h = blockIdx.x, ch = blockIdx.y, kh = h % G_HK, tid = threadIdx.x, t0 = ch * C, n = min(C, R - t0);
  const size_t idx = (size_t)h * nch + ch, kidx = (size_t)kh * nch + ch;
  if (tid < C) { const bool ok = tid < n; sL[tid] = ok ? tg[(size_t)(t0 + tid) * HV + h] : 0.f; sB[tid] = ok ? tb[(size_t)(t0 + tid) * HV + h] : 0.f; }
  __syncthreads();
  if (tid < 32) {   // inclusive prefix sum of the log decays (warp scan over 2 x 32)
    float a = sL[tid], b = sL[tid + 32];
    for (int o = 1; o < 32; o <<= 1) { const float x = __shfl_up_sync(~0u, a, o), y = __shfl_up_sync(~0u, b, o); if (tid >= o) { a += x; b += y; } }
    b += __shfl_sync(~0u, a, 31);
    sL[tid] = a; sL[tid + 32] = b;
  }
  __syncthreads();
  const float* kk = KK + kidx * C * C; const float* qk = QK + kidx * C * C;
  for (int e = tid; e < C * C; e += 256) {
    const int t = e / C, j = e % C;
    const float r = (j <= t) ? expf(sL[t] - sL[j]) : 0.f;
    sA[t * PC + j] = (j < t) ? sB[t] * r * kk[e] : 0.f;
    M[idx * C * C + e] = (j <= t && t < n) ? r * qk[e] : 0.f;
    sT[t * PC + j] = (t == j) ? 1.f : 0.f;
  }
  __syncthreads();
  for (int t = 1; t < C; t++) {     // T[t][j] = -sum_{l=j}^{t-1} A[t][l] T[l][j]
    if (tid < t) { const int j = tid; float acc = 0.f; for (int l = j; l < t; l++) acc = fmaf(sA[t * PC + l], sT[l * PC + j], acc); sT[t * PC + j] = -acc; }
    __syncthreads();
  }
  for (int e = tid; e < C * C; e += 256) {
    const int t = e / C, j = e % C; const float tv = sT[t * PC + j], bj = sB[j];
    Tu[idx * C * C + e] = tv * bj; Tw[idx * C * C + e] = tv * bj * expf(sL[j]);
  }
  const float Ln = sL[C - 1];
  for (int e = tid; e < C * D; e += 256) {
    const int t = e / D, i = e % D; const bool ok = t < n;
    Qg[idx * C * D + e] = ok ? expf(sL[t]) * qn[((size_t)(t0 + t) * G_HK + kh) * D + i] : 0.f;
    Kd[idx * C * D + e] = ok ? expf(Ln - sL[t]) * tkn[((size_t)(t0 + t) * G_HK + kh) * D + i] : 0.f;
  }
  if (tid == 0) gn[idx] = expf(Ln);
}

// state chain, per chunk c (S_c incoming):  D = U - W S_c^T ;  S_{c+1} = gamma_c S_c + D^T Kd.   Saves S_c^T (for the outputs) and D (in place of U).
// grid (HV, D / 32): 32 value dims (state rows) per block, kept transposed in smem (sST[i][c]); block 256, dyn smem 88 KB.
// X = W S^T: warp w owns chunk rows 8w..8w+7, lane = value column.  S update: warp w owns key dims 16w..16w+15, lane = value column.
template <int HV>
__global__ void __launch_bounds__(256) scan(float* __restrict__ S, int nch, const float* __restrict__ W, const float* __restrict__ Kd, float* __restrict__ U,
                                            const float* __restrict__ gn, float* __restrict__ SallT) {
  extern __shared__ float4 sm4[];
  float* sW = (float*)sm4;          // [C][D]
  float* sK = sW + C * D;           // [C][D]
  float* sST = sK + C * D;          // [D][32]
  float* sD = sST + D * 32;         // [C][32]
  const int h = blockIdx.x, r0 = blockIdx.y * 32, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* Sh = S + ((size_t)h * D + r0) * D;
  for (int e = tid; e < 32 * D; e += 256) { const int c = e / D, i = e % D; sST[i * 32 + c] = Sh[e]; }
  for (int ch = 0; ch < nch; ch++) {
    const size_t idx = (size_t)h * nch + ch;
    __syncthreads();
    const float4* W4 = (const float4*)(W + idx * C * D); const float4* K4 = (const float4*)(Kd + idx * C * D);
#pragma unroll
    for (int u = 0; u < C * D / 4 / 256; u++) { __pipeline_memcpy_async(&sm4[tid + u * 256], &W4[tid + u * 256], 16); __pipeline_memcpy_async(&sm4[C * D / 4 + tid + u * 256], &K4[tid + u * 256], 16); }
    __pipeline_commit();
    float* Sc = SallT + idx * D * D + r0;                       // S_c^T [i][c], this block's 32 columns
    for (int e = tid; e < 32 * D; e += 256) { const int i = e / 32, c = e % 32; Sc[(size_t)i * D + c] = sST[e]; }
    float* Ub = U + idx * C * D + r0;
    float x[8];
#pragma unroll
    for (int a = 0; a < 8; a++) x[a] = Ub[(size_t)(warp * 8 + a) * D + lane];
    __pipeline_wait_prior(0);
    __syncthreads();
    for (int i = 0; i < D; i += 4) {
      const float s0 = sST[i * 32 + lane], s1 = sST[(i + 1) * 32 + lane], s2 = sST[(i + 2) * 32 + lane], s3 = sST[(i + 3) * 32 + lane];
#pragma unroll
      for (int a = 0; a < 8; a++) {
        const float4 wv = *(const float4*)&sW[(warp * 8 + a) * D + i];
        x[a] = fmaf(-wv.x, s0, x[a]); x[a] = fmaf(-wv.y, s1, x[a]); x[a] = fmaf(-wv.z, s2, x[a]); x[a] = fmaf(-wv.w, s3, x[a]);
      }
    }
#pragma unroll
    for (int a = 0; a < 8; a++) { sD[(warp * 8 + a) * 32 + lane] = x[a]; Ub[(size_t)(warp * 8 + a) * D + lane] = x[a]; }
    __syncthreads();
    const float g = gn[idx];
    float acc[16];
#pragma unroll
    for (int a = 0; a < 16; a++) acc[a] = g * sST[(warp * 16 + a) * 32 + lane];
    for (int j = 0; j < C; j++) {
      const float d = sD[j * 32 + lane];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float4 kv = *(const float4*)&sK[j * D + warp * 16 + q * 4];
        acc[q * 4 + 0] = fmaf(kv.x, d, acc[q * 4 + 0]); acc[q * 4 + 1] = fmaf(kv.y, d, acc[q * 4 + 1]);
        acc[q * 4 + 2] = fmaf(kv.z, d, acc[q * 4 + 2]); acc[q * 4 + 3] = fmaf(kv.w, d, acc[q * 4 + 3]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 16; a++) sST[(warp * 16 + a) * 32 + lane] = acc[a];
  }
  __syncthreads();
  for (int e = tid; e < 32 * D; e += 256) { const int c = e / D, i = e % D; Sh[e] = sST[i * 32 + c]; }
}

// max |a-b|, max |b|, sum (a-b)^2, sum b^2 over n floats (b = reference)
__global__ void cmp(const float* a, const float* b, size_t n, double* out) {
  double mx = 0, mr = 0, se = 0, sr = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const double d = (double)a[i] - b[i]; mx = fmax(mx, fabs(d)); mr = fmax(mr, fabs((double)b[i])); se += d * d; sr += (double)b[i] * b[i];
  }
  for (int o = 16; o > 0; o >>= 1) { mx = fmax(mx, __shfl_xor_sync(~0u, mx, o)); mr = fmax(mr, __shfl_xor_sync(~0u, mr, o)); se += __shfl_xor_sync(~0u, se, o); sr += __shfl_xor_sync(~0u, sr, o); }
  if ((threadIdx.x & 31) == 0) {
    unsigned long long* u = (unsigned long long*)out;
    atomicMax(u + 0, __double_as_longlong(mx)); atomicMax(u + 1, __double_as_longlong(mr));
    atomicAdd(out + 2, se); atomicAdd(out + 3, sr);
  }
}

// row-major batched GEMM through cuBLAS (column-major): C(m x n) = alpha op(A) op(B) + beta C, pointer arrays on the device
static void rm_gemm(cublasHandle_t cb, bool ta, bool tb_, int m, int n, int k, float alpha, const float* const* A, int lda, const float* const* B, int ldb, float beta, float* const* Cm, int ldc, int batch) {
  CB(cublasSgemmBatched(cb, tb_ ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &alpha, B, ldb, A, lda, &beta, Cm, ldc, batch));
}

struct Work {
  int hv = 0, nch_cap = 0, nch_ptr = -1; cublasHandle_t cb = nullptr;
  float *KK, *QK, *M, *Tw, *Tu, *Qg, *Kd, *W, *U, *Sall, *gn, *Sref = nullptr, *oref = nullptr; double* stat = nullptr;
  const float** P = nullptr;   // current device pointer table (all GEMMs)
  // one table per (nch, input/output buffers), built once: the last prefill chunk usually has a different nch, and rebuilding the table
  // with a synchronous copy on every switch stalled the stream (it made 27B 2.7K prefill slower than the sequential kernel)
  std::map<std::tuple<int, const void*, const void*, const void*, const void*>, const float**> tabs;
  enum { G1A, G1C, G2A, G2C, G3A, G3B, G3C, G4A, G4B, G4C, G5A, G5B, G5C, G6A, G6C, G7C, G7B, G8A, G8C, G9A, NP };
  void ensure(int HV, int nch) {
    if (!cb) { CB(cublasCreate(&cb)); CB(cublasSetMathMode(cb, getenv("GGUFLASH_GDN_CHUNK_TF32") ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH)); }
    if (nch <= nch_cap && hv == HV) return;
    hv = HV; nch_cap = nch;
    const size_t bh = (size_t)HV * nch, bk = (size_t)G_HK * nch;
    auto F = [](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); };
    F(&KK, bk * C * C); F(&QK, bk * C * C); F(&M, bh * C * C); F(&Tw, bh * C * C); F(&Tu, bh * C * C);
    F(&Qg, bh * C * D); F(&Kd, bh * C * D); F(&W, bh * C * D); F(&U, bh * C * D);
    F(&Sall, bh * D * D); F(&gn, bh);
    for (auto& kv : tabs) cudaFree(kv.second);
    tabs.clear();
  }
  void pointers(int HV, int nch, const float* qn, const float* tkn, const float* tv, float* o) {
    nch_ptr = nch;
    auto key = std::make_tuple(nch, (const void*)qn, (const void*)tkn, (const void*)tv, (const void*)o);
    auto it = tabs.find(key);
    if (it != tabs.end()) { P = it->second; return; }
    CK(cudaMalloc(&P, (size_t)NP * HV * nch * sizeof(float*)));
    tabs[key] = P;
    const size_t bh = (size_t)HV * nch;
    std::vector<const float*> h((size_t)NP * bh, nullptr);
    auto at = [&](int k, size_t i) -> const float*& { return h[(size_t)k * bh + i]; };
    for (int kh = 0; kh < G_HK; kh++) for (int c = 0; c < nch; c++) {
      const size_t i = (size_t)kh * nch + c;
      at(G1A, i) = tkn + ((size_t)c * C * G_HK + kh) * D; at(G1C, i) = KK + i * C * C;
      at(G2A, i) = qn + ((size_t)c * C * G_HK + kh) * D;  at(G2C, i) = QK + i * C * C;
    }
    for (int hh = 0; hh < HV; hh++) for (int c = 0; c < nch; c++) {
      const size_t i = (size_t)hh * nch + c; const int kh = hh % G_HK;
      at(G3A, i) = Tw + i * C * C; at(G3B, i) = tkn + ((size_t)c * C * G_HK + kh) * D; at(G3C, i) = W + i * C * D;
      at(G4A, i) = Tu + i * C * C; at(G4B, i) = tv + ((size_t)c * C * HV + hh) * D;  at(G4C, i) = U + i * C * D;
      at(G7C, i) = U + i * C * D;  at(G7B, i) = Sall + i * D * D;
      at(G8A, i) = Qg + i * C * D; at(G8C, i) = o + ((size_t)c * C * HV + hh) * D;
      at(G9A, i) = M + i * C * C;
    }
    CK(cudaMemcpy(P, h.data(), h.size() * sizeof(float*), cudaMemcpyHostToDevice));
  }
  const float* const* p(int k) const { return P + (size_t)k * hv * nch_ptr; }
  float* const* pw(int k) const { return (float* const*)(P + (size_t)k * hv * nch_ptr); }
};
static Work g_work;
static int g_mode = -1;      // 0 off, 1 chunked (default), 2 chunked + check against the sequential kernel
static int mode() {
  if (g_mode < 0) { g_mode = getenv("GGUFLASH_GDN_CHUNK") ? atoi(getenv("GGUFLASH_GDN_CHUNK")) : 1; if (getenv("GGUFLASH_GDN_CHUNK_CHECK")) g_mode = 2; }
  return g_mode;
}
static int g_layer = 0;

// S: this sequence's state of the layer (HV x 128 x 128). Runs the chunked recurrence over R rows, writes o (scaled) and commits S.
// The prefill buffers qn/tkn/tv/o must hold ceil(R/64)*64 rows. seq_run(Sx, ox) launches the existing sequential kernel (check / timing modes).
template <int HV, class SeqRun>
static void prefill(float* S, const float* qn, const float* tkn, const float* tv, const float* tg, const float* tb, float* o, int R, cudaStream_t st, SeqRun seq_run) {
  static bool attr = false;
  const size_t smS = (size_t)(2 * C * D + D * 32 + C * 32) * 4;
  if (!attr) { CK(cudaFuncSetAttribute(scan<HV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smS)); attr = true; }
  const int nch = (R + C - 1) / C;
  Work& w = g_work; w.ensure(HV, nch); w.pointers(HV, nch, qn, tkn, tv, o);
  CB(cublasSetStream(w.cb, st));
  const int bh = HV * nch, bk = G_HK * nch;
  const bool check = mode() == 2;
  static int timing = getenv("GGUFLASH_GDN_CHUNK_TIME") ? 1 : 0; static cudaEvent_t ev[3];
  if ((check || timing) && !w.Sref) { CK(cudaMalloc(&w.Sref, (size_t)HV * D * D * 4)); CK(cudaMalloc(&w.oref, (size_t)w.nch_cap * C * HV * D * 4)); CK(cudaMalloc(&w.stat, 8 * sizeof(double))); }
  if (timing == 1) { for (auto& e : ev) cudaEventCreate(&e); timing = 2; }
  if (check || timing) CK(cudaMemcpyAsync(w.Sref, S, (size_t)HV * D * D * 4, cudaMemcpyDeviceToDevice, st));
  if (timing) cudaEventRecord(ev[0], st);
  const int LK = G_HK * D, LV = HV * D;
  rm_gemm(w.cb, false, true, C, C, D, 1.f, w.p(Work::G1A), LK, w.p(Work::G1A), LK, 0.f, w.pw(Work::G1C), C, bk);          // KK = K K^T
  rm_gemm(w.cb, false, true, C, C, D, 1.f, w.p(Work::G2A), LK, w.p(Work::G1A), LK, 0.f, w.pw(Work::G2C), C, bk);          // QK = Q K^T
  prep<HV><<<dim3(HV, nch), 256, 0, st>>>(qn, tkn, tg, tb, R, nch, w.KK, w.QK, w.M, w.Tw, w.Tu, w.Qg, w.Kd, w.gn);
  rm_gemm(w.cb, false, false, C, D, C, 1.f, w.p(Work::G3A), C, w.p(Work::G3B), LK, 0.f, w.pw(Work::G3C), D, bh);           // W = Tw K
  rm_gemm(w.cb, false, false, C, D, C, 1.f, w.p(Work::G4A), C, w.p(Work::G4B), LV, 0.f, w.pw(Work::G4C), D, bh);           // U = Tu V
  scan<HV><<<dim3(HV, D / 32), 256, smS, st>>>(S, nch, w.W, w.Kd, w.U, w.gn, w.Sall);                                     // D (in U), S_c^T, final S
  rm_gemm(w.cb, false, false, C, D, D, SCALE, w.p(Work::G8A), D, w.p(Work::G7B), D, 0.f, w.pw(Work::G8C), LV, bh);         // O = s Qg S_c^T
  rm_gemm(w.cb, false, false, C, D, C, SCALE, w.p(Work::G9A), C, w.p(Work::G7C), D, 1.f, w.pw(Work::G8C), LV, bh);         // O += s M D
  CK(cudaGetLastError());
  if (timing) cudaEventRecord(ev[1], st);
  if (check || timing) seq_run(w.Sref, w.oref);
  if (timing) {
    cudaEventRecord(ev[2], st); CK(cudaEventSynchronize(ev[2])); float a, b; cudaEventElapsedTime(&a, ev[0], ev[1]); cudaEventElapsedTime(&b, ev[1], ev[2]);
    fprintf(stderr, "GDNTIME layer %d R=%d chunked %.3f ms | sequential %.3f ms\n", g_layer, R, a, b);
  }
  if (check) {
    double hres[8];
    auto run = [&](const float* a, const float* b, size_t n, double* r) {
      CK(cudaMemsetAsync(w.stat, 0, 8 * sizeof(double), st)); cmp<<<256, 256, 0, st>>>(a, b, n, w.stat);
      CK(cudaMemcpyAsync(r, w.stat, 4 * sizeof(double), cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
    };
    run(o, w.oref, (size_t)R * HV * D, hres); run(S, w.Sref, (size_t)HV * D * D, hres + 4);
    fprintf(stderr, "GDNCHECK layer %d R=%d  o: maxabs %.3e (ref max %.3e) rel_l2 %.3e   S: maxabs %.3e (ref max %.3e) rel_l2 %.3e\n", g_layer, R,
            hres[0], hres[1], sqrt(hres[2] / fmax(hres[3], 1e-30)), hres[4], hres[5], sqrt(hres[6] / fmax(hres[7], 1e-30)));
  }
  g_layer++;
}
}  // namespace cgdn
