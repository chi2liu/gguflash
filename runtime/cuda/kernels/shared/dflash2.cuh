#pragma once
// DFlash2 draft network (block-parallel, bf16 tensor-core path, dynamic 2-tap channel-group convolutions), shared by the qwen35 (27B) and qwen35moe (35B-A3B) families.
// Draft shapes are template parameters (DraftDims27 / DraftDimsMoe); the draft's attention geometry (32 q heads, 8 kv heads, head_dim 128, block of 8 rows) is common to both.
struct DraftDims27  { static constexpr int D_H = 5120, D_FF = 17408, D_DL = 5, D_NTAP = 5; };   // 5 layers, taps of layers 5,19,33,47,61
struct DraftDimsMoe { static constexpr int D_H = 2048, D_FF = 6144,  D_DL = 6, D_NTAP = 8; };   // 6 layers, taps of layers 1,6,11,16,22,27,32,37
#define DRAFT_DIMS(Dd) \
  constexpr int D_H = Dd::D_H, D_FF = Dd::D_FF, D_NTAP = Dd::D_NTAP, D_TAPW = D_NTAP * D_H, D_DYN = 4 * (D_H / 16), DPT = D_H / 1024; \
  (void)D_H; (void)D_FF; (void)D_NTAP; (void)D_TAPW; (void)D_DYN; (void)DPT

// RMSNorm over D_H -> float copy + bf16 fragments. grid R, block 1024 (DPT = D_H/1024 channels per thread)
template <class Dd>
__global__ void __launch_bounds__(1024) rms_bf_f(const float* x, const float* w, float* nf, uint16_t* xb, float eps) {
  DRAFT_DIMS(Dd);
  const int tid = threadIdx.x, r = blockIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_trigger();
  float wv[DPT];
#pragma unroll
  for (int i = 0; i < DPT; i++) wv[i] = w[tid * DPT + i];
  pdl_wait();
  float v[DPT], ss = 0.f;
#pragma unroll
  for (int i = 0; i < DPT; i++) { v[i] = x[(size_t)r * D_H + tid * DPT + i]; ss += v[i] * v[i]; }
  ss = warp_sum(ss);
  __shared__ float red[32];
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) / D_H + eps);
#pragma unroll
  for (int i = 0; i < DPT; i++) { const float o = v[i] * rs * wv[i]; nf[(size_t)r * D_H + tid * DPT + i] = o; bfrag_put(xb, r, tid * DPT + i, D_H / 16, o); }
}
// dynamic convolution. w(s,t,r,c) = base[(s*2+t)*H + c] + dyn[r*D_DYN + (s*2+t)*(H/16) + c/16]; out[r,c] = in[r,c]*w(s,0) + (r>0 ? in[r-1,c]*w(s,1) : 0) [+ res].
// FIN=0 (prepare): writes bf16 fragments;  FIN=1 (finish): adds the residual, writes fp32.  grid R, block 1024
template <class Dd, int FIN>
__global__ void __launch_bounds__(1024) dconv(const float* in, const float* base, const float* dyn, const float* res, float* outf, uint16_t* outb) {
  DRAFT_DIMS(Dd);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < DPT; i++) {
    const int c = tid * DPT + i;
    const float w0 = base[(FIN * 2 + 0) * D_H + c] + dyn[r * D_DYN + (FIN * 2 + 0) * (D_H / 16) + c / 16];
    float o = in[(size_t)r * D_H + c] * w0;
    if (r > 0) o += in[(size_t)(r - 1) * D_H + c] * (base[(FIN * 2 + 1) * D_H + c] + dyn[r * D_DYN + (FIN * 2 + 1) * (D_H / 16) + c / 16]);
    if (FIN) outf[(size_t)r * D_H + c] = o + res[(size_t)r * D_H + c]; else bfrag_put(outb, r, c, D_H / 16, o);
  }
}
template <class Dd>
__global__ void tap_bfrag(const float* taps, uint16_t* xb) {
  DRAFT_DIMS(Dd);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, k = blockIdx.y * 1024 + threadIdx.x;
  bfrag_put(xb, r, k, D_TAPW / 16, taps[(size_t)r * D_TAPW + k]);
}
template <class Dd>
__global__ void silu_bfrag(const float* gate, const float* up, uint16_t* xb) {
  DRAFT_DIMS(Dd);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, k = blockIdx.y * 128 + threadIdx.x;
  const float g = gate[(size_t)r * D_FF + k], u = up[(size_t)r * D_FF + k];
  bfrag_put(xb, r, k, D_FF / 16, g / (1.f + __expf(-g)) * u);
}
// 8 block rows attend (bidirectionally) to their 8 block keys and to the sliding window (2048) of the context cache. grid (NSPL, 8 kv heads, 8 rows)
__global__ void __launch_bounds__(128) dattn2_split(const float* q, const half* Kc, const half* Vc, const half* Kb, const half* Vb, float* part, float* ml, const DCtl* dc, int maxctx) {
  pdl_trigger(); pdl_wait();
  const int s = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
  const int P = dc->nctx, lo = max(0, P + r - 2047), nc = P - lo, len = nc + 8;
  const int chunk = chunk_for(len), start = s * chunk;
  if (start >= len) return;
  const int end = min(len, start + chunk), tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  __shared__ float qs[4][HD];
  __shared__ __align__(16) half Ks[32][HD + 8];
  __shared__ __align__(16) half Vs[32][HD];
  __shared__ float ps[4][32]; __shared__ float scs[4]; __shared__ float mlsh[4][2];
  const float sm = rsqrtf((float)HD);
#pragma unroll
  for (int h = 0; h < 4; h++) qs[h][tid] = q[(size_t)r * 4096 + (kvh * 4 + h) * HD + tid] * sm;
  const half* Kg = Kc + (size_t)kvh * maxctx * HD; const half* Vg = Vc + (size_t)kvh * maxctx * HD;
  const half* Kbl = Kb + (size_t)kvh * 16 * HD; const half* Vbl = Vb + (size_t)kvh * 16 * HD;
  float m = -INFINITY, l = 0.f, acc[4] = {0, 0, 0, 0};
  for (int tile = start; tile < end; tile += 32) {
    for (int j = tid; j < 512; j += 128) {
      const int row = j >> 4, c = j & 15, tt = tile + row;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (tt < end) {
        const half* kp = tt < nc ? Kg + (size_t)(lo + tt) * HD : Kbl + (size_t)(tt - nc) * HD;
        const half* vp = tt < nc ? Vg + (size_t)(lo + tt) * HD : Vbl + (size_t)(tt - nc) * HD;
        kv = *((const uint4*)kp + c); vv = *((const uint4*)vp + c);
      }
      *(uint4*)&Ks[row][c * 8] = kv; *(uint4*)&Vs[row][c * 8] = vv;
    }
    __syncthreads();
    float sc = 0.f;
#pragma unroll
    for (int c = 0; c < 16; c++) {
      uint4 kv = *(const uint4*)&Ks[lane][c * 8]; const half2* k2 = (const half2*)&kv;
#pragma unroll
      for (int i = 0; i < 4; i++) { float2 kf = __half22float2(k2[i]); sc += kf.x * qs[w][c * 8 + 2 * i] + kf.y * qs[w][c * 8 + 2 * i + 1]; }
    }
    const bool valid = tile + lane < end;
    const float sv = valid ? sc : -INFINITY, mn = fmaxf(m, warp_max(sv));
    const float p = valid ? __expf(sv - mn) : 0.f, alpha = __expf(m - mn);
    l = l * alpha + warp_sum(p); m = mn;
    ps[w][lane] = p; if (lane == 0) scs[w] = alpha;
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 4; h++) {
      float a2 = acc[h] * scs[h];
#pragma unroll 8
      for (int t = 0; t < 32; t++) a2 += ps[h][t] * __half2float(Vs[t][tid]);
      acc[h] = a2;
    }
    __syncthreads();
  }
  if (lane == 0) { mlsh[w][0] = m; mlsh[w][1] = l; }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < 4; h++) {
    const size_t idx = ((size_t)r * 32 + kvh * 4 + h) * NSPL + s;
    part[idx * HD + tid] = acc[h];
    if (tid == 0) { ml[idx * 2] = mlsh[h][0]; ml[idx * 2 + 1] = mlsh[h][1]; }
  }
}
__global__ void dattn2_combine(const float* part, const float* ml, uint16_t* xb, const DCtl* dc) {
  pdl_trigger(); pdl_wait();
  const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int P = dc->nctx, lo = max(0, P + r - 2047), len = (P - lo) + 8, chunk = chunk_for(len), nact = (len + chunk - 1) / chunk;
  const size_t base = ((size_t)r * 32 + head) * NSPL;
  float M = -INFINITY;
  for (int s = 0; s < nact; s++) M = fmaxf(M, ml[(base + s) * 2]);
  float L = 0.f, O = 0.f;
  for (int s = 0; s < nact; s++) { const float wgt = __expf(ml[(base + s) * 2] - M); L += ml[(base + s) * 2 + 1] * wgt; O += part[(base + s) * HD + d] * wgt; }
  bfrag_put(xb, r, head * HD + d, 4096 / 16, O / L);
}


// ------------------------------------------------------------------ DFlash2 candidate selector as a chain draft (GGUFLASH_SELECTOR=1)
// The draft checkpoint's candidate selector (hidden projection + predecessor / successor codebooks) re-ranks the top-16 draft candidates of each block
// position with an edge score to the previous pick; the target still verifies every token, so the output is exactly that of plain decoding.
// hs[r] = bf16(f[r] @ Wproj^T) with f = final-norm output of the draft block, r = 0..7.  grid 8, block 1024.
__device__ __forceinline__ float bf16_round_f(float a) { unsigned u = __float_as_uint(a); u += 0x7FFFu + ((u >> 16) & 1u); return __uint_as_float(u & 0xFFFF0000u); }
__device__ __forceinline__ float bf16_bits_f(uint16_t b) { return __uint_as_float(((unsigned)b) << 16); }
template <class Dd>
__global__ void __launch_bounds__(1024) sel_hs(const float* dx, const float* fnorm, const float* W, float* hs, float eps) {
  DRAFT_DIMS(Dd);
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x, o = blockIdx.y * 32 + (threadIdx.x >> 5), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;   // grid (8 rows, 8 chunks of 32 outputs)
  __shared__ float f[D_H]; __shared__ float red[32];
  float v[DPT], ss = 0.f;
#pragma unroll
  for (int i = 0; i < DPT; i++) { v[i] = dx[(size_t)r * D_H + tid * DPT + i]; ss += v[i] * v[i]; }
  ss = warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf(warp_sum(red[lane]) / D_H + eps);
#pragma unroll
  for (int i = 0; i < DPT; i++) f[tid * DPT + i] = v[i] * rs * fnorm[tid * DPT + i];
  __syncthreads();
  float a = 0.f;
  for (int d = lane; d < D_H; d += 32) a += f[d] * W[(size_t)o * D_H + d];
  a = warp_sum(a);
  if (lane == 0) hs[r * 256 + o] = bf16_round_f(a);
}
// top-16 logits (value desc, token id asc) of rows 1..7, two stages.  Stage 1: grid (7 rows, SELSH shards), block 256: 16 rounds of a block-wide arg-max, the winner's thread rescans its strided slice.
static constexpr int SELSH = 32;
__global__ void __launch_bounds__(256) sel_top16_part(const float* logits, int V, float* pv, int* pi) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x + 1, sh = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int lo = (int)((long long)V * sh / SELSH), hi = (int)((long long)V * (sh + 1) / SELSH);
  const float* L = logits + (size_t)r * V;
  __shared__ int chosen[16]; __shared__ float wv[8]; __shared__ int wi[8]; __shared__ int win_i;
  auto scan = [&](int nch, float& bv, int& bi) {
    bv = -INFINITY; bi = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += 256) {
      const float v = L[i]; bool skip = false;
      for (int k = 0; k < nch; k++) skip |= (chosen[k] == i);
      if (!skip && better(v, i, bv, bi)) { bv = v; bi = i; }
    }
  };
  float bv; int bi; scan(0, bv, bi);
  for (int k = 0; k < 16; k++) {
    float v = bv; int i = bi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, i, o); if (better(ov, oi, v, i)) { v = ov; i = oi; } }
    if (lane == 0) { wv[warp] = v; wi[warp] = i; }
    __syncthreads();
    if (tid == 0) {
      float v2 = wv[0]; int i2 = wi[0];
      for (int w2 = 1; w2 < 8; w2++) if (better(wv[w2], wi[w2], v2, i2)) { v2 = wv[w2]; i2 = wi[w2]; }
      win_i = i2; chosen[k] = i2; pv[((size_t)r * SELSH + sh) * 16 + k] = v2; pi[((size_t)r * SELSH + sh) * 16 + k] = i2;
    }
    __syncthreads();
    if (win_i >= lo && win_i < hi && ((win_i - lo) & 255) == tid) scan(k + 1, bv, bi);
    __syncthreads();
  }
}
// Stage 2: grid 7, block 512 (= SELSH * 16 shard winners): 16 rounds of a block-wide arg-max.
__global__ void __launch_bounds__(512) sel_top16_merge(const float* pv, const int* pi, int* cand, float* candv) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x + 1, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float wv[16]; __shared__ int wi[16]; __shared__ int win;
  float v = pv[(size_t)r * SELSH * 16 + tid]; const int idx = pi[(size_t)r * SELSH * 16 + tid];
  for (int k = 0; k < 16; k++) {
    float bv = v; int bi = idx;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o); if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; } }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
      float v2 = wv[0]; int i2 = wi[0];
      for (int w2 = 1; w2 < 16; w2++) if (better(wv[w2], wi[w2], v2, i2)) { v2 = wv[w2]; i2 = wi[w2]; }
      cand[r * 16 + k] = i2; candv[r * 16 + k] = v2; win = i2;
    }
    __syncthreads();
    if (idx == win) v = -INFINITY;
    __syncthreads();
  }
}
// greedy chain: position p (row p+1) picks the candidate c maximizing unary[c] + sum_d Pred[u][d] hs[d] Succ[c][d]; u = previous pick (anchor for p = 0).
// Writes the draft tokens into the verify ctl and dout; stats[p] counts picks that differ from the plain argmax (candidate 0).  1 block of 512.
__global__ void __launch_bounds__(512) sel_chain(const int* cand, const float* candv, const float* hs, const uint16_t* pred, const uint16_t* succ, Ctl* tctl, int* dout, int* stats) {
  pdl_trigger(); pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float w[256]; __shared__ float sc[16]; __shared__ int utok;
  if (tid == 0) utok = tctl->tok[0];
  for (int p = 0; p < 7; p++) {
    const int r = p + 1;
    __syncthreads();
    if (tid < 256) w[tid] = bf16_bits_f(pred[(size_t)utok * 256 + tid]) * hs[r * 256 + tid];
    __syncthreads();
    { const int tokc = cand[r * 16 + warp]; float a = 0.f;
      for (int d = lane; d < 256; d += 32) a += w[d] * bf16_bits_f(succ[(size_t)tokc * 256 + d]);
      a = warp_sum(a);
      if (lane == 0) sc[warp] = candv[r * 16 + warp] + a; }
    __syncthreads();
    if (tid == 0) {
      int best = 0; for (int c = 1; c < 16; c++) if (sc[c] > sc[best]) best = c;
      const int tok = cand[r * 16 + best];
      tctl->tok[1 + p] = tok; dout[p] = tok; utok = tok;
      if (best != 0) atomicAdd(&stats[p], 1);
      if (p == 0) atomicAdd(&stats[8], 1);
    }
  }
}

struct DraftLayer { BMat q, k, v, o, gate, up, down, ckp, mkp; float *in, *post, *qn, *kn, *cbase, *mbase; half *Kc, *Vc, *Kb, *Vb; };
template <class Cfg>
struct DFlash2 {
  using Dd = typename Cfg::Dd; using Eng = typename Cfg::Eng; using Mod = typename Cfg::Mod; using Buf = typename Cfg::Buf;
  static constexpr int D_H = Dd::D_H, D_FF = Dd::D_FF, D_DL = Dd::D_DL, D_NTAP = Dd::D_NTAP, D_TAPW = D_NTAP * D_H, D_DYN = 4 * (D_H / 16);
  std::vector<DraftLayer> L; BMat fc; float *hnorm, *fnorm;
  float *hc, *kc, *vc, *nf, *xr, *dyn, *dq, *dk, *dv, *ao, *g1, *g2, *dx;
  uint16_t *tapb, *xb5, *xb4, *xb17;
  DCtl* dctl; DCtl* ring[64]; int ri = 0; int* dout; int maxctx = 4096; float eps = 1e-6f, base = 1e7f; int mask_id = Cfg::MASK_ID;
  std::map<int, cudaGraphExec_t> ctxg; cudaGraphExec_t blkg = nullptr;
  bool sel = false; float *selW = nullptr, *selhs = nullptr, *selcandv = nullptr, *selpv = nullptr; uint16_t *selPred = nullptr, *selSucc = nullptr; int *selcand = nullptr, *selstat = nullptr, *selpi = nullptr;
  // candidate selector tensors from PREFIX.bin / .manifest (install/export_draft.py --kind selector); loaded by load() when GGUFLASH_SELECTOR=1 (from <draft prefix>sel)
  void load_selector(const std::string& prefix) {
    FILE* mf = fopen((prefix + ".manifest").c_str(), "r"); if (!mf) { fprintf(stderr, "selector: %s.manifest not found (export it with install/export_draft.py --kind selector)\n", prefix.c_str()); exit(1); }
    struct Ent { int N, K; size_t off, nb; }; std::map<std::string, Ent> ents; char nm[256], kd[8]; int N, K; unsigned long long off, nb;
    while (fscanf(mf, "%255s %7s %d %d %llu %llu", nm, kd, &N, &K, &off, &nb) == 6) ents[nm] = {N, K, (size_t)off, (size_t)nb};
    fclose(mf);
    FILE* bf = fopen((prefix + ".bin").c_str(), "rb"); if (!bf) { perror("selector bin"); exit(1); }
    auto get = [&](const std::string& name) -> void* { const Ent& en = ents.at(name); std::vector<char> buf(en.nb); fseek(bf, (long)en.off, SEEK_SET);
      if (fread(buf.data(), 1, en.nb, bf) != en.nb) { fprintf(stderr, "short read %s\n", name.c_str()); exit(1); } return dev_upload(buf.data(), en.nb); };
    selW = (float*)get("hidden_projection"); selPred = (uint16_t*)get("predecessor_codebook"); selSucc = (uint16_t*)get("successor_codebook"); fclose(bf);
    CK(cudaMalloc(&selhs, 8 * 256 * 4)); CK(cudaMalloc(&selcandv, 8 * 16 * 4)); CK(cudaMalloc(&selcand, 8 * 16 * 4)); CK(cudaMalloc(&selstat, 16 * 4));
    CK(cudaMalloc(&selpv, 8 * SELSH * 16 * 4)); CK(cudaMalloc(&selpi, 8 * SELSH * 16 * 4)); CK(cudaMemset(selstat, 0, 16 * 4));
    sel = true; CK(cudaDeviceSynchronize());
  }
  void load(const std::string& prefix, int maxctx_) {
    maxctx = maxctx_;
    FILE* mf = fopen((prefix + ".manifest").c_str(), "r"); if (!mf) { perror("manifest"); exit(1); }
    struct Ent { std::string kind; int N, K; size_t off, nb; };
    std::map<std::string, Ent> ents; char nm[256], kd[8]; int N, K; unsigned long long off, nb;
    while (fscanf(mf, "%255s %7s %d %d %llu %llu", nm, kd, &N, &K, &off, &nb) == 6) ents[nm] = {kd, N, K, (size_t)off, (size_t)nb};
    fclose(mf);
    FILE* bf = fopen((prefix + ".bin").c_str(), "rb"); if (!bf) { perror("bin"); exit(1); }
    auto get = [&](const std::string& name) -> void* {
      const Ent& e = ents.at(name); std::vector<char> buf(e.nb);
      fseek(bf, (long)e.off, SEEK_SET); if (fread(buf.data(), 1, e.nb, bf) != e.nb) { fprintf(stderr, "short read %s\n", name.c_str()); exit(1); }
      return dev_upload(buf.data(), e.nb);
    };
    auto lin = [&](const std::string& name) { BMat m; const Ent& e = ents.at(name); m.N = e.N; m.K = e.K; m.w = (uint4*)get(name); return m; };
    auto vec = [&](const std::string& name) { return (float*)get(name); };
    for (int l = 0; l < D_DL; l++) {
      const std::string p = "layers." + std::to_string(l) + ".";
      DraftLayer d;
      d.q = lin(p + "self_attn.q_proj.weight"); d.k = lin(p + "self_attn.k_proj.weight"); d.v = lin(p + "self_attn.v_proj.weight"); d.o = lin(p + "self_attn.o_proj.weight");
      d.gate = lin(p + "mlp.gate_proj.weight"); d.up = lin(p + "mlp.up_proj.weight"); d.down = lin(p + "mlp.down_proj.weight");
      d.ckp = lin(p + "attention_conv.kernel_projection.weight"); d.mkp = lin(p + "mlp_conv.kernel_projection.weight");
      d.in = vec(p + "input_layernorm.weight"); d.post = vec(p + "post_attention_layernorm.weight"); d.qn = vec(p + "self_attn.q_norm.weight"); d.kn = vec(p + "self_attn.k_norm.weight");
      d.cbase = vec(p + "attention_conv.base_kernel"); d.mbase = vec(p + "mlp_conv.base_kernel");
      const size_t kv = (size_t)8 * maxctx * HD * sizeof(half);
      CK(cudaMalloc(&d.Kc, kv)); CK(cudaMalloc(&d.Vc, kv)); CK(cudaMalloc(&d.Kb, 8 * 16 * HD * 2)); CK(cudaMalloc(&d.Vb, 8 * 16 * HD * 2));
      L.push_back(d);
    }
    fc = lin("fc.weight"); hnorm = vec("hidden_norm.weight"); fnorm = vec("norm.weight"); fclose(bf);
    if (getenv("GGUFLASH_SELECTOR") && atoi(getenv("GGUFLASH_SELECTOR"))) load_selector(prefix + "sel");
    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    F(&hc, (size_t)MAXR * D_H); F(&kc, (size_t)MAXR * 1024); F(&vc, (size_t)MAXR * 1024); F(&nf, (size_t)MAXR * D_H);   // nf: the context pass normalizes up to MAXR rows
    F(&xr, 16 * D_H); F(&dx, 16 * D_H); F(&dyn, 16 * D_DYN);
    F(&dq, 16 * 4096); F(&dk, 16 * 1024); F(&dv, 16 * 1024); F(&ao, 16 * D_H); F(&g1, 16 * D_FF); F(&g2, 16 * D_FF);
    auto U = [&](uint16_t** p, size_t ksteps) { const size_t n = (size_t)8 * ksteps * 32 * 8; CK(cudaMalloc(p, n)); CK(cudaMemset(*p, 0, n)); };
    U(&tapb, D_TAPW / 16); U(&xb5, D_H / 16); U(&xb4, 256); U(&xb17, D_FF / 16);
    CK(cudaMalloc(&dctl, sizeof(DCtl))); CK(cudaMalloc(&dout, 16 * 4)); CK(cudaMemset(dctl, 0, sizeof(DCtl)));
    for (int i = 0; i < 64; i++) CK(cudaMallocHost(&ring[i], sizeof(DCtl)));
    CK(cudaDeviceSynchronize());
  }
  void set_ctl(cudaStream_t st, int ctx_pos0, int c, int start, int nctx, int anchor) {
    DCtl* h = ring[ri++ & 63]; h->ctx_pos0 = ctx_pos0; h->c = c; h->start = start; h->nctx = nctx; h->tok[0] = anchor; for (int i = 1; i < 16; i++) h->tok[i] = mask_id;
    CK(cudaMemcpyAsync(dctl, h, sizeof(DCtl), cudaMemcpyHostToDevice, st));
  }
  void enqueue_ctx(Eng& e, int cb, cudaStream_t st) {
    g_kid = 9; launch(tap_bfrag<Dd>, dim3(cb, D_TAPW / 1024), 1024, st, (const float*)e.b.taps, tapb);
    gemvb(cb, tapb, D_TAPW, {bseg(fc, hc, D_H, 0)}, st);
    g_kid = 9; launch(rms_bf_f<Dd>, cb, 1024, st, (const float*)hc, (const float*)hnorm, nf, xb5, eps);
    for (int l = 0; l < D_DL; l++) {
      gemvb(cb, xb5, D_H, {bseg(L[l].k, kc, 1024, 0), bseg(L[l].v, vc, 1024, 0)}, st);
      g_kid = 9; launch(dctx_store, dim3(cb, 16), 128, st, (const float*)kc, (const float*)vc, (const float*)L[l].kn, L[l].Kc, L[l].Vc, (const DCtl*)dctl, maxctx, base, eps);
    }
  }
  void enqueue_block(Eng& e, cudaStream_t st) {
    const Mod& m = e.m; const Buf& b = e.b;
    g_kid = 9; Cfg::embed_toks(m, dctl, dx, st);
    for (int l = 0; l < D_DL; l++) {
      DraftLayer& d = L[l];
      g_kid = 9; launch(rms_bf_f<Dd>, 8, 1024, st, (const float*)dx, (const float*)d.in, nf, xb5, eps);
      gemvb(8, xb5, D_H, {bseg(d.ckp, dyn, D_DYN, 0)}, st);
      g_kid = 9; launch(dconv<Dd, 0>, 8, 1024, st, (const float*)nf, (const float*)d.cbase, (const float*)dyn, (const float*)nullptr, (float*)nullptr, xb5);
      gemvb(8, xb5, D_H, {bseg(d.q, dq, 4096, 0), bseg(d.k, dk, 1024, 0), bseg(d.v, dv, 1024, 0)}, st);
      g_kid = 9; launch(dblk_qkrope, dim3(8, 48), 128, st, dq, (const float*)dk, (const float*)dv, (const float*)d.qn, (const float*)d.kn, d.Kb, d.Vb, (const DCtl*)dctl, base, eps);
      g_kid = 9; launch(dattn2_split, dim3(NSPL, 8, 8), 128, st, (const float*)dq, (const half*)d.Kc, (const half*)d.Vc, (const half*)d.Kb, (const half*)d.Vb, b.part, b.ml, (const DCtl*)dctl, maxctx);
      g_kid = 9; launch(dattn2_combine, dim3(32, 8), 128, st, (const float*)b.part, (const float*)b.ml, xb4, (const DCtl*)dctl);
      gemvb(8, xb4, 4096, {bseg(d.o, ao, D_H, 0)}, st);
      g_kid = 9; launch(dconv<Dd, 1>, 8, 1024, st, (const float*)ao, (const float*)d.cbase, (const float*)dyn, (const float*)dx, xr, (uint16_t*)nullptr);
      g_kid = 9; launch(rms_bf_f<Dd>, 8, 1024, st, (const float*)xr, (const float*)d.post, nf, xb5, eps);
      gemvb(8, xb5, D_H, {bseg(d.mkp, dyn, D_DYN, 0)}, st);
      g_kid = 9; launch(dconv<Dd, 0>, 8, 1024, st, (const float*)nf, (const float*)d.mbase, (const float*)dyn, (const float*)nullptr, (float*)nullptr, xb5);
      gemvb(8, xb5, D_H, {bseg(d.gate, g1, D_FF, 0), bseg(d.up, g2, D_FF, 0)}, st);
      g_kid = 9; launch(silu_bfrag<Dd>, dim3(8, D_FF / 128), 128, st, (const float*)g1, (const float*)g2, xb17);
      gemvb(8, xb17, D_FF, {bseg(d.down, ao, D_H, 0)}, st);
      g_kid = 9; launch(dconv<Dd, 1>, 8, 1024, st, (const float*)ao, (const float*)d.mbase, (const float*)dyn, (const float*)xr, dx, (uint16_t*)nullptr);
    }
    g_kid = 1; launch(rmsnorm_quant<D_H / 1024>, 8, 1024, st, (const float*)dx, (const float*)fnorm, b.xB, b.xsc, eps);
    gemv(8, b.xB, b.xsc, D_H, {mkseg(m.head, b.logits, m.V, 0)}, st);
    g_kid = 7; launch(argmax1, dim3(8, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB);
    g_kid = 8; launch(argmax2, 8, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0);
    if (!sel) { g_kid = 9; launch(dflash_finish, 1, 32, st, (const int*)b.out, b.ctl, dout); }
    else {                                       // selector chain: re-rank the top-16 candidates of rows 1..7 (writes the verify tokens and dout like dflash_finish)
      g_kid = 9; launch(sel_hs<Dd>, dim3(8, 8), 1024, st, (const float*)dx, (const float*)fnorm, (const float*)selW, selhs, eps);
      g_kid = 9; launch(sel_top16_part, dim3(7, SELSH), 256, st, (const float*)b.logits, m.V, selpv, selpi);
      g_kid = 9; launch(sel_top16_merge, 7, 512, st, (const float*)selpv, (const int*)selpi, selcand, selcandv);
      g_kid = 9; launch(sel_chain, 1, 512, st, (const int*)selcand, (const float*)selcandv, (const float*)selhs, (const uint16_t*)selPred, (const uint16_t*)selSucc, b.ctl, dout, selstat);
    }
  }
  cudaGraphExec_t make(std::function<void()> fn, cudaStream_t st) {
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal)); fn();
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr)); return ex;
  }
  void ctx_update(Eng& e, int ctx_pos0, int c) {
    set_ctl(e.st, ctx_pos0, c, 0, 0, 0);
    const int cb = bucket(c);
    if (!ctxg.count(cb)) ctxg[cb] = make([&] { enqueue_ctx(e, cb, e.st); }, e.st);
    CK(cudaGraphLaunch(ctxg[cb], e.st));
  }
  void run_block(Eng& e, int start, int anchor) {
    set_ctl(e.st, 0, 0, start, start, anchor);
    if (!blkg) blkg = make([&] { enqueue_block(e, e.st); }, e.st);
    CK(cudaGraphLaunch(blkg, e.st));
  }
};




