#pragma once
// ------------------------------------------------------------------ model
struct XExp { Mat m; long es[4] = {0, 0, 0, 0}; };         // all experts of one layer as one tile-major matrix; es[i] = bytes of expert e's slice per unit of e in pointer i
static XExp repack_exps(const Gguf& g, const std::string& name) {
  const Tensor& t = g.tensors.at(name);
  if (t.dims.size() != 3) { fprintf(stderr, "expected a 3-D expert tensor: %s\n", name.c_str()); exit(1); }
  const int K = (int)t.dims[0], Ne = (int)t.dims[1], E = (int)t.dims[2];
  if (t.type != 8 && t.type != 12 && t.type != 13 && t.type != 14) { fprintf(stderr, "unsupported expert type %d for %s\n", t.type, name.c_str()); exit(1); }
  const size_t before = g_upsz.size();
  XExp x; x.m = repack_native(t.type, g.base + g.data_start + t.off, Ne * E, K, name.c_str());
  const size_t nt_total = (size_t)Ne * E / 16;
  for (int i = 0; i < 4; i++) if (x.m.p[i]) {
    const size_t sz = g_upsz.at(before + i);
    if (sz % nt_total) { fprintf(stderr, "tile stride not integral for %s ptr %d\n", name.c_str(), i); exit(1); }
    x.es[i] = (long)(sz / nt_total * (size_t)(Ne / 16));
  }
  return x;
}
struct L36 {
  bool lin = false;
  Mat qkv, gate, ssm_out;                              // GDN projections (Q8_0)
  float *alpha = nullptr, *beta = nullptr;             // GDN gates: F32 [32][2048]
  Mat q, k, v, o;                                      // full attention (Q8_0)
  XExp eg, eu, ed; Mat sg, su, sd; float *router = nullptr, *sgw = nullptr;    // MoE
  float *an = nullptr, *pn = nullptr, *convw = nullptr, *dtb = nullptr, *ssma = nullptr, *ssmn = nullptr, *qn = nullptr, *kn = nullptr;
  half *Kc = nullptr, *Vc = nullptr; float *Ksc = nullptr, *Vsc = nullptr;   // --kv q8: Kc / Vc hold int8 codes, Ksc / Vsc the per-row scales
  GdnPtrs gp{};
};
struct M36 {
  int V = 0, maxctx = 0, nseq = 1; float eps = 1e-6f, base = 1e7f;
  std::vector<L36> L; float* onorm = nullptr; Mat head; uint8_t* emb = nullptr;
  GdnPtrs* gptrs = nullptr; int ngdn = 0;
  const int* pt = nullptr; int maxp = 0, npages = 0; bool kvq8 = false;              // KV addressing: page table (nullptr: contiguous slots of maxctx positions), see cuda/abi/kv.cuh
  KvAddr ka() const { return {pt, maxp, maxctx}; }
};
static std::string bn(int l, const char* s) { return "blk." + std::to_string(l) + "." + s; }
static M36 load36(const Gguf& g, int maxctx, int nseq = 1, bool paged = false, size_t pool_mb = 0, bool q8 = false) {
  M36 m; m.maxctx = maxctx; m.nseq = nseq; m.kvq8 = q8;
  if (paged) { int nattn = 0; for (int l = 0; l < Q_L; l++) nattn += ((l + 1) % 4 == 0); m.maxp = (maxctx + KV_PAGE - 1) / KV_PAGE + 2; m.npages = kv_pool_pages(pool_mb, (size_t)nattn * 2 * Q_NKV * KV_PAGE * (q8 ? Q_HD + 4 : Q_HD * 2), nseq, m.maxp); }
  if (g.sval.at("general.architecture") != "qwen35moe") { fprintf(stderr, "not a qwen35moe GGUF\n"); exit(1); }
  const int nl = (int)g.nval.at("qwen35moe.block_count");
  if (nl != Q_L || (int)g.nval.at("qwen35moe.embedding_length") != Q_H || (int)g.nval.at("qwen35moe.attention.head_count") != Q_NH || (int)g.nval.at("qwen35moe.full_attention_interval") != 4 ||
      (int)g.nval.at("qwen35moe.expert_count") != X_NE || (int)g.nval.at("qwen35moe.expert_used_count") != X_TOPK) { fprintf(stderr, "this build is specialized for the Qwen3.6-35B-A3B shapes\n"); exit(1); }
  m.eps = (float)g.nval.at("qwen35moe.attention.layer_norm_rms_epsilon"); m.base = (float)g.nval.at("qwen35moe.rope.freq_base");
  const Tensor& te = g.tensors.at("token_embd.weight");
  if (te.type != 8) { fprintf(stderr, "embedding must be Q8_0\n"); exit(1); }
  m.V = (int)te.dims[1];
  m.emb = (uint8_t*)dev_upload(g.base + g.data_start + te.off, (size_t)m.V * (Q_H / 32) * 34);
  m.onorm = load_f32(g, "output_norm.weight"); m.head = repack(g, "output.weight");
  std::vector<GdnPtrs> gp;
  for (int l = 0; l < nl; l++) {
    L36 L; L.lin = ((l + 1) % 4) != 0;
    L.an = load_f32(g, bn(l, "attn_norm.weight")); L.pn = load_f32(g, bn(l, "post_attention_norm.weight"));
    L.router = load_f32(g, bn(l, "ffn_gate_inp.weight")); L.sgw = load_f32(g, bn(l, "ffn_gate_inp_shexp.weight"));
    L.eg = repack_exps(g, bn(l, "ffn_gate_exps.weight")); L.eu = repack_exps(g, bn(l, "ffn_up_exps.weight")); L.ed = repack_exps(g, bn(l, "ffn_down_exps.weight"));
    L.sg = repack(g, bn(l, "ffn_gate_shexp.weight")); L.su = repack(g, bn(l, "ffn_up_shexp.weight")); L.sd = repack(g, bn(l, "ffn_down_shexp.weight"));
    if (L.lin) {
      L.qkv = repack(g, bn(l, "attn_qkv.weight")); L.gate = repack(g, bn(l, "attn_gate.weight")); L.ssm_out = repack(g, bn(l, "ssm_out.weight"));
      L.alpha = load_f32(g, bn(l, "ssm_alpha.weight")); L.beta = load_f32(g, bn(l, "ssm_beta.weight"));
      L.convw = load_f32(g, bn(l, "ssm_conv1d.weight")); L.dtb = load_f32(g, bn(l, "ssm_dt.bias")); L.ssma = load_f32(g, bn(l, "ssm_a")); L.ssmn = load_f32(g, bn(l, "ssm_norm.weight"));
      GdnPtrs p{};
      CK(cudaMalloc(&p.S, (size_t)nseq * G_HV * 128 * 128 * 4)); CK(cudaMemset(p.S, 0, (size_t)nseq * G_HV * 128 * 128 * 4));
      CK(cudaMalloc(&p.convh, (size_t)nseq * G_CH * 3 * 4)); CK(cudaMemset(p.convh, 0, (size_t)nseq * G_CH * 3 * 4));
      CK(cudaMalloc(&p.tkn, (size_t)MAXR * G_HK * G_D * 4)); CK(cudaMalloc(&p.tv, (size_t)MAXR * G_HV * G_D * 4));
      CK(cudaMalloc(&p.tg, (size_t)MAXR * G_HV * 4)); CK(cudaMalloc(&p.tb, (size_t)MAXR * G_HV * 4)); CK(cudaMalloc(&p.traw, (size_t)MAXR * G_CH * 4));
      L.gp = p; gp.push_back(p);
    } else {
      L.q = repack(g, bn(l, "attn_q.weight")); L.k = repack(g, bn(l, "attn_k.weight")); L.v = repack(g, bn(l, "attn_v.weight")); L.o = repack(g, bn(l, "attn_output.weight"));
      L.qn = load_f32(g, bn(l, "attn_q_norm.weight")); L.kn = load_f32(g, bn(l, "attn_k_norm.weight"));
      const size_t rows = paged ? (size_t)m.npages * Q_NKV * KV_PAGE : (size_t)nseq * Q_NKV * maxctx, kv = rows * Q_HD * (q8 ? 1 : sizeof(half));
      CK(cudaMalloc(&L.Kc, kv)); CK(cudaMalloc(&L.Vc, kv));
      if (q8) { CK(cudaMalloc(&L.Ksc, rows * 4)); CK(cudaMalloc(&L.Vsc, rows * 4)); CK(cudaMemset(L.Ksc, 0, rows * 4)); CK(cudaMemset(L.Vsc, 0, rows * 4)); }
    }
    m.L.push_back(L);
    if (l % 8 == 7) fprintf(stderr, "  loaded %d/%d layers\n", l + 1, nl);
  }
  m.ngdn = (int)gp.size(); m.gptrs = (GdnPtrs*)dev_upload(gp.data(), gp.size() * sizeof(GdnPtrs));
  return m;
}


__global__ void embed_toks_q80(const uint8_t* emb, const DCtl* dc, float* x, int K) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x; const uint8_t* row = emb + (size_t)dc->tok[r] * (K / 32) * 34;
  for (int i = threadIdx.x; i < K; i += blockDim.x) { const uint8_t* b = row + (i >> 5) * 34; x[(size_t)r * K + i] = __half2float(*(const half*)b) * (float)(int8_t)b[2 + (i & 31)]; }
}
static bool g_taps36 = false;
static constexpr int TAPW = 8 * Q_H;       // 8 tap layers per row



struct B36 {
  float *x, *skbuf, *qkv, *z, *braw, *araw, *qn, *o, *qg, *kk, *vv, *q, *gate, *part, *ml, *hn, *lg, *wt, *sgate, *sgate_raw, *yR, *ys, *g1, *g2, *sg1, *sg2, *logits, *taps;
  int* eid; int* gu;                                  // gu: expert-grouping tables for the grouped MoE decode path (2..16 rows)
  int8_t *xB, *aB, *fB, *xT, *fT; float2 *xsc, *asc, *fsc, *xTsc, *fTsc;
  Best* pb; int *out, *hist; Ctl* ctl; SParams* sp; RopeAux* ra;
};
template <int NT, int NW>
__global__ void __launch_bounds__(NW * 32) gemv_mma_x(MArgsX a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  const int bid = blockIdx.x;
  int si = 0; if (a.nseg > 1 && bid >= a.seg[1].block0) si = 1; if (a.nseg > 2 && bid >= a.seg[2].block0) si = 2; if (a.nseg > 3 && bid >= a.seg[3].block0) si = 3;
  MSeg s = a.seg[si]; const int8_t* xBp = a.xB; const float2* xscp = a.xsc; bool first = true;
  {                            // expert-indirect segment (MoE): grid.y = route; expert id / activation tile come from device memory
    pdl_wait(); first = false;
    const MSegX& sx = a.seg[si];
    const int j = blockIdx.y, e = sx.eidx[j];
    s.p0 = (const char*)s.p0 + (size_t)e * sx.es[0]; s.p1 = (const char*)s.p1 + (size_t)e * sx.es[1]; s.p2 = (const char*)s.p2 + (size_t)e * sx.es[2]; s.p3 = (const char*)s.p3 + (size_t)e * sx.es[3];
    xBp += (size_t)(j / sx.xdiv) * sx.xoff; xscp += (size_t)(j / sx.xdiv) * sx.soff; s.out += (size_t)j * sx.ooff;
  }
  const int tile = bid - s.block0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int K = a.K, nsb = K >> 8, ngroups = K >> 5;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
  pdl_trigger();

  if (s.fmt == F_Q4K) {
    const uint4* qs = (const uint4*)s.p0; const uint4* meta = (const uint4*)s.p1; const uint32_t* dd = (const uint32_t*)s.p2;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4];
#pragma unroll
      for (int k = 0; k < 4; k++) w[k] = __ldg(qs + base * 128 + k * 32 + lane);
      const uint4 mA = __ldg(meta + base * 16 + g), mB = __ldg(meta + base * 16 + g + 8);
      const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
      if (first) { pdl_wait(); first = false; }   // weights are read-only: fetched before waiting on the producer kernel
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int k = j >> 1, sh = (j & 1) * 4;
        const uint32_t m = 0x0F0F0F0Fu;
        const uint32_t a0 = (w[k].x >> sh) & m, a2 = (w[k].y >> sh) & m, a1 = (w[k].z >> sh) & m, a3 = (w[k].w >> sh) & m;
        const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
        const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)xBp + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)xscp + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4];
          mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
          acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
          acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else if (s.fmt == F_Q5K) {
    const uint4* qs = (const uint4*)s.p0; const uint4* meta = (const uint4*)s.p1; const uint32_t* dd = (const uint32_t*)s.p2; const uint32_t* qhp = (const uint32_t*)s.p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4]; uint32_t qhw[4];
#pragma unroll
      for (int k = 0; k < 4; k++) { w[k] = __ldg(qs + base * 128 + k * 32 + lane); qhw[k] = __ldg(qhp + base * 128 + k * 32 + lane); }
      const uint4 mA = __ldg(meta + base * 16 + g), mB = __ldg(meta + base * 16 + g + 8);
      const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int k = j >> 1, hl = j & 1, sh = hl * 4;
        const uint32_t m = 0x0F0F0F0Fu, qq = qhw[k];
        const uint32_t a0 = ((w[k].x >> sh) & m) | (spread4((qq >> (4 * (hl * 4 + 0))) & 15) << 4);
        const uint32_t a2 = ((w[k].y >> sh) & m) | (spread4((qq >> (4 * (hl * 4 + 1))) & 15) << 4);
        const uint32_t a1 = ((w[k].z >> sh) & m) | (spread4((qq >> (4 * (hl * 4 + 2))) & 15) << 4);
        const uint32_t a3 = ((w[k].w >> sh) & m) | (spread4((qq >> (4 * (hl * 4 + 3))) & 15) << 4);
        const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
        const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)xBp + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)xscp + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4];
          mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
          acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
          acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else if (s.fmt == F_Q80) {
    const uint4* wq = (const uint4*)s.p0; const uint4* dp = (const uint4*)s.p1;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 W[8];
#pragma unroll
      for (int j = 0; j < 8; j++) W[j] = __ldg(wq + (base * 8 + j) * 32 + lane);
      const uint4 dAv = __ldg(dp + base * 16 + g), dBv = __ldg(dp + base * 16 + g + 8);
      if (first) { pdl_wait(); first = false; }
      const uint32_t dA4[4] = {dAv.x, dAv.y, dAv.z, dAv.w}, dB4[4] = {dBv.x, dBv.y, dBv.z, dBv.w};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float Af = __half2float(__ushort_as_half((unsigned short)(dA4[j >> 1] >> ((j & 1) * 16))));
        const float Ag = __half2float(__ushort_as_half((unsigned short)(dB4[j >> 1] >> ((j & 1) * 16))));
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)xBp + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)xscp + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4];
          mma_k32_s8(c, W[j].x, W[j].z, W[j].y, W[j].w, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0];
          acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2];
          acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    }
  } else if (s.fmt == F_IQ4XS) {
    const uint4* qs = (const uint4*)s.p0; const uint2* scp = (const uint2*)s.p1; const half* dp = (const half*)s.p2;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4];
#pragma unroll
      for (int q = 0; q < 4; q++) w[q] = __ldg(qs + (base * 4 + q) * 32 + lane);
      const uint2 sA = __ldg(scp + base * 16 + g), sB = __ldg(scp + base * 16 + g + 8);
      const float dA = __half2float(dp[base * 16 + g]), dB = __half2float(dp[base * 16 + g + 8]);
      if (first) { pdl_wait(); first = false; }
      const uint32_t sA4[2] = {sA.x, sA.y}, sB4[2] = {sB.x, sB.y};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t wg = (j & 1) ? w[j >> 1].z : w[j >> 1].x, wg8 = (j & 1) ? w[j >> 1].w : w[j >> 1].y;
        const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
        const float Af = dA * (float)(int8_t)(sA4[j >> 2] >> ((j & 3) * 8)), Ag = dB * (float)(int8_t)(sB4[j >> 2] >> ((j & 3) * 8));
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)xBp + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)xscp + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4];
          mma_k32_s8(c, (uint32_t)av.x, (uint32_t)bv.x, (uint32_t)av.y, (uint32_t)bv.y, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0];
          acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2];
          acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    }
  } else {
    const uint4* ql = (const uint4*)s.p0; const uint2* qh = (const uint2*)s.p1; const uint4* scp = (const uint4*)s.p2; const half* dp = (const half*)s.p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = __ldg(scp + base * 16 + g), sG8 = __ldg(scp + base * 16 + g + 8);
      const float dG = __half2float(dp[base * 16 + g]), dG8 = __half2float(dp[base * 16 + g + 8]);
      uint4 Wp = __ldg(ql + (base * 4) * 32 + lane); uint2 Hp = __ldg(qh + (base * 4) * 32 + lane);
      if (first) { pdl_wait(); first = false; }
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const uint4 W = q4 == 0 ? Wp : __ldg(ql + (base * 4 + q4) * 32 + lane);
        const uint2 H = q4 == 0 ? Hp : __ldg(qh + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int st = q4 * 4 + u;
          const uint32_t a0 = unpack6(u, W.x, W.y, H.x), a1 = unpack6(u, W.z, W.w, H.y);
          const float Rg = dG * (float)(int8_t)sel_byte(sG, st), Rg8 = dG8 * (float)(int8_t)sel_byte(sG8, st);
          const int group = sb * 8 + (st >> 1);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint32_t b = *((const uint32_t*)xBp + (((size_t)n * ngroups + group) * 32 + lane) * 2 + (st & 1));
            const float4 xv = *((const float4*)xscp + ((size_t)n * ngroups + group) * 4 + t4);
            int c[4];
            mma_k16(c, a0, a1, b);
            acc[n][0] += xv.x * Rg * (float)c[0];
            acc[n][1] += xv.z * Rg * (float)c[1];
            acc[n][2] += xv.x * Rg8 * (float)c[2];
            acc[n][3] += xv.z * Rg8 * (float)c[3];
          }
        }
      }
    }
  }
  if (first) pdl_wait();
#pragma unroll
  for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
    for (int n = 0; n < NTS; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[warp][n * 4 + e][lane] = acc[pass * NTS + n][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
      const int e = idx >> 5, l = idx & 31;
      float v = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) v += red[w2][e][l];
      const int n = pass * NTS + (e >> 2), ei = e & 3, lg = l >> 2, lt = l & 3;
      const int row = tile * 16 + lg + (ei >> 1) * 8;
      const int col = n * 8 + lt * 2 + (ei & 1);
      if (col < a.R) {
        float* o = s.out + (size_t)col * s.ldo + row;
        if (s.mode == 0) *o = v; else *o += v;
      }
    }
    __syncthreads();
  }
}


// ------------------------------------------------------------------ expert-grouped MoE decode (2 <= R <= 16 rows)
// Group the R*8 routes by expert, so that every expert's weights are read once for all rows that chose it.
// gu layout (ints): [0] = number of units; [16+u] = expert of unit u; [144+u] = number of routes of unit u; [272+16u+i] = route id (row*8+k) of the i-th route of unit u (ascending). <= 128 units, <= 16 routes per unit.
// Units are numbered in order of first appearance, routes inside a unit ascend, so the table depends only on eid. grid 1, block 128 (n <= 128 routes).
__global__ void __launch_bounds__(128) moe_group(const int* eid, int n, int* gu) {
  pdl_trigger(); pdl_wait();
  __shared__ int s_e[128], s_rank[128], s_unit[X_NE], s_cnt[128], s_nu;
  const int j = threadIdx.x;
  if (j < n) { const int e = eid[j]; s_e[j] = e; int r = 0; for (int i = 0; i < j; i++) r += (eid[i] == e); s_rank[j] = r; }
  if (j < 128) s_cnt[j] = 0;
  __syncthreads();
  if (j == 0) { int u = 0; for (int i = 0; i < n; i++) if (s_rank[i] == 0) { s_unit[s_e[i]] = u; gu[16 + u] = s_e[i]; u++; } s_nu = u; gu[0] = u; }
  __syncthreads();
  if (j < n) { const int u = s_unit[s_e[j]]; gu[272 + 16 * u + s_rank[j]] = j; atomicAdd(&s_cnt[u], 1); }
  __syncthreads();
  if (j < s_nu) gu[144 + j] = s_cnt[j];
}
// silu(gate)*up per route -> activation fragments in the standard row layout, route j as row j (K = 512)
__global__ void moe_silu_quant_g(const float* gate, const float* up, int8_t* fT, float2* fTsc) {
  pdl_trigger(); pdl_wait();
  const int j = blockIdx.x, gi = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const size_t o = (size_t)j * X_FF + gi * 32 + lane; const float g = gate[o], u = up[o];
  quant_store(g / (1.f + __expf(-g)) * u, j, gi, X_FF / 32, fT, fTsc, lane);
}
// Same arithmetic as gemv_mma_x (one weight tile of an expert, int8 mma, per-column fp32 accumulation, fixed warp order), but the activation columns of the mma are the rows
// that chose this expert (up to 8*NT). grid (tiles, units). Activations come from a standard row-tiled fragment buffer; route -> row is j >> rshift. A column's result does not depend on
// the other columns, so it is bit-identical to the one-route-per-tile kernel.
struct MArgsG { const int8_t* xB; const float2* xsc; int K, rshift, nseg; MSegX seg[2]; const int* gu; };
template <int NT, int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) gemv_mma_g(MArgsG a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  pdl_wait();
  const int u = blockIdx.y;
  if (u >= a.gu[0]) return;
  const int bid = blockIdx.x;
  int si = 0; if (a.nseg > 1 && bid >= a.seg[1].block0) si = 1;
  const MSegX& sx = a.seg[si];
  const int e = a.gu[16 + u], cnt = a.gu[144 + u]; const int* lst = a.gu + 272 + 16 * u;
  const char* p0 = (const char*)sx.p0 + (size_t)e * sx.es[0]; const char* p1 = (const char*)sx.p1 + (size_t)e * sx.es[1];
  const char* p2 = (const char*)sx.p2 + (size_t)e * sx.es[2]; const char* p3 = (const char*)sx.p3 + (size_t)e * sx.es[3];
  const int tile = bid - sx.block0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int K = a.K, nsb = K >> 8, ngroups = K >> 5;
  // per lane: source rows of the B-fragment column (g) and of the two scale columns (2*t4, 2*t4+1) of every column tile
  int srcb[NT], src0[NT], src1[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) {
    const int cb = n * 8 + g, c0 = n * 8 + 2 * t4;
    srcb[n] = cb < cnt ? (lst[cb] >> a.rshift) : -1; src0[n] = c0 < cnt ? (lst[c0] >> a.rshift) : -1; src1[n] = c0 + 1 < cnt ? (lst[c0 + 1] >> a.rshift) : -1;
  }
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int q = 0; q < 4; q++) acc[n][q] = 0.f;
  auto ldb = [&](int n, int group) -> uint2 {
    const int s = srcb[n]; if (s < 0) return make_uint2(0u, 0u);
    return *((const uint2*)a.xB + ((size_t)(s >> 3) * ngroups + group) * 32 + (s & 7) * 4 + t4);
  };
  auto ldb1 = [&](int n, int group, int half) -> uint32_t {
    const int s = srcb[n]; if (s < 0) return 0u;
    return *((const uint32_t*)a.xB + (((size_t)(s >> 3) * ngroups + group) * 32 + (s & 7) * 4 + t4) * 2 + half);
  };
  auto ldx = [&](int n, int group) -> float4 {
    float2 x0 = make_float2(0.f, 0.f), x1 = x0; const int s0 = src0[n], s1 = src1[n];
    if (s0 >= 0) x0 = a.xsc[((size_t)(s0 >> 3) * ngroups + group) * 8 + (s0 & 7)];
    if (s1 >= 0) x1 = a.xsc[((size_t)(s1 >> 3) * ngroups + group) * 8 + (s1 & 7)];
    return make_float4(x0.x, x0.y, x1.x, x1.y);
  };
  pdl_trigger();
  if (sx.fmt == F_Q4K || sx.fmt == F_Q5K) {
    const bool q5 = sx.fmt == F_Q5K;
    const uint4* qs = (const uint4*)p0; const uint4* meta = (const uint4*)p1; const uint32_t* dd = (const uint32_t*)p2; const uint32_t* qhp = (const uint32_t*)p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4]; uint32_t qhw[4] = {0, 0, 0, 0};
#pragma unroll
      for (int k = 0; k < 4; k++) { w[k] = __ldg(qs + base * 128 + k * 32 + lane); if (q5) qhw[k] = __ldg(qhp + base * 128 + k * 32 + lane); }
      const uint4 mA = __ldg(meta + base * 16 + g), mB = __ldg(meta + base * 16 + g + 8);
      const float2 dA = __half22float2(*(const half2*)&dd[base * 16 + g]), dB = __half22float2(*(const half2*)&dd[base * 16 + g + 8]);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int k = j >> 1, hl = j & 1, sh = hl * 4;
        const uint32_t m = 0x0F0F0F0Fu, qq = qhw[k];
        uint32_t a0 = (w[k].x >> sh) & m, a2 = (w[k].y >> sh) & m, a1 = (w[k].z >> sh) & m, a3 = (w[k].w >> sh) & m;
        if (q5) {
          a0 |= spread4((qq >> (4 * (hl * 4 + 0))) & 15) << 4; a2 |= spread4((qq >> (4 * (hl * 4 + 1))) & 15) << 4;
          a1 |= spread4((qq >> (4 * (hl * 4 + 2))) & 15) << 4; a3 |= spread4((qq >> (4 * (hl * 4 + 3))) & 15) << 4;
        }
        const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
        const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = ldb(n, group); const float4 xv = ldx(n, group);
          int c[4];
          mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y);
          acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y);
          acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else {                                   // Q6_K
    const uint4* ql = (const uint4*)p0; const uint2* qh = (const uint2*)p1; const uint4* scp = (const uint4*)p2; const half* dp = (const half*)p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = __ldg(scp + base * 16 + g), sG8 = __ldg(scp + base * 16 + g + 8);
      const float dG = __half2float(dp[base * 16 + g]), dG8 = __half2float(dp[base * 16 + g + 8]);
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const uint4 W = __ldg(ql + (base * 4 + q4) * 32 + lane);
        const uint2 H = __ldg(qh + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int uu = 0; uu < 4; uu++) {
          const int st = q4 * 4 + uu;
          const uint32_t a0 = unpack6(uu, W.x, W.y, H.x), a1 = unpack6(uu, W.z, W.w, H.y);
          const float Rg = dG * (float)(int8_t)sel_byte(sG, st), Rg8 = dG8 * (float)(int8_t)sel_byte(sG8, st);
          const int group = sb * 8 + (st >> 1);
#pragma unroll
          for (int n = 0; n < NT; n++) {
            const uint32_t b = ldb1(n, group, st & 1); const float4 xv = ldx(n, group);
            int c[4];
            mma_k16(c, a0, a1, b);
            acc[n][0] += xv.x * Rg * (float)c[0];
            acc[n][1] += xv.z * Rg * (float)c[1];
            acc[n][2] += xv.x * Rg8 * (float)c[2];
            acc[n][3] += xv.z * Rg8 * (float)c[3];
          }
        }
      }
    }
  }
#pragma unroll
  for (int pass = 0; pass < NT / NTS; pass++) {
#pragma unroll
    for (int n = 0; n < NTS; n++)
#pragma unroll
      for (int q = 0; q < 4; q++) red[warp][n * 4 + q][lane] = acc[pass * NTS + n][q];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
      const int q = idx >> 5, l = idx & 31;
      float v = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) v += red[w2][q][l];
      const int n = pass * NTS + (q >> 2), ei = q & 3, lg = l >> 2, lt = l & 3;
      const int row = tile * 16 + lg + (ei >> 1) * 8;
      const int col = n * 8 + lt * 2 + (ei & 1);
      if (col < cnt) sx.out[(size_t)lst[col] * sx.ooff + row] = v;
    }
    __syncthreads();
  }
}

static MSegX mkseg_moe(const XExp& x, int Nexp, const int* eidx, float* out, int ooff, int K, int xdiv) {
  MSegX s{}; s.fmt = x.m.fmt; s.N = Nexp; s.ldo = Nexp; s.mode = 0;
  s.p0 = x.m.p[0]; s.p1 = x.m.p[1]; s.p2 = x.m.p[2]; s.p3 = x.m.p[3]; s.out = out;
  s.eidx = eidx; for (int i = 0; i < 4; i++) s.es[i] = x.es[i];
  s.xoff = (long)(K / 32) * 256; s.soff = (long)(K / 32) * 8; s.ooff = ooff; s.xdiv = xdiv; return s;
}
// Format-specialized streaming ld_cs_u4 grouped MoE GEMV (identical NW & reduction order to gemv_mma_x/g -> 100% bit-exact)
template <int NW, int MINB, int FMT>
__global__ void __launch_bounds__(NW * 32, MINB) gemv_moe_g_spec(MArgsG a) {
  __shared__ float red[NW][4][32];
  pdl_wait();
  const int u = blockIdx.y;
  if (u >= a.gu[0]) return;
  const int bid = blockIdx.x;
  int si = 0; if (a.nseg > 1 && bid >= a.seg[1].block0) si = 1;
  const MSegX& sx = a.seg[si];
  const int e = a.gu[16 + u], cnt = a.gu[144 + u];
  const int* lst = a.gu + 272 + 16 * u;
  const char* p0 = (const char*)sx.p0 + (size_t)e * sx.es[0];
  const char* p1 = (const char*)sx.p1 + (size_t)e * sx.es[1];
  const char* p2 = (const char*)sx.p2 + (size_t)e * sx.es[2];
  const char* p3 = (const char*)sx.p3 + (size_t)e * sx.es[3];
  const int tile = bid - sx.block0, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nsb = a.K >> 8, ngroups = a.K >> 5;
  const int srcb = (g < cnt) ? (lst[g] >> a.rshift) : -1;
  const int src0 = (2 * t4 < cnt) ? (lst[2 * t4] >> a.rshift) : -1;
  const int src1 = (2 * t4 + 1 < cnt) ? (lst[2 * t4 + 1] >> a.rshift) : -1;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  auto ldb = [&](int group) -> uint2 {
    if (srcb < 0) return make_uint2(0u, 0u);
    return *((const uint2*)a.xB + ((size_t)(srcb >> 3) * ngroups + group) * 32 + (srcb & 7) * 4 + t4);
  };
  auto ldb1 = [&](int group, int half) -> uint32_t {
    if (srcb < 0) return 0u;
    return *((const uint32_t*)a.xB + (((size_t)(srcb >> 3) * ngroups + group) * 32 + (srcb & 7) * 4 + t4) * 2 + half);
  };
  auto ldx = [&](int group) -> float4 {
    float2 x0 = make_float2(0.f, 0.f), x1 = x0;
    if (src0 >= 0) x0 = a.xsc[((size_t)(src0 >> 3) * ngroups + group) * 8 + (src0 & 7)];
    if (src1 >= 0) x1 = a.xsc[((size_t)(src1 >> 3) * ngroups + group) * 8 + (src1 & 7)];
    return make_float4(x0.x, x0.y, x1.x, x1.y);
  };
  pdl_trigger();
  if constexpr (FMT == F_Q4K) {
    const uint4* qs = (const uint4*)p0; const uint4* meta = (const uint4*)p1; const uint32_t* dd = (const uint32_t*)p2;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 mA = ld_cs_u4(meta + base * 16 + g), mB = ld_cs_u4(meta + base * 16 + g + 8);
      const uint32_t uA = ld_cs_u32(dd + base * 16 + g), uB = ld_cs_u32(dd + base * 16 + g + 8);
      const float2 dA = __half22float2(*(const half2*)&uA), dB = __half22float2(*(const half2*)&uB);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint4 wk = ld_cs_u4(qs + base * 128 + k * 32 + lane);
#pragma unroll
        for (int hl = 0; hl < 2; hl++) {
          const int j = 2 * k + hl, sh = hl * 4;
          const uint32_t a0 = (wk.x >> sh) & 0x0F0F0F0Fu, a2 = (wk.y >> sh) & 0x0F0F0F0Fu, a1 = (wk.z >> sh) & 0x0F0F0F0Fu, a3 = (wk.w >> sh) & 0x0F0F0F0Fu;
          const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
          const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
          const int group = sb * 8 + j;
          const uint2 b = ldb(group); const float4 xv = ldx(group);
          int c[4]; mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[0] += xv.x * (Af * (float)c[0] - Bf * xv.y); acc[1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[2] += xv.x * (Ag * (float)c[2] - Bg * xv.y); acc[3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else if constexpr (FMT == F_Q5K) {
    const uint4* qs = (const uint4*)p0; const uint4* meta = (const uint4*)p1; const uint32_t* dd = (const uint32_t*)p2; const uint32_t* qhp = (const uint32_t*)p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 mA = ld_cs_u4(meta + base * 16 + g), mB = ld_cs_u4(meta + base * 16 + g + 8);
      const uint32_t uA = ld_cs_u32(dd + base * 16 + g), uB = ld_cs_u32(dd + base * 16 + g + 8);
      const float2 dA = __half22float2(*(const half2*)&uA), dB = __half22float2(*(const half2*)&uB);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint4 wk = ld_cs_u4(qs + base * 128 + k * 32 + lane);
        const uint32_t qhk = ld_cs_u32(qhp + base * 128 + k * 32 + lane);
#pragma unroll
        for (int hl = 0; hl < 2; hl++) {
          const int j = 2 * k + hl, sh = hl * 4;
          const uint32_t hb = qhk >> (hl * 16);
          const uint32_t a0 = ((wk.x >> sh) & 0x0F0F0F0Fu) | (spread4(hb & 15) << 4);
          const uint32_t a2 = ((wk.y >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 4) & 15) << 4);
          const uint32_t a1 = ((wk.z >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 8) & 15) << 4);
          const uint32_t a3 = ((wk.w >> sh) & 0x0F0F0F0Fu) | (spread4((hb >> 12) & 15) << 4);
          const float Af = dA.x * (float)sel_byte(mA, j), Bf = dA.y * (float)sel_byte(mA, 8 + j);
          const float Ag = dB.x * (float)sel_byte(mB, j), Bg = dB.y * (float)sel_byte(mB, 8 + j);
          const int group = sb * 8 + j;
          const uint2 b = ldb(group); const float4 xv = ldx(group);
          int c[4]; mma_k32(c, a0, a1, a2, a3, b.x, b.y);
          acc[0] += xv.x * (Af * (float)c[0] - Bf * xv.y); acc[1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[2] += xv.x * (Ag * (float)c[2] - Bg * xv.y); acc[3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else if constexpr (FMT == F_Q6K) {
    const uint4* ql = (const uint4*)p0; const uint2* qh = (const uint2*)p1; const uint4* scp = (const uint4*)p2; const half* dp = (const half*)p3;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 sG = ld_cs_u4(scp + base * 16 + g), sG8 = ld_cs_u4(scp + base * 16 + g + 8);
      const float dG = __half2float(__ldg(dp + base * 16 + g)), dG8 = __half2float(__ldg(dp + base * 16 + g + 8));
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const uint4 W = ld_cs_u4(ql + (base * 4 + q4) * 32 + lane);
        const uint2 H = ld_cs_u2(qh + (base * 4 + q4) * 32 + lane);
#pragma unroll
        for (int uu = 0; uu < 4; uu++) {
          const int st = q4 * 4 + uu;
          const uint32_t a0 = unpack6(uu, W.x, W.y, H.x), a1 = unpack6(uu, W.z, W.w, H.y);
          const float Rg = dG * (float)(int8_t)sel_byte(sG, st), Rg8 = dG8 * (float)(int8_t)sel_byte(sG8, st);
          const int group = sb * 8 + (st >> 1);
          const uint32_t b = ldb1(group, st & 1); const float4 xv = ldx(group);
          int c[4]; mma_k16(c, a0, a1, b);
          acc[0] += xv.x * Rg * (float)c[0]; acc[1] += xv.z * Rg * (float)c[1];
          acc[2] += xv.x * Rg8 * (float)c[2]; acc[3] += xv.z * Rg8 * (float)c[3];
        }
      }
    }
  }
#pragma unroll
  for (int q = 0; q < 4; q++) red[warp][q][lane] = acc[q];
  __syncthreads();
  for (int idx = threadIdx.x; idx < 128; idx += NW * 32) {
    const int q = idx >> 5, l = idx & 31;
    float v = 0.f;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++) v += red[w2][q][l];
    const int ei = q & 3, lg = l >> 2, lt = l & 3;
    const int row = tile * 16 + lg + (ei >> 1) * 8;
    const int col = lt * 2 + (ei & 1);
    if (col < cnt) sx.out[(size_t)lst[col] * sx.ooff + row] = v;
  }
}

static void gemv_moe(int routes, const int8_t* xB, const float2* xsc, int K, std::vector<MSegX> segs, cudaStream_t st) {
  MArgsX a; a.xB = xB; a.xsc = xsc; a.K = K; a.R = 1; a.nseg = (int)segs.size();
  int blk = 0;
  for (size_t i = 0; i < segs.size(); i++) { segs[i].block0 = blk; blk += segs[i].N / 16; a.seg[i] = segs[i]; }
  if (K == 512) launch(gemv_mma_x<1, 2>, dim3(blk, routes), 64, st, a);
  else          launch(gemv_mma_x<1, 8>, dim3(blk, routes), 256, st, a);
}

static void gemv_moe_g(int R, int units, const int8_t* xB, const float2* xsc, int K, int rshift, std::vector<MSegX> segs, const int* gu, cudaStream_t st) {
  MArgsG a; a.xB = xB; a.xsc = xsc; a.K = K; a.rshift = rshift; a.nseg = (int)segs.size(); a.gu = gu;
  int blk = 0; bool all_same = true;
  for (size_t i = 0; i < segs.size(); i++) { segs[i].block0 = blk; blk += segs[i].N / 16; a.seg[i] = segs[i]; all_same &= (segs[i].fmt == segs[0].fmt); }
  const int fmt0 = segs[0].fmt;
  if (K == 512) {
    if (all_same && fmt0 == F_Q4K) { launch(gemv_moe_g_spec<2, 16, F_Q4K>, dim3(blk, units), 64, st, a); return; }
    if (all_same && fmt0 == F_Q5K) { launch(gemv_moe_g_spec<2, 12, F_Q5K>, dim3(blk, units), 64, st, a); return; }
    if (all_same && fmt0 == F_Q6K) { launch(gemv_moe_g_spec<2, 12, F_Q6K>, dim3(blk, units), 64, st, a); return; }
    launch(gemv_mma_g<1, 2, 8>, dim3(blk, units), 64, st, a);
  } else {
    if (all_same && fmt0 == F_Q4K) { launch(gemv_moe_g_spec<8, 4, F_Q4K>, dim3(blk, units), 256, st, a); return; }
    if (all_same && fmt0 == F_Q5K) { launch(gemv_moe_g_spec<8, 4, F_Q5K>, dim3(blk, units), 256, st, a); return; }
    if (all_same && fmt0 == F_Q6K) { launch(gemv_moe_g_spec<8, 4, F_Q6K>, dim3(blk, units), 256, st, a); return; }
    launch(gemv_mma_g<1, 8, 4>, dim3(blk, units), 256, st, a);
  }
}
static std::function<void(int, int)> g_moe_hook;     // debug only (never set while a graph is captured): called after moe_route of layer l with R rows
// lc != nullptr: lanes pass (rows of nlanes sequences packed, see cuda/kernels/shared/qwen35_lanes.cuh); no commit, the accepted rows are folded per lane afterwards
static void enqueue36_spl(const M36& m, const B36& b, int R, int mode, bool commit, cudaStream_t st, bool skip_head, bool bat, const LCtl* lc, int nlanes, int spl) {
  g_kid = 0; launch(embed_q80, R, 256, st, (const uint8_t*)m.emb, (const Ctl*)b.ctl, b.x, Q_H);
  const bool grp = R >= 3 && R <= 8 && !getenv("GGUFLASH_MOE_NOGROUP");     // 4- and 8-row passes (verification, small batches); 2 rows and >8 rows measured slower grouped
  for (int l = 0; l < Q_L; l++) {
    const L36& L = m.L[l];
    g_kid = 1; launch(rms_dual<2>, R, 1024, st, (const float*)b.x, (const float*)L.an, b.xB, b.xsc, b.hn, (int8_t*)nullptr, (float2*)nullptr, m.eps);
    if (L.lin) {
      gemv(R, b.xB, b.xsc, Q_H, {mkseg(L.qkv, b.qkv, G_CH, 0), mkseg(L.gate, b.z, G_INNER, 0)}, st);
      g_kid = 2; launch(dense_f32_dual36<8>, dim3(G_HV, (R + 7) / 8), 64, st, (const float*)L.beta, G_HV, b.braw, (const float*)L.alpha, G_HV, b.araw, (const float*)b.hn, Q_H, R);
      if (lc) {
        g_kid = 3; launch(gdn_prep_L<Dm>, dim3(R, G_CH / 128), 128, st, (const float*)b.qkv, (const float*)L.convw, (const float*)L.gp.convh, (const float*)b.braw, (const float*)b.araw, (const float*)L.dtb, (const float*)L.ssma,
                          b.qn, L.gp.tkn, L.gp.tv, L.gp.tg, L.gp.tb, L.gp.traw, lc);
        g_kid = 4; launch(gdn_rec_L<Dm>, dim3(G_HV, 16, nlanes), 128, st, (const float*)L.gp.S, (const float*)b.qn, (const float*)L.gp.tkn, (const float*)L.gp.tv, (const float*)L.gp.tg, (const float*)L.gp.tb, b.o, lc);
      } else {
      g_kid = 3; launch(gdn_prep<Dm>, dim3(R, G_CH / 128), 128, st, (const float*)b.qkv, (const float*)L.convw, L.gp.convh, (const float*)b.braw, (const float*)b.araw, (const float*)L.dtb, (const float*)L.ssma,
                        b.qn, L.gp.tkn, L.gp.tv, L.gp.tg, L.gp.tb, L.gp.traw, (const Ctl*)b.ctl, bat ? 1 : 0, commit ? 1 : 0);
      g_kid = 4; launch(gdn_rec<Dm>, dim3(G_HV, 16, bat ? R : 1), 128, st, L.gp.S, (const float*)b.qn, (const float*)L.gp.tkn, (const float*)L.gp.tv, (const float*)L.gp.tg, (const float*)L.gp.tb, b.o, (const Ctl*)b.ctl, R, commit ? 1 : 0, bat ? 1 : 0);
      }
      g_kid = 5; launch(gdn_post<Dm>, dim3(R, G_HV), 128, st, (const float*)b.o, (const float*)b.z, (const float*)L.ssmn, b.aB, b.asc);
      if (gemv_sk_raw(R, b.aB, b.asc, G_INNER, mkseg(L.ssm_out, b.x, Q_H, 1), 4, b.skbuf, st, 4)) {
        g_kid = 1; launch(sk_add_rms_dual<2, 4>, R, 1024, st, b.x, (const float*)b.skbuf, (const float*)L.pn, b.xB, b.xsc, b.hn, grp ? (int8_t*)nullptr : b.xT, grp ? (float2*)nullptr : b.xTsc, m.eps, R);
      } else {
        gemv(R, b.aB, b.asc, G_INNER, {mkseg(L.ssm_out, b.x, Q_H, 1)}, st);
        g_kid = 1; launch(rms_dual<2>, R, 1024, st, (const float*)b.x, (const float*)L.pn, b.xB, b.xsc, b.hn, grp ? (int8_t*)nullptr : b.xT, grp ? (float2*)nullptr : b.xTsc, m.eps);
      }
    } else {
      gemv(R, b.xB, b.xsc, Q_H, {mkseg(L.q, b.qg, 2 * Q_QD, 0), mkseg(L.k, b.kk, Q_KVD, 0), mkseg(L.v, b.vv, Q_KVD, 0)}, st);
      if (lc) {
      g_kid = 3; if (m.kvq8) launch(qkrope35_q8<Dm, LCtl>, dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, lc, m.ka(), m.base, m.eps, (const RopeAux*)nullptr); else launch(qkrope35<Dm, LCtl>, dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, L.Kc, L.Vc, lc, m.ka(), m.base, m.eps, (const RopeAux*)nullptr);
      g_kid = 4; if (m.kvq8) launch(attn35_split_q8<Dm, LCtl>, dim3(spl, Q_NKV, R), 256, st, (const float*)b.q, (const int8_t*)L.Kc, (const int8_t*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, lc, m.ka()); else launch(attn35_split<Dm, LCtl>, dim3(spl, Q_NKV, R), 256, st, (const float*)b.q, (const half*)L.Kc, (const half*)L.Vc, b.part, b.ml, lc, m.ka());
      g_kid = 5; launch(attn35_combine<Dm, LCtl>, dim3(Q_NH, R), 256, st, (const float*)b.part, (const float*)b.ml, (const float*)b.gate, b.aB, b.asc, lc);
      } else {
      g_kid = 3; if (m.kvq8) launch(qkrope35_q8<Dm>, dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, (const Ctl*)b.ctl, m.ka(), m.base, m.eps, (const RopeAux*)b.ra); else launch(qkrope35<Dm>, dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, L.Kc, L.Vc, (const Ctl*)b.ctl, m.ka(), m.base, m.eps, (const RopeAux*)b.ra);
      g_kid = 4; if (m.kvq8) launch(attn35_split_q8<Dm>, dim3(spl, Q_NKV, R), 256, st, (const float*)b.q, (const int8_t*)L.Kc, (const int8_t*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, b.part, b.ml, (const Ctl*)b.ctl, m.ka()); else launch(attn35_split<Dm>, dim3(spl, Q_NKV, R), 256, st, (const float*)b.q, (const half*)L.Kc, (const half*)L.Vc, b.part, b.ml, (const Ctl*)b.ctl, m.ka());
      g_kid = 5; launch(attn35_combine<Dm>, dim3(Q_NH, R), 256, st, (const float*)b.part, (const float*)b.ml, (const float*)b.gate, b.aB, b.asc, (const Ctl*)b.ctl);
      }
      if (gemv_sk_raw(R, b.aB, b.asc, Q_QD, mkseg(L.o, b.x, Q_H, 1), 4, b.skbuf, st, 4)) {
        g_kid = 1; launch(sk_add_rms_dual<2, 4>, R, 1024, st, b.x, (const float*)b.skbuf, (const float*)L.pn, b.xB, b.xsc, b.hn, grp ? (int8_t*)nullptr : b.xT, grp ? (float2*)nullptr : b.xTsc, m.eps, R);
      } else {
        gemv(R, b.aB, b.asc, Q_QD, {mkseg(L.o, b.x, Q_H, 1)}, st);
        g_kid = 1; launch(rms_dual<2>, R, 1024, st, (const float*)b.x, (const float*)L.pn, b.xB, b.xsc, b.hn, grp ? (int8_t*)nullptr : b.xT, grp ? (float2*)nullptr : b.xTsc, m.eps);
      }
    }
    // ---- MoE FFN
    g_kid = 2; launch(dense_f32_dual36<8>, dim3((X_NE + 1 + 1) / 2, (R + 7) / 8), 64, st, (const float*)L.router, X_NE, b.lg, (const float*)L.sgw, 1, b.sgate_raw, (const float*)b.hn, Q_H, R);
    const int routes = R * X_TOPK;
    if (grp) {                                          // rows grouped by expert: each expert's weights are read once for all rows that chose it
      g_kid = 2; launch(moe_route_group36, 1, 256, st, (const float*)b.lg, (const float*)b.sgate_raw, R, b.eid, b.wt, b.sgate, b.gu);
      if (g_moe_hook) g_moe_hook(l, R);
      gemv_moe_g(R, std::min(routes, X_NE), b.xB, b.xsc, Q_H, 3, {mkseg_moe(L.eg, X_FF, nullptr, b.g1, X_FF, Q_H, X_TOPK), mkseg_moe(L.eu, X_FF, nullptr, b.g2, X_FF, Q_H, X_TOPK)}, (const int*)b.gu, st);
      g_kid = 6; launch(moe_silu_quant_g, dim3(routes, X_FF / 128), 128, st, (const float*)b.g1, (const float*)b.g2, b.fT, b.fTsc);
      gemv_moe_g(R, std::min(routes, X_NE), b.fT, b.fTsc, X_FF, 0, {mkseg_moe(L.ed, Q_H, nullptr, b.yR, Q_H, X_FF, 1)}, (const int*)b.gu, st);
    } else {
    g_kid = 2; launch(moe_route_fast36, R, 32, st, (const float*)b.lg, (const float*)b.sgate_raw, b.eid, b.wt, b.sgate);
    if (g_moe_hook) g_moe_hook(l, R);
    gemv_moe(routes, b.xT, b.xTsc, Q_H, {mkseg_moe(L.eg, X_FF, b.eid, b.g1, X_FF, Q_H, X_TOPK), mkseg_moe(L.eu, X_FF, b.eid, b.g2, X_FF, Q_H, X_TOPK)}, st);
    g_kid = 6; launch(moe_silu_quant, dim3(routes, X_FF / 128), 128, st, (const float*)b.g1, (const float*)b.g2, b.fT, b.fTsc);
    gemv_moe(routes, b.fT, b.fTsc, X_FF, {mkseg_moe(L.ed, Q_H, b.eid, b.yR, Q_H, X_FF, 1)}, st);
    }
    gemv(R, b.xB, b.xsc, Q_H, {mkseg(L.sg, b.sg1, X_FF, 0), mkseg(L.su, b.sg2, X_FF, 0)}, st);
    g_kid = 6; launch(silu_quant, dim3(R, X_FF / 128), 128, st, (const float*)b.sg1, (const float*)b.sg2, b.fB, b.fsc, X_FF);
    gemv(R, b.fB, b.fsc, X_FF, {mkseg(L.sd, b.ys, Q_H, 0)}, st);
    g_kid = 6; launch(moe_combine, R, 256, st, b.x, (const float*)b.yR, (const float*)b.ys, (const float*)b.wt, (const float*)b.sgate);
    if (g_taps36) { static const int tl[8] = {1, 6, 11, 16, 22, 27, 32, 37}; for (int t = 0; t < 8; t++) if (l == tl[t]) { g_kid = 9; launch(copy_tap<Dm>, R, 1024, st, (const float*)b.x, b.taps, t); } }
  }
  if (commit && !bat) { g_kid = 9; launch(gdn_fold_conv<Dm>, dim3(G_CH / 256, m.ngdn), 256, st, (const GdnPtrs*)m.gptrs, (const Ctl*)b.ctl, 1); }
  if (skip_head) return;
  g_kid = 1; launch(rmsnorm_quant<2>, R, 1024, st, (const float*)b.x, (const float*)m.onorm, b.xB, b.xsc, m.eps);
  gemv(R, b.xB, b.xsc, Q_H, {mkseg(m.head, b.logits, m.V, 0)}, st);
  if (b.sp && lc) { g_kid = 8; launch(sample_rows<LCtl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, (LCtl*)lc, b.out, b.hist, 0, 0); return; }
  if (b.sp) { g_kid = 8; launch(sample_rows<Ctl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.ctl, b.out, b.hist, mode, 0); return; }
  g_kid = 7; launch(argmax1, dim3(R, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB);
  g_kid = 8; launch(argmax2, R, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, mode);
}
static void enqueue36(const M36& m, const B36& b, int R, int mode, bool commit, cudaStream_t st, bool skip_head = false, bool bat = false, const LCtl* lc = nullptr, int nlanes = 0) {
  enqueue36_spl(m, b, R, mode, commit, st, skip_head, bat, lc, nlanes, Q_SPL);
}

struct E36 {
  RopeAux hra{0, 0, nullptr}; int* ovr_dev = nullptr; int cur_delta = 0; bool force_big = false;   // image input: rope delta of the current sequence, per-row (t,h,w) overrides, image prompts always take the big prefill
  void set_ra(int delta, bool use_ovr) { hra.delta = delta; hra.use_ovr = use_ovr; hra.ovr = ovr_dev; CK(cudaMemcpyAsync(b.ra, &hra, sizeof(RopeAux), cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st)); cur_delta = delta; }
  M36 m; B36 b; cudaStream_t st; Ctl* ctl_ring[64]; int ci = 0; Ctl* ch; int seq = 0; int prefill_start = 0;   // serve mode: positions [0, prefill_start) are already in the cache (restored prefix)
  std::map<std::pair<int, int>, cudaGraphExec_t> graphs;
  cudaStream_t st_fold = nullptr; cudaEvent_t ev_fold = nullptr; bool fold_pending = false;
  void init(const M36& mm) {
    m = mm;
    int plo = 0, phi = 0; CK(cudaDeviceGetStreamPriorityRange(&plo, &phi));
    CK(cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, phi));
    CK(cudaStreamCreateWithPriority(&st_fold, cudaStreamNonBlocking, plo));
    CK(cudaEventCreateWithFlags(&ev_fold, cudaEventDisableTiming));
    if (m.npages) { pool.init(m.npages, m.nseq, m.maxp); m.pt = pool.d_pt; }
    CK(cudaMalloc(&b.ra, sizeof(RopeAux))); CK(cudaMalloc(&ovr_dev, 3 * 4096 * sizeof(int))); set_ra(0, 0);
    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    F(&b.x, (size_t)MAXR * Q_H); F(&b.skbuf, (size_t)4 * MAXR * Q_H); (void)get_sk_buf();
    F(&b.qkv, (size_t)MAXR * G_CH); F(&b.z, (size_t)MAXR * G_INNER); F(&b.braw, MAXR * G_HV); F(&b.araw, MAXR * G_HV);
    F(&b.qn, (size_t)MAXR * G_HK * G_D); F(&b.o, (size_t)MAXR * G_HV * G_D); F(&b.qg, (size_t)MAXR * 2 * Q_QD); F(&b.kk, (size_t)MAXR * Q_KVD); F(&b.vv, (size_t)MAXR * Q_KVD);
    F(&b.q, (size_t)MAXR * Q_QD); F(&b.gate, (size_t)MAXR * Q_QD); F(&b.part, (size_t)MAXR * Q_NH * Q_SPL * Q_HD); F(&b.ml, (size_t)MAXR * Q_NH * Q_SPL * 2);
    F(&b.hn, (size_t)MAXR * Q_H); F(&b.lg, (size_t)MAXR * X_NE); F(&b.wt, (size_t)MAXR * X_TOPK); F(&b.sgate, MAXR); F(&b.sgate_raw, MAXR);
    F(&b.yR, (size_t)MAXR * X_TOPK * Q_H); F(&b.ys, (size_t)MAXR * Q_H); F(&b.g1, (size_t)MAXR * X_TOPK * X_FF); F(&b.g2, (size_t)MAXR * X_TOPK * X_FF);
    F(&b.sg1, (size_t)MAXR * X_FF); F(&b.sg2, (size_t)MAXR * X_FF); F(&b.logits, (size_t)MAXR * m.V); F(&b.taps, (size_t)MAXR * TAPW);
    CK(cudaMalloc(&b.eid, (size_t)MAXR * X_TOPK * 4)); CK(cudaMemset(b.eid, 0, (size_t)MAXR * X_TOPK * 4));
    CK(cudaMalloc(&b.gu, 4096 * 4)); CK(cudaMemset(b.gu, 0, 4096 * 4));
    const size_t KB = 4096 * 17 / 4;   // >= K/32*256 bytes per tile row set for K up to 4096 (xB/aB/fB hold MAXR rows)
    CK(cudaMalloc(&b.xB, MAXR * KB)); CK(cudaMalloc(&b.aB, MAXR * KB)); CK(cudaMalloc(&b.fB, MAXR * KB));
    const size_t SB = (MAXR / 8) * (KB / 32) * 8 * sizeof(float2);
    CK(cudaMalloc(&b.xsc, SB)); CK(cudaMalloc(&b.asc, SB)); CK(cudaMalloc(&b.fsc, SB));
    CK(cudaMemset(b.xB, 0, MAXR * KB)); CK(cudaMemset(b.aB, 0, MAXR * KB)); CK(cudaMemset(b.fB, 0, MAXR * KB));
    CK(cudaMemset(b.xsc, 0, SB)); CK(cudaMemset(b.asc, 0, SB)); CK(cudaMemset(b.fsc, 0, SB));
    const size_t XT = (size_t)MAXR * (Q_H / 32) * 256, XTS = (size_t)MAXR * (Q_H / 32) * 8 * sizeof(float2);        // one tile per row, K = 2048
    const size_t FT = (size_t)MAXR * X_TOPK * (X_FF / 32) * 256, FTS = (size_t)MAXR * X_TOPK * (X_FF / 32) * 8 * sizeof(float2);   // one tile per route, K = 512
    CK(cudaMalloc(&b.xT, XT)); CK(cudaMalloc(&b.xTsc, XTS)); CK(cudaMalloc(&b.fT, FT)); CK(cudaMalloc(&b.fTsc, FTS));
    CK(cudaMemset(b.xT, 0, XT)); CK(cudaMemset(b.xTsc, 0, XTS)); CK(cudaMemset(b.fT, 0, FT)); CK(cudaMemset(b.fTsc, 0, FTS));
    CK(cudaMalloc(&b.pb, MAXR * NB * sizeof(Best))); CK(cudaMalloc(&b.out, MAXR * 4)); CK(cudaMalloc(&b.hist, (size_t)4 << 20)); CK(cudaMalloc(&b.ctl, sizeof(Ctl))); CK(cudaMemset(b.ctl, 0, sizeof(Ctl)));
    b.sp = nullptr;
    for (int i = 0; i < 64; i++) CK(cudaMallocHost(&ctl_ring[i], sizeof(Ctl)));
    ch = ctl_ring[0]; CK(cudaDeviceSynchronize());
  }
  void enable_sampling(float temp, int top_k, float top_p, unsigned long long seed) {
    SParams h; h.temp = temp; h.top_p = top_p; h.top_k = top_k; h.pad = 0; h.seed = seed;
    SParams* d; CK(cudaMalloc(&d, sizeof(SParams))); CK(cudaMemcpy(d, &h, sizeof(SParams), cudaMemcpyHostToDevice)); b.sp = d;
  }
  cudaGraphExec_t graph(int R, int mode, int spl = Q_SPL) {       // mode: 0 normal, 1 plain decode (token fed back), 16 skip head
    auto key = std::make_pair(R, mode | (spl << 8)); auto it = graphs.find(key); if (it != graphs.end()) return it->second;
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    enqueue36_spl(m, b, R, mode & 7, !(mode & 8), st, (mode & 16) != 0, (mode & 32) != 0, nullptr, 0, spl);
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr));
    graphs[key] = ex; return ex;
  }
  void wait_fold() { if (fold_pending) { CK(cudaStreamWaitEvent(st, ev_fold, 0)); fold_pending = false; } }
  void fold_async(int n) {
    launch(gdn_fold_state_n<Dm>, dim3(G_HV, 16, m.ngdn), 128, st_fold, (const GdnPtrs*)m.gptrs, n, seq);
    launch(gdn_fold_conv_n<Dm>, dim3(G_CH / 256, m.ngdn), 256, st_fold, (const GdnPtrs*)m.gptrs, n, seq);
    CK(cudaEventRecord(ev_fold, st_fold));
    fold_pending = true;
  }
  Ctl* next() { ch = ctl_ring[ci++ & 63]; memset(ch, 0, sizeof(Ctl)); return ch; }
  void ctl_consecutive(int pos0, const int* toks, int n) {
    next(); ch->batched = 0; ch->pos0 = pos0; ch->seq0 = seq; ch->nrows = n; for (int i = 0; i < n; i++) ch->tok[i] = toks[i];
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void ctl_plain(int tok, int pos) {
    next(); ch->batched = 1; ch->nrows = 1; ch->tok[0] = tok; ch->pos[0] = pos;
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  // B independent sequences decoded together: row r = sequence slot r (token toks[r] at position pos[r]); device-side feedback (graph mode 1|32)
  void ctl_batched(const int* toks, const int* pos, int n) {
    next(); ch->batched = 1; ch->nrows = n; for (int i = 0; i < n; i++) { ch->tok[i] = toks[i]; ch->pos[i] = pos[i]; }
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void run_rows(int pos0, const int* toks, int n, int* out, int mode = 0) {
    wait_fold();
    const int R = bucket(n); ctl_consecutive(pos0, toks, n);
    CK(cudaGraphLaunch(graph(R, mode, nspl_for(pos0 + R)), st));
    CK(cudaMemcpyAsync(out, b.out, R * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
  }
  std::function<int(const std::vector<int>&, std::function<void(int, int)>)> big_prefill;   // large-batch path (set when enabled)
  void ctl_rows(int pos0, int n) { next(); ch->batched = 0; ch->pos0 = pos0; ch->seq0 = seq; ch->nrows = n; CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st)); }
  PagePool pool; int kv_extra = 64;      // paged KV: pool of this engine's target cache; kv_extra = positions reserved past the prompt
  void kv_begin(int slot, int ntok) { if (m.pt) { pool.release(st, slot); pool.ensure(st, slot, ntok); } }
  int prefill(const std::vector<int>& prompt, std::function<void(int, int)> on_chunk = nullptr) {
    if (m.pt) { if (prefill_start == 0) pool.release(st, seq); pool.ensure(st, seq, (int)prompt.size() + kv_extra); }
    if (big_prefill && (force_big || (int)prompt.size() - prefill_start >= 128)) return big_prefill(prompt, on_chunk);
    return prefill_small(prompt, on_chunk, prefill_start);
  }
  int prefill_small(const std::vector<int>& prompt, std::function<void(int, int)> on_chunk, int start) {
    int pos = start, last = -1; const int n = (int)prompt.size();
    while (pos < n) { const int c = std::min(PREFILL_CHUNK, n - pos); int out[MAXR]; const bool lastc = pos + c >= n; run_rows(pos, &prompt[pos], c, out, lastc ? 0 : 16); if (on_chunk) on_chunk(pos, c); if (lastc) last = out[c - 1]; if (lastc && getenv("GGUFLASH_DBG_TAPS") && start == 0) dbg_taps_small = c; pos += c; }
    return last;
  }
  int dbg_taps_small = 0;
  // after a verify pass (graph mode 8, GDN state untouched): fold the first n tape rows into the committed state and conv history
  void fold(int n) {
    CK(cudaMemcpyAsync(&b.ctl->fold_n, &n, 4, cudaMemcpyHostToDevice, st));
    static cudaGraphExec_t fg = nullptr;
    if (!fg) { cudaGraph_t gr; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      launch(gdn_fold_state<Dm>, dim3(G_HV, 16, m.ngdn), 128, st, (const GdnPtrs*)m.gptrs, (const Ctl*)b.ctl);
      launch(gdn_fold_conv<Dm>, dim3(G_CH / 256, m.ngdn), 256, st, (const GdnPtrs*)m.gptrs, (const Ctl*)b.ctl, 0);
      CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&fg, gr, 0)); CK(cudaGraphDestroy(gr)); }
    CK(cudaGraphLaunch(fg, st));
  }
  void reset_state() {
    if (fold_pending) { CK(cudaStreamSynchronize(st_fold)); fold_pending = false; }
    set_ra(0, 0);
    for (auto& L : m.L) if (L.lin) { CK(cudaMemset(L.gp.S + (size_t)seq * G_HV * 128 * 128, 0, (size_t)G_HV * 128 * 128 * 4)); CK(cudaMemset(L.gp.convh + (size_t)seq * G_CH * 3, 0, (size_t)G_CH * 3 * 4)); }
    CK(cudaDeviceSynchronize());
  }
};

