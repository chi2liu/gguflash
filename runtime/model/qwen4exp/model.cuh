#pragma once
// Model loader, per-row/grouped MoE MMA kernels, decode/verify/lanes forward pass, and E40 engine for Qwen4-35B-A3B (qwen4exp)

struct XExp { Mat m; long es[4] = {0, 0, 0, 0}; };

struct L40 {
  bool lin = true;
  // 4-stream DSV4 Hyper-Connections (attention & FFN sublayers)
  float *hca_norm = nullptr, *hcf_norm = nullptr;
  Mat hca_di, hca_up, hcf_di, hcf_up;
  // Linear GDN layer (l % 4 != 3)
  Mat qkv, gate, ssm_out;
  float *beta = nullptr, *alpha = nullptr, *convw = nullptr, *dtb = nullptr, *ssma = nullptr, *ssmn = nullptr;
  GdnPtrs gp{};
  // QSA Full Attention layer (l % 4 == 3)
  Mat q, k, v, o;
  float *qn = nullptr, *kn = nullptr;
  half *Kc = nullptr, *Vc = nullptr;
  float *Ksc = nullptr, *Vsc = nullptr;
  __nv_bfloat16 *ix_wq = nullptr, *ix_wk = nullptr;
  float *ix_qn = nullptr, *ix_kn = nullptr;
  __nv_bfloat16 *ix_kraw = nullptr, *ix_kpool = nullptr;
  int3 *ix_pos = nullptr;
  // 256-expert MoE + 1 sigmoid-gated shared expert
  float *router = nullptr, *sgw = nullptr;
  XExp eg{}, eu{}, ed{};
  Mat sg, su, sd;
};

struct M40 {
  void* emb = nullptr; int emb_type = 13;
  float* ohc_norm = nullptr;
  Mat ohc_down, ohc_up, head;
  // Layer-1 Per-Layer Embedding (PLE)
  void* ple_tab = nullptr; bool ple_mapped = false; int ple_type = 20; float ple_scale = 1.0f;
  __nv_bfloat16 *ple_key = nullptr, *ple_val = nullptr;
  float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_convw = nullptr;
  float *ple_convh = nullptr;
  int *ple_toks = nullptr;
  // Layers & KV / GDN addressing
  std::vector<L40> L;
  GdnPtrs* gptrs = nullptr;
  int ngdn = 0;
  int V = 248320, maxctx = 4096, max_pools = 1024, nseq = 1, maxp = 0, npages = 0;
  int* pt = nullptr;
  bool kvq8 = false;
  float eps = 1e-6f, base = 1e7f;
  KvAddr ka() const { return {pt, maxp, maxctx}; }
};

struct B40 {
  float *hc, *hc_norm, *hc_di, *hc_gate, *hpost, *sub_out, *x;
  int8_t *hcB, *loB, *xB, *aB, *fB, *xT, *fT;
  float2 *hcsc, *losc, *xsc, *asc, *fsc, *xTsc, *fTsc;
  float *ple_raw, *ple_q, *ple_v, *ple_traw;
  float *qkv, *z, *braw, *araw, *qn, *o, *qg, *kk, *vv, *q, *gate, *part, *ml;
  float *ix_qraw, *ix_kraw_tmp, *ix_q, *qsa_scores;
  int *qsa_idx, *qsa_cnt;
  float *hn, *lg, *wt, *sgate, *sgate_raw, *yR, *ys, *g1, *g2, *sg1, *sg2, *logits, *taps;
  int *eid, *gu;
  Best* pb;
  int *out, *hist;
  Ctl* ctl;
  SParams* sp;
  RopeAux* ra;
};

__global__ void copy_tap40(const float* x, float* taps, int t) {
  pdl_trigger(); pdl_wait();
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < Q_H; i += blockDim.x)
    taps[(size_t)r * TAPW + (size_t)t * Q_H + i] = x[(size_t)r * Q_H + i];
}

static size_t gguf_row_bytes(int type, int K) {
  switch (type) {
    case 0:  return (size_t)K * 4;
    case 1:  case 30: return (size_t)K * 2;
    case 8:  return (size_t)(K / 32) * 34;
    case 12: return (size_t)(K / 256) * 144;
    case 13: return (size_t)(K / 256) * 176;
    case 14: return (size_t)(K / 256) * 210;
    case 20: return (size_t)(K / 32) * 18;
    case 23: return (size_t)(K / 256) * 136;
    default: fprintf(stderr, "unsupported GGUF row type %d\n", type); exit(1);
  }
}

static __nv_bfloat16* upload_bf16(const Gguf& g, const std::string& name) {
  const Tensor& t = g.tensors.at(name);
  const size_t n = (size_t)t.dims[0] * t.dims[1];
  const uint8_t* raw = g.tdata(t);
  if (t.type == 30) return (__nv_bfloat16*)dev_upload(raw, n * 2);
  std::vector<__nv_bfloat16> tmp(n);
  if (t.type == 1) {
    const uint16_t* p = (const uint16_t*)raw;
    for (size_t i = 0; i < n; i++) tmp[i] = __float2bfloat16(gguf_fp16_to_f32(p[i]));
  } else if (t.type == 0) {
    const float* p = (const float*)raw;
    for (size_t i = 0; i < n; i++) tmp[i] = __float2bfloat16(p[i]);
  } else {
    fprintf(stderr, "upload_bf16: unexpected type %d for %s\n", t.type, name.c_str()); exit(1);
  }
  return (__nv_bfloat16*)dev_upload(tmp.data(), n * 2);
}

static XExp repack_exps(const Gguf& g, const std::string& name) {
  const Tensor& t = g.tensors.at(name);
  const int K = (int)t.dims[0], Ne = (int)t.dims[1], E = (int)t.dims[2];
  if (t.type != 8 && t.type != 12 && t.type != 13 && t.type != 14 && t.type != 23) {
    fprintf(stderr, "unsupported expert tensor %s type %d\n", name.c_str(), t.type); exit(1);
  }
  const size_t before = g_upsz.size();
  XExp x{}; x.m = repack_native(t.type, g.tdata(t), Ne * E, K, name.c_str());
  const size_t nt_total = (size_t)Ne * E / 16;
  for (int i = 0; i < 4; i++) if (x.m.p[i]) {
    const size_t sz = g_upsz.at(before + i);
    if (sz % nt_total) { fprintf(stderr, "tile stride not integral for %s ptr %d\n", name.c_str(), i); exit(1); }
    x.es[i] = (long)(sz / nt_total * (size_t)(Ne / 16));
  }
  return x;
}

static M40 load40(const Gguf& g, int maxctx, int nseq = 1, bool paged = false, size_t pool_mb = 0, bool kvq8 = false) {
  M40 m; m.maxctx = maxctx; m.max_pools = (maxctx + QSA_BLOCK - 1) / QSA_BLOCK; m.nseq = nseq; m.kvq8 = kvq8;
  const int nattn = 10;
  if (paged) {
    m.maxp = (maxctx + KV_PAGE - 1) / KV_PAGE + 2;
    m.npages = kv_pool_pages(pool_mb, (size_t)nattn * 2 * Q_NKV * KV_PAGE * (kvq8 ? Q_HD + 4 : Q_HD * 2), nseq, m.maxp);
  }
  m.eps  = g.nval.count("qwen4exp.attention.layer_norm_rms_epsilon") ? (float)g.nval.at("qwen4exp.attention.layer_norm_rms_epsilon") : 1e-6f;
  m.base = g.nval.count("qwen4exp.rope.freq_base") ? (float)g.nval.at("qwen4exp.rope.freq_base") : 1e7f;

  // Upload PLE constant metadata
  auto get_u64v = [&](const char* key, const std::vector<uint64_t>& fb) {
    if (g.uaval.count(key)) return g.uaval.at(key);
    if (g.aval.count(key)) { std::vector<uint64_t> v; for (int x : g.aval.at(key)) v.push_back((uint64_t)(uint32_t)x); return v; }
    return fb;
  };
  const auto mult = get_u64v("qwen4exp.ple.layer_multipliers", {23703573157769ULL, 20109073645365ULL, 8052911324071ULL});
  const auto hoff = get_u64v("qwen4exp.ple.head_offsets", {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747});
  const auto hvoc = get_u64v("qwen4exp.ple.head_vocab_sizes", {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339});
  const int ple_meta_h[2] = {
    g.nval.count("qwen4exp.ple.eos_token_id") ? (int)g.nval.at("qwen4exp.ple.eos_token_id") : 248044,
    g.nval.count("qwen4exp.ple.image_token_id") ? (int)g.nval.at("qwen4exp.ple.image_token_id") : 248056
  };
  CK(cudaMemcpyToSymbol(c_ple_mult, mult.data(), 3 * sizeof(uint64_t)));
  CK(cudaMemcpyToSymbol(c_ple_hoff, hoff.data(), 16 * sizeof(uint64_t)));
  CK(cudaMemcpyToSymbol(c_ple_hvoc, hvoc.data(), 16 * sizeof(uint64_t)));
  CK(cudaMemcpyToSymbol(c_ple_meta, ple_meta_h, sizeof(ple_meta_h)));

  // Global embedding & output HC head
  const Tensor& te = g.tensors.at("token_embd.weight");
  m.V = (int)te.dims[1]; m.emb_type = te.type;
  m.emb = dev_upload(g.tdata(te), (size_t)m.V * gguf_row_bytes(te.type, Q_H));
  m.ohc_norm = load_f32(g, "output_hc_norm.weight");
  m.ohc_down = repack(g, "output_hc_down.weight");
  m.ohc_up   = repack(g, "output_hc_up.weight");
  m.head     = g.tensors.count("output.weight") ? repack(g, "output.weight") : repack(g, "token_embd.weight");

  // Layer-1 PLE table (11.52 GB IQ4_NL -> H100 HBM3; auto-fallback to zero-copy mapped host memory if free VRAM < 16 GiB)
  const Tensor& pt = g.tensors.at("per_layer_token_embd.weight");
  m.ple_type = pt.type;
  const size_t ple_bytes = (size_t)pt.dims[1] * gguf_row_bytes(pt.type, (int)pt.dims[0]);
  m.ple_scale = g.tensors.count("per_layer_token_embd.scale") ? *(const float*)g.tdata(g.tensors.at("per_layer_token_embd.scale")) : 1.0f;
  size_t freeb = 0, totalb = 0; CK(cudaMemGetInfo(&freeb, &totalb));
  const char* pm = getenv("GGUFLASH_PLE_MAPPED");
  if ((pm && atoi(pm) != 0) || (!pm && freeb < (48ull << 30))) {
    void* hptr = nullptr;
    CK(cudaHostAlloc(&hptr, ple_bytes, cudaHostAllocMapped));
    const uint8_t* src = g.tdata(pt);
    #pragma omp parallel for schedule(static)
    for (size_t off = 0; off < ple_bytes; off += (1ull << 24)) {
      const size_t chunk = (off + (1ull << 24) <= ple_bytes) ? (1ull << 24) : (ple_bytes - off);
      memcpy((uint8_t*)hptr + off, src + off, chunk);
    }
    CK(cudaHostGetDevicePointer(&m.ple_tab, hptr, 0));
    m.ple_mapped = true;
    fprintf(stderr, "PLE table mapped from host memory (%.2f GiB, type %d)\n", ple_bytes / 1073741824.0, m.ple_type);
  } else {
    m.ple_tab = dev_upload(g.tdata(pt), ple_bytes);
  }
  m.ple_key   = upload_bf16(g, "blk.1.ple_key.weight");
  m.ple_val   = upload_bf16(g, "blk.1.ple_value.weight");
  m.ple_nk    = load_f32(g, "blk.1.ple_norm_key.weight");
  m.ple_nq    = load_f32(g, "blk.1.ple_norm_query.weight");
  m.ple_nc    = load_f32(g, "blk.1.ple_norm_conv.weight");
  m.ple_convw = load_f32(g, "blk.1.ple_conv1d.weight");
  CK(cudaMalloc(&m.ple_convh, (size_t)nseq * HC_W * PLE_HIST * 4));
  CK(cudaMemset(m.ple_convh, 0, (size_t)nseq * HC_W * PLE_HIST * 4));
  CK(cudaMalloc(&m.ple_toks, (size_t)nseq * maxctx * 4));
  CK(cudaMemset(m.ple_toks, 0xff, (size_t)nseq * maxctx * 4));

  // 40 backbone layers (skip blk.40 MTP layer)
  m.L.resize(Q_L);
  std::vector<GdnPtrs> gp;
  for (int l = 0; l < Q_L; l++) {
    char p[96]; auto nm = [&](const char* s) { snprintf(p, sizeof(p), "blk.%d.%s", l, s); return std::string(p); };
    L40& L = m.L[l];
    L.lin = (l % 4) != 3;
    L.hca_norm = load_f32(g, nm("hc_attn_norm.weight"));
    L.hca_di   = repack_rows(g, nm("hc_attn_down_inject.weight"), 0, HC_DI, HC_DI_PAD);
    L.hca_up   = repack(g, nm("hc_attn_up.weight"));
    L.hcf_norm = load_f32(g, nm("hc_ffn_norm.weight"));
    L.hcf_di   = repack_rows(g, nm("hc_ffn_down_inject.weight"), 0, HC_DI, HC_DI_PAD);
    L.hcf_up   = repack(g, nm("hc_ffn_up.weight"));

    if (L.lin) {
      if (g.tensors.count(nm("attn_qkv_gate.weight"))) {
        L.qkv  = repack_rows(g, nm("attn_qkv_gate.weight"), 0, G_CH);
        L.gate = repack_rows(g, nm("attn_qkv_gate.weight"), G_CH, G_INNER);
      } else {
        L.qkv  = repack(g, nm("attn_qkv.weight"));
        L.gate = repack(g, nm("attn_gate.weight"));
      }
      if (g.tensors.count(nm("ssm_beta_alpha.weight"))) {
        L.beta  = deq_rows_f32(g, nm("ssm_beta_alpha.weight"), 0, G_HV);
        L.alpha = deq_rows_f32(g, nm("ssm_beta_alpha.weight"), G_HV, G_HV);
      } else {
        L.beta  = load_f32(g, nm("ssm_beta.weight"));
        L.alpha = load_f32(g, nm("ssm_alpha.weight"));
      }
      L.convw   = load_f32(g, nm("ssm_conv1d.weight"));
      L.dtb     = load_f32(g, nm("ssm_dt.bias"));
      L.ssma    = load_f32(g, nm("ssm_a"));
      L.ssmn    = load_f32(g, nm("ssm_norm.weight"));
      L.ssm_out = repack(g, nm("ssm_out.weight"));
      CK(cudaMalloc(&L.gp.S, (size_t)nseq * G_HV * 128 * 128 * 4)); CK(cudaMemset(L.gp.S, 0, (size_t)nseq * G_HV * 128 * 128 * 4));
      CK(cudaMalloc(&L.gp.convh, (size_t)nseq * G_CH * 3 * 4));     CK(cudaMemset(L.gp.convh, 0, (size_t)nseq * G_CH * 3 * 4));
      CK(cudaMalloc(&L.gp.tkn, (size_t)MAXR * G_HK * G_D * 4));
      CK(cudaMalloc(&L.gp.tv,  (size_t)MAXR * G_HV * G_D * 4));
      CK(cudaMalloc(&L.gp.tg,  (size_t)MAXR * G_HV * 4));
      CK(cudaMalloc(&L.gp.tb,  (size_t)MAXR * G_HV * 4));
      CK(cudaMalloc(&L.gp.traw,(size_t)MAXR * G_CH * 4));
      gp.push_back(L.gp);
    } else {
      L.q  = repack(g, nm("attn_q.weight"));
      L.k  = repack(g, nm("attn_k.weight"));
      L.v  = repack(g, nm("attn_v.weight"));
      L.o  = repack(g, nm("attn_output.weight"));
      L.qn = load_f32(g, nm("attn_q_norm.weight"));
      L.kn = load_f32(g, nm("attn_k_norm.weight"));
      const size_t rows = paged ? (size_t)m.npages * Q_NKV * KV_PAGE : (size_t)nseq * Q_NKV * maxctx;
      const size_t kv_sz = rows * Q_HD * (kvq8 ? 1 : sizeof(half));
      CK(cudaMalloc(&L.Kc, kv_sz)); CK(cudaMalloc(&L.Vc, kv_sz));
      CK(cudaMemset(L.Kc, 0, kv_sz)); CK(cudaMemset(L.Vc, 0, kv_sz));
      if (kvq8) {
        CK(cudaMalloc(&L.Ksc, rows * 4)); CK(cudaMalloc(&L.Vsc, rows * 4));
        CK(cudaMemset(L.Ksc, 0, rows * 4)); CK(cudaMemset(L.Vsc, 0, rows * 4));
      }
      L.ix_wq = upload_bf16(g, nm("indexer.q_proj.weight"));
      L.ix_wk = upload_bf16(g, nm("indexer.k_proj.weight"));
      L.ix_qn = load_f32(g, nm("indexer.q_norm.weight"));
      L.ix_kn = load_f32(g, nm("indexer.k_norm.weight"));
      CK(cudaMalloc(&L.ix_kraw,  (size_t)nseq * maxctx * IX_HD * sizeof(__nv_bfloat16)));
      CK(cudaMemset(L.ix_kraw,  0, (size_t)nseq * maxctx * IX_HD * sizeof(__nv_bfloat16)));
      CK(cudaMalloc(&L.ix_kpool, (size_t)nseq * m.max_pools * IX_HD * sizeof(__nv_bfloat16)));
      CK(cudaMemset(L.ix_kpool, 0, (size_t)nseq * m.max_pools * IX_HD * sizeof(__nv_bfloat16)));
      CK(cudaMalloc(&L.ix_pos,   (size_t)nseq * maxctx * sizeof(int3)));
      CK(cudaMemset(L.ix_pos,   0, (size_t)nseq * maxctx * sizeof(int3)));
    }
    L.router = load_f32(g, nm("ffn_gate_inp.weight"));
    L.sgw    = load_f32(g, nm("ffn_gate_inp_shexp.weight"));
    L.eg     = repack_exps(g, nm("ffn_gate_exps.weight"));
    L.eu     = repack_exps(g, nm("ffn_up_exps.weight"));
    L.ed     = repack_exps(g, nm("ffn_down_exps.weight"));
    L.sg     = repack(g, nm("ffn_gate_shexp.weight"));
    L.su     = repack(g, nm("ffn_up_shexp.weight"));
    L.sd     = repack(g, nm("ffn_down_shexp.weight"));
    if ((l & 7) == 7) fprintf(stderr, "  loaded layer %d/%d\n", l + 1, Q_L);
  }
  m.ngdn = (int)gp.size();
  m.gptrs = (GdnPtrs*)dev_upload(gp.data(), gp.size() * sizeof(GdnPtrs));
  return m;
}

// ================================================================== Per-route & Expert-Grouped MoE MMA Kernels (Q4_K, Q5_K, Q8_0, IQ4_XS, Q6_K)
template <int NT, int NW>
__global__ void __launch_bounds__(NW * 32) gemv_mma_x(MArgsX a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  pdl_trigger(); pdl_wait();
  const int bid = blockIdx.x, rt = blockIdx.y;
  int si = 0; if (a.nseg > 1 && bid >= a.seg[1].block0) si = 1;
  MSegX s = a.seg[si];
  const int e = s.eidx[rt];
  s.p0 = (const char*)s.p0 + (size_t)e * s.es[0]; s.p1 = (const char*)s.p1 + (size_t)e * s.es[1];
  s.p2 = (const char*)s.p2 + (size_t)e * s.es[2]; s.p3 = (const char*)s.p3 + (size_t)e * s.es[3];
  s.out += (size_t)rt * s.ooff;
  const int8_t* xBp = a.xB + (size_t)(rt / s.xdiv) * s.xoff;
  const float2* xscp = a.xsc + (size_t)(rt / s.xdiv) * s.soff;
  const int tile = bid - s.block0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int K = a.K, nsb = K >> 8, ngroups = K >> 5;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int ee = 0; ee < 4; ee++) acc[n][ee] = 0.f;
  if (s.fmt == F_Q4K || s.fmt == F_Q5K) {
    const bool q5 = s.fmt == F_Q5K;
    const uint4* qs = (const uint4*)s.p0; const uint4* meta = (const uint4*)s.p1; const uint32_t* dd = (const uint32_t*)s.p2; const uint32_t* qhp = (const uint32_t*)s.p3;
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
      const uint4 dA = __ldg(dp + base * 16 + g), dB = __ldg(dp + base * 16 + g + 8);
      uint4 Wp = __ldg(wq + (base * 8) * 32 + lane);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint4 W = j == 0 ? Wp : __ldg(wq + (base * 8 + j) * 32 + lane);
        const float Af = __half2float(*((const half*)&dA + j)), Ag = __half2float(*((const half*)&dB + j));
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = *((const uint2*)xBp + ((size_t)n * ngroups + group) * 32 + lane);
          const float4 xv = *((const float4*)xscp + ((size_t)n * ngroups + group) * 4 + t4);
          int c[4];
          mma_k32_s8(c, W.x, W.z, W.y, W.w, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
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
          acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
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
            acc[n][0] += xv.x * Rg * (float)c[0]; acc[n][1] += xv.z * Rg * (float)c[1];
            acc[n][2] += xv.x * Rg8 * (float)c[2]; acc[n][3] += xv.z * Rg8 * (float)c[3];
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
      for (int ee = 0; ee < 4; ee++) red[warp][n * 4 + ee][lane] = acc[pass * NTS + n][ee];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NTS * 4 * 32; idx += NW * 32) {
      const int ee = idx >> 5, l = idx & 31;
      float v = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++) v += red[w2][ee][l];
      const int n = pass * NTS + (ee >> 2), ei = ee & 3, lg = l >> 2, lt = l & 3;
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

__global__ void __launch_bounds__(256) moe_group(const int* eid, int n, int* gu) {
  pdl_trigger(); pdl_wait();
  __shared__ int s_e[256], s_rank[256], s_unit[X_NE], s_cnt[256], s_nu;
  const int j = threadIdx.x;
  if (j < n) { const int e = eid[j]; s_e[j] = e; int r = 0; for (int i = 0; i < j; i++) r += (eid[i] == e); s_rank[j] = r; }
  s_cnt[j] = 0;
  __syncthreads();
  if (j == 0) { int u = 0; for (int i = 0; i < n; i++) if (s_rank[i] == 0) { s_unit[s_e[i]] = u; gu[16 + u] = s_e[i]; u++; } s_nu = u; gu[0] = u; }
  __syncthreads();
  if (j < n) { const int u = s_unit[s_e[j]]; gu[528 + 16 * u + s_rank[j]] = j; atomicAdd(&s_cnt[u], 1); }
  __syncthreads();
  if (j < s_nu) gu[272 + j] = s_cnt[j];
}

__global__ void moe_silu_quant_g(const float* gate, const float* up, int8_t* fT, float2* fTsc) {
  pdl_trigger(); pdl_wait();
  const int j = blockIdx.x, gi = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const size_t o = (size_t)j * X_FF + gi * 32 + lane; const float g = gate[o], u = up[o];
  quant_store(g / (1.f + __expf(-g)) * u, j, gi, X_FF / 32, fT, fTsc, lane);
}

struct MArgsG { const int8_t* xB; const float2* xsc; int K, rshift, nseg; MSegX seg[2]; const int* gu; };

template <int NT, int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) gemv_mma_g(MArgsG a) {
  constexpr int NTS = NT < 4 ? NT : 4;
  __shared__ float red[NW][NTS * 4][32];
  pdl_wait();
  const int u = blockIdx.y;
  if (u >= a.gu[0]) { pdl_trigger(); return; }
  const int bid = blockIdx.x;
  int si = 0; if (a.nseg > 1 && bid >= a.seg[1].block0) si = 1;
  const MSegX& sx = a.seg[si];
  const int e = a.gu[16 + u], cnt = a.gu[272 + u]; const int* lst = a.gu + 528 + 16 * u;
  const char* p0 = (const char*)sx.p0 + (size_t)e * sx.es[0]; const char* p1 = (const char*)sx.p1 + (size_t)e * sx.es[1];
  const char* p2 = (const char*)sx.p2 + (size_t)e * sx.es[2]; const char* p3 = (const char*)sx.p3 + (size_t)e * sx.es[3];
  const int tile = bid - sx.block0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int K = a.K, nsb = K >> 8, ngroups = K >> 5;
  int srcb[NT], src0[NT], src1[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) {
    const int cb = n * 8 + g, c0 = n * 8 + 2 * t4;
    srcb[n] = cb < cnt ? (lst[cb] >> a.rshift) : -1;
    src0[n] = c0 < cnt ? (lst[c0] >> a.rshift) : -1;
    src1[n] = c0 + 1 < cnt ? (lst[c0 + 1] >> a.rshift) : -1;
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
  auto ldb1 = [&](int n, int group, int half_idx) -> uint32_t {
    const int s = srcb[n]; if (s < 0) return 0u;
    return *((const uint32_t*)a.xB + (((size_t)(s >> 3) * ngroups + group) * 32 + (s & 7) * 4 + t4) * 2 + half_idx);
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
          acc[n][0] += xv.x * (Af * (float)c[0] - Bf * xv.y); acc[n][1] += xv.z * (Af * (float)c[1] - Bf * xv.w);
          acc[n][2] += xv.x * (Ag * (float)c[2] - Bg * xv.y); acc[n][3] += xv.z * (Ag * (float)c[3] - Bg * xv.w);
        }
      }
    }
  } else if (sx.fmt == F_Q80) {
    const uint4* wq = (const uint4*)p0; const uint4* dp = (const uint4*)p1;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint4 dA = __ldg(dp + base * 16 + g), dB = __ldg(dp + base * 16 + g + 8);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint4 W = __ldg(wq + (base * 8 + j) * 32 + lane);
        const float Af = __half2float(*((const half*)&dA + j)), Ag = __half2float(*((const half*)&dB + j));
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = ldb(n, group); const float4 xv = ldx(n, group);
          int c[4];
          mma_k32_s8(c, W.x, W.z, W.y, W.w, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    }
  } else if (sx.fmt == F_IQ4XS) {
    const uint4* qs = (const uint4*)p0; const uint2* scp = (const uint2*)p1; const half* dp = (const half*)p2;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      uint4 w[4];
#pragma unroll
      for (int q = 0; q < 4; q++) w[q] = __ldg(qs + (base * 4 + q) * 32 + lane);
      const uint2 sA = __ldg(scp + base * 16 + g), sB = __ldg(scp + base * 16 + g + 8);
      const float dA = __half2float(dp[base * 16 + g]), dB = __half2float(dp[base * 16 + g + 8]);
      const uint32_t sA4[2] = {sA.x, sA.y}, sB4[2] = {sB.x, sB.y};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t wg = (j & 1) ? w[j >> 1].z : w[j >> 1].x, wg8 = (j & 1) ? w[j >> 1].w : w[j >> 1].y;
        const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
        const float Af = dA * (float)(int8_t)(sA4[j >> 2] >> ((j & 3) * 8)), Ag = dB * (float)(int8_t)(sB4[j >> 2] >> ((j & 3) * 8));
        const int group = sb * 8 + j;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint2 b = ldb(n, group); const float4 xv = ldx(n, group);
          int c[4];
          mma_k32_s8(c, (uint32_t)av.x, (uint32_t)bv.x, (uint32_t)av.y, (uint32_t)bv.y, b.x, b.y);
          acc[n][0] += xv.x * Af * (float)c[0]; acc[n][1] += xv.z * Af * (float)c[1];
          acc[n][2] += xv.x * Ag * (float)c[2]; acc[n][3] += xv.z * Ag * (float)c[3];
        }
      }
    }
  } else {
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
            acc[n][0] += xv.x * Rg * (float)c[0]; acc[n][1] += xv.z * Rg * (float)c[1];
            acc[n][2] += xv.x * Rg8 * (float)c[2]; acc[n][3] += xv.z * Rg8 * (float)c[3];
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

static void gemv_moe(int routes, const int8_t* xB, const float2* xsc, int K, std::vector<MSegX> segs, cudaStream_t st) {
  MArgsX a; a.xB = xB; a.xsc = xsc; a.K = K; a.R = 1; a.nseg = (int)segs.size();
  int blk = 0;
  for (size_t i = 0; i < segs.size(); i++) { segs[i].block0 = blk; blk += segs[i].N / 16; a.seg[i] = segs[i]; }
  if (K == 512) launch(gemv_mma_x<1, 2>, dim3(blk, routes), 64, st, a);
  else          launch(gemv_mma_x<1, 8>, dim3(blk, routes), 256, st, a);
}

// Format-specialized streaming ld_cs_u4 grouped MoE GEMV for qwen4exp (gu layout: 16/272/528)
template <int NW, int MINB, int FMT>
__global__ void __launch_bounds__(NW * 32, MINB) gemv_moe_g40_spec(MArgsG a) {
  __shared__ float red[NW][4][32];
  pdl_wait();
  const int u = blockIdx.y;
  if (u >= a.gu[0]) return;
  const int bid = blockIdx.x;
  int si = 0; if (a.nseg > 1 && bid >= a.seg[1].block0) si = 1;
  const MSegX& sx = a.seg[si];
  const int e = a.gu[16 + u], cnt = a.gu[272 + u];
  const int* lst = a.gu + 528 + 16 * u;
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
  } else if constexpr (FMT == F_IQ4XS) {
    const uint4* qs = (const uint4*)p0; const uint2* scp = (const uint2*)p1; const half* dp = (const half*)p2;
    for (int sb = warp; sb < nsb; sb += NW) {
      const size_t base = (size_t)tile * nsb + sb;
      const uint2 sA = ld_cs_u2(scp + base * 16 + g), sB = ld_cs_u2(scp + base * 16 + g + 8);
      const float dA = __half2float(__ldg(dp + base * 16 + g)), dB = __half2float(__ldg(dp + base * 16 + g + 8));
      const uint32_t sA4[2] = {sA.x, sA.y}, sB4[2] = {sB.x, sB.y};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const uint4 wq = ld_cs_u4(qs + (base * 4 + q) * 32 + lane);
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const int j = 2 * q + p;
          const uint32_t wg = p ? wq.z : wq.x, wg8 = p ? wq.w : wq.y;
          const int2 av = tab16_iq4nl(wg), bv = tab16_iq4nl(wg8);
          const float Af = dA * (float)(int8_t)(sA4[j >> 2] >> ((j & 3) * 8)), Ag = dB * (float)(int8_t)(sB4[j >> 2] >> ((j & 3) * 8));
          const int group = sb * 8 + j;
          const uint2 b = ldb(group); const float4 xv = ldx(group);
          int c[4]; mma_k32_s8(c, (uint32_t)av.x, (uint32_t)bv.x, (uint32_t)av.y, (uint32_t)bv.y, b.x, b.y);
          acc[0] += xv.x * Af * (float)c[0]; acc[1] += xv.z * Af * (float)c[1];
          acc[2] += xv.x * Ag * (float)c[2]; acc[3] += xv.z * Ag * (float)c[3];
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

static void gemv_moe_g(int R, int units, const int8_t* xB, const float2* xsc, int K, int rshift, std::vector<MSegX> segs, const int* gu, cudaStream_t st) {
  MArgsG a; a.xB = xB; a.xsc = xsc; a.K = K; a.rshift = rshift; a.nseg = (int)segs.size(); a.gu = gu;
  int blk = 0; bool all_same = true;
  for (size_t i = 0; i < segs.size(); i++) { segs[i].block0 = blk; blk += segs[i].N / 16; a.seg[i] = segs[i]; all_same &= (segs[i].fmt == segs[0].fmt); }
  const int fmt0 = segs[0].fmt;
  if (K == 512) {
    if (R <= 8 && all_same) {
      if (fmt0 == F_Q4K)   { launch(gemv_moe_g40_spec<2, 16, F_Q4K>,   dim3(blk, units), 64, st, a); return; }
      if (fmt0 == F_Q5K)   { launch(gemv_moe_g40_spec<2, 12, F_Q5K>,   dim3(blk, units), 64, st, a); return; }
      if (fmt0 == F_IQ4XS) { launch(gemv_moe_g40_spec<2, 16, F_IQ4XS>, dim3(blk, units), 64, st, a); return; }
      if (fmt0 == F_Q6K)   { launch(gemv_moe_g40_spec<2, 12, F_Q6K>,   dim3(blk, units), 64, st, a); return; }
    }
    if (R <= 8) launch(gemv_mma_g<1, 2, 8>, dim3(blk, units), 64, st, a);
    else        launch(gemv_mma_g<2, 2, 4>, dim3(blk, units), 64, st, a);
  } else {
    if (R <= 8 && all_same) {
      if (fmt0 == F_Q4K)   { launch(gemv_moe_g40_spec<8, 4, F_Q4K>,   dim3(blk, units), 256, st, a); return; }
      if (fmt0 == F_Q5K)   { launch(gemv_moe_g40_spec<8, 4, F_Q5K>,   dim3(blk, units), 256, st, a); return; }
      if (fmt0 == F_IQ4XS) { launch(gemv_moe_g40_spec<8, 4, F_IQ4XS>, dim3(blk, units), 256, st, a); return; }
      if (fmt0 == F_Q6K)   { launch(gemv_moe_g40_spec<8, 4, F_Q6K>,   dim3(blk, units), 256, st, a); return; }
    }
    if (R <= 8) launch(gemv_mma_g<1, 8, 4>, dim3(blk, units), 256, st, a);
    else        launch(gemv_mma_g<2, 8, 2>, dim3(blk, units), 256, st, a);
  }
}

static void hc_down_act(int R, const Mat& m_di, int lddi, const int8_t* hcB, const float2* hcsc,
                        float* hc_di, int8_t* loB, float2* losc, float* hpost, cudaStream_t st) {
  if (m_di.fmt == F_Q80) {
    const dim3 grd(lddi / 16, HC_SK);
    if      (R <= 8)  launch(gemv_hc_down_sk8<1>, grd, 128, st, m_di.p[0], m_di.p[1], hcB, hcsc, hc_di, R, lddi);
    else if (R <= 16) launch(gemv_hc_down_sk8<2>, grd, 128, st, m_di.p[0], m_di.p[1], hcB, hcsc, hc_di, R, lddi);
    else if (R <= 32) launch(gemv_hc_down_sk8<4>, grd, 128, st, m_di.p[0], m_di.p[1], hcB, hcsc, hc_di, R, lddi);
    else              launch(gemv_hc_down_sk8<8>, grd, 128, st, m_di.p[0], m_di.p[1], hcB, hcsc, hc_di, R, lddi);
    launch(hc_di_act_sk8, R, 256, st, (const float*)hc_di, R, lddi, loB, losc, hpost);
  } else {
    gemv(R, hcB, hcsc, HC_W, {mkseg(m_di, hc_di, lddi, 0)}, st);
    launch(hc_di_act, R, 256, st, (const float*)hc_di, lddi, loB, losc, hpost);
  }
}

static void hc_up_mix(int R, const Mat& m_up, const float* hc_norm, const int8_t* loB, const float2* losc,
                      float* hc_gate, float* hn, int8_t* xB, float2* xsc, int8_t* xT, float2* xTsc, cudaStream_t st) {
  if (m_up.fmt == F_Q80) {
    if      (R <= 8)  launch(hc_up_mix_q80<1>, 64, 256, st, m_up.p[0], m_up.p[1], hc_norm, loB, losc, R, hn, xB, xsc, xT, xTsc);
    else if (R <= 16) launch(hc_up_mix_q80<2>, 64, 256, st, m_up.p[0], m_up.p[1], hc_norm, loB, losc, R, hn, xB, xsc, xT, xTsc);
    else if (R <= 32) launch(hc_up_mix_q80<4>, 64, 256, st, m_up.p[0], m_up.p[1], hc_norm, loB, losc, R, hn, xB, xsc, xT, xTsc);
    else              launch(hc_up_mix_q80<8>, 64, 256, st, m_up.p[0], m_up.p[1], hc_norm, loB, losc, R, hn, xB, xsc, xT, xTsc);
  } else {
    gemv(R, loB, losc, HC_R, {mkseg(m_up, hc_gate, HC_W, 0)}, st);
    launch(hc_mix, R, 1024, st, hc_norm, (const float*)hc_gate, hn, xB, xsc, xT, xTsc);
  }
}

static void gemv_sd(int R, const Mat& m_sd, const int8_t* fB, const float2* fsc, float* ys, cudaStream_t st) {
  if (m_sd.fmt == F_Q80) {
    const int blk = Q_H / 16;
    if      (R <= 8)  launch(gemv_q80_k512<1>, blk, 64, st, m_sd.p[0], m_sd.p[1], fB, fsc, ys, R, Q_H);
    else if (R <= 16) launch(gemv_q80_k512<2>, blk, 64, st, m_sd.p[0], m_sd.p[1], fB, fsc, ys, R, Q_H);
    else if (R <= 32) launch(gemv_q80_k512<4>, blk, 64, st, m_sd.p[0], m_sd.p[1], fB, fsc, ys, R, Q_H);
    else              launch(gemv_q80_k512<8>, blk, 64, st, m_sd.p[0], m_sd.p[1], fB, fsc, ys, R, Q_H);
  } else {
    gemv(R, fB, fsc, X_FF, {mkseg(m_sd, ys, Q_H, 0)}, st);
  }
}

// ================================================================== Decode / Verify / Batch / Lanes Forward Pass (enqueue40)
static void enqueue40(const M40& m, const B40& b, int R, int mode, bool commit, cudaStream_t st, bool skip_head = false, bool bat = false, const LCtl* lc = nullptr, int nlanes = 0) {
  g_kid = 0;
  launch(embed_hc_generic, R, 256, st, (const uint8_t*)m.emb, m.emb_type, (const Ctl*)b.ctl, b.hc, Q_H);
  const bool grp = R >= 3 && R <= 16 && !getenv("GGUFLASH_MOE_NOGROUP");
  bool hc_ready = false;

  for (int l = 0; l < Q_L; l++) {
    const L40& L = m.L[l];
    // ---- Layer-1 Per-Layer Embedding (PLE) applied to res_hc BEFORE hc_attn_norm (qwen4exp.cpp:544-546)
    if (l == PLE_LAYER) {
      g_kid = 2;
      launch(ple_lookup, dim3(R, PLE_NH), 128, st, (const uint8_t*)m.ple_tab, (const int*)b.ctl->tok, (const int*)m.ple_toks, (const Ctl*)b.ctl, lc, b.ple_raw, (__nv_bfloat16*)nullptr, m.maxctx, m.ple_type, m.ple_scale, 0);
      launch(dense_bf16_dual<8>, dim3((HC_W + Q_H) / 8, (R + 7) / 8), 256, st, m.ple_key, HC_W, b.ple_q, m.ple_val, Q_H, b.ple_v, (const float*)b.ple_raw, Q_H, R);
      launch(ple_gate_norm, dim3(R, HC_N), 512, st, (const float*)b.ple_q, (const float*)b.hc, (const float*)b.ple_v, (const float*)m.ple_nk, (const float*)m.ple_nq, (const float*)m.ple_nc, (const int*)b.ctl->tok, m.ple_toks, (const Ctl*)b.ctl, lc, b.ple_raw, b.ple_traw, m.maxctx, m.eps, 0);
      launch(ple_conv_apply, dim3(R, HC_W / 256), 256, st, (const float*)b.ple_traw, (const float*)m.ple_convh, (const float*)m.ple_convw, (const float*)b.ple_raw, (const Ctl*)b.ctl, lc, b.hc, 0);
      if (commit && !lc) launch(ple_commit_conv, HC_W / 256, 256, st, m.ple_convh, (const float*)b.ple_traw, (const Ctl*)b.ctl, 0, 0);
    }

    // ---- Attention HC pre-mix
    g_kid = 1;
    if (!hc_ready) launch(hc_rms_quant, dim3(R, HC_N), 1024, st, (const float*)b.hc, (const float*)L.hca_norm, b.hc_norm, b.hcB, b.hcsc, m.eps);
    hc_down_act(R, L.hca_di, HC_DI_PAD, b.hcB, b.hcsc, b.hc_di, b.loB, b.losc, b.hpost, st);
    hc_up_mix(R, L.hca_up, (const float*)b.hc_norm, b.loB, b.losc, b.hc_gate, b.hn, b.xB, b.xsc, (int8_t*)nullptr, (float2*)nullptr, st);

    // ---- Linear GDN (sigmoid gate!) or QSA Full Attention
    if (L.lin) {
      gemv(R, b.xB, b.xsc, Q_H, {mkseg(L.qkv, b.qkv, G_CH, 0), mkseg(L.gate, b.z, G_INNER, 0)}, st);
      g_kid = 2;
      launch(dense_f32_dual<8>, dim3(G_HV, (R + 7) / 8), 64, st, (const float*)L.beta, G_HV, b.braw, (const float*)L.alpha, G_HV, b.araw, (const float*)b.hn, Q_H, R);
      if (lc) {
        g_kid = 3; launch(gdn_prep_L<Dm>, dim3(R, G_CH / 128), 128, st, (const float*)b.qkv, (const float*)L.convw, (const float*)L.gp.convh, (const float*)b.braw, (const float*)b.araw, (const float*)L.dtb, (const float*)L.ssma,
                          b.qn, L.gp.tkn, L.gp.tv, L.gp.tg, L.gp.tb, L.gp.traw, lc);
        g_kid = 4; launch(gdn_rec_L<Dm>, dim3(G_HV, 16, nlanes), 128, st, (const float*)L.gp.S, (const float*)b.qn, (const float*)L.gp.tkn, (const float*)L.gp.tv, (const float*)L.gp.tg, (const float*)L.gp.tb, b.o, lc);
      } else {
        g_kid = 3; launch(gdn_prep<Dm>, dim3(R, G_CH / 128), 128, st, (const float*)b.qkv, (const float*)L.convw, L.gp.convh, (const float*)b.braw, (const float*)b.araw, (const float*)L.dtb, (const float*)L.ssma,
                          b.qn, L.gp.tkn, L.gp.tv, L.gp.tg, L.gp.tb, L.gp.traw, (const Ctl*)b.ctl, bat ? 1 : 0, commit ? 1 : 0);
        g_kid = 4; launch(gdn_rec<Dm>, dim3(G_HV, 16, bat ? R : 1), 128, st, L.gp.S, (const float*)b.qn, (const float*)L.gp.tkn, (const float*)L.gp.tv, (const float*)L.gp.tg, (const float*)L.gp.tb, b.o, (const Ctl*)b.ctl, R, commit ? 1 : 0, bat ? 1 : 0);
      }
      g_kid = 5; launch((gdn_post<Dm, true>), dim3(R, G_HV), 128, st, (const float*)b.o, (const float*)b.z, (const float*)L.ssmn, b.aB, b.asc);
      gemv(R, b.aB, b.asc, G_INNER, {mkseg(L.ssm_out, b.sub_out, Q_H, 0)}, st);
    } else {
      gemv(R, b.xB, b.xsc, Q_H, {mkseg(L.q, b.qg, 2 * Q_QD, 0), mkseg(L.k, b.kk, Q_KVD, 0), mkseg(L.v, b.vv, Q_KVD, 0)}, st);
      g_kid = 2;
      launch(dense_bf16_ix<8>, dim3((IX_HD + IX_Q) / 2, (R + 7) / 8), 64, st, L.ix_wk, IX_HD, b.ix_kraw_tmp, L.ix_wq, IX_Q, b.ix_qraw, (const float*)b.hn, Q_H, R, (const Ctl*)b.ctl, lc);
      const RopeAux* ra_ptr = lc ? (const RopeAux*)nullptr : (const RopeAux*)b.ra;
      launch(qsa_ix_write_pool, dim3(R, IX_NH + 1), 128, st, (const float*)b.ix_qraw, (const float*)b.ix_kraw_tmp, (const float*)L.ix_qn, (const float*)L.ix_kn, b.ix_q, L.ix_kraw, L.ix_pos, L.ix_kpool, (const Ctl*)b.ctl, lc, ra_ptr, m.maxctx, m.max_pools, m.base, m.eps);
      launch(qsa_ix_score, R, 256, st, (const float*)b.ix_q, (const __nv_bfloat16*)L.ix_kpool, b.qsa_scores, b.qsa_idx, b.qsa_cnt, (const Ctl*)b.ctl, lc, m.max_pools, 0);

      if (lc) {
        g_kid = 3;
        if (m.kvq8) launch(qkrope35_q8<Dm, LCtl>, dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, lc, m.ka(), m.base, m.eps, (const RopeAux*)nullptr);
        else        launch(qkrope35<Dm, LCtl>,    dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, L.Kc, L.Vc, lc, m.ka(), m.base, m.eps, (const RopeAux*)nullptr);
        g_kid = 4;
        if (m.kvq8) launch(attn_qsa_split<true>,  dim3(Q_SPL, Q_NKV, R), 256, st, (const float*)b.q, (const void*)L.Kc, (const void*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const int*)b.qsa_idx, (const int*)b.qsa_cnt, b.part, b.ml, (const Ctl*)b.ctl, lc, m.ka(), 0);
        else        launch(attn_qsa_split<false>, dim3(Q_SPL, Q_NKV, R), 256, st, (const float*)b.q, (const void*)L.Kc, (const void*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const int*)b.qsa_idx, (const int*)b.qsa_cnt, b.part, b.ml, (const Ctl*)b.ctl, lc, m.ka(), 0);
        g_kid = 5;
        launch(attn_qsa_combine, dim3(Q_NH, R), 256, st, (const float*)b.part, (const float*)b.ml, (const float*)b.gate, (const int*)b.qsa_cnt, (const Ctl*)b.ctl, lc, b.aB, b.asc);
      } else {
        g_kid = 3;
        if (m.kvq8) launch(qkrope35_q8<Dm>, dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, (const Ctl*)b.ctl, m.ka(), m.base, m.eps, (const RopeAux*)b.ra);
        else        launch(qkrope35<Dm>,    dim3(R, Q_NH + 2 * Q_NKV), 256, st, (const float*)b.qg, (const float*)b.kk, (const float*)b.vv, (const float*)L.qn, (const float*)L.kn, b.q, b.gate, L.Kc, L.Vc, (const Ctl*)b.ctl, m.ka(), m.base, m.eps, (const RopeAux*)b.ra);
        g_kid = 4;
        if (m.kvq8) launch(attn_qsa_split<true>,  dim3(Q_SPL, Q_NKV, R), 256, st, (const float*)b.q, (const void*)L.Kc, (const void*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const int*)b.qsa_idx, (const int*)b.qsa_cnt, b.part, b.ml, (const Ctl*)b.ctl, (const LCtl*)nullptr, m.ka(), 0);
        else        launch(attn_qsa_split<false>, dim3(Q_SPL, Q_NKV, R), 256, st, (const float*)b.q, (const void*)L.Kc, (const void*)L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, (const int*)b.qsa_idx, (const int*)b.qsa_cnt, b.part, b.ml, (const Ctl*)b.ctl, (const LCtl*)nullptr, m.ka(), 0);
        g_kid = 5;
        launch(attn_qsa_combine, dim3(Q_NH, R), 256, st, (const float*)b.part, (const float*)b.ml, (const float*)b.gate, (const int*)b.qsa_cnt, (const Ctl*)b.ctl, (const LCtl*)nullptr, b.aB, b.asc);
      }
      gemv(R, b.aB, b.asc, Q_QD, {mkseg(L.o, b.sub_out, Q_H, 0)}, st);
    }

    // ---- MoE FFN HC pre-mix (fused post_add + rms_quant!) + Router + Routed/Shared Experts + HC post-inject
    g_kid = 1;
    launch(hc_post_rms_quant, dim3(R, HC_N), 1024, st, b.hc, (const float*)b.sub_out, (const float*)b.hpost, (const float*)L.hcf_norm, b.hc_norm, b.hcB, b.hcsc, m.eps);
    hc_down_act(R, L.hcf_di, HC_DI_PAD, b.hcB, b.hcsc, b.hc_di, b.loB, b.losc, b.hpost, st);
    hc_up_mix(R, L.hcf_up, (const float*)b.hc_norm, b.loB, b.losc, b.hc_gate, b.hn, b.xB, b.xsc, grp ? (int8_t*)nullptr : b.xT, grp ? (float2*)nullptr : b.xTsc, st);

    g_kid = 2;
    launch(dense_f32_dual<8>, dim3((X_NE + 1 + 1) / 2, (R + 7) / 8), 64, st, (const float*)L.router, X_NE, b.lg, (const float*)L.sgw, 1, b.sgate_raw, (const float*)b.hn, Q_H, R);
    const int routes = R * X_TOPK;
    if (grp) {
      launch(moe_route_group, 1, 512, st, (const float*)b.lg, (const float*)b.sgate_raw, R, b.eid, b.wt, b.sgate, b.gu);
      gemv_moe_g(R, std::min(routes, X_NE), b.xB, b.xsc, Q_H, 3, {mkseg_moe(L.eg, X_FF, nullptr, b.g1, X_FF, Q_H, X_TOPK), mkseg_moe(L.eu, X_FF, nullptr, b.g2, X_FF, Q_H, X_TOPK)}, (const int*)b.gu, st);
      g_kid = 6; launch(moe_silu_quant_g, dim3(routes, X_FF / 128), 128, st, (const float*)b.g1, (const float*)b.g2, b.fT, b.fTsc);
      gemv_moe_g(R, std::min(routes, X_NE), b.fT, b.fTsc, X_FF, 0, {mkseg_moe(L.ed, Q_H, nullptr, b.yR, Q_H, X_FF, 1)}, (const int*)b.gu, st);
    } else {
      launch(moe_route_fast, R, 32, st, (const float*)b.lg, (const float*)b.sgate_raw, b.eid, b.wt, b.sgate);
      gemv_moe(routes, b.xT, b.xTsc, Q_H, {mkseg_moe(L.eg, X_FF, b.eid, b.g1, X_FF, Q_H, X_TOPK), mkseg_moe(L.eu, X_FF, b.eid, b.g2, X_FF, Q_H, X_TOPK)}, st);
      g_kid = 6; launch(moe_silu_quant, dim3(routes, X_FF / 128), 128, st, (const float*)b.g1, (const float*)b.g2, b.fT, b.fTsc);
      gemv_moe(routes, b.fT, b.fTsc, X_FF, {mkseg_moe(L.ed, Q_H, b.eid, b.yR, Q_H, X_FF, 1)}, st);
    }
    gemv(R, b.xB, b.xsc, Q_H, {mkseg(L.sg, b.sg1, X_FF, 0), mkseg(L.su, b.sg2, X_FF, 0)}, st);
    g_kid = 6; launch(silu_quant, dim3(R, X_FF / 128), 128, st, (const float*)b.sg1, (const float*)b.sg2, b.fB, b.fsc, X_FF);
    gemv_sd(R, L.sd, b.fB, b.fsc, b.ys, st);

    int tap_slot = -1;
    if (g_taps40) {
      static const int tl[D_NTAP_Q4] = {19, 23, 27, 31, 35};   // input of target_layers [20, 24, 28, 32, 36]
      for (int t = 0; t < D_NTAP_Q4; t++) if (l == tl[t]) tap_slot = t;
    }
    const float* next_norm = (tap_slot < 0)
        ? ((l + 1 < Q_L) ? (l + 1 == PLE_LAYER ? nullptr : m.L[l + 1].hca_norm) : (skip_head ? nullptr : m.ohc_norm))
        : nullptr;
    g_kid = 6;
    if (next_norm) {
      launch(moe_combine_rms_quant, dim3(R, HC_N), 1024, st, b.hc, (const float*)b.yR, (const float*)b.ys, (const float*)b.wt, (const float*)b.sgate, (const float*)b.hpost, next_norm, b.hc_norm, b.hcB, b.hcsc, m.eps);
      hc_ready = true;
    } else {
      launch(moe_combine_hc, R, 256, st, b.hc, b.taps, tap_slot, (const float*)b.yR, (const float*)b.ys, (const float*)b.wt, (const float*)b.sgate, (const float*)b.hpost);
      hc_ready = false;
    }
  }

  if (commit && !bat && !lc) { g_kid = 9; launch(gdn_fold_conv<Dm>, dim3(G_CH / 256, m.ngdn), 256, st, (const GdnPtrs*)m.gptrs, (const Ctl*)b.ctl, 1); }
  if (skip_head) return;

  // ---- Final 4-Stream Output HC Norm -> Low-Rank Down/Up -> Stream Mix -> LM Head
  g_kid = 1;
  if (!hc_ready) launch(hc_rms_quant, dim3(R, HC_N), 1024, st, (const float*)b.hc, (const float*)m.ohc_norm, b.hc_norm, b.hcB, b.hcsc, m.eps);
  hc_down_act(R, m.ohc_down, HC_R, b.hcB, b.hcsc, b.hc_di, b.loB, b.losc, (float*)nullptr, st);
  hc_up_mix(R, m.ohc_up, (const float*)b.hc_norm, b.loB, b.losc, b.hc_gate, (float*)nullptr, b.xB, b.xsc, (int8_t*)nullptr, (float2*)nullptr, st);
  gemv(R, b.xB, b.xsc, Q_H, {mkseg(m.head, b.logits, m.V, 0)}, st);

  if (b.sp && lc) { g_kid = 8; launch(sample_rows<LCtl>, R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, (LCtl*)lc, b.out, b.hist, 0, 0); return; }
  if (b.sp)       { g_kid = 8; launch(sample_rows<Ctl>,  R, 1024, st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.ctl, b.out, b.hist, mode, 0); return; }
  g_kid = 7; launch(argmax1, dim3(R, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB);
  g_kid = 8; launch(argmax2, R, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, mode);
}

// ================================================================== Engine E40
struct E40 {
  RopeAux hra{0, 0, nullptr}; int* ovr_dev = nullptr; int cur_delta = 0; bool force_big = false;
  void set_ra(int delta, bool use_ovr) {
    hra.delta = delta; hra.use_ovr = use_ovr; hra.ovr = ovr_dev;
    CK(cudaMemcpyAsync(b.ra, &hra, sizeof(RopeAux), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st)); cur_delta = delta;
  }
  M40 m; B40 b; cudaStream_t st; Ctl* ctl_ring = nullptr; int ci = 0; Ctl* ch = nullptr; int seq = 0; int prefill_start = 0;
  std::map<std::pair<int, int>, cudaGraphExec_t> graphs;
  cudaGraphExec_t fg = nullptr;
  cudaStream_t st_fold = nullptr; cudaEvent_t ev_fold = nullptr; bool fold_pending = false;

  void init(const M40& mm) {
    m = mm;
    int plo = 0, phi = 0; CK(cudaDeviceGetStreamPriorityRange(&plo, &phi));
    CK(cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, phi));
    CK(cudaStreamCreateWithPriority(&st_fold, cudaStreamNonBlocking, plo));
    CK(cudaEventCreateWithFlags(&ev_fold, cudaEventDisableTiming));
    (void)get_sk_buf();
    if (m.npages) { pool.init(m.npages, m.nseq, m.maxp); m.pt = pool.d_pt; }
    CK(cudaMalloc(&b.ra, sizeof(RopeAux))); CK(cudaMalloc(&ovr_dev, 3 * 4096 * sizeof(int))); set_ra(0, 0);
    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    F(&b.hc, (size_t)MAXR * HC_W); F(&b.hc_norm, (size_t)MAXR * HC_W); F(&b.hc_di, (size_t)HC_SK * MAXR * HC_DI_PAD);
    F(&b.hc_gate, (size_t)MAXR * HC_W); F(&b.hpost, (size_t)MAXR * HC_N); F(&b.sub_out, (size_t)MAXR * Q_H); F(&b.x, (size_t)MAXR * Q_H);
    F(&b.ple_raw, (size_t)MAXR * HC_W); F(&b.ple_q, (size_t)MAXR * HC_W); F(&b.ple_v, (size_t)MAXR * Q_H); F(&b.ple_traw, (size_t)MAXR * HC_W);
    F(&b.qkv, (size_t)MAXR * G_CH); F(&b.z, (size_t)MAXR * G_INNER); F(&b.braw, (size_t)MAXR * G_HV); F(&b.araw, (size_t)MAXR * G_HV);
    F(&b.qn, (size_t)MAXR * G_HK * G_D); F(&b.o, (size_t)MAXR * G_HV * G_D);
    F(&b.qg, (size_t)MAXR * 2 * Q_QD); F(&b.kk, (size_t)MAXR * Q_KVD); F(&b.vv, (size_t)MAXR * Q_KVD);
    F(&b.q, (size_t)MAXR * Q_QD); F(&b.gate, (size_t)MAXR * Q_QD);
    F(&b.part, std::max<size_t>((size_t)MAXR * Q_NH * Q_SPL * Q_HD, (size_t)16 * Q_NH * NSPL * HD));
    F(&b.ml,   std::max<size_t>((size_t)MAXR * Q_NH * Q_SPL * 2,    (size_t)16 * Q_NH * NSPL * 2));
    F(&b.ix_qraw, (size_t)MAXR * IX_Q); F(&b.ix_kraw_tmp, (size_t)MAXR * IX_HD); F(&b.ix_q, (size_t)MAXR * IX_Q);
    F(&b.qsa_scores, (size_t)MAXR * m.max_pools);
    CK(cudaMalloc(&b.qsa_idx, (size_t)MAXR * QSA_MAX_ATT * 4)); CK(cudaMemset(b.qsa_idx, 0, (size_t)MAXR * QSA_MAX_ATT * 4));
    CK(cudaMalloc(&b.qsa_cnt, (size_t)MAXR * 4)); CK(cudaMemset(b.qsa_cnt, 0, (size_t)MAXR * 4));
    F(&b.hn, (size_t)MAXR * Q_H); F(&b.lg, (size_t)MAXR * X_NE); F(&b.wt, (size_t)MAXR * X_TOPK); F(&b.sgate, MAXR); F(&b.sgate_raw, MAXR);
    F(&b.yR, (size_t)MAXR * X_TOPK * Q_H); F(&b.ys, (size_t)MAXR * Q_H); F(&b.g1, (size_t)MAXR * X_TOPK * X_FF); F(&b.g2, (size_t)MAXR * X_TOPK * X_FF);
    F(&b.sg1, (size_t)MAXR * X_FF); F(&b.sg2, (size_t)MAXR * X_FF); F(&b.logits, (size_t)MAXR * m.V); F(&b.taps, (size_t)MAXR * TAPW);
    CK(cudaMalloc(&b.eid, (size_t)MAXR * X_TOPK * 4)); CK(cudaMemset(b.eid, 0, (size_t)MAXR * X_TOPK * 4));
    CK(cudaMalloc(&b.gu, 8192 * 4)); CK(cudaMemset(b.gu, 0, 8192 * 4));

    // K = 8192 for hcB, K = 256 for loB, K <= 10240 (D_TAPW = 5 * 2048 = 10240 in Q8_DRAFT!) for xB
    const size_t HCB = (size_t)MAXR * (HC_W / 32) * 32 + 4096, HCS = (size_t)(MAXR / 8) * (HC_W / 32) * 8 * sizeof(float2) + 4096;
    CK(cudaMalloc(&b.hcB, HCB)); CK(cudaMalloc(&b.hcsc, HCS)); CK(cudaMemset(b.hcB, 0, HCB)); CK(cudaMemset(b.hcsc, 0, HCS));
    const size_t LOB = (size_t)MAXR * (HC_R / 32) * 32 + 4096, LOS = (size_t)(MAXR / 8) * (HC_R / 32) * 8 * sizeof(float2) + 4096;
    CK(cudaMalloc(&b.loB, LOB)); CK(cudaMalloc(&b.losc, LOS)); CK(cudaMemset(b.loB, 0, LOB)); CK(cudaMemset(b.losc, 0, LOS));
    const size_t KB = 10240 * 17 / 4;   // >= K = 10240 (covers D_TAPW = 10240 in DFlash2 Q8_DRAFT as well as K = 4096)
    CK(cudaMalloc(&b.xB, MAXR * KB)); CK(cudaMalloc(&b.aB, MAXR * KB)); CK(cudaMalloc(&b.fB, MAXR * KB));
    const size_t SB = (MAXR / 8) * (KB / 32) * 8 * sizeof(float2);
    CK(cudaMalloc(&b.xsc, SB)); CK(cudaMalloc(&b.asc, SB)); CK(cudaMalloc(&b.fsc, SB));
    CK(cudaMemset(b.xB, 0, MAXR * KB)); CK(cudaMemset(b.aB, 0, MAXR * KB)); CK(cudaMemset(b.fB, 0, MAXR * KB));
    CK(cudaMemset(b.xsc, 0, SB)); CK(cudaMemset(b.asc, 0, SB)); CK(cudaMemset(b.fsc, 0, SB));

    const size_t XT = (size_t)MAXR * (Q_H / 32) * 256, XTS = (size_t)MAXR * (Q_H / 32) * 8 * sizeof(float2);
    const size_t FT = (size_t)MAXR * X_TOPK * (X_FF / 32) * 256, FTS = (size_t)MAXR * X_TOPK * (X_FF / 32) * 8 * sizeof(float2);
    CK(cudaMalloc(&b.xT, XT)); CK(cudaMalloc(&b.xTsc, XTS)); CK(cudaMalloc(&b.fT, FT)); CK(cudaMalloc(&b.fTsc, FTS));
    CK(cudaMemset(b.xT, 0, XT)); CK(cudaMemset(b.xTsc, 0, XTS)); CK(cudaMemset(b.fT, 0, FT)); CK(cudaMemset(b.fTsc, 0, FTS));
    CK(cudaMalloc(&b.pb, MAXR * NB * sizeof(Best))); CK(cudaMalloc(&b.out, MAXR * 4)); CK(cudaMalloc(&b.hist, (size_t)4 << 20));
    CK(cudaMalloc(&b.ctl, sizeof(Ctl))); CK(cudaMemset(b.ctl, 0, sizeof(Ctl)));
    b.sp = nullptr;
    CK(cudaMallocHost(&ctl_ring, 1024 * sizeof(Ctl)));
    ch = &ctl_ring[0]; CK(cudaDeviceSynchronize());
  }

  void enable_sampling(float temp, int top_k, float top_p, unsigned long long seed) {
    SParams h; h.temp = temp; h.top_p = top_p; h.top_k = top_k; h.pad = 0; h.seed = seed;
    SParams* d; CK(cudaMalloc(&d, sizeof(SParams))); CK(cudaMemcpy(d, &h, sizeof(SParams), cudaMemcpyHostToDevice)); b.sp = d;
  }

  cudaGraphExec_t graph(int R, int mode) {
    auto key = std::make_pair(R, mode); auto it = graphs.find(key); if (it != graphs.end()) return it->second;
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    enqueue40(m, b, R, mode & 7, !(mode & 8), st, (mode & 16) != 0, (mode & 32) != 0);
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr));
    graphs[key] = ex; return ex;
  }

  Ctl* next() { if (ci && (ci & 1023) == 0) CK(cudaStreamSynchronize(st)); ch = &ctl_ring[ci++ & 1023]; memset(ch, 0, sizeof(Ctl)); return ch; }
  void ctl_consecutive(int pos0, const int* toks, int n) {
    next(); ch->batched = 0; ch->pos0 = pos0; ch->seq0 = seq; ch->nrows = n; for (int i = 0; i < n; i++) ch->tok[i] = toks[i];
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void ctl_plain(int tok, int pos) {
    next(); ch->batched = 1; ch->nrows = 1; ch->tok[0] = tok; ch->pos[0] = pos;
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void ctl_batched(const int* toks, const int* pos, int n) {
    next(); ch->batched = 1; ch->nrows = n; for (int i = 0; i < n; i++) { ch->tok[i] = toks[i]; ch->pos[i] = pos[i]; }
    CK(cudaMemcpyAsync(b.ctl, ch, sizeof(Ctl), cudaMemcpyHostToDevice, st));
  }
  void wait_fold() { if (fold_pending) { CK(cudaStreamWaitEvent(st, ev_fold, 0)); fold_pending = false; } }
  void fold_async(int n) {
    launch(gdn_fold_state_n<Dm>, dim3(G_HV, 16, m.ngdn), 128, st_fold, (const GdnPtrs*)m.gptrs, n, seq);
    launch(gdn_fold_conv_n<Dm>, dim3(G_CH / 256, m.ngdn), 256, st_fold, (const GdnPtrs*)m.gptrs, n, seq);
    launch(ple_fold_conv_L, HC_W / 256, 256, st_fold, m.ple_convh, (const float*)b.ple_traw, seq, 0, n);
    CK(cudaEventRecord(ev_fold, st_fold));
    fold_pending = true;
  }
  void run_rows(int pos0, const int* toks, int n, int* out, int mode = 0) {
    wait_fold();
    const int R = bucket(n); ctl_consecutive(pos0, toks, n);
    CK(cudaGraphLaunch(graph(R, mode), st));
    CK(cudaMemcpyAsync(out, b.out, R * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
  }

  std::function<int(const std::vector<int>&, std::function<void(int, int)>)> big_prefill;
  void ctl_rows(int pos0, int n) { Ctl tmp{}; tmp.batched = 0; tmp.pos0 = pos0; tmp.seq0 = seq; tmp.nrows = n; CK(cudaMemcpyAsync(b.ctl, &tmp, sizeof(Ctl), cudaMemcpyHostToDevice, st)); }
  PagePool pool; int kv_extra = 64;
  void kv_begin(int slot, int ntok) { if (m.pt) { pool.release(st, slot); pool.ensure(st, slot, ntok); } }
  int prefill(const std::vector<int>& prompt, std::function<void(int, int)> on_chunk = nullptr) {
    if (m.pt) { if (prefill_start == 0) pool.release(st, seq); pool.ensure(st, seq, (int)prompt.size() + kv_extra); }
    if (big_prefill && (force_big || (int)prompt.size() - prefill_start >= 128)) return big_prefill(prompt, on_chunk);
    return prefill_small(prompt, on_chunk, prefill_start);
  }
  int prefill_small(const std::vector<int>& prompt, std::function<void(int, int)> on_chunk, int start) {
    int pos = start, last = -1; const int n = (int)prompt.size();
    while (pos < n) {
      const int c = std::min(PREFILL_CHUNK, n - pos); int out[MAXR]; const bool lastc = pos + c >= n;
      run_rows(pos, &prompt[pos], c, out, lastc ? 0 : 16);
      if (on_chunk) on_chunk(pos, c);
      if (lastc) last = out[c - 1];
      if (lastc && getenv("GGUFLASH_DBG_TAPS") && start == 0) dbg_taps_small = c;
      pos += c;
    }
    return last;
  }
  int dbg_taps_small = 0;

  void fold(int n) {
    next(); ch->fold_n = n;
    CK(cudaMemcpyAsync(&b.ctl->fold_n, &ch->fold_n, 4, cudaMemcpyHostToDevice, st));
    if (!fg) {
      cudaGraph_t gr; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      launch(gdn_fold_state<Dm>, dim3(G_HV, 16, m.ngdn), 128, st, (const GdnPtrs*)m.gptrs, (const Ctl*)b.ctl);
      launch(gdn_fold_conv<Dm>, dim3(G_CH / 256, m.ngdn), 256, st, (const GdnPtrs*)m.gptrs, (const Ctl*)b.ctl, 0);
      launch(ple_fold_conv_ctl, HC_W / 256, 256, st, m.ple_convh, (const float*)b.ple_traw, (const Ctl*)b.ctl);
      CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&fg, gr, 0)); CK(cudaGraphDestroy(gr));
    }
    CK(cudaGraphLaunch(fg, st));
  }

  void reset_state() {
    if (fold_pending) { CK(cudaStreamSynchronize(st_fold)); fold_pending = false; }
    set_ra(0, 0);
    for (auto& L : m.L) {
      if (L.lin) {
        CK(cudaMemset(L.gp.S + (size_t)seq * G_HV * 128 * 128, 0, (size_t)G_HV * 128 * 128 * 4));
        CK(cudaMemset(L.gp.convh + (size_t)seq * G_CH * 3, 0, (size_t)G_CH * 3 * 4));
      }
    }
    CK(cudaMemset(m.ple_convh + (size_t)seq * HC_W * PLE_HIST, 0, (size_t)HC_W * PLE_HIST * 4));
    CK(cudaMemset(m.ple_toks + (size_t)seq * m.maxctx, 0xff, (size_t)m.maxctx * 4));
    CK(cudaDeviceSynchronize());
  }

  // Extra state snapshot for ServeHybrid / Lanes40 prefix caching (PLE token history + PLE conv history + QSA Indexer K/pos/pool)
  size_t extra_snap_bytes(int L) const {
    const size_t n_attn = Q_L - m.ngdn;
    const size_t ple_b  = (size_t)L * 4 + (size_t)HC_W * PLE_HIST * 4;
    const size_t qsa_b  = n_attn * ((size_t)L * IX_HD * sizeof(__nv_bfloat16) + (size_t)L * sizeof(int3) + (size_t)(L / QSA_BLOCK) * IX_HD * sizeof(__nv_bfloat16));
    return ple_b + qsa_b;
  }
  void extra_copy_state(char*& p, int L, bool to_snap, int slot) {
    const cudaMemcpyKind k = cudaMemcpyDeviceToDevice;
    auto cp = [&](void* dev, size_t bytes) {
      if (!bytes) return;
      if (to_snap) CK(cudaMemcpyAsync(p, dev, bytes, k, st));
      else         CK(cudaMemcpyAsync(dev, p, bytes, k, st));
      p += bytes;
    };
    cp(m.ple_toks + (size_t)slot * m.maxctx, (size_t)L * 4);
    cp(m.ple_convh + (size_t)slot * HC_W * PLE_HIST, (size_t)HC_W * PLE_HIST * 4);
    for (auto& Ly : m.L) if (!Ly.lin) {
      cp(Ly.ix_kraw + (size_t)slot * m.maxctx * IX_HD, (size_t)L * IX_HD * sizeof(__nv_bfloat16));
      cp(Ly.ix_pos  + (size_t)slot * m.maxctx, (size_t)L * sizeof(int3));
      cp(Ly.ix_kpool + (size_t)slot * m.max_pools * IX_HD, (size_t)(L / QSA_BLOCK) * IX_HD * sizeof(__nv_bfloat16));
    }
  }
};
