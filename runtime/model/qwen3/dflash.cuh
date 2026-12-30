#pragma once
// Load-time Q8_0 / Q4_K quantizers for DFlash v1 BF16 draft tiles + <3 ms GPU Q6_K -> Q4_K draft-only lm_head
static Mat q80_from_bf16_v1(const uint16_t* wp, int N, int K) {
  Mat m{}; m.fmt = F_Q80; m.N = N; m.K = K;
  const int nt = N / 16, nsb = K / 256, S = K / 16;
  std::vector<uint32_t> wq((size_t)nt * nsb * 8 * 32 * 4);
  std::vector<uint16_t> dh((size_t)nt * nsb * 16 * 8);
#pragma omp parallel for schedule(static)
  for (int tl = 0; tl < nt; tl++) {
    for (int sb = 0; sb < nsb; sb++) {
      const size_t base = (size_t)tl * nsb + sb;
      for (int j = 0; j < 8; j++) {
        const int grp = sb * 8 + j;
        float r32[16][32];
        for (int sp = 0; sp < 2; sp++) {
          const int s = grp * 2 + sp;
          for (int g = 0; g < 8; g++) for (int t4 = 0; t4 < 4; t4++) for (int kh = 0; kh < 2; kh++) for (int rs = 0; rs < 2; rs++) for (int e = 0; e < 2; e++) {
            const uint16_t bits = wp[(((((size_t)tl * S + s) * 8 + g) * 4 + t4) * 2 + kh) * 4 + rs * 2 + e];
            const uint32_t u32 = (uint32_t)bits << 16; float val; memcpy(&val, &u32, 4);
            r32[rs * 8 + g][sp * 16 + kh * 8 + t4 * 2 + e] = val;
          }
        }
        int8_t q[16][32];
        for (int mi = 0; mi < 16; mi++) {
          float amax = 0.f; for (int c = 0; c < 32; c++) amax = fmaxf(amax, fabsf(r32[mi][c]));
          const __half dh_v = __float2half(amax / 127.f);
          const float df = __half2float(dh_v), inv = (df > 0.f) ? (1.f / df) : 0.f;
          memcpy(&dh[(base * 16 + mi) * 8 + j], &dh_v, 2);
          for (int c = 0; c < 32; c++) { int qi = (int)lrintf(r32[mi][c] * inv); q[mi][c] = (int8_t)(qi < -127 ? -127 : (qi > 127 ? 127 : qi)); }
        }
        for (int lane = 0; lane < 32; lane++) {
          const int gg = lane >> 2, t4 = lane & 3;
          uint32_t* o = &wq[((base * 8 + j) * 32 + lane) * 4];
          memcpy(&o[0], &q[gg][t4 * 4], 4); memcpy(&o[1], &q[gg][16 + t4 * 4], 4);
          memcpy(&o[2], &q[gg + 8][t4 * 4], 4); memcpy(&o[3], &q[gg + 8][16 + t4 * 4], 4);
        }
      }
    }
  }
  m.p[0] = dev_upload(wq.data(), wq.size() * 4); m.p[1] = dev_upload(dh.data(), dh.size() * 2);
  return m;
}
static Mat q4k_from_bf16_v1(const uint16_t* wp, int N, int K) {
  Mat m{}; m.fmt = F_Q4K; m.N = N; m.K = K;
  const int nt = N / 16, nsb = K / 256, S = K / 16;
  std::vector<uint32_t> qs((size_t)nt * nsb * 4 * 32 * 4, 0);
  std::vector<uint8_t> meta((size_t)nt * nsb * 16 * 16, 0);
  std::vector<uint16_t> dd((size_t)nt * nsb * 16 * 2, 0);
#pragma omp parallel for schedule(static)
  for (int tl = 0; tl < nt; tl++) {
    for (int sb = 0; sb < nsb; sb++) {
      const size_t base = (size_t)tl * nsb + sb;
      float r256[16][256];
      for (int grp = 0; grp < 8; grp++) for (int sp = 0; sp < 2; sp++) {
        const int s = (sb * 8 + grp) * 2 + sp;
        for (int g = 0; g < 8; g++) for (int t4 = 0; t4 < 4; t4++) for (int kh = 0; kh < 2; kh++) for (int rs = 0; rs < 2; rs++) for (int e = 0; e < 2; e++) {
          const uint16_t bits = wp[(((((size_t)tl * S + s) * 8 + g) * 4 + t4) * 2 + kh) * 4 + rs * 2 + e];
          const uint32_t u32 = (uint32_t)bits << 16; float val; memcpy(&val, &u32, 4);
          r256[rs * 8 + g][grp * 32 + sp * 16 + kh * 8 + t4 * 2 + e] = val;
        }
      }
      uint8_t q[16][256];
      for (int mi = 0; mi < 16; mi++) {
        float scf[8], mnf[8], max_sc = 0.f, max_mn = 0.f;
        for (int j = 0; j < 8; j++) {
          float lo = 0.f, hi = 0.f;
          for (int c = 0; c < 32; c++) { float v = r256[mi][j * 32 + c]; if (v < lo) lo = v; if (v > hi) hi = v; }
          mnf[j] = -lo; scf[j] = (hi - lo) * (1.f / 15.f);
          if (scf[j] > max_sc) max_sc = scf[j]; if (mnf[j] > max_mn) max_mn = mnf[j];
        }
        const __half dh_v = __float2half(max_sc / 255.f), dm_v = __float2half(max_mn / 255.f);
        const float df = __half2float(dh_v), dmf = __half2float(dm_v);
        memcpy(&dd[(base * 16 + mi) * 2 + 0], &dh_v, 2); memcpy(&dd[(base * 16 + mi) * 2 + 1], &dm_v, 2);
        for (int j = 0; j < 8; j++) {
          int isc = df > 0.f ? (int)lrintf(scf[j] / df) : 0; isc = isc < 0 ? 0 : (isc > 255 ? 255 : isc);
          int imn = dmf > 0.f ? (int)lrintf(mnf[j] / dmf) : 0; imn = imn < 0 ? 0 : (imn > 255 ? 255 : imn);
          meta[(base * 16 + mi) * 16 + j] = (uint8_t)isc; meta[(base * 16 + mi) * 16 + 8 + j] = (uint8_t)imn;
          const float Af = df * (float)isc, Bf = dmf * (float)imn, inv = Af > 0.f ? (1.f / Af) : 0.f;
          for (int c = 0; c < 32; c++) { int qi = (int)lrintf((r256[mi][j * 32 + c] + Bf) * inv); q[mi][j * 32 + c] = (uint8_t)(qi < 0 ? 0 : (qi > 15 ? 15 : qi)); }
        }
      }
      for (int k = 0; k < 4; k++) for (int lane = 0; lane < 32; lane++) {
        const int gg = lane >> 2, t4 = lane & 3;
        uint32_t* o = &qs[((base * 4 + k) * 32 + lane) * 4];
        auto pack4 = [&](int row, int kh) -> uint32_t {
          uint32_t w = 0;
          for (int i = 0; i < 4; i++) {
            int c0 = (2 * k) * 32 + kh * 16 + t4 * 4 + i, c1 = (2 * k + 1) * 32 + kh * 16 + t4 * 4 + i;
            w |= (uint32_t)((uint8_t)((q[row][c0] & 0xF) | ((q[row][c1] & 0xF) << 4))) << (8 * i);
          }
          return w;
        };
        o[0] = pack4(gg, 0); o[1] = pack4(gg, 1); o[2] = pack4(gg + 8, 0); o[3] = pack4(gg + 8, 1);
      }
    }
  }
  m.p[0] = dev_upload(qs.data(), qs.size() * 4); m.p[1] = dev_upload(meta.data(), meta.size()); m.p[2] = dev_upload(dd.data(), dd.size() * 2);
  return m;
}
__global__ void __launch_bounds__(256) q6k_to_q4k_v1_gpu(
    const uint4* ql, const uint2* qh, const uint4* scp, const half* dp,
    uint32_t* o_qs, uint8_t* o_meta, uint16_t* o_dd, int nsb) {
  const int tile = blockIdx.x, sb = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t base = (size_t)tile * nsb + sb;
  __shared__ float r256[16][256]; __shared__ uint8_t qsh[16][256];
  if (warp == 0) {
    const int g = lane >> 2, t4 = lane & 3;
    const uint4 sG = scp[base * 16 + g], sG8 = scp[base * 16 + g + 8];
    const float dG = __half2float(dp[base * 16 + g]), dG8 = __half2float(dp[base * 16 + g + 8]);
    for (int q4 = 0; q4 < 4; q4++) {
      const uint4 W = ql[(base * 4 + q4) * 32 + lane]; const uint2 H = qh[(base * 4 + q4) * 32 + lane];
      for (int u = 0; u < 4; u++) {
        const int st = q4 * 4 + u;
        for (int rs = 0; rs < 2; rs++) {
          const uint32_t a = rs ? unpack6(u, W.z, W.w, H.y) : unpack6(u, W.x, W.y, H.x);
          const float R = (rs ? dG8 : dG) * (float)(int8_t)sel_byte(rs ? sG8 : sG, st);
          float* dst = &r256[g + 8 * rs][st * 16 + t4 * 4];
          dst[0] = R * (float)(int8_t)(a); dst[1] = R * (float)(int8_t)(a >> 8);
          dst[2] = R * (float)(int8_t)(a >> 16); dst[3] = R * (float)(int8_t)(a >> 24);
        }
      }
    }
  }
  __syncthreads();
  for (int rw = 0; rw < 2; rw++) {
    const int mi = warp * 2 + rw;
    float scf[8], mnf[8], max_sc = 0.f, max_mn = 0.f;
    for (int j = 0; j < 8; j++) {
      float v = r256[mi][j * 32 + lane], lo = fminf(0.f, v), hi = fmaxf(0.f, v);
      for (int off = 16; off > 0; off >>= 1) { lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, off)); hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, off)); }
      mnf[j] = -lo; scf[j] = (hi - lo) * (1.f / 15.f);
      if (scf[j] > max_sc) max_sc = scf[j]; if (mnf[j] > max_mn) max_mn = mnf[j];
    }
    const __half dh_v = __float2half(max_sc * (1.f / 255.f)), dm_v = __float2half(max_mn * (1.f / 255.f));
    const float df = __half2float(dh_v), dmf = __half2float(dm_v);
    if (lane == 0) { o_dd[(base * 16 + mi) * 2 + 0] = *(const uint16_t*)&dh_v; o_dd[(base * 16 + mi) * 2 + 1] = *(const uint16_t*)&dm_v; }
    for (int j = 0; j < 8; j++) {
      int isc = df > 0.f ? __float2int_rn(scf[j] / df) : 0; isc = isc < 0 ? 0 : (isc > 255 ? 255 : isc);
      int imn = dmf > 0.f ? __float2int_rn(mnf[j] / dmf) : 0; imn = imn < 0 ? 0 : (imn > 255 ? 255 : imn);
      if (lane == 0) { o_meta[(base * 16 + mi) * 16 + j] = (uint8_t)isc; o_meta[(base * 16 + mi) * 16 + 8 + j] = (uint8_t)imn; }
      const float Af = df * (float)isc, Bf = dmf * (float)imn, inv = Af > 0.f ? (1.f / Af) : 0.f;
      int qi = __float2int_rn((r256[mi][j * 32 + lane] + Bf) * inv);
      qsh[mi][j * 32 + lane] = (uint8_t)(qi < 0 ? 0 : (qi > 15 ? 15 : qi));
    }
  }
  __syncthreads();
  if (warp < 4) {
    const int k = warp, gg = lane >> 2, t4 = lane & 3;
    uint32_t* o = &o_qs[((base * 4 + k) * 32 + lane) * 4];
    auto pack4 = [&](int row, int kh) -> uint32_t {
      uint32_t w = 0;
      for (int i = 0; i < 4; i++) {
        int c0 = (2 * k) * 32 + kh * 16 + t4 * 4 + i, c1 = (2 * k + 1) * 32 + kh * 16 + t4 * 4 + i;
        w |= (uint32_t)((uint8_t)((qsh[row][c0] & 0xF) | ((qsh[row][c1] & 0xF) << 4))) << (8 * i);
      }
      return w;
    };
    o[0] = pack4(gg, 0); o[1] = pack4(gg, 1); o[2] = pack4(gg + 8, 0); o[3] = pack4(gg + 8, 1);
  }
}
static Mat q4k_from_q6k_v1(const Mat& src) {
  Mat dst{}; dst.fmt = F_Q4K; dst.N = src.N; dst.K = src.K;
  const int nt = src.N / 16, nsb = src.K / 256;
  CK(cudaMalloc(&dst.p[0], (size_t)nt * nsb * 4 * 32 * 4 * sizeof(uint32_t)));
  CK(cudaMalloc(&dst.p[1], (size_t)nt * nsb * 16 * 16));
  CK(cudaMalloc(&dst.p[2], (size_t)nt * nsb * 16 * 2 * sizeof(uint16_t)));
  q6k_to_q4k_v1_gpu<<<dim3(nt, nsb), 256>>>((const uint4*)src.p[0], (const uint2*)src.p[1], (const uint4*)src.p[2], (const half*)src.p[3],
                                            (uint32_t*)dst.p[0], (uint8_t*)dst.p[1], (uint16_t*)dst.p[2], nsb);
  CK(cudaDeviceSynchronize());
  return dst;
}

struct DFLayer { BMat q, k, v, o, gate, up, down; Mat qq, kq, vq, oq, gateq, upq, downq; float *in, *post, *qn, *kn; half *Kc, *Vc, *Kb, *Vb; };
struct DFlash {
  std::vector<DFLayer> L; BMat fc; Mat fcq; Mat draft_head{}; bool draft_head_init = false; bool use_q4 = true;
  float *hnorm, *fnorm;
  float *hc, *kc, *vc, *dq, *dk, *dv, *dx, *dgate, *dup;
  uint16_t *tapb = nullptr, *xb4 = nullptr, *xb12 = nullptr;
  int8_t *dB = nullptr; float2 *dsc = nullptr;
  DCtl* dctl; DCtl* ring[64]; int ri = 0; int* dout;
  int maxctx; float eps = 1e-6f, base = 1e6f; int mask_id = 151669;
  std::map<int, cudaGraphExec_t> ctxg; std::map<int, cudaGraphExec_t> blkgs; cudaGraphExec_t blkg = nullptr;

  void load(const std::string& prefix, int maxctx_) {
    maxctx = maxctx_;
    use_q4 = !getenv("GGUFLASH_DRAFT_BF16");
    FILE* mf = fopen((prefix + ".manifest").c_str(), "r"); if (!mf) { perror("manifest"); exit(1); }
    struct Ent { std::string kind; int N, K; size_t off, nb; };
    std::map<std::string, Ent> ents; char nm[256], kd[8]; int N, K; unsigned long long off, nb;
    while (fscanf(mf, "%255s %7s %d %d %llu %llu", nm, kd, &N, &K, &off, &nb) == 6) ents[nm] = {kd, N, K, (size_t)off, (size_t)nb};
    fclose(mf);
    FILE* bf = fopen((prefix + ".bin").c_str(), "rb"); if (!bf) { perror("bin"); exit(1); }
    auto read_raw = [&](const std::string& name) -> std::vector<char> {
      const Ent& e = ents.at(name); std::vector<char> buf(e.nb);
      fseek(bf, (long)e.off, SEEK_SET); if (fread(buf.data(), 1, e.nb, bf) != e.nb) { fprintf(stderr, "short read %s\n", name.c_str()); exit(1); }
      return buf;
    };
    auto vec = [&](const std::string& name) { auto buf = read_raw(name); return (float*)dev_upload(buf.data(), buf.size()); };
    auto lin_pair = [&](const std::string& name, BMat& bm, Mat& qm) {
      const Ent& e = ents.at(name); auto buf = read_raw(name);
      if (use_q4) {
        if (e.N >= 2048 && e.K >= 2048 && (e.K % 256) == 0) qm = q4k_from_bf16_v1((const uint16_t*)buf.data(), e.N, e.K);
        else qm = q80_from_bf16_v1((const uint16_t*)buf.data(), e.N, e.K);
      } else { bm.N = e.N; bm.K = e.K; bm.w = (uint4*)dev_upload(buf.data(), e.nb); }
    };
    for (int l = 0; l < 5; l++) {
      std::string p = "layers." + std::to_string(l) + ".";
      DFLayer d{};
      lin_pair(p + "self_attn.q_proj.weight", d.q, d.qq); lin_pair(p + "self_attn.k_proj.weight", d.k, d.kq);
      lin_pair(p + "self_attn.v_proj.weight", d.v, d.vq); lin_pair(p + "self_attn.o_proj.weight", d.o, d.oq);
      lin_pair(p + "mlp.gate_proj.weight", d.gate, d.gateq); lin_pair(p + "mlp.up_proj.weight", d.up, d.upq); lin_pair(p + "mlp.down_proj.weight", d.down, d.downq);
      d.in = vec(p + "input_layernorm.weight"); d.post = vec(p + "post_attention_layernorm.weight"); d.qn = vec(p + "self_attn.q_norm.weight"); d.kn = vec(p + "self_attn.k_norm.weight");
      size_t kv = (size_t)8 * maxctx * HD * sizeof(half);
      CK(cudaMalloc(&d.Kc, kv)); CK(cudaMalloc(&d.Vc, kv)); CK(cudaMalloc(&d.Kb, 8 * 16 * HD * 2)); CK(cudaMalloc(&d.Vb, 8 * 16 * HD * 2));
      L.push_back(d);
    }
    lin_pair("fc.weight", fc, fcq); hnorm = vec("hidden_norm.weight"); fnorm = vec("norm.weight");
    fclose(bf);
    CK(cudaMalloc(&hc, MAXR * 4096 * 4)); CK(cudaMalloc(&kc, MAXR * 1024 * 4)); CK(cudaMalloc(&vc, MAXR * 1024 * 4));
    CK(cudaMalloc(&dq, 16 * 4096 * 4)); CK(cudaMalloc(&dk, 16 * 1024 * 4)); CK(cudaMalloc(&dv, 16 * 1024 * 4)); CK(cudaMalloc(&dx, 16 * 4096 * 4));
    CK(cudaMalloc(&dgate, 16 * 12288 * 4)); CK(cudaMalloc(&dup, 16 * 12288 * 4));
    if (use_q4) {
      CK(cudaMalloc(&dB, (size_t)MAXR * 20480)); CK(cudaMemset(dB, 0, (size_t)MAXR * 20480));
      CK(cudaMalloc(&dsc, (size_t)MAXR * (20480 / 32) * sizeof(float2))); CK(cudaMemset(dsc, 0, (size_t)MAXR * (20480 / 32) * sizeof(float2)));
    } else {
      CK(cudaMalloc(&tapb, (size_t)8 * 1280 * 32 * 8)); CK(cudaMalloc(&xb4, (size_t)8 * 256 * 32 * 8)); CK(cudaMalloc(&xb12, (size_t)8 * 768 * 32 * 8));
      CK(cudaMemset(tapb, 0, (size_t)8 * 1280 * 32 * 8)); CK(cudaMemset(xb4, 0, (size_t)8 * 256 * 32 * 8)); CK(cudaMemset(xb12, 0, (size_t)8 * 768 * 32 * 8));
    }
    CK(cudaMalloc(&dctl, sizeof(DCtl))); CK(cudaMalloc(&dout, 16 * 4)); CK(cudaMemset(dctl, 0, sizeof(DCtl)));
    for (int i = 0; i < 64; i++) CK(cudaMallocHost(&ring[i], sizeof(DCtl)));
    CK(cudaDeviceSynchronize());
  }
  void set_ctl(cudaStream_t st, int ctx_pos0, int c, int start, int nctx, int anchor) {
    DCtl* h = ring[ri++ & 63]; h->ctx_pos0 = ctx_pos0; h->c = c; h->start = start; h->nctx = nctx;
    h->tok[0] = anchor; for (int i = 1; i < 16; i++) h->tok[i] = mask_id;
    CK(cudaMemcpyAsync(dctl, h, sizeof(DCtl), cudaMemcpyHostToDevice, st));
  }
  void enqueue_ctx(Engine& e, int cb, cudaStream_t st) {
    if (use_q4) {
      g_kid = 9; launch(tap_q8_v1, dim3(cb, 20480 / 256), 256, st, (const float*)e.b.taps, dB, dsc);
      gemv(cb, dB, dsc, 20480, {mkseg(fcq, hc, 4096, 0)}, st);
      g_kid = 9; launch(rmsnorm_quant<4>, cb, 1024, st, (const float*)hc, (const float*)hnorm, dB, dsc, eps);
      for (int l = 0; l < 5; l++) {
        gemv(cb, dB, dsc, 4096, {mkseg(L[l].kq, kc, 1024, 0), mkseg(L[l].vq, vc, 1024, 0)}, st);
        g_kid = 9; launch(dctx_store, dim3(cb, 16), 128, st, (const float*)kc, (const float*)vc, (const float*)L[l].kn, L[l].Kc, L[l].Vc, (const DCtl*)dctl, maxctx, base, eps);
      }
      return;
    }
    launch(tap_bfrag, dim3(cb, 20), 1024, st, (const float*)e.b.taps, tapb);
    gemvb(cb, tapb, 20480, {bseg(fc, hc, 4096, 0)}, st);
    g_kid = 9; launch(rms_bfrag, cb, 1024, st, (const float*)hc, (const float*)hnorm, xb4, eps);
    for (int l = 0; l < 5; l++) {
      gemvb(cb, xb4, 4096, {bseg(L[l].k, kc, 1024, 0), bseg(L[l].v, vc, 1024, 0)}, st);
      g_kid = 9; launch(dctx_store, dim3(cb, 16), 128, st, (const float*)kc, (const float*)vc, (const float*)L[l].kn, L[l].Kc, L[l].Vc, (const DCtl*)dctl, maxctx, base, eps);
    }
  }
  void enqueue_block(Engine& e, cudaStream_t st, int dspl = NSPL) {
    const Model& m = e.m; const Bufs& b = e.b;
    const Mat& head_use = (draft_head.p[0] != nullptr) ? draft_head : m.head;
    float* skbuf = get_sk_buf(st);
    g_kid = 9; if (m.emb_fmt == F_Q4K) launch(embed_toks_q4k, 16, 256, st, (const uint8_t*)m.emb, (const DCtl*)dctl, dx, 4096); else launch(embed_toks_q6k, 16, 256, st, (const uint8_t*)m.emb, (const DCtl*)dctl, dx, 4096);
    if (use_q4) {
      g_kid = 9; launch(rmsnorm_quant<4>, 16, 1024, st, (const float*)dx, (const float*)L[0].in, dB, dsc, eps);
      for (int l = 0; l < 5; l++) {
        DFLayer& d = L[l];
        gemv(16, dB, dsc, 4096, {mkseg(d.qq, dq, 4096, 0), mkseg(d.kq, dk, 1024, 0), mkseg(d.vq, dv, 1024, 0)}, st);
        g_kid = 9; launch(dblk_qkrope, dim3(16, 48), 128, st, dq, (const float*)dk, (const float*)dv, (const float*)d.qn, (const float*)d.kn, d.Kb, d.Vb, (const DCtl*)dctl, base, eps);
        g_kid = 9; launch(dattn_split, dim3(dspl, 8, 16), 128, st, (const float*)dq, (const half*)d.Kc, (const half*)d.Vc, (const half*)d.Kb, (const half*)d.Vb, b.part, b.ml, (const DCtl*)dctl, maxctx);
        g_kid = 9; launch(dattn_combine_q8, dim3(32, 16), 128, st, (const float*)b.part, (const float*)b.ml, dB, dsc, (const DCtl*)dctl);
        if (skbuf && gemv_sk_raw(16, dB, dsc, 4096, mkseg(d.oq, dx, 4096, 1), 2, skbuf, st, 4)) {
          g_kid = 9; launch(sk_add_rmsnorm_quant<4, 2>, 16, 512, st, dx, (const float*)skbuf, (const float*)d.post, dB, dsc, eps, 16, (float*)nullptr, 0);
        } else {
          gemv(16, dB, dsc, 4096, {mkseg(d.oq, dx, 4096, 1)}, st);
          g_kid = 9; launch(rmsnorm_quant<4>, 16, 1024, st, (const float*)dx, (const float*)d.post, dB, dsc, eps);
        }
        gemv(16, dB, dsc, 4096, {mkseg(d.gateq, dgate, 12288, 0), mkseg(d.upq, dup, 12288, 0)}, st);
        g_kid = 9; launch(silu_quant, dim3(16, 12288 / 128), 128, st, (const float*)dgate, (const float*)dup, dB, dsc, 12288);
        const float* next_nw = (l + 1 < 5) ? L[l + 1].in : fnorm;
        if (skbuf && gemv_sk_raw(16, dB, dsc, 12288, mkseg(d.downq, dx, 4096, 1), 3, skbuf, st, 4)) {
          g_kid = 9; launch(sk_add_rmsnorm_quant<4, 3>, 16, 512, st, dx, (const float*)skbuf, next_nw, (l + 1 < 5) ? dB : b.xB, (l + 1 < 5) ? dsc : b.xsc, eps, 16, (float*)nullptr, 0);
        } else {
          gemv(16, dB, dsc, 12288, {mkseg(d.downq, dx, 4096, 1)}, st);
          g_kid = 9; launch(rmsnorm_quant<4>, 16, 1024, st, (const float*)dx, next_nw, (l + 1 < 5) ? dB : b.xB, (l + 1 < 5) ? dsc : b.xsc, eps);
        }
      }
    } else {
      for (int l = 0; l < 5; l++) {
        DFLayer& d = L[l];
        g_kid = 9; launch(rms_bfrag, 16, 1024, st, (const float*)dx, (const float*)d.in, xb4, eps);
        gemvb(16, xb4, 4096, {bseg(d.q, dq, 4096, 0), bseg(d.k, dk, 1024, 0), bseg(d.v, dv, 1024, 0)}, st);
        g_kid = 9; launch(dblk_qkrope, dim3(16, 48), 128, st, dq, (const float*)dk, (const float*)dv, (const float*)d.qn, (const float*)d.kn, d.Kb, d.Vb, (const DCtl*)dctl, base, eps);
        g_kid = 9; launch(dattn_split, dim3(dspl, 8, 16), 128, st, (const float*)dq, (const half*)d.Kc, (const half*)d.Vc, (const half*)d.Kb, (const half*)d.Vb, b.part, b.ml, (const DCtl*)dctl, maxctx);
        g_kid = 9; launch(dattn_combine_bf, dim3(32, 16), 128, st, (const float*)b.part, (const float*)b.ml, xb4, (const DCtl*)dctl);
        gemvb(16, xb4, 4096, {bseg(d.o, dx, 4096, 1)}, st);
        g_kid = 9; launch(rms_bfrag, 16, 1024, st, (const float*)dx, (const float*)d.post, xb4, eps);
        gemvb(16, xb4, 4096, {bseg(d.gate, dgate, 12288, 0), bseg(d.up, dup, 12288, 0)}, st);
        g_kid = 9; launch(silu_bfrag, dim3(16, 96), 128, st, (const float*)dgate, (const float*)dup, xb12);
        gemvb(16, xb12, 12288, {bseg(d.down, dx, 4096, 1)}, st);
      }
      g_kid = 1; launch(rmsnorm_quant<4>, 16, 1024, st, (const float*)dx, (const float*)fnorm, b.xB, b.xsc, eps);
    }
    gemv(16, b.xB, b.xsc, 4096, {mkseg(head_use, b.logits, m.V, 0)}, st);
    g_kid = 7; launch(argmax1, dim3(16, NB), 256, st, (const float*)b.logits, m.V, b.pb, NB);
    g_kid = 8; launch(argmax2, 16, 32, st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0);
    g_kid = 9; launch(dflash_finish, 1, 32, st, (const int*)b.out, b.ctl, dout);
  }
  cudaGraphExec_t make(std::function<void()> fn, cudaStream_t st) {
    cudaGraph_t gr; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal)); fn();
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr)); return ex;
  }
  void ctx_update(Engine& e, int ctx_pos0, int c) {
    set_ctl(e.st, ctx_pos0, c, 0, 0, 0);
    int cb = bucket(c);
    if (!ctxg.count(cb)) ctxg[cb] = make([&] { enqueue_ctx(e, cb, e.st); }, e.st);
    CK(cudaGraphLaunch(ctxg[cb], e.st));
  }
  void run_block(Engine& e, int start, int anchor) {
    if (!draft_head_init) {
      draft_head_init = true;
      if (use_q4 && !getenv("GGUFLASH_DRAFT_NOQ4HEAD") && e.m.head.fmt == F_Q6K && (e.m.head.K % 256) == 0 && (e.m.head.N % 16) == 0) {
        draft_head = q4k_from_q6k_v1(e.m.head);
      }
    }
    if (!blkg) { blkgs.clear(); blkg = (cudaGraphExec_t)1; }
    const int dspl = nspl_for(start + 16);
    set_ctl(e.st, 0, 0, start, start, anchor);
    if (!blkgs.count(dspl)) blkgs[dspl] = make([&] { enqueue_block(e, e.st, dspl); }, e.st);
    CK(cudaGraphLaunch(blkgs[dspl], e.st));
  }
};


// ================================================================== large-batch prefill (Qwen3-8B): dequantize each matrix to fp16, cuBLAS GEMMs, flash attention
struct PF8 {
  int RB = 1024; cublasHandle_t cb;
  half *W, *xh, *ah, *fh; float *x, *q, *k, *v, *g1, *g2, *taps; int* toks;
  void init(int rb) {
    RB = rb; CB(cublasCreate(&cb)); const size_t R = RB;
    auto F = [&](float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); };
    auto H = [&](half** p, size_t n) { CK(cudaMalloc(p, n * 2)); CK(cudaMemset(*p, 0, n * 2)); };
    H(&W, (size_t)12288 * 4096); H(&xh, R * 4096); H(&ah, R * 4096); H(&fh, R * 12288);
    F(&x, R * 4096); F(&q, R * 4096); F(&k, R * 1024); F(&v, R * 1024); F(&g1, R * 12288); F(&g2, R * 12288); F(&taps, R * 20480); CK(cudaMalloc(&toks, R * 4)); CK(cudaDeviceSynchronize());
  }
  void gemm(Engine& e, const Mat& m, const half* X, float* Y, int ldo, int R, bool add) {
    dequant_half(m, W, e.st); const float one = 1.f, zero = 0.f;
    CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.N, R, m.K, &one, W, CUDA_R_16F, m.K, X, CUDA_R_16F, m.K, add ? &one : &zero, Y, CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  void forward(Engine& e, int seq, int pos0, const int* th, int R) {
    const Model& m = e.m; const int saved_pdl = g_pdl; g_pdl = 0;
    CB(cublasSetStream(cb, e.st));
    CK(cudaMemcpyAsync(toks, th, (size_t)R * 4, cudaMemcpyHostToDevice, e.st)); e.ctl_rows(seq, pos0, R);
    if (m.emb_fmt == F_Q4K) launch(embed_q4k_tok, R, 256, e.st, (const uint8_t*)m.emb, (const int*)toks, x, 4096); else launch(embed_q6k_tok, R, 256, e.st, (const uint8_t*)m.emb, (const int*)toks, x, 4096);
    for (int l = 0; l < m.L; l++) {
      const Layer& L = m.layers[l];
      launch(rms_half4, R, 1024, e.st, (const float*)x, (const float*)L.an, xh, m.eps);
      gemm(e, L.q, xh, q, 4096, R, false); gemm(e, L.k, xh, k, 1024, R, false); gemm(e, L.v, xh, v, 1024, R, false);
      if (m.kvq8) launch(qkrope_q8<Ctl>, dim3(R, 48), 128, e.st, q, (const float*)k, (const float*)v, (const float*)L.qn, (const float*)L.kn, (int8_t*)L.Kc, (int8_t*)L.Vc, L.Ksc, L.Vsc, (const Ctl*)e.b.ctl, m.ka(), m.base, m.eps, m.NH, m.NKV); else launch(qkrope_kernel<Ctl>, dim3(R, 48), 128, e.st, q, (const float*)k, (const float*)v, (const float*)L.qn, (const float*)L.kn, L.Kc, L.Vc, (const Ctl*)e.b.ctl, m.ka(), m.base, m.eps, m.NH, m.NKV);
      if (m.kvq8) attn_flash8<true><<<dim3((R + 15) / 16, 8), 128, 2 * 32 * 136 * 2, e.st>>>((const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, ah, seq, pos0, R, m.ka()); else attn_flash8<false><<<dim3((R + 15) / 16, 8), 128, 2 * 32 * 136 * 2, e.st>>>((const float*)q, L.Kc, L.Vc, (const float*)L.Ksc, (const float*)L.Vsc, ah, seq, pos0, R, m.ka());
      gemm(e, L.o, ah, x, 4096, R, true);
      launch(rms_half4, R, 1024, e.st, (const float*)x, (const float*)L.fn, xh, m.eps);
      gemm(e, L.gate, xh, g1, 12288, R, false); gemm(e, L.up, xh, g2, 12288, R, false);
      launch(silu_half12, dim3(R, 48), 256, e.st, (const float*)g1, (const float*)g2, fh);
      gemm(e, L.down, fh, x, 4096, R, true);
      if (g_taps) { static const int tl[5] = {1, 9, 17, 25, 33}; for (int t = 0; t < 5; t++) if (l == tl[t]) launch(copy_tap, R, 1024, e.st, (const float*)x, taps, t); }
    }
    g_pdl = saved_pdl;
  }
  int head_token(Engine& e, int seq, int R, int pos0) {
    const Model& m = e.m; const Bufs& b = e.b; const int saved_pdl = g_pdl; g_pdl = 0;
    launch(copy_row4096, 1, 1024, e.st, (const float*)x, R - 1, b.x); e.ctl_rows(seq, pos0 + R - 1, 1);
    launch(rmsnorm_quant<4>, 1, 1024, e.st, (const float*)b.x, (const float*)m.onorm, b.xB, b.xsc, m.eps);
    gemv(1, b.xB, b.xsc, 4096, {mkseg(m.head, b.logits, m.V, 0)}, e.st);
    if (b.sp) launch(sample_rows<Ctl>, 1, 1024, e.st, (const float*)b.logits, m.V, (size_t)m.V, (const SParams*)b.sp, b.ctl, b.out, b.hist, 0, 0);
    else { launch(argmax1, dim3(1, NB), 256, e.st, (const float*)b.logits, m.V, b.pb, NB); launch(argmax2, 1, 32, e.st, (const Best*)b.pb, NB, b.out, b.ctl, b.hist, 0); }
    int out; CK(cudaMemcpyAsync(&out, b.out, 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st)); g_pdl = saved_pdl; return out;
  }
};

