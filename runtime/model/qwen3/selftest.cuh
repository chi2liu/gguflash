#pragma once
// ------------------------------------------------------------------ tests
static void cpu_deq_row(const Gguf& g, const std::string& name, int row, std::vector<float>& y) {
  const Tensor& t = g.tensors.at(name); int K = (int)t.dims[0];
  const uint8_t* src = g.base + g.data_start + t.off; y.assign(K, 0.f);
  int by, el; type_geom(t.type, by, el); const size_t nb = K / el;
  const uint8_t* rowp = src + (size_t)row * nb * by;
  auto sm = [](int j, const uint8_t* q, int& sc, int& mn) { if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; } else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); } };
  for (size_t bi = 0; bi < nb; bi++) {
    const uint8_t* b = rowp + bi * by; float* o = &y[bi * el];
    auto h = [&](const uint8_t* p) { uint16_t u; memcpy(&u, p, 2); return __half2float(__ushort_as_half(u)); };
    if (t.type == 12) {
      float d = h(b), dm = h(b + 2);
      for (int j = 0; j < 8; j++) { int sc, m; sm(j, b + 4, sc, m); int k = j >> 1, hi = j & 1;
        for (int l = 0; l < 32; l++) { uint8_t by_ = b[16 + k * 32 + l]; o[j * 32 + l] = d * sc * (hi ? by_ >> 4 : by_ & 15) - dm * m; } }
    } else if (t.type == 13) {
      float d = h(b), dm = h(b + 2); const uint8_t *qh = b + 16, *ql = b + 48; uint8_t u1 = 1, u2 = 2; int is = 0;
      for (int j = 0; j < 256; j += 64) { int sc, m; sm(is, b + 4, sc, m); float d1 = d * sc, m1 = dm * m; sm(is + 1, b + 4, sc, m); float d2 = d * sc, m2 = dm * m;
        for (int l = 0; l < 32; l++) o[j + l] = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; l++) o[j + 32 + l] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32; is += 2; u1 <<= 2; u2 <<= 2; }
    } else if (t.type == 14) {
      const int8_t* sc = (const int8_t*)(b + 192); float d = h(b + 208);
      for (int e = 0; e < 256; e++) o[e] = d * sc[e / 16] * (v6(b, e) - 32);
    } else if (t.type == 8) {
      float d = h(b); for (int j = 0; j < 32; j++) o[j] = d * (int8_t)b[2 + j];
    } else if (t.type == 20) {
      float d = h(b); for (int j = 0; j < 16; j++) { o[j] = d * KV_IQ4NL[b[2 + j] & 15]; o[j + 16] = d * KV_IQ4NL[b[2 + j] >> 4]; }
    } else if (t.type == 23) {
      float d = h(b); uint16_t sh; memcpy(&sh, b + 2, 2); const uint8_t* sl = b + 4; const uint8_t* qs = b + 8;
      for (int ib = 0; ib < 8; ib++) { int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4); float dl = d * (ls - 32);
        for (int j = 0; j < 16; j++) { o[ib * 32 + j] = dl * KV_IQ4NL[qs[16 * ib + j] & 15]; o[ib * 32 + j + 16] = dl * KV_IQ4NL[qs[16 * ib + j] >> 4]; } }
    } else if (t.type == 11) {
      float d_all = h(b + 108); const uint8_t *hm = b, *q = b + 32; uint32_t aux[4]; memcpy(aux, b + 96, 12); uint32_t tmp = aux[2];
      aux[2] = ((aux[0] >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4); aux[3] = ((aux[1] >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);
      aux[0] = (aux[0] & 0x0f0f0f0f) | (((tmp >> 0) & 0x03030303) << 4); aux[1] = (aux[1] & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);
      const int8_t* scales = (const int8_t*)aux; int is = 0, e = 0; uint8_t m = 1;
      for (int n = 0; n < 256; n += 128) { int shift = 0;
        for (int j = 0; j < 4; j++) { for (int half = 0; half < 2; half++) { float dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; l++) o[e++] = dl * ((int)(int8_t)((q[l + 16 * half] >> shift) & 3) - ((hm[l + 16 * half] & m) ? 0 : 4)); }
          shift += 2; m <<= 1; }
        q += 32; }
    } else if (t.type == 21) {
      float d = h(b); const uint8_t *qs = b + 2, *qh = b + 66, *signs = b + 74, *scales = b + 106; static const uint8_t km[8] = {1, 2, 4, 8, 16, 32, 64, 128}; int e = 0;
      for (int ib32 = 0; ib32 < 8; ib32 += 2) { float db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xf)), db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4));
        for (int half = 0; half < 2; half++) { float db = half ? db2 : db1;
          for (int l = 0; l < 4; l++) { const uint8_t* g1 = (const uint8_t*)(IQ3S_GRID + (qs[2 * l] | ((qh[half] << (8 - 2 * l)) & 256))); const uint8_t* g2 = (const uint8_t*)(IQ3S_GRID + (qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256)));
            for (int j = 0; j < 4; j++) { o[e + j] = db * g1[j] * ((signs[l] & km[j]) ? -1.f : 1.f); o[e + j + 4] = db * g2[j] * ((signs[l] & km[j + 4]) ? -1.f : 1.f); } e += 8; }
          qs += 8; signs += 4; }
        qh += 2; }
    }
  }
}
__global__ void quant_rows_k(const float* x, int K, int8_t* xB, float2* xsc) {
  const int r = blockIdx.x, gi = blockIdx.y, lane = threadIdx.x;
  quant_store(x[(size_t)r * K + gi * 32 + lane], r, gi, K / 32, xB, xsc, lane);
}

static void selftest_deq(const Gguf& g, const std::string& nm) {
  Mat mm = repack(g, nm); half* d; CK(cudaMalloc(&d, (size_t)mm.N * mm.K * 2)); dequant_half(mm, d, 0); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<half> h((size_t)mm.N * mm.K); CK(cudaMemcpy(h.data(), d, h.size() * 2, cudaMemcpyDeviceToHost));
  double maxe = 0, maxv = 0; std::vector<float> w; int rows[] = {0, 1, 7, 8, 15, 16, 63, 64, mm.N / 2, mm.N - 1};
  for (int row : rows) { if (row >= mm.N) continue; cpu_deq_row(g, nm, row, w);
    for (int k = 0; k < mm.K; k++) { double r = w[k], x = __half2float(h[(size_t)row * mm.K + k]); maxe = std::max(maxe, fabs(r - x) / std::max(1e-2, fabs(r))); maxv = std::max(maxv, fabs(r)); } }
  printf("dequant fmt %d %-28s N %6d K %5d: max rel err %.2e (max |w| %.3f)  %s\n", mm.fmt, nm.c_str(), mm.N, mm.K, maxe, maxv, maxe < 2e-3 ? "OK" : "FAIL");
  CK(cudaFree(d));
}
static void selftest(const Gguf& g, Engine* e, int R, std::vector<std::string> names = {}) {
  cudaStream_t st = e ? e->st : 0;
  if (names.empty()) names = {"blk.0.attn_q.weight", "blk.0.attn_v.weight", "blk.0.ffn_down.weight", "blk.1.ffn_down.weight", "blk.0.ffn_gate.weight", "output.weight"};
  for (const std::string& nms : names) {
    const char* nm = nms.c_str();
    Mat mm = repack(g, nm); int K = mm.K, N = mm.N;
    std::vector<float> x((size_t)R * K); srand(5); for (auto& v : x) v = ((rand() % 2001) - 1000) / 500.f;
    float* dx = (float*)dev_upload(x.data(), x.size() * 4);
    int8_t* xB; float2* xsc; CK(cudaMalloc(&xB, MAXR * (size_t)K)); CK(cudaMalloc(&xsc, (MAXR / 8) * (size_t)(K / 32) * 8 * sizeof(float2)));
    CK(cudaMemset(xB, 0, MAXR * (size_t)K)); CK(cudaMemset(xsc, 0, (MAXR / 8) * (size_t)(K / 32) * 8 * sizeof(float2))); CK(cudaDeviceSynchronize());
    quant_rows_k<<<dim3(R, K / 32), 32, 0, st>>>(dx, K, xB, xsc);
    float* dout; CK(cudaMalloc(&dout, (size_t)R * N * 4));
    gemv(R, xB, xsc, K, {mkseg(mm, dout, N, 0)}, st); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
    std::vector<float> o((size_t)R * N); CK(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
    double maxerr = 0, maxref = 0; std::vector<float> w;
    int rows[] = {0, 1, 7, 8, 15, 16, 63, 64, N / 2, N - 1};
    for (int row : rows) {
      if (row >= N) continue;
      cpu_deq_row(g, nm, row, w);
      for (int r = 0; r < R; r++) {
        double rf = 0; for (int i = 0; i < K; i++) rf += (double)w[i] * x[(size_t)r * K + i];
        double er = fabs(rf - o[(size_t)r * N + row]);
        if (er > 0.05 * std::max(1.0, fabs(rf)) && getenv("GGUFLASH_DBG")) printf("  bad r=%d row=%d gpu=%.4f ref=%.4f\n", r, row, o[(size_t)r * N + row], rf);
        maxerr = std::max(maxerr, er); maxref = std::max(maxref, fabs(rf));
      }
    }
    printf("selftest R=%2d %-24s fmt %d N %6d K %5d: max|gpu-ref| %.3e (ref magnitude %.2f)  %s\n", R, nm, mm.fmt, N, K, maxerr, maxref, maxerr < 0.05 * std::max(1.0, maxref) ? "OK" : "FAIL");
  }
}

