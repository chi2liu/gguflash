#pragma once
struct BMat { int N = 0, K = 0; uint4* w = nullptr; };
static BSeg bseg(const BMat& m, float* out, int ldo, int mode) { BSeg b; b.N = m.N; b.block0 = 0; b.ldo = ldo; b.mode = mode; b.w = m.w; b.out = out; return b; }
static void gemvb(int R, const uint16_t* xb, int K, std::vector<BSeg> segs, cudaStream_t st) {
  BArgs a; a.xb = xb; a.K = K; a.R = R; a.nseg = (int)segs.size();
  int blk = 0;
  for (size_t i = 0; i < segs.size(); i++) { segs[i].block0 = blk; blk += segs[i].N / 16; a.seg[i] = segs[i]; }
  g_kid = 9;
  const bool deep = K >= 12288;
  if (deep) {
    if (R <= 8) launch(gemv_bf16<1, 16>, blk, 512, st, a); else if (R <= 16) launch(gemv_bf16<2, 16>, blk, 512, st, a);
    else if (R <= 32) launch(gemv_bf16<4, 16>, blk, 512, st, a); else launch(gemv_bf16<8, 16>, blk, 512, st, a);
  } else {
    if (R <= 8) launch(gemv_bf16<1, 8>, blk, 256, st, a); else if (R <= 16) launch(gemv_bf16<2, 8>, blk, 256, st, a);
    else if (R <= 32) launch(gemv_bf16<4, 8>, blk, 256, st, a); else launch(gemv_bf16<8, 8>, blk, 256, st, a);
  }
}

// repack a GGUF BF16 / F16 / F32 matrix [K, N] into BMat mma.m16n8k16 fragment order
static BMat repack_bf16(const Gguf& g, const std::string& name, int row0 = 0, int nrows = -1, int pad_rows = 0) {
  const Tensor& t = g.tensors.at(name);
  const int K = (int)t.dims[0], Ntot = (int)t.dims[1];
  if (nrows < 0) nrows = Ntot - row0;
  const int N = pad_rows > 0 ? pad_rows : nrows;
  if ((K % 64) != 0 || (N % 16) != 0) { fprintf(stderr, "repack_bf16 bad shape %s K=%d N=%d\n", name.c_str(), K, N); exit(1); }
  std::vector<uint16_t> raw((size_t)N * K, 0);
  const uint8_t* src = g.tdata(t);
  if (t.type == 30) {
    memcpy(raw.data(), (const uint16_t*)src + (size_t)row0 * K, (size_t)nrows * K * 2);
  } else if (t.type == 0) {
    const float* p = (const float*)src + (size_t)row0 * K;
    for (size_t i = 0; i < (size_t)nrows * K; i++) {
      uint32_t u; memcpy(&u, &p[i], 4);
      if ((u & 0x7fffffffu) <= 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
      raw[i] = (uint16_t)(u >> 16);
    }
  } else if (t.type == 1) {
    const uint16_t* p = (const uint16_t*)src + (size_t)row0 * K;
    for (size_t i = 0; i < (size_t)nrows * K; i++) {
      const float f = gguf_fp16_to_f32(p[i]); uint32_t u; memcpy(&u, &f, 4);
      if ((u & 0x7fffffffu) <= 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
      raw[i] = (uint16_t)(u >> 16);
    }
  } else { fprintf(stderr, "repack_bf16 unsupported type %d for %s\n", t.type, name.c_str()); exit(1); }
  const int nt = N / 16, S = K / 16;
  std::vector<uint16_t> w((size_t)N * K);
#pragma omp parallel for
  for (int tl = 0; tl < nt; tl++) for (int s = 0; s < S; s++) for (int gg = 0; gg < 8; gg++)
    for (int t4 = 0; t4 < 4; t4++) for (int kh = 0; kh < 2; kh++) for (int rs = 0; rs < 2; rs++) for (int e = 0; e < 2; e++) {
      const int mi = tl * 16 + rs * 8 + gg, col = s * 16 + kh * 8 + t4 * 2 + e;
      w[(((((size_t)tl * S + s) * 8 + gg) * 4 + t4) * 2 + kh) * 4 + rs * 2 + e] = raw[(size_t)mi * K + col];
    }
  BMat b; b.N = N; b.K = K; b.w = (uint4*)dev_upload(w.data(), w.size() * 2);
  return b;
}
