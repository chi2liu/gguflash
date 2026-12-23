#pragma once
// ------------------------------------------------------------------ host: GGUF
struct Tensor { std::string name; int type; std::vector<uint64_t> dims; uint64_t off; };
struct Gguf {
  uint8_t* base = nullptr; size_t size = 0;
  std::map<std::string, std::string> sval; std::map<std::string, double> nval; std::map<std::string, std::vector<int>> aval;
  std::map<std::string, Tensor> tensors; size_t data_start = 0;
};
struct Rd { const uint8_t* p; template <class T> T get() { T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
  std::string str() { uint64_t n = get<uint64_t>(); std::string s((const char*)p, n); p += n; return s; } };
static void skip_val(Rd& r, uint32_t t) {
  switch (t) {
    case 0: case 1: case 7: r.p += 1; break;
    case 2: case 3: r.p += 2; break;
    case 4: case 5: case 6: r.p += 4; break;
    case 10: case 11: case 12: r.p += 8; break;
    case 8: r.str(); break;
    case 9: { uint32_t et = r.get<uint32_t>(); uint64_t n = r.get<uint64_t>(); for (uint64_t i = 0; i < n; i++) skip_val(r, et); break; }
  }
}
static Gguf load_gguf(const char* path) {
  Gguf g;
  int fd = open(path, O_RDONLY); if (fd < 0) { perror("open"); exit(1); }
  struct stat st; fstat(fd, &st); g.size = st.st_size;
  g.base = (uint8_t*)mmap(nullptr, g.size, PROT_READ, MAP_PRIVATE, fd, 0);
  Rd r{g.base};
  r.get<uint32_t>(); r.get<uint32_t>();
  uint64_t nt = r.get<uint64_t>(), nk = r.get<uint64_t>();
  uint64_t align = 32;
  for (uint64_t i = 0; i < nk; i++) {
    std::string k = r.str(); uint32_t t = r.get<uint32_t>();
    if (t == 8) g.sval[k] = r.str();
    else if (t == 4) g.nval[k] = r.get<uint32_t>();
    else if (t == 5) g.nval[k] = r.get<int32_t>();
    else if (t == 6) g.nval[k] = r.get<float>();
    else if (t == 7) g.nval[k] = r.get<uint8_t>();
    else if (t == 10) g.nval[k] = (double)r.get<uint64_t>();
    else if (t == 9) {
      uint32_t et = r.get<uint32_t>(); uint64_t n = r.get<uint64_t>();
      g.nval[k + ".len"] = (double)n;
      if ((et == 4 || et == 5 || et == 7) && n <= 4096) {
        std::vector<int> av(n);
        for (uint64_t j = 0; j < n; j++) av[j] = et == 7 ? (int)r.get<uint8_t>() : (int)r.get<int32_t>();
        g.aval[k] = std::move(av);
      } else { for (uint64_t j = 0; j < n; j++) skip_val(r, et); }
    }
    else skip_val(r, t);
    if (k == "general.alignment") align = (uint64_t)g.nval[k];
  }
  for (uint64_t i = 0; i < nt; i++) {
    Tensor t; t.name = r.str(); uint32_t nd = r.get<uint32_t>();
    for (uint32_t d = 0; d < nd; d++) t.dims.push_back(r.get<uint64_t>());
    t.type = r.get<uint32_t>(); t.off = r.get<uint64_t>();
    g.tensors[t.name] = t;
  }
  g.data_start = ((size_t)(r.p - g.base) + align - 1) / align * align;
  return g;
}
static std::vector<size_t> g_upsz;   // sizes of every dev_upload (the MoE loader derives per-expert strides from them)
static void* dev_upload(const void* h, size_t n) { g_upsz.push_back(n); void* d; CK(cudaMalloc(&d, n)); CK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)); return d; }

struct Mat { int fmt = 0, N = 0, K = 0; void* p[4] = {0, 0, 0, 0}; };

static inline int v6(const uint8_t* b, int e) {   // 6-bit unsigned value of element e (0..255) of a native Q6_K block
  const int n = e >> 7, w = e & 127, q = w >> 5, l = w & 31;
  const uint8_t* ql = b + n * 64; const uint8_t* qh = b + 128 + n * 32;
  switch (q) {
    case 0: return (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
    case 1: return (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
    case 2: return (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
    default: return (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
  }
}

// repack to lane-ordered tiles of 16 rows
struct TypeRef { int type; };
static Mat repack_native(int type, const uint8_t* src, int N, int K, const char* name) {
  Mat m; m.K = K; m.N = N;
  if (m.N % 16 || m.K % 256) { fprintf(stderr, "bad shape %s\n", name); exit(1); }
  const int nsb = m.K / 256, nt = m.N / 16;
  if (type == 12) {
    m.fmt = F_Q4K;
    std::vector<uint32_t> qs((size_t)nt * nsb * 4 * 32 * 4);
    std::vector<uint8_t> meta((size_t)nt * nsb * 16 * 16), dd((size_t)nt * nsb * 16 * 4);
#pragma omp parallel for
    for (int tl = 0; tl < nt; tl++) for (int sb = 0; sb < nsb; sb++) {
      const size_t base = (size_t)tl * nsb + sb;
      for (int mi = 0; mi < 16; mi++) {
        const uint8_t* b = src + ((size_t)(tl * 16 + mi) * nsb + sb) * 144;
        memcpy(&dd[(base * 16 + mi) * 4], b, 4);
        for (int j = 0; j < 8; j++) { int sc, mn;
          const uint8_t* q = b + 4;
          if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; } else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
          meta[(base * 16 + mi) * 16 + j] = (uint8_t)sc; meta[(base * 16 + mi) * 16 + 8 + j] = (uint8_t)mn;
        }
      }
      for (int k = 0; k < 4; k++) for (int lane = 0; lane < 32; lane++) {
        int gg = lane >> 2, t4 = lane & 3;
        const uint8_t* bg = src + ((size_t)(tl * 16 + gg) * nsb + sb) * 144 + 16;
        const uint8_t* bg8 = src + ((size_t)(tl * 16 + gg + 8) * nsb + sb) * 144 + 16;
        uint32_t* o = &qs[((base * 4 + k) * 32 + lane) * 4];
        memcpy(&o[0], bg + k * 32 + t4 * 4, 4); memcpy(&o[1], bg + k * 32 + 16 + t4 * 4, 4);
        memcpy(&o[2], bg8 + k * 32 + t4 * 4, 4); memcpy(&o[3], bg8 + k * 32 + 16 + t4 * 4, 4);
      }
    }
    m.p[0] = dev_upload(qs.data(), qs.size() * 4); m.p[1] = dev_upload(meta.data(), meta.size()); m.p[2] = dev_upload(dd.data(), dd.size());
  } else if (type == 14) {
    m.fmt = F_Q6K;
    std::vector<uint32_t> ql((size_t)nt * nsb * 4 * 32 * 4), qh((size_t)nt * nsb * 4 * 32 * 2);
    std::vector<uint8_t> sc((size_t)nt * nsb * 16 * 16); std::vector<uint16_t> dd((size_t)nt * nsb * 16);
#pragma omp parallel for
    for (int tl = 0; tl < nt; tl++) for (int sb = 0; sb < nsb; sb++) {
      const size_t base = (size_t)tl * nsb + sb;
      for (int mi = 0; mi < 16; mi++) {
        const uint8_t* b = src + ((size_t)(tl * 16 + mi) * nsb + sb) * 210;
        memcpy(&sc[(base * 16 + mi) * 16], b + 192, 16); memcpy(&dd[base * 16 + mi], b + 208, 2);
      }
      for (int q4 = 0; q4 < 4; q4++) for (int lane = 0; lane < 32; lane++) {
        int gg = lane >> 2, t4 = lane & 3;
        for (int rs = 0; rs < 2; rs++) {
          const uint8_t* b = src + ((size_t)(tl * 16 + gg + 8 * rs) * nsb + sb) * 210;
          uint32_t Wa = 0, Wb = 0, H = 0;
          for (int i = 0; i < 4; i++) {
            int v[4];
            for (int u = 0; u < 4; u++) v[u] = v6(b, (q4 * 4 + u) * 16 + t4 * 4 + i);
            Wa |= (uint32_t)((v[0] & 0xF) | ((v[1] & 0xF) << 4)) << (8 * i);
            Wb |= (uint32_t)((v[2] & 0xF) | ((v[3] & 0xF) << 4)) << (8 * i);
            H |= (uint32_t)((v[0] >> 4) | ((v[1] >> 4) << 2) | ((v[2] >> 4) << 4) | ((v[3] >> 4) << 6)) << (8 * i);
          }
          ql[((base * 4 + q4) * 32 + lane) * 4 + rs * 2] = Wa; ql[((base * 4 + q4) * 32 + lane) * 4 + rs * 2 + 1] = Wb;
          qh[((base * 4 + q4) * 32 + lane) * 2 + rs] = H;
        }
      }
    }
    m.p[0] = dev_upload(ql.data(), ql.size() * 4); m.p[1] = dev_upload(qh.data(), qh.size() * 4);
    m.p[2] = dev_upload(sc.data(), sc.size()); m.p[3] = dev_upload(dd.data(), dd.size() * 2);
  } else if (type == 13) {     // Q5_K: Q4_K layout + a 5th-bit plane
    m.fmt = F_Q5K;
    std::vector<uint32_t> qs((size_t)nt * nsb * 4 * 32 * 4), qhp((size_t)nt * nsb * 4 * 32);
    std::vector<uint8_t> meta((size_t)nt * nsb * 16 * 16), dd((size_t)nt * nsb * 16 * 4);
#pragma omp parallel for
    for (int tl = 0; tl < nt; tl++) for (int sb = 0; sb < nsb; sb++) {
      const size_t base = (size_t)tl * nsb + sb;
      for (int mi = 0; mi < 16; mi++) {
        const uint8_t* b = src + ((size_t)(tl * 16 + mi) * nsb + sb) * 176;
        memcpy(&dd[(base * 16 + mi) * 4], b, 4);
        for (int j = 0; j < 8; j++) {
          int sc, mn; const uint8_t* q = b + 4;
          if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; } else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
          meta[(base * 16 + mi) * 16 + j] = (uint8_t)sc; meta[(base * 16 + mi) * 16 + 8 + j] = (uint8_t)mn;
        }
      }
      for (int k = 0; k < 4; k++) for (int lane = 0; lane < 32; lane++) {
        int gg = lane >> 2, t4 = lane & 3;
        const uint8_t* bg = src + ((size_t)(tl * 16 + gg) * nsb + sb) * 176;
        const uint8_t* bg8 = src + ((size_t)(tl * 16 + gg + 8) * nsb + sb) * 176;
        uint32_t* o = &qs[((base * 4 + k) * 32 + lane) * 4];
        memcpy(&o[0], bg + 48 + k * 32 + t4 * 4, 4); memcpy(&o[1], bg + 48 + k * 32 + 16 + t4 * 4, 4);
        memcpy(&o[2], bg8 + 48 + k * 32 + t4 * 4, 4); memcpy(&o[3], bg8 + 48 + k * 32 + 16 + t4 * 4, 4);
        uint32_t bits = 0;
        for (int hl = 0; hl < 2; hl++) for (int rs = 0; rs < 2; rs++) for (int kh = 0; kh < 2; kh++) {
          const uint8_t* qhn = (rs ? bg8 : bg) + 16; uint32_t nib = 0;
          for (int i = 0; i < 4; i++) nib |= (uint32_t)((qhn[kh * 16 + t4 * 4 + i] >> (2 * k + hl)) & 1) << i;
          bits |= nib << (4 * ((hl * 2 + rs) * 2 + kh));
        }
        qhp[(base * 4 + k) * 32 + lane] = bits;
      }
    }
    m.p[0] = dev_upload(qs.data(), qs.size() * 4); m.p[1] = dev_upload(meta.data(), meta.size()); m.p[2] = dev_upload(dd.data(), dd.size()); m.p[3] = dev_upload(qhp.data(), qhp.size() * 4);
  } else if (type == 8) {      // Q8_0: int8 fragments + per-(row, 32-group) scale
    m.fmt = F_Q80;
    std::vector<uint32_t> wq((size_t)nt * nsb * 8 * 32 * 4); std::vector<uint16_t> dh((size_t)nt * nsb * 16 * 8);
#pragma omp parallel for
    for (int tl = 0; tl < nt; tl++) for (int sb = 0; sb < nsb; sb++) {
      const size_t base = (size_t)tl * nsb + sb;
      for (int mi = 0; mi < 16; mi++) for (int j = 0; j < 8; j++)
        memcpy(&dh[(base * 16 + mi) * 8 + j], src + ((size_t)(tl * 16 + mi) * nsb * 8 + sb * 8 + j) * 34, 2);
      for (int j = 0; j < 8; j++) for (int lane = 0; lane < 32; lane++) {
        int gg = lane >> 2, t4 = lane & 3;
        const uint8_t* bg = src + ((size_t)(tl * 16 + gg) * nsb * 8 + sb * 8 + j) * 34 + 2;
        const uint8_t* bg8 = src + ((size_t)(tl * 16 + gg + 8) * nsb * 8 + sb * 8 + j) * 34 + 2;
        uint32_t* o = &wq[((base * 8 + j) * 32 + lane) * 4];
        memcpy(&o[0], bg + t4 * 4, 4); memcpy(&o[1], bg + 16 + t4 * 4, 4); memcpy(&o[2], bg8 + t4 * 4, 4); memcpy(&o[3], bg8 + 16 + t4 * 4, 4);
      }
    }
    m.p[0] = dev_upload(wq.data(), wq.size() * 4); m.p[1] = dev_upload(dh.data(), dh.size() * 2);
  } else if (type == 23) {     // IQ4_XS: 4-bit codes (table lookup in-kernel) + per-32 integer scale
    m.fmt = F_IQ4XS;
    std::vector<uint32_t> qs((size_t)nt * nsb * 4 * 32 * 4); std::vector<int8_t> sc((size_t)nt * nsb * 16 * 8); std::vector<uint16_t> dh((size_t)nt * nsb * 16);
#pragma omp parallel for
    for (int tl = 0; tl < nt; tl++) for (int sb = 0; sb < nsb; sb++) {
      const size_t base = (size_t)tl * nsb + sb;
      for (int mi = 0; mi < 16; mi++) {
        const uint8_t* b = src + ((size_t)(tl * 16 + mi) * nsb + sb) * 136;
        memcpy(&dh[base * 16 + mi], b, 2);
        uint16_t sh; memcpy(&sh, b + 2, 2); const uint8_t* sl = b + 4;
        for (int ib = 0; ib < 8; ib++) { int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4); sc[(base * 16 + mi) * 8 + ib] = (int8_t)(ls - 32); }
      }
      for (int q = 0; q < 4; q++) for (int lane = 0; lane < 32; lane++) {
        int gg = lane >> 2, t4 = lane & 3;
        const uint8_t* bg = src + ((size_t)(tl * 16 + gg) * nsb + sb) * 136 + 8;
        const uint8_t* bg8 = src + ((size_t)(tl * 16 + gg + 8) * nsb + sb) * 136 + 8;
        uint32_t* o = &qs[((base * 4 + q) * 32 + lane) * 4];
        memcpy(&o[0], bg + 16 * (2 * q) + t4 * 4, 4); memcpy(&o[1], bg8 + 16 * (2 * q) + t4 * 4, 4);
        memcpy(&o[2], bg + 16 * (2 * q + 1) + t4 * 4, 4); memcpy(&o[3], bg8 + 16 * (2 * q + 1) + t4 * 4, 4);
      }
    }
    m.p[0] = dev_upload(qs.data(), qs.size() * 4); m.p[1] = dev_upload(sc.data(), sc.size()); m.p[2] = dev_upload(dh.data(), dh.size() * 2);
  } else { fprintf(stderr, "unsupported type %d for %s\n", type, name); exit(1); }
  return m;
}

// ---- lossless conversions of rare formats into formats the kernels already have
static void pack_q6k_block(uint8_t* b, const int* v, const int8_t* sc16, uint16_t dh) {   // v[e] in 0..63, inverse of v6()
  memset(b, 0, 210);
  for (int e = 0; e < 256; e++) {
    const int n = e >> 7, w = e & 127, q = w >> 5, l = w & 31, val = v[e];
    b[n * 64 + ((q & 1) ? 32 : 0) + l] |= (uint8_t)((q >= 2) ? ((val & 15) << 4) : (val & 15));
    b[128 + n * 32 + l] |= (uint8_t)(((val >> 4) & 3) << (2 * q));
  }
  memcpy(b + 192, sc16, 16); memcpy(b + 208, &dh, 2);
}
static std::vector<uint8_t> conv_iq4nl_to_q80(const uint8_t* src, size_t nblk) {            // 18 B -> 34 B, value = d * kvalues[q] (exact)
  std::vector<uint8_t> out(nblk * 34);
  for (size_t i = 0; i < nblk; i++) {
    const uint8_t* b = src + i * 18; uint8_t* o = &out[i * 34];
    memcpy(o, b, 2);
    for (int j = 0; j < 16; j++) { o[2 + j] = (uint8_t)KV_IQ4NL[b[2 + j] & 15]; o[2 + 16 + j] = (uint8_t)KV_IQ4NL[b[2 + j] >> 4]; }
  }
  return out;
}
static std::vector<uint8_t> conv_q3k_to_q6k(const uint8_t* src, size_t nblk) {              // 110 B -> 210 B, value = d*(scale-32)*(q3-4) (exact)
  std::vector<uint8_t> out(nblk * 210);
  for (size_t i = 0; i < nblk; i++) {
    const uint8_t* b = src + i * 110; const uint8_t *hm = b, *q = b + 32; uint16_t dh; memcpy(&dh, b + 108, 2);
    uint32_t aux[4]; memcpy(aux, b + 96, 12); const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f; uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4); aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4); aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = (const int8_t*)aux; int v[256]; int8_t sc16[16]; int is = 0, e = 0; uint8_t m = 1;
    for (int n = 0; n < 256; n += 128) {
      int shift = 0;
      for (int j = 0; j < 4; j++) {
        for (int half = 0; half < 2; half++) {
          sc16[is] = (int8_t)(scales[is] - 32); is++;
          for (int l = 0; l < 16; l++) v[e++] = (int)(int8_t)((q[l + 16 * half] >> shift) & 3) - ((hm[l + 16 * half] & m) ? 0 : 4) + 32;
        }
        shift += 2; m <<= 1;
      }
      q += 32;
    }
    pack_q6k_block(&out[i * 210], v, sc16, dh);
  }
  return out;
}
static std::vector<uint8_t> conv_iq3s_to_q6k(const uint8_t* src, size_t nblk) {             // 110 B -> 210 B, value = d*(1+2s)*(+-grid) (exact)
  std::vector<uint8_t> out(nblk * 210); static const uint8_t kmask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
  for (size_t i = 0; i < nblk; i++) {
    const uint8_t* b = src + i * 110; uint16_t dh; memcpy(&dh, b, 2);
    const uint8_t *qs = b + 2, *qh = b + 66, *signs = b + 74, *scales = b + 106;
    int v[256]; int8_t sc16[16]; int e = 0;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
      const int db1 = 1 + 2 * (scales[ib32 / 2] & 0xf), db2 = 1 + 2 * (scales[ib32 / 2] >> 4);
      sc16[2 * ib32] = sc16[2 * ib32 + 1] = (int8_t)db1; sc16[2 * ib32 + 2] = sc16[2 * ib32 + 3] = (int8_t)db2;
      for (int half = 0; half < 2; half++) {
        for (int l = 0; l < 4; l++) {
          const uint8_t* g1 = (const uint8_t*)(IQ3S_GRID + (qs[2 * l + 0] | ((qh[half] << (8 - 2 * l)) & 256)));
          const uint8_t* g2 = (const uint8_t*)(IQ3S_GRID + (qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256)));
          for (int j = 0; j < 4; j++) { v[e + j] = ((signs[l] & kmask[j]) ? -(int)g1[j] : (int)g1[j]) + 32; v[e + j + 4] = ((signs[l] & kmask[j + 4]) ? -(int)g2[j] : (int)g2[j]) + 32; }
          e += 8;
        }
        qs += 8; signs += 4;
      }
      qh += 2;
    }
    pack_q6k_block(&out[i * 210], v, sc16, dh);
  }
  return out;
}
// block size in bytes / elements per block of a GGUF type
static void type_geom(int type, int& bytes, int& elems) {
  switch (type) { case 12: bytes = 144; elems = 256; break; case 14: bytes = 210; elems = 256; break; case 13: bytes = 176; elems = 256; break;
    case 8: bytes = 34; elems = 32; break; case 23: bytes = 136; elems = 256; break; case 20: bytes = 18; elems = 32; break;
    case 11: bytes = 110; elems = 256; break; case 21: bytes = 110; elems = 256; break; default: bytes = 0; elems = 0; }
}
static Mat repack(const Gguf& g, const std::string& name) {
  const Tensor& t = g.tensors.at(name);
  const int K = (int)t.dims[0], N = (int)t.dims[1];
  const uint8_t* src = g.base + g.data_start + t.off;
  int by, el; type_geom(t.type, by, el);
  if (!by) { fprintf(stderr, "unsupported GGUF type %d for %s\n", t.type, name.c_str()); exit(1); }
  const size_t nblk = (size_t)N * K / el;
  if (t.type == 20) { auto c = conv_iq4nl_to_q80(src, nblk); return repack_native(8, c.data(), N, K, name.c_str()); }
  if (t.type == 11) { auto c = conv_q3k_to_q6k(src, nblk); return repack_native(14, c.data(), N, K, name.c_str()); }
  if (t.type == 21) { auto c = conv_iq3s_to_q6k(src, nblk); return repack_native(14, c.data(), N, K, name.c_str()); }
  return repack_native(t.type, src, N, K, name.c_str());
}


static void dequant_half(const Mat& m, half* out, cudaStream_t st) {
  const int nsb = m.K / 256; dim3 grid(m.N / 16, nsb);
  switch (m.fmt) {
    case F_Q4K: deq_q4k<<<grid, 32, 0, st>>>((const uint4*)m.p[0], (const uint4*)m.p[1], (const uint32_t*)m.p[2], nullptr, out, m.K, nsb, 0); break;
    case F_Q5K: deq_q4k<<<grid, 32, 0, st>>>((const uint4*)m.p[0], (const uint4*)m.p[1], (const uint32_t*)m.p[2], (const uint32_t*)m.p[3], out, m.K, nsb, 1); break;
    case F_Q80: deq_q80<<<grid, 32, 0, st>>>((const uint4*)m.p[0], (const uint4*)m.p[1], out, m.K, nsb); break;
    case F_IQ4XS: deq_iq4xs<<<grid, 32, 0, st>>>((const uint4*)m.p[0], (const uint2*)m.p[1], (const half*)m.p[2], out, m.K, nsb); break;
    default: deq_q6k<<<grid, 32, 0, st>>>((const uint4*)m.p[0], (const uint2*)m.p[1], (const uint4*)m.p[2], (const half*)m.p[3], out, m.K, nsb); break;
  }
}
static float* load_f32(const Gguf& g, const std::string& name) {
  const Tensor& t = g.tensors.at(name);
  if (t.type != 0) { fprintf(stderr, "expected f32 %s\n", name.c_str()); exit(1); }
  size_t n = 1; for (auto d : t.dims) n *= d;
  return (float*)dev_upload(g.base + g.data_start + t.off, n * 4);
}

struct Layer { Mat q, k, v, o, gate, up, down; float *an, *fn, *qn, *kn; half *Kc, *Vc; float *Ksc = nullptr, *Vsc = nullptr; };   // --kv q8: Kc / Vc hold int8 codes, Ksc / Vsc the per-row scales
struct Model {
  int L, V, maxctx, seqs, H, NH, NKV, FF, QD, KVD, G, emb_fmt; float eps, base;
  std::vector<Layer> layers; float* onorm; Mat head; uint8_t* emb;
  const int* pt = nullptr; int maxp = 0, npages = 0; bool kvq8 = false;              // KV addressing: page table (nullptr: contiguous slots of maxctx positions), see cuda/abi/kv.cuh
  KvAddr ka() const { return {pt, maxp, maxctx}; }
};
static Model load_model(const Gguf& g, int maxctx, int seqs, bool paged = false, size_t pool_mb = 0, bool q8 = false) {
  Model m; m.maxctx = maxctx; m.seqs = seqs; m.kvq8 = q8;
  m.L = (int)g.nval.at("qwen3.block_count");
  m.eps = (float)g.nval.at("qwen3.attention.layer_norm_rms_epsilon"); m.base = (float)g.nval.at("qwen3.rope.freq_base");
  m.H = (int)g.nval.at("qwen3.embedding_length"); m.NH = (int)g.nval.at("qwen3.attention.head_count");
  m.NKV = (int)g.nval.at("qwen3.attention.head_count_kv"); m.FF = (int)g.nval.at("qwen3.feed_forward_length");
  m.QD = m.NH * HD; m.KVD = m.NKV * HD; m.G = m.NH / m.NKV;
  if ((m.H != 4096 && m.H != 1024) || (m.G != 4 && m.G != 2) || m.FF % 128 || (int)g.nval.at("qwen3.attention.key_length") != HD) {
    fprintf(stderr, "unsupported Qwen3 shape (H=%d NH=%d NKV=%d FF=%d)\n", m.H, m.NH, m.NKV, m.FF); exit(1);
  }
  const Tensor& te = g.tensors.at("token_embd.weight");
  if (te.type != 12 && te.type != 14) { fprintf(stderr, "embedding must be Q4_K or Q6_K\n"); exit(1); }
  m.emb_fmt = te.type == 12 ? F_Q4K : F_Q6K;
  m.V = (int)te.dims[1];
  m.emb = (uint8_t*)dev_upload(g.base + g.data_start + te.off, (size_t)m.V * (m.H / 256) * (te.type == 12 ? 144 : 210));
  m.onorm = load_f32(g, "output_norm.weight");
  m.head = repack(g, g.tensors.count("output.weight") ? "output.weight" : "token_embd.weight");
  for (int l = 0; l < m.L; l++) {
    std::string p = "blk." + std::to_string(l) + ".";
    Layer L;
    L.q = repack(g, p + "attn_q.weight"); L.k = repack(g, p + "attn_k.weight"); L.v = repack(g, p + "attn_v.weight");
    L.o = repack(g, p + "attn_output.weight"); L.gate = repack(g, p + "ffn_gate.weight");
    L.up = repack(g, p + "ffn_up.weight"); L.down = repack(g, p + "ffn_down.weight");
    L.an = load_f32(g, p + "attn_norm.weight"); L.fn = load_f32(g, p + "ffn_norm.weight");
    L.qn = load_f32(g, p + "attn_q_norm.weight"); L.kn = load_f32(g, p + "attn_k_norm.weight");
    if (paged && !m.npages) { m.maxp = (maxctx + KV_PAGE - 1) / KV_PAGE + 2; m.npages = kv_pool_pages(pool_mb, (size_t)m.L * 2 * m.NKV * KV_PAGE * (q8 ? HD + 4 : HD * 2), seqs, m.maxp); }
    const size_t rows = paged ? (size_t)m.npages * m.NKV * KV_PAGE : (size_t)seqs * m.NKV * maxctx, kv = rows * HD * (q8 ? 1 : sizeof(half));
    CK(cudaMalloc(&L.Kc, kv)); CK(cudaMalloc(&L.Vc, kv));
    if (q8) { CK(cudaMalloc(&L.Ksc, rows * 4)); CK(cudaMalloc(&L.Vsc, rows * 4)); CK(cudaMemset(L.Ksc, 0, rows * 4)); CK(cudaMemset(L.Vsc, 0, rows * 4)); }
    m.layers.push_back(L);
  }
  return m;
}

