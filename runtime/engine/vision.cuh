
#pragma once
// Image input for the hybrid families (qwen35, qwen35moe): image embeddings from the vision tower replace the <|image_pad|> rows of the prompt inside the
// large-batch prefill, and the text side uses interleaved M-RoPE (sections 11/11/10): image token (row, col) gets (t, h, w) = (p0, p0 + row, p0 + col);
// an image consumes max(rows, cols) positions, so every later text token has rope position = KV slot - rope delta (RopeAux, read by qkrope35).
// Text-only prompts keep delta 0 and are byte-identical to an engine without image support.
static constexpr int IMG_PAD = 248056;                         // <|image_pad|>
struct ImgReq { int h = 0, w = 0; std::string path; };         // raw uint8 RGB file, h x w x 3, h and w multiples of 32
static vis::Tower* VT = nullptr;
template <class E, int QH> struct VisCtx {
  float* emb = nullptr; size_t rows = 0;                      // device [rows, QH]: the image embeddings of all images, in order
  std::vector<int> rowmap, rope, nextrope, key;               // per token: source row or -1; (t,h,w) rope triple; rope position after consuming tokens [0..i] (-1 inside an image); cache key
  int delta_at(int len) const { return len == 0 ? 0 : len - nextrope[len - 1]; }
  bool cp_ok(int len) const { return len > 0 && nextrope[len - 1] >= 0; }
  ~VisCtx() { if (emb) cudaFree(emb); }
  struct Info { int ntok, my, mx; size_t row0; unsigned long long dig; };
  std::vector<Info> info; std::vector<ImgReq> reqs; std::vector<std::vector<unsigned char>> raw; bool encoded = false;
  void ensure(E& e) {                                        // run the vision tower (lazily: a request whose image rows are all in the prefix cache never needs it)
    if (encoded) return; encoded = true; CK(cudaMalloc(&emb, rows * QH * 4));
    for (size_t k = 0; k < reqs.size(); k++) {
      const auto& im = reqs[k]; const size_t hw = (size_t)im.h * im.w; std::vector<float> pix(3 * hw);
      for (int c = 0; c < 3; c++) for (size_t i = 0; i < hw; i++) pix[c * hw + i] = (raw[k][i * 3 + c] / 255.f - 0.5f) / 0.5f;
      float* dp; CK(cudaMalloc(&dp, pix.size() * 4)); CK(cudaMemcpyAsync(dp, pix.data(), pix.size() * 4, cudaMemcpyHostToDevice, e.st));
      VT->encode(dp, im.h, im.w, emb + info[k].row0 * QH, e.st); CK(cudaStreamSynchronize(e.st)); CK(cudaFree(dp));
    }
  }
  std::string build(E& e, const std::vector<int>& P, const std::vector<ImgReq>& imgs) {
    if (!VT) return "this engine was started without --mmproj";
    if (VT->proj != QH) return "projector output width does not match the text model";
    size_t tot = 0; reqs = imgs;
    for (auto& im : imgs) {
      if (im.h < 32 || im.w < 32 || im.h % 32 || im.w % 32) return "image sides must be multiples of 32";
      const int my = im.h / 32, mx = im.w / 32; std::vector<unsigned char> rgb((size_t)im.h * im.w * 3); FILE* f = fopen(im.path.c_str(), "rb");
      if (!f || fread(rgb.data(), 1, rgb.size(), f) != rgb.size()) { if (f) fclose(f); return "cannot read image file " + im.path; } fclose(f);
      unsigned long long h = 1469598103934665603ull; for (unsigned char c : rgb) { h ^= c; h *= 1099511628211ull; } h ^= (unsigned long long)im.h * 0x9E3779B97F4A7C15ull ^ (unsigned long long)im.w;
      info.push_back({my * mx, my, mx, tot, h}); raw.push_back(std::move(rgb)); tot += (size_t)my * mx;
    }
    rows = tot;
    const int rv = getenv("GGUFLASH_VIS_ROPE_VARIANT") ? atoi(getenv("GGUFLASH_VIS_ROPE_VARIANT")) : 0;   // 0 = the real layout; 1/2/3 are diagnostics for the M-RoPE checks
    const int n = (int)P.size(); rowmap.assign(n, -1); rope.assign(3 * (size_t)n, 0); nextrope.assign(n, 0); key = P;
    int rn = 0, k = 0;
    for (int i = 0; i < n;) {
      if (P[i] != IMG_PAD) { rope[3 * i] = rope[3 * i + 1] = rope[3 * i + 2] = rn; nextrope[i] = ++rn; i++; continue; }
      if (k >= (int)info.size()) return "more image placeholders than images";
      const Info& in = info[k]; int j = i; while (j < n && P[j] == IMG_PAD) j++;
      if (j - i != in.ntok) return "image " + std::to_string(k) + " needs " + std::to_string(in.ntok) + " placeholder tokens, the prompt has " + std::to_string(j - i);
      const int p0 = rn;
      for (int r = 0; r < in.ntok; r++) {
        const int t = i + r; rowmap[t] = (int)(in.row0 + r); rope[3 * t] = p0; rope[3 * t + 1] = p0 + r / in.mx; rope[3 * t + 2] = p0 + r % in.mx;
        if (rv == 1) std::swap(rope[3 * t + 1], rope[3 * t + 2]);               // diagnostic: h and w swapped
        if (rv == 3) rope[3 * t] = p0 + r;                                       // diagnostic: sequential temporal position
        nextrope[t] = r == in.ntok - 1 ? p0 + (rv == 2 ? in.ntok : std::max(in.my, in.mx)) : -1;   // rv 2 diagnostic: the image consumes one position per token
        key[t] = 0x40000000 | (int)((in.dig ^ ((unsigned long long)(r + 1) * 0xD6E8FEB86659FD93ull)) & 0x3fffffffull);
      }
      rn = p0 + (rv == 2 ? in.ntok : std::max(in.my, in.mx)); i = j; k++;
    }
    if (k != (int)info.size()) return "fewer image placeholders than images";
    return "";
  }
};
// prefill of [e.prefill_start, prompt.size()) with image rows and per-row rope positions; returns the first generated token (head of the last chunk)
template <class E, class PF, class VC>
static int vision_prefill(E& e, PF& pf, VC& vc, const std::vector<int>& prompt, std::function<void(int, int)> on_chunk, bool taps, int tapw) {
  const int n = (int)prompt.size(); int pos = e.prefill_start, first = -1; std::vector<int> rm, ovr;
  for (int t = pos; t < n; t++) if (vc.rowmap[t] >= 0) { vc.ensure(e); break; }
  while (pos < n) {
    const int c = std::min(pf.RB, n - pos);
    rm.assign(vc.rowmap.begin() + pos, vc.rowmap.begin() + pos + c); ovr.assign(vc.rope.begin() + 3 * (size_t)pos, vc.rope.begin() + 3 * (size_t)(pos + c));
    pf.img_emb = vc.emb; pf.rowmap_h = rm.data(); pf.ovr_h = ovr.data();
    pf.forward(e, pos, &prompt[pos], c);
    pf.rowmap_h = nullptr; pf.ovr_h = nullptr;
    if (on_chunk) for (int off = 0; off < c; off += 64) { const int cc = std::min(64, c - off);
      if (taps) CK(cudaMemcpyAsync(e.b.taps, pf.taps + (size_t)off * tapw, (size_t)cc * tapw * 4, cudaMemcpyDeviceToDevice, e.st));
      on_chunk(pos + off, cc); }
    if (pos + c >= n) first = pf.head_token(e, c, pos);
    pos += c;
  }
  e.set_ra(vc.delta_at(n), 0);
  return first;
}
