#pragma once
// Image input for multimodal families: image embeddings from the vision tower replace the placeholder rows of the prompt inside the
// large-batch prefill. Supports both 3D M-RoPE towers (Qwen3-VL / Qwen4: VT->mrope == true) and 1D sequential towers (Muse-Glimmer / Inkling: VT->mrope == false).
static constexpr int IMG_PAD = 248056;                         // Qwen <|image_pad|> default
struct ImgReq { int h = 0, w = 0; std::string path; int ch = 0, cw = 0; };
static vis::TowerBase* VT = nullptr;
template <class E, int QH> struct VisCtx {
  float* emb = nullptr; size_t rows = 0;                      // device [rows, QH]: the image embeddings of all images, in order
  std::vector<int> rowmap, rope, nextrope, key;               // per token: source row or -1; (t,h,w) rope triple; rope position after consuming tokens [0..i] (-1 inside an image); cache key
  int delta_at(int len) const { return len == 0 ? 0 : len - nextrope[len - 1]; }
  bool cp_ok(int len) const { return len > 0 && nextrope[len - 1] >= 0; }
  ~VisCtx() { if (emb) cudaFree(emb); }
  struct Info { int ntok, my, mx, frames, pool; size_t row0; unsigned long long dig; };
  std::vector<Info> info; std::vector<ImgReq> reqs; std::vector<std::vector<unsigned char>> raw; bool encoded = false;
  void ensure(E& e) {
    if (encoded) return; encoded = true; CK(cudaMalloc(&emb, rows * QH * 4));
    for (size_t k = 0; k < reqs.size(); k++) {
      const auto& im = reqs[k]; const auto& in = info[k];
      if (VT->raw_u8) {
        uint8_t* dp; CK(cudaMalloc(&dp, raw[k].size()));
        CK(cudaMemcpyAsync(dp, raw[k].data(), raw[k].size(), cudaMemcpyHostToDevice, e.st));
        VT->encode_u8(dp, im.h, im.w, im.ch ? im.ch : im.h, im.cw ? im.cw : im.w, in.frames, in.pool, emb + in.row0 * QH, e.st);
        CK(cudaStreamSynchronize(e.st)); CK(cudaFree(dp));
      } else {
        const size_t hw = (size_t)im.h * im.w; std::vector<float> pix(3 * hw);
        for (int c = 0; c < 3; c++) for (size_t i = 0; i < hw; i++) pix[c * hw + i] = (raw[k][i * 3 + c] / 255.f - 0.5f) / 0.5f;
        float* dp; CK(cudaMalloc(&dp, pix.size() * 4)); CK(cudaMemcpyAsync(dp, pix.data(), pix.size() * 4, cudaMemcpyHostToDevice, e.st));
        VT->encode_f32(dp, im.h, im.w, emb + in.row0 * QH, e.st); CK(cudaStreamSynchronize(e.st)); CK(cudaFree(dp));
      }
    }
  }
  std::string build(E& e, const std::vector<int>& P, const std::vector<ImgReq>& imgs) {
    (void)e;
    if (!VT) return "this engine was started without --mmproj";
    if (VT->proj != QH) return "projector output width does not match the text model";
    const int fac = VT->factor, pad_id = VT->pad_id;
    size_t tot = 0; reqs = imgs;
    for (auto& im : imgs) {
      if (im.h < fac || im.w < fac || im.h % fac || im.w % fac) return "image sides must be multiples of " + std::to_string(fac);
      const size_t f1 = (size_t)im.h * im.w * 3;
      FILE* f = fopen(im.path.c_str(), "rb");
      if (!f) return "cannot read image file " + im.path;
      fseek(f, 0, SEEK_END); const long fsz = ftell(f); fseek(f, 0, SEEK_SET);
      int frames = 1, pool = 1;
      if (!VT->mrope && (size_t)fsz == 2 * f1 && (im.h % (2 * fac) == 0) && (im.w % (2 * fac) == 0)) { frames = 2; pool = 2; }
      const size_t need = f1 * frames;
      std::vector<unsigned char> rgb(need);
      if (fread(rgb.data(), 1, need, f) != need) { fclose(f); return "cannot read image file " + im.path; }
      fclose(f);
      const int my = im.h / (fac * pool), mx = im.w / (fac * pool);
      unsigned long long h = 1469598103934665603ull; for (unsigned char c : rgb) { h ^= c; h *= 1099511628211ull; }
      h ^= (unsigned long long)im.h * 0x9E3779B97F4A7C15ull ^ (unsigned long long)im.w ^ (unsigned long long)(im.ch * 65537 + im.cw);
      info.push_back({my * mx, my, mx, frames, pool, tot, h}); raw.push_back(std::move(rgb)); tot += (size_t)my * mx;
    }
    rows = tot;
    const int rv = getenv("GGUFLASH_VIS_ROPE_VARIANT") ? atoi(getenv("GGUFLASH_VIS_ROPE_VARIANT")) : 0;
    const int n = (int)P.size(); rowmap.assign(n, -1); rope.assign(3 * (size_t)n, 0); nextrope.assign(n, 0); key = P;
    int rn = 0, k = 0;
    for (int i = 0; i < n;) {
      if (P[i] != pad_id) { rope[3 * i] = rope[3 * i + 1] = rope[3 * i + 2] = rn; nextrope[i] = ++rn; i++; continue; }
      if (k >= (int)info.size()) return "more image placeholders than images";
      const Info& in = info[k]; int j = i; while (j < n && P[j] == pad_id) j++;
      if (j - i != in.ntok) return "image " + std::to_string(k) + " needs " + std::to_string(j - i) + " placeholder tokens, expected " + std::to_string(in.ntok);
      const int p0 = rn;
      for (int r = 0; r < in.ntok; r++) {
        const int t = i + r; rowmap[t] = (int)(in.row0 + r);
        if (VT->mrope) {
          rope[3 * t] = p0; rope[3 * t + 1] = p0 + r / in.mx; rope[3 * t + 2] = p0 + r % in.mx;
          if (rv == 1) std::swap(rope[3 * t + 1], rope[3 * t + 2]);
          if (rv == 3) rope[3 * t] = p0 + r;
          nextrope[t] = r == in.ntok - 1 ? p0 + (rv == 2 ? in.ntok : std::max(in.my, in.mx)) : -1;
        } else {
          rope[3 * t] = rope[3 * t + 1] = rope[3 * t + 2] = p0 + r;
          nextrope[t] = r == in.ntok - 1 ? p0 + in.ntok : -1;
        }
        key[t] = 0x40000000 | (int)((in.dig ^ ((unsigned long long)(r + 1) * 0xD6E8FEB86659FD93ull)) & 0x3fffffffull);
      }
      rn = VT->mrope ? (p0 + (rv == 2 ? in.ntok : std::max(in.my, in.mx))) : (p0 + in.ntok);
      i = j; k++;
    }
    if (k != (int)info.size()) return "fewer image placeholders than images";
    return "";
  }
};
template <class E, class PF, class VC>
static int vision_prefill(E& e, PF& pf, VC& vc, const std::vector<int>& prompt, std::function<void(int, int)> on_chunk, bool taps, int tapw) {
  const int n = (int)prompt.size(); int pos = e.prefill_start, first = -1; std::vector<int> rm, ovr;
  for (int t = pos; t < n; t++) if (vc.rowmap[t] >= 0) { vc.ensure(e); break; }
  while (pos < n) {
    const int c = std::min(pf.RB, n - pos);
    rm.assign(vc.rowmap.begin() + pos, vc.rowmap.begin() + pos + c);
    pf.img_emb = vc.emb; pf.rowmap_h = rm.data();
    if (VT->mrope) { ovr.assign(vc.rope.begin() + 3 * (size_t)pos, vc.rope.begin() + 3 * (size_t)(pos + c)); pf.ovr_h = ovr.data(); }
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
