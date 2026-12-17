#pragma once
// Hugging Face safetensors loader for the dense Qwen3 family (-m <checkpoint directory>).
// Reads <dir>/config.json and every <dir>/*.safetensors, quantizes the BF16/FP16/FP32 weights ON LOAD with ggml's own reference
// quantizers and returns a synthetic in-memory Gguf (same tensor names/types/layout as a llama.cpp GGUF), so repack(), load_model()
// and every kernel, speculative, lane and server path work unchanged.
//   GGUFLASH_HF_QUANT=q8   (default) all linear layers and the head Q8_0, token embedding Q6_K
//   GGUFLASH_HF_QUANT=q4km the "Q4_K_M" recipe of llama-quantize: Q4_K everywhere, Q6_K for output.weight and for attn_v / ffn_down in the layers
//                 selected by use_more_bits(i, n) (i < n/8 || i >= 7n/8 || (i - n/8) % 3 == 2), token_embd Q4_K.
// Own JSON parser and safetensors reader (8-byte little-endian header length, JSON header, raw tensors).
#include "engine/hf/ggml_quant_ref.inc"

namespace hfld {
struct JV {
  enum T { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL; double n = 0; bool b = false; std::string s; std::vector<JV> a; std::map<std::string, JV> o;
  const JV& at(const std::string& k) const { auto it = o.find(k); if (it == o.end()) { fprintf(stderr, "json: missing key %s\n", k.c_str()); exit(1); } return it->second; }
  bool has(const std::string& k) const { return o.count(k) != 0; }
};
struct JP {
  const char* p; const char* e;
  void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) p++; }
  std::string str() {
    std::string r; p++;                                   // opening quote
    while (p < e && *p != '"') {
      if (*p == '\\') {
        p++; char c = *p++;
        switch (c) { case 'n': r += '\n'; break; case 't': r += '\t'; break; case 'r': r += '\r'; break; case 'b': r += '\b'; break; case 'f': r += '\f'; break;
          case 'u': { unsigned v = (unsigned)strtoul(std::string(p, 4).c_str(), nullptr, 16); p += 4; if (v < 0x80) r += (char)v; else if (v < 0x800) { r += (char)(0xC0 | (v >> 6)); r += (char)(0x80 | (v & 63)); } else { r += (char)(0xE0 | (v >> 12)); r += (char)(0x80 | ((v >> 6) & 63)); r += (char)(0x80 | (v & 63)); } break; }
          default: r += c; }
      } else r += *p++;
    }
    p++; return r;
  }
  JV val() {
    ws(); JV v;
    if (*p == '{') {
      v.t = JV::OBJ; p++; ws();
      if (*p == '}') { p++; return v; }
      while (true) { ws(); std::string k = str(); ws(); p++; /* ':' */ v.o[k] = val(); ws(); if (*p == ',') { p++; continue; } p++; break; }
    } else if (*p == '[') {
      v.t = JV::ARR; p++; ws();
      if (*p == ']') { p++; return v; }
      while (true) { v.a.push_back(val()); ws(); if (*p == ',') { p++; continue; } p++; break; }
    } else if (*p == '"') { v.t = JV::STR; v.s = str(); }
    else if (!strncmp(p, "true", 4)) { v.t = JV::BOOL; v.b = true; p += 4; }
    else if (!strncmp(p, "false", 5)) { v.t = JV::BOOL; v.b = false; p += 5; }
    else if (!strncmp(p, "null", 4)) { p += 4; }
    else { v.t = JV::NUM; char* end; v.n = strtod(p, &end); p = end; }
    return v;
  }
};
static JV parse_json(const char* s, size_t n) { JP j{s, s + n}; return j.val(); }
static std::string slurp(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
  std::string r; char buf[1 << 16]; size_t k; while ((k = fread(buf, 1, sizeof buf, f)) > 0) r.append(buf, k); fclose(f); return r;
}

struct StT { std::string dtype; std::vector<int64_t> shape; const uint8_t* data = nullptr; size_t nbytes = 0; };

static void row_f32(const StT& t, int64_t row, int64_t K, float* out) {
  const uint8_t* p = t.data + (size_t)row * K * (t.dtype == "F32" ? 4 : 2);
  if (t.dtype == "BF16") { for (int64_t i = 0; i < K; i++) { uint32_t b = (uint32_t)((const uint16_t*)p)[i] << 16; memcpy(&out[i], &b, 4); } }
  else if (t.dtype == "F16") { for (int64_t i = 0; i < K; i++) { uint16_t u = ((const uint16_t*)p)[i]; out[i] = GGML_FP16_TO_FP32(u); } }
  else if (t.dtype == "F32") memcpy(out, p, (size_t)K * 4);
  else { fprintf(stderr, "unsupported safetensors dtype %s\n", t.dtype.c_str()); exit(1); }
}
static size_t type_bytes_row(int type, int64_t K) { return type == 8 ? (size_t)(K / 32) * 34 : type == 12 ? (size_t)(K / 256) * 144 : type == 14 ? (size_t)(K / 256) * 210 : (size_t)K * 4; }
static bool use_more_bits(int i, int n) { return i < n / 8 || i >= 7 * n / 8 || (i - n / 8) % 3 == 2; }

struct Plan { std::string gname, hname; int type; int64_t N, K; size_t off = 0; };

static Gguf load_hf(const std::string& dir, const std::string& mode) {
  JV cfg; { std::string c = slurp(dir + "/config.json"); cfg = parse_json(c.data(), c.size()); }
  const int L = (int)cfg.at("num_hidden_layers").n, H = (int)cfg.at("hidden_size").n, NH = (int)cfg.at("num_attention_heads").n;
  const int NKV = (int)cfg.at("num_key_value_heads").n, FF = (int)cfg.at("intermediate_size").n;
  const int HDm = cfg.has("head_dim") ? (int)cfg.at("head_dim").n : H / NH;
  const bool tied = cfg.has("tie_word_embeddings") && cfg.at("tie_word_embeddings").b;
  // safetensors shards
  std::map<std::string, StT> st; std::vector<std::pair<void*, size_t>> maps;
  DIR* d = opendir(dir.c_str()); if (!d) { fprintf(stderr, "cannot open dir %s\n", dir.c_str()); exit(1); }
  std::vector<std::string> files; while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") files.push_back(n); } closedir(d);
  std::sort(files.begin(), files.end());
  for (auto& fn : files) {
    int fd = open((dir + "/" + fn).c_str(), O_RDONLY); if (fd < 0) { perror("open"); exit(1); }
    struct stat sb; fstat(fd, &sb); uint8_t* base = (uint8_t*)mmap(nullptr, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    maps.push_back({base, (size_t)sb.st_size});
    uint64_t hl; memcpy(&hl, base, 8); JV hd = parse_json((const char*)base + 8, hl);
    for (auto& kv : hd.o) {
      if (kv.first == "__metadata__") continue;
      StT t; t.dtype = kv.second.at("dtype").s; for (auto& s : kv.second.at("shape").a) t.shape.push_back((int64_t)s.n);
      size_t a = (size_t)kv.second.at("data_offsets").a[0].n, b = (size_t)kv.second.at("data_offsets").a[1].n;
      t.data = base + 8 + hl + a; t.nbytes = b - a; st[kv.first] = t;
    }
  }
  if (st.empty()) { fprintf(stderr, "no .safetensors files in %s\n", dir.c_str()); exit(1); }
  const bool q4 = (mode == "q4km");
  std::vector<Plan> plan;
  auto addW = [&](const std::string& g, const std::string& h, int type) {
    auto it = st.find(h); if (it == st.end()) { fprintf(stderr, "missing tensor %s\n", h.c_str()); exit(1); }
    Plan p; p.gname = g; p.hname = h; p.type = type; p.N = it->second.shape[0]; p.K = it->second.shape[1];
    if (p.K % (type == 8 ? 32 : 256)) { fprintf(stderr, "K=%lld of %s not a multiple of the block size\n", (long long)p.K, h.c_str()); exit(1); }
    plan.push_back(p);
  };
  auto addN = [&](const std::string& g, const std::string& h) {
    auto it = st.find(h); if (it == st.end()) { fprintf(stderr, "missing tensor %s\n", h.c_str()); exit(1); }
    Plan p; p.gname = g; p.hname = h; p.type = 0; p.N = 1; p.K = it->second.shape[0]; plan.push_back(p);
  };
  addW("token_embd.weight", "model.embed_tokens.weight", q4 ? 12 : 14);
  addN("output_norm.weight", "model.norm.weight");
  if (!tied) addW("output.weight", "lm_head.weight", q4 ? 14 : 8);
  for (int l = 0; l < L; l++) {
    const std::string hp = "model.layers." + std::to_string(l) + ".", gp = "blk." + std::to_string(l) + ".";
    const int tv = q4 ? (use_more_bits(l, L) ? 14 : 12) : 8, td = tv, t4 = q4 ? 12 : 8;
    addW(gp + "attn_q.weight", hp + "self_attn.q_proj.weight", t4); addW(gp + "attn_k.weight", hp + "self_attn.k_proj.weight", t4);
    addW(gp + "attn_v.weight", hp + "self_attn.v_proj.weight", tv); addW(gp + "attn_output.weight", hp + "self_attn.o_proj.weight", t4);
    addW(gp + "ffn_gate.weight", hp + "mlp.gate_proj.weight", t4); addW(gp + "ffn_up.weight", hp + "mlp.up_proj.weight", t4);
    addW(gp + "ffn_down.weight", hp + "mlp.down_proj.weight", td);
    addN(gp + "attn_norm.weight", hp + "input_layernorm.weight"); addN(gp + "ffn_norm.weight", hp + "post_attention_layernorm.weight");
    addN(gp + "attn_q_norm.weight", hp + "self_attn.q_norm.weight"); addN(gp + "attn_k_norm.weight", hp + "self_attn.k_norm.weight");
  }
  size_t total = 0; for (auto& p : plan) { p.off = total; total += ((p.type == 0 ? (size_t)p.K * 4 : (size_t)p.N * type_bytes_row(p.type, p.K)) + 31) / 32 * 32; }
  uint8_t* buf = (uint8_t*)malloc(total); if (!buf) { fprintf(stderr, "out of host memory for %zu bytes\n", total); exit(1); }
  double t0 = omp_get_wtime();
  for (auto& p : plan) {
    const StT& t = st.at(p.hname);
    if (p.type == 0) { std::vector<float> row(p.K); row_f32(t, 0, p.K, row.data()); memcpy(buf + p.off, row.data(), (size_t)p.K * 4); continue; }
    const size_t rb = type_bytes_row(p.type, p.K);
#pragma omp parallel
    {
      std::vector<float> row(p.K);
#pragma omp for schedule(static)
      for (int64_t r = 0; r < p.N; r++) {
        row_f32(t, r, p.K, row.data()); uint8_t* dst = buf + p.off + (size_t)r * rb;
        if (p.type == 8) quantize_row_q8_0_ref(row.data(), (block_q8_0*)dst, p.K);
        else if (p.type == 12) quantize_row_q4_K_ref(row.data(), (block_q4_K*)dst, p.K);
        else quantize_row_q6_K_ref(row.data(), (block_q6_K*)dst, p.K);
      }
    }
  }
  fprintf(stderr, "hf: %zu tensors from %zu shard(s), quantized (%s) in %.1fs, %.2f GB\n", plan.size(), files.size(), q4 ? "Q4_K_M recipe" : "Q8_0", omp_get_wtime() - t0, total / 1e9);
  Gguf g; g.base = buf; g.size = total; g.data_start = 0;
  g.sval["general.architecture"] = "qwen3";
  g.nval["qwen3.block_count"] = L; g.nval["qwen3.embedding_length"] = H; g.nval["qwen3.attention.head_count"] = NH; g.nval["qwen3.attention.head_count_kv"] = NKV;
  g.nval["qwen3.feed_forward_length"] = FF; g.nval["qwen3.attention.key_length"] = HDm;
  g.nval["qwen3.attention.layer_norm_rms_epsilon"] = cfg.has("rms_norm_eps") ? cfg.at("rms_norm_eps").n : 1e-6;
  g.nval["qwen3.rope.freq_base"] = cfg.has("rope_theta") ? cfg.at("rope_theta").n : 1e6;
  for (auto& p : plan) {
    Tensor t; t.name = p.gname; t.type = p.type; t.off = p.off;
    if (p.type == 0) t.dims = {(uint64_t)p.K}; else t.dims = {(uint64_t)p.K, (uint64_t)p.N};
    g.tensors[p.gname] = t;
  }
  return g;
}
static bool is_dir(const char* path) { struct stat sb; return stat(path, &sb) == 0 && S_ISDIR(sb.st_mode); }
}  // namespace hfld

// HF_COMPARE=<gguf>: after loading a HF directory, compare every quantized tensor byte-for-byte with the same tensor of that GGUF (reports identical blocks)
static void hf_compare(const Gguf& g, const char* ref_path) {
  Gguf r = load_gguf(ref_path); size_t tot_b = 0, same_b = 0; int ntens = 0, nsame = 0, ntype = 0;
  std::map<int, std::pair<size_t, size_t>> bytype;
  for (auto& kv : g.tensors) {
    auto it = r.tensors.find(kv.first); if (it == r.tensors.end()) { printf("  %-34s missing in reference\n", kv.first.c_str()); continue; }
    const Tensor& a = kv.second; const Tensor& b = it->second;
    if (a.type != b.type) { printf("  %-34s type differs: ours %d, reference %d\n", kv.first.c_str(), a.type, b.type); ntype++; continue; }
    size_t n = 1; for (auto d : a.dims) n *= d;
    size_t bytes = a.type == 0 ? n * 4 : a.type == 8 ? n / 32 * 34 : a.type == 12 ? n / 256 * 144 : a.type == 14 ? n / 256 * 210 : 0;
    const uint8_t* pa = g.base + g.data_start + a.off; const uint8_t* pb = r.base + r.data_start + b.off;
    size_t same = 0; for (size_t i = 0; i < bytes; i++) same += pa[i] == pb[i];
    tot_b += bytes; same_b += same; ntens++; nsame += same == bytes; bytype[a.type].first += bytes; bytype[a.type].second += same;
    if (same != bytes && getenv("GGUFLASH_HF_COMPARE_VERBOSE")) printf("  %-34s %.4f%% bytes identical\n", kv.first.c_str(), 100.0 * same / bytes);
  }
  printf("HF_COMPARE vs %s: %d tensors compared, %d bit-identical, %d type mismatches; bytes identical %.4f%% (%zu / %zu)\n", ref_path, ntens, nsame, ntype, 100.0 * same_b / tot_b, same_b, tot_b);
  for (auto& kv : bytype) printf("  type %2d: %.4f%% of %.2f GB identical\n", kv.first, 100.0 * kv.second.second / kv.second.first, kv.second.first / 1e9);
  fflush(stdout);
}
static Gguf load_any(const char* path) {
  if (hfld::is_dir(path)) {
    const char* m = getenv("GGUFLASH_HF_QUANT"); Gguf g = hfld::load_hf(path, m ? m : "q8");
    if (const char* c = getenv("GGUFLASH_HF_COMPARE")) { hf_compare(g, c); if (getenv("GGUFLASH_HF_COMPARE_ONLY")) exit(0); }
    return g;
  }
  return load_gguf(path);
}
