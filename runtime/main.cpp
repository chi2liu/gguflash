// GGUFlash entry point: reads `general.architecture` from the GGUF given with -m and hands over to the matching model family.
// Each family is its own translation unit (runtime/model/*.cu) with internal linkage for everything except its entry point.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <sys/stat.h>

int gf_run_qwen3(int argc, char** argv);
int gf_run_qwen35(int argc, char** argv);
int gf_run_qwen35moe(int argc, char** argv);
int gf_run_muse_glimmer(int argc, char** argv);
int gf_run_qwen4exp(int argc, char** argv);
int gf_run_inkling2_loop(int argc, char** argv);
int gf_run_deepseek41(int argc, char** argv);

// minimal GGUF key/value scanner (only needs to find a string value)
namespace {
struct Rd {
  FILE* f; bool ok = true;
  template <class T> T get() { T v{}; if (fread(&v, sizeof(T), 1, f) != 1) ok = false; return v; }
  std::string str() { uint64_t n = get<uint64_t>(); if (!ok || n > (1u << 24)) { ok = false; return ""; } std::string s(n, '\0'); if (n && fread(&s[0], 1, n, f) != n) ok = false; return s; }
  void skip(int type);
};
void Rd::skip(int t) {
  static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};      // u8 i8 u16 i16 u32 i32 f32 bool string array u64 i64 f64
  if (t == 8) { str(); return; }
  if (t == 9) { int et = (int)get<uint32_t>(); uint64_t n = get<uint64_t>(); for (uint64_t i = 0; ok && i < n; i++) skip(et); return; }
  if (t < 0 || t > 12) { ok = false; return; }
  fseek(f, sz[t], SEEK_CUR);
}
std::string gguf_architecture(const char* path) {
  Rd r; r.f = fopen(path, "rb"); if (!r.f) return "";
  char magic[4]; if (fread(magic, 1, 4, r.f) != 4 || memcmp(magic, "GGUF", 4) != 0) { fclose(r.f); return ""; }
  r.get<uint32_t>(); r.get<uint64_t>(); uint64_t nkv = r.get<uint64_t>();
  std::string arch;
  for (uint64_t i = 0; r.ok && i < nkv; i++) {
    std::string key = r.str(); int t = (int)r.get<uint32_t>();
    if (key == "general.architecture" && t == 8) { arch = r.str(); break; }
    r.skip(t);
  }
  fclose(r.f); return arch;
}
}  // namespace

int main(int argc, char** argv) {
  const char* mpath = nullptr; std::string fam = getenv("GGUFLASH_FAMILY") ? getenv("GGUFLASH_FAMILY") : "";
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-m") && i + 1 < argc) mpath = argv[++i];
    else if (!strcmp(argv[i], "--family") && i + 1 < argc) fam = argv[++i];
  }
  if (fam.empty() && mpath) {
    struct stat st; if (stat(mpath, &st) == 0 && S_ISDIR(st.st_mode)) {   // a Hugging Face checkpoint directory: its config.json names the model type
      std::string cfg = std::string(mpath) + "/config.json"; FILE* f = fopen(cfg.c_str(), "rb"); std::string js;
      if (f) { char buf[4096]; size_t n; while ((n = fread(buf, 1, sizeof buf, f)) > 0) js.append(buf, n); fclose(f); }
      if (js.find("\"model_type\": \"qwen3\"") != std::string::npos || js.find("\"model_type\":\"qwen3\"") != std::string::npos) fam = "qwen3";
      else { fprintf(stderr, "gguflash: %s is a directory but not a supported Hugging Face checkpoint (dense Qwen3 only: config.json model_type \"qwen3\")\n", mpath); return 1; }
    } else fam = gguf_architecture(mpath);
  }
  if (fam.empty()) {
    fprintf(stderr, "usage: gguflash -m model.gguf|hf_dir [--family qwen3|qwen35|qwen35moe|muse-glimmer|qwen4exp|inkling2_loop|deepseek41] [--mode plain|dflash|ngram|batch|lanes|serve] --ids prompt_ids.txt [-n N] ...\n"
                    "The model family is read from the GGUF metadata (general.architecture); see docs/flags.md.\n");
    return 1;
  }
  if (fam == "qwen3") return gf_run_qwen3(argc, argv);
  if (fam == "qwen35") return gf_run_qwen35(argc, argv);
  if (fam == "qwen35moe") return gf_run_qwen35moe(argc, argv);
  if (fam == "muse-glimmer") return gf_run_muse_glimmer(argc, argv);
  if (fam == "qwen4exp") return gf_run_qwen4exp(argc, argv);
  if (fam == "inkling2_loop" || fam == "inkling2" || fam == "inkling") return gf_run_inkling2_loop(argc, argv);
  if (fam == "deepseek41" || fam == "deepseek4") return gf_run_deepseek41(argc, argv);
  fprintf(stderr, "gguflash: unsupported model architecture '%s' (supported: qwen3, qwen35, qwen35moe, muse-glimmer, qwen4exp, inkling2_loop, deepseek41)\n", fam.c_str());
  return 1;
}
