// GGUFlash model family: DeepSeek-V4.1-Flash (748B-A16B, UD-Q2_K_XL / UD-Q4_K_XL, TP=8) + DSpark Q8_0
#include "cuda/abi/sys.h"
#include <chrono>
#include <numeric>
#include <cmath>
#include <fstream>
#include <sstream>

namespace gguflash_ds41 { namespace {
#include "engine/engine.cuh"
#include "model/deepseek41/model.cuh"

using namespace ds41;

static std::vector<int> load_ids_file(const char* path) {
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "ds41: cannot open ids file %s\n", path); exit(1); }
  std::vector<int> v;
  int x;
  while (f >> x) v.push_back(x);
  return v;
}

static std::vector<std::string> load_list_file(const char* path) {
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "ds41: cannot open list file %s\n", path); exit(1); }
  std::vector<std::string> v;
  std::string line;
  while (std::getline(f, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
    if (!line.empty()) v.push_back(line);
  }
  return v;
}

// Deterministic per-step sampler (identical in plain & dspark for bit-exact lossless parity!)
static inline double step_uniform(uint64_t seed, int step_idx) {
  uint64_t z = seed ^ ((uint64_t)(step_idx + 1) * 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

static int sample_logits_det(const float* logits, float temp, int topk, float topp, uint64_t seed, int step_idx) {
  if (temp <= 0.0f) {
    float bv = -1e30f; int bi = 0;
    for (int i = 0; i < D_VOC; i++) { float v = logits[i]; if (v > bv) { bv = v; bi = i; } }
    return bi;
  }
  // Exact deterministic top-k / top-p sampling in descending probability order
  std::vector<std::pair<float, int>> items;
  items.reserve(D_VOC);
  float mx = -1e30f;
  for (int i = 0; i < D_VOC; i++) if (logits[i] > mx) mx = logits[i];
  const float inv_t = 1.0f / temp;
  const float cut = mx - 30.0f * temp; // exp(-30) < 1e-13
  for (int i = 0; i < D_VOC; i++) {
    if (logits[i] >= cut) items.push_back({logits[i], i});
  }
  std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
  });
  if (topk > 0 && (int)items.size() > topk) items.resize(topk);
  double sum = 0.0;
  std::vector<double> probs(items.size());
  for (size_t i = 0; i < items.size(); i++) { probs[i] = exp((double)(items[i].first - mx) * (double)inv_t); sum += probs[i]; }
  double inv_s = 1.0 / sum;
  for (double& p : probs) p *= inv_s;
  size_t keep = probs.size();
  if (topp < 1.0f) {
    double cum = 0.0;
    for (size_t i = 0; i < probs.size(); i++) {
      cum += probs[i];
      if (cum >= (double)topp) { keep = i + 1; break; }
    }
  }
  double ksum = 0.0;
  for (size_t i = 0; i < keep; i++) ksum += probs[i];
  const double u = step_uniform(seed, step_idx) * ksum;
  double acc = 0.0;
  for (size_t i = 0; i < keep; i++) {
    acc += probs[i];
    if (u <= acc) return items[i].second;
  }
  return items[keep - 1].second;
}

struct RunResult {
  std::vector<int> out;
  double prefill_ms = 0.0;
  double decode_ms  = 0.0;
  double tok_s      = 0.0;
  int steps         = 0;
  int n_draft_tot   = 0;
  int n_acc_tot     = 0;
  double avg_step_toks = 1.0;
};

static RunResult run_one(Engine& eng, const std::vector<int>& prompt, int ngen,
                         bool use_dspark, float pmin, float temp, int topk, float topp, uint64_t seed) {
  RunResult res;
  res.out.reserve(ngen);
  const bool stochastic = (temp > 0.0f);
  std::vector<float> h_logits;
  if (stochastic) h_logits.resize((size_t)MAX_PREFILL_CHUNK * D_VOC);

  const int np = (int)prompt.size();
  if (np <= 0 || np + ngen + 16 > eng.maxctx) {
    fprintf(stderr, "ds41: prompt(%d) + ngen(%d) exceeds maxctx(%d)\n", np, ngen, eng.maxctx);
    exit(1);
  }

  // ---- Prefill ----
  auto tp0 = std::chrono::steady_clock::now();
  int first_tok = 0;
  int greedy_buf[MAX_PREFILL_CHUNK];
  for (int off = 0; off < np; off += MAX_PREFILL_CHUNK) {
    const int rc = std::min(MAX_PREFILL_CHUNK, np - off);
    const bool is_last = (off + rc == np);
    eng.run_target(prompt.data() + off, off, rc, use_dspark, is_last,
                   is_last ? greedy_buf : nullptr,
                   (is_last && stochastic) ? h_logits.data() : nullptr);
    if (use_dspark) {
      eng.run_dspark_inject(off, rc);
      eng.sync_all();
    }
    if (is_last) {
      if (stochastic) first_tok = sample_logits_det(h_logits.data() + (size_t)(rc - 1) * D_VOC, temp, topk, topp, seed, 0);
      else first_tok = greedy_buf[rc - 1];
    }
  }
  auto tp1 = std::chrono::steady_clock::now();
  res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  res.out.push_back(first_tok);
  if (ngen <= 1) return res;

  // ---- Decode (times the remaining ngen - 1 tokens, matching GGUFlash audit convention!) ----
  int pos = np;
  int cur_tok = first_tok;
  auto td0 = std::chrono::steady_clock::now();

  if (!use_dspark) {
    while ((int)res.out.size() < ngen) {
      const int step_idx = (int)res.out.size();
      eng.run_target(&cur_tok, pos, 1, false, true, greedy_buf, stochastic ? h_logits.data() : nullptr);
      int nxt = stochastic ? sample_logits_det(h_logits.data(), temp, topk, topp, seed, step_idx) : greedy_buf[0];
      res.out.push_back(nxt);
      cur_tok = nxt;
      pos += 1;
      res.steps++;
    }
  } else {
    int draft_ids[DS_BLK];
    float draft_conf[DS_BLK];
    int verify_toks[D_MAX_VERIFY];
    while ((int)res.out.size() < ngen) {
      const int rem = ngen - (int)res.out.size();
      // 1) Draft DS_BLK=5 tokens from cur_tok at pos
      eng.run_dspark_draft(cur_tok, pos, draft_ids, draft_conf);
      int n_draft = 0;
      const int max_d = std::min(DS_BLK, rem - 1);
      for (int i = 0; i < max_d; i++) {
        if (pmin > 0.0f && draft_conf[i] < pmin) break;
        n_draft++;
      }
      // 2) Verify R = 1 + n_draft tokens through Target!
      const int R = 1 + n_draft;
      verify_toks[0] = cur_tok;
      for (int i = 0; i < n_draft; i++) verify_toks[1 + i] = draft_ids[i];

      const int base_step = (int)res.out.size();
      eng.run_target(verify_toks, pos, R, true, true, greedy_buf, stochastic ? h_logits.data() : nullptr);

      int n_acc = 0;
      int bonus = 0;
      for (int i = 0; i < R; i++) {
        int t_tok = stochastic ? sample_logits_det(h_logits.data() + (size_t)i * D_VOC, temp, topk, topp, seed, base_step + i)
                               : greedy_buf[i];
        if (i < n_draft && t_tok == draft_ids[i]) {
          res.out.push_back(t_tok);
          n_acc++;
        } else {
          bonus = t_tok;
          res.out.push_back(bonus);
          break;
        }
      }
      const int adv = 1 + n_acc; // total tokens committed (anchor + accepted drafts!)
      res.n_draft_tot += n_draft;
      res.n_acc_tot   += n_acc;
      res.steps++;

      // 3) Inject ONLY the committed adv target taps [pos .. pos + adv - 1] into DSpark KV cache!
      if ((int)res.out.size() < ngen) {
        eng.run_dspark_inject(pos, adv);
      }
      pos += adv;
      cur_tok = res.out.back();
    }
    eng.sync_all();
  }

  auto td1 = std::chrono::steady_clock::now();
  res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
  res.tok_s = (double)(ngen - 1) / (res.decode_ms * 1e-3);
  res.avg_step_toks = res.steps > 0 ? (double)(ngen - 1) / (double)res.steps : 1.0;
  return res;
}

static void run_profile(Engine& eng, int R) {
  fprintf(stderr, "\n=== [ds41] Per-Component Profile on %dx H100 (ple=%s, R=%d) ===\n", eng.tp, eng.ple_cpu ? "CPU-ZeroCopy" : "GPU-HBM", R);
  // Warmup
  int toks[D_MAX_VERIFY] = {100, 200, 300, 400, 500, 600};
  int out[D_MAX_VERIFY];
  for (int i = 0; i < 5; i++) eng.run_target(toks, 10, R, true, true, out);

  // Measure total graph latency vs eager latency
  const int iters = 30;
  double t0 = omp_get_wtime();
  for (int i = 0; i < iters; i++) eng.run_target(toks, 10, R, true, true, out);
  double ms_tot = (omp_get_wtime() - t0) * 1e3 / iters;
  fprintf(stderr, "  Target forward (R=%d, graph=%d): %.3f ms/step (%.1f step/s, peak %.1f tok/s if R=%d accepted)\n",
          R, (int)eng.use_graphs, ms_tot, 1e3 / ms_tot, R * 1e3 / ms_tot, R);

  if (eng.has_dspark) {
    int d_out[DS_BLK]; float c_out[DS_BLK];
    for (int i = 0; i < 5; i++) { eng.run_dspark_inject(10, R); eng.run_dspark_draft(100, 10 + R, d_out, c_out); }
    double t1 = omp_get_wtime();
    for (int i = 0; i < iters; i++) { eng.run_dspark_inject(10, R); eng.sync_all(); }
    double ms_inj = (omp_get_wtime() - t1) * 1e3 / iters;
    double t2 = omp_get_wtime();
    for (int i = 0; i < iters; i++) { eng.run_dspark_draft(100, 10 + R, d_out, c_out); }
    double ms_dft = (omp_get_wtime() - t2) * 1e3 / iters;
    fprintf(stderr, "  DSpark inject (R=%d): %.3f ms | DSpark draft (B=5): %.3f ms | Overhead: %.3f ms\n",
            R, ms_inj, ms_dft, ms_inj + ms_dft);
  }
}

int run_cli(int argc, char** argv) {
  const char* mpath = nullptr;
  const char* dfpath = nullptr;
  const char* idsp = nullptr;
  const char* listp = nullptr;
  const char* outp = nullptr;
  const char* ple_gguf = nullptr;
  std::string mode = "plain";
  int ngen = 128, maxctx = 16384, rep = 1, topk = 0, req_tp = 0, ple_mode = 0;
  float pmin = 0.0f, temp = 0.0f, topp = 1.0f;
  uint64_t seed = 1;
  bool use_graphs = true, do_profile = false;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "-m" && i + 1 < argc) mpath = argv[++i];
    else if ((a == "--df" || a == "--draft" || a == "-md") && i + 1 < argc) dfpath = argv[++i];
    else if (a == "--ids" && i + 1 < argc) idsp = argv[++i];
    else if (a == "--list" && i + 1 < argc) listp = argv[++i];
    else if (a == "-o" && i + 1 < argc) outp = argv[++i];
    else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "-n" && i + 1 < argc) ngen = atoi(argv[++i]);
    else if ((a == "--ctx" || a == "--max-ctx" || a == "--maxctx") && i + 1 < argc) maxctx = atoi(argv[++i]);
    else if (a == "--rep" && i + 1 < argc) rep = atoi(argv[++i]);
    else if ((a == "--pmin" || a == "--p-min") && i + 1 < argc) pmin = (float)atof(argv[++i]);
    else if (a == "--temp" && i + 1 < argc) temp = (float)atof(argv[++i]);
    else if ((a == "--top-p" || a == "--topp") && i + 1 < argc) topp = (float)atof(argv[++i]);
    else if ((a == "--top-k" || a == "--topk") && i + 1 < argc) topk = atoi(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--tp" && i + 1 < argc) req_tp = atoi(argv[++i]);
    else if (a == "--ple-cpu") ple_mode = 1;
    else if (a == "--ple-gpu") ple_mode = 2;
    else if ((a == "--ple-gguf" || a == "--ple") && i + 1 < argc) ple_gguf = argv[++i];
    else if (a == "--no-graph") use_graphs = false;
    else if (a == "--profile") do_profile = true;
  }

  if (!mpath || (!idsp && !listp && !do_profile)) {
    fprintf(stderr, "usage: gguflash -m target.gguf [--df dspark.gguf] [--ple engram.gguf] [--tp 4|8] [--ple-cpu|--ple-gpu] [--mode plain|dspark|compare] --ids prompt.txt|--list list.txt [-n N] [--ctx 16384] [--pmin 0.0] [--temp 0] [--top-p 1] [--seed 1] [--rep 1] [--profile]\n");
    return 1;
  }

  Engine eng;
  eng.use_graphs = use_graphs;
  eng.init(mpath, dfpath, maxctx, req_tp, ple_mode, ple_gguf);

  if (do_profile) {
    run_profile(eng, 1);
    run_profile(eng, 6);
    if (!idsp && !listp) return 0;
  }

  std::vector<std::string> files;
  if (idsp) files.push_back(idsp);
  else files = load_list_file(listp);

  const bool is_dspark = (mode == "dspark" || mode == "dflash");
  const bool is_cmp    = (mode == "compare");
  if ((is_dspark || is_cmp) && !eng.has_dspark) {
    fprintf(stderr, "ds41: mode '%s' requires --df dspark.gguf\n", mode.c_str());
    return 1;
  }

  // Warmup CUDA graphs (not counted in timed runs when rep >= 1!)
  if (!files.empty()) {
    auto wp = load_ids_file(files[0].c_str());
    if ((int)wp.size() > 8) wp.resize(8);
    run_one(eng, wp, 8, false, pmin, 0.f, 0, 1.f, seed);
    if (eng.has_dspark) run_one(eng, wp, 12, true, pmin, 0.f, 0, 1.f, seed);
  }

  int exact_ok = 0, total_pairs = 0;
  double sum_plain_tps = 0.0, sum_spec_tps = 0.0, sum_paired_ratio = 0.0, sum_avg_tok = 0.0;
  double sum_plain_ms = 0.0, sum_spec_ms = 0.0;

  for (size_t fi = 0; fi < files.size(); fi++) {
    auto prompt = load_ids_file(files[fi].c_str());
    for (int ri = 0; ri < rep; ri++) {
      if (is_cmp) {
        RunResult rp = run_one(eng, prompt, ngen, false, 0.f,  temp, topk, topp, seed);
        RunResult rs = run_one(eng, prompt, ngen, true,  pmin, temp, topk, topp, seed);
        int first_diff = -1;
        for (int i = 0; i < ngen; i++) {
          if (rp.out[i] != rs.out[i]) { first_diff = i; break; }
        }
        const bool match = (first_diff < 0);
        if (match) exact_ok++;
        total_pairs++;
        const double ratio = rs.tok_s / rp.tok_s;
        sum_plain_tps += rp.tok_s; sum_spec_tps += rs.tok_s;
        sum_paired_ratio += ratio; sum_avg_tok += rs.avg_step_toks;
        sum_plain_ms += rp.decode_ms; sum_spec_ms += rs.decode_ms;
        printf("[%zu/%zu rep=%d] %s | np=%zu n=%d | plain=%.2f tok/s (%.1fms) | dspark=%.2f tok/s (%.1fms, %.2f tok/step, acc=%d/%d) | speedup=%.2fx | parity=%s",
               fi + 1, files.size(), ri + 1, files[fi].c_str(), prompt.size(), ngen,
               rp.tok_s, rp.decode_ms, rs.tok_s, rs.decode_ms, rs.avg_step_toks, rs.n_acc_tot, rs.n_draft_tot,
               ratio, match ? "EXACT" : "DIFF");
        if (!match) printf("@%d(p=%d,s=%d)", first_diff, rp.out[first_diff], rs.out[first_diff]);
        printf("\n");
        fflush(stdout);
        if (outp && fi == 0 && ri == 0) {
          FILE* fo = fopen(outp, "w");
          if (fo) { for (int i = 0; i < (int)rs.out.size(); i++) fprintf(fo, "%d%s", rs.out[i], i + 1 < (int)rs.out.size() ? " " : "\n"); fclose(fo); }
        }
      } else {
        RunResult r = run_one(eng, prompt, ngen, is_dspark, pmin, temp, topk, topp, seed);
        printf("[%zu/%zu rep=%d] mode=%s | np=%zu n=%d | prefill=%.1fms | decode=%.1fms | %.2f tok/s | %.2f tok/step (acc=%d/%d)\n",
               fi + 1, files.size(), ri + 1, mode.c_str(), prompt.size(), ngen,
               r.prefill_ms, r.decode_ms, r.tok_s, r.avg_step_toks, r.n_acc_tot, r.n_draft_tot);
        fflush(stdout);
        if (outp && fi == 0 && ri == 0) {
          FILE* fo = fopen(outp, "w");
          if (fo) { for (int i = 0; i < (int)r.out.size(); i++) fprintf(fo, "%d%s", r.out[i], i + 1 < (int)r.out.size() ? " " : "\n"); fclose(fo); }
        }
      }
    }
  }

  if (is_cmp && total_pairs > 0) {
    printf("=== SUMMARY (%d pairs): parity=%d/%d | plain_mean=%.2f tok/s | dspark_mean=%.2f tok/s | paired_speedup=%.2fx | wall_time_ratio=%.2fx | avg_tok_per_step=%.2f ===\n",
           total_pairs, exact_ok, total_pairs,
           sum_plain_tps / total_pairs, sum_spec_tps / total_pairs,
           sum_paired_ratio / total_pairs, sum_plain_ms / sum_spec_ms, sum_avg_tok / total_pairs);
  }
  return (is_cmp && exact_ok != total_pairs) ? 2 : 0;
}

} } // namespace gguflash_ds41

int gf_run_deepseek41(int argc, char** argv) {
  return gguflash_ds41::run_cli(argc, argv);
}
