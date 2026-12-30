// GGUFlash model family: dense Qwen3 (8B target, DFlash v1 / 0.6B drafts)
#include "cuda/abi/sys.h"
namespace gguflash { namespace {
#include "engine/engine.cuh"
#include "engine/hf/hf_loader.cuh"
#include "cuda/kernels/prefill/qwen3_prefill.cuh"
#include "model/qwen3/engine.cuh"
#include "model/qwen3/dflash.cuh"
#include "model/qwen3/selftest.cuh"
#include "model/qwen3/serve.cuh"
#include "engine/lanes.cuh"
#include "engine/lanes_serve.cuh"
#include "model/qwen3/lanes.cuh"

int run(int argc, char** argv) {
  bool kv_paged = false, kv_q8 = false; size_t kv_pool_mb = 0;   // --kv q8: int8 target KV cache (codes + per-row scales)
    // --kv-paged [--kv-pool-mb N]: paged target KV cache (engine/kv_pool.cuh)
  int serve_lanes = 0;   // serve mode: --lanes N concurrent speculative lanes (auto = the family's measured cap, 2); 0: one request at a time
  if (getenv("GGUFLASH_NOPDL")) g_pdl = 0; if (getenv("GGUFLASH_PDLMASK")) g_pdlmask = (unsigned)strtoul(getenv("GGUFLASH_PDLMASK"), 0, 0);
  if (getenv("GGUFLASH_NW")) g_nw = atoi(getenv("GGUFLASH_NW")); if (getenv("GGUFLASH_NWD")) g_nw_deep = atoi(getenv("GGUFLASH_NWD"));
  const char* mpath = nullptr; const char* ids = nullptr; const char* listp = nullptr; int ngen = 128; std::string mode = "plain"; int maxctx = 4096, max_ctx_cap = 32768; bool ctx_auto = false; size_t cache_mb = 6144, reserve_mb = 4096;
  int dmax = 7, rep = 1, B = 4; const char* outp = nullptr; const char* checkp = nullptr; const char* dpath = nullptr; const char* dfpath = nullptr; float s_temp = 0.f, s_topp = 1.f; int s_topk = 0; unsigned long long s_seed = 1; int dfng = 4; double wide_thr = 0.08; int K = 0; int ngmin = 3, ngmax = 15, kmax = 7; double c_draft = 0.9, c_verify = 3.4;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "-m") mpath = argv[++i]; else if (a == "--list") listp = argv[++i]; else if (a == "--ids") ids = argv[++i]; else if (a == "-n") ngen = atoi(argv[++i]);
    else if (a == "--mode") mode = argv[++i]; else if (a == "--ctx") { if (std::string(argv[i + 1]) == "auto") { ctx_auto = true; i++; } else maxctx = atoi(argv[++i]); } else if (a == "--max-ctx") max_ctx_cap = atoi(argv[++i]); else if (a == "--kv") { const std::string v = argv[++i]; if (v == "q8") kv_q8 = true; else if (v != "f16") { fprintf(stderr, "--kv f16|q8\n"); return 1; } } else if (a == "--kv-paged") kv_paged = true; else if (a == "--kv-pool-mb") kv_pool_mb = (size_t)atol(argv[++i]); else if (a == "--lanes") { const std::string v = argv[++i]; serve_lanes = v == "auto" ? 2 : atoi(v.c_str()); } else if (a == "--cache-mb") cache_mb = (size_t)atol(argv[++i]); else if (a == "--reserve-mb") reserve_mb = (size_t)atol(argv[++i]);
    else if (a == "--draft") dmax = atoi(argv[++i]); else if (a == "--rep") rep = atoi(argv[++i]); else if (a == "-o") outp = argv[++i];
    else if (a == "--check") checkp = argv[++i]; else if (a == "-B") B = atoi(argv[++i]); else if (a == "--dm") dpath = argv[++i]; else if (a == "--df") dfpath = argv[++i]; else if (a == "--temp") s_temp = (float)atof(argv[++i]); else if (a == "--top-p") s_topp = (float)atof(argv[++i]); else if (a == "--top-k") s_topk = atoi(argv[++i]); else if (a == "--seed") s_seed = strtoull(argv[++i], 0, 10); else if (a == "--dfng") dfng = atoi(argv[++i]); else if (a == "--wide") wide_thr = atof(argv[++i]); else if (a == "-k") K = atoi(argv[++i]); else if (a == "--ngmin") ngmin = atoi(argv[++i]); else if (a == "--ngmax") ngmax = atoi(argv[++i]); else if (a == "--kmax") kmax = atoi(argv[++i]); else if (a == "--cd") c_draft = atof(argv[++i]); else if (a == "--cv") c_verify = atof(argv[++i]);
  }
  if (!mpath || (!ids && !listp && mode != "serve")) { fprintf(stderr, "usage: engine2 -m model.gguf --ids prompt_ids.txt -n N [--mode plain|ngram|batch -B n]\n"); return 1; }
  Gguf g = load_any(mpath);                      // GGUF file, or a Hugging Face checkpoint directory quantized on load (GGUFLASH_HF_QUANT=q8|q4km)
  if (getenv("GGUFLASH_SELFTEST_FMT")) {       // GEMV of every distinct quantization type found in this GGUF vs a CPU dequantization reference
    std::map<int, std::pair<double, std::string>> pick;
    for (auto& kv : g.tensors) { const Tensor& t = kv.second; int by, el; type_geom(t.type, by, el);
      if (t.dims.size() == 2 && by && t.dims[1] % 16 == 0 && t.dims[0] % 256 == 0) { double sz = (double)t.dims[0] * t.dims[1]; if (!pick.count(t.type) || sz < pick[t.type].first) pick[t.type] = {sz, kv.first}; } }
    if (getenv("GGUFLASH_SELFTEST_DEQ")) { for (auto& kv : pick) selftest_deq(g, kv.second.second); return 0; }
    for (auto& kv : pick) { printf("-- GGUF type %d: %s\n", kv.first, kv.second.second.c_str()); for (int R : {1, 8, 16}) selftest(g, nullptr, R, {kv.second.second}); }
    return 0;
  }
  auto t0 = std::chrono::steady_clock::now();
  int seqs = (mode == "batch") ? 16 : (mode == "lanes") ? B + 1 : (mode == "serve" && serve_lanes > 0) ? serve_lanes + 1 : 1;     // lanes: one slot per lane + a dummy slot for padding rows
  if (ctx_auto) {      // context planning from free GPU memory (weights + draft + runtime buffers + snapshot budget + reserve come off first)
    size_t freeb = 0, totalb = 0; CK(cudaMemGetInfo(&freeb, &totalb));
    size_t draft_b = 0; if (dfpath) { FILE* f = fopen((std::string(dfpath) + ".bin").c_str(), "rb"); if (f) { fseek(f, 0, SEEK_END); draft_b = (size_t)ftell(f); fclose(f); } }
    const size_t fixed = g.size + draft_b + (size_t)3 * (1ull << 30) + (cache_mb + reserve_mb) * (1ull << 20);
    const size_t kv_tok = (size_t)g.nval.at("qwen3.block_count") * 2 * (size_t)g.nval.at("qwen3.attention.head_count_kv") * (kv_q8 ? HD + 4 : HD * 2) + (size_t)5 * 2 * 8 * HD * 2;
    const size_t ctx_slots = serve_lanes > 0 ? (size_t)serve_lanes + 1 : 1;   // lanes serve: KV for every lane slot + the padding slot (and one draft cache per lane)
    long avail = (long)freeb - (long)fixed; maxctx = avail > 0 ? (int)std::min<size_t>((size_t)avail / (kv_tok * ctx_slots), (size_t)max_ctx_cap) : 0; maxctx = maxctx / 256 * 256;
    fprintf(stderr, "context plan: free %.1f GiB, weights %.1f GiB, draft %.1f GiB, cache %zu MiB, reserve %zu MiB -> max context %d tokens\n", freeb / 1073741824.0, g.size / 1073741824.0, draft_b / 1073741824.0, cache_mb, reserve_mb, maxctx);
    if (maxctx < 1024) { fprintf(stderr, "not enough free GPU memory for a usable context\n"); return 1; }
  }
  Model m = load_model(g, maxctx, seqs, kv_paged, kv_pool_mb, kv_q8);
  Engine e; e.init(m); e.kv_extra = (checkp ? 4096 : ngen) + 64;
  if (kv_paged) fprintf(stderr, "paged KV: %d pages of %d positions (%.1f MiB per page)\n", m.npages - 1, KV_PAGE, (double)m.L * 2 * m.NKV * KV_PAGE * HD * 2 / 1048576.0);
  if (s_temp > 0.f) e.enable_sampling(s_temp, s_topk, s_topp, s_seed);
  PF8* pf8 = nullptr;
  if (!getenv("GGUFLASH_NOBIGPF") && e.m.H == 4096 && e.m.G == 4) {
    pf8 = new PF8(); pf8->init(getenv("GGUFLASH_PFB") ? atoi(getenv("GGUFLASH_PFB")) : 1024);
    e.big_prefill = [&](int seq, const std::vector<int>& prompt, std::function<void(int, int)> on_chunk) -> int {
      const int n = (int)prompt.size(); int pos = e.prefill_start, first = -1;
      while (n - pos >= 128) {
        const int c = std::min(pf8->RB, n - pos); pf8->forward(e, seq, pos, &prompt[pos], c);
        if (on_chunk) for (int off = 0; off < c; off += 64) { const int cc = std::min(64, c - off);
          if (g_taps) CK(cudaMemcpyAsync(e.b.taps, pf8->taps + (size_t)off * 20480, (size_t)cc * 20480 * 4, cudaMemcpyDeviceToDevice, e.st));
          on_chunk(pos + off, cc); }
        if (pos + c >= n) first = pf8->head_token(e, seq, c, pos);
        pos += c;
      }
      if (pos < n) first = e.prefill_small(seq, prompt, on_chunk, pos);
      return first;
    };
  }
  fprintf(stderr, "loaded in %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  std::vector<std::string> plist; if (listp) { FILE* lf = fopen(listp, "r"); char buf[512]; while (lf && fgets(buf, 512, lf)) { std::string l = buf; while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back(); if (!l.empty()) plist.push_back(l); } if (lf) fclose(lf); if (!plist.empty()) rep = (int)plist.size(); }
  auto pick = [&](std::vector<int>& pr, int it) { if (plist.empty()) return true; pr = read_ids(plist[it].c_str()); if ((int)pr.size() + ngen + 32 > maxctx) { fprintf(stderr, "run %d: SKIP (prompt %zu too long for --ctx)\n", it, pr.size()); return false; } return true; };
  std::vector<int> prompt; if (mode != "serve") prompt = read_ids(plist.empty() ? ids : plist[0].c_str());
  if (mode != "serve" && !checkp && (int)prompt.size() + ngen + 32 > maxctx) { fprintf(stderr, "prompt (%zu) + generation (%d) does not fit --ctx %d; raise --ctx\n", prompt.size(), ngen, maxctx); return 1; }
  Engine* D = nullptr; Gguf gd;
  if (mode == "spec") {
    if (!dpath) { fprintf(stderr, "spec mode needs --dm draft.gguf\n"); return 1; }
    if (K > 0 && ngmin == 3 && getenv("GGUFLASH_NONG")) ngmin = 0;
    gd = load_gguf(dpath); Model dm = load_model(gd, maxctx, 1); D = new Engine(); D->init(dm, e.st);
    fprintf(stderr, "draft model loaded: %d layers hidden %d\n", dm.L, dm.H);
  }
  if (getenv("GGUFLASH_SAMPLETEST")) {   // empirical distribution of sample_rows on a real logits row vs the CPU reference of the same rule
    if (s_temp <= 0.f) { fprintf(stderr, "SAMPLETEST needs --temp > 0\n"); return 1; }
    e.prefill(0, prompt);
    const int n0 = (int)prompt.size(), lastc = n0 - ((n0 - 1) / PREFILL_CHUNK) * PREFILL_CHUNK, V = e.m.V, N = 20000;
    std::vector<float> lg(V); CK(cudaMemcpy(lg.data(), e.b.logits + (size_t)(lastc - 1) * V, (size_t)V * 4, cudaMemcpyDeviceToHost));
    int* dout; CK(cudaMalloc(&dout, N * 4));
    sample_rows<<<N, 1024>>>(e.b.logits + (size_t)(lastc - 1) * V, V, 0, e.b.sp, e.b.ctl, dout, e.b.hist, 0, 1);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<int> o(N); CK(cudaMemcpy(o.data(), dout, N * 4, cudaMemcpyDeviceToHost));
    std::vector<int> idx(V); for (int i = 0; i < V; i++) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    const int K = s_topk > 0 ? std::min(s_topk, 64) : 64;
    std::vector<double> pr(K); double Z = 0; for (int i = 0; i < K; i++) { pr[i] = exp((lg[idx[i]] - lg[idx[0]]) / (double)s_temp); Z += pr[i]; }
    int mm = K; if (s_topp < 1.f) { double c = 0; for (int i = 0; i < K; i++) { c += pr[i] / Z; if (c >= s_topp) { mm = i + 1; break; } } }
    double Z2 = 0; for (int i = 0; i < mm; i++) Z2 += pr[i];
    std::map<int, int> cnt; for (int t : o) cnt[t]++;
    int outside = 0; for (auto& kv : cnt) { bool in = false; for (int i = 0; i < mm; i++) if (idx[i] == kv.first) in = true; if (!in) outside += kv.second; }
    double tv = 0, maxsig = 0;
    for (int i = 0; i < mm; i++) {
      double pe = pr[i] / Z2, ph = (double)cnt[idx[i]] / N; tv += fabs(pe - ph) * 0.5;
      double sg = sqrt(std::max(1e-12, pe * (1 - pe) / N)); maxsig = std::max(maxsig, fabs(ph - pe) / sg);
    }
    printf("SAMPLETEST T=%.2f top_k=%d top_p=%.2f: candidates kept %d, samples outside candidate set %d, total-variation distance %.4f, max deviation %.2f sigma (N=%d)\n", s_temp, K, s_topp, mm, outside, tv, maxsig, N);
    printf("  top5: "); for (int i = 0; i < 5 && i < mm; i++) printf("tok %d p=%.4f emp=%.4f | ", idx[i], pr[i] / Z2, (double)cnt[idx[i]] / N); printf("\n");
    return 0;
  }
  if (getenv("GGUFLASH_SELFTEST")) { for (int R : {1, 8, 16, 33, 64}) selftest(g, &e, R); return 0; }
  if (getenv("GGUFLASH_BENCHROWS")) {
    std::vector<int> toks(64, 1000); e.prefill(0, prompt);
    for (int R : {1, 2, 4, 8, 16, 32, 64}) {
      e.ctl_consecutive(0, (int)prompt.size(), toks.data(), R);
      cudaGraphExec_t gx = e.graph(R, 0);
      CK(cudaGraphLaunch(gx, e.st)); CK(cudaStreamSynchronize(e.st));
      cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
      cudaEventRecord(a, e.st); for (int i = 0; i < 50; i++) CK(cudaGraphLaunch(gx, e.st)); cudaEventRecord(b, e.st); CK(cudaEventSynchronize(b));
      float ms; cudaEventElapsedTime(&ms, a, b);
      printf("R=%2d forward %.3f ms  => %.1f tok/s if every row were a useful token\n", R, ms / 50, R * 50 / ms * 1000);
    }
    return 0;
  }
  if (checkp) {
    std::vector<int> ref = read_ids(checkp);
    std::vector<int> seq = prompt; for (size_t i = 0; i + 1 < ref.size(); i++) seq.push_back(ref[i]);
    if ((int)seq.size() + 64 > maxctx) { fprintf(stderr, "prompt + reference (%zu) does not fit --ctx %d; raise --ctx\n", seq.size(), maxctx); return 1; }
    int pos = 0, n = (int)seq.size(), bad = 0, tot = 0; std::vector<float> lg(e.m.V); FILE* kl_fp = getenv("GGUFLASH_KLDUMP") ? fopen(getenv("GGUFLASH_KLDUMP"), "wb") : nullptr;   // logits of every scored position (KL studies)
    e.kv_begin(0, n + 64);                       // paged KV: the whole teacher-forced sequence (no-op for the contiguous cache)
    while (pos < n) {
      int c = std::min(PREFILL_CHUNK, n - pos), out[MAXR];
      e.run_rows(0, pos, &seq[pos], c, out);
      for (int i = 0; i < c; i++) {
        int gp = pos + i; if (gp < (int)prompt.size() - 1) continue;
        int want = ref[gp - ((int)prompt.size() - 1)]; tot++; if (kl_fp) { CK(cudaMemcpy(lg.data(), e.b.logits + (size_t)i * e.m.V, e.m.V * 4, cudaMemcpyDeviceToHost)); fwrite(lg.data(), 4, e.m.V, kl_fp); }
        if (out[i] != want) {
          bad++;
          CK(cudaMemcpy(lg.data(), e.b.logits + (size_t)i * e.m.V, e.m.V * 4, cudaMemcpyDeviceToHost));
          printf("mismatch at gen idx %d: got %d (%.3f) want %d (%.3f)\n", gp - ((int)prompt.size() - 1), out[i], lg[out[i]], want, lg[want]);
        }
      }
      pos += c;
    }
    if (kl_fp) fclose(kl_fp); printf("CHECK agree %d/%d\n", tot - bad, tot);
    return 0;
  }
  if (mode == "batch") {
    // B independent sequences: row b uses the prompt with its first token replaced by (prompt[0]+b) for diversity
    std::vector<std::vector<int>> prompts(B); std::vector<int> first(B), pos(B);
    for (int b = 0; b < B; b++) { prompts[b] = prompt; if (b) prompts[b][0] = prompt[0] + b * 7; }
    for (int it = 0; it < rep; it++) {
      for (int b = 0; b < B; b++) { first[b] = e.prefill(b, prompts[b]); pos[b] = (int)prompts[b].size(); }
      e.ctl_batched(first.data(), pos.data(), B);
      CK(cudaStreamSynchronize(e.st));
      int R = bucket(B); cudaGraphExec_t gx = e.graph(R, 1);
      CK(cudaStreamSynchronize(e.st));
      auto td0 = std::chrono::steady_clock::now();
      for (int i = 0; i < ngen - 1; i++) CK(cudaGraphLaunch(gx, e.st));
      std::vector<int> h((size_t)(ngen - 1) * MAXR);
      CK(cudaMemcpyAsync(h.data(), e.b.hist, h.size() * 4, cudaMemcpyDeviceToHost, e.st));
      CK(cudaStreamSynchronize(e.st));
      double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
      printf("batch B=%2d: %d steps in %.3fs = %.1f steps/s, aggregate %.1f tok/s (per-seq %.1f)\n", B, ngen - 1, td, (ngen - 1) / td, B * (ngen - 1) / td, (ngen - 1) / td);
      if (outp) { for (int b = 0; b < B; b++) { std::string fn = std::string(outp) + "." + std::to_string(b); FILE* f = fopen(fn.c_str(), "w"); fprintf(f, "%d\n", first[b]); for (int i = 0; i < ngen - 1; i++) fprintf(f, "%d\n", h[(size_t)i * MAXR + b]); fclose(f); } }
    }
    return 0;
  }
  if (mode == "lanes") {            // speculation x batching: -B lanes (1..16), prompts from --list admitted as lanes free up (engine/lanes.cuh)
    if (!dfpath) { fprintf(stderr, "lanes mode needs --df PREFIX\n"); return 1; }
    if (B < 1 || B > 16) { fprintf(stderr, "-B 1..16 lanes\n"); return 1; }
    g_taps = true; DFlash* DF0 = new DFlash(); DF0->load(dfpath, maxctx); fprintf(stderr, "dflash draft loaded\n");
    std::vector<std::vector<int>> prompts;
    if (plist.empty()) { std::vector<int> p0 = read_ids(ids); for (int b = 0; b < B; b++) { prompts.push_back(p0); if (b) prompts.back()[0] = p0[0] + b * 7; } }
    else for (size_t i = 0; i < plist.size(); i++) { std::vector<int> pr = read_ids(plist[i].c_str()); if ((int)pr.size() + ngen + 32 > maxctx) { fprintf(stderr, "prompt %zu too long, skipped\n", i); pr.clear(); } prompts.push_back(pr); }
    Lanes8::dfng = dfng;
    return run_lanes<Lanes8>(e, DF0, B, maxctx, ngen, prompts, outp);
  }
  if (mode == "serve") {
    if (!dfpath) { fprintf(stderr, "serve mode needs --df PREFIX\n"); return 1; }
    g_taps = true; DFlash* DFs = new DFlash(); DFs->load(dfpath, maxctx); fprintf(stderr, "dflash draft loaded\n");
    if (serve_lanes > 0) { if (serve_lanes > 16) { fprintf(stderr, "--lanes 1..16\n"); return 1; } Lanes8::dfng = dfng; return run_lanes_serve<Lanes8>(e, DFs, "qwen3-8b", serve_lanes, maxctx, cache_mb << 20); }
    Serve8 sv(e, *DFs, maxctx, cache_mb << 20, wide_thr, dfng); sv.run(); return 0;
  }
  DFlash* DF = nullptr;
  if (mode == "dflash") {
    if (!dfpath) { fprintf(stderr, "dflash mode needs --df PREFIX\n"); return 1; }
    g_taps = true; DF = new DFlash(); DF->load(dfpath, maxctx); fprintf(stderr, "dflash draft loaded\n");
  }
  std::vector<int> gen; double best_tps = 0;
  for (int it = 0; it < rep; it++) {
    if (!pick(prompt, it)) continue;
    gen.clear();
    auto tp0 = std::chrono::steady_clock::now();
    int first = (mode == "dflash") ? 0 : e.prefill(0, prompt);
    double tpre = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    gen.push_back(first);
    int pos = (int)prompt.size();
    auto td0 = std::chrono::steady_clock::now();
    long cycles = 0, accepted = 0;
    if (mode == "plain") {
      e.ctl_batched(&first, &pos, 1);
      cudaGraphExec_t gx = e.graph(1, 1);
      CK(cudaStreamSynchronize(e.st));
      td0 = std::chrono::steady_clock::now();
      for (int i = 0; i < ngen - 1; i++) CK(cudaGraphLaunch(gx, e.st));
      std::vector<int> h((size_t)(ngen - 1) * MAXR);
      CK(cudaMemcpyAsync(h.data(), e.b.hist, h.size() * 4, cudaMemcpyDeviceToHost, e.st));
      CK(cudaStreamSynchronize(e.st));
      for (int i = 0; i < ngen - 1; i++) gen.push_back(h[(size_t)i * MAXR]);
    } else if (mode == "dflash") {
      int n0 = (int)prompt.size(), last = e.prefill(0, prompt, [&](int p0, int c) { DF->ctx_update(e, p0, c); });
      CK(cudaStreamSynchronize(e.st));
      gen[0] = last; first = last; int anchor = last; pos = n0;
      int *ho_t, *ho_d; CK(cudaMallocHost(&ho_t, MAXR * 4)); CK(cudaMallocHost(&ho_d, 16 * 4));
      td0 = std::chrono::steady_clock::now();
      long dr_acc = 0;
      std::vector<int> seq = prompt; seq.push_back(first);
      long n_ng = 0, n_df = 0, acc_ng = 0, acc_df = 0, tok_ng = 0, n_wide = 0; double s7 = 0.5;
      cudaEvent_t tev[5]; for (auto& ev : tev) cudaEventCreate(&ev); double t_ctx = 0, t_blk = 0, t_ver = 0, t_gap = 0; long n_t = 0;
      while ((int)gen.size() < ngen) {
        int d[MAXR]; int nd = (dfng > 0) ? ngram_draft(seq, 15, dfng, d) : 0;
        int a = 0;
        if (nd > 0) {                                   // long suffix match: verify the lookup chain (no draft cost)
          int toks[MAXR]; toks[0] = anchor; for (int i = 0; i < nd; i++) toks[1 + i] = d[i];
          int Rv = bucket(nd + 1);
          e.ctl_consecutive(0, pos, toks, 1 + nd);
          CK(cudaGraphLaunch(e.graph(Rv, 0, nspl_for(pos + Rv)), e.st));
          CK(cudaMemcpyAsync(ho_t, e.b.out, Rv * 4, cudaMemcpyDeviceToHost, e.st));
          CK(cudaStreamSynchronize(e.st));
          while (a < nd && d[a] == ho_t[a]) a++;
          n_ng++; acc_ng += a; tok_ng += nd;
        } else {                                        // DFlash block draft
          const bool prof = getenv("GGUFLASH_PROF") != nullptr;
          if (prof) cudaEventRecord(tev[0], e.st);
          // verify width: 16 rows when long accepted runs are common (or while exploring), else 8 rows (cheaper pass)
          const bool wide = (s7 >= wide_thr) || (n_df % 12 == 0);
          const int Rv = wide ? 16 : 8, mdr = Rv - 1;
          e.ctl_consecutive(0, pos, &anchor, 1);
          DF->run_block(e, pos, anchor);
          if (prof) cudaEventRecord(tev[1], e.st);
          CK(cudaGraphLaunch(e.graph(Rv, 0, nspl_for(pos + Rv)), e.st));
          if (prof) cudaEventRecord(tev[2], e.st);
          CK(cudaMemcpyAsync(ho_t, e.b.out, Rv * 4, cudaMemcpyDeviceToHost, e.st));
          CK(cudaMemcpyAsync(ho_d, DF->dout, 15 * 4, cudaMemcpyDeviceToHost, e.st));
          CK(cudaStreamSynchronize(e.st));
          while (a < mdr && ho_d[a] == ho_t[a]) a++;
          s7 = 0.85 * s7 + 0.15 * (a >= 7 ? 1.0 : 0.0);
          n_df++; acc_df += a; if (wide) n_wide++;
          if (prof) { float x1, x2; cudaEventElapsedTime(&x1, tev[0], tev[1]); cudaEventElapsedTime(&x2, tev[1], tev[2]); t_blk += x1; t_ver += x2; n_t++; }
        }
        for (int i = 0; i <= a; i++) { gen.push_back(ho_t[i]); seq.push_back(ho_t[i]); }
        DF->ctx_update(e, pos, a + 1);
        pos += a + 1; anchor = ho_t[a]; cycles++; accepted += a;
      }
      fprintf(stderr, "  ngram cycles %ld (acc %ld/%ld)  dflash cycles %ld (acc %ld, tau %.2f, %ld wide)\n", n_ng, acc_ng, tok_ng, n_df, acc_df, n_df ? 1.0 + (double)acc_df / n_df : 0.0, n_wide);
      if (n_t) fprintf(stderr, "  per-cycle GPU time: block-draft(+ctl) %.3f ms, verify16 %.3f ms\n", t_blk / n_t, t_ver / n_t);
      gen.resize(ngen);
    } else if (mode == "spec") {
      D->prefill(0, prompt);
      std::vector<int> seq = prompt; seq.push_back(first);           // committed tokens; seq.back() is the anchor
      int n_d = pos;                                                 // draft KV valid for positions < n_d
      int *ho_t, *ho_d; CK(cudaMallocHost(&ho_t, MAXR * 4)); CK(cudaMallocHost(&ho_d, (size_t)16 * MAXR * 4));
      double p_hat = 0.7; long n_ng = 0, n_dr = 0, acc_ng = 0, acc_dr = 0, ng_tok = 0, dr_tok = 0;
      td0 = std::chrono::steady_clock::now();
      while ((int)gen.size() < ngen) {
        const int anchor = seq.back();
        int d[MAXR]; int nd = ngmin > 0 ? ngram_draft(seq, ngmax, ngmin, d) : 0;
        int a = 0, Rv, kused; const int kfixed = K;
        if (nd > 0) {
          // prompt-lookup chain: free to propose, verified in one multi-row pass
          int toks[MAXR]; toks[0] = anchor; for (int i = 0; i < nd; i++) toks[1 + i] = d[i];
          e.ctl_consecutive(0, pos, toks, 1 + nd);
          Rv = bucket(nd + 1);
          CK(cudaGraphLaunch(e.graph(Rv, 0), e.st));
          CK(cudaMemcpyAsync(ho_t, e.b.out, Rv * 4, cudaMemcpyDeviceToHost, e.st));
          CK(cudaStreamSynchronize(e.st));
          while (a < nd && d[a] == ho_t[a]) a++;
          kused = nd; n_ng++; acc_ng += a; ng_tok += nd;
        } else {
          // adaptive number of drafted tokens: maximize E[tokens]/cycle-time under a geometric acceptance model
          int k = 1; double best = 0;
          for (int kk = 1; kk <= kmax; kk++) {
            double e_tok = (1.0 - pow(p_hat, kk + 1)) / (1.0 - p_hat);
            double t = kk * c_draft + c_verify;
            if (e_tok / t > best) { best = e_tok / t; k = kk; }
          }
          if (kfixed > 0) k = kfixed;
          // catch the draft model up on committed tokens it has not consumed (anchor included), 16 rows at a time
          int c = pos - n_d + 1;
          while (c > 16) { D->ctl_consecutive(0, n_d, &seq[n_d], 16); CK(cudaGraphLaunch(D->graph(16, 0), e.st)); n_d += 16; c -= 16; }
          D->ctl_consecutive(0, n_d, &seq[n_d], c);
          CK(cudaGraphLaunch(D->graph(bucket(c), 2), e.st));
          for (int i = 1; i < k; i++) CK(cudaGraphLaunch(D->graph(1, 1), e.st));
          Rv = bucket(k + 1);
          e.ctl_consecutive(0, pos, &seq[pos], 1);
          copy_drafts<<<1, 32, 0, e.st>>>(D->b.hist, e.b.ctl, k);
          CK(cudaGraphLaunch(e.graph(Rv, 0), e.st));
          CK(cudaMemcpyAsync(ho_t, e.b.out, Rv * 4, cudaMemcpyDeviceToHost, e.st));
          CK(cudaMemcpyAsync(ho_d, D->b.hist, (size_t)k * MAXR * 4, cudaMemcpyDeviceToHost, e.st));
          CK(cudaStreamSynchronize(e.st));
          while (a < k && ho_d[(size_t)a * MAXR] == ho_t[a]) a++;
          kused = k; n_dr++; acc_dr += a; dr_tok += k;
          double obs = (double)a / (a + (a < k ? 1 : 0));
          p_hat = std::min(0.97, std::max(0.05, 0.8 * p_hat + 0.2 * obs));
          // draft consumed anchor, d1..d_{k-1}: valid for positions < pos + min(a, k-1) + 1
          n_d = pos + std::min(a, k - 1) + 1;
        }
        for (int i = 0; i <= a; i++) { gen.push_back(ho_t[i]); seq.push_back(ho_t[i]); }
        pos += a + 1; cycles++; accepted += a; (void)kused;
      }
      gen.resize(ngen);
      fprintf(stderr, "  ngram cycles %ld (acc %ld/%ld)  draft cycles %ld (acc %ld/%ld)\n", n_ng, acc_ng, ng_tok, n_dr, acc_dr, dr_tok);
    } else {
      std::vector<int> hist = prompt; hist.push_back(first);
      int anchor = first;
      while ((int)gen.size() < ngen) {
        int d[MAXR]; int nd = ngram_draft(hist, dmax, 2, d);
        int toks[MAXR]; toks[0] = anchor; for (int i = 0; i < nd; i++) toks[1 + i] = d[i];
        int out[MAXR];
        e.run_rows(0, pos, toks, 1 + nd, out);
        int a = 0; while (a < nd && d[a] == out[a]) a++;
        for (int i = 0; i <= a; i++) { gen.push_back(out[i]); hist.push_back(out[i]); }
        anchor = out[a]; pos += a + 1; cycles++; accepted += a;
      }
      gen.resize(ngen);
    }
    double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    double tps = (ngen - 1) / td; best_tps = std::max(best_tps, tps);
    if (outp && !plist.empty()) { std::string fn = std::string(outp) + "." + std::to_string(it); FILE* f = fopen(fn.c_str(), "w"); for (int t : gen) fprintf(f, "%d\n", t); fclose(f); }
    fprintf(stderr, "run %d: prefill %.3fs (%zu tok), decode %d tok in %.3fs = %.1f tok/s", it, tpre, prompt.size(), ngen - 1, td, tps);
    if (cycles) fprintf(stderr, "  tokens/cycle=%.3f cycles=%ld", (double)(accepted + cycles) / cycles, cycles);
    fprintf(stderr, "\n");
  }
  printf("BEST_TPS %.1f\n", best_tps);
  if (outp) { FILE* f = fopen(outp, "w"); for (int t : gen) fprintf(f, "%d\n", t); fclose(f); }
  return 0;
}



} }  // namespace gguflash::(anonymous)
int gf_run_qwen3(int argc, char** argv) { return gguflash::run(argc, argv); }
