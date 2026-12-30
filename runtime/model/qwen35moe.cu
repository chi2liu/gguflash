// GGUFlash model family: Qwen3.6-35B-A3B (hybrid + 256-expert MoE), DFlash2 draft
#include "cuda/abi/sys.h"
namespace gguflash { namespace {
#include "engine/engine.cuh"
#include "model/qwen35moe/dims.cuh"
#include "model/qwen35moe/kernels.cuh"
#include "model/qwen35moe/model.cuh"
#include "model/qwen35moe/prefill.cuh"
#include "model/qwen35moe/dflash2.cuh"
#include "model/vision/muse_tower.cuh"
#include "engine/vision.cuh"
#include "engine/serve_hybrid.cuh"
#include "engine/lanes.cuh"
#include "engine/lanes_serve.cuh"
#include "model/qwen35moe/lanes.cuh"

using VisCtxF = VisCtx<E36, Q_H>;
static VisCtxF* g_vc = nullptr;                    // the image context of the prompt being prefilled (nullptr: text only)
static std::string g_mmproj; static std::vector<ImgReq> g_cli_imgs;
int run(int argc, char** argv) {
  bool kv_paged = false, kv_q8 = false; size_t kv_pool_mb = 0;   // --kv q8: int8 target KV cache (codes + per-row scales)
    // --kv-paged [--kv-pool-mb N]: paged target KV cache (engine/kv_pool.cuh)
  int serve_lanes = 0;   // serve mode: --lanes N concurrent speculative lanes (auto = the family's measured cap, 3); 0: one request at a time
  const char* mpath = nullptr; const char* ids = nullptr; const char* checkp = nullptr; const char* outp = nullptr;
  int max_ctx_cap = 32768; bool ctx_auto = false; size_t cache_mb = 6144, reserve_mb = 4096;
  int ngen = 128, maxctx = 4096, rep = 1, ngmax = 7, B = 1; const char* listp = nullptr; const char* dfpath = nullptr; std::string mode = "plain"; float temp = 0.f, topp = 1.f; int topk = 0; unsigned long long seed = 1;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "-m") mpath = argv[++i]; else if (a == "--ids") ids = argv[++i]; else if (a == "-n") ngen = atoi(argv[++i]); else if (a == "--ctx") { if (std::string(argv[i + 1]) == "auto") { ctx_auto = true; i++; } else maxctx = atoi(argv[++i]); } else if (a == "--max-ctx") max_ctx_cap = atoi(argv[++i]); else if (a == "--kv") { const std::string v = argv[++i]; if (v == "q8") kv_q8 = true; else if (v != "f16") { fprintf(stderr, "--kv f16|q8\n"); return 1; } } else if (a == "--kv-paged") kv_paged = true; else if (a == "--kv-pool-mb") kv_pool_mb = (size_t)atol(argv[++i]); else if (a == "--lanes") { const std::string v = argv[++i]; serve_lanes = v == "auto" ? 3 : atoi(v.c_str()); } else if (a == "--cache-mb") cache_mb = (size_t)atol(argv[++i]); else if (a == "--reserve-mb") reserve_mb = (size_t)atol(argv[++i]);
    else if (a == "--list") listp = argv[++i]; else if (a == "-B") B = atoi(argv[++i]); else if (a == "--mode") mode = argv[++i]; else if (a == "--rep") rep = atoi(argv[++i]); else if (a == "--ngmax") ngmax = atoi(argv[++i]); else if (a == "--df") dfpath = argv[++i]; else if (a == "--check") checkp = argv[++i]; else if (a == "-o") outp = argv[++i];
    else if (a == "--mmproj") g_mmproj = argv[++i]; else if (a == "--image") { ImgReq r; r.h = atoi(argv[++i]); r.w = atoi(argv[++i]); r.path = argv[++i]; g_cli_imgs.push_back(r); }
    else if (a == "--temp") temp = (float)atof(argv[++i]); else if (a == "--top-p") topp = (float)atof(argv[++i]); else if (a == "--top-k") topk = atoi(argv[++i]); else if (a == "--seed") seed = strtoull(argv[++i], 0, 10);
  }
  if (!mpath || (!ids && !listp && mode != "serve")) { fprintf(stderr, "usage: gguflash -m model.gguf --ids prompt_ids.txt [-n N] [--check ref.txt]\n"); return 1; }
  if (getenv("GGUFLASH_NW")) g_nw = atoi(getenv("GGUFLASH_NW")); if (getenv("GGUFLASH_NOPDL")) g_pdl = 0;
  if (getenv("GGUFLASH_TAPS")) g_taps36 = true;
  Gguf g = load_gguf(mpath);
  auto t0 = std::chrono::steady_clock::now();
  if (mode != "batch" && mode != "lanes") B = 1;
  if (B > 16) { fprintf(stderr, "-B up to 16\n"); return 1; }
  if (ctx_auto) {      // context planning: weights + draft + runtime buffers + big-prefill workspace + snapshot budget + reserve come off the free memory; the rest is KV for one working sequence
    size_t freeb = 0, totalb = 0; CK(cudaMemGetInfo(&freeb, &totalb));
    size_t draft_b = 0; if (dfpath) { FILE* f = fopen((std::string(dfpath) + ".bin").c_str(), "rb"); if (f) { fseek(f, 0, SEEK_END); draft_b = (size_t)ftell(f); fclose(f); } }
    const size_t fixed = g.size + draft_b + (size_t)9 * (1ull << 30) + (cache_mb + reserve_mb) * (1ull << 20);
    const size_t kv_tok = (size_t)10 * 2 * Q_NKV * (kv_q8 ? Q_HD + 4 : Q_HD * 2) + (size_t)DraftDimsMoe::D_DL * 2 * 8 * HD * 2;
    const size_t ctx_slots = serve_lanes > 0 ? (size_t)serve_lanes + 1 : 1;   // lanes serve: KV for every lane slot + the padding slot (and one draft cache per lane)       // target attention layers + draft layers, bytes per token
    long avail = (long)freeb - (long)fixed; maxctx = avail > 0 ? (int)std::min<size_t>((size_t)avail / (kv_tok * ctx_slots), (size_t)max_ctx_cap) : 0; maxctx = maxctx / 256 * 256;
    fprintf(stderr, "context plan: free %.1f GiB, weights %.1f GiB, draft %.1f GiB, cache %zu MiB, reserve %zu MiB -> max context %d tokens\n", freeb / 1073741824.0, g.size / 1073741824.0, draft_b / 1073741824.0, cache_mb, reserve_mb, maxctx);
    if (maxctx < 1024) { fprintf(stderr, "not enough free GPU memory for a usable context\n"); return 1; }
  }
  M36 m = load36(g, maxctx, mode == "lanes" ? B + 1 : (mode == "serve" && serve_lanes > 0) ? serve_lanes + 1 : bucket(B), kv_paged, kv_pool_mb, kv_q8); E36 e; e.init(m); e.kv_extra = (checkp ? 4096 : ngen) + 64;
  if (kv_paged) fprintf(stderr, "paged KV: %d pages of %d positions\n", m.npages - 1, KV_PAGE);   // lanes: one slot per lane + a dummy slot for padding rows
  if (temp > 0.f) e.enable_sampling(temp, topk, topp, seed);
  PF36* pf = nullptr;
  if (!g_mmproj.empty()) { VT = vis::load_any_tower(g_mmproj.c_str()); fprintf(stderr, "vision tower loaded (projection %d)\n", VT->proj); }
  if (!getenv("GGUFLASH_NOBIGPF")) {
    pf = new PF36(); pf->init(getenv("GGUFLASH_PFB") ? atoi(getenv("GGUFLASH_PFB")) : 4096);
    e.big_prefill = [&](const std::vector<int>& prompt, std::function<void(int, int)> on_chunk) -> int {
      if (g_vc) return vision_prefill(e, *pf, *g_vc, prompt, on_chunk, g_taps36, TAPW);
      const int n = (int)prompt.size(); int pos = e.prefill_start, first = -1;
      while (n - pos >= 128) {
        const int c = std::min(pf->RB, n - pos); pf->forward(e, pos, &prompt[pos], c);
        if (on_chunk) {                                        // the draft's context pass wants the taps in e.b.taps, 64 rows at a time
          for (int off = 0; off < c; off += 64) { const int cc = std::min(64, c - off);
            if (g_taps36) CK(cudaMemcpyAsync(e.b.taps, pf->taps + (size_t)off * TAPW, (size_t)cc * TAPW * 4, cudaMemcpyDeviceToDevice, e.st));
            on_chunk(pos + off, cc); }
        }
        if (pos + c >= n) { if (getenv("GGUFLASH_DBG_TAPS")) dbg_print_taps(pf->taps, c - 1, "big"); first = pf->head_token(e, c, pos); }
        pos += c;
      }
      if (pos < n) first = e.prefill_small(prompt, on_chunk, pos);
      return first;
    };
  }

  fprintf(stderr, "loaded in %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  std::vector<std::string> plist; if (listp) { FILE* lf = fopen(listp, "r"); char buf[512]; while (lf && fgets(buf, 512, lf)) { std::string l = buf; while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back(); if (!l.empty()) plist.push_back(l); } if (lf) fclose(lf); if (!plist.empty()) rep = (int)plist.size(); }
  auto pick = [&](std::vector<int>& pr, int it) { if (plist.empty()) return true; pr = read_ids(plist[it].c_str()); if ((int)pr.size() + ngen + 16 > maxctx) { fprintf(stderr, "run %d: SKIP (prompt %zu too long for --ctx)\n", it, pr.size()); return false; } fprintf(stderr, "run %d: prompt %s (%zu tok)\n", it, plist[it].c_str(), pr.size()); return true; };
  std::vector<int> prompt; if (mode != "serve") prompt = read_ids(plist.empty() ? ids : plist[0].c_str());
  if (mode == "vembed") {          // dump the image embeddings of all --image inputs ([rows, hidden] float32) to -o FILE (tower check against a reference)
    if (g_cli_imgs.empty() || !outp) { fprintf(stderr, "vembed needs --image and -o FILE\n"); return 1; }
    std::vector<int> P; for (auto& im : g_cli_imgs) P.insert(P.end(), (size_t)(im.h / 32) * (im.w / 32), IMG_PAD);
    VisCtxF vc; const std::string err = vc.build(e, P, g_cli_imgs); if (!err.empty()) { fprintf(stderr, "image error: %s\n", err.c_str()); return 1; }
    vc.ensure(e); std::vector<float> h(vc.rows * (size_t)Q_H); CK(cudaMemcpy(h.data(), vc.emb, h.size() * 4, cudaMemcpyDeviceToHost));
    FILE* f = fopen(outp, "wb"); fwrite(h.data(), 4, h.size(), f); fclose(f); printf("VEMBED %zu tokens x %d\n", vc.rows, Q_H); return 0;
  }
  VisCtxF cli_vc;                                   // CLI image input: --image H W FILE (repeatable); the prompt holds one <|image_pad|> per image token
  if (!g_cli_imgs.empty()) {
    if (!pf) { fprintf(stderr, "image input needs the large-batch prefill (unset GGUFLASH_NOBIGPF)\n"); return 1; }
    const std::string err = cli_vc.build(e, prompt, g_cli_imgs); if (!err.empty()) { fprintf(stderr, "image error: %s\n", err.c_str()); return 1; }
    g_vc = &cli_vc; e.force_big = true;
  }
  if (mode == "vcheck") {          // teacher-forced check with an image prompt: prefill through the vision path, then feed the reference tokens and compare next-token distributions
    if (!checkp || g_cli_imgs.empty()) { fprintf(stderr, "vcheck needs --check REF.txt and --image\n"); return 1; }
    std::vector<int> ref = read_ids(checkp); const int V = e.m.V, n = (int)prompt.size(); std::vector<float> lg(V);
    auto row_report = [&](int j, const float* l, int ref_tok) {     // logprobs of our top-2 and of the reference token
      double mx = -1e30; for (int v = 0; v < V; v++) mx = std::max(mx, (double)l[v]); double se = 0; for (int v = 0; v < V; v++) se += exp((double)l[v] - mx); const double lse = mx + log(se);
      int i1 = 0, i2 = -1; for (int v = 1; v < V; v++) { if (l[v] > l[i1]) { i2 = i1; i1 = v; } else if (i2 < 0 || l[v] > l[i2]) i2 = v; }
      printf("VC %d top1 %d %.4f top2 %d %.4f ref %d %.4f %s gap_top12 %.4f gap_ref %.4f\n", j, i1, l[i1] - lse, i2, l[i2] - lse, ref_tok, l[ref_tok] - lse, i1 == ref_tok ? "MATCH" : "DIFF", l[i1] - l[i2], l[i1] - l[ref_tok]);
      return i1 == ref_tok;
    };
    e.reset_state(); e.prefill(prompt, nullptr); CK(cudaStreamSynchronize(e.st));
    CK(cudaMemcpy(lg.data(), e.b.logits, (size_t)V * 4, cudaMemcpyDeviceToHost)); int agree = row_report(0, lg.data(), ref[0]), tot = 1;
    std::vector<int> feed(ref.begin(), ref.end() - 1); int pos = n;
    for (size_t idx = 0; idx < feed.size(); idx += 64) {
      const int c = (int)std::min<size_t>(64, feed.size() - idx); int out[MAXR]; e.run_rows(pos, &feed[idx], c, out, 0);
      for (int i = 0; i < c; i++) { CK(cudaMemcpy(lg.data(), e.b.logits + (size_t)i * V, (size_t)V * 4, cudaMemcpyDeviceToHost)); agree += row_report((int)idx + i + 1, lg.data(), ref[idx + i + 1]); tot++; }
      pos += c;
    }
    printf("VCHECK agree %d/%d\n", agree, tot); return 0;
  }
  if (mode != "serve" && (int)prompt.size() + ngen + 16 > maxctx) { fprintf(stderr, "prompt (%zu) + generation (%d) does not fit --ctx %d; raise --ctx\n", prompt.size(), ngen, maxctx); return 1; }

  if (mode == "lanes") {            // speculation x batching: -B lanes (1..16), prompts from --list admitted as lanes free up (engine/lanes.cuh)
    if (!dfpath) { fprintf(stderr, "lanes mode needs --df PREFIX\n"); return 1; }
    if (B < 1 || B > 16) { fprintf(stderr, "-B 1..16 lanes\n"); return 1; }
    g_taps36 = true; DF36* DF0 = new DF36(); DF0->load(dfpath, maxctx); fprintf(stderr, "DFlash2 draft loaded\n");
    std::vector<std::vector<int>> prompts;
    if (plist.empty()) { for (int b = 0; b < B; b++) { prompts.push_back(prompt); if (b) prompts.back()[0] = prompt[0] + b * 7; } }
    else for (size_t i = 0; i < plist.size(); i++) { std::vector<int> pr = read_ids(plist[i].c_str()); if ((int)pr.size() + ngen + 32 > maxctx) { fprintf(stderr, "prompt %zu too long, skipped\n", i); pr.clear(); } prompts.push_back(pr); }
    return run_lanes<Lanes36>(e, DF0, B, maxctx, ngen, prompts, outp);
  }
  if (mode == "serve") {
    if (!dfpath) { fprintf(stderr, "serve mode needs --df PREFIX\n"); return 1; }
    g_taps36 = true; DF36* DFs = new DF36(); DFs->load(dfpath, maxctx); fprintf(stderr, "DFlash2 draft loaded\n");
    if (serve_lanes > 0) { if (serve_lanes > 16) { fprintf(stderr, "--lanes 1..16\n"); return 1; } return run_lanes_serve<Lanes36>(e, DFs, "qwen36-35b-a3b", serve_lanes, maxctx, cache_mb << 20); }
    ServeHybrid<E36, DF36> sv(e, *DFs, "qwen36-35b-a3b", maxctx, cache_mb << 20); std::unique_ptr<VisCtxF> svc;
    if (VT && pf) {                              // serve-mode image input (GENV): one image context per request
      sv.vision_begin = [&](const std::vector<int>& P, const std::vector<ImgReq>& imgs, std::vector<int>& key) -> std::string {
        svc.reset(new VisCtxF()); const std::string err = svc->build(e, P, imgs); if (!err.empty()) { svc.reset(); return err; }
        key = svc->key; g_vc = svc.get(); e.force_big = true; return std::string(); };
      sv.vision_cp_ok = [&](int len) { return svc && svc->cp_ok(len); };
      sv.vision_end = [&]() { g_vc = nullptr; e.force_big = false; };
    }
    sv.run(); return 0;
  }
  if (checkp) {                                    // teacher-forced agreement with a reference token list (the prompt goes through prefill(), i.e. the large-batch path when enabled)
    std::vector<int> ref = read_ids(checkp); int bad = 0, tot = 0; std::vector<float> lg(e.m.V);
    e.reset_state();
    const int first = e.prefill(prompt); tot++;
    if (getenv("GGUFLASH_DBG_TAPS") && e.dbg_taps_small) dbg_print_taps(e.b.taps, e.dbg_taps_small - 1, "small");
    if (first != ref[0]) { bad++; CK(cudaMemcpy(lg.data(), e.b.logits, e.m.V * 4, cudaMemcpyDeviceToHost)); printf("mismatch at gen idx 0: got %d (%.3f) want %d (%.3f)\n", first, lg[first], ref[0], lg[ref[0]]); }
    std::vector<int> seq(ref.begin(), ref.end() - 1); int pos = 0, n = (int)seq.size();      // ref[0..n-2] are fed; output i predicts ref[i+1]
    while (pos < n) {
      const int c = std::min(PREFILL_CHUNK, n - pos); int out[MAXR]; e.run_rows((int)prompt.size() + pos, &seq[pos], c, out);
      for (int i = 0; i < c; i++) {
        const int want = ref[pos + i + 1]; tot++;
        if (out[i] != want) { bad++; CK(cudaMemcpy(lg.data(), e.b.logits + (size_t)i * e.m.V, e.m.V * 4, cudaMemcpyDeviceToHost));
          if (bad <= 12) printf("mismatch at gen idx %d: got %d (%.3f) want %d (%.3f)\n", pos + i + 1, out[i], lg[out[i]], want, lg[want]); }
      }
      pos += c;
    }
    printf("CHECK agree %d/%d\n", tot - bad, tot); return 0;
  }
  if (getenv("GGUFLASH_BENCHROWS")) {          // cost of one verification pass vs. number of rows (recurrent state untouched)
    std::vector<int> toks(16, 1000); int base = (int)prompt.size();
    e.reset_state();
    if (getenv("GGUFLASH_BENCHREAL") && (int)prompt.size() > 64) {            // rows = the real next tokens of the text, so the routing resembles a verification pass
      base = (int)prompt.size() - 16; e.prefill(std::vector<int>(prompt.begin(), prompt.begin() + base)); for (int i = 0; i < 16; i++) toks[i] = prompt[base + i];
    } else e.prefill(prompt);
    for (int R : {1, 2, 4, 8, 12, 16}) {
      e.ctl_consecutive(base, toks.data(), R);
      cudaGraphExec_t gx = e.graph(bucket(R), 8, nspl_for((int)prompt.size() + R));
      CK(cudaGraphLaunch(gx, e.st)); CK(cudaStreamSynchronize(e.st));
      cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
      cudaEventRecord(a, e.st); for (int i = 0; i < 50; i++) CK(cudaGraphLaunch(gx, e.st)); cudaEventRecord(b, e.st); CK(cudaEventSynchronize(b));
      float ms; cudaEventElapsedTime(&ms, a, b); printf("R=%2d pass %.3f ms\n", R, ms / 50);
    }
    return 0;
  }
  std::vector<int> gen;
  std::vector<int> oracle; if (getenv("GGUFLASH_ORACLE")) oracle = read_ids(getenv("GGUFLASH_ORACLE"));
  if (mode == "dflash") {
    if (!dfpath) { fprintf(stderr, "dflash mode needs --df PREFIX\n"); return 1; }
    g_taps36 = true; DF36* DF = new DF36(); DF->load(dfpath, maxctx);
    const float kv_tau = getenv("GGUFLASH_KV_TAU") ? (float)atof(getenv("GGUFLASH_KV_TAU")) : 0.10f;
    const int kv_min = getenv("GGUFLASH_KV_MIN") ? atoi(getenv("GGUFLASH_KV_MIN")) : 4;
    fprintf(stderr, "DFlash2 draft loaded (sel=%s, tau=%.2f)\n", DF->sel ? "on" : "off", kv_tau);
    int *ho_t, *ho_d, *ho_kv; CK(cudaMallocHost(&ho_t, MAXR * 4)); CK(cudaMallocHost(&ho_d, 16 * 4)); CK(cudaMallocHost(&ho_kv, 4));
    cudaEvent_t ev_draft; CK(cudaEventCreateWithFlags(&ev_draft, cudaEventDisableTiming));
    double best3 = 0;
    for (int it = 0; it < rep; it++) {
      if (!pick(prompt, it)) continue;
      e.reset_state(); gen.clear();
      for (auto& l : DF->L) { CK(cudaMemset(l.Kc, 0, 0)); }
      int first = e.prefill(prompt, [&](int p0, int c) { DF->ctx_update(e, p0, c); }); gen.push_back(first);
      CK(cudaStreamSynchronize(e.st));
      std::vector<int> seq = prompt; seq.push_back(first); int pos = (int)prompt.size(), anchor = first; long cyc = 0, acc = 0, wide = 0;
      auto td0 = std::chrono::steady_clock::now();
      while ((int)gen.size() < ngen) {
        int d[MAXR]; const int nd = getenv("GGUFLASH_NOLOOKUP") ? 0 : ngram_draft(seq, 7, 6, d);          // long repeats: lookup chain; otherwise the DFlash2 block
        int a = 0;
        if (nd > 0) {
          int toks[MAXR]; toks[0] = anchor; for (int i = 0; i < nd; i++) toks[1 + i] = d[i];
          int out[MAXR]; e.run_rows(pos, toks, 1 + nd, out, 8);
          while (a < nd && d[a] == out[a]) a++;
          for (int i = 0; i <= a; i++) { gen.push_back(out[i]); seq.push_back(out[i]); } anchor = out[a]; wide++;
        } else {
          e.ctl_consecutive(pos, &anchor, 1);
          int DB_step = 8;
          const bool use_akv = (kv_tau > 0.f && DF->sel && !oracle.size() && !getenv("GGUFLASH_DBG_NOBLK"));
          if (!getenv("GGUFLASH_DBG_NOBLK")) {
            DF->run_block(e, pos, anchor);
            if (use_akv) {
              launch(df_adaptive_kv, 1, 512, e.st,
                     (const int*)DF->selcand, (const float*)DF->selcandv, (const float*)DF->selhs,
                     (const uint16_t*)DF->selPred, (const uint16_t*)DF->selSucc,
                     e.b.ctl, (const int*)DF->dout, ho_kv, 7, kv_min, kv_tau, 1.f, 0.f);
              CK(cudaMemcpyAsync(ho_d, DF->dout, 7 * 4, cudaMemcpyDeviceToHost, e.st));
              CK(cudaEventRecord(ev_draft, e.st));
              CK(cudaEventSynchronize(ev_draft));
              DB_step = *ho_kv;
            }
          }
          if (getenv("GGUFLASH_DBGTOK")) { CK(cudaStreamSynchronize(e.st)); Ctl hc{}; CK(cudaMemcpy(&hc, e.b.ctl, sizeof(Ctl), cudaMemcpyDeviceToHost)); int dd[8]; CK(cudaMemcpy(dd, DF->dout, 28, cudaMemcpyDeviceToHost));
            fprintf(stderr, "  [cyc %ld pos=%d] ctl: pos0=%d batched=%d nrows=%d tok:", cyc, pos, hc.pos0, hc.batched, hc.nrows); for (int i = 0; i < 8; i++) fprintf(stderr, " %d", hc.tok[i]); fprintf(stderr, " | dout:"); for (int i = 0; i < 7; i++) fprintf(stderr, " %d", dd[i]); fprintf(stderr, "\n"); }
          if (oracle.size()) { int toks[MAXR]; toks[0] = anchor; for (int i = 0; i < 7; i++) toks[1 + i] = (gen.size() + i < oracle.size()) ? oracle[gen.size() + i] : 0; if (getenv("GGUFLASH_ORACLE_BAD")) toks[1 + atoi(getenv("GGUFLASH_ORACLE_BAD"))] = 1; e.ctl_consecutive(pos, toks, 8); for (int i = 0; i < 7; i++) ho_d[i] = toks[1 + i]; }   // debug: the draft graphs still run, but verification uses reference tokens
          e.wait_fold();
          CK(cudaGraphLaunch(e.graph(DB_step, 8, nspl_for(pos + DB_step)), e.st));
          CK(cudaMemcpyAsync(ho_t, e.b.out, DB_step * 4, cudaMemcpyDeviceToHost, e.st));
          if (!oracle.size() && !use_akv) CK(cudaMemcpyAsync(ho_d, DF->dout, (DB_step - 1) * 4, cudaMemcpyDeviceToHost, e.st));
          CK(cudaStreamSynchronize(e.st));
          while (a < DB_step - 1 && ho_d[a] == ho_t[a]) a++;
          for (int i = 0; i <= a; i++) { gen.push_back(ho_t[i]); seq.push_back(ho_t[i]); } anchor = ho_t[a];
        }
        if (getenv("GGUFLASH_DBGCYC")) { fprintf(stderr, "cyc %ld pos=%d %s a=%d toks:", cyc, pos, nd > 0 ? "LOOKUP" : "dflash", a); for (int i = 0; i <= a; i++) fprintf(stderr, " %d", gen[gen.size() - 1 - a + i]); fprintf(stderr, "\n"); }
        if (!getenv("GGUFLASH_DBG_NOCTX")) DF->ctx_update(e, pos, a + 1);
        e.fold_async(a + 1);
        pos += a + 1; cyc++; acc += a;
      }
      e.wait_fold(); CK(cudaStreamSynchronize(e.st)); gen.resize(ngen);
      const double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count(); best3 = std::max(best3, (ngen - 1) / td);
      if (outp && !plist.empty()) { std::string fn = std::string(outp) + "." + std::to_string(it); FILE* f = fopen(fn.c_str(), "w"); for (int t : gen) fprintf(f, "%d\n", t); fclose(f); }
      fprintf(stderr, "run %d: DFlash2 spec: %d tok in %.3fs = %.1f tok/s  tokens/cycle=%.2f cycles=%ld (lookup cycles %ld)\n", it, ngen - 1, td, (ngen - 1) / td, (double)(acc + cyc) / cyc, cyc, wide);
    }
    printf("BEST_TPS %.1f\n", best3);
    if (outp) { FILE* f = fopen(outp, "w"); for (int t : gen) fprintf(f, "%d\n", t); fclose(f); }
    return 0;
  }
  if (mode == "ngram") {            // prompt-lookup speculation: verify without committing GDN state, then fold the accepted rows
    double best2 = 0;
    for (int it = 0; it < rep; it++) {
      e.reset_state(); gen.clear();
      int first = e.prefill(prompt); gen.push_back(first);
      std::vector<int> seq = prompt; seq.push_back(first); int pos = (int)prompt.size(), anchor = first; long cyc = 0, acc = 0;
      auto td0 = std::chrono::steady_clock::now();
      while ((int)gen.size() < ngen) {
        int d[MAXR]; int nd = ngram_draft(seq, ngmax, 4, d);
        if (oracle.size()) { nd = 0; for (int i = 0; i < ngmax && gen.size() + i < oracle.size(); i++) d[nd++] = oracle[gen.size() + i]; if (getenv("GGUFLASH_ORACLE_BAD") && nd > atoi(getenv("GGUFLASH_ORACLE_BAD"))) d[atoi(getenv("GGUFLASH_ORACLE_BAD"))] = 1; }   // debug: drafts taken from a reference run
        int toks[MAXR]; toks[0] = anchor; for (int i = 0; i < nd; i++) toks[1 + i] = d[i];
        int out[MAXR]; e.run_rows(pos, toks, 1 + nd, out, 8);          // mode 8: verify, GDN state untouched
        int a = 0; while (a < nd && d[a] == out[a]) a++;
        for (int i = 0; i <= a; i++) { gen.push_back(out[i]); seq.push_back(out[i]); }
        e.fold(a + 1);                                                 // replay accepted rows onto the committed state
        pos += a + 1; anchor = out[a]; cyc++; acc += a;
      }
      CK(cudaStreamSynchronize(e.st)); gen.resize(ngen);
      const double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
      best2 = std::max(best2, (ngen - 1) / td);
      fprintf(stderr, "run %d: ngram spec: %d tok in %.3fs = %.1f tok/s  tokens/cycle=%.2f\n", it, ngen - 1, td, (ngen - 1) / td, (double)(acc + cyc) / cyc);
    }
    printf("BEST_TPS %.1f\n", best2);
    if (outp) { FILE* f = fopen(outp, "w"); for (int t : gen) fprintf(f, "%d\n", t); fclose(f); }
    return 0;
  }

  if (getenv("GGUFLASH_MOE_STATS")) {          // distinct experts per layer for a verify pass (consecutive rows of one sequence) and for a batched decode step (one row per sequence)
    double uniq = 0, routes = 0; long nl = 0; std::vector<double> hist(X_TOPK * 16 + 1, 0);
    g_moe_hook = [&](int l, int R) { CK(cudaStreamSynchronize(e.st)); std::vector<int> h(R * X_TOPK); CK(cudaMemcpy(h.data(), e.b.eid, R * X_TOPK * 4, cudaMemcpyDeviceToHost)); std::set<int> u(h.begin(), h.end()); uniq += u.size(); routes += R * X_TOPK; nl++; };
    for (int R : {2, 4, 8, 16}) {
      if ((int)prompt.size() < 64) break;
      uniq = routes = 0; nl = 0; e.seq = 0; e.reset_state(); const int n = (int)prompt.size();
      e.prefill(std::vector<int>(prompt.begin(), prompt.end() - R));
      e.ctl_consecutive(n - R, &prompt[n - R], R); enqueue36(e.m, e.b, R, 0, false, e.st); CK(cudaStreamSynchronize(e.st));
      printf("verify rows R=%2d: %.1f distinct experts / layer for %d routes (%.2f routes per distinct expert)\n", R, uniq / nl, R * X_TOPK, routes / uniq);
    }
    g_moe_hook = nullptr;
    for (int Bn : {4, 8, 16}) {
      std::vector<int> first(Bn), pos(Bn); std::vector<std::vector<int>> prompts(Bn);
      g_moe_hook = nullptr;
      for (int b = 0; b < Bn; b++) { prompts[b] = prompt; if (b) prompts[b][0] = prompt[0] + b * 7; e.seq = b; e.reset_state(); first[b] = e.prefill(prompts[b]); pos[b] = (int)prompt.size(); }
      e.seq = 0; e.ctl_batched(first.data(), pos.data(), Bn); CK(cudaStreamSynchronize(e.st));
      uniq = routes = 0; nl = 0;
      g_moe_hook = [&](int l, int R) { CK(cudaStreamSynchronize(e.st)); std::vector<int> h(R * X_TOPK); CK(cudaMemcpy(h.data(), e.b.eid, R * X_TOPK * 4, cudaMemcpyDeviceToHost)); std::set<int> u(h.begin(), h.end()); uniq += u.size(); routes += R * X_TOPK; nl++; };
      for (int step = 0; step < 6; step++) { enqueue36(e.m, e.b, Bn, 1, true, e.st, false, true); CK(cudaStreamSynchronize(e.st)); }
      printf("batched decode B=%2d: %.1f distinct experts / layer for %d routes (%.2f routes per distinct expert)\n", Bn, uniq / nl, Bn * X_TOPK, routes / uniq);
    }
    return 0;
  }
  if (mode == "batch") {
    // B independent sequences (row b = slot b): prompt b is the prompt with its first token replaced by prompt[0] + 7b
    std::vector<std::vector<int>> prompts(B); std::vector<int> first(B), pos(B);
    // DIVERSE=1 with --list FILE (>= B prompt files): sequence b gets the b-th prompt of the list instead of a one-token variant of the first prompt
    const bool diverse = getenv("GGUFLASH_DIVERSE") && (int)plist.size() >= B;
    for (int b = 0; b < B; b++) { prompts[b] = diverse ? read_ids(plist[b].c_str()) : prompt; if (!diverse && b) prompts[b][0] = prompt[0] + b * 7; }
    if (diverse) rep = 1;
    for (int it = 0; it < rep; it++) {
      auto tp0 = std::chrono::steady_clock::now();
      for (int b = 0; b < B; b++) { e.seq = b; e.reset_state(); first[b] = e.prefill(prompts[b]); pos[b] = (int)prompts[b].size(); }
      e.seq = 0; CK(cudaStreamSynchronize(e.st));
      const double tpre = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
      e.ctl_batched(first.data(), pos.data(), B);
      const int R = bucket(B); cudaGraphExec_t gx = e.graph(R, 1 | 32); CK(cudaStreamSynchronize(e.st));
      auto td0 = std::chrono::steady_clock::now();
      for (int i = 0; i < ngen - 1; i++) CK(cudaGraphLaunch(gx, e.st));
      std::vector<int> h((size_t)(ngen - 1) * MAXR);
      CK(cudaMemcpyAsync(h.data(), e.b.hist, h.size() * 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st));
      const double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
      printf("batch B=%2d: prefill %.2fs, %d steps in %.3fs = %.1f steps/s, aggregate %.1f tok/s (per-seq %.1f)\n", B, tpre, ngen - 1, td, (ngen - 1) / td, B * (ngen - 1) / td, (ngen - 1) / td);
      std::vector<std::vector<int>> gen(B);
      for (int b = 0; b < B; b++) { gen[b].push_back(first[b]); for (int i = 0; i < ngen - 1; i++) gen[b].push_back(h[(size_t)i * MAXR + b]); }
      if (outp) for (int b = 0; b < B; b++) { std::string fn = std::string(outp) + "." + std::to_string(b); FILE* f = fopen(fn.c_str(), "w"); for (int t : gen[b]) fprintf(f, "%d\n", t); fclose(f); }
      if (getenv("GGUFLASH_VERIFY")) {         // every sequence must equal its single-sequence run (slot 0)
        int bad = 0;
        for (int b = 0; b < B; b++) {
          e.seq = 0; e.reset_state(); int f1 = e.prefill(prompts[b]); e.ctl_plain(f1, (int)prompts[b].size()); cudaGraphExec_t g1 = e.graph(1, 1); CK(cudaStreamSynchronize(e.st));
          for (int i = 0; i < ngen - 1; i++) CK(cudaGraphLaunch(g1, e.st));
          std::vector<int> h1((size_t)(ngen - 1) * MAXR); CK(cudaMemcpyAsync(h1.data(), e.b.hist, h1.size() * 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st));
          int same = (f1 == gen[b][0]), tot = 1; for (int i = 0; i < ngen - 1; i++) { tot++; same += (h1[(size_t)i * MAXR] == gen[b][i + 1]); }
          printf("  seq %2d: %d/%d tokens identical to single-sequence run\n", b, same, tot); if (same != tot) bad++;
        }
        printf("VERIFY %s\n", bad ? "FAIL" : "OK");
      }
    }
    return 0;
  }
  double best = 0;
  for (int it = 0; it < rep; it++) {
    if (!pick(prompt, it)) continue;
    e.reset_state(); gen.clear();
    auto tp0 = std::chrono::steady_clock::now();
    int first = e.prefill(prompt); gen.push_back(first);
    const double tpre = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    int pos = (int)prompt.size();
    e.ctl_plain(first, pos); cudaGraphExec_t gx = e.graph(1, 1); CK(cudaStreamSynchronize(e.st));
    auto td0 = std::chrono::steady_clock::now();
    for (int i = 0; i < ngen - 1; i++) CK(cudaGraphLaunch(gx, e.st));
    std::vector<int> h((size_t)(ngen - 1) * MAXR);
    CK(cudaMemcpyAsync(h.data(), e.b.hist, h.size() * 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st));
    for (int i = 0; i < ngen - 1; i++) gen.push_back(h[(size_t)i * MAXR]);
    const double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    best = std::max(best, (ngen - 1) / td);
    if (outp && !plist.empty()) { std::string fn = std::string(outp) + "." + std::to_string(it); FILE* f = fopen(fn.c_str(), "w"); for (int t : gen) fprintf(f, "%d\n", t); fclose(f); }
    fprintf(stderr, "run %d: prefill %.3fs (%zu tok = %.0f tok/s), decode %d tok in %.3fs = %.1f tok/s\n", it, tpre, prompt.size(), prompt.size() / tpre, ngen - 1, td, (ngen - 1) / td);
  }
  printf("BEST_TPS %.1f\n", best);
  if (outp) { FILE* f = fopen(outp, "w"); for (int t : gen) fprintf(f, "%d\n", t); fclose(f); }
  return 0;
}




} }  // namespace gguflash::(anonymous)
int gf_run_qwen35moe(int argc, char** argv) { return gguflash::run(argc, argv); }
