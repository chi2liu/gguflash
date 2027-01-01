// GGUFlash model family: Muse-Glimmer-1.5-30B ("muse-glimmer"), DFlash2 draft + Muse-Glimmer-1.5 vision tower
#include "cuda/abi/sys.h"
namespace gguflash { namespace {
#include "engine/engine.cuh"
#include "model/muse_glimmer/dims.cuh"
#include "model/muse_glimmer/kernels.cuh"
#include "model/muse_glimmer/model.cuh"
#include "model/muse_glimmer/dflash2.cuh"
#include "model/muse_glimmer/prefill.cuh"
#include "model/vision/muse_tower.cuh"
#include "engine/vision.cuh"
#include "engine/serve_hybrid.cuh"
#include "engine/lanes.cuh"
#include "engine/lanes_serve.cuh"
#include "model/muse_glimmer/lanes.cuh"

using VisCtxM = VisCtx<EMuse, M_H>;
static VisCtxM* g_vc = nullptr;
static std::string g_mmproj; static std::vector<ImgReq> g_cli_imgs;

int run(int argc, char** argv) {
  bool kv_paged = false, kv_q8 = false; size_t kv_pool_mb = 0;
  int serve_lanes = 0;
  const char* mpath = nullptr; const char* ids = nullptr; const char* checkp = nullptr; const char* outp = nullptr;
  int ngen = 128, maxctx = 4096, rep = 1, ngmax = 7, B = 1, max_ctx_cap = 32768; bool ctx_auto = false;
  size_t cache_mb = 6144, reserve_mb = 4096; const char* listp = nullptr; const char* dfpath = nullptr;
  std::string mode = "plain"; float temp = 0.f, topp = 1.f; int topk = 0; unsigned long long seed = 1;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "-m") mpath = argv[++i]; else if (a == "--ids") ids = argv[++i]; else if (a == "-n") ngen = atoi(argv[++i]);
    else if (a == "--ctx") { if (std::string(argv[i + 1]) == "auto") { ctx_auto = true; i++; } else maxctx = atoi(argv[++i]); }
    else if (a == "--max-ctx") max_ctx_cap = atoi(argv[++i]);
    else if (a == "--kv") { const std::string v = argv[++i]; if (v == "q8") kv_q8 = true; else if (v != "f16") { fprintf(stderr, "--kv f16|q8\n"); return 1; } }
    else if (a == "--kv-paged") kv_paged = true; else if (a == "--kv-pool-mb") kv_pool_mb = (size_t)atol(argv[++i]);
    else if (a == "--lanes") { const std::string v = argv[++i]; serve_lanes = v == "auto" ? 4 : atoi(v.c_str()); }
    else if (a == "--cache-mb") cache_mb = (size_t)atol(argv[++i]); else if (a == "--reserve-mb") reserve_mb = (size_t)atol(argv[++i]);
    else if (a == "--list") listp = argv[++i]; else if (a == "-B") B = atoi(argv[++i]); else if (a == "--mode") mode = argv[++i];
    else if (a == "--rep") rep = atoi(argv[++i]); else if (a == "--ngmax") ngmax = atoi(argv[++i]); else if (a == "--df") dfpath = argv[++i];
    else if (a == "--check") checkp = argv[++i]; else if (a == "-o") outp = argv[++i];
    else if (a == "--mmproj") g_mmproj = argv[++i];
    else if (a == "--image") { ImgReq r; r.h = atoi(argv[++i]); r.w = atoi(argv[++i]); r.path = argv[++i]; g_cli_imgs.push_back(r); }
    else if (a == "--temp") temp = (float)atof(argv[++i]); else if (a == "--top-p") topp = (float)atof(argv[++i]);
    else if (a == "--top-k") topk = atoi(argv[++i]); else if (a == "--seed") seed = strtoull(argv[++i], 0, 10);
  }
  if (!mpath || (!ids && !listp && mode != "serve" && mode != "vembed")) {
    fprintf(stderr, "usage: gguflash -m model.gguf --ids prompt_ids.txt [-n N] [--check ref.txt]\n"); return 1;
  }
  if (getenv("GGUFLASH_NW")) g_nw = atoi(getenv("GGUFLASH_NW"));
  if (getenv("GGUFLASH_NOPDL")) g_pdl = 0;
  if (getenv("GGUFLASH_TAPS")) g_taps_muse = true;

  // Fast path for vembed: if --mode vembed, we only need the vision tower unless full model check is desired
  if (mode == "vembed") {
    if (g_mmproj.empty() || g_cli_imgs.empty() || !outp) { fprintf(stderr, "vembed needs --mmproj, --image, and -o FILE\n"); return 1; }
    VT = vis::load_any_tower(g_mmproj.c_str());
    fprintf(stderr, "vision tower loaded (projection %d)\n", VT->proj);
    EMuse edummy; CK(cudaStreamCreateWithFlags(&edummy.st, cudaStreamNonBlocking));
    std::vector<int> P;
    for (auto& im : g_cli_imgs) {
      FILE* f = fopen(im.path.c_str(), "rb");
      long fsz = 0; if (f) { fseek(f, 0, SEEK_END); fsz = ftell(f); fclose(f); }
      const size_t f1 = (size_t)im.h * im.w * 3;
      const int pool = (!VT->mrope && (size_t)fsz == 2 * f1 && (im.h % (2 * VT->factor) == 0) && (im.w % (2 * VT->factor) == 0)) ? 2 : 1;
      const int step = VT->factor * pool;
      P.insert(P.end(), (size_t)(im.h / step) * (im.w / step), VT->pad_id);
    }
    VisCtxM vc; const std::string err = vc.build(edummy, P, g_cli_imgs);
    if (!err.empty()) { fprintf(stderr, "image error: %s\n", err.c_str()); return 1; }
    vc.ensure(edummy);
    std::vector<float> h(vc.rows * (size_t)M_H);
    CK(cudaMemcpy(h.data(), vc.emb, h.size() * 4, cudaMemcpyDeviceToHost));
    FILE* f = fopen(outp, "wb"); fwrite(h.data(), 4, h.size(), f); fclose(f);
    printf("VEMBED %zu tokens x %d\n", vc.rows, M_H);
    return 0;
  }

  Gguf g = load_gguf(mpath);
  auto t0 = std::chrono::steady_clock::now();
  if (mode != "batch" && mode != "lanes") B = 1;
  if (B > 16) { fprintf(stderr, "-B up to 16\n"); return 1; }
  if (ctx_auto) {
    size_t freeb = 0, totalb = 0; CK(cudaMemGetInfo(&freeb, &totalb));
    size_t draft_b = 0;
    if (dfpath) { FILE* f = fopen((std::string(dfpath) + ".bin").c_str(), "rb"); if (f) { fseek(f, 0, SEEK_END); draft_b = (size_t)ftell(f); fclose(f); } }
    size_t mm_b = 0;
    if (!g_mmproj.empty()) { FILE* f = fopen(g_mmproj.c_str(), "rb"); if (f) { fseek(f, 0, SEEK_END); mm_b = (size_t)ftell(f) * 2; fclose(f); } }
    const size_t fixed = g.size + draft_b + mm_b + (size_t)3 * (1ull << 30) + (cache_mb + reserve_mb) * (1ull << 20);
    const size_t kv_tok = (size_t)M_L * 2 * M_NKV * (kv_q8 ? M_HD + 4 : M_HD * 2) + (size_t)5 * 2 * 8 * HD * 2;
    const size_t ctx_slots = serve_lanes > 0 ? (size_t)serve_lanes + 1 : 1;
    long avail = (long)freeb - (long)fixed;
    maxctx = avail > 0 ? (int)std::min<size_t>((size_t)avail / (kv_tok * ctx_slots), (size_t)max_ctx_cap) : 0;
    maxctx = maxctx / 256 * 256;
    fprintf(stderr, "context plan: free %.1f GiB, weights %.1f GiB, draft %.1f GiB, cache %zu MiB, reserve %zu MiB -> max context %d tokens\n",
            freeb / 1073741824.0, g.size / 1073741824.0, draft_b / 1073741824.0, cache_mb, reserve_mb, maxctx);
    if (maxctx < 1024) { fprintf(stderr, "not enough free GPU memory for a usable context\n"); return 1; }
  }

  MMuse m = load_muse(g, maxctx, mode == "lanes" ? B + 1 : (mode == "serve" && serve_lanes > 0) ? serve_lanes + 1 : bucket(B), kv_paged, kv_pool_mb, kv_q8);
  if (checkp || mode == "vcheck") g_keep_logits_muse = true;
  EMuse e; e.init(m); e.kv_extra = (checkp ? 4096 : ngen) + 64;
  if (kv_paged) fprintf(stderr, "paged KV: %d pages of %d positions\n", m.npages - 1, KV_PAGE);
  if (temp > 0.f) e.enable_sampling(temp, topk, topp, seed);

  PFMuse* pf = nullptr;
  if (!g_mmproj.empty()) { VT = vis::load_any_tower(g_mmproj.c_str()); fprintf(stderr, "vision tower loaded (projection %d)\n", VT->proj); }
  if (!getenv("GGUFLASH_NOBIGPF")) {
    pf = new PFMuse(); pf->init(getenv("GGUFLASH_PFB") ? atoi(getenv("GGUFLASH_PFB")) : 2048);
    e.big_prefill = [&](const std::vector<int>& prompt, std::function<void(int, int)> on_chunk) -> int {
      if (g_vc) return vision_prefill(e, *pf, *g_vc, prompt, on_chunk, g_taps_muse, M_TAPW);
      const int n = (int)prompt.size(); int pos = e.prefill_start, first = -1;
      while (n - pos >= 128) {
        const int c = std::min(pf->RB, n - pos); pf->forward(e, pos, &prompt[pos], c);
        if (on_chunk) {
          for (int off = 0; off < c; off += 64) {
            const int cc = std::min(64, c - off);
            if (g_taps_muse) CK(cudaMemcpyAsync(e.b.taps, pf->taps + (size_t)off * M_TAPW, (size_t)cc * M_TAPW * 4, cudaMemcpyDeviceToDevice, e.st));
            on_chunk(pos + off, cc);
          }
        }
        if (pos + c >= n) first = pf->head_token(e, c, pos);
        pos += c;
      }
      if (pos < n) first = e.prefill_small(prompt, on_chunk, pos);
      return first;
    };
  }
  fprintf(stderr, "loaded in %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

  std::vector<std::string> plist;
  if (listp) {
    FILE* lf = fopen(listp, "r"); char buf[512];
    while (lf && fgets(buf, 512, lf)) { std::string l = buf; while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back(); if (!l.empty()) plist.push_back(l); }
    if (lf) fclose(lf);
    if (!plist.empty()) rep = (int)plist.size();
  }
  auto pick = [&](std::vector<int>& pr, int it) {
    if (plist.empty()) return true;
    pr = read_ids(plist[it].c_str());
    if ((int)pr.size() + ngen + 16 > maxctx) { fprintf(stderr, "run %d: SKIP (prompt %zu too long for --ctx)\n", it, pr.size()); return false; }
    fprintf(stderr, "run %d: prompt %s (%zu tok)\n", it, plist[it].c_str(), pr.size()); return true;
  };
  std::vector<int> prompt; if (mode != "serve") prompt = read_ids(plist.empty() ? ids : plist[0].c_str());

  VisCtxM cli_vc;
  if (!g_cli_imgs.empty()) {
    if (!pf) { fprintf(stderr, "image input needs the large-batch prefill (unset GGUFLASH_NOBIGPF)\n"); return 1; }
    const std::string err = cli_vc.build(e, prompt, g_cli_imgs); if (!err.empty()) { fprintf(stderr, "image error: %s\n", err.c_str()); return 1; }
    g_vc = &cli_vc; e.force_big = true;
  }

  if (mode == "vcheck") {
    if (!checkp || g_cli_imgs.empty()) { fprintf(stderr, "vcheck needs --check REF.txt and --image\n"); return 1; }
    std::vector<int> ref = read_ids(checkp); const int V = e.m.V, n = (int)prompt.size(); std::vector<float> lg(V);
    auto row_report = [&](int j, const float* l, int ref_tok) {
      double mx = -1e30; for (int v = 0; v < V; v++) mx = std::max(mx, (double)l[v]);
      double se = 0; for (int v = 0; v < V; v++) se += exp((double)l[v] - mx); const double lse = mx + log(se);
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

  if (mode != "serve" && (int)prompt.size() + ngen + 16 > maxctx) {
    fprintf(stderr, "prompt (%zu) + generation (%d) does not fit --ctx %d; raise --ctx\n", prompt.size(), ngen, maxctx); return 1;
  }

  if (checkp) {
    std::vector<int> ref = read_ids(checkp), seq = prompt; for (size_t i = 0; i + 1 < ref.size(); i++) seq.push_back(ref[i]);
    int pos = 0, n = (int)seq.size(), bad = 0, tot = 0; std::vector<float> lg(e.m.V);
    e.kv_begin(e.seq, n + 64);
    if (getenv("GGUFLASH_CHECKPF") && prompt.size() > 129) { std::vector<int> pre(seq.begin(), seq.begin() + prompt.size() - 1); e.reset_state(); e.prefill(pre); pos = (int)prompt.size() - 1; }
    while (pos < n) {
      const int c = std::min(PREFILL_CHUNK, n - pos); int out[MAXR]; e.run_rows(pos, &seq[pos], c, out);
      for (int i = 0; i < c; i++) {
        const int gp = pos + i; if (gp < (int)prompt.size() - 1) continue;
        const int want = ref[gp - ((int)prompt.size() - 1)]; tot++;
        if (out[i] != want) {
          bad++; CK(cudaMemcpy(lg.data(), e.b.logits + (size_t)i * e.m.V, e.m.V * 4, cudaMemcpyDeviceToHost));
          if (bad <= 12) printf("mismatch at gen idx %d: got %d (%.3f) want %d (%.3f)\n", gp - ((int)prompt.size() - 1), out[i], lg[out[i]], want, lg[want]);
        }
      }
      pos += c;
    }
    printf("CHECK agree %d/%d\n", tot - bad, tot); return 0;
  }

  std::vector<int> gen;
  if (mode == "lanes") {
    if (!dfpath) { fprintf(stderr, "lanes mode needs --df PREFIX\n"); return 1; }
    if (B < 1 || B > 16) { fprintf(stderr, "-B 1..16 lanes\n"); return 1; }
    g_taps_muse = true; DFMuse* DF0 = new DFMuse(); DF0->load(dfpath, maxctx); fprintf(stderr, "DFlash2 draft loaded\n");
    std::vector<std::vector<int>> prompts;
    if (plist.empty()) { for (int b = 0; b < B; b++) { prompts.push_back(prompt); if (b) prompts.back()[0] = prompt[0] + b * 7; } }
    else for (size_t i = 0; i < plist.size(); i++) { std::vector<int> pr = read_ids(plist[i].c_str()); if ((int)pr.size() + ngen + 32 > maxctx) { fprintf(stderr, "prompt %zu too long, skipped\n", i); pr.clear(); } prompts.push_back(pr); }
    return run_lanes<LanesMuse>(e, DF0, B, maxctx, ngen, prompts, outp);
  }

  if (mode == "serve") {
    if (!dfpath) { fprintf(stderr, "serve mode needs --df PREFIX\n"); return 1; }
    g_taps_muse = true; DFMuse* DFs = new DFMuse(); DFs->load(dfpath, maxctx); fprintf(stderr, "DFlash2 draft loaded\n");
    if (serve_lanes > 0) {
      if (serve_lanes > 16) { fprintf(stderr, "--lanes 1..16\n"); return 1; }
      return run_lanes_serve<LanesMuse>(e, DFs, "muse-glimmer-1.5-30b", serve_lanes, maxctx, cache_mb << 20);
    }
    ServeHybrid<EMuse, DFMuse> sv(e, *DFs, "muse-glimmer-1.5-30b", maxctx, cache_mb << 20);
    std::unique_ptr<VisCtxM> svc;
    if (VT && pf) {
      sv.vision_begin = [&](const std::vector<int>& P, const std::vector<ImgReq>& imgs, std::vector<int>& key) -> std::string {
        svc.reset(new VisCtxM()); const std::string err = svc->build(e, P, imgs); if (!err.empty()) { svc.reset(); return err; }
        key = svc->key; g_vc = svc.get(); e.force_big = true; return std::string();
      };
      sv.vision_cp_ok = [&](int len) { return svc && svc->cp_ok(len); };
      sv.vision_end = [&]() { g_vc = nullptr; e.force_big = false; };
    }
    sv.run(); return 0;
  }

  if (getenv("GGUFLASH_BENCHROWS")) {
    for (int R : {1, 2, 4, 8, 12, 16}) {
      e.reset_state();
      int toks[MAXR]; for (int i = 0; i < R; i++) toks[i] = prompt[i % prompt.size()];
      e.ctl_consecutive(128, toks, R);
      cudaGraphExec_t gr = e.graph(R, 0, muse_nspl_for(128 + R));
      for (int w = 0; w < 5; w++) CK(cudaGraphLaunch(gr, e.st));
      CK(cudaStreamSynchronize(e.st));
      auto bt0 = std::chrono::steady_clock::now();
      for (int w = 0; w < 20; w++) CK(cudaGraphLaunch(gr, e.st));
      CK(cudaStreamSynchronize(e.st));
      double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - bt0).count() * 1000.0 / 20.0;
      printf("R=%2d pass %.3f ms\n", R, ms);
    }
    return 0;
  }
  if (mode == "dflash") {
    if (!dfpath) { fprintf(stderr, "dflash mode needs --df PREFIX\n"); return 1; }
    g_taps_muse = true; DFMuse* DF = new DFMuse(); DF->load(dfpath, maxctx);
    const bool use_tree_cfg = DF->sel && !e.m.kvq8 && !getenv("GGUFLASH_NOTREE");
    const int tree_R = (getenv("GGUFLASH_TREE_R") && atoi(getenv("GGUFLASH_TREE_R")) == 16) ? 16 : 8;
    if (use_tree_cfg && tree_R == 8 && !getenv("GGUFLASH_TREE_SYNC")) DF->skip_chain = true;
    const float tree_thr = getenv("GGUFLASH_TREE_THR") ? (float)atof(getenv("GGUFLASH_TREE_THR")) : (tree_R == 8 ? 0.0f : 0.08f);
    const int adapt_a = getenv("GGUFLASH_ADAPT_A") ? atoi(getenv("GGUFLASH_ADAPT_A")) : 0;
    const float r16_ratio = getenv("GGUFLASH_R16_RATIO") ? (float)atof(getenv("GGUFLASH_R16_RATIO")) : 1.15f;
    const float r16_delta = getenv("GGUFLASH_R16_DELTA") ? (float)atof(getenv("GGUFLASH_R16_DELTA")) : 0.4f;
    const float sel_inv_temp = getenv("GGUFLASH_SEL_TEMP") ? (1.f / (float)atof(getenv("GGUFLASH_SEL_TEMP"))) : (1.f / 1.25f);
    const int sel_k1 = getenv("GGUFLASH_SEL_K1") ? atoi(getenv("GGUFLASH_SEL_K1")) : 5;
    const int sel_k2 = getenv("GGUFLASH_SEL_K2") ? atoi(getenv("GGUFLASH_SEL_K2")) : 4;
    const float sel_minp = getenv("GGUFLASH_SEL_MINP") ? (float)atof(getenv("GGUFLASH_SEL_MINP")) : 0.01f;
    float ls_cfg = 1.f, lc_cfg = 0.f; DraftMuseCfg::logit_xform(e.m, ls_cfg, lc_cfg);
    fprintf(stderr, "DFlash2 draft loaded (tree=%s R=%d thr=%.2f adapt_a=%d r16=%.2f d=%.2f ls=%.4f lc=%.1f)\n",
            use_tree_cfg ? "on" : "off", tree_R, tree_thr, adapt_a, r16_ratio, r16_delta, ls_cfg, lc_cfg);

    int *ho_t, *ho_d, *ho_tf; TreePathRes* ho_pr; int* d_tf;
    CK(cudaMallocHost(&ho_t, MAXR * 4)); CK(cudaMallocHost(&ho_d, 16 * 4));
    CK(cudaMallocHost(&ho_tf, 4)); CK(cudaMallocHost(&ho_pr, sizeof(TreePathRes))); CK(cudaMalloc(&d_tf, 4));
    cudaEvent_t ev_tf; CK(cudaEventCreateWithFlags(&ev_tf, cudaEventDisableTiming));
    if (use_tree_cfg) {
      DF->warmup_graphs(e, tree_R == 8 && adapt_a <= 8);
      auto emit_b8 = [&]() {
        launch(sel_tree_build8<TreeCtl>, 1, 512, e.st, (const int*)DF->selcand, (const float*)DF->selcandv, (const float*)DF->selhs,
               (const uint16_t*)DF->selPred, (const uint16_t*)DF->selSucc, e.b.ctl, e.b.tctl, d_tf, tree_thr, ls_cfg, lc_cfg, sel_inv_temp, sel_k1, sel_k2, sel_minp);
      };
      for (int sp : {16, 36, 72, M_SPL}) {
        (void)e.graph(8, 8, sp); (void)e.graph(16, 8, sp);
        (void)e.graph_tree(8, sp); (void)e.graph_tree(16, sp);
        if (tree_R == 8 && !getenv("GGUFLASH_TREE_SYNC")) (void)e.graph_tree_build8(sp, emit_b8);
#if CUDART_VERSION >= 12080
        auto emit_adapt = [&](cudaGraphConditionalHandle cond) {
          launch(sel_tree_build_adapt_cond<TreeCtl>, 1, 512, e.st, (const int*)DF->selcand, (const float*)DF->selcandv, (const float*)DF->selhs,
                 (const uint16_t*)DF->selPred, (const uint16_t*)DF->selSucc, e.b.ctl, e.b.tctl, cond, r16_ratio, ls_cfg, lc_cfg, sel_inv_temp, sel_k1, sel_k2, sel_minp, r16_delta);
        };
        if (tree_R == 8 && adapt_a <= 8 && !getenv("GGUFLASH_NO_CONDGRAPH")) {
          (void)e.graph_tree_adapt(sp, emit_adapt);
        }
#endif
      }
      CK(cudaStreamSynchronize(e.st));
    }

    double best3 = 0;
    for (int it = 0; it < rep; it++) {
      if (!pick(prompt, it)) continue;
      e.reset_state(); gen.clear();
      int first = e.prefill(prompt, [&](int p0, int c) { DF->ctx_update(e, p0, c); }); gen.push_back(first);
      CK(cudaStreamSynchronize(e.st));
      const int dfng = getenv("GGUFLASH_NOLOOKUP") ? 0 : (getenv("GGUFLASH_DFNG") ? atoi(getenv("GGUFLASH_DFNG")) : 10);
      const int wide_thr = getenv("GGUFLASH_WIDE_THR") ? atoi(getenv("GGUFLASH_WIDE_THR")) : 0;
      std::vector<int> seq = prompt; seq.push_back(first); int pos = (int)prompt.size(), anchor = first;
      long cyc = 0, acc = 0, wide = 0, tcyc = 0, r16cyc = 0; int prev_a = 0;
      bool use_wide = true;
      auto td0 = std::chrono::steady_clock::now();
      while ((int)gen.size() < ngen) {
        int d[MAXR]; const int nd = (dfng > 0) ? ngram_draft(seq, DF->blk - 1, dfng, d) : 0;
        int a = 0;
        if (nd > 0) {
          int toks[MAXR]; toks[0] = anchor; for (int i = 0; i < nd; i++) toks[1 + i] = d[i];
          int out[MAXR]; e.run_rows(pos, toks, 1 + nd, out, 8);
          while (a < nd && d[a] == out[a]) a++;
          for (int i = 0; i <= a; i++) { gen.push_back(out[i]); seq.push_back(out[i]); }
          anchor = out[a]; wide++;
        } else if (use_tree_cfg) {
          e.ctl_consecutive(pos, &anchor, 1);
          const bool try_b16 = (tree_R == 8) && (prev_a >= adapt_a) && (pos + 16 < maxctx);
          const int B_df = (tree_R == 16) ? 16 : (try_b16 ? 16 : 8);
          DF->run_block(e, pos, anchor, B_df);
          int do_tree = 0, run_R = tree_R;
          bool used_cond_graph = false, used_b8_graph = false;
          if (try_b16) {
#if CUDART_VERSION >= 12080
            if (!getenv("GGUFLASH_NO_CONDGRAPH")) {
              used_cond_graph = true; do_tree = 1;
            } else
#endif
            {
              launch(sel_tree_build_adapt<TreeCtl>, 1, 512, e.st, (const int*)DF->selcand, (const float*)DF->selcandv, (const float*)DF->selhs,
                     (const uint16_t*)DF->selPred, (const uint16_t*)DF->selSucc, e.b.ctl, e.b.tctl, d_tf, r16_ratio, ls_cfg, lc_cfg, sel_inv_temp, sel_k1, sel_k2, sel_minp, r16_delta);
              CK(cudaMemcpyAsync(ho_tf, d_tf, 4, cudaMemcpyDeviceToHost, e.st));
              CK(cudaEventRecord(ev_tf, e.st)); CK(cudaEventSynchronize(ev_tf));
              run_R = (*ho_tf == 16) ? 16 : 8; do_tree = 1;
            }
          } else if (tree_R == 8) {
            if (getenv("GGUFLASH_TREE_SYNC")) {
              launch(sel_tree_build8<TreeCtl>, 1, 512, e.st, (const int*)DF->selcand, (const float*)DF->selcandv, (const float*)DF->selhs,
                     (const uint16_t*)DF->selPred, (const uint16_t*)DF->selSucc, e.b.ctl, e.b.tctl, d_tf, tree_thr, ls_cfg, lc_cfg, sel_inv_temp, sel_k1, sel_k2, sel_minp);
              CK(cudaMemcpyAsync(ho_tf, d_tf, 4, cudaMemcpyDeviceToHost, e.st));
              CK(cudaEventRecord(ev_tf, e.st)); CK(cudaEventSynchronize(ev_tf));
              do_tree = *ho_tf;
            } else {
              used_b8_graph = true; do_tree = 1;
            }
          } else {
            launch(sel_tree_build<TreeCtl>, 1, 512, e.st, (const int*)DF->selcand, (const float*)DF->selcandv, (const float*)DF->selhs,
                   (const uint16_t*)DF->selPred, (const uint16_t*)DF->selSucc, e.b.ctl, e.b.tctl, d_tf, tree_thr, ls_cfg, lc_cfg);
            CK(cudaMemcpyAsync(ho_tf, d_tf, 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaEventRecord(ev_tf, e.st)); CK(cudaEventSynchronize(ev_tf));
            do_tree = *ho_tf;
          }
          if (do_tree) {
            tcyc++;
#if CUDART_VERSION >= 12080
            if (used_cond_graph) {
              auto emit_adapt_run = [&](cudaGraphConditionalHandle cond) {
                launch(sel_tree_build_adapt_cond<TreeCtl>, 1, 512, e.st, (const int*)DF->selcand, (const float*)DF->selcandv, (const float*)DF->selhs,
                       (const uint16_t*)DF->selPred, (const uint16_t*)DF->selSucc, e.b.ctl, e.b.tctl, cond, r16_ratio, ls_cfg, lc_cfg, sel_inv_temp, sel_k1, sel_k2, sel_minp, r16_delta);
              };
              CK(cudaGraphLaunch(e.graph_tree_adapt(muse_nspl_for(pos + 16), emit_adapt_run), e.st));
            } else
#endif
            if (used_b8_graph) {
              auto emit_b8_run = [&]() {
                launch(sel_tree_build8<TreeCtl>, 1, 512, e.st, (const int*)DF->selcand, (const float*)DF->selcandv, (const float*)DF->selhs,
                       (const uint16_t*)DF->selPred, (const uint16_t*)DF->selSucc, e.b.ctl, e.b.tctl, d_tf, tree_thr, ls_cfg, lc_cfg, sel_inv_temp, sel_k1, sel_k2, sel_minp);
              };
              CK(cudaGraphLaunch(e.graph_tree_build8(muse_nspl_for(pos + 8), emit_b8_run), e.st));
            } else {
              CK(cudaGraphLaunch(e.graph_tree(run_R, muse_nspl_for(pos + run_R)), e.st));
            }
            CK(cudaMemcpyAsync(ho_pr, e.b.pres, sizeof(TreePathRes), cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            run_R = ho_pr->nrows;
            if (run_R == 16) r16cyc++;
            const int n_acc = ho_pr->n_acc;
            for (int i = 0; i < n_acc; i++) { const int tok = ho_pr->toks[i]; gen.push_back(tok); seq.push_back(tok); anchor = tok; }
            a = n_acc - 1;
          } else {
            const int B = B_df;
            CK(cudaGraphLaunch(e.graph(B, 8, muse_nspl_for(pos + B)), e.st));
            CK(cudaMemcpyAsync(ho_t, e.b.out, B * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaMemcpyAsync(ho_d, DF->dout, (B - 1) * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            while (a < B - 1 && ho_d[a] == ho_t[a]) a++;
            for (int i = 0; i <= a; i++) { gen.push_back(ho_t[i]); seq.push_back(ho_t[i]); }
            anchor = ho_t[a];
          }
        } else {
          const int B = (wide_thr > 0 && !use_wide) ? 8 : DF->blk;
          e.ctl_consecutive(pos, &anchor, 1);
          DF->run_block(e, pos, anchor, B);
          CK(cudaGraphLaunch(e.graph(B, 8, muse_nspl_for(pos + B)), e.st));
          CK(cudaMemcpyAsync(ho_t, e.b.out, B * 4, cudaMemcpyDeviceToHost, e.st));
          CK(cudaMemcpyAsync(ho_d, DF->dout, (B - 1) * 4, cudaMemcpyDeviceToHost, e.st));
          CK(cudaStreamSynchronize(e.st));
          while (a < B - 1 && ho_d[a] == ho_t[a]) a++;
          for (int i = 0; i <= a; i++) { gen.push_back(ho_t[i]); seq.push_back(ho_t[i]); }
          anchor = ho_t[a];
          if (wide_thr > 0) use_wide = (a >= wide_thr);
        }
        e.fold(a + 1); DF->ctx_update(e, pos, a + 1);
        prev_a = a; pos += a + 1; cyc++; acc += a;
      }
      CK(cudaStreamSynchronize(e.st)); gen.resize(ngen);
      const double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count(); best3 = std::max(best3, (ngen - 1) / td);
      if (outp && !plist.empty()) { std::string fn = std::string(outp) + "." + std::to_string(it); FILE* f = fopen(fn.c_str(), "w"); for (int t : gen) fprintf(f, "%d\n", t); fclose(f); }
      fprintf(stderr, "run %d: DFlash2 spec: %d tok in %.3fs = %.1f tok/s  tokens/cycle=%.2f cycles=%ld (lookup %ld, tree %ld r16 %ld)\n", it, ngen - 1, td, (ngen - 1) / td, (double)(acc + cyc) / cyc, cyc, wide, tcyc, r16cyc);
    }
    printf("BEST_TPS %.1f\n", best3);
    if (outp) { FILE* f = fopen(outp, "w"); for (int t : gen) fprintf(f, "%d\n", t); fclose(f); }
    return 0;
  }

  if (mode == "ngram") {
    double best2 = 0;
    for (int it = 0; it < rep; it++) {
      e.reset_state(); gen.clear();
      int first = e.prefill(prompt); gen.push_back(first);
      std::vector<int> seq = prompt; seq.push_back(first); int pos = (int)prompt.size(), anchor = first; long cyc = 0, acc = 0;
      auto td0 = std::chrono::steady_clock::now();
      while ((int)gen.size() < ngen) {
        int d[MAXR]; int nd = ngram_draft(seq, ngmax, 4, d);
        int toks[MAXR]; toks[0] = anchor; for (int i = 0; i < nd; i++) toks[1 + i] = d[i];
        int out[MAXR]; e.run_rows(pos, toks, 1 + nd, out, 8);
        int a = 0; while (a < nd && d[a] == out[a]) a++;
        for (int i = 0; i <= a; i++) { gen.push_back(out[i]); seq.push_back(out[i]); }
        e.fold(a + 1);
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

  if (mode == "batch") {
    std::vector<std::vector<int>> prompts(B); std::vector<int> first(B), pos(B);
    for (int b = 0; b < B; b++) { prompts[b] = prompt; if (b) prompts[b][0] = prompt[0] + b * 7; }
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
      std::vector<std::vector<int>> genb(B);
      for (int b = 0; b < B; b++) { genb[b].push_back(first[b]); for (int i = 0; i < ngen - 1; i++) genb[b].push_back(h[(size_t)i * MAXR + b]); }
      if (outp) for (int b = 0; b < B; b++) { std::string fn = std::string(outp) + "." + std::to_string(b); FILE* f = fopen(fn.c_str(), "w"); for (int t : genb[b]) fprintf(f, "%d\n", t); fclose(f); }
      if (getenv("GGUFLASH_VERIFY")) {
        int bad = 0;
        for (int b = 0; b < B; b++) {
          e.seq = 0; e.reset_state(); int f1 = e.prefill(prompts[b]); e.ctl_plain(f1, (int)prompts[b].size()); cudaGraphExec_t g1 = e.graph(1, 1); CK(cudaStreamSynchronize(e.st));
          for (int i = 0; i < ngen - 1; i++) CK(cudaGraphLaunch(g1, e.st));
          std::vector<int> h1((size_t)(ngen - 1) * MAXR); CK(cudaMemcpyAsync(h1.data(), e.b.hist, h1.size() * 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st));
          int same = (f1 == genb[b][0]), tot = 1; for (int i = 0; i < ngen - 1; i++) { tot++; same += (h1[(size_t)i * MAXR] == genb[b][i + 1]); }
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
int gf_run_muse_glimmer(int argc, char** argv) { return gguflash::run(argc, argv); }
