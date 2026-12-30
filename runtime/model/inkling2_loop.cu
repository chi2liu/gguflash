// GGUFlash model family: Inkling-2-Mini (inkling2_loop: 48-visit looped transformer, 16-D rel-pos SWA/Full GQA, 4-tap ShortConv, 128-expert SiTU MoE), DFlash2 draft & Inkling2V vision
#include "cuda/abi/sys.h"
namespace gguflash { namespace {
#include "engine/engine.cuh"
#include "model/inkling2_loop/dims.cuh"
#include "model/inkling2_loop/kernels.cuh"
#include "model/inkling2_loop/model.cuh"
#include "model/inkling2_loop/prefill.cuh"
#include "model/inkling2_loop/dflash2.cuh"
#include "model/vision/muse_tower.cuh"
#include "engine/vision.cuh"
#include "engine/serve_hybrid.cuh"
#include "engine/lanes.cuh"
#include "engine/lanes_serve.cuh"
#include "model/inkling2_loop/lanes.cuh"

using VisCtxF = VisCtx<EInk, I_H>;
static VisCtxF* g_vc = nullptr;
static std::string g_mmproj;
static std::vector<ImgReq> g_cli_imgs;

int run(int argc, char** argv) {
  bool kv_paged = false, kv_q8 = false; size_t kv_pool_mb = 0;
  int serve_lanes = 0;
  const char* mpath = nullptr; const char* ids = nullptr; const char* checkp = nullptr; const char* outp = nullptr;
  int max_ctx_cap = 32768; bool ctx_auto = false; size_t cache_mb = 6144, reserve_mb = 4096;
  int ngen = 128, maxctx = 4096, rep = 1, ngmax = 7, B = 1;
  const char* listp = nullptr; const char* dfpath = nullptr; std::string mode = "plain";
  float temp = 0.f, topp = 1.f; int topk = 0; unsigned long long seed = 1;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "-m") mpath = argv[++i];
    else if (a == "--ids") ids = argv[++i];
    else if (a == "-n") ngen = atoi(argv[++i]);
    else if (a == "--ctx") { if (std::string(argv[i + 1]) == "auto") { ctx_auto = true; i++; } else maxctx = atoi(argv[++i]); }
    else if (a == "--max-ctx") max_ctx_cap = atoi(argv[++i]);
    else if (a == "--kv") { const std::string v = argv[++i]; if (v == "q8") kv_q8 = true; else if (v != "f16") { fprintf(stderr, "--kv f16|q8\n"); return 1; } }
    else if (a == "--kv-paged") kv_paged = true;
    else if (a == "--kv-pool-mb") kv_pool_mb = (size_t)atol(argv[++i]);
    else if (a == "--lanes") { const std::string v = argv[++i]; serve_lanes = v == "auto" ? 4 : atoi(v.c_str()); }
    else if (a == "--cache-mb") cache_mb = (size_t)atol(argv[++i]);
    else if (a == "--reserve-mb") reserve_mb = (size_t)atol(argv[++i]);
    else if (a == "--list") listp = argv[++i];
    else if (a == "-B") B = atoi(argv[++i]);
    else if (a == "--mode") mode = argv[++i];
    else if (a == "--rep") rep = atoi(argv[++i]);
    else if (a == "--ngmax") ngmax = atoi(argv[++i]);
    else if (a == "--df") dfpath = argv[++i];
    else if (a == "--check") checkp = argv[++i];
    else if (a == "-o") outp = argv[++i];
    else if (a == "--mmproj") g_mmproj = argv[++i];
    else if (a == "--image") { ImgReq r; r.h = atoi(argv[++i]); r.w = atoi(argv[++i]); r.path = argv[++i]; g_cli_imgs.push_back(r); }
    else if (a == "--temp") temp = (float)atof(argv[++i]);
    else if (a == "--top-p") topp = (float)atof(argv[++i]);
    else if (a == "--top-k") topk = atoi(argv[++i]);
    else if (a == "--seed") seed = strtoull(argv[++i], 0, 10);
  }
  if (!mpath || (!ids && !listp && mode != "serve")) {
    fprintf(stderr, "usage: gguflash -m model.gguf --ids prompt_ids.txt [-n N] [--check ref.txt]\n");
    return 1;
  }
  if (getenv("GGUFLASH_NW")) g_nw = atoi(getenv("GGUFLASH_NW"));
  if (getenv("GGUFLASH_NOPDL")) g_pdl = 0;
  if (getenv("GGUFLASH_TAPS")) g_taps_ink = true;

  Gguf g = load_gguf(mpath);
  auto t0 = std::chrono::steady_clock::now();
  if (mode != "batch" && mode != "lanes") B = 1;
  if (B > 16) { fprintf(stderr, "-B up to 16\n"); return 1; }
  if (ctx_auto) {
    size_t freeb = 0, totalb = 0; CK(cudaMemGetInfo(&freeb, &totalb));
    size_t draft_b = 0;
    if (dfpath) { FILE* f = fopen((std::string(dfpath) + ".bin").c_str(), "rb"); if (f) { fseek(f, 0, SEEK_END); draft_b = (size_t)ftell(f); fclose(f); } }
    const size_t fixed = g.size + draft_b + (size_t)4 * (1ull << 30) + (cache_mb + reserve_mb) * (1ull << 20);
    const size_t kv_tok = (size_t)I_VL * 2 * I_NKV * (kv_q8 ? I_HD + 4 : I_HD * 2) + (size_t)DraftDimsInk::D_DL * 2 * DraftDimsInk::D_NKV * HD * 2;
    const size_t ctx_slots = serve_lanes > 0 ? (size_t)serve_lanes + 1 : 1;
    long avail = (long)freeb - (long)fixed;
    maxctx = avail > 0 ? (int)std::min<size_t>((size_t)avail / (kv_tok * ctx_slots), (size_t)max_ctx_cap) : 0;
    maxctx = maxctx / 256 * 256;
    fprintf(stderr, "context plan: free %.1f GiB, GPU weights %.1f GiB, draft %.1f GiB, cache %zu MiB, reserve %zu MiB -> max context %d tokens\n",
            freeb / 1073741824.0, g.size / 1073741824.0, draft_b / 1073741824.0, cache_mb, reserve_mb, maxctx);
    if (maxctx < 1024) { fprintf(stderr, "not enough free GPU memory for a usable context\n"); return 1; }
  }

  MInk m = load_ink(g, maxctx, mode == "lanes" ? B + 1 : (mode == "serve" && serve_lanes > 0) ? serve_lanes + 1 : bucket(B), kv_paged, kv_pool_mb, kv_q8);
  EInk e; e.init(m); e.kv_extra = (checkp ? 4096 : ngen) + 64;
  if (kv_paged) fprintf(stderr, "paged KV: %d pages of %d positions\n", m.npages - 1, KV_PAGE);
  if (temp > 0.f) e.enable_sampling(temp, topk, topp, seed);

  PFInk* pf = nullptr;
  if (!g_mmproj.empty()) { VT = vis::load_any_tower(g_mmproj.c_str()); fprintf(stderr, "vision tower loaded (projection %d)\n", VT->proj); }
  if (!getenv("GGUFLASH_NOBIGPF")) {
    pf = new PFInk(); pf->init(getenv("GGUFLASH_PFB") ? atoi(getenv("GGUFLASH_PFB")) : 4096);
    e.big_prefill = [&](const std::vector<int>& prompt, std::function<void(int, int)> on_chunk) -> int {
      if (g_vc) return vision_prefill(e, *pf, *g_vc, prompt, on_chunk, g_taps_ink, TAPW);
      const int n = (int)prompt.size(); int pos = e.prefill_start, first = -1;
      while (n - pos >= 128) {
        const int c = std::min(pf->RB, n - pos); pf->forward(e, pos, &prompt[pos], c);
        if (on_chunk) {
          for (int off = 0; off < c; off += 64) {
            const int cc = std::min(64, c - off);
            if (g_taps_ink) CK(cudaMemcpyAsync(e.b.taps, pf->taps + (size_t)off * TAPW, (size_t)cc * TAPW * 4, cudaMemcpyDeviceToDevice, e.st));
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
    while (lf && fgets(buf, 512, lf)) {
      std::string l = buf; while (!l.empty() && (l.back() == 10 || l.back() == 13)) l.pop_back();
      if (!l.empty()) plist.push_back(l);
    }
    if (lf) fclose(lf);
    if (!plist.empty()) rep = (int)plist.size();
  }
  auto pick = [&](std::vector<int>& pr, int it) {
    if (plist.empty()) return true;
    pr = read_ids(plist[it].c_str());
    if ((int)pr.size() + ngen + 32 > maxctx) { fprintf(stderr, "run %d: SKIP (prompt %zu too long for --ctx)\n", it, pr.size()); return false; }
    fprintf(stderr, "run %d: prompt %s (%zu tok)\n", it, plist[it].c_str(), pr.size());
    return true;
  };
  std::vector<int> prompt;
  if (mode != "serve") prompt = read_ids(plist.empty() ? ids : plist[0].c_str());

  if (mode == "vembed") {
    if (g_cli_imgs.empty() || !outp) { fprintf(stderr, "vembed needs --image and -o FILE\n"); return 1; }
    const int fac = VT ? VT->factor : 28, pad = VT ? VT->pad_id : IMG_PAD;
    std::vector<int> P; for (auto& im : g_cli_imgs) P.insert(P.end(), (size_t)(im.h / fac) * (im.w / fac), pad);
    VisCtxF vc; const std::string err = vc.build(e, P, g_cli_imgs); if (!err.empty()) { fprintf(stderr, "image error: %s\n", err.c_str()); return 1; }
    vc.ensure(e); std::vector<float> h(vc.rows * (size_t)I_H); CK(cudaMemcpy(h.data(), vc.emb, h.size() * 4, cudaMemcpyDeviceToHost));
    FILE* f = fopen(outp, "wb"); fwrite(h.data(), 4, h.size(), f); fclose(f); printf("VEMBED %zu tokens x %d\n", vc.rows, I_H); return 0;
  }

  VisCtxF cli_vc;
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
      printf("VC %d top1 %d %.4f top2 %d %.4f ref %d %.4f %s gap_top12 %.4f gap_ref %.4f\n",
             j, i1, l[i1] - lse, i2, l[i2] - lse, ref_tok, l[ref_tok] - lse, i1 == ref_tok ? "MATCH" : "DIFF", l[i1] - l[i2], l[i1] - l[ref_tok]);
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

  if (mode != "serve" && (int)prompt.size() + ngen + 24 > maxctx) {
    fprintf(stderr, "prompt (%zu) + generation (%d) does not fit --ctx %d; raise --ctx\n", prompt.size(), ngen, maxctx);
    return 1;
  }

  if (mode == "lanes") {
    if (!dfpath) { fprintf(stderr, "lanes mode needs --df PREFIX\n"); return 1; }
    if (B < 1 || B > 16) { fprintf(stderr, "-B 1..16 lanes\n"); return 1; }
    g_taps_ink = true; DFInk* DF0 = new DFInk(); DF0->load(dfpath, maxctx); fprintf(stderr, "DFlash2 draft loaded (blk=%d)\n", DF0->blk);
    std::vector<std::vector<int>> prompts;
    if (plist.empty()) { for (int b = 0; b < B; b++) { prompts.push_back(prompt); if (b) prompts.back()[0] = prompt[0] + b * 7; } }
    else for (size_t i = 0; i < plist.size(); i++) { std::vector<int> pr = read_ids(plist[i].c_str()); if ((int)pr.size() + ngen + 32 > maxctx) { fprintf(stderr, "prompt %zu too long, skipped\n", i); pr.clear(); } prompts.push_back(pr); }
    return run_lanes<LanesInk>(e, DF0, B, maxctx, ngen, prompts, outp);
  }

  if (mode == "serve") {
    if (!dfpath) { fprintf(stderr, "serve mode needs --df PREFIX\n"); return 1; }
    g_taps_ink = true; DFInk* DFs = new DFInk(); DFs->load(dfpath, maxctx); fprintf(stderr, "DFlash2 draft loaded (blk=%d)\n", DFs->blk);
    if (serve_lanes > 0) {
      if (serve_lanes > 16) { fprintf(stderr, "--lanes 1..16\n"); return 1; }
      return run_lanes_serve<LanesInk>(e, DFs, "inkling-2-mini", serve_lanes, maxctx, cache_mb << 20);
    }
    const float sv_tau = getenv("GGUFLASH_KV_TAU") ? (float)atof(getenv("GGUFLASH_KV_TAU")) : 0.25f;
    const int sv_kv_min = getenv("GGUFLASH_KV_MIN") ? atoi(getenv("GGUFLASH_KV_MIN")) : 3;
    int* sv_ho_kv = nullptr; cudaEvent_t sv_ev = nullptr;
    if (sv_tau > 0.f && DFs->sel) {
      CK(cudaMallocHost(&sv_ho_kv, 4));
      CK(cudaEventCreateWithFlags(&sv_ev, cudaEventDisableTiming));
      for (int r = sv_kv_min; r <= DFs->blk; r++) (void)e.graph(r, 8);
      CK(cudaStreamSynchronize(e.st));
    }
    ServeHybrid<EInk, DFInk> sv(e, *DFs, "inkling-2-mini", maxctx, cache_mb << 20);
    sv.extra_snap_bytes = [&](int L) { return e.extra_snap_bytes(L); };
    sv.extra_copy_state = [&](char*& p, int L, bool to_snap) { e.extra_copy_state(p, L, to_snap, e.seq); };
    if (sv_tau > 0.f && DFs->sel) {
      sv.custom_draft_step = [&](int pos, int anchor, int* ho_d) -> int {
        e.ctl_consecutive(pos, &anchor, 1);
        DFs->run_block(e, pos, anchor, DFs->blk);
        launch(ink_adaptive_kv, 1, 512, e.st,
               (const int*)DFs->selcand, (const float*)DFs->selcandv, (const float*)DFs->selhs,
               (const uint16_t*)DFs->selPred, (const uint16_t*)DFs->selSucc,
               e.b.ctl, (const int*)DFs->dout, sv_ho_kv, DFs->blk - 1, sv_kv_min, sv_tau, e.m.softcap);
        CK(cudaMemcpyAsync(ho_d, DFs->dout, (DFs->blk - 1) * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaEventRecord(sv_ev, e.st));
        CK(cudaEventSynchronize(sv_ev));
        return *sv_ho_kv;
      };
    }
    std::unique_ptr<VisCtxF> svc;
    if (VT && pf) {
      sv.vision_begin = [&](const std::vector<int>& P, const std::vector<ImgReq>& imgs, std::vector<int>& key) -> std::string {
        svc.reset(new VisCtxF()); const std::string err = svc->build(e, P, imgs); if (!err.empty()) { svc.reset(); return err; }
        key = svc->key; g_vc = svc.get(); e.force_big = true; return std::string(); };
      sv.vision_cp_ok = [&](int len) { return svc && svc->cp_ok(len); };
      sv.vision_end = [&]() { g_vc = nullptr; e.force_big = false; };
    }
    sv.run(); return 0;
  }

  if (checkp) {
    std::vector<int> ref = read_ids(checkp); int bad = 0, tot = 0; std::vector<float> lg(e.m.V);
    e.reset_state();
    const int first = e.prefill(prompt); tot++;
    if (first != ref[0]) { bad++; CK(cudaMemcpy(lg.data(), e.b.logits, e.m.V * 4, cudaMemcpyDeviceToHost)); printf("mismatch at gen idx 0: got %d (%.3f) want %d (%.3f)\n", first, lg[first], ref[0], lg[ref[0]]); }
    std::vector<int> seq(ref.begin(), ref.end() - 1); int pos = 0, n = (int)seq.size();
    while (pos < n) {
      const int c = std::min(PREFILL_CHUNK, n - pos); int out[MAXR]; e.run_rows((int)prompt.size() + pos, &seq[pos], c, out);
      for (int i = 0; i < c; i++) {
        const int want = ref[pos + i + 1]; tot++;
        if (out[i] != want) {
          bad++; CK(cudaMemcpy(lg.data(), e.b.logits + (size_t)i * e.m.V, e.m.V * 4, cudaMemcpyDeviceToHost));
          if (bad <= 12) printf("mismatch at gen idx %d: got %d (%.3f) want %d (%.3f)\n", pos + i + 1, out[i], lg[out[i]], want, lg[want]);
        }
      }
      pos += c;
    }
    printf("CHECK agree %d/%d\n", tot - bad, tot); return 0;
  }

  if (getenv("GGUFLASH_BENCHROWS")) {
    std::vector<int> toks(16, 1000); int base = (int)prompt.size();
    e.reset_state();
    if (getenv("GGUFLASH_BENCHREAL") && (int)prompt.size() > 64) {
      base = (int)prompt.size() - 16; e.prefill(std::vector<int>(prompt.begin(), prompt.begin() + base));
      for (int i = 0; i < 16; i++) toks[i] = prompt[base + i];
    } else e.prefill(prompt);
    for (int R : {1, 2, 4, 8, 12, 16}) {
      e.ctl_consecutive(base, toks.data(), R);
      cudaGraphExec_t gx = e.graph(bucket(R), 8);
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
    g_taps_ink = true; DFInk* DF = new DFInk(); DF->load(dfpath, maxctx);
    const int DB_full = DF->blk;
    const int DB = getenv("GGUFLASH_KV") ? std::max(2, std::min(DB_full, atoi(getenv("GGUFLASH_KV")))) : DB_full;
    const float kv_tau = getenv("GGUFLASH_KV_TAU") ? (float)atof(getenv("GGUFLASH_KV_TAU")) : 0.25f;
    const int kv_min = getenv("GGUFLASH_KV_MIN") ? atoi(getenv("GGUFLASH_KV_MIN")) : 3;
    const bool use_tree = !e.m.kvq8 && kv_tau > 0.f && DF->sel && !oracle.size() && !getenv("GGUFLASH_NOTREE") && !getenv("GGUFLASH_DBG_NOBLK");
    fprintf(stderr, "DFlash2 draft loaded (blk=%d/%d, sel=%s, tau=%.2f, tree=%s)\n", DB, DB_full, DF->sel ? "on" : "off", kv_tau, use_tree ? "on" : "off");
    int *ho_t, *ho_d, *ho_kv; InkTreeCtl* ho_tc; int* d_meta;
    CK(cudaMallocHost(&ho_t, MAXR * 4)); CK(cudaMallocHost(&ho_d, MAXR * 4)); CK(cudaMallocHost(&ho_kv, 8));
    CK(cudaMallocHost(&ho_tc, sizeof(InkTreeCtl))); CK(cudaMalloc(&d_meta, 8));
    cudaEvent_t ev_draft; CK(cudaEventCreateWithFlags(&ev_draft, cudaEventDisableTiming));
    for (int r = ((kv_tau > 0.f && DF->sel) ? kv_min : DB); r <= DB; r++) {
      (void)e.graph(r, 8);
      if (use_tree && r <= 8) (void)e.graph_tree(r);
    }
    CK(cudaStreamSynchronize(e.st));
    double best3 = 0;
    for (int it = 0; it < rep; it++) {
      if (!pick(prompt, it)) continue;
      e.reset_state(); gen.clear();
      for (auto& l : DF->L) { CK(cudaMemset(l.Kc, 0, 0)); }
      int first = e.prefill(prompt, [&](int p0, int c) { DF->ctx_update(e, p0, c); }); gen.push_back(first);
      CK(cudaStreamSynchronize(e.st));
      std::vector<int> seq = prompt; seq.push_back(first); int pos = (int)prompt.size(), anchor = first;
      long cyc = 0, acc = 0, wide = 0;
      auto td0 = std::chrono::steady_clock::now();
      while ((int)gen.size() < ngen) {
        int d[MAXR];
        const int nd = getenv("GGUFLASH_NOLOOKUP") ? 0 : ((DB >= 16) ? ngram_draft(seq, DB - 1, 24, d) : ngram_draft(seq, 7, 6, d));
        int a = 0; bool did_tree = false; uint64_t path_packed = 0;
        if (nd > 0) {
          int toks[MAXR]; toks[0] = anchor; for (int i = 0; i < nd; i++) toks[1 + i] = d[i];
          int out[MAXR]; e.run_rows(pos, toks, 1 + nd, out, 8);
          while (a < nd && d[a] == out[a]) a++;
          for (int i = 0; i <= a; i++) { gen.push_back(out[i]); seq.push_back(out[i]); }
          anchor = out[a]; wide++;
        } else {
          e.ctl_consecutive(pos, &anchor, 1);
          int DB_step = DB, is_tree = 0;
          if (!getenv("GGUFLASH_DBG_NOBLK")) {
            if (use_tree) {
              DF->run_block(e, pos, anchor, DB_full);
              launch(sel_tree_build_ink, 1, 512, e.st,
                     (const int*)DF->selcand, (const float*)DF->selcandv, (const float*)DF->selhs,
                     (const uint16_t*)DF->selPred, (const uint16_t*)DF->selSucc,
                     e.b.ctl, e.b.tctl, DF->dout, d_meta, std::min(DB, 8), kv_min, kv_tau, e.m.softcap);
              CK(cudaMemcpyAsync(ho_kv, d_meta, 8, cudaMemcpyDeviceToHost, e.st));
              CK(cudaMemcpyAsync(ho_d, DF->dout, (std::min(DB, 8) - 1) * 4, cudaMemcpyDeviceToHost, e.st));
              CK(cudaEventRecord(ev_draft, e.st));
              CK(cudaEventSynchronize(ev_draft));
              DB_step = ho_kv[0]; is_tree = ho_kv[1];
            } else if (kv_tau > 0.f && DF->sel && !oracle.size()) {
              DF->run_block(e, pos, anchor, DB_full);
              launch(ink_adaptive_kv, 1, 512, e.st,
                     (const int*)DF->selcand, (const float*)DF->selcandv, (const float*)DF->selhs,
                     (const uint16_t*)DF->selPred, (const uint16_t*)DF->selSucc,
                     e.b.ctl, (const int*)DF->dout, ho_kv, DB - 1, kv_min, kv_tau, e.m.softcap);
              CK(cudaMemcpyAsync(ho_d, DF->dout, (DB - 1) * 4, cudaMemcpyDeviceToHost, e.st));
              CK(cudaEventRecord(ev_draft, e.st));
              CK(cudaEventSynchronize(ev_draft));
              DB_step = *ho_kv;
            } else if (getenv("GGUFLASH_KV_FULLDRAFT") && DB < DB_full) {
              DF->run_block(e, pos, anchor, DB_full);
              CK(cudaMemcpyAsync(&e.b.ctl->nrows, &DB, sizeof(int), cudaMemcpyHostToDevice, e.st));
            } else {
              DF->run_block(e, pos, anchor, DB);
            }
          }
          if (oracle.size()) {
            int toks[MAXR]; toks[0] = anchor;
            for (int i = 0; i < DB - 1; i++) toks[1 + i] = (gen.size() + i < oracle.size()) ? oracle[gen.size() + i] : 0;
            if (getenv("GGUFLASH_ORACLE_BAD")) toks[1 + atoi(getenv("GGUFLASH_ORACLE_BAD"))] = 1;
            e.ctl_consecutive(pos, toks, DB);
            for (int i = 0; i < DB - 1; i++) ho_d[i] = toks[1 + i];
          }
          e.wait_fold();
          if (is_tree) {
            did_tree = true;
            CK(cudaGraphLaunch(e.graph_tree(DB_step), e.st));
            CK(cudaMemcpyAsync(ho_t, e.b.out, DB_step * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaMemcpyAsync(ho_tc, e.b.tctl, sizeof(InkTreeCtl), cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            int cur = 0, n_acc = 0;
            while (true) {
              path_packed |= ((uint64_t)(cur & 15) << (4 * n_acc));
              n_acc++;
              const int tok = ho_t[cur];
              gen.push_back(tok); seq.push_back(tok); anchor = tok;
              if (n_acc >= DB_step) break;
              int nxt = -1;
              for (int c = cur + 1; c < DB_step; c++) {
                if ((int)ho_tc->parent[c] == cur && ho_tc->tok[c] == tok) { nxt = c; break; }
              }
              if (nxt < 0) break;
              cur = nxt;
            }
            a = n_acc - 1;
            e.commit_tree_path(path_packed, pos, n_acc);
          } else {
            CK(cudaGraphLaunch(e.graph(DB_step, 8), e.st));
            CK(cudaMemcpyAsync(ho_t, e.b.out, DB_step * 4, cudaMemcpyDeviceToHost, e.st));
            if (!oracle.size() && !(kv_tau > 0.f && DF->sel)) CK(cudaMemcpyAsync(ho_d, DF->dout, (DB_step - 1) * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            while (a < DB_step - 1 && ho_d[a] == ho_t[a]) a++;
            for (int i = 0; i <= a; i++) { gen.push_back(ho_t[i]); seq.push_back(ho_t[i]); }
            anchor = ho_t[a];
          }
        }
        if (getenv("GGUFLASH_DBGCYC")) {
          fprintf(stderr, "cyc %ld pos=%d %s a=%d toks:", cyc, pos, nd > 0 ? "LOOKUP" : (did_tree ? "tree" : "dflash"), a);
          for (int i = 0; i <= a; i++) fprintf(stderr, " %d", gen[gen.size() - 1 - a + i]);
          fprintf(stderr, "\n");
        }
        if (!getenv("GGUFLASH_DBG_NOCTX")) DF->ctx_update(e, pos, a + 1);
        if (did_tree) e.fold_path_async(path_packed, a + 1);
        else          e.fold_async(a + 1);
        pos += a + 1; cyc++; acc += a;
      }
      e.wait_fold(); CK(cudaStreamSynchronize(e.st)); gen.resize(ngen);
      const double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
      best3 = std::max(best3, (ngen - 1) / td);
      if (outp && !plist.empty()) { std::string fn = std::string(outp) + "." + std::to_string(it); FILE* f = fopen(fn.c_str(), "w"); for (int t : gen) fprintf(f, "%d\n", t); fclose(f); }
      fprintf(stderr, "run %d: DFlash2 spec: %d tok in %.3fs = %.1f tok/s  tokens/cycle=%.2f cycles=%ld (lookup cycles %ld)\n",
              it, ngen - 1, td, (ngen - 1) / td, (double)(acc + cyc) / cyc, cyc, wide);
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
      printf("batch B=%2d: prefill %.2fs, %d steps in %.3fs = %.1f steps/s, aggregate %.1f tok/s (per-seq %.1f)\n",
             B, tpre, ngen - 1, td, (ngen - 1) / td, B * (ngen - 1) / td, (ngen - 1) / td);
      std::vector<std::vector<int>> gen(B);
      for (int b = 0; b < B; b++) { gen[b].push_back(first[b]); for (int i = 0; i < ngen - 1; i++) gen[b].push_back(h[(size_t)i * MAXR + b]); }
      if (outp) for (int b = 0; b < B; b++) { std::string fn = std::string(outp) + "." + std::to_string(b); FILE* f = fopen(fn.c_str(), "w"); for (int t : gen[b]) fprintf(f, "%d\n", t); fclose(f); }
      if (getenv("GGUFLASH_VERIFY")) {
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
    fprintf(stderr, "run %d: prefill %.3fs (%zu tok = %.0f tok/s), decode %d tok in %.3fs = %.1f tok/s\n",
            it, tpre, prompt.size(), prompt.size() / tpre, ngen - 1, td, (ngen - 1) / td);
  }
  printf("BEST_TPS %.1f\n", best);
  if (outp) { FILE* f = fopen(outp, "w"); for (int t : gen) fprintf(f, "%d\n", t); fclose(f); }
  return 0;
}

} }  // namespace gguflash::(anonymous)
int gf_run_inkling2_loop(int argc, char** argv) { return gguflash::run(argc, argv); }
