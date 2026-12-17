#pragma once
// Lanes: speculative decoding (chain drafts) batched over concurrent sequences, for every family (qwen3, qwen35, qwen35moe).
// A lane is one running sequence with its own KV slot (+ GDN state / conv history slot in the hybrid families) and draft KV (a copy of the draft
// that shares its weights). The family plugs in through a traits struct Fam (see model/<family>/lanes.cuh):
//   BLOCK (draft tokens per block), POLICY_ONE_LANE (cost-aware policy also for a single lane), TAPW (floats per row of draft taps), policy() (pass-cost table),
//   next_ctl(e), enqueue(e, lanes layout, R, lanes) (one packed verification pass), admit(e, lane, prompt, on_chunk) (reset + prefill into the lane's slot),
//   block(e, draft, pos, anchor) (enqueue a draft block), lookup(seq, out) (n-gram chain), fold(e, slot, first, n) (commit accepted rows; no-op without recurrent state).
// Each cycle every active lane contributes 1 + k rows (anchor + lookup chain or DFlash2 block); all rows are packed into ONE verification pass
// of at most 64 rows. The GEMVs are row-invariant up to 64 rows (the K split depends only on K), attention splits depend only on the position, and
// the GDN rows of a lane are scanned from that lane's state with the same explicit-fma arithmetic as a single sequence, so every lane produces
// exactly the tokens of the same prompt decoded alone (greedy, or sampled with the per-position seeded sampler).
// Row budget: rows after the anchors are ranked by q_l^j (q_l = the lane's running acceptance) and the pass takes the m best, m maximising expected
// tokens per cycle time under LanePolicy (GGUFLASH_LANE_FIXED=1: as many rows as fit, up to GGUFLASH_LANE_MAXROWS).
// rows whose token is a block-draft token of a lane: read it on the device (no host round trip between draft and verify)
__global__ void lane_fill_tok(Ctl* ctl, const LCtl* lc) {
  const int r = threadIdx.x;
  if (r < lc->total && lc->dj[r] >= 0) ctl->tok[r] = lc->dsrc[lc->lane_of[r]][lc->dj[r]];
}
// Row policy: pass cost (ms) by row bucket on the target GPU plus a per-cycle and per-lane overhead (draft block, fold, draft context update).
// The defaults are the H100 measurements of each family; GGUFLASH_LANE_COST="r:ms,r:ms,..." and GGUFLASH_LANE_OVH="o0,o1" override them.
struct LanePolicy {
  std::map<int, double> cost; double ovh0 = 0.5, ovh1 = 1.0;
  double cost_ms(int bucket_rows) const { auto it = cost.lower_bound(bucket_rows); if (it == cost.end()) --it; return it->second; }
  void parse_env() {
    if (const char* c = getenv("GGUFLASH_LANE_COST")) { cost.clear(); std::string t = c; size_t p = 0; while (p < t.size()) { size_t q = t.find(',', p); if (q == std::string::npos) q = t.size(); int r; double ms; if (sscanf(t.substr(p, q - p).c_str(), "%d:%lf", &r, &ms) == 2) cost[r] = ms; p = q + 1; } }
    if (const char* o = getenv("GGUFLASH_LANE_OVH")) sscanf(o, "%lf,%lf", &ovh0, &ovh1);
  }
};
template <class E, class Fam> struct LaneRT {
  E* e = nullptr; int NL = 1; LCtl* d_lctl = nullptr; LCtl* ring[64]; int ri = 0; float* taps2 = nullptr; int* ho = nullptr;
  std::map<int, cudaGraphExec_t> graphs; SParams* d_spdummy = nullptr;
  void init(E& e_, int nl) {
    e = &e_; NL = nl; CK(cudaMalloc(&d_spdummy, sizeof(SParams))); CK(cudaMemset(d_spdummy, 0, sizeof(SParams))); CK(cudaMalloc(&d_lctl, sizeof(LCtl))); CK(cudaMemset(d_lctl, 0, sizeof(LCtl)));
    for (int i = 0; i < 64; i++) CK(cudaMallocHost(&ring[i], sizeof(LCtl)));
    CK(cudaMalloc(&taps2, (size_t)MAXR * Fam::TAPW * 4)); CK(cudaMallocHost(&ho, MAXR * 4)); CK(cudaMallocHost(&hod, 16 * (Fam::BLOCK + 1) * 4));
  }
  // sampled = 1: capture with the sampler tail even if the engine has no global sampling parameters (lanes serve: per-lane parameters in LCtl::sp)
  cudaGraphExec_t graph(int R, int sampled = 0) {
    const int key = R * 2 + sampled; auto it = graphs.find(key); if (it != graphs.end()) return it->second;
    cudaGraph_t gr; cudaGraphExec_t ex; SParams* keep = e->b.sp; if (sampled && !keep) e->b.sp = d_spdummy;
    CK(cudaStreamBeginCapture(e->st, cudaStreamCaptureModeGlobal));
    Fam::enqueue(*e, d_lctl, R, NL);
    CK(cudaStreamEndCapture(e->st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); CK(cudaGraphDestroy(gr));
    e->b.sp = keep; graphs[key] = ex; return ex;
  }
  // run one verification pass: lane i contributes rows [anchor, d...] at positions pos..pos+k. Block-draft tokens (dj >= 0) are taken from the lane's draft output on the device.
  // returns the target's token for every packed row in out[] and, for lanes with a block draft, its 7 draft tokens in hod[i*8..]
  int* hod = nullptr;
  void verify(int nact, const int* lane_slot, const int* lane_pos, const std::vector<std::vector<int>>& toks, const std::vector<std::vector<int>>& dj, const int* const* dsrc, const unsigned long long* salts, int* first, int* out, const SParams* lane_sp = nullptr) {
    LCtl* h = ring[ri++ & 63]; memset(h, 0, sizeof(LCtl));
    Ctl* c = Fam::next_ctl(*e); c->batched = 0; c->pos0 = 0; c->seq0 = 0;
    int total = 0;
    for (int i = 0; i < nact; i++) {
      first[i] = total; h->first[i] = total; h->n[i] = (int)toks[i].size(); h->slotl[i] = lane_slot[i]; h->salt[i] = salts ? salts[i] : 0ull; h->dsrc[i] = dsrc ? dsrc[i] : nullptr;
      for (size_t j = 0; j < toks[i].size(); j++) { const int r = total++; c->tok[r] = toks[i][j]; h->lane_of[r] = i; h->slot[r] = lane_slot[i]; h->pos[r] = lane_pos[i] + (int)j; h->dj[r] = dj[i][j]; }
    }
    h->total = total; h->nl = nact; c->nrows = total;
    bool sampled = false; if (lane_sp) { h->own_sp = 1; for (int i = 0; i < nact; i++) { h->sp[i] = lane_sp[i]; sampled |= lane_sp[i].temp > 0.f; } }
    const int R = bucket(total);
    for (int r = total; r < R; r++) { c->tok[r] = 0; h->lane_of[r] = 0; h->slot[r] = NL; h->pos[r] = 0; h->dj[r] = -1; }          // padding rows live in the dummy slot
    CK(cudaMemcpyAsync(e->b.ctl, c, sizeof(Ctl), cudaMemcpyHostToDevice, e->st));
    CK(cudaMemcpyAsync(d_lctl, h, sizeof(LCtl), cudaMemcpyHostToDevice, e->st));
    launch(lane_fill_tok, 1, 64, e->st, e->b.ctl, (const LCtl*)d_lctl);
    CK(cudaGraphLaunch(graph(R, sampled ? 1 : 0), e->st));
    CK(cudaMemcpyAsync(ho, e->b.out, R * 4, cudaMemcpyDeviceToHost, e->st));
    for (int i = 0; i < nact; i++) if (dsrc && dsrc[i]) CK(cudaMemcpyAsync(hod + i * (Fam::BLOCK + 1), dsrc[i], Fam::BLOCK * 4, cudaMemcpyDeviceToHost, e->st));
    CK(cudaStreamSynchronize(e->st));
    for (int r = 0; r < total; r++) out[r] = ho[r];
  }
  // after acceptance: fold the accepted rows of one lane into its recurrent state, and hand its taps to its draft
  void commit(int slot, int first, int n_acc_rows) { Fam::fold(*e, slot, first, n_acc_rows); }
  void stage_taps(int first, int rows) {         // lane rows -> front of e.b.taps (where the draft's context pass reads them)
    if (first == 0) return;
    const size_t nb = (size_t)rows * Fam::TAPW * 4;
    CK(cudaMemcpyAsync(taps2, e->b.taps + (size_t)first * Fam::TAPW, nb, cudaMemcpyDeviceToDevice, e->st));
    CK(cudaMemcpyAsync(e->b.taps, taps2, nb, cudaMemcpyDeviceToDevice, e->st));
  }
};

// speculation x batching: NLn lanes; prompts are admitted into lanes as they free up. Every lane's output equals the same prompt decoded alone.
// enq captures one packed verification pass of the family (its forward pass with a lanes layout); Fam::TAPW is the width of one row of draft taps.
template <class Fam, class E, class DF>
int run_lanes(E& e, DF* DF0, int NLn, int maxctx, int ngen, std::vector<std::vector<int>> prompts, const char* outp) {
  LanePolicy pol = Fam::policy();
  {
    pol.parse_env();
    std::vector<DF> DFl(NLn, *DF0);                                   // shared weights, private draft KV / control / graphs / pinned rings per lane
    for (int l = 0; l < NLn; l++) {
      DF& d = DFl[l]; d.ri = 0; d.ctxg.clear(); d.blkg = nullptr;
      for (auto& ly : d.L) { const size_t kv = (size_t)8 * maxctx * HD * sizeof(half); CK(cudaMalloc(&ly.Kc, kv)); CK(cudaMalloc(&ly.Vc, kv)); }
      CK(cudaMalloc(&d.dctl, sizeof(DCtl))); CK(cudaMemset(d.dctl, 0, sizeof(DCtl))); CK(cudaMalloc(&d.dout, 16 * 4));
      for (int i = 0; i < 64; i++) CK(cudaMallocHost(&d.ring[i], sizeof(DCtl)));
    }
    LaneRT<E, Fam> rt; rt.init(e, NLn);
    if (getenv("GGUFLASH_LANE_BENCHROWS")) {              // cost of one packed verification pass vs rows (all rows in lane 0)
      Fam::admit(e, 0, prompts[0], nullptr); CK(cudaStreamSynchronize(e.st));
      int outb[MAXR], firstb[1]; const int slotb[1] = {0}, posb[1] = {(int)prompts[0].size()};
      for (int R : {1, 2, 4, 8, 12, 16, 24, 32, 48, 64}) {
        std::vector<std::vector<int>> tk(1, std::vector<int>(R, 1000)), dj(1, std::vector<int>(R, -1));
        rt.verify(1, slotb, posb, tk, dj, nullptr, nullptr, firstb, outb);                 // uploads the layout, captures the graph
        cudaEvent_t ea, eb; cudaEventCreate(&ea); cudaEventCreate(&eb); const int Rb = bucket(R);
        cudaEventRecord(ea, e.st); for (int i = 0; i < 50; i++) CK(cudaGraphLaunch(rt.graph(Rb), e.st)); cudaEventRecord(eb, e.st); CK(cudaEventSynchronize(eb));
        float ms; cudaEventElapsedTime(&ms, ea, eb); printf("PASS R=%2d (bucket %2d): %.3f ms\n", R, Rb, ms / 50);
      }
      return 0;
    }
    const int NP = (int)prompts.size(); const int KMAX = getenv("GGUFLASH_LANE_KMAX") ? atoi(getenv("GGUFLASH_LANE_KMAX")) : Fam::BLOCK; const int MAXTOT = getenv("GGUFLASH_LANE_MAXROWS") ? std::min(MAXR, atoi(getenv("GGUFLASH_LANE_MAXROWS"))) : 64; /* default policy: cost-aware row count (LANE_FIXED=1: always as many rows as fit, up to LANE_MAXROWS) */ const bool auto_rows = getenv("GGUFLASH_LANE_FIXED") == nullptr && (NLn >= 2 || Fam::POLICY_ONE_LANE); const bool equal_split = getenv("GGUFLASH_LANE_EQUAL") != nullptr;
    struct Lane { int idx = -1; std::vector<int> seq, gen; int pos = 0, anchor = 0; double q = 0.7; long cyc = 0, acc = 0; bool active = false; };
    std::vector<Lane> lanes(NLn); std::vector<std::vector<int>> results(NP);
    int next_prompt = 0; double t_prefill = 0; long cycles = 0, rows_sum = 0; 
    auto admit = [&](int l) {
      while (next_prompt < NP && prompts[next_prompt].empty()) next_prompt++;
      if (next_prompt >= NP) { lanes[l].active = false; return; }
      auto tp = std::chrono::steady_clock::now();
      Lane& ln = lanes[l]; ln.idx = next_prompt++; const std::vector<int>& pr = prompts[ln.idx];
      CK(cudaStreamSynchronize(e.st));          // the previous request's fold must finish before the legacy-stream memsets of a state reset (they do not wait for e.st)
      const int first = Fam::admit(e, l, pr, [&](int p0, int c) { if (!getenv("GGUFLASH_LANE_NOCTX")) DFl[l].ctx_update(e, p0, c); });
      CK(cudaStreamSynchronize(e.st));
      ln.seq = pr; ln.seq.push_back(first); ln.gen.assign(1, first); ln.pos = (int)pr.size(); ln.anchor = first; ln.q = 0.7; ln.cyc = ln.acc = 0; ln.active = true;
      t_prefill += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
    };
    double tA = 0, tB = 0, tC = 0; auto now = [] { return std::chrono::steady_clock::now(); }; auto sec = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    auto wall0 = std::chrono::steady_clock::now();
    for (int l = 0; l < NLn; l++) admit(l);
    long gen_tokens = 0;
    while (true) {
      const auto c0 = now();
      std::vector<int> act; for (int l = 0; l < NLn; l++) if (lanes[l].active) act.push_back(l);
      if (act.empty()) break;
      const int na = (int)act.size();
      // 1. which lanes draft by lookup (host tokens) and which by the DFlash2 block (device tokens, 7 candidates)
      std::vector<std::vector<int>> dr(na); std::vector<char> blk(na, 0); std::vector<int> cap(na, 0);
      for (int i = 0; i < na; i++) {
        Lane& ln = lanes[act[i]]; int d[MAXR]; const int nd = (KMAX == 0 || getenv("GGUFLASH_NOLOOKUP")) ? 0 : Fam::lookup(ln.seq, d);
        if (nd > 0) { dr[i].assign(d, d + nd); cap[i] = std::min(nd, KMAX); }
        else if (KMAX > 0) { blk[i] = 1; cap[i] = std::min(Fam::BLOCK, KMAX); }
      }
      // 2. row budget. Rows after the anchors are ranked by the estimated probability that their chain position is accepted (q_l^j); the pass takes the best m of them,
      //    m = as many as fit (fixed policy) or the m that maximizes expected tokens per cycle time under the measured pass-cost table (LANE_AUTO).
      std::vector<int> kk(na, 0);
      {
        struct Cand { double v; int i, j; };
        std::vector<Cand> cs;
        for (int i = 0; i < na; i++) for (int j = 1; j <= cap[i]; j++) cs.push_back({equal_split ? 1.0 / j - 1e-6 * i : std::pow(lanes[act[i]].q, j), i, j});
        std::stable_sort(cs.begin(), cs.end(), [](const Cand& x, const Cand& y) { return x.v > y.v; });
        int m = std::min((int)cs.size(), std::max(0, MAXTOT - na));
        if (auto_rows) {
          double tok = na, bestr = -1; int bm = 0;
          for (int t = 0; t <= m; t++) { if (t > 0) tok += cs[t - 1].v; const double ms = pol.cost_ms(bucket(na + t)) + pol.ovh0 + pol.ovh1 * na; const double r = tok / ms; if (r > bestr) { bestr = r; bm = t; } }
          m = bm;
        }
        for (int t = 0; t < m; t++) kk[cs[t].i]++;
      }
      // 3. enqueue the block drafts, then one packed verification pass (the block tokens reach the pass on the device); a single sync per cycle
      std::vector<std::vector<int>> toks(na), dj(na); std::vector<int> slot(na), pos0(na), first(na); std::vector<const int*> dsrc(na, nullptr);
      for (int i = 0; i < na; i++) {
        Lane& ln = lanes[act[i]];
        if (blk[i]) { Fam::block(e, DFl[act[i]], ln.pos, ln.anchor); dsrc[i] = DFl[act[i]].dout; }
        toks[i].push_back(ln.anchor); dj[i].push_back(-1);
        for (int j = 0; j < kk[i]; j++) { toks[i].push_back(blk[i] ? 0 : dr[i][j]); dj[i].push_back(blk[i] ? j : -1); }
        slot[i] = act[i]; pos0[i] = ln.pos;
      }
      const auto c1 = now();
      int out[MAXR]; rt.verify(na, slot.data(), pos0.data(), toks, dj, dsrc.data(), nullptr, first.data(), out);
      const auto c2 = now(); tA += sec(c0, c1); tB += sec(c1, c2);
      for (int i = 0; i < na; i++) if (blk[i]) dr[i].assign(rt.hod + i * (Fam::BLOCK + 1), rt.hod + i * (Fam::BLOCK + 1) + Fam::BLOCK);
      cycles++; rows_sum += first[na - 1] + (int)toks[na - 1].size();
      // 4. per lane: accept the longest prefix equal to the target's tokens, fold, update the draft context
      for (int i = 0; i < na; i++) {
        const int l = act[i]; Lane& ln = lanes[l]; int a = 0; while (a < kk[i] && dr[i][a] == out[first[i] + a]) a++;
        if (getenv("GGUFLASH_LANE_TRACE") && ln.gen.size() < 12) { fprintf(stderr, "TRACE lane %d prompt %d cyc %ld pos %d anchor %d k %d a %d out:", l, ln.idx, ln.cyc, ln.pos, ln.anchor, kk[i], a); for (int j = 0; j <= kk[i]; j++) fprintf(stderr, " %d", out[first[i] + j]); fprintf(stderr, "\n"); }
        for (int j = 0; j <= a; j++) { ln.gen.push_back(out[first[i] + j]); ln.seq.push_back(out[first[i] + j]); }
        rt.commit(l, first[i], a + 1);
        rt.stage_taps(first[i], a + 1); if (!getenv("GGUFLASH_LANE_NOCTX")) DFl[l].ctx_update(e, ln.pos, a + 1);
        ln.pos += a + 1; ln.anchor = out[first[i] + a]; ln.cyc++; ln.acc += a;
        if (kk[i] > 0) ln.q = 0.85 * ln.q + 0.15 * ((double)a / kk[i]);
      }
      tC += sec(c2, now());
      // 5. retire finished lanes, admit waiting prompts
      for (int i = 0; i < na; i++) {
        const int l = act[i]; Lane& ln = lanes[l];
        if ((int)ln.gen.size() >= ngen) { ln.gen.resize(ngen); results[ln.idx] = ln.gen; gen_tokens += ngen - 1; admit(l); }
      }
    }
    CK(cudaStreamSynchronize(e.st));
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count(), dec = wall - t_prefill;
    printf("LANES %d: %d prompts, %ld tokens: wall %.2fs (prefill %.2fs) -> decode %.1f tok/s aggregate, %.1f incl. prefill; %.2f rows/pass, %ld passes, %.2f ms/cycle (host pre %.2f, drafts+pass %.2f, commit %.2f)\n", NLn, NP, gen_tokens, wall, t_prefill, gen_tokens / dec, gen_tokens / wall, (double)rows_sum / std::max(1L, cycles), cycles, 1000.0 * dec / std::max(1L, cycles), 1000.0 * tA / std::max(1L, cycles), 1000.0 * tB / std::max(1L, cycles), 1000.0 * tC / std::max(1L, cycles));
    if (outp) for (int i = 0; i < NP; i++) if (!results[i].empty()) { std::string fn = std::string(outp) + "." + std::to_string(i); FILE* f = fopen(fn.c_str(), "w"); for (int t : results[i]) fprintf(f, "%d\n", t); fclose(f); }
    if (getenv("GGUFLASH_LANE_REF")) {                  // byte-equality with reference runs (plain / single-lane), files <prefix>.<prompt index>
      int same = 0, tot = 0;
      for (int i = 0; i < NP; i++) if (!results[i].empty()) { std::string fn = std::string(getenv("GGUFLASH_LANE_REF")) + "." + std::to_string(i); FILE* f = fopen(fn.c_str(), "r"); if (!f) continue;
        std::vector<int> ref; int t; while (fscanf(f, "%d", &t) == 1) ref.push_back(t); fclose(f); ref.resize(std::min<size_t>(ref.size(), results[i].size())); tot++; same += (ref == std::vector<int>(results[i].begin(), results[i].begin() + ref.size()) && ref.size() == results[i].size()); }
      printf("LANE_REF identical %d/%d\n", same, tot);
    }
    return 0;
  }
}
