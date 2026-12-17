#pragma once
// Lanes serve: concurrent requests batched with speculation (engine/lanes.cuh), behind the same JSON-lines protocol as serve mode
// (GEN / CANCEL / QUIT in; ready / tok / done / error out). Up to NL requests run at once, one per lane; a request that arrives while every lane is busy waits.
// Every lane emits exactly the tokens of the same request decoded alone; per-request sampling parameters travel in LCtl::sp. The prefix cache works per lane slot.
// Extra family hooks (model/<family>/lanes.cuh): snap_bytes(e, draft, L), copy_state(e, draft, buf, L, to_snap, slot, maxctx), reset(e, lane), prefill_from(e, lane, prompt, start, on_chunk).
struct SLane {
  bool active = false; long id = 0; std::vector<int> seq; int pos = 0, anchor = 0, n = 0, cached = 0, max_new = 0, emitted = 0, cycles = 0; double q = 0.7;
  std::set<int> stops; SParams sp{}; std::string finish = "length"; double t0 = 0, t1 = 0;
};

struct SnapL { std::vector<int> toks; int L = 0; char* buf = nullptr; size_t bytes = 0; unsigned long long used = 0; };
template <class Fam, class E, class DF> struct LaneServe {
  E& e; std::vector<DF>& DFl; LaneRT<E, Fam>& rt; const char* model_name; LanePolicy pol; int NL, maxctx, KMAX; size_t budget; std::vector<SnapL*> snaps; unsigned long long tick = 0; size_t total = 0;
  std::mutex mu; std::condition_variable cv; std::deque<std::string> q; std::set<long> cancelled; bool quit = false;
  std::vector<SLane> lanes; long cycles_total = 0, rows_total = 0, tok_total = 0; const bool fixed_rows; const int maxtot;
  LaneServe(E& e_, std::vector<DF>& d_, LaneRT<E, Fam>& rt_, const char* name, int nl, int mc, size_t bud)
    : e(e_), DFl(d_), rt(rt_), model_name(name), pol(Fam::policy()), NL(nl), maxctx(mc), budget(bud), lanes(nl), fixed_rows(getenv("GGUFLASH_LANE_FIXED") != nullptr), maxtot(getenv("GGUFLASH_LANE_MAXROWS") ? std::min(MAXR, atoi(getenv("GGUFLASH_LANE_MAXROWS"))) : 64) {
    KMAX = getenv("GGUFLASH_LANE_KMAX") ? atoi(getenv("GGUFLASH_LANE_KMAX")) : Fam::BLOCK; pol.parse_env();
  }
  // the prompt's first token is sampled by the prefill graphs, which read the engine-wide parameters: switch them (and the graph set) per request,
  // and back to greedy before the next lanes pass (lanes passes carry per-lane parameters in LCtl::sp)
  SParams* d_sp1 = nullptr; bool pf_sampled = false; decltype(E::graphs) pf_other;
  void prefill_sampling(bool on, const SParams& p) {
    if (!d_sp1) CK(cudaMalloc(&d_sp1, sizeof(SParams)));
    if (on != pf_sampled) { CK(cudaStreamSynchronize(e.st)); std::swap(e.graphs, pf_other); pf_sampled = on; e.b.sp = on ? d_sp1 : nullptr; }
    if (on) CK(cudaMemcpy(d_sp1, &p, sizeof(SParams), cudaMemcpyHostToDevice));
  }
  // ---- prefix cache (per lane slot): the family copies its per-slot state (attention KV, recurrent state, the lane's draft KV) to / from a snapshot
  size_t snap_bytes(int L) const { return Fam::snap_bytes(e, DFl[0], L); }
  void copy_state(char* buf, int L, bool to_snap, int slot, DF& D) { Fam::copy_state(e, D, buf, L, to_snap, slot, maxctx); }
  SnapL* find_exact(const std::vector<int>& t) { for (auto* s : snaps) if (s->toks == t) return s; return nullptr; }
  SnapL* find_best(const std::vector<int>& P) {
    SnapL* best = nullptr;
    for (auto* s : snaps) { const int L = s->L; if (L >= (int)P.size() || (best && L <= best->L)) continue; if (std::equal(s->toks.begin(), s->toks.end(), P.begin())) best = s; }
    return best;
  }
  void evict_for(size_t need) {
    while (!snaps.empty() && total + need > budget) {
      size_t vi = 0; for (size_t i = 1; i < snaps.size(); i++) if (snaps[i]->used < snaps[vi]->used) vi = i;
      SnapL* v = snaps[vi]; CK(cudaStreamSynchronize(e.st)); CK(cudaFree(v->buf)); total -= v->bytes; snaps.erase(snaps.begin() + vi); delete v;
    }
  }
  void save(const std::vector<int>& toks, int L, int slot) {
    if (SnapL* s = find_exact(std::vector<int>(toks.begin(), toks.begin() + L))) { s->used = ++tick; return; }
    const size_t need = snap_bytes(L); if (need > budget) return;
    evict_for(need);
    SnapL* s = new SnapL(); s->toks.assign(toks.begin(), toks.begin() + L); s->L = L; s->bytes = need; s->used = ++tick;
    if (cudaMalloc(&s->buf, need) != cudaSuccess) { cudaGetLastError(); delete s; return; }
    copy_state(s->buf, L, true, slot, DFl[slot]); total += need; snaps.push_back(s);
  }
  static void emit(const char* s) { static std::mutex om; std::lock_guard<std::mutex> l(om); fputs(s, stdout); fputc('\n', stdout); fflush(stdout); }
  void emit_tokens(long id, const int* t, int n) {
    std::string s = "{\"ev\":\"tok\",\"id\":" + std::to_string(id) + ",\"t\":["; for (int i = 0; i < n; i++) { if (i) s += ','; s += std::to_string(t[i]); } s += "]}"; emit(s.c_str());
  }
  void emit_error(long id, const char* msg) { char b[300]; snprintf(b, sizeof b, "{\"ev\":\"error\",\"id\":%ld,\"msg\":\"%s\"}", id, msg); emit(b); }
  bool is_cancelled(long id) { std::lock_guard<std::mutex> l(mu); return cancelled.count(id) > 0; }
  static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  int active_count() const { int c = 0; for (auto& l : lanes) c += l.active; return c; }

  // tokens of one accepted batch: stop handling, max_new; returns true when the lane must finish
  bool push(SLane& ln, const int* toks, int cnt) {
    std::vector<int> out;
    for (int i = 0; i < cnt; i++) {
      if (ln.stops.count(toks[i])) { ln.finish = "stop"; break; }
      if (ln.emitted + (int)out.size() >= ln.max_new) { ln.finish = "length"; break; }
      out.push_back(toks[i]);
    }
    ln.emitted += (int)out.size(); if (!out.empty()) { emit_tokens(ln.id, out.data(), (int)out.size()); tok_total += (long)out.size(); }
    return ln.finish == "stop" || ln.emitted >= ln.max_new;
  }
  void finish_lane(int l, bool save_state) {
    SLane& ln = lanes[l]; CK(cudaStreamSynchronize(e.st)); const double t2 = now();
    if (save_state && ln.pos > ln.n) save(ln.seq, ln.pos, l);
    char b[420]; snprintf(b, sizeof b, "{\"ev\":\"done\",\"id\":%ld,\"finish\":\"%s\",\"prompt\":%d,\"cached\":%d,\"completion\":%d,\"prefill_s\":%.4f,\"decode_s\":%.4f,\"cycles\":%d,\"cache_entries\":%zu,\"cache_mb\":%zu,\"lane\":%d}",
             ln.id, ln.finish.c_str(), ln.n, ln.cached, ln.emitted, ln.t1 - ln.t0, t2 - ln.t1, ln.cycles, snaps.size(), total >> 20, l); emit(b);
    { std::lock_guard<std::mutex> g(mu); cancelled.erase(ln.id); }
    ln.active = false; ln.seq.clear(); ln.seq.shrink_to_fit();
  }

  // parse a GEN line and start it on lane l (prefill, first token). The prompt prefill stalls the other lanes for its duration.
  void admit(int l, const std::string& line) {
    std::istringstream is(line); std::string cmd; long id = 0; int max_new, top_k, nstop, ncp, n; float temp, top_p; unsigned long long seed;
    is >> cmd >> id >> max_new >> temp >> top_p >> top_k >> seed >> nstop; std::set<int> stops; for (int i = 0; i < nstop; i++) { int t; is >> t; stops.insert(t); }
    is >> ncp; std::vector<int> cps(ncp); for (auto& c : cps) is >> c; is >> n; std::vector<int> P(n); for (auto& t : P) is >> t;
    if (!is) { emit_error(id, "malformed request"); return; }
    if (cmd == "GENV") { emit_error(id, "image input is not supported with --lanes"); return; }
    if (n < 1 || n + 17 > maxctx) { char b[200]; snprintf(b, sizeof b, "prompt of %d tokens does not fit the context of %d", n, maxctx); emit_error(id, b); return; }
    max_new = std::min(max_new, maxctx - n - 16); if (max_new < 1) max_new = 1;
    SLane& ln = lanes[l]; ln = SLane(); ln.id = id; ln.n = n; ln.max_new = max_new; ln.stops = stops; ln.sp.temp = temp; ln.sp.top_p = top_p; ln.sp.top_k = top_k; ln.sp.pad = 0; ln.sp.seed = seed;
    ln.t0 = now();
    CK(cudaStreamSynchronize(e.st));          // the previous request's fold must finish before the legacy-stream memsets of a state reset
    e.kv_extra = max_new + 64; e.kv_begin(l, n + max_new + 64);            // paged KV: this request's pages (no-op for the contiguous cache)
    SnapL* s = find_best(P); int start = 0;
    if (s) { s->used = ++tick; copy_state(s->buf, s->L, false, l, DFl[l]); start = s->L; } else Fam::reset(e, l);
    auto cb = [&](int p0, int c) { DFl[l].ctx_update(e, p0, c); };
    prefill_sampling(ln.sp.temp > 0.f, ln.sp);
    if (n >= 2) cps.push_back(n - 1);
    std::sort(cps.begin(), cps.end()); cps.erase(std::unique(cps.begin(), cps.end()), cps.end()); int cur = start;
    for (int cp : cps) if (cp > cur && cp < n) {
      std::vector<int> sub(P.begin(), P.begin() + cp); Fam::prefill_from(e, l, sub, cur, cb); cur = cp; save(sub, cp, l);
    }
    const int first = Fam::prefill_from(e, l, P, cur, cb); CK(cudaStreamSynchronize(e.st));
    prefill_sampling(false, ln.sp);
    ln.t1 = now(); ln.cached = start; ln.seq = P; ln.seq.push_back(first); ln.pos = n; ln.anchor = first; ln.q = 0.7; ln.active = true;
    if (push(ln, &first, 1)) finish_lane(l, true);
  }

  // one speculative cycle for all active lanes
  void cycle() {
    std::vector<int> act; for (int l = 0; l < NL; l++) if (lanes[l].active) act.push_back(l);
    const int na = (int)act.size(); if (na == 0) return;
    std::vector<std::vector<int>> dr(na); std::vector<char> blk(na, 0); std::vector<int> cap(na, 0);
    for (int i = 0; i < na; i++) {
      SLane& ln = lanes[act[i]]; int d[MAXR]; const int nd = (KMAX == 0 || getenv("GGUFLASH_NOLOOKUP")) ? 0 : Fam::lookup(ln.seq, d);
      if (nd > 0) { dr[i].assign(d, d + nd); cap[i] = std::min(nd, KMAX); } else if (KMAX > 0) { blk[i] = 1; cap[i] = std::min(Fam::BLOCK, KMAX); }
    }
    std::vector<int> kk(na, 0);
    {
      struct Cand { double v; int i, j; }; std::vector<Cand> cs;
      for (int i = 0; i < na; i++) for (int j = 1; j <= cap[i]; j++) cs.push_back({std::pow(lanes[act[i]].q, j), i, j});
      std::stable_sort(cs.begin(), cs.end(), [](const Cand& x, const Cand& y) { return x.v > y.v; });
      int m = std::min((int)cs.size(), std::max(0, maxtot - na));
      if (!fixed_rows && (na >= 2 || Fam::POLICY_ONE_LANE)) {                        // cost-aware: the m that maximizes expected accepted tokens per cycle time
        double tok = na, bestr = -1; int bm = 0;
        for (int t = 0; t <= m; t++) { if (t > 0) tok += cs[t - 1].v; const double ms = pol.cost_ms(bucket(na + t)) + pol.ovh0 + pol.ovh1 * na; const double r = tok / ms; if (r > bestr) { bestr = r; bm = t; } }
        m = bm;
      }
      for (int t = 0; t < m; t++) kk[cs[t].i]++;
    }
    std::vector<std::vector<int>> toks(na), dj(na); std::vector<int> slot(na), pos0(na), first(na); std::vector<const int*> dsrc(na, nullptr); std::vector<SParams> sps(na); bool sampled = false;
    for (int i = 0; i < na; i++) {
      SLane& ln = lanes[act[i]];
      if (blk[i]) { Fam::block(e, DFl[act[i]], ln.pos, ln.anchor); dsrc[i] = DFl[act[i]].dout; }
      toks[i].push_back(ln.anchor); dj[i].push_back(-1);
      for (int j = 0; j < kk[i]; j++) { toks[i].push_back(blk[i] ? 0 : dr[i][j]); dj[i].push_back(blk[i] ? j : -1); }
      slot[i] = act[i]; pos0[i] = ln.pos; sps[i] = ln.sp; sampled |= ln.sp.temp > 0.f;
    }
    int out[MAXR]; rt.verify(na, slot.data(), pos0.data(), toks, dj, dsrc.data(), nullptr, first.data(), out, sps.data());
    for (int i = 0; i < na; i++) if (blk[i]) dr[i].assign(rt.hod + i * (Fam::BLOCK + 1), rt.hod + i * (Fam::BLOCK + 1) + Fam::BLOCK);
    cycles_total++; rows_total += first[na - 1] + (int)toks[na - 1].size();
    std::vector<int> done_lanes;
    for (int i = 0; i < na; i++) {
      const int l = act[i]; SLane& ln = lanes[l]; int a = 0; while (a < kk[i] && dr[i][a] == out[first[i] + a]) a++;
      int acc[MAXR]; for (int j = 0; j <= a; j++) { acc[j] = out[first[i] + j]; ln.seq.push_back(acc[j]); }
      rt.commit(l, first[i], a + 1); rt.stage_taps(first[i], a + 1); DFl[l].ctx_update(e, ln.pos, a + 1);
      ln.pos += a + 1; ln.anchor = acc[a]; ln.cycles++;
      if (kk[i] > 0) ln.q = 0.85 * ln.q + 0.15 * ((double)a / kk[i]);
      bool stopnow = push(ln, acc, a + 1);
      if (!stopnow && ln.pos + 24 > maxctx) { ln.finish = "length"; stopnow = true; }
      if (stopnow) done_lanes.push_back(l);
    }
    for (int l : done_lanes) finish_lane(l, true);
  }

  void run() {
    char b[300]; snprintf(b, sizeof b, "{\"ev\":\"ready\",\"maxctx\":%d,\"model\":\"%s\",\"cache_budget_mb\":%zu,\"lanes\":%d}", maxctx, model_name, budget >> 20, NL); emit(b);
    std::thread reader([&] {
      std::string line;
      while (std::getline(std::cin, line)) {
        std::lock_guard<std::mutex> l(mu);
        if (line.rfind("CANCEL", 0) == 0) { long id = atol(line.c_str() + 6); cancelled.insert(id); }
        else if (line.rfind("QUIT", 0) == 0) quit = true; else if (!line.empty()) q.push_back(line);
        cv.notify_all();
      }
      std::lock_guard<std::mutex> l(mu); quit = true; cv.notify_all();
    });
    for (;;) {
      // cancelled lanes
      for (int l = 0; l < NL; l++) if (lanes[l].active && is_cancelled(lanes[l].id)) { lanes[l].finish = "cancel"; finish_lane(l, false); }
      // admit as many waiting requests as there are free lanes (each admission stalls the running lanes for its prefill)
      for (;;) {
        int fl = -1; for (int l = 0; l < NL; l++) if (!lanes[l].active) { fl = l; break; }
        std::string line;
        {
          std::unique_lock<std::mutex> g(mu);
          if (active_count() == 0 && q.empty() && !quit) cv.wait(g, [&] { return !q.empty() || quit; });
          if (fl < 0 || q.empty()) break;
          line = q.front(); q.pop_front();
          // a request cancelled before it started
          std::istringstream is(line); std::string cmd; long id = 0; is >> cmd >> id;
          if (cancelled.count(id)) { cancelled.erase(id); g.unlock(); char bb[200]; snprintf(bb, sizeof bb, "{\"ev\":\"done\",\"id\":%ld,\"finish\":\"cancel\",\"prompt\":0,\"cached\":0,\"completion\":0,\"prefill_s\":0,\"decode_s\":0,\"cycles\":0}", id); emit(bb); continue; }
        }
        admit(fl, line);
      }
      if (active_count() == 0) { std::lock_guard<std::mutex> g(mu); if (quit && q.empty()) break; continue; }
      cycle();
    }
    reader.detach();
  }
};


// per-lane draft copies (shared weights, private KV / control / graphs / pinned rings)
template <class DF> std::vector<DF> lane_drafts(DF* DF0, int NL, int maxctx) {
  std::vector<DF> DFl(NL, *DF0);
  for (int l = 0; l < NL; l++) {
    DF& d = DFl[l]; d.ri = 0; d.ctxg.clear(); d.blkg = nullptr;
    for (auto& ly : d.L) { const size_t kv = (size_t)8 * maxctx * HD * sizeof(half); CK(cudaMalloc(&ly.Kc, kv)); CK(cudaMalloc(&ly.Vc, kv)); }
    CK(cudaMalloc(&d.dctl, sizeof(DCtl))); CK(cudaMemset(d.dctl, 0, sizeof(DCtl))); CK(cudaMalloc(&d.dout, 16 * 4));
    for (int i = 0; i < 64; i++) CK(cudaMallocHost(&d.ring[i], sizeof(DCtl)));
  }
  return DFl;
}
template <class Fam, class E, class DF> int run_lanes_serve(E& e, DF* DF0, const char* name, int NL, int maxctx, size_t budget) {
  std::vector<DF> DFl = lane_drafts(DF0, NL, maxctx);
  LaneRT<E, Fam> rt; rt.init(e, NL);
  LaneServe<Fam, E, DF> sv(e, DFl, rt, name, NL, maxctx, budget); sv.run(); return 0;
}
