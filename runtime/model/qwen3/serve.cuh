#pragma once
// ================================================================== serve mode (8B dense + DFlash draft): same JSON-lines protocol as the 27B engine (same as the qwen35 family, see model/qwen35/serve.cuh)
struct Snap8 { std::vector<int> toks; int L = 0; char* buf = nullptr; size_t bytes = 0; unsigned long long used = 0; };
struct Serve8 {
  Engine& e; DFlash& D; int maxctx; size_t budget; double wide_thr; int dfng;
  std::vector<Snap8*> snaps; unsigned long long tick = 0; size_t total = 0;
  SParams* d_sp = nullptr; bool sampled = false; std::map<std::pair<int, int>, cudaGraphExec_t> other_graphs;
  std::mutex mu; std::condition_variable cv; std::deque<std::string> q; std::set<long> cancelled; bool quit = false;
  Serve8(Engine& e_, DFlash& d_, int mc, size_t bud, double wt, int dn) : e(e_), D(d_), maxctx(mc), budget(bud), wide_thr(wt), dfng(dn) { CK(cudaMalloc(&d_sp, sizeof(SParams))); }
  size_t snap_bytes(int L) const { return (size_t)e.m.L * 2 * kv_snap_bytes(e.m.kvq8, e.m.NKV, HD, L) + (size_t)5 * 2 * 8 * L * HD * 2; }
  // copy positions [0, Lc) of the working sequence to / from a snapshot holding L positions per head (partial restore for dense attention: Lc <= L)
  void copy_state(char* buf, int L, int Lc, bool to_snap) {
    char* p = buf; const cudaMemcpyKind k = cudaMemcpyDeviceToDevice;
    auto kv = [&](char* model, int heads) {
      const size_t sp = (size_t)L * HD * 2, w = (size_t)Lc * HD * 2, mp = (size_t)maxctx * HD * 2;
      if (to_snap) CK(cudaMemcpy2DAsync(p, sp, model, mp, w, heads, k, e.st)); else CK(cudaMemcpy2DAsync(model, mp, p, sp, w, heads, k, e.st));
      p += sp * heads;
    };
    for (auto& Ly : e.m.layers) { kv_copy_layer(e.m.ka(), Ly.Kc, Ly.Ksc, e.m.kvq8, 0, e.m.NKV, HD, L, Lc, p, to_snap, e.st); kv_copy_layer(e.m.ka(), Ly.Vc, Ly.Vsc, e.m.kvq8, 0, e.m.NKV, HD, L, Lc, p, to_snap, e.st); }   // target KV (format + addressing)
    for (auto& dl : D.L) { kv((char*)dl.Kc, 8); kv((char*)dl.Vc, 8); }
  }
  void evict_for(size_t need) {
    while (!snaps.empty() && total + need > budget) {
      size_t vi = 0; for (size_t i = 1; i < snaps.size(); i++) if (snaps[i]->used < snaps[vi]->used) vi = i;
      Snap8* v = snaps[vi]; CK(cudaStreamSynchronize(e.st)); CK(cudaFree(v->buf)); total -= v->bytes; snaps.erase(snaps.begin() + vi); delete v;
    }
  }
  void save(const std::vector<int>& toks, int L) {
    for (auto* s : snaps) if (s->toks.size() >= (size_t)L && std::equal(toks.begin(), toks.begin() + L, s->toks.begin())) { s->used = ++tick; return; }   // already covered by a longer cached sequence
    const size_t need = snap_bytes(L); if (need > budget) return;
    evict_for(need);
    Snap8* s = new Snap8(); s->toks.assign(toks.begin(), toks.begin() + L); s->L = L; s->bytes = need; s->used = ++tick;
    if (cudaMalloc(&s->buf, need) != cudaSuccess) { cudaGetLastError(); delete s; return; }
    copy_state(s->buf, L, L, true); total += need; snaps.push_back(s);
  }
  Snap8* find_best(const std::vector<int>& P, int& lc) {          // longest common prefix with a cached sequence (any length: the model is dense, KV is per position); keep at least one token to prefill
    Snap8* best = nullptr; lc = 0;
    for (auto* s : snaps) {
      int l = 0; const int lim = std::min((int)P.size() - 1, s->L); while (l < lim && s->toks[l] == P[l]) l++;
      if (l > lc) { lc = l; best = s; }
    }
    if (lc < 16) { best = nullptr; lc = 0; }
    return best;
  }
  void set_sampling(bool on, float temp, float top_p, int top_k, unsigned long long seed) {
    if (on != sampled) { std::swap(e.graphs, other_graphs); sampled = on; e.b.sp = on ? d_sp : nullptr; }
    if (on) { SParams h; h.temp = temp; h.top_p = top_p; h.top_k = top_k; h.pad = 0; h.seed = seed; CK(cudaMemcpy(d_sp, &h, sizeof(h), cudaMemcpyHostToDevice)); }
  }
  static void emit(const char* s) { fputs(s, stdout); fputc('\n', stdout); fflush(stdout); }
  void emit_tokens(long id, const int* t, int n) { std::string s = "{\"ev\":\"tok\",\"id\":" + std::to_string(id) + ",\"t\":["; for (int i = 0; i < n; i++) { if (i) s += ','; s += std::to_string(t[i]); } s += "]}"; emit(s.c_str()); }
  bool is_cancelled(long id) { std::lock_guard<std::mutex> l(mu); return cancelled.count(id) > 0; }
  double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  void handle(const std::string& line) {
    std::istringstream is(line); std::string cmd; long id = 0; int max_new, top_k, nstop, ncp, n; float temp, top_p; unsigned long long seed;
    is >> cmd >> id >> max_new >> temp >> top_p >> top_k >> seed >> nstop; std::set<int> stops; for (int i = 0; i < nstop; i++) { int t; is >> t; stops.insert(t); }
    is >> ncp; std::vector<int> cps(ncp); for (auto& c : cps) is >> c; is >> n; std::vector<int> P(n); for (auto& t : P) is >> t;
    if (!is) { char b[160]; snprintf(b, sizeof b, "{\"ev\":\"error\",\"id\":%ld,\"msg\":\"malformed request\"}", id); emit(b); return; }
    if (n < 1 || n + 33 > maxctx) { char b[200]; snprintf(b, sizeof b, "{\"ev\":\"error\",\"id\":%ld,\"msg\":\"prompt of %d tokens does not fit the context of %d\"}", id, n, maxctx); emit(b); return; }
    max_new = std::min(max_new, maxctx - n - 32); if (max_new < 1) max_new = 1;
    set_sampling(temp > 0.f, temp, top_p, top_k, seed);
    const double t0 = now(); int lc = 0;
    Snap8* s = find_best(P, lc); int start = 0;
    e.kv_extra = max_new + 64; e.kv_begin(0, n + max_new + 64);           // paged KV: this request's pages (no-op for the contiguous cache)
    if (s) { s->used = ++tick; copy_state(s->buf, s->L, lc, false); start = lc; }
    auto cb = [&](int p0, int c) { D.ctx_update(e, p0, c); };
    (void)cps;                                                  // dense model: any shared prefix is reusable, no explicit checkpoints needed
    e.prefill_start = start; const int first = e.prefill(0, P, cb); e.prefill_start = 0; CK(cudaStreamSynchronize(e.st));
    const double t1 = now(); save(P, n);
    std::vector<int> seq = P; seq.push_back(first); int pos = n, anchor = first, emitted = 0, cycles = 0; std::string finish = "length";
    int *ho_t = nullptr, *ho_d = nullptr; CK(cudaMallocHost(&ho_t, MAXR * 4)); CK(cudaMallocHost(&ho_d, 16 * 4));
    double s7 = 0.5; long n_df = 0;
    auto push = [&](const int* toks, int cnt) -> bool {
      std::vector<int> out;
      for (int i = 0; i < cnt; i++) {
        if (stops.count(toks[i])) { finish = "stop"; break; }
        if (emitted + (int)out.size() >= max_new) { finish = "length"; break; }
        out.push_back(toks[i]);
      }
      emitted += (int)out.size(); if (!out.empty()) emit_tokens(id, out.data(), (int)out.size());
      return finish == "stop" || emitted >= max_new;
    };
    bool stopnow = push(&first, 1);
    while (!stopnow) {
      if (is_cancelled(id)) { finish = "cancel"; break; }
      int d[MAXR]; const int nd = dfng > 0 ? ngram_draft(seq, 15, dfng, d) : 0; int a = 0;
      if (nd > 0) {
        int toks[MAXR]; toks[0] = anchor; for (int i = 0; i < nd; i++) toks[1 + i] = d[i]; const int Rv = bucket(nd + 1);
        e.ctl_consecutive(0, pos, toks, 1 + nd); CK(cudaGraphLaunch(e.graph(Rv, 0), e.st));
        CK(cudaMemcpyAsync(ho_t, e.b.out, Rv * 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st));
        while (a < nd && d[a] == ho_t[a]) a++;
      } else {
        const bool wide = (s7 >= wide_thr) || (n_df % 12 == 0); const int Rv = wide ? 16 : 8, mdr = Rv - 1;
        e.ctl_consecutive(0, pos, &anchor, 1); D.run_block(e, pos, anchor);
        CK(cudaGraphLaunch(e.graph(Rv, 0), e.st));
        CK(cudaMemcpyAsync(ho_t, e.b.out, Rv * 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaMemcpyAsync(ho_d, D.dout, 15 * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        while (a < mdr && ho_d[a] == ho_t[a]) a++;
        s7 = 0.85 * s7 + 0.15 * (a >= 7 ? 1.0 : 0.0); n_df++;
      }
      int acc[MAXR]; for (int i = 0; i <= a; i++) { acc[i] = ho_t[i]; seq.push_back(ho_t[i]); } anchor = ho_t[a];
      D.ctx_update(e, pos, a + 1); pos += a + 1; cycles++;
      stopnow = push(acc, a + 1);
      if (!stopnow && pos + 40 > maxctx) { finish = "length"; break; }
    }
    CK(cudaStreamSynchronize(e.st)); const double t2 = now(); CK(cudaFreeHost(ho_t)); CK(cudaFreeHost(ho_d));
    if (pos > n) save(seq, pos);
    char b[400]; snprintf(b, sizeof b, "{\"ev\":\"done\",\"id\":%ld,\"finish\":\"%s\",\"prompt\":%d,\"cached\":%d,\"completion\":%d,\"prefill_s\":%.4f,\"decode_s\":%.4f,\"cycles\":%d,\"cache_entries\":%zu,\"cache_mb\":%zu}",
             id, finish.c_str(), n, start, emitted, t1 - t0, t2 - t1, cycles, snaps.size(), total >> 20); emit(b);
    { std::lock_guard<std::mutex> l(mu); cancelled.erase(id); }
  }
  void run() {
    char b[300]; snprintf(b, sizeof b, "{\"ev\":\"ready\",\"maxctx\":%d,\"model\":\"qwen3-8b\",\"cache_budget_mb\":%zu}", maxctx, budget >> 20); emit(b);
    std::thread reader([&] {
      std::string line;
      while (std::getline(std::cin, line)) {
        std::lock_guard<std::mutex> l(mu);
        if (line.rfind("CANCEL", 0) == 0) { long id = atol(line.c_str() + 6); cancelled.insert(id); } else if (line.rfind("QUIT", 0) == 0) quit = true; else if (!line.empty()) q.push_back(line);
        cv.notify_all();
      }
      std::lock_guard<std::mutex> l(mu); quit = true; cv.notify_all();
    });
    for (;;) {
      std::string line;
      { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return !q.empty() || quit; }); if (q.empty()) break; line = q.front(); q.pop_front(); }
      handle(line);
    }
    reader.detach();
  }
};

