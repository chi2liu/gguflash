#pragma once
// ================================================================== serve mode (hybrid GDN families: qwen35, qwen35moe): persistent engine process with a JSON-lines protocol, prefix cache and per-request sampling
// stdin:  GEN <id> <max_new> <temp> <top_p> <top_k> <seed> <nstop> <stop ids...> <ncp> <cache points...> <n> <prompt ids...>   |  CANCEL <id>  |  QUIT
//         GENV ... <prompt ids...> <nimg> (<h> <w> <rgb file>)*   (image input: --mmproj; the prompt holds one <|image_pad|> per image token)
// stdout: {"ev":"ready",...}  {"ev":"tok","id":..,"t":[..]}  {"ev":"done","id":..,"finish":..,...}  {"ev":"error","id":..,"msg":..}
struct SnapH { std::vector<int> toks; int L = 0; int delta = 0; char* buf = nullptr; size_t bytes = 0; unsigned long long used = 0; };
template <class E, class DF> struct ServeHybrid {   // E: the family engine, DF: its DFlash2 draft (DFlash2<Cfg>)
  E& e; DF& D; const char* model_name; int maxctx; size_t budget; std::vector<SnapH*> snaps; unsigned long long tick = 0; size_t total = 0;
  SParams* d_sp = nullptr; bool sampled = false; std::map<std::pair<int, int>, cudaGraphExec_t> other_graphs;
  std::mutex mu; std::condition_variable cv; std::deque<std::string> q; std::set<long> cancelled; bool quit = false;
  // image input, set by the family when it was started with --mmproj: begin(prompt, images, cache key out) -> error text; cp_ok(len): a cache point may end there; end()
  std::function<std::string(const std::vector<int>&, const std::vector<ImgReq>&, std::vector<int>&)> vision_begin; std::function<bool(int)> vision_cp_ok; std::function<void()> vision_end;
  ServeHybrid(E& e_, DF& d_, const char* name, int mc, size_t bud) : e(e_), D(d_), model_name(name), maxctx(mc), budget(bud) { CK(cudaMalloc(&d_sp, sizeof(SParams))); }
  size_t n_attn() const { return Q_L - e.m.ngdn; }
  size_t kv_bytes(int L) const { return n_attn() * 2 * kv_snap_bytes(e.m.kvq8, Q_NKV, Q_HD, L); }
  std::function<size_t(int)> extra_snap_bytes;
  std::function<void(char*&, int, bool)> extra_copy_state;
  std::function<int(int, int, int*)> custom_draft_step;
  size_t draft_bytes(int L) const { return D.L.size() * 2 * (size_t)DF::NKV * L * HD * 2; }
  size_t gdn_bytes() const { return (size_t)e.m.ngdn * ((size_t)G_HV * 128 * 128 * 4 + (size_t)G_CH * 3 * 4); }
  size_t snap_bytes(int L) const { return kv_bytes(L) + draft_bytes(L) + gdn_bytes() + (extra_snap_bytes ? extra_snap_bytes(L) : 0); }
  // copy the working sequence's state [0, L) to/from a snapshot buffer (same stream, so ordered with the compute)
  void copy_state(char* buf, int L, bool to_snap) {
    char* p = buf; const cudaMemcpyKind k = cudaMemcpyDeviceToDevice;
    auto kv = [&](char* model, size_t heads, size_t hd_elems) {          // heads x [maxctx][hd] in the model, heads x [L][hd] contiguous in the snapshot
      const size_t w = (size_t)L * hd_elems * 2, mp = (size_t)maxctx * hd_elems * 2;
      if (to_snap) CK(cudaMemcpy2DAsync(p, w, model, mp, w, heads, k, e.st)); else CK(cudaMemcpy2DAsync(model, mp, p, w, w, heads, k, e.st));
      p += w * heads;
    };
    for (auto& Ly : e.m.L) if (!Ly.lin) { kv_copy_layer(e.m.ka(), Ly.Kc, Ly.Ksc, e.m.kvq8, e.seq, Q_NKV, Q_HD, L, L, p, to_snap, e.st); kv_copy_layer(e.m.ka(), Ly.Vc, Ly.Vsc, e.m.kvq8, e.seq, Q_NKV, Q_HD, L, L, p, to_snap, e.st); }   // target KV (format + addressing)
    for (auto& Ly : e.m.L) if (Ly.lin) {
      const size_t sb = (size_t)G_HV * 128 * 128 * 4, cb = (size_t)G_CH * 3 * 4;
      if (to_snap) { CK(cudaMemcpyAsync(p, Ly.gp.S, sb, k, e.st)); p += sb; CK(cudaMemcpyAsync(p, Ly.gp.convh, cb, k, e.st)); p += cb; }
      else { CK(cudaMemcpyAsync(Ly.gp.S, p, sb, k, e.st)); p += sb; CK(cudaMemcpyAsync(Ly.gp.convh, p, cb, k, e.st)); p += cb; }
    }
    for (auto& dl : D.L) { kv((char*)dl.Kc, DF::NKV, HD); kv((char*)dl.Vc, DF::NKV, HD); }
    if (extra_copy_state) extra_copy_state(p, L, to_snap);
  }
  SnapH* find_exact(const std::vector<int>& t) { for (auto* s : snaps) if (s->toks == t) return s; return nullptr; }
  SnapH* find_best(const std::vector<int>& P) {       // longest cached sequence that is a strict prefix of the prompt
    SnapH* best = nullptr;
    for (auto* s : snaps) { const int L = s->L; if (L >= (int)P.size() || (best && L <= best->L)) continue; if (std::equal(s->toks.begin(), s->toks.end(), P.begin())) best = s; }
    return best;
  }
  void evict_for(size_t need) {
    while (!snaps.empty() && total + need > budget) {
      size_t vi = 0; for (size_t i = 1; i < snaps.size(); i++) if (snaps[i]->used < snaps[vi]->used) vi = i;
      SnapH* v = snaps[vi]; CK(cudaStreamSynchronize(e.st)); CK(cudaFree(v->buf)); total -= v->bytes; snaps.erase(snaps.begin() + vi); delete v;
    }
  }
  void save(const std::vector<int>& toks, int L, int delta = 0) {
    if (SnapH* s = find_exact(toks)) { s->used = ++tick; return; }
    const size_t need = snap_bytes(L); if (need > budget) return;
    evict_for(need);
    SnapH* s = new SnapH(); s->toks.assign(toks.begin(), toks.begin() + L); s->L = L; s->delta = delta; s->bytes = need; s->used = ++tick;
    if (cudaMalloc(&s->buf, need) != cudaSuccess) { cudaGetLastError(); delete s; return; }
    copy_state(s->buf, L, true); total += need; snaps.push_back(s);
  }
  void set_sampling(bool on, float temp, float top_p, int top_k, unsigned long long seed) {
    if (on != sampled) { std::swap(e.graphs, other_graphs); sampled = on; e.b.sp = on ? d_sp : nullptr; }
    if (on) { SParams h; h.temp = temp; h.top_p = top_p; h.top_k = top_k; h.pad = 0; h.seed = seed; CK(cudaMemcpy(d_sp, &h, sizeof(h), cudaMemcpyHostToDevice)); }
  }
  static void emit(const char* s) { fputs(s, stdout); fputc('\n', stdout); fflush(stdout); }
  void emit_tokens(long id, const int* t, int n) {
    std::string s = "{\"ev\":\"tok\",\"id\":" + std::to_string(id) + ",\"t\":["; for (int i = 0; i < n; i++) { if (i) s += ','; s += std::to_string(t[i]); } s += "]}"; emit(s.c_str());
  }
  bool is_cancelled(long id) { std::lock_guard<std::mutex> l(mu); return cancelled.count(id) > 0; }
  double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

  void handle(const std::string& line) {
    std::istringstream is(line); std::string cmd; long id = 0; int max_new, top_k, nstop, ncp, n; float temp, top_p; unsigned long long seed;
    is >> cmd >> id >> max_new >> temp >> top_p >> top_k >> seed >> nstop; std::set<int> stops; for (int i = 0; i < nstop; i++) { int t; is >> t; stops.insert(t); }
    is >> ncp; std::vector<int> cps(ncp); for (auto& c : cps) is >> c; is >> n; std::vector<int> P(n); for (auto& t : P) is >> t;
    std::vector<ImgReq> imgs; if (cmd == "GENV") { int nimg = 0; is >> nimg; for (int i = 0; i < nimg; i++) { ImgReq r; is >> r.h >> r.w >> r.path; imgs.push_back(r); } }
    if (!is) { char b[160]; snprintf(b, sizeof b, "{\"ev\":\"error\",\"id\":%ld,\"msg\":\"malformed request\"}", id); emit(b); return; }
    if (n < 1 || n + 17 > maxctx) { char b[200]; snprintf(b, sizeof b, "{\"ev\":\"error\",\"id\":%ld,\"msg\":\"prompt of %d tokens does not fit the context of %d\"}", id, n, maxctx); emit(b); return; }
    max_new = std::min(max_new, maxctx - n - 16); if (max_new < 1) max_new = 1;
    set_sampling(temp > 0.f, temp, top_p, top_k, seed);
    const double t0 = now();
    std::vector<int> Pk = P;                                     // cache key: image rows are keyed by the image content
    if (!imgs.empty()) {
      const std::string err = vision_begin ? vision_begin(P, imgs, Pk) : std::string("this engine was started without --mmproj");
      if (!err.empty()) { std::string m = "{\"ev\":\"error\",\"id\":" + std::to_string(id) + ",\"msg\":\"" + err + "\"}"; emit(m.c_str()); return; }
    }
    SnapH* s = find_best(Pk); int start = 0;
    e.kv_extra = max_new + 64; e.kv_begin(e.seq, n + max_new + 64);       // paged KV: this request's pages (no-op for the contiguous cache)
    if (s) { s->used = ++tick; copy_state(s->buf, s->L, false); start = s->L; } else e.reset_state();
    e.set_ra(s ? s->delta : 0, 0);
    auto cb = [&](int p0, int c) { D.ctx_update(e, p0, c); };
    if (n >= 2) cps.push_back(n - 1);                            // always checkpoint one token before the end: an identical or extended prompt then resumes with a 1-token prefill
    std::sort(cps.begin(), cps.end()); cps.erase(std::unique(cps.begin(), cps.end()), cps.end()); int cur = start;
    for (int cp : cps) if (cp > cur && cp < n && (imgs.empty() || vision_cp_ok(cp))) {                 // intermediate checkpoints (e.g. after the system message) so that other conversations can reuse them
      std::vector<int> sub(P.begin(), P.begin() + cp), subk(Pk.begin(), Pk.begin() + cp); e.prefill_start = cur; e.prefill(sub, cb); cur = cp; save(subk, cp, e.cur_delta);
    }
    e.prefill_start = cur; const int first = e.prefill(P, cb); e.prefill_start = 0; if (!imgs.empty()) vision_end(); CK(cudaStreamSynchronize(e.st));
    const double t1 = now();
    std::vector<int> seq = P; seq.push_back(first); std::vector<int> seqk = Pk; seqk.push_back(first); int pos = n, anchor = first, emitted = 0, cycles = 0; std::string finish = "length";
    int ho_t[MAXR], ho_d[16];
    auto push = [&](const int* toks, int cnt) -> bool {         // emit with stop handling; returns true when generation must end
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
      int d[MAXR]; const int nd = (D.blk >= 16) ? ngram_draft(seq, D.blk - 1, 24, d) : ngram_draft(seq, 7, 6, d); int a = 0; int acc[MAXR];
      if (nd > 0) {
        int toks[MAXR]; toks[0] = anchor; for (int i = 0; i < nd; i++) toks[1 + i] = d[i];
        int out[MAXR]; e.run_rows(pos, toks, 1 + nd, out, 8);
        while (a < nd && d[a] == out[a]) a++;
        for (int i = 0; i <= a; i++) acc[i] = out[i];
      } else {
        int B = D.blk;
        if (custom_draft_step) {
          B = custom_draft_step(pos, anchor, ho_d);
          CK(cudaGraphLaunch(e.graph(B, 8), e.st));
          CK(cudaMemcpyAsync(ho_t, e.b.out, B * 4, cudaMemcpyDeviceToHost, e.st));
        } else {
          e.ctl_consecutive(pos, &anchor, 1); D.run_block(e, pos, anchor);
          CK(cudaGraphLaunch(e.graph(B, 8), e.st));
          CK(cudaMemcpyAsync(ho_t, e.b.out, B * 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaMemcpyAsync(ho_d, D.dout, (B - 1) * 4, cudaMemcpyDeviceToHost, e.st));
        }
        CK(cudaStreamSynchronize(e.st));
        while (a < B - 1 && ho_d[a] == ho_t[a]) a++;
        for (int i = 0; i <= a; i++) acc[i] = ho_t[i];
      }
      for (int i = 0; i <= a; i++) { seq.push_back(acc[i]); seqk.push_back(acc[i]); } anchor = acc[a];
      e.fold(a + 1); D.ctx_update(e, pos, a + 1); pos += a + 1; cycles++;
      stopnow = push(acc, a + 1);
      if (!stopnow && pos + 24 > maxctx) { finish = "length"; break; }
    }
    CK(cudaStreamSynchronize(e.st)); const double t2 = now();
    if (pos > n) save(seqk, pos, e.cur_delta);                                     // the state now holds seq[0, pos): a later turn can resume from it
    char b[400]; snprintf(b, sizeof b, "{\"ev\":\"done\",\"id\":%ld,\"finish\":\"%s\",\"prompt\":%d,\"cached\":%d,\"completion\":%d,\"prefill_s\":%.4f,\"decode_s\":%.4f,\"cycles\":%d,\"cache_entries\":%zu,\"cache_mb\":%zu}",
             id, finish.c_str(), n, start, emitted, t1 - t0, t2 - t1, cycles, snaps.size(), total >> 20); emit(b);
    { std::lock_guard<std::mutex> l(mu); cancelled.erase(id); }
  }
  void run() {
    char b[300]; snprintf(b, sizeof b, "{\"ev\":\"ready\",\"maxctx\":%d,\"model\":\"%s\",\"cache_budget_mb\":%zu}", maxctx, model_name, budget >> 20); emit(b);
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
      std::string line;
      { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return !q.empty() || quit; }); if (q.empty()) break; line = q.front(); q.pop_front(); }
      handle(line);
    }
    reader.detach();
  }
};

