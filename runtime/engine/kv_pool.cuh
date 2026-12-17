#pragma once
// Paged KV cache (--kv-paged): a pool of pages of KV_PAGE positions shared by all sequence slots, and the host side of the page tables.
// Page 0 is the null / scratch page: entries of unallocated pages point to it and padded rows write to it; no valid key is ever read from it.
// A slot's pages are reserved when its sequence starts (prompt + the tokens it may generate + verification headroom) and released when the
// next sequence of that slot starts. Outputs are byte-identical to the contiguous layout (same values, other addresses).
struct PagePool {
  int npages = 0, maxp = 0, nslots = 0, peak = 0; int* d_pt = nullptr; int* stage = nullptr; int si = 0;
  std::vector<int> freel; std::vector<std::vector<int>> slot;
  void init(int np, int ns, int mp) {
    npages = np; nslots = ns; maxp = mp; freel.clear(); for (int p = np - 1; p >= 1; p--) freel.push_back(p);
    slot.assign(ns, {}); CK(cudaMalloc(&d_pt, (size_t)ns * mp * 4)); CK(cudaMemset(d_pt, 0, (size_t)ns * mp * 4)); CK(cudaMallocHost(&stage, 8192 * 4));
  }
  int used() const { return npages - 1 - (int)freel.size(); }
  void set_entry(cudaStream_t st, int s, int idx, int p) { int* h = stage + (si++ & 8191); *h = p; CK(cudaMemcpyAsync(d_pt + (size_t)s * maxp + idx, h, 4, cudaMemcpyHostToDevice, st)); }
  // slot s covers positions [0, ntok); exits with a message when the pool is exhausted
  void ensure(cudaStream_t st, int s, int ntok) {
    const int need = std::min((ntok + KV_PAGE - 1) / KV_PAGE, maxp);
    while ((int)slot[s].size() < need) {
      if (freel.empty()) { fprintf(stderr, "KV pool exhausted: slot %d needs %d pages, %d of %d in use (raise --kv-pool-mb)\n", s, need, used(), npages - 1); exit(2); }
      const int p = freel.back(); freel.pop_back(); set_entry(st, s, (int)slot[s].size(), p); slot[s].push_back(p);
    }
    peak = std::max(peak, used());
  }
  void release(cudaStream_t st, int s) { for (int p : slot[s]) freel.push_back(p); slot[s].clear(); CK(cudaMemsetAsync(d_pt + (size_t)s * maxp, 0, (size_t)maxp * 4, st)); }
};
// pages needed by default: as many as the contiguous layout would hold (no saving, no refusal); --kv-pool-mb sets the pool explicitly
static int kv_pool_pages(size_t pool_mb, size_t page_bytes, int nslots, int maxp) {
  if (pool_mb) return std::max(2, (int)((pool_mb << 20) / page_bytes));
  return nslots * maxp + 1;
}
// copy positions [0, Lc) of slot seq of one layer's K or V plane (nkv heads, rows of rb bytes) to / from a snapshot holding L positions per head ([nkv][L] rows)
static void kv_copy_plane(const KvAddr& a, void* base, size_t rb, int seq, int nkv, int L, int Lc, char* snap, bool to_snap, cudaStream_t st) {
  const cudaMemcpyKind k = cudaMemcpyDeviceToDevice; const size_t sp = (size_t)L * rb;
  if (!a.pt) {
    char* model = (char*)base + kv_row(a, seq, nkv, 0, 0, 1) * rb; const size_t mp = (size_t)a.maxctx * rb, w = (size_t)Lc * rb;
    if (to_snap) CK(cudaMemcpy2DAsync(snap, sp, model, mp, w, nkv, k, st)); else CK(cudaMemcpy2DAsync(model, mp, snap, sp, w, nkv, k, st));
    return;
  }
  std::vector<int> pt((size_t)a.maxp); CK(cudaMemcpyAsync(pt.data(), a.pt + (size_t)seq * a.maxp, (size_t)a.maxp * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
  for (int p0 = 0, pi = 0; p0 < Lc; p0 += KV_PAGE, pi++) {           // one page = [nkv][KV_PAGE] rows
    char* page = (char*)base + (size_t)pt[pi] * nkv * KV_PAGE * rb; const size_t w = (size_t)std::min(KV_PAGE, Lc - p0) * rb, pp = (size_t)KV_PAGE * rb;
    if (to_snap) CK(cudaMemcpy2DAsync(snap + (size_t)p0 * rb, sp, page, pp, w, nkv, k, st)); else CK(cudaMemcpy2DAsync(page, pp, snap + (size_t)p0 * rb, sp, w, nkv, k, st));
  }
}
// one layer's K (or V) of a slot, in its format: fp16 rows, or int8 rows + the fp32 scale plane (--kv q8); advances the snapshot cursor p
static size_t kv_snap_bytes(bool q8, int nkv, int hd, int L) { return (size_t)nkv * L * (q8 ? (size_t)hd + 4 : (size_t)hd * 2); }
static void kv_copy_layer(const KvAddr& a, void* codes, float* scales, bool q8, int seq, int nkv, int hd, int L, int Lc, char*& p, bool to_snap, cudaStream_t st) {
  if (!q8) { kv_copy_plane(a, codes, (size_t)hd * 2, seq, nkv, L, Lc, p, to_snap, st); p += (size_t)nkv * L * hd * 2; return; }
  kv_copy_plane(a, codes, (size_t)hd, seq, nkv, L, Lc, p, to_snap, st); p += (size_t)nkv * L * hd;
  kv_copy_plane(a, scales, 4, seq, nkv, L, Lc, p, to_snap, st); p += (size_t)nkv * L * 4;
}
