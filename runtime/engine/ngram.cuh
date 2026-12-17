#pragma once
// ------------------------------------------------------------------ prompt-lookup drafter
// prompt-lookup: among earlier occurrences of the current suffix, take the one with the longest actual match
// (ties: most recent) and propose what followed it
static int ngram_draft(const std::vector<int>& h, int maxn, int minmatch, int* d) {
  const int n = (int)h.size();
  int bestL = 0, bestI = -1;
  for (int i = n - 2; i >= 0; i--) {              // i = index of the token matching h[n-1]
    if (h[i] != h[n - 1]) continue;
    int L = 1;
    while (L < 48 && i - L >= 0 && h[i - L] == h[n - 1 - L]) L++;
    if (L > bestL) { bestL = L; bestI = i; }
  }
  if (bestL < minmatch) return 0;
  int k = 0;
  while (k < maxn && bestI + 1 + k < n) { d[k] = h[bestI + 1 + k]; k++; }
  return k;
}
static std::vector<int> read_ids(const char* path) {
  std::vector<int> v; FILE* f = fopen(path, "r"); if (!f) { perror("ids"); exit(1); }
  int x; while (fscanf(f, "%d", &x) == 1) v.push_back(x); fclose(f); return v;
}

