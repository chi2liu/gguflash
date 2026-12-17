# llama.cpp baseline on the same benchmark prompts: one cold llama-server (no ngram cache), greedy, 256 new tokens, each prompt 3x.
# Reports llama-server's own generation speed (timings.predicted_per_second) per run, and saves tokens for comparison with our outputs.
import json, urllib.request, os, sys, statistics as st
D = os.path.join(os.environ["GF_DATA"], "bench_data"); O = D + "/out"
def post(d):
    r = urllib.request.Request("http://localhost:8095/completion", json.dumps(d).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
for s in ["mt", "he", "gsm"]:
    files = [l.strip() for l in open(f"{D}/list_{s}.txt") if l.strip()]
    tps = []; same = tot = 0
    for rep in range(3):
        for i, fn in enumerate(files):
            ids = [int(x) for x in open(fn).read().split()]
            r = post({"prompt": ids, "n_predict": 256, "temperature": 0, "top_k": 1, "return_tokens": True, "cache_prompt": False, "seed": 1})
            tps.append(r["timings"]["predicted_per_second"])
            if rep == 0:
                ours = f"{O}/plain_{s}.{i}"
                if os.path.exists(ours):
                    a = open(ours).read().split(); b = [str(t) for t in r["tokens"]]; n = min(len(a), len(b))
                    tot += n; same += sum(x == y for x, y in zip(a[:n], b[:n]))
    print(f"llama.cpp {s}: runs {len(tps)} mean {st.mean(tps):.1f} +- {st.pstdev(tps):.1f} tok/s  (token agreement with our plain run, first rep: {same}/{tot})", flush=True)
