# llama.cpp baseline (one llama-server per call, started by the caller): decode speed per request (server's predicted_per_second) over a prompt-list prefix, 3 reps per prompt.
# usage: llama_bench_generic.py PORT LISTPREFIX REPS   (lists: $GF_DATA/bench_data/{LISTPREFIX}_{mt,he,gsm}.txt)
import json, os, sys, statistics as st, urllib.request
port, prefix, reps = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); D = os.path.join(os.environ["GF_DATA"], "bench_data")
def post(d):
    r = urllib.request.Request(f"http://localhost:{port}/completion", json.dumps(d).encode(), {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=900))
for s in ["mt", "he", "gsm"]:
    files = [l.strip() for l in open(f"{D}/{prefix}_{s}.txt") if l.strip()]; v = []
    for rep in range(reps):
        for fn in files:
            ids = [int(x) for x in open(fn).read().split()]
            v.append(post({"prompt": ids, "n_predict": 256, "temperature": 0, "top_k": 1, "cache_prompt": False, "seed": 1})["timings"]["predicted_per_second"])
    print(f"llama.cpp {s}: runs {len(v)} mean {st.mean(v):.1f} +- {st.pstdev(v):.1f} tok/s", flush=True)
