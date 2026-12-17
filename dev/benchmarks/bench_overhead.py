# Server overhead: stream 192 tokens for 6 benchmark prompts (token-id prompts via /v1/completions), compare the client-observed rate with the engine-side rate (usage.timings).
import json, os, sys, time, urllib.request, statistics as st
base = sys.argv[1]; D = os.path.expanduser("$GF_DATA/bench_data/ids"); N = 192
cli, eng = [], []
for name in ["gsm_000", "gsm_001", "he_000", "he_001", "mt_000", "mt_001"]:
    ids = [int(x) for x in open(f"{D}/{name}_ids.txt").read().split()]
    r = urllib.request.Request(base + "/v1/completions", json.dumps({"prompt": ids, "max_tokens": N, "temperature": 0, "stream": True, "stop": []}).encode(), {"Content-Type": "application/json"})
    first = last = None; n = 0; usage = None
    for line in urllib.request.urlopen(r):
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"): continue
        j = json.loads(line[5:]); now = time.time()
        if j["choices"] and j["choices"][0]["text"]:
            first = first or now; last = now; n += 1
        if j.get("usage"): usage = j["usage"]
    ct = usage["completion_tokens"]; t = usage["timings"]
    eng.append(ct / t["decode_s"]); cli.append((ct - 1) / (last - first) if last > first else float("nan"))
    print(f"{name}: completion {ct} tok, prefill {t['prefill_s']:.3f}s, engine {eng[-1]:.0f} tok/s, client-observed {cli[-1]:.0f} tok/s ({n} SSE chunks)")
print(f"mean engine {st.mean(eng):.1f} tok/s, mean client-observed {st.mean(cli):.1f} tok/s")
