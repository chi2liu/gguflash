# Raw protocol test of the serve-mode engine: two identical prompts (second must hit the prefix cache), then a sampled request, a cancel and an over-long prompt.
import subprocess, sys, json, time, os
ids = [int(x) for x in open(os.path.expanduser("$GF_DATA/bench_data/ids/he_003_ids.txt")).read().split()]
p = subprocess.Popen([os.path.expanduser("$GF_DATA/gguflash27_serve"), "-m", os.path.expanduser("$GF_DATA/models27/Qwen3.8-27B-UD-Q4_K_M.gguf"), "--mode", "serve", "--df", os.path.expanduser("$GF_DATA/dflash_run/draft27"), "--ctx", "auto", "--max-ctx", "16384", "--cache-mb", "4096"],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, stderr=open("/tmp/serve27.err", "w"))
def ev():
    return json.loads(p.stdout.readline())
def send(line): p.stdin.write(line + "\n"); p.stdin.flush()
def gen(id, ids, n, temp=0.0, seed=1, stops=(248046, 248044), cps=()):
    send(f"GEN {id} {n} {temp} 0.95 0 {seed} {len(stops)} {' '.join(map(str, stops))} {len(cps)} {' '.join(map(str, cps))} {len(ids)} {' '.join(map(str, ids))}")
    toks = []; t0 = time.time(); first = None
    while True:
        e = ev()
        if e["ev"] == "tok":
            if first is None: first = time.time() - t0
            toks += e["t"]
        elif e["ev"] in ("done", "error"): return toks, e, first, time.time() - t0
print(ev())
a, da, f1, t1 = gen(1, ids, 128); print("first :", da, f"ttft {f1:.3f}s total {t1:.3f}s")
b, db, f2, t2 = gen(2, ids, 128); print("second:", db, f"ttft {f2:.3f}s total {t2:.3f}s", "SAME" if a == b else "DIFF")
c, dc, _, _ = gen(3, ids, 128, temp=0.7, seed=5); d, dd, _, _ = gen(4, ids, 128, temp=0.7, seed=5); print("sampled determinism:", c == d, dd["cached"])
e_, de, _, _ = gen(5, ids, 128, temp=0.0); print("greedy again equals first:", e_ == a)
g, dg, _, _ = gen(6, ids, 10 ** 6); print("long max clamps:", dg["finish"], dg["completion"])
x, dx, _, _ = gen(7, list(range(1000, 1000 + 20000)), 8); print("overlong:", dx)
send("QUIT"); p.wait(timeout=30)
