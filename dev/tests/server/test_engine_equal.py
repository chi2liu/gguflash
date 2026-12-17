#!/usr/bin/env python3
"""Engine-level equality: the serve mode (any number of concurrent requests) must emit exactly the tokens of the plain CLI decoding of the same prompt.
  python3 test_engine_equal.py --serve ./gguflash --plain gguflash --model M.gguf --draft D --list bench_data/list_mt.txt --n 6 --tokens 256 --concurrent 4 [--temp 0.7 --top-p 0.95 --seed 5]
Run with GGUFLASH_NOBIGPF=1 for prompts >= 128 tokens (serve checkpoints one token before the prompt end, so the last prompt token takes the int8 decode path).
The reference is `--mode plain` on the same prompt ids (greedy or sampled with the same seed); serve requests are sent all at once (the engine queues what exceeds its lanes)."""
import argparse, json, os, subprocess, sys, threading, time

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", required=True); ap.add_argument("--plain", required=True); ap.add_argument("--model", required=True); ap.add_argument("--draft", required=True)
    ap.add_argument("--list", required=True); ap.add_argument("--n", type=int, default=6); ap.add_argument("--tokens", type=int, default=256); ap.add_argument("--concurrent", type=int, default=0, help="extra args passed as --lanes N when > 0")
    ap.add_argument("--temp", type=float, default=0.0); ap.add_argument("--top-p", type=float, default=1.0); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--stops", default="248046,248044"); ap.add_argument("--engine-args", default="", help="extra engine flags for both sides, e.g. \"--kv-paged --kv q8\"")
    a = ap.parse_args()
    files = [l.strip() for l in open(a.list) if l.strip()][:a.n]; prompts = [[int(x) for x in open(f).read().split()] for f in files]
    import tempfile; tmp = tempfile.mkdtemp(prefix="gf_eq_"); lst = os.path.join(tmp, "list.txt"); open(lst, "w").write("\n".join(files) + "\n"); ref = os.path.join(tmp, "ref")
    samp = ["--temp", str(a.temp), "--top-p", str(a.top_p), "--seed", str(a.seed)] if a.temp > 0 else []
    subprocess.run([a.plain, "-m", a.model, "--mode", "plain", "--list", lst, "-n", str(a.tokens), "--ctx", "4096", "-o", ref] + samp + a.engine_args.split(), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    refs = [[int(x) for x in open(f"{ref}.{i}").read().split()] for i in range(len(prompts))]
    stops = {int(x) for x in a.stops.split(",")}
    cmd = [a.serve, "-m", a.model, "--mode", "serve", "--df", a.draft, "--ctx", "4096", "--cache-mb", "2048"] + (["--lanes", str(a.concurrent)] if a.concurrent > 0 else []) + a.engine_args.split()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    got = {i: [] for i in range(len(prompts))}; done = {}
    def reader():
        for line in p.stdout:
            try: e = json.loads(line)
            except Exception: continue
            if e.get("ev") == "tok": got[e["id"]] += e["t"]
            elif e.get("ev") in ("done", "error"): done[e["id"]] = e
    th = threading.Thread(target=reader, daemon=True); th.start()
    t0 = time.time()
    if True:
        for i, pr in enumerate(prompts):
            top_k = 0
            line = f"GEN {i} {a.tokens} {a.temp} {a.top_p} {top_k} {a.seed} {len(stops)} {' '.join(map(str, sorted(stops)))} 0 {len(pr)} {' '.join(map(str, pr))}"
            p.stdin.write(line + "\n"); p.stdin.flush()
            if a.concurrent == 0:                                      # single-request engine: one at a time
                while i not in done: time.sleep(0.05)
    while len(done) < len(prompts) and time.time() - t0 < 900: time.sleep(0.2)
    wall = time.time() - t0; p.stdin.write("QUIT\n"); p.stdin.flush()
    ok = 0
    for i in range(len(prompts)):
        r = refs[i]; cut = next((j for j, t in enumerate(r) if t in stops), len(r)); r = r[:cut]
        same = got[i][:len(r)] == r and len(got[i]) == len(r)
        ok += same
        print(f"prompt {i}: {'IDENTICAL' if same else 'DIFFERENT'} ({len(got[i])} vs {len(r)} tokens)" + ("" if same else f" first diff at {next((j for j, (x, y) in enumerate(zip(got[i], r)) if x != y), min(len(got[i]), len(r)))}"))
    toks = sum(len(v) for v in got.values())
    print(f"EQUAL {ok}/{len(prompts)}  ({toks} tokens in {wall:.1f}s incl. load = informational)"); sys.exit(0 if ok == len(prompts) else 1)

if __name__ == "__main__": main()
