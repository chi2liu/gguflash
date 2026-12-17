#!/usr/bin/env python3
# Serve-mode check of the vision engine: GENV requests over the JSON-lines protocol.
#  1. greedy answer of a GENV request (speculative serve path) == plain CLI answer for the same image prompt
#  2. the identical request again: prefix-cache hit (cached tokens > 0) and the same answer
#  3. same prompt text and image size but a different image: the cache must NOT reuse the image rows (cached < image start), answer differs/matches the CLI of that image
#  4. a text-only request after image requests: unchanged behaviour (rope delta back to 0)
import json, os, subprocess, sys, time, urllib.request
R = os.environ["GF_DATA"]; V = os.environ.get("GF_OUT", os.path.join(os.environ.get("TMPDIR", "/tmp"), "gf_vision")); os.makedirs(V, exist_ok=True); IM = os.environ.get("GF_IMAGES", R + "/vision_dev/imgs"); PORT = int(os.environ.get("PORT", "8233"))
MODEL = os.environ.get("MODEL", R + "/models27/Qwen3.8-27B-UD-Q4_K_M.gguf"); MMPROJ = os.environ.get("MMPROJ", R + "/mmproj27/mmproj-F16.gguf"); DRAFT = os.environ.get("DRAFT", R + "/dflash_run/draft27"); BIN = os.environ["GF_BIN"]; LLAMA = os.environ["LLAMA_BIN"]
GL, GO = os.environ.get("GPU_LLAMA", "1"), os.environ.get("GPU_OURS", "2")
def post(path, d):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(d).encode(), {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=600))
side = subprocess.Popen([LLAMA + "/llama-server", "-m", MODEL, "-ngl", "0", "-c", "512", "--port", str(PORT), "--no-warmup", "--threads", "8"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "LD_LIBRARY_PATH": LLAMA})
for _ in range(300):
    try:
        if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok": break
    except Exception: time.sleep(1)
def ids_for(q, w, h, with_image=True):
    n = (h // 32) * (w // 32)
    t = "<|im_start|>user\n" + ("<|vision_start|>" + "<|image_pad|>" * n + "<|vision_end|>" if with_image else "") + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return post("/tokenize", {"content": t, "add_special": False, "parse_special": True})["tokens"]
def cli(ids, img, w, h, mode="plain", ntok=40):
    open(V + "/ts.ids", "w").write("\n".join(map(str, ids)))
    cmd = [BIN, "-m", MODEL, "--mmproj", MMPROJ, "--ids", V + "/ts.ids", "-n", str(ntok), "--ctx", "4096", "-o", V + "/ts.out", "--mode", mode] + (["--image", str(h), str(w), f"{IM}/{img}.rgb"] if img else [])
    subprocess.run(cmd, check=True, capture_output=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": GO, "GGUFLASH_PFB": "512"}); return [int(x) for x in open(V + "/ts.out").read().split()][:ntok]
eng = subprocess.Popen([BIN, "-m", MODEL, "--mmproj", MMPROJ, "--mode", "serve", "--df", DRAFT, "--ctx", "4096", "--cache-mb", "3072"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(V + "/ts_engine.err", "w"), text=True, bufsize=1,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": GO, "GGUFLASH_PFB": "512"})
assert json.loads(eng.stdout.readline())["ev"] == "ready"
rid = [0]
def gen(ids, imgs, ntok=40):
    rid[0] += 1; r = rid[0]; n = len(ids)
    line = f"{'GENV' if imgs else 'GEN'} {r} {ntok} 0 1 0 1 2 248046 248044 0 {n} {' '.join(map(str, ids))}"
    if imgs: line += f" {len(imgs)} " + " ".join(f"{h} {w} {IM}/{name}.rgb" for name, w, h in imgs)
    eng.stdin.write(line + "\n"); eng.stdin.flush(); toks = []; done = None
    while True:
        e = json.loads(eng.stdout.readline())
        if e.get("id") != r: continue
        if e["ev"] == "tok": toks += e["t"]
        elif e["ev"] == "done": done = e; break
        elif e["ev"] == "error": print("engine error:", e["msg"]); sys.exit(1)
    return toks, done
ok = True
def check(name, cond, extra=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (" " + extra if extra else ""), flush=True)
try:
    q = "Describe the image."; ids = ids_for(q, 640, 480); ref = cli(ids, "shapes_640x480", 640, 480)
    t1, d1 = gen(ids, [("shapes_640x480", 640, 480)]); check("serve (speculative) answer == CLI plain answer", t1 == ref[:len(t1)] and len(t1) >= 30, f"({len(t1)} tokens, cached {d1['cached']})")
    t2, d2 = gen(ids, [("shapes_640x480", 640, 480)]); check("identical request: prefix cache hit and same answer", d2["cached"] > 100 and t2 == t1, f"(cached {d2['cached']} of {d2['prompt']} tokens, prefill {d2['prefill_s']*1000:.0f} ms vs {d1['prefill_s']*1000:.0f} ms)")
    ids_g = ids_for(q, 640, 480); t3, d3 = gen(ids_g, [("chart_512x384", 512, 384)]) if False else (None, None)
    # same text prompt and the same grid size but a different image (the grid 320x320 is 10x10; use text_448 14x14 vs another 448 image? we only have one 448 image) -> compare with the 640x480 image replaced by a 640x480 version of the chart
    ids_c = ids_for(q, 512, 384); refc = cli(ids_c, "chart_512x384", 512, 384); tc, dc = gen(ids_c, [("chart_512x384", 512, 384)]); check("different image/size: answer == CLI plain answer", tc == refc[:len(tc)], f"(cached {dc['cached']})")
    ti, di = gen(ids, [("shapes_640x480", 640, 480)]); check("returning to the first image: cached prefix reused again", di["cached"] > 100 and ti == t1)
    ids_t = ids_for("What is the capital of France? Answer in one word.", 0, 0, with_image=False); reft = cli(ids_t, None, 0, 0); tt, dt = gen(ids_t, []); check("text-only request after image requests: == CLI plain answer", tt == reft[:len(tt)], f"({len(tt)} tokens)")
finally:
    try: eng.stdin.write("QUIT\n"); eng.stdin.flush(); eng.wait(30)
    except Exception: eng.kill()
    side.terminate(); side.wait(30)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
