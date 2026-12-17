#!/usr/bin/env python3
# Teacher-forced comparison of image answers: llama.cpp (llama-server --mmproj, /completion with multimodal_data, n_probs) generates greedily; its tokens are
# then fed through OUR engine (gguflash --mode vcheck) which reports, for every position, its top-2 and the reference token's log-probability.
# Per pair: positions where our argmax differs from llama.cpp's choice, with both engines' gaps; first-token log-prob comparison; optional M-RoPE diagnostics
# (env GGUFLASH_VIS_ROPE_VARIANTS="0 1 2 3": 0 real layout, 1 h/w swapped, 2 no position compaction, 3 sequential temporal position).
import base64, json, os, re, subprocess, sys, time, urllib.request, math
R = os.environ["GF_DATA"]; V = os.environ.get("GF_OUT", os.path.join(os.environ.get("TMPDIR", "/tmp"), "gf_vision")); os.makedirs(V, exist_ok=True); IM = os.environ.get("GF_IMAGES", R + "/vision_dev/imgs")
MODEL = os.environ.get("MODEL", R + "/models27/Qwen3.8-27B-UD-Q4_K_M.gguf"); MMPROJ = os.environ.get("MMPROJ", R + "/mmproj27/mmproj-F16.gguf")
BIN = os.environ["GF_BIN"]; LLAMA = os.environ["LLAMA_BIN"]   # LLAMA_BIN: directory of a llama.cpp build with llama-server (--mmproj support)
GL, GO, PORT, NTOK = os.environ.get("GPU_LLAMA", "1"), os.environ.get("GPU_OURS", "2"), int(os.environ.get("PORT", "8232")), int(os.environ.get("NTOK", "48"))
VARIANTS = os.environ.get("GGUFLASH_VIS_ROPE_VARIANTS", "0").split()
PAIRS = [("text_448", 448, 448, "What does the text in the image say?"), ("text_448", 448, 448, "Describe the image."), ("text_448", 448, 448, "Read all the text you can see, exactly."),
         ("shapes_640x480", 640, 480, "What shapes are in the image and what colors are they?"), ("shapes_640x480", 640, 480, "How many shapes are there?"), ("shapes_640x480", 640, 480, "Describe the image."),
         ("chart_512x384", 512, 384, "Which bar is the tallest and what is the title of the chart?"), ("chart_512x384", 512, 384, "Describe the chart."),
         ("grid_320", 320, 320, "Describe the pattern of colors."), ("grid_320", 320, 320, "How many rows and columns of squares are there?")]
def post(path, d, t=600):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(d).encode(), {"Content-Type": "application/json"})
    try: return json.load(urllib.request.urlopen(r, timeout=t))
    except urllib.error.HTTPError as e: print("HTTP", e.code, e.read()[:400]); raise
srv = subprocess.Popen([LLAMA + "/llama-server", "-m", MODEL, "--mmproj", MMPROJ, "-ngl", "99", "-fa", "on", "--port", str(PORT), "-c", "4096", "--parallel", "1"], stdout=subprocess.DEVNULL, stderr=open(V + "/llama_teacher_server.log", "w"),
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": GL, "LD_LIBRARY_PATH": LLAMA})
try:
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok": break
        except Exception: time.sleep(1)
    props = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props", timeout=10)); MARK = props.get("media_marker") or "<__media__>"; print("media marker:", MARK, flush=True)
    refs = []
    for name, w, h, q in PAIRS:
        b64 = base64.b64encode(open(f"{IM}/{name}.png", "rb").read()).decode()
        body = {"prompt": {"prompt_string": "<|im_start|>user\n" + MARK + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "multimodal_data": [b64]},
                "n_predict": NTOK, "temperature": 0, "top_k": 1, "n_probs": 5, "return_tokens": True, "cache_prompt": False}
        r = post("/completion", body); toks = r.get("tokens"); probs = r.get("completion_probabilities")
        if toks is None or probs is None: print("unexpected llama.cpp response keys:", list(r.keys())); sys.exit(1)
        def lp(e): return e.get("logprob", e.get("prob"))
        print(f"pair {len(refs)}: {len(toks)} tokens, {len(probs)} prob entries", flush=True)
        refs.append({"toks": toks, "p": [{"top": [(t["id"], lp(t)) for t in (e.get("top_logprobs") or e.get("top_probs") or [])], "id": e["id"], "lp": lp(e)} for e in probs]})
        prompt = "<|im_start|>user\n<|vision_start|>" + "<|image_pad|>" * ((h // 32) * (w // 32)) + "<|vision_end|>" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = post("/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
        assert r.get("tokens_evaluated") in (None, len(ids)), (r.get("tokens_evaluated"), len(ids))
        open(f"{V}/vt_{len(refs)-1}.ids", "w").write("\n".join(map(str, ids))); open(f"{V}/vt_{len(refs)-1}.ref", "w").write("\n".join(map(str, toks)))
    for var in VARIANTS:
        tot_pos = tot_match = 0; dlp = []; rows = []
        for k, (name, w, h, q) in enumerate(PAIRS):
            p = subprocess.run([BIN, "-m", MODEL, "--mmproj", MMPROJ, "--image", str(h), str(w), f"{IM}/{name}.rgb", "--ids", f"{V}/vt_{k}.ids", "--check", f"{V}/vt_{k}.ref", "--mode", "vcheck", "--ctx", "4096"],
                               capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": GO, "GGUFLASH_PFB": "512", "GGUFLASH_VIS_ROPE_VARIANT": var})
            if p.returncode != 0: print("engine failed:", p.stderr[-600:]); sys.exit(1)
            vc = [l.split() for l in p.stdout.splitlines() if l.startswith("VC ")]; ref = refs[k]; mism = []
            for l in vc:
                j = int(l[1]); ours_top1, ours_lp1, ours_top2, ours_lp2, refid, ref_lp = int(l[3]), float(l[4]), int(l[6]), float(l[7]), int(l[9]), float(l[10]); st = l[11]
                if j >= len(ref["p"]): continue
                llama_p = ref["p"][j]; llama_top = llama_p["top"]; llama_gap = (llama_top[0][1] - llama_top[1][1]) if len(llama_top) > 1 else float("nan")
                dlp.append(abs(ref_lp - llama_p["lp"])); tot_pos += 1; tot_match += st == "MATCH"
                if st != "MATCH": mism.append((j, ours_top1, ours_top2, float(l[13]), float(l[15]), llama_gap, ours_lp1 - ref_lp))
            n = len(vc); m = sum(1 for l in vc if l[11] == "MATCH")
            rows.append((k, name, q[:34], m, n, mism, [float(l[4]) for l in vc[:1]], ref["p"][0]["top"][:3], [(int(l[3]), float(l[4]), int(l[6]), float(l[7])) for l in vc[:1]]))
        print(f"=== rope variant {var}: argmax agreement {tot_match}/{tot_pos} positions ({100.0 * tot_match / tot_pos:.1f}%), mean |ours - llama| log-prob of the reference token {sum(dlp) / len(dlp):.4f}")
        if var == "0" or len(VARIANTS) == 1:
            for k, name, q, m, n, mism, _, ltop, otop in rows:
                print(f"  [{k}] {name} {q!r}: agree {m}/{n}; first token: llama top3 {[(i, round(l, 3)) for i, l in ltop]} ours top2 {[(otop[0][0], round(otop[0][1], 3)), (otop[0][2], round(otop[0][3], 3))]}")
                for j, t1, t2, g12, gref, lgap, dgap in mism: print(f"      pos {j}: ours argmax {t1} vs llama choice; our logit gap (argmax - llama token) {gref:.3f}, our top1-top2 gap {g12:.3f}, llama's own top1-top2 logprob gap {lgap:.3f}")
finally:
    srv.terminate(); srv.wait(30)
