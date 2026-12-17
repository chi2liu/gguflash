#!/usr/bin/env python3
# End-to-end image+prompt check against llama.cpp (llama-server --mmproj) for the vision engine gguflash.
# For every (image, question): llama.cpp answers greedily through /v1/chat/completions; our engine answers the same prompt (tokenized by the same server's
# vocabulary, <|image_pad|> expanded to one per image token) in plain and in speculative mode. Reports prompt-token counts, text equality, common token prefix,
# and plain==speculative.   env: GPU_LLAMA, GPU_OURS, SPECIAL GF_DATA=...
import base64, json, os, subprocess, sys, time, urllib.request
R = os.environ["GF_DATA"]; V = os.environ.get("GF_OUT", os.path.join(os.environ.get("TMPDIR", "/tmp"), "gf_vision")); os.makedirs(V, exist_ok=True); IM = os.environ.get("GF_IMAGES", R + "/vision_dev/imgs")
MODEL = os.environ.get("MODEL", R + "/models27/Qwen3.8-27B-UD-Q4_K_M.gguf"); MMPROJ = os.environ.get("MMPROJ", R + "/mmproj27/mmproj-F16.gguf"); DRAFT = os.environ.get("DRAFT", R + "/dflash_run/draft27")
BIN = os.environ["GF_BIN"]; LLAMA = os.environ["LLAMA_BIN"]   # LLAMA_BIN: directory of a llama.cpp build with llama-server (--mmproj support)
GL, GO, PORT, NTOK = os.environ.get("GPU_LLAMA", "1"), os.environ.get("GPU_OURS", "2"), int(os.environ.get("PORT", "8231")), int(os.environ.get("NTOK", "64"))
PAIRS = [("text_448", "448 448", "What does the text in the image say?"), ("text_448", "448 448", "Describe the image."), ("text_448", "448 448", "Read all the text you can see, exactly."),
         ("shapes_640x480", "640 480", "What shapes are in the image and what colors are they?"), ("shapes_640x480", "640 480", "How many shapes are there?"), ("shapes_640x480", "640 480", "Describe the image."),
         ("chart_512x384", "512 384", "Which bar is the tallest and what is the title of the chart?"), ("chart_512x384", "512 384", "Describe the chart."),
         ("grid_320", "320 320", "Describe the pattern of colors."), ("grid_320", "320 320", "How many rows and columns of squares are there?")]
def post(path, d, t=600):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(d).encode(), {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=t))
srv = subprocess.Popen([LLAMA + "/llama-server", "-m", MODEL, "--mmproj", MMPROJ, "-ngl", "99", "-fa", "on", "--port", str(PORT), "-c", "4096", "--parallel", "1"], stdout=subprocess.DEVNULL, stderr=open(V + "/llama_vqa_server.log", "w"),
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": GL, "LD_LIBRARY_PATH": LLAMA})
try:
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok": break
        except Exception: time.sleep(1)
    tot = ok_text = ok_spec = 0; res = []
    for name, hw, q in PAIRS:
        w, h = map(int, hw.split()); n = (h // 32) * (w // 32)   # PAIRS store "width height"
        b64 = base64.b64encode(open(f"{IM}/{name}.png", "rb").read()).decode()
        ref = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}, {"type": "text", "text": q}]}],
                                            "temperature": 0, "top_k": 1, "max_tokens": NTOK, "chat_template_kwargs": {"enable_thinking": False}})
        ref_text = ref["choices"][0]["message"]["content"]; ref_ptoks = ref["usage"]["prompt_tokens"]
        prompt = "<|im_start|>user\n<|vision_start|>" + "<|image_pad|>" * n + "<|vision_end|>" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = post("/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
        open(f"{V}/vqa_prompt.ids", "w").write("\n".join(map(str, ids)))
        outs = {}
        for mode, extra in (("plain", []), ("spec", ["--mode", "dflash", "--df", DRAFT])):
            cmd = [BIN, "-m", MODEL, "--mmproj", MMPROJ, "--image", str(h), str(w), f"{IM}/{name}.rgb", "--ids", f"{V}/vqa_prompt.ids", "-n", str(NTOK), "--ctx", "4096", "-o", f"{V}/vqa_{mode}.out"] + (["--mode", "plain"] if mode == "plain" else extra)
            p = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": GO, "GGUFLASH_PFB": "512"})
            if p.returncode != 0: print("engine failed:", p.stderr[-800:]); sys.exit(1)
            toks = [int(x) for x in open(f"{V}/vqa_{mode}.out").read().split()]
            cut = next((i for i, t in enumerate(toks) if t in (248046, 248044)), len(toks)); outs[mode] = toks[:cut]
        our_text = post("/detokenize", {"tokens": outs["plain"]})["content"]
        ref_ids = post("/tokenize", {"content": ref_text, "add_special": False, "parse_special": True})["tokens"]
        common = 0
        for a, b in zip(outs["plain"], ref_ids):
            if a != b: break
            common += 1
        same = our_text.strip() == ref_text.strip(); spec = outs["plain"] == outs["spec"][:len(outs["plain"])] or outs["plain"][:len(outs["spec"])] == outs["spec"]
        tot += 1; ok_text += same; ok_spec += spec
        print(f"[{name}] {q[:44]!r}: prompt tokens ours {len(ids)} llama {ref_ptoks} | text equal {same} | common prefix {common}/{len(ref_ids)} tokens | spec==plain {spec}", flush=True)
        print(f"    llama: {ref_text[:110]!r}\n    ours : {our_text[:110]!r}", flush=True)
    print(f"SUMMARY: {ok_text}/{tot} answers identical to llama.cpp, speculative == plain in {ok_spec}/{tot}")
finally:
    srv.terminate(); srv.wait(30)
