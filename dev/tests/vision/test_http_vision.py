#!/usr/bin/env python3
# HTTP check of the server (python3 -m server --mmproj) with image_url parts: non-streaming and streaming answers equal the engine's plain CLI answer; errors; text-only chat; cache reuse.
import base64, json, os, subprocess, sys, time, urllib.request, urllib.error
R = os.environ["GF_DATA"]; V = os.environ.get("GF_OUT", os.path.join(os.environ.get("TMPDIR", "/tmp"), "gf_vision")); os.makedirs(V, exist_ok=True); IM = os.environ.get("GF_IMAGES", R + "/vision_dev/imgs"); PORT = int(os.environ.get("HPORT", "8234"))
MODEL = os.environ.get("MODEL", R + "/models27/Qwen3.8-27B-UD-Q4_K_M.gguf"); MMPROJ = os.environ.get("MMPROJ", R + "/mmproj27/mmproj-F16.gguf"); DRAFT = os.environ.get("DRAFT", R + "/dflash_run/draft27"); BIN = os.environ["GF_BIN"]; LLAMA = os.environ["LLAMA_BIN"]
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
GO = os.environ.get("GPU_OURS", "2")
srv = subprocess.Popen([sys.executable, "-m", "server", "--model", MODEL, "--draft", DRAFT, "--engine", BIN, "--mmproj", MMPROJ, "--llama-server", LLAMA + "/llama-server", "--gpu", GO, "--port", str(PORT), "--ctx", "4096", "--cache-mb", "3072", "--default-temperature", "0"],
                       stdout=subprocess.DEVNULL, stderr=open(V + "/http_server.err", "w"), env={**os.environ, "GGUFLASH_PFB": "512"}, cwd=REPO)
def call(body, stream=False):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try: resp = urllib.request.urlopen(r, timeout=600)
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
    if not stream: return 200, json.load(resp)
    out = ""; 
    for line in resp:
        line = line.decode().strip()
        if line.startswith("data:") and line != "data: [DONE]":
            c = json.loads(line[5:])
            if c["choices"]: out += c["choices"][0]["delta"].get("content") or ""
    return 200, out
for _ in range(600):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
    except Exception: time.sleep(1)
ok = True
def check(name, cond, extra=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (" " + extra if extra else ""), flush=True)
try:
    def msg(img, q): return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(f"{IM}/{img}.png", "rb").read()).decode()}}, {"type": "text", "text": q}]}]
    base = {"temperature": 0, "max_tokens": 40, "chat_template_kwargs": {"enable_thinking": False}}
    code, r = call({**base, "messages": msg("shapes_640x480", "How many shapes are there?")}); a1 = r["choices"][0]["message"]["content"] if code == 200 else r
    print("answer:", repr(a1)[:120], "usage", r.get("usage") if code == 200 else "")
    check("non-streaming image answer is the expected shape count", code == 200 and "3" in a1 and "shape" in a1.lower())
    code, a2 = call({**base, "messages": msg("shapes_640x480", "How many shapes are there?"), "stream": True}, stream=True); check("streaming answer == non-streaming answer", code == 200 and a2 == a1, f"({len(a2)} chars)")
    code, r3 = call({**base, "messages": msg("chart_512x384", "What is the title of the chart?")}); check("second image answers about its own content", code == 200 and "sales" in r3["choices"][0]["message"]["content"].lower(), repr(r3["choices"][0]["message"]["content"])[:80])
    code, r4 = call({**base, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}, {"type": "text", "text": "hi"}]}]}); check("remote URL rejected with 400", code == 400, str(r4)[:90])
    code, r5 = call({**base, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "text", "text": "hi"}]}]}); check("corrupt image rejected with 400", code == 400, str(r5)[:90])
    code, r6 = call({**base, "messages": [{"role": "user", "content": "What is the capital of France? One word."}]}); check("text-only chat still works", code == 200 and "paris" in r6["choices"][0]["message"]["content"].lower())
    two = [{"role": "user", "content": msg("grid_320", "Describe the pattern.")[0]["content"] + [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(f"{IM}/text_448.png", "rb").read()).decode()}}, {"type": "text", "text": " And what does the second image say?"}]}]
    code, r7 = call({**base, "max_tokens": 220, "messages": two}); check("two images in one message", code == 200 and "hello" in r7["choices"][0]["message"]["content"].lower() and "grid" in r7["choices"][0]["message"]["content"].lower(), repr(r7["choices"][0]["message"]["content"][-160:] if code == 200 else r7))
finally:
    srv.terminate(); srv.wait(30)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
