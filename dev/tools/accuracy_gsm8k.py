# Task-accuracy check: GSM8K (first NQ test questions, env NQ, default 80), greedy, thinking off, 640 new tokens.
# llama.cpp (llama-server, GPU A) vs this engine plain vs speculative (GPU B). Answer = last \boxed{...}; gold = '#### N'.
import json, os, re, subprocess, sys, time, urllib.request, pandas as pd
fam, model, binary, draft = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
GA, GB, PORT = os.environ.get("GPU_LLAMA", "0"), os.environ.get("GPU_OURS", "1"), int(os.environ.get("PORT", "8210"))
H = os.environ["GF_DATA"]; D = H + "/bench_data"; NQ = int(os.environ.get("NQ", "80")); A = f"{D}/acc_{fam}_{NQ}"; os.makedirs(A, exist_ok=True)
NTOK = 640
def post(path, d, t=900):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(d).encode(), {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=t))
gs = pd.read_parquet(D + "/gsm8k.parquet").head(NQ)
gold = [re.search(r"####\s*(-?[\d,\.]+)", a).group(1).replace(",", "") for a in gs["answer"]]
srv = subprocess.Popen([os.environ.get("LLAMA_SERVER", "llama-server"), "-m", model, "-ngl", "99", "-fa", "on", "--port", str(PORT), "-c", "4096"], stdout=subprocess.DEVNULL, stderr=open(f"{A}/llama_server.log", "w"), env={**os.environ, "CUDA_VISIBLE_DEVICES": GA, "LD_LIBRARY_PATH": H + "/llama.cpp/build/bin"})
try:
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok": break
        except Exception: time.sleep(1)
    files, idsl = [], []
    for i, q in enumerate(gs["question"]):
        t = post("/apply-template", {"messages": [{"role": "user", "content": q + "\nPlease reason step by step, and put your final answer within \\boxed{}."}]})["prompt"]
        if t.endswith("<think>\n"): t += "\n</think>\n\n"
        elif "<think>" not in t and fam == "8": t += "<think>\n\n</think>\n\n"
        ids = post("/tokenize", {"content": t, "add_special": False, "parse_special": True})["tokens"]; idsl.append(ids)
        fn = f"{A}/p_{i:03d}.ids"; open(fn, "w").write("\n".join(map(str, ids))); files.append(fn)
    open(f"{A}/list.txt", "w").write("\n".join(files) + "\n")
    def answer(text):
        m = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
        if not m: return None
        s = re.sub(r"[^\d\.\-]", "", m[-1].replace(",", "")); s = s.rstrip(".")
        try: return str(float(s)).rstrip("0").rstrip(".") if "." in s else str(int(s))
        except Exception: return None
    def norm(g):
        try: return str(float(g)).rstrip("0").rstrip(".") if "." in g else str(int(g))
        except Exception: return g
    def score(texts):
        ok = sum(1 for t, g in zip(texts, gold) if answer(t) == norm(g)); noans = sum(1 for t in texts if answer(t) is None); return ok, noans
    res = {}
    # llama.cpp
    lt = []
    for ids in idsl:
        lt.append(post("/completion", {"prompt": ids, "n_predict": NTOK, "temperature": 0, "top_k": 1, "cache_prompt": False, "seed": 1})["content"])
    res["llama.cpp"] = score(lt)
    # ours
    for name, extra in (("plain", ["--mode", "plain"]), ("speculative", ["--mode", "dflash", "--df", draft])):
        out = f"{A}/out_{name}"
        subprocess.run([H + "/" + binary, "-m", model, "--list", f"{A}/list.txt", "-n", str(NTOK), "--ctx", "2048", "-o", out] + extra, env={**os.environ, "CUDA_VISIBLE_DEVICES": GB, "PATH": "/usr/local/cuda/bin:" + os.environ["PATH"]}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        texts = []
        for i in range(NQ):
            toks = [int(x) for x in open(f"{out}.{i}").read().split()]
            cut = next((j for j, t in enumerate(toks) if t in (151645, 151643, 248046, 248044)), len(toks))
            texts.append(post("/detokenize", {"tokens": toks[:cut]})["content"])
        res["ours " + name] = score(texts)
    for k, (ok, na) in res.items(): print(f"{fam} {k}: {ok}/{NQ} correct ({100 * ok / NQ:.1f}%), no boxed answer: {na}")
finally:
    srv.terminate(); srv.wait(30)
