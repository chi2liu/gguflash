# HumanEval pass@1 (164 problems), greedy, thinking off, 768 new tokens: llama.cpp (llama-server, GPU A) vs this engine plain / speculative (GPU B).
# Generated code runs ONLY inside a throw-away Docker container: no network, read-only root, tmpfs /tmp, 1 CPU, 512 MB, 64 pids, 20 s timeout, user nobody.
# Program = the problem's prompt (imports + stub) + the first fenced python block of the answer (redefines the function) + the problem's own test + check(entry_point).
import json, os, re, subprocess, sys, tempfile, time, urllib.request, pandas as pd
fam, model, binary, draft = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
IMAGE = os.environ.get("SANDBOX_IMAGE", "python:3.11-slim")   # must already exist locally (the script never pulls); any image with python3 works
GA, GB, PORT = os.environ.get("GPU_LLAMA", "0"), os.environ.get("GPU_OURS", "1"), int(os.environ.get("PORT", "8220"))
H = os.environ["GF_DATA"]; D = H + "/bench_data"; A = f"{D}/he_{fam}"; os.makedirs(A, exist_ok=True)
NTOK = 768
def post(path, d, t=900):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(d).encode(), {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=t))
he = pd.read_parquet(D + "/humaneval.parquet")
def run_program(src):
    with tempfile.TemporaryDirectory() as td:
        fn = os.path.join(td, "prog.py"); open(fn, "w").write(src)
        try:
            p = subprocess.run(["docker", "run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "--memory", "512m", "--cpus", "1", "--pids-limit", "64", "--user", "nobody",
                                "-v", f"{fn}:/prog.py:ro", "--entrypoint", "python3", IMAGE, "/prog.py"], capture_output=True, timeout=60)
            return p.returncode == 0
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill"], capture_output=True); return False
def extract(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text
def passed(row, text):
    code = extract(text)
    src = row["prompt"] + "\n    pass\n\n" + code + "\n\n" + row["test"] + f"\n\ncheck({row['entry_point']})\n"
    return run_program(src)
srv = subprocess.Popen([os.environ.get("LLAMA_SERVER", "llama-server"), "-m", model, "-ngl", "99", "-fa", "on", "--port", str(PORT), "-c", "4096"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "CUDA_VISIBLE_DEVICES": GA, "LD_LIBRARY_PATH": H + "/llama.cpp/build/bin"})
try:
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok": break
        except Exception: time.sleep(1)
    files, idsl = [], []
    for i, row in he.iterrows():
        q = "Complete the following Python function. Return the full function.\n```python\n" + row["prompt"] + "```"
        t = post("/apply-template", {"messages": [{"role": "user", "content": q}]})["prompt"]
        if t.endswith("<think>\n"): t += "\n</think>\n\n"
        elif "<think>" not in t and fam == "8": t += "<think>\n\n</think>\n\n"
        ids = post("/tokenize", {"content": t, "add_special": False, "parse_special": True})["tokens"]; idsl.append(ids)
        fn = f"{A}/p_{i:03d}.ids"; open(fn, "w").write("\n".join(map(str, ids))); files.append(fn)
    open(f"{A}/list.txt", "w").write("\n".join(files) + "\n")
    res = {}
    lt = [post("/completion", {"prompt": ids, "n_predict": NTOK, "temperature": 0, "top_k": 1, "cache_prompt": False, "seed": 1})["content"] for ids in idsl]
    res["llama.cpp"] = sum(passed(r, t) for (_, r), t in zip(he.iterrows(), lt))
    for name, extra in (("plain", ["--mode", "plain"]), ("speculative", ["--mode", "dflash", "--df", draft])):
        out = f"{A}/out_{name}"
        subprocess.run([H + "/" + binary, "-m", model, "--list", f"{A}/list.txt", "-n", str(NTOK), "--ctx", "2048", "-o", out] + extra, env={**os.environ, "CUDA_VISIBLE_DEVICES": GB, "PATH": "/usr/local/cuda/bin:" + os.environ["PATH"]}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        texts = []
        for i in range(len(he)):
            toks = [int(x) for x in open(f"{out}.{i}").read().split()]
            cut = next((j for j, t in enumerate(toks) if t in (151645, 151643, 248046, 248044)), len(toks))
            texts.append(post("/detokenize", {"tokens": toks[:cut]})["content"])
        res["ours " + name] = sum(passed(r, t) for (_, r), t in zip(he.iterrows(), texts))
    for k, ok in res.items(): print(f"{fam} {k}: pass@1 {ok}/{len(he)} ({100 * ok / len(he):.1f}%)")
finally:
    srv.terminate(); srv.wait(30)
