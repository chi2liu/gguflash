# Builds tokenized chat prompts (Qwen3-8B chat template, thinking off, via a local llama-server) from MT-Bench / HumanEval / GSM8K prompt text.
import json, urllib.request, os, pandas as pd
D = os.path.join(os.environ["GF_DATA"], "bench_data"); O = D + "/ids8"; os.makedirs(O, exist_ok=True)
def post(path, d):
    r = urllib.request.Request("http://localhost:8096" + path, json.dumps(d).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
sets = {}
sets["mt"] = [json.loads(l)["prompt"][0] for l in open(D + "/question.jsonl")][:80]
he = pd.read_parquet(D + "/humaneval.parquet")
sets["he"] = ["Complete the following Python function. Return the full function.\n```python\n" + p + "```" for p in he["prompt"].tolist()[:80]]
gs = pd.read_parquet(D + "/gsm8k.parquet")
sets["gsm"] = [q + "\nPlease reason step by step, and put your final answer within \\boxed{}." for q in gs["question"].tolist()[:80]]
for name, texts in sets.items():
    lst = []
    for i, t in enumerate(texts):
        p = post("/apply-template", {"messages": [{"role": "user", "content": t}]})["prompt"]
        if "<think>" not in p: p += "<think>\n\n</think>\n\n"          # Qwen3 thinking off, as in the earlier 8B chat prompts
        ids = post("/tokenize", {"content": p, "add_special": False, "parse_special": True})["tokens"]
        fn = f"{O}/{name}_{i:03d}_ids.txt"; open(fn, "w").write("\n".join(map(str, ids))); lst.append(fn)
    open(f"{D}/list8_{name}.txt", "w").write("\n".join(lst) + "\n")
    print(name, len(lst), "prompts")
