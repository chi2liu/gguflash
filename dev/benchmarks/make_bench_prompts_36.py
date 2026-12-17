# Re-tokenize the first 80 prompts of each benchmark list with the Qwen3.6-35B-A3B server (port 8097) and compare with the 27B-template ids
import json, urllib.request, os, pandas as pd
D = os.path.join(os.environ["GF_DATA"], "bench_data"); O = D + "/ids36"; os.makedirs(O, exist_ok=True)
def post(path, d):
    r = urllib.request.Request("http://localhost:8097" + path, json.dumps(d).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
sets = {}
sets["mt"] = [json.loads(l)["prompt"][0] for l in open(D + "/question.jsonl")][:80]
sets["he"] = ["Complete the following Python function. Return the full function.\n```python\n" + p + "```" for p in pd.read_parquet(D + "/humaneval.parquet")["prompt"].tolist()[:80]]
sets["gsm"] = [q + "\nPlease reason step by step, and put your final answer within \\boxed{}." for q in pd.read_parquet(D + "/gsm8k.parquet")["question"].tolist()[:80]]
for name, texts in sets.items():
    lst = []; same = 0
    for i, t in enumerate(texts):
        p = post("/apply-template", {"messages": [{"role": "user", "content": t}]})["prompt"]
        ids = post("/tokenize", {"content": p, "add_special": False, "parse_special": True})["tokens"]
        fn = f"{O}/{name}_{i:03d}_ids.txt"; open(fn, "w").write("\n".join(map(str, ids))); lst.append(fn)
        old = open(f"{D}/ids/{name}_{i:03d}_ids.txt").read().split()
        same += (old == [str(x) for x in ids])
    open(f"{D}/list36_{name}.txt", "w").write("\n".join(lst) + "\n")
    print(name, len(lst), "prompts;", same, "identical to the 27B-template ids")
