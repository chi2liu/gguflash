# prompts (token ids) + greedy llama.cpp reference continuations for the Qwen3.6-35B-A3B tests (server on port 8097)
import json, urllib.request
def post(path, d, t=900):
    r = urllib.request.Request("http://localhost:8097" + path, json.dumps(d).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=t))
raw = {"code": "Write a Python class `LRUCache` with get and put methods in O(1) using an OrderedDict, include type hints and docstrings, then write a pytest test file for it.",
       "prose": "Explain how speculative decoding speeds up large language model inference, and discuss the tradeoffs involved in choosing the draft model size and the number of drafted tokens."}
chat = {"chat": "Give me a 3-day itinerary for a first trip to Kyoto, with a short reason for each stop.",
        "math": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?\nPlease reason step by step."}
items = [("r_" + k, v, False) for k, v in raw.items()] + [("c_" + k, v, True) for k, v in chat.items()]
for name, text, use_chat in items:
    p = post("/apply-template", {"messages": [{"role": "user", "content": text}]})["prompt"] if use_chat else text
    ids = post("/tokenize", {"content": p, "add_special": False, "parse_special": True})["tokens"]
    open("q36_%s_ids.txt" % name, "w").write("\n".join(map(str, ids)))
    r = post("/completion", {"prompt": ids, "n_predict": 192, "temperature": 0, "top_k": 1, "return_tokens": True, "cache_prompt": False, "seed": 1})
    open("q36ref_%s.txt" % name, "w").write("\n".join(map(str, r["tokens"])))
    print(name, "prompt", len(ids), "gen", len(r["tokens"]), repr(r["content"][:60]))
