#!/usr/bin/env python3
"""Prefix-cache check for any server: a ~2.5K-token system prompt, then (1) a cold question, (2) the same prompt again, (3) a new question with the same system prompt;
prints prefill seconds and cached tokens, and checks that the repeated greedy answer is identical.  python3 test_prefix_serve.py --port 8103"""
import argparse, http.client, json
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8103); a = ap.parse_args()
SYS = "You are a meticulous assistant. Reference notes: " + " ".join(f"Note {i}: the capital of country number {i} is City{i}, its river is River{i}, and its mountain is Mount{i}." for i in range(1, 160))
def ask(q, port=a.port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": q}], "max_tokens": 64, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}), {"Content-Type": "application/json"})
    j = json.loads(c.getresponse().read()); u = j["usage"]; return j["choices"][0]["message"]["content"], u
t1, u1 = ask("What is the capital of country number 7?"); t2, u2 = ask("What is the capital of country number 7?"); t3, u3 = ask("Name the mountain of country number 99.")
for name, u in (("cold", u1), ("repeat", u2), ("new question, same system prompt", u3)):
    print(f"{name:34s} prompt {u['prompt_tokens']:5d} tokens, cached {u['prompt_tokens_details']['cached_tokens']:5d}, prefill {u['timings']['prefill_s']:.3f} s")
print("repeat answer identical to the cold answer:", t1 == t2)
