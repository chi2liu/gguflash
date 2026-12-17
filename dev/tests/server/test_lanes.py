#!/usr/bin/env python3
"""Concurrency tests for the lanes server (also usable against the single-request server for the throughput baseline).
  python3 test_lanes.py --port 8100 [--seeded] [--throughput]
Checks: (1) every concurrent stream's text equals what the same request returns when it runs alone (greedy and with a fixed seed),
(2) cancelling one stream mid-way does not disturb the others and the server keeps serving, (3) a stream that joins late is correct,
(4) aggregate completion tokens/s at concurrency 1, 2, 4 (wall clock, streaming clients)."""
import argparse, http.client, json, sys, threading, time

PROMPTS = [
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and three pytest tests.",
    "Explain in about 150 words how speculative decoding speeds up inference of large language models.",
    "A train leaves at 9:15 and travels 180 km at 72 km/h. When does it arrive? Show the steps.",
    "Give me a 3-day itinerary for a first trip to Kyoto with a short reason for each stop.",
    "What are the main differences between TCP and UDP, and when would you pick each one?",
    "Write a SQL query that returns the top 3 customers by total order value from tables customers(id, name) and orders(id, customer_id, total).",
]

def chat(port, prompt, max_tokens=160, temperature=0.0, seed=None, stream=True, cancel_after=None, extra=None):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": temperature, "stream": stream, "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True}}
    if seed is not None: body["seed"] = seed
    if extra: body.update(extra)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600); t0 = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}); r = c.getresponse()
    text = []; usage = None; chunks = 0; first = None
    if r.status != 200: return {"status": r.status, "error": r.read().decode()[:300]}
    if not stream:
        j = json.loads(r.read()); return {"status": 200, "text": j["choices"][0]["message"].get("content") or "", "usage": j["usage"], "t": time.time() - t0, "message": j["choices"][0]["message"]}
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"): continue
        j = json.loads(line[5:])
        if j.get("usage"): usage = j["usage"]
        for ch in j.get("choices", []):
            d = ch.get("delta", {}).get("content")
            if d:
                text.append(d); chunks += 1; first = first or time.time() - t0
                if cancel_after and chunks >= cancel_after: c.close(); return {"status": 200, "text": "".join(text), "cancelled": True, "t": time.time() - t0}
    return {"status": 200, "text": "".join(text), "usage": usage, "chunks": chunks, "ttft": first, "t": time.time() - t0}

def concurrent(port, specs, stagger=0.0):
    res = [None] * len(specs); th = []
    def run(i): res[i] = chat(port, **specs[i])
    for i in range(len(specs)):
        t = threading.Thread(target=run, args=(i,)); th.append(t); t.start()
        if stagger: time.sleep(stagger)
    for t in th: t.join()
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8100); ap.add_argument("--throughput", action="store_true"); ap.add_argument("--tokens", type=int, default=160); a = ap.parse_args()
    port, mt = a.port, a.tokens; bad = 0
    def check(name, ok, info=""):
        nonlocal bad; print(("PASS " if ok else "FAIL ") + name + (" " + info if info else ""), flush=True); bad += 0 if ok else 1
    # alone references: greedy and sampled with seed
    ref_g = [chat(port, p, mt) for p in PROMPTS[:4]]
    ref_s = [chat(port, p, mt, temperature=0.7, seed=100 + i) for i, p in enumerate(PROMPTS[:4])]
    check("alone runs deterministic (greedy repeat of prompt 0)", chat(port, PROMPTS[0], mt)["text"] == ref_g[0]["text"])
    check("alone seeded run reproducible", chat(port, PROMPTS[1], mt, temperature=0.7, seed=101)["text"] == ref_s[1]["text"])
    # (1) concurrent streams equal alone-runs
    for nconc in (2, 3, 4):
        res = concurrent(port, [{"prompt": PROMPTS[i], "max_tokens": mt} for i in range(nconc)])
        check(f"{nconc} concurrent greedy streams == alone", all(res[i]["text"] == ref_g[i]["text"] and res[i]["usage"]["completion_tokens"] == ref_g[i]["usage"]["completion_tokens"] for i in range(nconc)),
              " ".join(f"[{res[i]['usage']['completion_tokens']}tok {res[i]['t']:.1f}s]" for i in range(nconc)))
    res = concurrent(port, [{"prompt": PROMPTS[i], "max_tokens": mt, "temperature": 0.7, "seed": 100 + i} for i in range(4)])
    check("4 concurrent seeded streams (T=0.7) == alone", all(res[i]["text"] == ref_s[i]["text"] for i in range(4)))
    res = concurrent(port, [{"prompt": PROMPTS[i % 4], "max_tokens": mt, "temperature": (0.0 if i % 2 == 0 else 0.7), "seed": 100 + i % 4} for i in range(4)])
    check("mixed greedy + seeded concurrent streams == alone", all(res[i]["text"] == (ref_g[i % 4] if i % 2 == 0 else ref_s[i % 4])["text"] for i in range(4)))
    # (2) cancel one stream in the middle
    specs = [{"prompt": PROMPTS[0], "max_tokens": mt}, {"prompt": PROMPTS[1], "max_tokens": 400, "cancel_after": 8}, {"prompt": PROMPTS[2], "max_tokens": mt}]
    res = concurrent(port, specs)
    check("cancelled stream stopped early", res[1].get("cancelled", False))
    check("other streams unaffected by the cancellation", res[0]["text"] == ref_g[0]["text"] and res[2]["text"] == ref_g[2]["text"])
    again = chat(port, PROMPTS[3], mt); check("server serves after a cancellation", again["text"] == ref_g[3]["text"])
    # (3) late joiner
    specs = [{"prompt": PROMPTS[0], "max_tokens": mt}, {"prompt": PROMPTS[1], "max_tokens": mt}, {"prompt": PROMPTS[2], "max_tokens": mt}]
    res = concurrent(port, specs, stagger=0.6)
    check("late-joining streams == alone", all(res[i]["text"] == ref_g[i]["text"] for i in range(3)))
    # more requests than lanes: they queue
    res = concurrent(port, [{"prompt": PROMPTS[i % 4], "max_tokens": mt} for i in range(6)])
    check("6 requests (more than lanes) all correct", all(res[i]["text"] == ref_g[i % 4]["text"] for i in range(6)))
    if a.throughput:
        print("throughput (aggregate completion tokens / wall time, streaming clients):")
        for nconc in (1, 2, 4):
            reps = []
            for rep in range(5):
                t0 = time.time(); res = concurrent(port, [{"prompt": PROMPTS[i % 4], "max_tokens": 192} for i in range(nconc)]); wall = time.time() - t0
                reps.append(sum(r["usage"]["completion_tokens"] for r in res) / wall)
            print(f"  concurrency {nconc}: {sum(reps) / len(reps):.1f} tok/s  (runs {', '.join(f'{x:.1f}' for x in reps)})", flush=True)
    print("ALL OK" if not bad else f"{bad} FAILED"); sys.exit(1 if bad else 0)

if __name__ == "__main__": main()
