# Prefix-cache test over HTTP: multi-turn chat (resume from the previous turn), same system prompt with different questions (resume from the system-message
# checkpoint), and equality of the cached run with a cold run on another server (greedy, thinking off).
import json, sys, time, urllib.request
A, B = sys.argv[1], sys.argv[2]            # server with cache history, fresh cold server
def chat(base, msgs, n=80):
    r = urllib.request.Request(base + "/v1/chat/completions", json.dumps({"messages": msgs, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); d = json.load(urllib.request.urlopen(r)); dt = time.time() - t0
    return d["choices"][0]["message"]["content"], d["usage"], dt
SYS = "You are a meticulous assistant for a hardware store. " + " ".join(f"Rule {i}: always mention product code PC-{1000 + i} when relevant and keep answers short." for i in range(120))
q1, q2, q3 = "Which hammer should I buy for framing?", "And which nails go with it?", "What is a good drill for concrete?"
def show(tag, u, dt): print(f"{tag:34s} prompt {u['prompt_tokens']:5d} cached {u['prompt_tokens_details']['cached_tokens']:5d} prefill {u['timings']['prefill_s']:.3f}s  request {dt:.2f}s")
m1 = [{"role": "system", "content": SYS}, {"role": "user", "content": q1}]
a1, u, dt = chat(A, m1); show("turn 1 (cold)", u, dt)
m2 = m1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": q2}]
a2, u, dt = chat(A, m2); show("turn 2 (resumes turn 1)", u, dt)
m3 = [{"role": "system", "content": SYS}, {"role": "user", "content": q3}]
a3, u, dt = chat(A, m3); show("new chat, same system prompt", u, dt)
b2, u, dt = chat(B, m2); show("turn 2 on a cold server", u, dt)
b3, u, dt = chat(B, m3); show("new chat on that server (system cp)", u, dt)
print("turn 2 cached == cold:", a2 == b2, "| new chat cached == cold:", a3 == b3)
if a2 != b2 or a3 != b3: print("A2:", repr(a2[:200])); print("B2:", repr(b2[:200])); print("A3:", repr(a3[:200])); print("B3:", repr(b3[:200]))
