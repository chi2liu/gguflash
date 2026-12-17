#!/usr/bin/env python3
"""Tool-call streaming and tool_choice tests (OpenAI chat/completions): python3 test_tools.py --port 8100"""
import argparse, http.client, json, sys

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "get_time", "description": "Get the current local time for a timezone", "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}, "required": ["timezone"]}}},
]

def post(port, body, stream):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600); c.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": stream}), {"Content-Type": "application/json"}); r = c.getresponse()
    if r.status != 200: return {"status": r.status, "error": r.read().decode()[:300]}
    if not stream: return {"status": 200, **json.loads(r.read())}
    events = []
    for line in r:
        line = line.decode().strip()
        if line.startswith("data:") and not line.endswith("[DONE]"): events.append(json.loads(line[5:]))
    return {"status": 200, "events": events}

def assemble(events):
    calls = {}; finish = None; deltas = 0; content = ""
    for ev in events:
        for ch in ev.get("choices", []):
            d = ch.get("delta", {}); content += d.get("content") or ""
            if ch.get("finish_reason"): finish = ch["finish_reason"]
            for t in d.get("tool_calls") or []:
                c = calls.setdefault(t["index"], {"id": None, "name": None, "args": "", "arg_chunks": 0, "name_chunk_args": None})
                if t.get("id"): c["id"] = t["id"]
                fn = t.get("function", {})
                if fn.get("name"): c["name"] = fn["name"]; c["name_chunk_args"] = fn.get("arguments", "")
                elif fn.get("arguments"): c["arg_chunks"] += 1
                c["args"] += fn.get("arguments", ""); deltas += 1
    return calls, finish, deltas, content

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8100); a = ap.parse_args(); bad = 0
    def check(name, ok, info=""):
        nonlocal bad; print(("PASS " if ok else "FAIL ") + name + (" " + info if info else ""), flush=True); bad += 0 if ok else 1
    base = {"messages": [{"role": "user", "content": "What's the weather like in Paris right now, in celsius?"}], "tools": TOOLS, "max_tokens": 300, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    # 1. streamed call == non-streamed call, name first, arguments incremental
    ns = post(a.port, base, False); st = post(a.port, base, True)
    m = ns["choices"][0]["message"]; nscalls = m.get("tool_calls") or []
    check("non-stream: tool call returned", len(nscalls) == 1 and nscalls[0]["function"]["name"] == "get_weather" and ns["choices"][0]["finish_reason"] == "tool_calls", json.dumps(nscalls)[:160])
    calls, finish, deltas, content = assemble(st["events"])
    c0 = calls.get(0, {})
    check("stream: name delta first (id + name, empty arguments)", c0.get("name") == "get_weather" and c0.get("id") and c0.get("name_chunk_args") == "", str(c0)[:160])
    check("stream: arguments arrive in several deltas", c0.get("arg_chunks", 0) >= 2, f"{c0.get('arg_chunks')} argument chunks, {deltas} deltas")
    check("stream: arguments reassemble to the non-stream arguments", c0.get("args") and json.loads(c0["args"]) == json.loads(nscalls[0]["function"]["arguments"]), c0.get("args", "")[:100])
    check("stream: finish_reason tool_calls", finish == "tool_calls")
    # 2. round trip with the tool result
    msgs = base["messages"] + [{"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": nscalls[0]["function"]["arguments"]}}]}, {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"temperature": 17, "unit": "celsius", "sky": "cloudy"})}]
    fin = post(a.port, {**base, "messages": msgs}, False); txt = fin["choices"][0]["message"].get("content") or ""
    check("tool result round trip gives a final answer mentioning the data", fin["choices"][0]["finish_reason"] == "stop" and "17" in txt, txt[:100].replace("\n", " "))
    # 3. tool_choice: a prompt that does not call for a tool
    plain = {"messages": [{"role": "user", "content": "What is 17 times 23?"}], "tools": TOOLS, "max_tokens": 300, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    auto = post(a.port, plain, False)
    check("tool_choice auto: the model answers directly (no call)", not auto["choices"][0]["message"].get("tool_calls"), (auto["choices"][0]["message"].get("content") or "")[:60].replace("\n", " "))
    for forced, label in (("required", "required"), ({"type": "function", "function": {"name": "get_time"}}, "named get_time")):
        r = post(a.port, {**plain, "tool_choice": forced}, False); msg = r["choices"][0]["message"]; tcs = msg.get("tool_calls") or []
        names = [t["function"]["name"] for t in tcs]; okj = all(json.loads(t["function"]["arguments"]) is not None for t in tcs) if tcs else False
        want = (lambda n: n in ("get_weather", "get_time")) if forced == "required" else (lambda n: n == "get_time")
        check(f"tool_choice {label} (non-stream): a valid call to {'a listed tool' if forced == 'required' else 'get_time'}", bool(tcs) and all(want(n) for n in names) and okj and r["choices"][0]["finish_reason"] == "tool_calls", json.dumps(tcs)[:150])
        s = post(a.port, {**plain, "tool_choice": forced}, True); cc, fin_, dl, cont = assemble(s["events"]); c = cc.get(0, {})
        okstream = bool(c.get("name")) and want(c["name"]) and fin_ == "tool_calls"
        try: json.loads(c.get("args", "x")); okstream = okstream and True
        except Exception: okstream = False
        check(f"tool_choice {label} (stream): name first, arguments valid JSON", okstream, f"{c.get('name')} {c.get('args', '')[:80]} ({dl} deltas)")
    r = post(a.port, {**plain, "tool_choice": {"type": "function", "function": {"name": "nope"}}}, False); check("tool_choice naming an unknown tool is rejected (400)", r.get("status") == 400)
    print("ALL OK" if not bad else f"{bad} FAILED"); sys.exit(1 if bad else 0)

if __name__ == "__main__": main()
