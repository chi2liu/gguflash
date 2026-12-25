# GGUFlash server — part of the OpenAI-compatible HTTP front end (standard library only).
"""HTTP front end: routing, /v1/completions and /v1/chat/completions (streaming SSE, tools, reasoning_content, stop, seed, usage)."""
import asyncio, json, os, random, re, time, uuid

from .common import STOPS, log
from .images import IMG_PLACEHOLDER, ImageError, load_image_bytes, prepare_image
from .output import OutputParser, MuseOutputParser, InklingOutputParser, ToolStreamer, StopFilter, THINK_O, THINK_C, TOOL_O, TOOL_C

class Server:
    def __init__(self, args, side, engine):
        self.a, self.side, self.eng = args, side, engine; self.model_name = args.served_model_name; self.loop = asyncio.get_event_loop()
    async def sc(self, path, d): return await self.loop.run_in_executor(None, self.side.post, path, d)
    async def tokenize(self, text): return (await self.sc("/tokenize", {"content": text, "add_special": self.a.family == "muse" and not text.startswith("<|begin_of_text|>"), "parse_special": True}))["tokens"]
    async def detok(self, ids): return (await self.sc("/detokenize", {"tokens": ids}))["content"]

    def sampling(self, body, n_prompt):
        mt = body.get("max_completion_tokens") or body.get("max_tokens") or 4096
        mt = int(min(mt, max(1, self.eng.maxctx - n_prompt - 16)))
        stop = body.get("stop") or []; stop = [stop] if isinstance(stop, str) else list(stop)
        seed = body.get("seed"); seed = random.getrandbits(48) if seed is None else int(seed)
        return {"max_tokens": mt, "temperature": float(body.get("temperature", self.a.default_temperature)), "top_p": float(body.get("top_p", 0.95 if "top_p" not in body else 1.0)),
                "top_k": int(body.get("top_k", 0)), "seed": seed, "stop_ids": STOPS[self.a.family], "stop_strings": stop}

    async def cache_points(self, messages, tools, kwargs, ids):
        """token positions at message boundaries (after the system message, before the last user message) at which the engine checkpoints its state"""
        pts = []
        try:
            cand = []
            if messages and messages[0].get("role") == "system" and len(messages) > 1: cand.append(1)
            lu = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
            if lu > 1: cand.append(lu)
            for k in cand:
                t = (await self.sc("/apply-template", {"messages": messages[:k], "chat_template_kwargs": kwargs, **({"tools": tools} if tools else {})}))["prompt"]
                if self.a.family == "inkling":
                    eff_hdr = "<|message_system|><|content_text|>Thinking effort level:"
                    if k == 1 and eff_hdr in t: t = t[:t.rfind(eff_hdr)]
                    e1, e2 = "<|end_message|>", "<|content_model_end_sampling|>"
                    c1, c2 = t.rfind(e1), t.rfind(e2)
                    cut, mark = (c2, e2) if c2 > c1 else (c1, e1)
                else:
                    mark = "<|eot|>" if self.a.family == "muse" else "<|im_end|>\n"
                    cut = t.rfind(mark)
                if cut < 0: continue
                pre = await self.tokenize(t[:cut + len(mark)])
                if 32 <= len(pre) < len(ids) and ids[:len(pre)] == pre: pts.append(len(pre))
        except Exception as e: log("cache point detection failed:", e)
        return pts

    async def pick_tool(self, probe_text, tools, msgs, names):
        """tool_choice 'required': greedy 24-token probe after the opened call to read the function name the model would pick; if it is not a listed tool,
        fall back to the listed tool whose name/description shares the most words with the last user message (else the first tool)."""
        ids = await self.tokenize(probe_text); got = []
        pp = {"max_tokens": 24, "temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 1, "stop_ids": STOPS[self.a.family], "stop_strings": []}
        try:
            async with self.eng.request(ids, pp, []) as events:
                async for e in events:
                    if e["ev"] == "tok": got += e["t"]
                    elif e["ev"] in ("done", "error"): break
        except Exception as ex: log("tool probe failed:", ex)
        raw = (await self.detok(got)) if got else ""
        cand = re.split(r'[<>"\s]', raw, 1)[0].strip()
        if cand in names: return cand
        last = next((m.get("content") or "" for m in reversed(msgs) if m.get("role") == "user"), "")
        words = set(re.findall(r"[a-z0-9]+", last.lower())); best, bs = names[0], -1
        for t in tools:
            fn = t.get("function", {}); toks = set(re.findall(r"[a-z0-9]+", (fn.get("name", "") + " " + fn.get("description", "")).lower())); sc = len(words & toks)
            if sc > bs: best, bs = fn.get("name"), sc
        return best

    # ---- one generation, shared by both endpoints. `sink(kind, text)` receives ("reasoning"|"content", delta); returns (finish, usage, tool_calls)
    async def generate(self, ids, p, cps, parser, sink, hook=None):
        stopf = StopFilter(p["stop_strings"]); all_ids = []; sent = ""; finish = "stop"; usage = {}
        async with self.eng.request(ids, p, cps) as events:
            async for e in events:
                if e["ev"] == "error": raise RuntimeError(e.get("msg", "engine error"))
                if e["ev"] == "tok":
                    all_ids += e["t"]; text = await self.detok(all_ids)
                    if text.endswith("�"): text = text.rstrip("�")      # incomplete UTF-8 sequence: wait for the next token
                    new = text[len(sent):]; sent = text
                    for kind, t in parser.feed(new):
                        if kind == "content": t = stopf.feed(t)
                        if t: await sink(kind, t)
                    if hook: await hook()
                    if stopf.hit: finish = "stop"; break                           # leaving the context cancels the engine request
                elif e["ev"] == "done":
                    usage = e; finish = {"stop": "stop", "length": "length", "cancel": "stop"}.get(e["finish"], "stop")
                    text = await self.detok(all_ids) if all_ids else ""
                    for kind, t in parser.feed(text[len(sent):], final=True):
                        if kind == "content": t = stopf.feed(t, final=True)
                        if t: await sink(kind, t)
                    tail = stopf.feed("", final=True)
                    if tail: await sink("content", tail)
                    if hook: await hook()
        return finish, usage, all_ids

    @staticmethod
    def usage_obj(n_prompt, done, all_ids):
        c = len(all_ids)
        return {"prompt_tokens": n_prompt, "completion_tokens": c, "total_tokens": n_prompt + c, "prompt_tokens_details": {"cached_tokens": done.get("cached", 0)},
                "timings": {"prefill_s": done.get("prefill_s"), "decode_s": done.get("decode_s"), "tokens_per_second": (c / done["decode_s"]) if done.get("decode_s") else None}}

    # ---- HTTP plumbing
    async def respond(self, w, status, obj, ctype="application/json"):
        body = json.dumps(obj).encode() if not isinstance(obj, bytes) else obj
        w.write(f"HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n".encode() + body); await w.drain()
    async def error(self, w, status, msg, typ="invalid_request_error", code=None):
        await self.respond(w, status, {"error": {"message": msg, "type": typ, "code": code}})
    async def handle(self, r, w):
        try:
            head = await r.readuntil(b"\r\n\r\n"); lines = head.decode("latin-1").split("\r\n"); method, path, _ = lines[0].split(" ", 2)
            hd = {k.lower(): v.strip() for k, v in (l.split(":", 1) for l in lines[1:] if ":" in l)}
            body = await r.readexactly(int(hd.get("content-length", 0))) if int(hd.get("content-length", 0)) else b""
            path = path.split("?")[0]
            if method == "OPTIONS": return await self.respond(w, "204 No Content", b"")
            if method == "GET" and path == "/health": return await self.respond(w, "200 OK", {"status": "ok", "max_context": self.eng.maxctx, **self.eng.info})
            if method == "GET" and path == "/v1/models": return await self.respond(w, "200 OK", {"object": "list", "data": [{"id": self.model_name, "object": "model", "created": int(time.time()), "owned_by": "local", "max_context": self.eng.maxctx}]})
            if method == "POST" and path in ("/v1/chat/completions", "/v1/completions"):
                try: req = json.loads(body or b"{}")
                except Exception: return await self.error(w, "400 Bad Request", "invalid JSON body")
                if int(req.get("n", 1)) != 1: return await self.error(w, "400 Bad Request", "only n=1 is supported")
                return await (self.chat if path.endswith("chat/completions") else self.completion)(req, w)
            await self.error(w, "404 Not Found", f"no route {method} {path}", "not_found")
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError): pass
        except Exception as e:
            log("handler error:", repr(e))
            try: await self.error(w, "500 Internal Server Error", str(e), "server_error")
            except Exception: pass
        finally:
            try: w.close()
            except Exception: pass

    async def sse_start(self, w):
        w.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"); await w.drain()
    async def sse(self, w, obj):
        w.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()) + b"\n\n"); await w.drain()

    # ---- /v1/completions
    async def completion(self, req, w):
        pr = req.get("prompt", "")
        if isinstance(pr, list) and pr and isinstance(pr[0], int): ids = pr
        else:
            if isinstance(pr, list): pr = pr[0] if pr else ""
            ids = await self.tokenize(pr)
        if len(ids) + 17 > self.eng.maxctx: return await self.error(w, "400 Bad Request", f"prompt has {len(ids)} tokens; the context is {self.eng.maxctx}", code="context_length_exceeded")
        p = self.sampling(req, len(ids)); stream = bool(req.get("stream")); cid = "cmpl-" + uuid.uuid4().hex[:20]; created = int(time.time())
        parser = OutputParser(False); parser.started = True; parser.mode = "content"; parser.in_tool = False
        parts = []
        if stream: await self.sse_start(w)
        async def sink(kind, t):
            if kind != "content": return
            parts.append(t)
            if stream: await self.sse(w, {"id": cid, "object": "text_completion", "created": created, "model": self.model_name, "choices": [{"index": 0, "text": t, "finish_reason": None}]})
        class Raw(OutputParser):                                   # plain completions: no think / tool parsing
            def feed(self, text, final=False): return [("content", text)] if text else []
        try: finish, done, all_ids = await self.generate(ids, p, [], Raw(False), sink)
        except RuntimeError as e: return await self.error(w, "500 Internal Server Error", str(e), "server_error")
        usage = self.usage_obj(len(ids), done, all_ids)
        if stream:
            await self.sse(w, {"id": cid, "object": "text_completion", "created": created, "model": self.model_name, "choices": [{"index": 0, "text": "", "finish_reason": finish}], "usage": usage}); await self.sse(w, b"[DONE]")
        else:
            await self.respond(w, "200 OK", {"id": cid, "object": "text_completion", "created": created, "model": self.model_name, "choices": [{"index": 0, "text": "".join(parts), "finish_reason": finish}], "usage": usage})

    # ---- /v1/chat/completions
    async def chat(self, req, w):
        req["__tmp"] = []
        try: return await self._chat(req, w)
        finally:
            for pth in req["__tmp"]:
                try: os.unlink(pth)
                except OSError: pass
    async def _chat(self, req, w):
        msgs = []; tc_names = {}; img_mark = f"__GGUFLASH_IMG_{uuid.uuid4().hex}__" if self.a.family in ("muse", "inkling") else IMG_PLACEHOLDER
        for m in req.get("messages") or []:
            m = dict(m)
            if isinstance(m.get("content"), list):
                parts = []
                for x in m["content"]:
                    if not isinstance(x, dict): continue
                    if x.get("type") == "text": parts.append(x.get("text", ""))
                    elif x.get("type") in ("image_url", "input_image"):
                        u = x.get("image_url"); u = u.get("url") if isinstance(u, dict) else (u or x.get("url"))
                        if not isinstance(u, str): return await self.error(w, "400 Bad Request", "image_url part without a url")
                        if not self.a.mmproj: return await self.error(w, "400 Bad Request", "this server was started without --mmproj: image input is not available")
                        try: raw = load_image_bytes(u, self.a.image_root); h_, w_, pth = await self.loop.run_in_executor(None, prepare_image, raw, self.a.max_image_pixels, self.a.family)
                        except ImageError as e: return await self.error(w, "400 Bad Request", str(e))
                        req["__tmp"].append(pth); req.setdefault("__images", []).append((h_, w_, pth)); parts.append(img_mark)
                m["content"] = "".join(parts)
            if m.get("role") == "assistant" and m.get("content") is None and m.get("tool_calls"): m["content"] = ""
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                if tc.get("id") and fn.get("name"): tc_names[tc["id"]] = fn["name"]
                if isinstance(fn.get("arguments"), str):
                    try: fn["arguments"] = json.loads(fn["arguments"])
                    except Exception: pass
            if m.get("role") == "tool" and not m.get("name") and m.get("tool_call_id") in tc_names:
                m["name"] = tc_names[m["tool_call_id"]]
            msgs.append(m)
        if not msgs: return await self.error(w, "400 Bad Request", "messages must be a non-empty list")
        kwargs = dict(req.get("chat_template_kwargs") or {})
        think_off = req.get("enable_thinking") is False or (isinstance(req.get("thinking"), dict) and req["thinking"].get("type") == "disabled") or req.get("reasoning_effort") in ("none", "off") or kwargs.get("enable_thinking") is False or kwargs.get("reasoning_effort") in ("none", "off")
        if self.a.family == "muse":
            kwargs.pop("enable_thinking", None)
            if think_off: kwargs.setdefault("reasoning_effort", "low")
            elif req.get("reasoning_effort") in ("low", "medium", "high", "xhigh"): kwargs["reasoning_effort"] = req["reasoning_effort"]
        elif self.a.family == "inkling":
            kwargs.pop("enable_thinking", None)
            if think_off: kwargs["reasoning_effort"] = "none"
            else:
                eff = kwargs.get("reasoning_effort") or req.get("reasoning_effort")
                if eff in ("minimal", "low", "medium", "high", "xhigh", "max"): kwargs["reasoning_effort"] = eff
        elif self.a.family == "qwen4":
            if think_off:
                kwargs.pop("reasoning_effort", None)
                kwargs["enable_thinking"] = False
            else:
                eff = kwargs.get("reasoning_effort") or req.get("reasoning_effort")
                if eff in ("low", "medium", "high", "xhigh"):
                    kwargs.pop("enable_thinking", None)
                    kwargs["reasoning_effort"] = "high" if eff == "medium" else eff
        else:
            if think_off: kwargs["enable_thinking"] = False
            elif req.get("reasoning_effort") in ("low", "medium", "high", "xhigh"): kwargs["reasoning_effort"] = req["reasoning_effort"]
        tc = req.get("tool_choice"); forced = None                       # None: the model decides; "": some tool call is required; name: that function is required
        if tc == "required": forced = ""
        elif isinstance(tc, dict) and isinstance(tc.get("function"), dict) and tc["function"].get("name"): forced = tc["function"]["name"]
        tools = req.get("tools") if tc != "none" else None
        names = [t.get("function", {}).get("name") for t in (tools or [])]
        if forced is not None and not tools: return await self.error(w, "400 Bad Request", "tool_choice requires a non-empty tools list")
        if forced and forced not in names: return await self.error(w, "400 Bad Request", f"tool_choice names '{forced}', which is not in tools")
        try: text = (await self.sc("/apply-template", {"messages": msgs, "chat_template_kwargs": kwargs, **({"tools": tools} if tools else {})}))["prompt"]
        except ValueError as e: return await self.error(w, "400 Bad Request", "chat template rejected the request: " + str(e))
        in_think = text.rstrip().endswith(THINK_O); prefill = ""; muse_in_user = False; ink_in_content = False
        if forced is not None:                                           # force a tool call: close an open reasoning block and start the call in the model's own format
            if in_think: text += "\n" + THINK_C + "\n\n"; in_think = False
            elif text.endswith(THINK_C): text += "\n\n"
            def mk_prefill(name):
                if self.a.family == "muse":
                    return (' to=' + name + '<|message|><atem:function_calls>\n<atem:invoke name="' + name + '">\n') if name else " to=self<|message|><|eom|><|start|>assistant to="
                if self.a.family == "inkling":
                    return "<|message_model|><|content_thinking|><|end_message|><|message_model|>" + (name + '<|content_invoke_tool_json|>{"name":"' + name + '","args":{' if name else "")
                return TOOL_O + "\n" + (('{"name": "' + (name + '", "arguments": {' if name else "")) if self.a.family == "8" else ("<function=" + (name + ">\n" if name else "")))
            if forced == "":                                                 # some tool is required: let the model pick one (short greedy probe), then continue with that tool named
                forced = await self.pick_tool(text + mk_prefill(""), tools, msgs, names)
            prefill = mk_prefill(forced); text += prefill
        elif self.a.family == "muse" and think_off and not tools:
            text += " to=user<|message|>"; muse_in_user = True
        elif self.a.family == "inkling" and think_off and not tools:
            text += "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"; ink_in_content = True
        images = req.get("__images") or []
        if images:
            pad_tok = img_mark if self.a.family in ("muse", "inkling") else "<|image_pad|>"
            if text.count(pad_tok) != len(images): return await self.error(w, "400 Bad Request", "the chat template did not place one image placeholder per image part")
            if forced is not None: return await self.error(w, "400 Bad Request", "tool_choice with image input is not supported")
            pieces = text.split(pad_tok); text = pieces[0]
            for (h_, w_, _), rest in zip(images, pieces[1:]):
                if self.a.family == "muse": text += "<|image_start|>" + "<|patch|>" * ((h_ // 28) * (w_ // 28)) + "<|image_end|>" + rest
                elif self.a.family == "inkling": text += "<|end_message|><|message_user|><|content_image|>" + "<|unused_200054|>" * ((h_ // 40) * (w_ // 40)) + "<|end_message|><|message_user|><|content_text|>" + rest
                else: text += "<|image_pad|>" * ((h_ // 32) * (w_ // 32)) + rest
            if self.a.family == "inkling": text = text.replace("<|message_user|><|content_text|><|end_message|>", "")
        ids = await self.tokenize(text)
        if len(ids) + 17 > self.eng.maxctx: return await self.error(w, "400 Bad Request", f"This model's maximum context length is {self.eng.maxctx} tokens, but the prompt has {len(ids)} tokens.", code="context_length_exceeded")
        cps = [] if images else await self.cache_points(msgs, tools, kwargs, ids); p = self.sampling(req, len(ids))
        if images: p["images"] = images
        stream = bool(req.get("stream")); cid = "chatcmpl-" + uuid.uuid4().hex[:20]; created = int(time.time())
        def chunk(delta, finish=None, usage=None):
            o = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": self.model_name, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage is not None: o["usage"] = usage
            return o
        if stream: await self.sse_start(w); await self.sse(w, chunk({"role": "assistant", "content": ""}))
        def valid(calls):
            for c in calls:
                try:
                    if not isinstance(json.loads(c["function"]["arguments"]), dict): return False
                except Exception: return False
                if c["function"]["name"] not in names: return False
            return bool(calls)
        async def attempt(pp):
            parser = MuseOutputParser(muse_in_user) if self.a.family == "muse" else (InklingOutputParser(ink_in_content) if self.a.family == "inkling" else OutputParser(in_think)); ch = {"content": [], "reasoning": []}; streamer = ToolStreamer()
            if prefill: parser.feed(prefill)
            async def sink(kind, t):
                ch[kind].append(t)
                if stream: await self.sse(w, chunk({"content": t} if kind == "content" else {"reasoning_content": t}))
            async def hook():                                            # incremental tool_calls deltas: the name first, then the arguments as they are generated
                if stream and tools:
                    for d in streamer.update(parser.tool): await self.sse(w, chunk({"tool_calls": [d]}))
            finish, done, all_ids = await self.generate(ids, pp, cps, parser, sink, hook)
            return finish, done, all_ids, parser, ch, streamer
        try:
            finish, done, all_ids, parser, ch, streamer = await attempt(p)
            calls = parser.tool_calls() if tools else []
            if forced is not None and not stream and not valid(calls):    # best effort: one greedy retry when the forced call is malformed
                log("forced tool call invalid, retrying greedily")
                finish, done, all_ids, parser, ch, streamer = await attempt({**p, "temperature": 0.0}); calls = parser.tool_calls()
        except RuntimeError as e: return await self.error(w, "500 Internal Server Error", str(e), "server_error")
        if calls: finish = "tool_calls"
        usage = self.usage_obj(len(ids), done, all_ids)
        content = "".join(ch["content"]); reasoning = "".join(ch["reasoning"])
        if stream:
            if calls and not streamer.emitted: await self.sse(w, chunk({"tool_calls": [{"index": i, **c} for i, c in enumerate(calls)]}))
            inc = (req.get("stream_options") or {}).get("include_usage", False)
            await self.sse(w, chunk({}, finish, None if inc else usage));
            if inc: await self.sse(w, {"id": cid, "object": "chat.completion.chunk", "created": created, "model": self.model_name, "choices": [], "usage": usage})
            await self.sse(w, b"[DONE]")
        else:
            msg = {"role": "assistant", "content": content or None if calls else content}
            if reasoning: msg["reasoning_content"] = reasoning
            if calls: msg["tool_calls"] = calls
            await self.respond(w, "200 OK", {"id": cid, "object": "chat.completion", "created": created, "model": self.model_name, "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})
