# GGUFlash server — part of the OpenAI-compatible HTTP front end (standard library only).
"""Output processing: reasoning/content/tool-call splitting (streaming safe), incremental tool-call deltas, stop strings."""
import json, re, uuid

THINK_O, THINK_C, TOOL_O, TOOL_C = "<think>", "</think>", "<tool_call>", "</tool_call>"
MUSE_MSG, MUSE_EOM, MUSE_EOT, MUSE_END, ATEM_O = "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>", "<atem:function_calls>"
INK_MSG, INK_THINK, INK_TEXT, INK_TOOL, INK_EOM, INK_EOS, INK_EOT = "<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"
def holdback(buf, tag):
    """length of the longest suffix of buf that is a proper prefix of tag (text that might still become the tag)"""
    for k in range(min(len(tag) - 1, len(buf)), 0, -1):
        if tag.startswith(buf[-k:]): return k
    return 0

class OutputParser:
    """Splits raw model text into reasoning / content / tool-call text. Streaming-safe (holds back partial tags)."""
    def __init__(self, in_think, think_enabled=True):
        self.mode = "reasoning" if in_think else "content"; self.buf = ""; self.tool = ""; self.started = False; self.in_tool = False; self.strip_nl = False
    def feed(self, text, final=False):
        out = []; self.buf += text
        while True:
            if self.in_tool:
                self.tool += self.buf; self.buf = ""; break
            if self.mode == "reasoning":
                i = self.buf.find(THINK_C)
                if i >= 0:
                    if i: out.append(("reasoning", self.buf[:i]))
                    self.buf = self.buf[i + len(THINK_C):]; self.mode = "content"; self.strip_nl = True; continue
                k = 0 if final else holdback(self.buf, THINK_C)
                if len(self.buf) > k: out.append(("reasoning", self.buf[:len(self.buf) - k])); self.buf = self.buf[len(self.buf) - k:]
                break
            # content mode
            if self.strip_nl:
                self.buf = self.buf.lstrip("\n")
                if self.buf or final: self.strip_nl = False
                else: break
            if not self.started and self.buf.startswith(THINK_O):            # the model opened its own reasoning block (templates that do not pre-open it)
                self.buf = self.buf[len(THINK_O):]; self.mode = "reasoning"; self.started = True; self.strip_nl = False; continue
            if not self.started and not final and THINK_O.startswith(self.buf) and self.buf: break
            self.started = True
            i = self.buf.find(TOOL_O)
            if i >= 0:
                if i: out.append(("content", self.buf[:i]))
                self.tool = self.buf[i:]; self.buf = ""; self.in_tool = True; continue
            k = 0 if final else holdback(self.buf, TOOL_O)
            if len(self.buf) > k: out.append(("content", self.buf[:len(self.buf) - k])); self.buf = self.buf[len(self.buf) - k:]
            break
        return out
    def tool_calls(self):
        calls = []
        for m in re.finditer(r"<tool_call>(.*?)(?:</tool_call>|$)", self.tool, re.S):
            body = m.group(1).strip()
            if not body: continue
            name, args = None, {}
            f = re.search(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", body, re.S)
            if f:
                name = f.group(1).strip()
                for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", f.group(2), re.S):
                    v = pm.group(2)
                    try: args[pm.group(1).strip()] = json.loads(v)
                    except Exception: args[pm.group(1).strip()] = v
            else:
                try:
                    j = json.loads(body); name = j.get("name"); args = j.get("arguments", {})
                    if isinstance(args, str): args = json.loads(args)
                except Exception: continue
            if name: calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        return calls


class MuseOutputParser:
    """Splits Muse-Glimmer multi-frame output (`to=self`, `to=commentary`, `to=user`, `to=<tool>`) into reasoning / content / tool calls."""
    def __init__(self, in_user=False):
        self.mode = "content" if in_user else "header"
        self.buf = ""; self.tool = ""; self.has_content = False; self.has_reasoning = False; self.in_tool = False
    def feed(self, text, final=False):
        out = []; self.buf += text
        while self.buf:
            if self.mode == "done":
                self.buf = ""; break
            if self.mode == "header":
                i = self.buf.find(MUSE_MSG)
                if i < 0:
                    if final:
                        h = self.buf
                        if not (h.lstrip().startswith(("to=", "<|start|>")) or "<|" in h):
                            out.append(("content", h))
                        self.buf = ""
                    break
                hdr = self.buf[:i]; self.buf = self.buf[i + len(MUSE_MSG):]
                h = hdr.strip()
                if h.startswith("<|start|>"):
                    h = h[len("<|start|>"):].strip()
                    if h.startswith("assistant"): h = h[len("assistant"):].strip()
                if h.startswith("to=self"):
                    if self.has_reasoning: out.append(("reasoning", "\n\n"))
                    self.mode = "reasoning"; self.in_tool = False
                elif h == "" or h.startswith(("to=user", "to=commentary")):
                    if self.has_content: out.append(("content", "\n\n"))
                    self.mode = "content"; self.in_tool = False
                else:
                    self.mode = "tool"; self.in_tool = True
                continue
            tags = [MUSE_EOM, MUSE_EOT, MUSE_END] + ([ATEM_O] if self.mode == "content" else [])
            hits = [(self.buf.find(t), t) for t in tags if t in self.buf]
            if hits:
                idx, tag = min(hits, key=lambda x: x[0])
                chunk = self.buf[:idx]
                if tag == ATEM_O:
                    if chunk: out.append(("content", chunk)); self.has_content = True
                    self.buf = self.buf[idx:]; self.mode = "tool"; self.in_tool = True; continue
                self.buf = self.buf[idx + len(tag):]
                if chunk:
                    if self.mode == "tool": self.tool += chunk + "\n"
                    else:
                        out.append((self.mode, chunk))
                        if self.mode == "content": self.has_content = True
                        elif self.mode == "reasoning": self.has_reasoning = True
                self.mode = "header" if tag == MUSE_EOM else "done"
                continue
            k = 0 if final else max(holdback(self.buf, t) for t in tags)
            if len(self.buf) > k:
                chunk = self.buf[:len(self.buf) - k]; self.buf = self.buf[len(self.buf) - k:]
                if self.mode == "tool": self.tool += chunk
                else:
                    out.append((self.mode, chunk))
                    if self.mode == "content": self.has_content = True
                    elif self.mode == "reasoning": self.has_reasoning = True
            break
        return out
    def tool_calls(self):
        calls = []
        for m in re.finditer(r'<atem:invoke\s+name="([^"]+)">(.*?)(?:</atem:invoke>|$)', self.tool, re.S):
            name = m.group(1).strip()
            if not name: continue
            args = {}
            for pm in re.finditer(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', m.group(2), re.S):
                v = pm.group(2)
                try: args[pm.group(1).strip()] = json.loads(v)
                except Exception: args[pm.group(1).strip()] = v
            calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        return calls


class InklingOutputParser:
    """Splits Inkling-2 multi-frame output (`<|content_thinking|>`, `<|content_text|>`, `<fn><|content_invoke_tool_json|>`) into reasoning / content / tool calls."""
    def __init__(self, in_content=False):
        self.mode = "content" if in_content else "header"
        self.buf = ""; self.tool = ""; self.has_content = False; self.has_reasoning = False; self.in_tool = False
    def feed(self, text, final=False):
        out = []; self.buf += text
        while self.buf:
            if self.mode == "done":
                self.buf = ""; break
            if self.mode == "header":
                self.buf = self.buf.lstrip(" \t\r\n")
                if not self.buf: break
                if self.buf.startswith((INK_EOS, INK_EOT)): self.mode = "done"; self.buf = ""; break
                if self.buf.startswith(INK_MSG): self.buf = self.buf[len(INK_MSG):]; self.mode = "tag"; continue
                if not final and any(t.startswith(self.buf) for t in (INK_MSG, INK_EOS, INK_EOT)): break
                self.mode = "content"; self.in_tool = False; continue
            if self.mode == "tag":
                if self.buf.startswith(INK_THINK):
                    self.buf = self.buf[len(INK_THINK):]
                    if self.has_reasoning: out.append(("reasoning", "\n\n"))
                    self.mode = "reasoning"; self.in_tool = False; continue
                if self.buf.startswith(INK_TEXT):
                    self.buf = self.buf[len(INK_TEXT):]
                    if self.has_content: out.append(("content", "\n\n"))
                    self.mode = "content"; self.in_tool = False; continue
                if not final and (INK_THINK.startswith(self.buf) or INK_TEXT.startswith(self.buf)): break
                self.tool += INK_MSG; self.mode = "tool"; self.in_tool = True; continue
            tags = [INK_EOM, INK_EOS, INK_EOT]
            hits = [(self.buf.find(t), t) for t in tags if t in self.buf]
            if hits:
                idx, tag = min(hits, key=lambda x: x[0])
                chunk = self.buf[:idx]; self.buf = self.buf[idx + len(tag):]
                if self.mode == "tool":
                    self.tool += chunk + INK_EOM
                elif chunk:
                    out.append((self.mode, chunk))
                    if self.mode == "content": self.has_content = True
                    elif self.mode == "reasoning": self.has_reasoning = True
                self.mode = "header" if tag == INK_EOM else "done"
                continue
            k = 0 if final else max(holdback(self.buf, t) for t in tags)
            if len(self.buf) > k:
                chunk = self.buf[:len(self.buf) - k]; self.buf = self.buf[len(self.buf) - k:]
                if self.mode == "tool": self.tool += chunk
                else:
                    out.append((self.mode, chunk))
                    if self.mode == "content": self.has_content = True
                    elif self.mode == "reasoning": self.has_reasoning = True
            break
        return out
    def tool_calls(self):
        calls = []
        for m in re.finditer(r"<\|message_model\|>(.*?)<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|$)", self.tool, re.S):
            hdr, body = m.group(1).strip(), m.group(2).strip()
            if not body: continue
            try:
                j = json.loads(body); name = j.get("name") or hdr; args = j.get("args", j.get("arguments", {}))
                if isinstance(args, str): args = json.loads(args)
            except Exception: continue
            if name: calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        return calls


class ToolStreamer:
    """Turns the growing tool text into OpenAI streaming deltas: the name first, then the arguments as they appear.
    Qwen3 form  <tool_call>{"name": ..., "arguments": {...}}</tool_call>  : the argument object is streamed as text (character by character).
    Qwen3.5+ form  <tool_call><function=NAME><parameter=K>V</parameter>...</function></tool_call> : the JSON object is built parameter by parameter.
    Muse-Glimmer form  <atem:function_calls><atem:invoke name="NAME"><atem:parameter name="K">V</atem:parameter>...</atem:invoke></atem:function_calls>."""
    def __init__(self): self.sent_name = {}; self.sent_args = {}; self.ids = {}; self.emitted = False
    @staticmethod
    def _json_value_extent(r):
        """end index (exclusive) of the JSON object/string starting at r[0], or len(r) if incomplete; second value: complete?"""
        if not r: return 0, False
        if r[0] == '"':
            i = 1
            while i < len(r):
                if r[i] == '\\': i += 2; continue
                if r[i] == '"': return i + 1, True
                i += 1
            return len(r), False
        if r[0] != '{': return len(r), False
        depth = 0; ins = False; i = 0
        while i < len(r):
            c = r[i]
            if ins:
                if c == '\\': i += 2; continue
                if c == '"': ins = False
            else:
                if c == '"': ins = True
                elif c == '{': depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0: return i + 1, True
            i += 1
        return len(r), False
    def update(self, tool_text, final=False):
        deltas = []
        if INK_TOOL in tool_text:
            for idx, seg in enumerate(tool_text.split(INK_MSG)[1:]):
                if INK_TOOL not in seg: continue
                hdr, rest = seg.split(INK_TOOL, 1)
                body = rest.split(INK_EOM, 1)[0].lstrip()
                name = hdr.strip()
                if not name:
                    m = re.search(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"', body)
                    if m: name = json.loads('"' + m.group(1) + '"')
                if not name: continue
                args = None
                am = re.search(r'"(?:args|arguments)"\s*:\s*', body)
                if am:
                    r = body[am.end():]; end, ok = self._json_value_extent(r)
                    args = (json.loads(r[:end]) if ok else "") if r[:1] == '"' else r[:end]
                if idx not in self.sent_name:
                    self.ids[idx] = "call_" + uuid.uuid4().hex[:24]; self.sent_name[idx] = name; self.sent_args[idx] = ""
                    deltas.append({"index": idx, "id": self.ids[idx], "type": "function", "function": {"name": name, "arguments": ""}}); self.emitted = True
                if args is not None and len(args) > len(self.sent_args[idx]) and args.startswith(self.sent_args[idx]):
                    deltas.append({"index": idx, "function": {"arguments": args[len(self.sent_args[idx]):]}}); self.sent_args[idx] = args; self.emitted = True
            return deltas
        if "<atem:invoke" in tool_text:
            for idx, seg in enumerate(tool_text.split("<atem:invoke")[1:]):
                m = re.match(r'\s+name="([^"]+)">', seg)
                if m is None: continue
                name = m.group(1).strip(); rest = seg[m.end():]; items = []
                for pm in re.finditer(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', rest, re.S):
                    v = pm.group(2)
                    try: val = json.loads(v)
                    except Exception: val = v
                    items.append(json.dumps(pm.group(1).strip(), ensure_ascii=False) + ": " + json.dumps(val, ensure_ascii=False))
                fclosed = "</atem:invoke>" in rest
                args = "{" + ", ".join(items) + ("}" if fclosed else "")
                if idx not in self.sent_name:
                    self.ids[idx] = "call_" + uuid.uuid4().hex[:24]; self.sent_name[idx] = name; self.sent_args[idx] = ""
                    deltas.append({"index": idx, "id": self.ids[idx], "type": "function", "function": {"name": name, "arguments": ""}}); self.emitted = True
                if len(args) > len(self.sent_args[idx]) and args.startswith(self.sent_args[idx]):
                    deltas.append({"index": idx, "function": {"arguments": args[len(self.sent_args[idx]):]}}); self.sent_args[idx] = args; self.emitted = True
            return deltas
        segs = tool_text.split(TOOL_O)[1:]
        for idx, seg in enumerate(segs):
            closed = TOOL_C in seg; body = seg.split(TOOL_C)[0].lstrip("\n")
            name = None; args = None; args_complete = False
            f = re.match(r"\s*<function=([^>\n]*)>", body) if "<function=" in body[:40] else None
            if f is not None:
                name = f.group(1).strip(); rest = body[f.end():]; items = []
                for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", rest, re.S):
                    v = pm.group(2)
                    try: val = json.loads(v)
                    except Exception: val = v
                    items.append(json.dumps(pm.group(1).strip(), ensure_ascii=False) + ": " + json.dumps(val, ensure_ascii=False))
                fclosed = "</function>" in rest or closed
                args = "{" + ", ".join(items) + ("}" if fclosed else ""); args_complete = fclosed
            else:
                m = re.search(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"', body)
                if m:
                    name = json.loads('"' + m.group(1) + '"')
                    am = re.search(r'"arguments"\s*:\s*', body)
                    if am:
                        r = body[am.end():]; end, ok = self._json_value_extent(r)
                        if r[:1] == '"':                                   # arguments given as a JSON-encoded string: decode once complete
                            args = json.loads(r[:end]) if ok else ""; args_complete = ok
                        else: args = r[:end]; args_complete = ok
            if name is None: continue
            if idx not in self.sent_name:
                self.ids[idx] = "call_" + uuid.uuid4().hex[:24]; self.sent_name[idx] = name; self.sent_args[idx] = ""
                deltas.append({"index": idx, "id": self.ids[idx], "type": "function", "function": {"name": name, "arguments": ""}}); self.emitted = True
            if args is not None and len(args) > len(self.sent_args[idx]) and args.startswith(self.sent_args[idx]):
                deltas.append({"index": idx, "function": {"arguments": args[len(self.sent_args[idx]):]}}); self.sent_args[idx] = args; self.emitted = True
        return deltas

class StopFilter:
    def __init__(self, stops): self.stops = [s for s in stops if s]; self.buf = ""; self.hit = False; self.maxlen = max([len(s) for s in self.stops], default=0)
    def feed(self, text, final=False):
        if self.hit or not self.stops: return text if not self.hit else ""
        self.buf += text
        idx = [self.buf.find(s) for s in self.stops if s in self.buf]
        if idx:
            self.hit = True; out = self.buf[:min(idx)]; self.buf = ""; return out
        keep = 0 if final else self.maxlen - 1
        out = self.buf[:max(0, len(self.buf) - keep)]; self.buf = self.buf[len(out):]; return out
