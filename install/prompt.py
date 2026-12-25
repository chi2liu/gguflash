# GGUFlash install — `gguflash run`: one prompt, plain vs speculative side by side.
"""Text front end for the engine: prompt text in, generated text out, plain vs speculative side by side with a byte-equality check.

Tokenization, the chat template and detokenization are done by a CPU-only llama-server (a tokenizer service; it never touches the GPU).
Needs: the gguflash binary, the GGUF, the exported draft prefix, and llama.cpp's llama-server.

  gguflash run --model unsloth/Qwen3-8B-GGUF:Q4_K_M --prompt "Write a haiku about GPUs."
  gguflash run --model Qwen3.8-27B-UD-Q4_K_M.gguf --draft ./drafts/qwen3.8-27b \
      --prompt "Write a Python function that checks whether a string is a palindrome, with tests." -n 192

--model takes a file or OWNER/REPO:VARIANT (downloaded); --draft auto (default) uses the matching DFlash draft (downloaded and exported once).
A pip install bundles the CPU llama-server; from a source checkout it is taken from PATH or --llama-server.
"""
import argparse, json, os, re, signal, socket, subprocess, sys, tempfile, time, urllib.request

FAM = {  # stop token ids, append an empty think block
    "8":     dict(stops={151645, 151643}, think=True),
    "27":    dict(stops={248046, 248044}, think=False),
    "36":    dict(stops={248046, 248044}, think=False),
    "muse":    dict(stops={200008, 200001}, think=False),
    "qwen4":   dict(stops={248046, 248044}, think=False),
    "inkling": dict(stops={200006, 199999}, think=False),
}

def post(port, path, d, timeout=600):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(d).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def run_engine(args, ids_file, spec, out_file):
    cmd = [args.engine, "-m", args.model, "--ids", ids_file, "-n", str(args.n), "--ctx", str(args.ctx), "-o", out_file]
    if spec: cmd += ["--mode", "dflash", "--df", args.draft]
    if args.temp > 0: cmd += ["--temp", str(args.temp), "--top-p", str(args.top_p), "--seed", str(args.seed)]
    t0 = time.time(); p = subprocess.run(cmd, capture_output=True, text=True, env=args.env); dt = time.time() - t0
    if p.returncode != 0: sys.exit("engine failed:\n" + p.stderr[-1500:])
    tps = re.findall(r"= ([\d.]+) tok/s", p.stderr); tpc = re.findall(r"tokens/cycle=([\d.]+)", p.stderr)
    ids = [int(x) for x in open(out_file).read().split()]
    return ids, float(tps[-1]), (float(tpc[-1]) if tpc else None)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=FAM, default=None); ap.add_argument("--model", required=True); ap.add_argument("--draft", default="auto"); ap.add_argument("--revision")
    ap.add_argument("--prompt", required=True); ap.add_argument("-n", type=int, default=192); ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--engine", default=None, help="gguflash binary (default: $GGUFLASH_BIN, ./gguflash, or PATH)"); ap.add_argument("--llama-server", default=None)
    ap.add_argument("--think", action="store_true", help="leave the think block open (reasoning mode)"); ap.add_argument("--temp", type=float, default=0.0); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--gpu", default=None)
    args = ap.parse_args(argv)
    from .gguf import family_of
    from . import hub, paths
    args.model = hub.resolve_model(args.model, args.revision)
    args.draft = hub.resolve_draft(args.model, args.draft)
    if not args.draft: sys.exit("run: no draft for this model; pass --draft PREFIX")
    args.family = args.family or family_of(args.model)
    if args.engine: args.env = dict(os.environ)
    else:
        args.engine, args.env, notes = paths.engine(args.gpu)
        for n in notes: print("gguflash:", n, file=sys.stderr)
    if args.gpu is not None: args.env["CUDA_VISIBLE_DEVICES"] = args.gpu
    args.llama_server = args.llama_server or paths.llama_server()
    port = free_port()
    srv = subprocess.Popen([args.llama_server, "-m", args.model, "-ngl", "0", "-c", "512", "--port", str(port), "--no-warmup", "--threads", "8"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    try:
        for _ in range(300):
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)).get("status") == "ok": break
            except Exception: time.sleep(1)
        else: sys.exit("tokenizer server did not start")
        tkw = (
            {"chat_template_kwargs": {"reasoning_effort": "high" if args.think else "low"}} if args.family == "muse"
            else {"chat_template_kwargs": {"reasoning_effort": "high" if args.think else "none"}} if args.family == "inkling"
            else {"chat_template_kwargs": {"enable_thinking": bool(args.think)}} if args.family == "qwen4"
            else {}
        )
        text = post(port, "/apply-template", {"messages": [{"role": "user", "content": args.prompt}], **tkw})["prompt"]
        if args.family == "muse" and not args.think: text += " to=user<|message|>"
        elif args.family == "inkling" and not args.think: text += "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"
        elif FAM[args.family]["think"] and "<think>" not in text: text += "<think>\n\n</think>\n\n"    # Qwen3-8B: thinking off
        elif text.endswith("<think>\n") and not args.think: text += "\n</think>\n\n"                    # Qwen3.6/3.8 templates open a think block; close it unless --think
        ids = post(port, "/tokenize", {"content": text, "add_special": args.family == "muse" and not text.startswith("<|begin_of_text|>"), "parse_special": True})["tokens"]
        tmp = tempfile.mkdtemp(prefix="demo_"); idf = os.path.join(tmp, "prompt.ids"); open(idf, "w").write("\n".join(map(str, ids)))
        print(f"prompt: {len(ids)} tokens\n")
        res = {}
        for name, spec in (("plain", False), ("speculative", True)):
            out, tps, tpc = run_engine(args, idf, spec, os.path.join(tmp, name + ".out"))
            stops = FAM[args.family]["stops"]; cut = next((i for i, t in enumerate(out) if t in stops), len(out)); out = out[:cut]
            res[name] = (out, tps, tpc, post(port, "/detokenize", {"tokens": out})["content"])
        o_p, o_s = res["plain"], res["speculative"]
        disp = o_s[3]
        if (args.family == "muse" and args.think) or args.family == "inkling":
            from importlib import import_module
            top = __package__.rpartition(".")[0]
            mod = import_module(f"{top}.server.output" if top else "server.output")
            mp = mod.MuseOutputParser(False) if args.family == "muse" else mod.InklingOutputParser(not args.think)
            segs = mp.feed(disp, final=True)
            r_txt = "".join(t for k, t in segs if k == "reasoning")
            c_txt = "".join(t for k, t in segs if k == "content")
            disp = (f"<think>\n{r_txt}\n</think>\n\n" if r_txt else "") + c_txt
        print("=" * 30, "generated text (speculative run)", "=" * 30); print(disp); print("=" * 94)
        print(f"plain        : {o_p[1]:7.1f} tokens/s")
        print(f"speculative  : {o_s[1]:7.1f} tokens/s  (x{o_s[1] / o_p[1]:.2f}, {o_s[2]:.2f} tokens/cycle)")
        same = o_p[0] == o_s[0]
        print(f"outputs identical ({len(o_p[0])} tokens): {'YES' if same else 'NO'}")
        sys.exit(0 if same else 2)
    finally:
        srv.send_signal(signal.SIGTERM)
        try: srv.wait(10)
        except Exception: srv.kill()

if __name__ == "__main__":
    main()
