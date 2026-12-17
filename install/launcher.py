# GGUFlash install — the `gguflash` command-line launcher: serve | run | bench | check.
"""gguflash <command> [options]          (from a source checkout: python3 -m install <command>)

  serve  --model OWNER/REPO:VARIANT | FILE.gguf [--draft auto|PREFIX] [--mmproj FILE|OWNER/REPO:PATTERN] [--host H] [--port P] [...]
         OpenAI-compatible HTTP server (see `gguflash serve --help`)
  run    --model ... --prompt TEXT [-n N]      one prompt, plain vs speculative side by side, with an equality check
  bench  --model ... --list FILE [engine flags] throughput benchmark (engine --list mode)
  check                                        GPU, driver, chosen engine build, cuBLAS and tokenizer; exits non-zero if nothing can run
  check  --model ... --ids FILE --check REF    teacher-forced comparison with reference tokens (engine --check)

--model OWNER/REPO:VARIANT downloads the GGUF into the Hugging Face cache on first use; the matching DFlash draft is downloaded and exported
once into ~/.cache/gguflash (GGUFLASH_CACHE).  Local files never touch the network.  Engine flags: docs/flags.md.
"""
import argparse, os, subprocess, sys
from importlib import import_module

from . import hub, paths

__version__ = "0.1.1"

def _sibling(module):
    """Import server modules both from a source checkout (top-level `server`) and from the wheel (`gguflash.server`)."""
    top = __package__.rpartition(".")[0]
    return import_module(f"{top}.{module}" if top else module)

def _split(argv):
    # allow_abbrev=False: everything this parser does not know goes on to the engine, and with prefix matching on, the engine's
    # own `--mode plain` would be taken for an abbreviated `--model` and replace the model path.
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--model"); ap.add_argument("--draft", default="auto"); ap.add_argument("--revision"); ap.add_argument("--api-key")
    ap.add_argument("--mmproj"); ap.add_argument("--gpu")
    return ap.parse_known_args(argv)

def _engine(gpu=None):
    binary, env, notes = paths.engine(gpu)
    for n in notes: print("gguflash:", n, file=sys.stderr)
    return binary, env

def cmd_serve(argv):
    if not argv or argv[0] in ("-h", "--help"):
        _sibling("server.serve_options").parse(["--help"])
    a, rest = _split(argv)
    if not a.model: sys.exit("serve: --model is required")
    if a.api_key or os.environ.get("GGUFLASH_API_KEY"):
        sys.exit("serve: --api-key / GGUFLASH_API_KEY is planned and not implemented; keep the server on 127.0.0.1 or behind an authenticating proxy")
    gpu = a.gpu if a.gpu is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    binary, env = _engine(gpu)                                   # fail early (old driver, old GPU) before any download
    model = hub.resolve_model(a.model, a.revision)
    draft = hub.resolve_draft(model, a.draft)
    if not draft: sys.exit("serve: this release needs a draft (serving without one is planned)")
    args = ["--model", model, "--draft", draft, "--engine", binary, "--gpu", gpu, *rest]
    if "--llama-server" not in rest: args += ["--llama-server", paths.llama_server()]
    if "--served-model-name" not in rest and not os.path.exists(os.path.expanduser(a.model)): args += ["--served-model-name", a.model]
    if a.mmproj: args += ["--mmproj", hub.resolve_model(a.mmproj, a.revision)]
    os.environ.update(env)                                       # LD_LIBRARY_PATH for the engine process
    import asyncio
    opts = _sibling("server.serve_options").parse(args)
    asyncio.run(_sibling("server.runtime").amain(opts))
    return 0

def cmd_run(argv):
    from . import prompt
    return prompt.main(argv)

def cmd_bench(argv):
    a, rest = _split(argv)
    model = hub.resolve_model(a.model, a.revision)
    binary, env = _engine(a.gpu)
    if a.gpu is not None: env["CUDA_VISIBLE_DEVICES"] = a.gpu
    args = [binary, "-m", model, *rest]
    if a.draft and "--df" not in rest and "--mode" in rest and rest[rest.index("--mode") + 1] != "plain":
        d = hub.resolve_draft(model, a.draft)
        if d: args += ["--df", d]
    return subprocess.call(args, env=env)

def cmd_check(argv):
    a, rest = _split(argv)
    if a.model or rest:                                          # teacher-forced comparison: pass through to the engine
        binary, env = _engine(a.gpu)
        if a.gpu is not None: env["CUDA_VISIBLE_DEVICES"] = a.gpu
        return subprocess.call([binary, "-m", hub.resolve_model(a.model, a.revision), *rest], env=env)
    return environment_report(a.gpu)

def environment_report(gpu=None):
    from . import gpu as G
    ok = True
    print(f"gguflash {__version__}  python {sys.version.split()[0]}  package {G.package_root()}")
    info = G.probe()
    print(f"driver   {info['driver'] or 'unknown'} (supports CUDA {G.cuda_str(info['cuda'])})" if info["cuda"] or info["driver"] else "driver   not found")
    for i, name, cc, mem in info["gpus"]:
        flag = "ok" if cc >= G.MIN_CC else f"unsupported (needs compute capability {G.MIN_CC[0]}.{G.MIN_CC[1]}+)"
        print(f"GPU {i}    {name}, compute capability {cc[0]}.{cc[1]}, {mem / 2**30:.0f} GiB: {flag}")
    for b in G.PREFERENCE:
        exe = G.bundled_binary(b)
        if not exe: print(f"build    {b}: not installed" + ("  (pip install \"gguflash[cu13]\" adds it)" if b == "cu13" else "")); continue
        d = G.cublas_dir(b)
        hint = "  (pip install \"gguflash[cu13]\"; needs a driver >= 580)" if b == "cu13" else "  (pip install nvidia-cublas-cu12)"
        print(f"build    {b}: {exe}\n         cuBLAS {G.cublas_version(b) or '?'} in {d}" if d else f"build    {b}: {exe}\n         unusable: {G.BUILDS[b][1]} not found{hint}")
        if info["cuda"] and info["cuda"] < G.BUILDS[b][0]: print(f"         unusable with this driver: needs a driver >= {G.MIN_DRIVER[b]} (CUDA {G.cuda_str(G.BUILDS[b][0])})")
    if os.environ.get("GGUFLASH_BIN"):
        binary, env, notes = os.environ["GGUFLASH_BIN"], dict(os.environ), []
        print(f"chosen   $GGUFLASH_BIN = {binary}")
    else:
        try:
            cc = None
            if gpu is not None: cc = next((g[2] for g in info["gpus"] if str(g[0]) == str(gpu).split(",")[0]), None)
            if any(G.bundled_binary(b) for b in G.BUILDS):
                build, binary, libdir, notes = G.choose(info, cc); env = G.library_env(libdir)
                print(f"chosen   {build}  ({binary})")
            else:
                binary, env, notes = paths.engine(gpu); print(f"chosen   {binary}")
        except SystemExit as e:
            print(f"chosen   none\nERROR    {str(e).replace('gguflash: ', '')}"); return 1
    for n in notes: print("note    ", n)
    try:                                                         # loads the binary: catches a missing or too-old shared library
        p = subprocess.run([binary], capture_output=True, text=True, env=env, timeout=60)
        if "usage:" in p.stderr: print("engine   starts (shared libraries resolve)")
        else: ok = False; print("ERROR    engine does not start:", (p.stderr or p.stdout).strip()[-400:])
    except OSError as e:
        ok = False; print("ERROR    engine does not start:", e)
    ls = paths.llama_server()
    import shutil
    print(f"tokenizer {shutil.which(ls) or ls}" + ("" if shutil.which(ls) else "  (not found: serve and run need a llama-server; set LLAMA_SERVER)"))
    try:
        import huggingface_hub
        from huggingface_hub import constants
        print(f"hub      huggingface_hub {huggingface_hub.__version__}, models in {constants.HF_HUB_CACHE}")
    except ImportError:
        print("hub      huggingface_hub not installed: only local GGUF files and exported drafts can be used")
    print(f"drafts   {paths.cache_root()}")
    return 0 if ok and not info["error"] and any(g[2] >= G.MIN_CC for g in info["gpus"]) else 1

COMMANDS = {"serve": cmd_serve, "run": cmd_run, "bench": cmd_bench, "check": cmd_check}

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("-V", "--version"):
        print(f"gguflash {__version__}"); return 0
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__); return 0 if argv and argv[0] in ("-h", "--help") else 2
    return COMMANDS[argv[0]](argv[1:])

if __name__ == "__main__":
    sys.exit(main())
