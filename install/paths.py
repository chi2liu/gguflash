# GGUFlash install — where downloaded models and exported drafts live.
import os

def cache_root():
    base = os.environ.get("GGUFLASH_CACHE") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "gguflash")
    os.makedirs(base, exist_ok=True)
    return base

def draft_dir(repo):
    d = os.path.join(cache_root(), "drafts", repo.replace("/", "--")); os.makedirs(d, exist_ok=True); return d

def engine_binary():
    """Engine binary: $GGUFLASH_BIN, else the bundled build chosen for this driver / GPU (pip install), else ./gguflash next to this checkout."""
    return engine()[0]

def engine(gpu=None):
    """(binary, environment for running it, notes).  `gpu` is the device index the engine will use (default: the first visible GPU)."""
    from . import gpu as G
    if os.environ.get("GGUFLASH_BIN"): return os.environ["GGUFLASH_BIN"], dict(os.environ), []
    if any(G.bundled_binary(b) for b in G.BUILDS):
        info = G.probe(); cc = None
        if gpu is not None and not info["error"]:
            first = str(gpu).split(",")[0]
            cc = next((g[2] for g in info["gpus"] if str(g[0]) == first), None)
        build, binary, libdir, notes = G.choose(info, cc)
        return binary, G.library_env(libdir), notes
    here = os.path.join(G.package_root(), "gguflash")
    if os.path.exists(here): return here, dict(os.environ), []
    raise SystemExit("gguflash: engine binary not found; run `make` in the source checkout or set GGUFLASH_BIN")

def llama_server():
    """Tokenizer / chat-template sidecar: $LLAMA_SERVER, else the CPU llama-server bundled with a pip install, else `llama-server` on PATH."""
    from . import gpu as G
    return os.environ.get("LLAMA_SERVER") or G.bundled_tool("llama-server") or "llama-server"
