# GGUFlash server — process wiring.
"""Starts the tokenizer sidecar and the engine process, then serves HTTP until SIGINT / SIGTERM."""
import asyncio, os, shutil, signal

from .backend import Engine
from .common import log
from .frontend import Server
from .tokenization import Sidecar

def _which(p):
    q = shutil.which(os.path.expanduser(p)) or os.path.expanduser(p)
    return q

async def amain(a):
    llama = _which(a.llama_server)
    side = Sidecar(llama, a.model, os.path.dirname(llama))
    log("tokenizer sidecar up on port", side.port)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(a.gpu)}
    cmd = [_which(a.engine), "-m", a.model, "--mode", "serve", "--ctx", a.ctx, "--max-ctx", str(a.max_ctx), "--cache-mb", str(a.cache_mb), "--df", os.path.expanduser(a.draft)]
    cmd += a.engine_arg
    if a.mmproj: cmd += ["--mmproj", os.path.expanduser(a.mmproj)]
    lanes = a.lanes != "0"
    if lanes: cmd += ["--lanes", a.lanes]                       # lanes engine: concurrent requests are multiplexed by the engine
    eng = Engine(cmd, env, concurrent=lanes); await eng.start(); log("engine ready: max context", eng.maxctx)
    srv = Server(a, side, eng)
    server = await asyncio.start_server(srv.handle, a.host, a.port, limit=1 << 24)
    log(f"listening on http://{a.host}:{a.port}  (model {a.served_model_name})")
    stop = asyncio.Event(); loop = asyncio.get_running_loop()
    for s in (signal.SIGINT, signal.SIGTERM): loop.add_signal_handler(s, stop.set)
    try: await stop.wait()
    finally:
        server.close()
        try: eng.send("QUIT")
        except Exception: pass
        side.close()
