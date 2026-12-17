# GGUFlash server — part of the OpenAI-compatible HTTP front end (standard library only).
"""Engine connection: spawns `gguflash --mode serve` and speaks its JSON-lines protocol (GEN / CANCEL / QUIT)."""
import asyncio, json, os, tempfile
from contextlib import asynccontextmanager, nullcontext

from .common import log

class Engine:
    def __init__(self, cmd, env, concurrent=False):
        self.cmd, self.env, self.concurrent = cmd, env, concurrent; self.queues = {}; self.next_id = 1; self.lock = asyncio.Lock(); self.maxctx = 0; self.ready = asyncio.Event()
    async def start(self):
        self.proc = await asyncio.create_subprocess_exec(*self.cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=open(os.path.join(tempfile.gettempdir(), f"gguflash_engine_{os.getpid()}.err"), "w"), env=self.env, limit=1 << 24)
        self.reader = asyncio.create_task(self._read())
        await asyncio.wait_for(self.ready.wait(), 600)
    async def _read(self):
        while True:
            line = await self.proc.stdout.readline()
            if not line: break
            try: e = json.loads(line)
            except Exception: continue
            if e.get("ev") == "ready": self.maxctx = e["maxctx"]; self.info = e; self.ready.set(); continue
            q = self.queues.get(e.get("id"))
            if q is not None: q.put_nowait(e)
        for q in self.queues.values(): q.put_nowait({"ev": "error", "msg": "engine exited"})
    def send(self, line):
        self.proc.stdin.write((line + "\n").encode())
    @asynccontextmanager
    async def request(self, ids, p, cps):
        async with (nullcontext() if self.concurrent else self.lock):     # single engine: one generation at a time (FIFO); lanes engine: requests are multiplexed by the engine
            rid = self.next_id; self.next_id += 1; q = asyncio.Queue(); self.queues[rid] = q
            stops = p["stop_ids"]
            self.send(("GENV" if p.get("images") else "GEN") + f" {rid} {p['max_tokens']} {p['temperature']} {p['top_p']} {p['top_k']} {p['seed']} {len(stops)} {' '.join(map(str, stops))} {len(cps)} {' '.join(map(str, cps))} {len(ids)} {' '.join(map(str, ids))}"
                      + (f" {len(p['images'])} " + " ".join(f"{h} {w} {pth}" for h, w, pth in p["images"]) if p.get("images") else ""))
            await self.proc.stdin.drain()
            state = {"done": False}
            async def events():
                while True:
                    e = await q.get()
                    if e["ev"] in ("done", "error"): state["done"] = True
                    yield e
                    if state["done"]: return
            try:
                yield events()
            finally:
                if not state["done"]:                                   # client went away or we hit a stop string: cancel and drain so the engine is idle for the next request
                    self.send(f"CANCEL {rid}"); await self.proc.stdin.drain()
                    try:
                        while True:
                            e = await asyncio.wait_for(q.get(), 120)
                            if e["ev"] in ("done", "error"): break
                    except asyncio.TimeoutError: log("engine did not acknowledge cancel")
                self.queues.pop(rid, None)
