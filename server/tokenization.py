# GGUFlash server — part of the OpenAI-compatible HTTP front end (standard library only).
"""Tokenizer / chat-template sidecar: a CPU-only llama-server used for /apply-template, /tokenize, /detokenize; it never touches the GPU."""
import json, socket, subprocess, time, urllib.error, urllib.request, os

class Sidecar:
    def __init__(self, llama_server, model, lib_dir):
        import atexit; atexit.register(self.close)
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LD_LIBRARY_PATH": lib_dir + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
        self.proc = subprocess.Popen([llama_server, "-m", model, "-ngl", "0", "-c", "512", "--port", str(self.port), "--no-warmup", "--threads", "8"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        for _ in range(600):
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)).get("status") == "ok": return
            except Exception: time.sleep(1)
        raise RuntimeError("tokenizer sidecar did not start")
    def post(self, path, d):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(d).encode(), {"Content-Type": "application/json"})
        try: return json.load(urllib.request.urlopen(r, timeout=120))
        except urllib.error.HTTPError as e: raise ValueError(e.read().decode()[:300])
    def close(self):
        p = getattr(self, "proc", None)
        if p is not None and p.poll() is None: p.terminate()
