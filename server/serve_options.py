# GGUFlash server — command-line options.
"""Command-line options of `python3 -m server` (the front end behind `gguflash serve`)."""
import argparse, os

from .common import STOPS

DESCRIPTION = """OpenAI-compatible HTTP server (streaming SSE) in front of the GGUFlash engine's persistent `--mode serve` process.

  python3 -m server --model Qwen3.8-27B-UD-Q4_K_M.gguf --draft ./drafts/qwen3.8-27b --port 8000

Endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions.
The model family is read from the GGUF (general.architecture) unless --family is given.
"""

def parse(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m server", description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="target model, a .gguf file")
    ap.add_argument("--draft", required=True, help="DFlash draft directory in engine format (see install/export_draft.py); serving without a draft is planned")
    ap.add_argument("--family", choices=list(STOPS), default=None, help="8 = qwen3, 27 = qwen35, 36 = qwen35moe, muse = muse-glimmer, qwen4 = qwen4exp, inkling = inkling2_loop (default: detected from the GGUF)")
    ap.add_argument("--engine", default=os.environ.get("GGUFLASH_BIN", "gguflash"), help="engine binary (default: $GGUFLASH_BIN or `gguflash` on PATH)")
    ap.add_argument("--llama-server", default=os.environ.get("LLAMA_SERVER", "llama-server"),
                    help="llama.cpp llama-server used only as a CPU tokenizer / chat-template sidecar (default: $LLAMA_SERVER or `llama-server` on PATH)")
    ap.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ctx", default="auto", help="'auto' plans the context from free GPU memory, or a number of tokens")
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--cache-mb", type=int, default=6144, help="prefix-cache budget in MiB")
    ap.add_argument("--lanes", default="0", help="concurrent requests batched with speculation: N lanes (1..16), 'auto' = the family's measured cap (8B 2, 27B 4, 35B-A3B 3, Muse-30B 4, Qwen4-35B-A3B 3, Inkling-2-Mini 4); 0 = one request at a time")
    ap.add_argument("--mmproj", default=None, help="vision projector GGUF (qwen35 / qwen35moe / muse-glimmer / qwen4exp / inkling2_loop; enables image_url parts)")
    ap.add_argument("--max-image-pixels", type=int, default=1048576, help="resize budget per image in pixels (1,048,576 = 1,024 image tokens)")
    ap.add_argument("--image-root", default=None, help="directory local image files may be read from (default: data: URLs only)")
    ap.add_argument("--engine-arg", action="append", default=[], help="extra engine flag passed through (repeatable), e.g. --engine-arg=--kv --engine-arg=q8 or --engine-arg=--kv-paged")
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--default-temperature", type=float, default=0.7)
    a = ap.parse_args(argv)
    a.model = os.path.expanduser(a.model)
    if a.lanes != "auto" and not (a.lanes.isdigit() and 0 <= int(a.lanes) <= 16):
        ap.error("--lanes takes 0..16 or auto")
    if a.family is None:
        from importlib import import_module
        top = __package__.rpartition(".")[0]                  # `server` in a checkout, `gguflash.server` in the wheel
        a.family = import_module(f"{top}.install.gguf" if top else "install.gguf").family_of(a.model)
    a.served_model_name = a.served_model_name or os.path.basename(a.model)
    return a
