"""Pack the release wheel: prebuilt engine binaries + the Python launcher and server as the `gguflash` package (standard library only).

    python3 dev/tools/build_wheel.py --cu12 build/cu12/gguflash [--cu13 build/cu13/gguflash] [--llama-server PATH] [-o dist]

Writes dist/gguflash-<version>-py3-none-linux_x86_64.whl; `make wheel` then runs `auditwheel repair` on it, which checks the external
libraries, grafts the ones manylinux does not allow (libgomp) and sets the manylinux tag.  See docs/package.md.

Layout inside the wheel (site-packages/):
    gguflash/__init__.py, __main__.py        package + `python -m gguflash`
    gguflash/install/, gguflash/server/      the launcher and the HTTP front end (copied from install/ and server/)
    gguflash/bin/cu12/gguflash               CUDA 12 build, RUNPATH $ORIGIN/../../../nvidia/cublas/lib  (nvidia-cublas-cu12)
    gguflash/bin/cu13/gguflash               CUDA 13 build, RUNPATH $ORIGIN/../../../nvidia/cu13/lib    (nvidia-cublas, extra [cu13])
    gguflash/bin/llama-server                CPU-only llama.cpp server, the tokenizer / chat-template sidecar
"""
import argparse, base64, hashlib, io, os, re, stat, sys, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NAME = "gguflash"
REQUIRES_PYTHON = ">=3.9"
REQUIRES = ["numpy>=1.21", "huggingface_hub>=0.24", "nvidia-cublas-cu12>=12.5"]     # 12.5: first cuBLAS with cublasGemmGroupedBatchedEx
EXTRAS = {"cu13": ["nvidia-cublas>=13.0"], "vision": ["Pillow>=9.1"]}
REPO_URL = "https://github.com/chi2liu/gguflash"
SUMMARY = "Up to 7.7x faster than llama.cpp on the same GGUF files: lossless speculative decoding for NVIDIA GPUs, byte-identical output"

def version():
    m = re.search(r'^__version__ = "([^"]+)"', open(os.path.join(ROOT, "install", "launcher.py")).read(), re.M)
    return m.group(1)

def metadata(ver):
    lines = ["Metadata-Version: 2.4", f"Name: {NAME}", f"Version: {ver}", f"Summary: {SUMMARY}", "License-Expression: Apache-2.0",
             "License-File: LICENSE", "License-File: THIRD_PARTY_NOTICES", f"Requires-Python: {REQUIRES_PYTHON}",
             "Classifier: Operating System :: POSIX :: Linux", "Classifier: Environment :: GPU :: NVIDIA CUDA",
             "Classifier: Programming Language :: Python :: 3", "Classifier: Topic :: Scientific/Engineering :: Artificial Intelligence"]
    lines += [f"Requires-Dist: {r}" for r in REQUIRES]
    for extra, reqs in EXTRAS.items():
        lines.append(f"Provides-Extra: {extra}")
        lines += [f'Requires-Dist: {r}; extra == "{extra}"' for r in reqs]
    lines.append("Description-Content-Type: text/markdown")
    lines.append(f"Project-URL: Repository, {REPO_URL}")
    lines.append(f"Project-URL: Issues, {REPO_URL}/issues")
    lines.append(f"Project-URL: Documentation, {REPO_URL}/blob/main/docs/README.md")
    return "\n".join(lines) + "\n\n" + long_description(REPO_URL)

def long_description(repo_url):
    """README for PyPI: absolute links, and the raster banner (PyPI renders neither SVG nor relative paths)."""
    md = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    raw = repo_url.replace("https://github.com/", "https://raw.githubusercontent.com/") + "/main/"
    blob = repo_url + "/blob/main/"
    md = md.replace("docs/assets/banner.svg", "docs/assets/banner.png")
    md = re.sub(r"!\[[^\]]*\]\(docs/assets/[^)]+\.svg\)\n*", "", md)

    def repl(m):
        bang, text, url = m.group(1), m.group(2), m.group(3)
        if url.startswith(("http://", "https://", "#", "mailto:")):
            return m.group(0)
        return f"{bang}[{text}]({(raw if bang else blob)}{url})"   # images need raw bytes, links a rendered page

    return re.sub(r"(!?)\[([^\]]*)\]\(([^)]+)\)", repl, md)

class Wheel:
    def __init__(self, path):
        self.z = zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9); self.record = []
    def add(self, arc, data, executable=False):
        info = zipfile.ZipInfo(arc, date_time=(2026, 1, 1, 0, 0, 0))             # fixed time stamps: the same inputs give the same wheel
        info.external_attr = ((0o755 if executable else 0o644) | stat.S_IFREG) << 16; info.compress_type = zipfile.ZIP_DEFLATED
        self.z.writestr(info, data)
        h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        self.record.append(f"{arc},sha256={h},{len(data)}")
    def close(self, record_arc):
        self.record.append(f"{record_arc},,")
        info = zipfile.ZipInfo(record_arc, date_time=(2026, 1, 1, 0, 0, 0)); info.external_attr = (0o644 | stat.S_IFREG) << 16
        self.z.writestr(info, "\n".join(self.record) + "\n"); self.z.close()

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cu12", required=True, help="CUDA 12 fat binary (make ARCH=cu12)")
    ap.add_argument("--cu13", help="CUDA 13 fat binary (make ARCH=cu13)")
    ap.add_argument("--llama-server", help="CPU-only llama-server to bundle as the tokenizer sidecar")
    ap.add_argument("-o", "--out", default=os.path.join(ROOT, "dist"))
    a = ap.parse_args()
    ver = version(); os.makedirs(a.out, exist_ok=True)
    tag = "py3-none-linux_x86_64"; out = os.path.join(a.out, f"{NAME}-{ver}-{tag}.whl"); di = f"{NAME}-{ver}.dist-info"
    w = Wheel(out)
    w.add(f"{NAME}/__init__.py", f'"""GGUFlash: lossless speculative decoding for GGUF models on NVIDIA GPUs."""\n__version__ = "{ver}"\n'.encode())
    w.add(f"{NAME}/__main__.py", b"import sys\nfrom .install.launcher import main\nsys.exit(main())\n")
    for pkg in ("install", "server"):
        for f in sorted(os.listdir(os.path.join(ROOT, pkg))):
            if f.endswith(".py"): w.add(f"{NAME}/{pkg}/{f}", open(os.path.join(ROOT, pkg, f), "rb").read())
    for build, path in (("cu12", a.cu12), ("cu13", a.cu13)):
        if path: w.add(f"{NAME}/bin/{build}/gguflash", open(path, "rb").read(), executable=True)
    if a.llama_server: w.add(f"{NAME}/bin/llama-server", open(a.llama_server, "rb").read(), executable=True)
    w.add(f"{di}/METADATA", metadata(ver).encode())
    w.add(f"{di}/WHEEL", f"Wheel-Version: 1.0\nGenerator: gguflash-build-wheel\nRoot-Is-Purelib: false\nTag: {tag}\n".encode())
    w.add(f"{di}/entry_points.txt", f"[console_scripts]\n{NAME} = {NAME}.install.launcher:main\n".encode())
    for lic in ("LICENSE", "THIRD_PARTY_NOTICES"):
        w.add(f"{di}/licenses/{lic}", open(os.path.join(ROOT, lic), "rb").read())
    w.close(f"{di}/RECORD")
    print(out, f"{os.path.getsize(out) / 1e6:.1f} MB")

if __name__ == "__main__":
    sys.exit(main())
