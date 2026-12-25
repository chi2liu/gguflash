#!/bin/bash
# Build the release wheel inside pinned pytorch/manylinux2_28-builder images (the same images on a laptop and in CI).
#
#   dev/release/build_wheel.sh [--llama-cpp DIR] [--out DIR] [--jobs N] [--keep-work] [--prune-images]
#
# The CUDA 12.6 and CUDA 13.0 engines are each compiled in their own image; the CPU-only llama-server tokenizer is compiled
# from llama.cpp at LLAMA_CPP_COMMIT; build_wheel.py packs all three and auditwheel tags the result manylinux_2_28_x86_64.
# Everything is compiled under /build inside the container, so no binary can carry a path from the machine that built it.
# Needs: docker, and either --llama-cpp pointing at a llama.cpp source tree or network access to clone it.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
# Images are pinned by digest: a rebuilt tag cannot change the compiler under a release.
IMG_CU12=pytorch/manylinux2_28-builder@sha256:2d4458e8d76070be28ce01abbb0368c977b152945d449a005071bef836714673   # cuda12.6
IMG_CU13=pytorch/manylinux2_28-builder@sha256:a793c119af703f065f29e6cfdc7f107c1190bec9170e0bcd135facdeff82ebdd   # cuda13.0
LLAMA_CPP_REPO=https://github.com/ggml-org/llama.cpp
LLAMA_CPP_COMMIT=20dfac56581d693f902426bcc1bdf1e38a7283ac     # llama.cpp commit with muse-glimmer, qwen4exp and inkling2_loop tokenizer and chat-template support
PLAT=manylinux_2_28_x86_64
PY=/opt/python/cp311-cp311/bin/python

LLAMA_CPP="" ; OUT="$ROOT/dist" ; JOBS=$(nproc) ; KEEP=0 ; PRUNE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --llama-cpp) LLAMA_CPP=$(cd "$2" && pwd); shift 2 ;;
    --out) mkdir -p "$2"; OUT=$(cd "$2" && pwd); shift 2 ;;
    --jobs) JOBS=$2; shift 2 ;;
    --keep-work) KEEP=1; shift ;;
    --prune-images) PRUNE=1; shift ;;   # remove each image after its last use (CI runners cannot hold both, ~25 GB each)
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

WORK=$(mktemp -d "${TMPDIR:-/tmp}/gguflash-wheel.XXXXXX")
# The containers run as the calling user, so everything they write can be removed here (--keep-work leaves it for inspection).
if [ "$KEEP" = 1 ]; then echo "work tree: $WORK"; else trap 'rm -rf "$WORK"' EXIT; fi

echo "== source"
# Only tracked files, as they are in the working tree: what you would commit, without build outputs or local clutter.
(cd "$ROOT" && git ls-files -z --cached --others --exclude-standard | tar --null -T - -cf -) | (mkdir -p "$WORK/src" && tar -xf - -C "$WORK/src")
if [ -n "$LLAMA_CPP" ]; then
  cp -a "$LLAMA_CPP" "$WORK/llama.cpp"
else
  git init -q "$WORK/llama.cpp"
  git -C "$WORK/llama.cpp" fetch -q --depth 1 "$LLAMA_CPP_REPO" "$LLAMA_CPP_COMMIT"
  git -C "$WORK/llama.cpp" checkout -q FETCH_HEAD
fi

run() {   # run IMAGE COMMAND: as the calling user, with the work tree at /build and HOME inside it
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/build/home -e JOBS="$JOBS" -v "$WORK:/build" -w /build/src "$1" bash -lc "mkdir -p /build/home; $2"
}

echo "== CUDA 13.0 engine"
run "$IMG_CU13" 'make -j"$JOBS" ARCH=cu13 CUDA_HOME=/usr/local/cuda-13.0 build/cu13/gguflash'
[ "$PRUNE" = 1 ] && docker rmi "$IMG_CU13" >/dev/null && echo "(removed the CUDA 13.0 image)"
echo "== CUDA 12.6 engine"
run "$IMG_CU12" 'make -j"$JOBS" ARCH=cu12 CUDA_HOME=/usr/local/cuda-12.6 build/cu12/gguflash'
echo "== tokenizer sidecar (CPU-only llama-server)"
run "$IMG_CU12" 'make LLAMA_CPP=/build/llama.cpp llama-server'
echo "== package"
run "$IMG_CU12" "make leakcheck LLAMA_CPP=/build/llama.cpp && \
  $PY dev/tools/build_wheel.py --cu12 build/cu12/gguflash --cu13 build/cu13/gguflash \
      --llama-server build/llama-server/bin/llama-server -o build/wheel && \
  auditwheel repair --plat $PLAT --exclude libcublas.so.12 --exclude libcublasLt.so.12 \
      --exclude libcublas.so.13 --exclude libcublasLt.so.13 -w build/dist build/wheel/*.whl"

cp "$WORK"/src/build/dist/*.whl "$OUT"/
ls -l "$OUT"/*.whl
