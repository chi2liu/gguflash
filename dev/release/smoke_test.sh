#!/bin/bash
# Install a built wheel into a fresh virtual environment and check that it is usable, on a machine with or without a GPU.
#   dev/release/smoke_test.sh dist/gguflash-*.whl [PYTHON]
# Without a GPU: the package imports, the CLI starts, `gguflash check` reports the missing driver instead of crashing, and
# every shared library each engine needs resolves except the driver itself (libcuda.so.1). With a GPU, `gguflash check`
# must pick an engine and report that it starts.
set -euo pipefail
WHEEL=$1; PYTHON=${2:-python3}
VENV=$(mktemp -d "${TMPDIR:-/tmp}/gguflash-smoke.XXXXXX")
trap 'rm -rf "$VENV"' EXIT

"$PYTHON" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q "$WHEEL[cu13]"
VER=$("$VENV/bin/python" -c "import gguflash; print(gguflash.__version__)")
echo "installed gguflash $VER"
"$VENV/bin/gguflash" --help >/dev/null

SITE=$("$VENV/bin/python" -c "import gguflash, os; print(os.path.dirname(gguflash.__file__))")
for b in cu12 cu13; do
  missing=$(ldd "$SITE/bin/$b/gguflash" | awk '/not found/ {print $1}' | grep -v '^libcuda\.so\.1$' || true)
  if [ -n "$missing" ]; then echo "FAIL: $b engine cannot resolve: $missing"; exit 1; fi
  echo "ok: $b engine resolves all shared libraries (driver aside)"
done
"$SITE/bin/llama-server" --version >/dev/null 2>&1 && echo "ok: tokenizer sidecar starts" || { echo "FAIL: llama-server does not start"; exit 1; }

set +e; out=$("$VENV/bin/gguflash" check 2>&1); rc=$?; set -e
echo "$out" | sed 's/^/  | /'
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  echo "$out" | grep -q "engine   starts" || { echo "FAIL: GPU present but no engine starts"; exit 1; }
  echo "ok: gguflash check found a usable engine"
else
  [ $rc -ne 0 ] && echo "$out" | grep -qi "driver" || { echo "FAIL: without a GPU, gguflash check should report the missing driver"; exit 1; }
  echo "ok: without a GPU, gguflash check reports the missing driver"
fi
echo "SMOKE TEST PASSED"
