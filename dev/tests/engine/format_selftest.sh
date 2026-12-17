#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
echo "== 27B GGUF, all quantization types"
GGUFLASH_SELFTEST_FMT=1 "$GF_BIN" -m models27/Qwen3.8-27B-UD-Q4_K_M.gguf --ids prompt1_ids.txt 2>&1 | grep -E "^--|selftest|rror" | cut -c1-190
echo "== 8B regression"
"$GF_BIN" -m models/Qwen3-8B-Q4_K_M.gguf --ids p_code_ids.txt --check ref_code.txt 2>&1 | tail -1
