#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
M=models27/Qwen3.8-27B-UD-Q4_K_M.gguf
for B in 1 4; do echo "== B=$B (c_chat1 prompt, verify)"; GGUFLASH_VERIFY=1 "$GF_BIN" -m $M --ids q27_c_chat1_ids.txt -n 96 --ctx 2048 --mode batch -B $B 2>&1 | grep -E "batch B|seq|VERIFY|rror"; done
echo "== B=16 long prompt (m1)"; GGUFLASH_VERIFY=1 "$GF_BIN" -m $M --ids q27_m1_ids.txt -n 64 --ctx 2048 --mode batch -B 16 2>&1 | grep -E "batch B|seq  [05]|seq 15|VERIFY|rror"
