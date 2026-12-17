#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
ls -la "$GF_BIN" 2>/dev/null | cut -c1-70
nohup ${LLAMA_SERVER:-llama-server} -m models27/Qwen3.8-27B-UD-Q4_K_M.gguf -ngl 99 -fa on --port 8095 -c 4096 > server27.log 2>&1 &
echo $! > server27.pid
for i in $(seq 1 120); do curl -s localhost:8095/health | grep -q ok && break; sleep 1; done
python3 -I "$HERE/make_27b_prompts_and_refs.py" 2>&1 | tail -12
kill $(cat server27.pid)
