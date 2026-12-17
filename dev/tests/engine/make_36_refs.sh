#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
nohup ${LLAMA_SERVER:-llama-server} -m models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl 99 -fa on --port 8097 -c 4096 > server36.log 2>&1 &
echo $! > server36.pid
for i in $(seq 1 300); do curl -s localhost:8097/health | grep -q ok && break; sleep 1; done
python3 -I "$HERE/make_36_refs.py" 2>&1 | tail -8
kill $(cat server36.pid)
