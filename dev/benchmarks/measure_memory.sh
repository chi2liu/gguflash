#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../.." && pwd)/gguflash}"; export GF_BIN
# Peak GPU memory (nvidia-smi sampled every 0.3 s) of plain and speculative runs, ctx 2048, one MT-Bench prompt
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
peak() { ( "$@" >/dev/null 2>&1 & p=$!; m=0; while kill -0 $p 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i ${GPU:-7}); [ "$v" -gt "$m" ] && m=$v; sleep 0.3; done; echo $m ); }
P8=bench_data/ids8/mt_000_ids.txt; P27=bench_data/ids/mt_000_ids.txt; P36=$(head -1 bench_data/list36_mt.txt)
echo "8B plain   $(peak "$GF_BIN" -m models/Qwen3-8B-Q4_K_M.gguf --ids $P8 --ctx 2048 -n 256) MiB"
echo "8B spec    $(peak "$GF_BIN" -m models/Qwen3-8B-Q4_K_M.gguf --mode dflash --df dflash_run/draft_df --ids $P8 --ctx 2048 -n 256) MiB"
echo "27B plain  $(peak "$GF_BIN" -m models27/Qwen3.8-27B-UD-Q4_K_M.gguf --ids $P27 --ctx 2048 -n 256) MiB"
echo "27B spec   $(peak "$GF_BIN" -m models27/Qwen3.8-27B-UD-Q4_K_M.gguf --mode dflash --df dflash_run/draft27 --ids $P27 --ctx 2048 -n 256) MiB"
echo "36B plain  $(peak "$GF_BIN" -m models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --ids $P36 --ctx 2048 -n 256) MiB"
echo "36B spec   $(peak "$GF_BIN" -m models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --mode dflash --df dflash_run/draft36 --ids $P36 --ctx 2048 -n 256) MiB"
echo MEM_DONE
