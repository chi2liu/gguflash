#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../.." && pwd)/gguflash}"; export GF_BIN
# 27B paper benchmark: plain vs DFlash2 over 80 MT-Bench + 80 HumanEval + 80 GSM8K prompts, 256 new tokens, 3 repetitions (each prompt run 3x)
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
M=models27/Qwen3.8-27B-UD-Q4_K_M.gguf; D=bench_data; O=${GF_BENCH_OUT:-$PWD/$D}/out; mkdir -p $O
for s in mt he gsm; do cat $D/list_$s.txt $D/list_$s.txt $D/list_$s.txt > $D/list3_$s.txt; done
for s in mt he gsm; do
  "$GF_BIN" -m $M --mode plain  --list $D/list3_$s.txt -n 256 --ctx 2048 -o $O/plain_$s  > $O/plain_$s.log 2>&1
  "$GF_BIN" -m $M --mode dflash --df dflash_run/draft27 --list $D/list3_$s.txt -n 256 --ctx 2048 -o $O/df_$s > $O/df_$s.log 2>&1
  echo done $s
done
echo BENCH27_DONE
