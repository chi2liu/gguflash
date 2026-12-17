#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../.." && pwd)/gguflash}"; export GF_BIN
# Sampled decoding (T=0.7, top-p 0.95, seed 5): plain vs speculative speed and output equality, first 20 MT-Bench prompts, 256 tokens, 1 run each
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
D=bench_data; O=$D/outs; mkdir -p $O
head -20 $D/list8_mt.txt > ${TMPDIR:-/tmp}/gf_s8.txt; head -20 $D/list_mt.txt > ${TMPDIR:-/tmp}/gf_s27.txt; head -20 $D/list36_mt.txt > ${TMPDIR:-/tmp}/gf_s36.txt
S="--temp 0.7 --top-p 0.95 --seed 5 -n 256 --ctx 2048"
mean() { sed 's/.*= \([0-9.]*\) tok\/s.*/\1/' | awk '{s+=$1;n++} END{printf "%.1f", s/n}'; }
cmp_all() { n=0; same=0; for i in $(seq 0 19); do n=$((n+1)); cmp -s $O/$1.$i $O/$2.$i && same=$((same+1)); done; echo "$same/$n"; }
run() { # tag bin model df list
  p=$(./$2 -m $3 --mode plain --list $5 $S -o $O/$1_plain 2>&1 | grep "decode" | mean)
  d=$(./$2 -m $3 --mode dflash --df $4 --list $5 $S -o $O/$1_df 2>&1 | grep -E "DFlash2 spec|decode" | mean)
  echo "$1 sampled: plain $p spec $d identical $(cmp_all ${1}_plain ${1}_df)"; }
run 8B "$GF_BIN" models/Qwen3-8B-Q4_K_M.gguf dflash_run/draft_df ${TMPDIR:-/tmp}/gf_s8.txt
run 27B "$GF_BIN" models27/Qwen3.8-27B-UD-Q4_K_M.gguf dflash_run/draft27 ${TMPDIR:-/tmp}/gf_s27.txt
run 36B "$GF_BIN" models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf dflash_run/draft36 ${TMPDIR:-/tmp}/gf_s36.txt
echo SAMPLED_DONE
