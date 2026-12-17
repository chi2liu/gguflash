#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../.." && pwd)/gguflash}"; export GF_BIN
# Qwen3.6-35B-A3B: plain vs DFlash2 on the first 20 prompts of MT-Bench / HumanEval / GSM8K (36B chat template), 256 new tokens, each prompt 3x; then sampled equality
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
M=models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; D=bench_data; O=${GF_BENCH_OUT:-$PWD/$D}/out36; mkdir -p $O
for s in mt he gsm; do cat $D/list36_$s.txt $D/list36_$s.txt $D/list36_$s.txt > $D/list36x3_$s.txt; done
for s in mt he gsm; do
  "$GF_BIN" -m $M --mode plain  --list $D/list36x3_$s.txt -n 256 --ctx 2048 -o $O/plain_$s > $O/plain_$s.log 2>&1
  "$GF_BIN" -m $M --mode dflash --df dflash_run/draft36 --list $D/list36x3_$s.txt -n 256 --ctx 2048 -o $O/df_$s > $O/df_$s.log 2>&1
  echo done $s
done
# sampled: T=0.7, top-p 0.95, seed 5, first 20 MT-Bench prompts, one run each
head -20 $D/list36_mt.txt > $D/list36s_mt.txt
"$GF_BIN" -m $M --mode plain  --list $D/list36s_mt.txt -n 256 --ctx 2048 --temp 0.7 --top-p 0.95 --seed 5 -o $O/splain_mt > $O/splain_mt.log 2>&1
"$GF_BIN" -m $M --mode dflash --df dflash_run/draft36 --list $D/list36s_mt.txt -n 256 --ctx 2048 --temp 0.7 --top-p 0.95 --seed 5 -o $O/sdf_mt > $O/sdf_mt.log 2>&1
n=0; same=0; for i in $(seq 0 19); do n=$((n+1)); cmp -s $O/splain_mt.$i $O/sdf_mt.$i && same=$((same+1)); done
echo "SAMPLED identical $same/$n"
OUTDIR=$O python3 -I "$HERE/analyze_bench.py" mt he gsm
echo BENCH36_DONE
