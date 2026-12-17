#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed -n 8p
M=models27/Qwen3.8-27B-UD-Q4_K_M.gguf; DF=$GF_DATA/dflash_run/draft27
echo "== greedy: plain vs ngram vs DFlash2 (decode tok/s, 191 tokens), identical-to-plain check"
for p in r_code r_prose r_edit c_bsearch c_chat2 c_math c_chat1; do
  "$GF_BIN" -m $M --ids q27_${p}_ids.txt -n 192 --rep 3 -o f_plain.txt 2>&1 | grep -E "BEST" | tr '\n' ' '
  "$GF_BIN" -m $M --df $DF --ids q27_${p}_ids.txt -n 192 --mode dflash --rep 3 -o f_df.txt 2>&1 | grep -E "^run 2" | sed 's/.*= \([0-9.]*\) tok\/s *tokens\/cycle=\([0-9.]*\).*/dflash2 \1 tok\/s (\2 tok\/cycle)/' | tr '\n' ' '
  python3 - $p <<'PY'
import sys
a=open("f_plain.txt").read().split(); b=open("f_df.txt").read().split(); n=0
for x,y in zip(a,b):
    if x!=y: break
    n+=1
print(" %s: dflash==plain %d/%d"%(sys.argv[1],n,len(a)))
PY
done
echo "== sampling (T=0.7, top-p 0.95, seed 5): dflash must equal plain sampling"
for p in c_chat2 c_bsearch r_code; do
  "$GF_BIN" -m $M --ids q27_${p}_ids.txt -n 192 --temp 0.7 --top-p 0.95 --seed 5 --rep 2 -o g_plain.txt 2>&1 | grep -E "BEST" | tr '\n' ' '
  "$GF_BIN" -m $M --df $DF --ids q27_${p}_ids.txt -n 192 --mode dflash --temp 0.7 --top-p 0.95 --seed 5 --rep 2 -o g_df.txt 2>&1 | grep -E "^run 1" | sed 's/.*= \([0-9.]*\) tok\/s *tokens\/cycle=\([0-9.]*\).*/dflash2 \1 tok\/s (\2 tok\/cycle)/' | tr '\n' ' '
  cmp -s g_plain.txt g_df.txt && echo " $p: sampled dflash == sampled plain (byte-identical)" || echo " $p: SAMPLED OUTPUTS DIFFER"
done
