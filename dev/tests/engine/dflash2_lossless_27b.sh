#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
M=models27/Qwen3.8-27B-UD-Q4_K_M.gguf; DF=$GF_DATA/dflash_run/draft27
for p in c_chat2 c_bsearch; do
  "$GF_BIN" -m $M --ids q27_${p}_ids.txt -n 192 --rep 1 -o s_plain.txt >/dev/null 2>&1
  for i in 1 2; do
    "$GF_BIN" -m $M --df $DF --ids q27_${p}_ids.txt -n 192 --mode dflash --rep 2 -o s_df.txt 2>&1 | grep -E "^run 1" | cut -c1-130 | tr '\n' ' '
    python3 - <<'PY'
a=open("s_plain.txt").read().split(); b=open("s_df.txt").read().split(); n=0
for x,y in zip(a,b):
    if x!=y: break
    n+=1
print("  dflash==plain for %d/%d"%(n,len(a)))
PY
  done
done
