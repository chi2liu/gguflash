#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
M=models/Qwen3-8B-Q4_K_M.gguf; D=models/Qwen3-0.6B-Q4_K_M.gguf; DF=$GF_DATA/dflash_run/draft_df
echo "== sampled spec output vs sampled plain output (same seed)"
for cfg in "--temp 0.7 --top-p 0.9 --seed 3" "--temp 1.0 --seed 7" "--temp 0.6 --top-k 20 --top-p 0.95 --seed 11"; do
  for p in c_chat1 c_code_bsearch c_edit p_code; do
    "$GF_BIN" -m $M --ids ${p}_ids.txt -n 256 --mode plain $cfg -o sp_pl.txt >/dev/null 2>&1
    "$GF_BIN" -m $M --df $DF --ids ${p}_ids.txt -n 256 --mode dflash $cfg -o sp_df.txt >/dev/null 2>&1
    "$GF_BIN" -m $M --dm $D --ids ${p}_ids.txt -n 256 --mode spec $cfg -o sp_sp.txt >/dev/null 2>&1
    python3 - "$p" "$cfg" <<'PY'
import sys
def rd(f): return open(f).read().split()
a=rd("sp_pl.txt"); b=rd("sp_df.txt"); c=rd("sp_sp.txt")
def same(x,y):
    n=0
    for u,v in zip(x,y):
        if u!=v: break
        n+=1
    return n
print("%-14s %-40s plain==dflash %3d/%d   plain==spec(0.6B) %3d/%d   distinct plain tokens %d"%(sys.argv[1],sys.argv[2],same(a,b),len(a),same(a,c),len(a),len(set(a))))
PY
  done
done
echo "== different seeds give different text"
for sd in 1 2 3; do "$GF_BIN" -m $M --ids c_chat1_ids.txt -n 24 --mode plain --temp 1.0 --seed $sd -o sd_$sd.txt >/dev/null 2>&1; echo "seed $sd: $(head -12 sd_$sd.txt | tr '\n' ' ')"; done
