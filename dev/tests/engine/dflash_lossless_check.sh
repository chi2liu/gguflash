#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
M=models/Qwen3-8B-Q4_K_M.gguf; DF=$GF_DATA/dflash_run/draft_df
for set in c_code_bsearch c_math c_edit c_chat2 c_code_lru c_prose_spec c_chat1 c_summ p_code p_edit p_prose; do
  "$GF_BIN" -m $M --ids ${set}_ids.txt -n 256 --mode plain -o fin_pl_$set.txt >/dev/null 2>&1
  "$GF_BIN" -m $M --df $DF --ids ${set}_ids.txt -n 256 --mode dflash --rep 3 -o fin_df_$set.txt > fin_df_$set.log 2>&1
done
python3 - <<'PY'
def rd(f): return open(f).read().split()
import re
tot=0
for s in "c_code_bsearch c_math c_edit c_chat2 c_code_lru c_prose_spec c_chat1 c_summ p_code p_edit p_prose".split():
    a=rd("fin_pl_%s.txt"%s); b=rd("fin_df_%s.txt"%s); n=0
    for x,y in zip(a,b):
        if x!=y: break
        n+=1
    log=open("fin_df_%s.log"%s).read()
    m=re.findall(r"run 2:.*= ([0-9.]+) tok/s\s+tokens/cycle=([0-9.]+)",log)
    print("%-14s dflash==own plain for %3d/%3d tokens   %s tok/s  tokens/cycle %s"%(s,n,min(len(a),len(b)),m[0][0] if m else "?",m[0][1] if m else "?"))
PY
