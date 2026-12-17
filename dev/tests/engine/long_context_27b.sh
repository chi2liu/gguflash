#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0} PATH=/usr/local/cuda/bin:$PATH
python3 - <<'PY'
ids=open("q27_r_code_ids.txt").read().split()
long=(ids*70)[:2700]
open("q27_long_ids.txt","w").write("\n".join(long))
print("long prompt tokens",len(long))
PY
M=models27/Qwen3.8-27B-UD-Q4_K_M.gguf; DF=$GF_DATA/dflash_run/draft27
nohup ${LLAMA_SERVER:-llama-server} -m $M -ngl 99 -fa on --port 8093 -c 4096 > server27l.log 2>&1 &
pid=$!; for i in $(seq 1 120); do curl -s localhost:8093/health | grep -q ok && break; sleep 1; done
python3 - <<'PY'
import json,urllib.request,time
def post(d):
    r=urllib.request.Request("http://localhost:8093/completion",json.dumps(d).encode(),{"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=900))
ids=list(map(int,open("q27_long_ids.txt").read().split()))
r=post({"prompt":ids,"n_predict":64,"temperature":0,"top_k":1,"return_tokens":True,"cache_prompt":False,"seed":1})
open("q27ref_long.txt","w").write("\n".join(map(str,r["tokens"])))
t=r["timings"]; print("llama.cpp long prompt: prefill %.0f tok/s, decode %.1f tok/s"%(t["prompt_per_second"],t["predicted_per_second"]))
PY
kill $pid; wait $pid 2>/dev/null; sleep 2
echo "== mine: teacher-forced vs llama.cpp on the 2700-token prompt (64 generated)"
"$GF_BIN" -m $M --ids q27_long_ids.txt --check q27ref_long.txt 2>&1 | grep -E "mismatch|CHECK|rror"
"$GF_BIN" -m $M --ids q27_long_ids.txt -n 64 --rep 2 -o l_plain.txt 2>&1 | grep -E "^run 1|BEST" | cut -c1-140
echo "== DFlash2 at long context (draft window path, ctx>2048): lossless check"
"$GF_BIN" -m $M --df $DF --ids q27_long_ids.txt -n 64 --mode dflash --rep 2 --ctx 4096 -o l_df.txt 2>&1 | grep -E "^run 1|rror" | cut -c1-150
cmp -s l_plain.txt l_df.txt && echo "dflash == plain (64/64)" || echo "DFLASH OUTPUT DIFFERS from plain"
