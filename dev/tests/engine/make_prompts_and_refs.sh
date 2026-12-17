#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}"
export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
nohup ${LLAMA_SERVER:-llama-server} -m models/Qwen3-8B-Q4_K_M.gguf -ngl 99 -fa on --port 8099 -c 8192 > server.log 2>&1 &
echo $! > server.pid
for i in $(seq 1 60); do curl -s localhost:8099/health | grep -q ok && break; sleep 1; done
python3 - <<'PY'
import json,urllib.request
def post(path,d):
    r=urllib.request.Request("http://localhost:8099"+path,json.dumps(d).encode(),{"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=600))
prompts={
 "code": "Write a Python class `LRUCache` with get and put methods in O(1) using an OrderedDict, include type hints and docstrings, then write a pytest test file for it.",
 "prose": "Explain how speculative decoding speeds up large language model inference, and discuss the tradeoffs involved in choosing the draft model size and the number of drafted tokens.",
 "edit": "Here is a function:\n\ndef add_user(db, name, email):\n    db.execute('INSERT INTO users (name, email) VALUES (?, ?)', (name, email))\n    db.commit()\n\nRewrite this function three times: once with logging, once with input validation, and once with retries on failure. Show the full function each time.",
}
for k,p in prompts.items():
    ids=post("/tokenize",{"content":p,"add_special":False})["tokens"]
    open("p_%s_ids.txt"%k,"w").write("\n".join(map(str,ids)))
    r=post("/completion",{"prompt":ids,"n_predict":256,"temperature":0,"top_k":1,"return_tokens":True,"cache_prompt":False,"seed":1})
    open("ref_%s.txt"%k,"w").write("\n".join(map(str,r["tokens"])))
    print(k,"prompt",len(ids),"gen",len(r["tokens"]))
PY
kill $(cat server.pid)
