#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
M=models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
echo "== short prompts teacher-forced vs llama.cpp (4 prompts, previously 190/192, 189/192, 191/192, 191/192)"
for p in r_prose r_code c_chat c_math; do echo -n "$p: "; "$GF_BIN" -m $M --ids q36_${p}_ids.txt --check q36ref_${p}.txt --ctx 1024 2>&1 | grep -E "CHECK" ; done
echo "== decode speed (prose, 256 tok, 3 runs; was ~331)"; "$GF_BIN" -m $M --ids q36_r_prose_ids.txt -n 256 --ctx 1024 --rep 3 2>&1 | grep -E "^run 2" | sed 's/.*decode/decode/'
echo "== greedy dflash == plain on 20 MT-Bench + 20 HumanEval prompts"
for s in mt he; do head -20 bench_data/list36_$s.txt > ${TMPDIR:-/tmp}/gf_r36_$s.txt
  "$GF_BIN" -m $M --mode plain --list ${TMPDIR:-/tmp}/gf_r36_$s.txt -n 256 --ctx 2048 -o ${TMPDIR:-/tmp}/gf_r36p_$s >/dev/null 2>&1
  "$GF_BIN" -m $M --mode dflash --df dflash_run/draft36 --list ${TMPDIR:-/tmp}/gf_r36_$s.txt -n 256 --ctx 2048 -o ${TMPDIR:-/tmp}/gf_r36d_$s >/dev/null 2>&1
  n=0; same=0; for i in $(seq 0 19); do n=$((n+1)); cmp -s ${TMPDIR:-/tmp}/gf_r36p_$s.$i ${TMPDIR:-/tmp}/gf_r36d_$s.$i && same=$((same+1)); done; echo "$s identical $same/$n"; done
echo "== 27B / 8B regression (plain decode, was ~111 / ~328)"
"$GF_BIN" -m models27/Qwen3.8-27B-UD-Q4_K_M.gguf --ids bench_data/ids/mt_000_ids.txt --ctx 2048 -n 256 --rep 2 2>&1 | grep "^run 1" | sed 's/.*decode/27B decode/'
"$GF_BIN" -m models/Qwen3-8B-Q4_K_M.gguf --ids bench_data/ids8/mt_000_ids.txt --ctx 2048 -n 256 --rep 2 2>&1 | grep "^run 1" | sed 's/.*decode/8B decode/'
echo REG_DONE
