#!/bin/bash
# Needs: GF_DATA (data directory, see docs/VALIDATE.md), GF_BIN (path of the gguflash binary, default ./gguflash in the repo root), optional GF_GPU.
HERE=$(cd "$(dirname "$0")" && pwd); : "${GF_BIN:=$(cd "$HERE/../../.." && pwd)/gguflash}"; export GF_BIN
cd "${GF_DATA:?set GF_DATA to the data directory}" && export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
M8=models/Qwen3-8B-Q4_K_M.gguf; M=models27/Qwen3.8-27B-UD-Q4_K_M.gguf; D=models/Qwen3-0.6B-Q4_K_M.gguf; DF8=$GF_DATA/dflash_run/draft_df; DF=$GF_DATA/dflash_run/draft27
echo "== 8B regression (teacher-forced vs llama.cpp; spec == plain)"
for p in code edit prose; do printf "8B $p: "; "$GF_BIN" -m $M8 --ids p_${p}_ids.txt --check ref_$p.txt 2>&1 | grep CHECK; done
"$GF_BIN" -m $M8 --ids c_edit_ids.txt -n 192 --mode plain -o r8_pl.txt >/dev/null 2>&1
"$GF_BIN" -m $M8 --df $DF8 --ids c_edit_ids.txt -n 192 --mode dflash -o r8_df.txt >/dev/null 2>&1; cmp -s r8_pl.txt r8_df.txt && echo "8B dflash == plain" || echo "8B DFLASH DIFFERS"
echo "== 27B regression"
for p in r_code r_edit c_bsearch c_math; do printf "27B $p: "; "$GF_BIN" -m $M --ids q27_${p}_ids.txt --check q27ref_$p.txt 2>&1 | grep CHECK; done
for p in c_chat2 r_edit; do
  "$GF_BIN" -m $M --ids q27_${p}_ids.txt -n 192 -o r27_pl.txt >/dev/null 2>&1
  "$GF_BIN" -m $M --df $DF --ids q27_${p}_ids.txt -n 192 --mode dflash --rep 2 -o r27_df.txt 2>&1 | grep -E "^run 1" | cut -c1-110 | tr '\n' ' '
  cmp -s r27_pl.txt r27_df.txt && echo " [$p] dflash == plain" || echo " [$p] DFLASH DIFFERS"
done
echo "== long contexts vs llama.cpp (teacher-forced)"
for n in "m4 4096" "xl 12288" "xxl 32768"; do set -- $n; printf "$1: "; "$GF_BIN" -m $M --ids q27_$1_ids.txt --ctx $2 --check q27ref_$1.txt 2>&1 | grep -E "CHECK"; done
echo "== DFlash2 at 30K (lossless + speed)"
"$GF_BIN" -m $M --ids q27_xxl_ids.txt -n 48 --ctx 32768 --rep 1 -o x_pl.txt 2>&1 | grep -E "^run" | cut -c1-120
"$GF_BIN" -m $M --df $DF --ids q27_xxl_ids.txt -n 48 --mode dflash --ctx 32768 --rep 2 -o x_df.txt 2>&1 | grep -E "^run 1" | cut -c1-140
cmp -s x_pl.txt x_df.txt && echo "30K: dflash == plain" || echo "30K: DFLASH DIFFERS"
