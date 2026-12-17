#!/bin/bash
# DFlash2 candidate selector (GGUFLASH_SELECTOR=1): speculative output must equal plain decoding (60 prompts greedy, 20 sampled, lanes L=4),
# and the tokens per cycle / speed with and without the selector are printed. Needs <draft prefix>sel.{bin,manifest} (install/export_draft.py --kind selector).
#   GF_DATA=... GF_NEW=./gguflash [GF_DRAFTS=dir with draft27[sel], draft36[sel]] [GF_GPU=0] [GF_OUT=dir] dev/tests/engine/selector_gate.sh [27|36 ...]
set -u
FAMS=${*:-"27 36"}; D=${GF_DATA:?set GF_DATA}; B=${GF_NEW:?set GF_NEW}; DR=${GF_DRAFTS:-$D/dflash_run}; OUT=${GF_OUT:-${TMPDIR:-/tmp}/gf_sel}
export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}; mkdir -p "$OUT"; cd "$D"
declare -A MODEL=( [27]=models27/Qwen3.8-27B-UD-Q4_K_M.gguf [36]=models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf ); declare -A LIST=( [27]=list [36]=list36 )
fail=0
rep() { if [ "$2" = "$3" ]; then echo "PASS $1 ($2/$3)"; else echo "FAIL $1 ($2/$3)"; fail=$((fail+1)); fi; }
cnt() { local n=0 ok=0; for i in $(seq 0 $(($3 - 1))); do n=$((n+1)); cmp -s $1.$i $2.$i && ok=$((ok+1)); done; echo "$ok $n"; }
stat() { sed -n 's/.*= \([0-9.]*\) tok\/s *tokens\/cycle=\([0-9.]*\).*/\1 \2/p' "$1" | awk '{s+=$1;t+=$2;n++} END{if(n) printf "%.1f tok/s, %.2f tokens/cycle", s/n, t/n}'; }
for F in $FAMS; do
  M=${MODEL[$F]}; DF=$DR/draft$F; L=$OUT/l$F.txt; : > $L; for s in mt he gsm; do head -20 bench_data/${LIST[$F]}_$s.txt >> $L; done; head -20 bench_data/${LIST[$F]}_mt.txt > $OUT/s$F.txt
  $B -m $M --mode plain --list $L -n 256 --ctx 2048 -o $OUT/p$F > /dev/null 2>&1
  $B -m $M --mode dflash --df $DF --list $L -n 256 --ctx 2048 -o $OUT/a$F > $OUT/a$F.log 2>&1
  GGUFLASH_SELECTOR=1 $B -m $M --mode dflash --df $DF --list $L -n 256 --ctx 2048 -o $OUT/q$F > $OUT/q$F.log 2>&1
  rep "$F selector spec == plain greedy" $(cnt $OUT/p$F $OUT/q$F 60)
  $B -m $M --mode plain --list $OUT/s$F.txt -n 256 --ctx 2048 --temp 0.7 --top-p 0.95 --seed 5 -o $OUT/ps$F > /dev/null 2>&1
  GGUFLASH_SELECTOR=1 $B -m $M --mode dflash --df $DF --list $OUT/s$F.txt -n 256 --ctx 2048 --temp 0.7 --top-p 0.95 --seed 5 -o $OUT/qs$F > /dev/null 2>&1
  rep "$F selector spec == plain sampled" $(cnt $OUT/ps$F $OUT/qs$F 20)
  GGUFLASH_SELECTOR=1 GGUFLASH_LANE_REF=$OUT/p$F $B -m $M --mode lanes -B 4 --df $DF --list $L -n 256 --ctx 2048 > $OUT/l$F.log 2>&1
  r=$(sed -n 's/LANE_REF identical \([0-9]*\)\/\([0-9]*\)/\1 \2/p' $OUT/l$F.log); rep "$F selector lanes L=4 == plain" ${r:-0 60}
  echo "INFO $F argmax chain: $(stat $OUT/a$F.log); selector chain: $(stat $OUT/q$F.log)"
done
echo "TOTAL fail=$fail"; [ $fail -eq 0 ]
