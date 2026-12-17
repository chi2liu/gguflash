#!/bin/bash
# --kv q8 quality: speculative == plain with the int8 cache (60 prompts, greedy), teacher-forced agreement with llama.cpp (f16 vs q8 side by side),
# how many free-running greedy outputs equal the f16 ones (informational: they diverge at near-ties), and mean decode speed.
#   GF_DATA=... GF_NEW=./gguflash [GF_GPU=0] [GF_OUT=dir] dev/tests/engine/kv_q8_quality.sh [8|27|36 ...]
set -u
FAMS=${*:-"8 27 36"}; D=${GF_DATA:?set GF_DATA}; B=${GF_NEW:?set GF_NEW}; OUT=${GF_OUT:-${TMPDIR:-/tmp}/gf_kvq8}
export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}; mkdir -p "$OUT"; cd "$D"
declare -A MODEL=( [8]=models/Qwen3-8B-Q4_K_M.gguf [27]=models27/Qwen3.8-27B-UD-Q4_K_M.gguf [36]=models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf )
declare -A DRAFT=( [8]=dflash_run/draft_df [27]=dflash_run/draft27 [36]=dflash_run/draft36 )
declare -A LIST=( [8]=list8 [27]=list [36]=list36 )
declare -A CHK=( [8]="q8_xl_ids.txt:q8ref_xl.txt q8_m4_ids.txt:q8ref_m4.txt" [27]="q27_xl_ids.txt:q27ref_xl.txt q27_xxl_ids.txt:q27ref_xxl.txt q27_m4_ids.txt:q27ref_m4.txt" [36]="q36_m4_ids.txt:q36ref_m4.txt q36_long_ids.txt:q36ref_long.txt" )
fail=0
mean() { sed -n 's/.*decode [0-9]* tok in [0-9.]*s = \([0-9.]*\) tok\/s.*/\1/p' "$1" | awk '{s+=$1;n++} END{if(n) printf "%.1f", s/n}'; }
for F in $FAMS; do
  M=${MODEL[$F]}; L=$OUT/l$F.txt; : > $L; for s in mt he gsm; do head -20 bench_data/${LIST[$F]}_$s.txt >> $L; done
  $B -m $M --kv q8 --mode plain --list $L -n 256 --ctx 2048 -o $OUT/q_$F > $OUT/q_$F.log 2>&1
  $B -m $M --kv q8 --mode dflash --df ${DRAFT[$F]} --list $L -n 256 --ctx 2048 -o $OUT/qd_$F > $OUT/qd_$F.log 2>&1
  $B -m $M --mode plain --list $L -n 256 --ctx 2048 -o $OUT/f_$F > $OUT/f_$F.log 2>&1
  n=0; sp=0; same=0; for i in $(seq 0 59); do n=$((n+1)); cmp -s $OUT/q_$F.$i $OUT/qd_$F.$i && sp=$((sp+1)); cmp -s $OUT/q_$F.$i $OUT/f_$F.$i && same=$((same+1)); done
  [ $sp = $n ] && echo "PASS $F q8 speculative == q8 plain $sp/$n" || { echo "FAIL $F q8 speculative == q8 plain $sp/$n"; fail=$((fail+1)); }
  echo "INFO $F q8 plain == f16 plain (free-running) $same/$n"
  for cp in ${CHK[$F]}; do p=${cp%%:*}; r=${cp##*:}
    a=$($B -m $M --ids $p --check $r --ctx 32768 2>&1 | grep "^CHECK"); b=$($B -m $M --kv q8 --ids $p --check $r --ctx 32768 2>&1 | grep "^CHECK")
    echo "INFO $F check $p: f16 [$a]  q8 [$b]"; done
  echo "INFO $F plain decode tok/s mean over 60 prompts: f16 $(mean $OUT/f_$F.log)  q8 $(mean $OUT/q_$F.log)"
done
echo "TOTAL fail=$fail"; [ $fail -eq 0 ]
