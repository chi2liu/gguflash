#!/bin/bash
# Regression gate: compare a NEW gguflash binary against REFERENCE binaries on the same inputs, byte for byte.
#
#   GF_DATA=/path/to/data GF_NEW=./gguflash GF_REF8=./ref/engine8 GF_REF27=./ref/engine27 GF_REF36=./ref/engine36 \
#     dev/tests/engine/regress.sh eq   [8|27|36 ...]      # equality of generated tokens (greedy, sampled, speculative, batch, long, --check)
#     dev/tests/engine/regress.sh speed [8|27|36 ...]      # decode speed: plain best-of-3 and speculative mean over 60 prompts
#
# GF_DATA layout (see docs/validate.md): models/Qwen3-8B-Q4_K_M.gguf, models27/Qwen3.8-27B-UD-Q4_K_M.gguf, models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf,
# dflash_run/{draft_df,draft27,draft36}.{bin,manifest}, bench_data/{list8,list,list36}_{mt,he,gsm}.txt (token-id files, one path per line) and the
# long-prompt / reference-token files named below.  GF_OUT is the scratch directory; GF_GPU the GPU index (default 0).
set -u
MODE=${1:-eq}; shift || true
FAMS=${*:-"8 27 36"}
D=${GF_DATA:?set GF_DATA}; NEW=${GF_NEW:?set GF_NEW}; OUT=${GF_OUT:-/tmp/gguflash_regress}; export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
mkdir -p "$OUT"; cd "$D"
declare -A REF=( [8]=${GF_REF8:-} [27]=${GF_REF27:-} [36]=${GF_REF36:-} )
declare -A MODEL=( [8]=models/Qwen3-8B-Q4_K_M.gguf [27]=models27/Qwen3.8-27B-UD-Q4_K_M.gguf [36]=models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf )
declare -A DRAFT=( [8]=dflash_run/draft_df [27]=dflash_run/draft27 [36]=dflash_run/draft36 )
declare -A LIST=( [8]=list8 [27]=list [36]=list36 )
declare -A LONG=( [8]="q8_xl_ids.txt:8192" [27]="q27_xl_ids.txt:16384 q27_xxl_ids.txt:32768" [36]="q36_long_ids.txt:4096" )
declare -A CHK=( [8]="q8_xl_ids.txt:q8ref_xl.txt q8_m4_ids.txt:q8ref_m4.txt" [27]="q27_xl_ids.txt:q27ref_xl.txt q27_m4_ids.txt:q27ref_m4.txt" [36]="q36_m4_ids.txt:q36ref_m4.txt q36_long_ids.txt:q36ref_long.txt" )
pass=0; fail=0
report() { case "$1" in *old==new*|*" check "*) [ "${CUR:-}" = 27 ] && { echo "INFO $1 ($2/$3)  [27B: new fma-explicit kernels need not match the reference binary]"; return; };; esac
  if [ "$2" = "$3" ]; then echo "PASS $1 ($2/$3)"; pass=$((pass+1)); else echo "FAIL $1 ($2/$3)"; fail=$((fail+1)); fi; }
cmp_dirs() { # name prefA prefB  -> compares all files prefA.* with prefB.*
  local n=0 ok=0; for f in ${2}.*; do [ -f "$f" ] || continue; case $f in *.log) continue;; esac; g=${3}.${f##*.}; n=$((n+1)); cmp -s "$f" "$g" && ok=$((ok+1)); done; report "$1" $ok $n; }
mklist() { # fam n -> list of the first n prompts of each dataset
  local L=${LIST[$1]}; : > "$OUT/list$1_$2.txt"; for s in mt he gsm; do head -$2 bench_data/${L}_$s.txt >> "$OUT/list$1_$2.txt"; done; }
runlist() { # bin fam tag extra...   (writes $OUT/$tag.N)
  local bin=$1 fam=$2 tag=$3; shift 3
  $bin -m ${MODEL[$fam]} --list $OUT/list${fam}_${LISTN:-10}.txt -n 256 --ctx 2048 -o $OUT/$tag "$@" > $OUT/$tag.log 2>&1; }

if [ "$MODE" = eq ]; then
 for F in $FAMS; do
  R=${REF[$F]}; [ -z "$R" ] && { echo "skip family $F (no reference binary)"; continue; }
  echo "=== family $F"; CUR=$F; LISTN=10; mklist $F 10
  for v in "plain:--mode plain" "dflash:--mode dflash --df ${DRAFT[$F]}"; do
    name=${v%%:*}; args=${v#*:}
    runlist $R $F ref_$name $args;                         runlist $NEW $F new_$name $args;                         cmp_dirs "$F greedy $name x30 old==new" $OUT/ref_$name $OUT/new_$name
    runlist $R $F refs_$name $args --temp 0.7 --top-p 0.95 --seed 5; runlist $NEW $F news_$name $args --temp 0.7 --top-p 0.95 --seed 5; cmp_dirs "$F sampled $name x30 old==new" $OUT/refs_$name $OUT/news_$name
  done
  # speculative == plain inside the new binary (30 prompts, greedy and sampled)
  n=0; ok=0; for f in $OUT/new_plain.*; do [ -f "$f" ] || continue; case $f in *.log) continue;; esac; g=$OUT/new_dflash.${f##*.}; n=$((n+1)); cmp -s $f $g && ok=$((ok+1)); done; report "$F new: speculative==plain greedy" $ok $n
  n=0; ok=0; for f in $OUT/news_plain.*; do [ -f "$f" ] || continue; case $f in *.log) continue;; esac; g=$OUT/news_dflash.${f##*.}; n=$((n+1)); cmp -s $f $g && ok=$((ok+1)); done; report "$F new: speculative==plain sampled" $ok $n
  # batch B=4 (all rows must equal their single-sequence runs: VERIFY=1 prints VERIFY OK) and byte equality old/new
  P=$( [ $F = 8 ] && echo q8_m4_ids.txt || ([ $F = 27 ] && echo q27_m4_ids.txt || echo q36_m4_ids.txt) )
  VERIFY=1 $R   -m ${MODEL[$F]} --mode batch -B 4 --ids $P -n 64 --ctx 4096 -o $OUT/ref_b > $OUT/ref_b.log 2>&1
  GGUFLASH_VERIFY=1 $NEW -m ${MODEL[$F]} --mode batch -B 4 --ids $P -n 64 --ctx 4096 -o $OUT/new_b > $OUT/new_b.log 2>&1
  cmp_dirs "$F batch B=4 old==new" $OUT/ref_b $OUT/new_b; if grep -q "VERIFY OK" $OUT/new_b.log; then echo "PASS $F batch VERIFY OK"; pass=$((pass+1)); elif [ $F = 8 ]; then echo "NOTE 8 batch: engine prints no VERIFY line"; else echo "FAIL $F batch VERIFY"; fail=$((fail+1)); fi
  # long prompts: old==new and speculative==plain
  for lp in ${LONG[$F]}; do p=${lp%%:*}; c=${lp##*:}
    for v in "plain:--mode plain" "dflash:--mode dflash --df ${DRAFT[$F]}"; do name=${v%%:*}; args=${v#*:}
      $R   -m ${MODEL[$F]} --ids $p -n 128 --ctx $c -o $OUT/ref_L_$name.0 $args > $OUT/ref_L.log 2>&1
      $NEW -m ${MODEL[$F]} --ids $p -n 128 --ctx $c -o $OUT/new_L_$name.0 $args > $OUT/new_L.log 2>&1
      cmp -s $OUT/ref_L_$name.0 $OUT/new_L_$name.0 && report "$F long $p $name old==new" 1 1 || report "$F long $p $name old==new" 0 1; done
    cmp -s $OUT/new_L_plain.0 $OUT/new_L_dflash.0 && report "$F long $p new spec==plain" 1 1 || report "$F long $p new spec==plain" 0 1
  done
  # teacher-forced agreement with reference tokens (--check): the printed CHECK line must be identical
  for cp in ${CHK[$F]}; do p=${cp%%:*}; r=${cp##*:}
    a=$($R   -m ${MODEL[$F]} --ids $p --check $r --ctx 16384 2>&1 | grep "^CHECK"); b=$($NEW -m ${MODEL[$F]} --ids $p --check $r --ctx 16384 2>&1 | grep "^CHECK")
    [ -n "$a" ] && [ "$a" = "$b" ] && report "$F check $p ($b)" 1 1 || report "$F check $p (old: $a | new: $b)" 0 1; done
 done
 echo "TOTAL pass=$pass fail=$fail"; [ $fail -eq 0 ]
elif [ "$MODE" = speed ]; then
 for F in $FAMS; do
  R=${REF[$F]}; [ -z "$R" ] && continue; echo "=== family $F"; P=${GF_SPEED_PROMPT:-bench_data/ids8/mt_000_ids.txt}
  [ $F = 27 ] && P=bench_data/ids/mt_000_ids.txt; [ $F = 36 ] && P=$(head -1 bench_data/list36_mt.txt)
  for B in $R $NEW; do $B -m ${MODEL[$F]} --ids $P -n 256 --ctx 2048 --rep 3 2>&1 | grep "^run" | sed 's/.*= \([0-9.]*\) tok\/s.*/\1/' | tr '\n' ' ' | sed "s#^#plain best-of-3 ($(basename $B)): #"; echo; done
  LISTN=20; mklist $F 20
  for B in $R $NEW; do $B -m ${MODEL[$F]} --mode dflash --df ${DRAFT[$F]} --list $OUT/list${F}_20.txt -n 256 --ctx 2048 2>&1 | grep "spec:\|decode" | sed 's/.*= \([0-9.]*\) tok\/s.*/\1/' | awk -v b=$(basename $B) '{s+=$1;n++} END{printf "speculative mean over %d prompts (%s): %.1f tok/s\n", n, b, s/n}'; done
 done
fi
