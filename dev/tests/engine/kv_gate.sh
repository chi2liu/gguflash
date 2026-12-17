#!/bin/bash
# KV-cache gate: the same binary with and without KV options (default: --kv-paged) must produce byte-identical outputs.
#   GF_DATA=... GF_NEW=./gguflash [GF_GPU=0] [GF_OUT=dir] [GF_KVOPT="--kv-paged --kv-pool-mb 4096"] [GF_KVBASE="--kv q8"] dev/tests/engine/kv_gate.sh [8|27|36 ...]
# Covers: 30 prompts greedy / sampled, plain / speculative; batch B=4 with VERIFY; lanes L=4; long prompts plain / speculative; --check lines.
set -u
FAMS=${*:-"8 27 36"}; D=${GF_DATA:?set GF_DATA}; B=${GF_NEW:?set GF_NEW}; OUT=${GF_OUT:-${TMPDIR:-/tmp}/gf_kv_gate}; OPT=${GF_KVOPT:---kv-paged}; BASE=${GF_KVBASE:-}   # GF_KVBASE: options of the reference run too (e.g. "--kv q8" to compare paged q8 with contiguous q8)
export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}; mkdir -p "$OUT"; cd "$D"
declare -A MODEL=( [8]=models/Qwen3-8B-Q4_K_M.gguf [27]=models27/Qwen3.8-27B-UD-Q4_K_M.gguf [36]=models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf )
declare -A DRAFT=( [8]=dflash_run/draft_df [27]=dflash_run/draft27 [36]=dflash_run/draft36 )
declare -A LIST=( [8]=list8 [27]=list [36]=list36 )
declare -A LONG=( [8]="q8_xl_ids.txt:8192" [27]="q27_xl_ids.txt:16384 q27_xxl_ids.txt:32768" [36]="q36_long_ids.txt:4096" )
declare -A CHK=( [8]="q8_xl_ids.txt:q8ref_xl.txt q8_m4_ids.txt:q8ref_m4.txt" [27]="q27_xl_ids.txt:q27ref_xl.txt q27_m4_ids.txt:q27ref_m4.txt" [36]="q36_m4_ids.txt:q36ref_m4.txt q36_long_ids.txt:q36ref_long.txt" )
declare -A M4=( [8]=q8_m4_ids.txt [27]=q27_m4_ids.txt [36]=q36_m4_ids.txt )
pass=0; fail=0
rep() { if [ "$2" = "$3" ]; then echo "PASS $1 ($2/$3)"; pass=$((pass+1)); else echo "FAIL $1 ($2/$3)"; fail=$((fail+1)); fi; }
cmpd() { local n=0 ok=0; for f in ${2}.*; do case $f in *.log) continue;; esac; [ -f "$f" ] || continue; n=$((n+1)); cmp -s "$f" "${3}.${f##*.}" && ok=$((ok+1)); done; rep "$1" $ok $n; }
for F in $FAMS; do
  M=${MODEL[$F]}; DF=${DRAFT[$F]}; L=$OUT/l$F.txt; : > $L; for s in mt he gsm; do head -10 bench_data/${LIST[$F]}_$s.txt >> $L; done
  rm -f $OUT/c_$F* $OUT/p_$F*; echo "=== family $F ($OPT)"
  for v in "plain:--mode plain" "dflash:--mode dflash --df $DF"; do n=${v%%:*}; a=${v#*:}
    for sm in "g:" "s:--temp 0.7 --top-p 0.95 --seed 5"; do t=${sm%%:*}; sa=${sm#*:}
      $B $BASE -m $M $a --list $L -n 256 --ctx 2048 $sa -o $OUT/c_$F$n$t > $OUT/c_$F$n$t.log 2>&1
      $B $BASE -m $M $a --list $L -n 256 --ctx 2048 $sa $OPT -o $OUT/p_$F$n$t > $OUT/p_$F$n$t.log 2>&1
      cmpd "$F $n $t x30" $OUT/c_$F$n$t $OUT/p_$F$n$t; done; done
  GGUFLASH_VERIFY=1 $B $BASE -m $M --mode batch -B 4 --ids ${M4[$F]} -n 64 --ctx 4096 -o $OUT/c_${F}b > $OUT/c_${F}b.log 2>&1
  GGUFLASH_VERIFY=1 $B $BASE -m $M --mode batch -B 4 --ids ${M4[$F]} -n 64 --ctx 4096 $OPT -o $OUT/p_${F}b > $OUT/p_${F}b.log 2>&1
  cmpd "$F batch B=4" $OUT/c_${F}b $OUT/p_${F}b; [ $F != 8 ] && { grep -q "VERIFY OK" $OUT/p_${F}b.log && rep "$F batch VERIFY" 1 1 || rep "$F batch VERIFY" 0 1; }
  $B $BASE -m $M --mode lanes -B 4 --df $DF --list $L -n 256 --ctx 2048 -o $OUT/c_${F}l > $OUT/c_${F}l.log 2>&1
  $B $BASE -m $M --mode lanes -B 4 --df $DF --list $L -n 256 --ctx 2048 $OPT -o $OUT/p_${F}l > $OUT/p_${F}l.log 2>&1
  cmpd "$F lanes L=4 x30" $OUT/c_${F}l $OUT/p_${F}l
  for lp in ${LONG[$F]}; do p=${lp%%:*}; c=${lp##*:}
    for v in "plain:--mode plain" "dflash:--mode dflash --df $DF"; do n=${v%%:*}; a=${v#*:}
      $B $BASE -m $M $a --ids $p -n 128 --ctx $c -o $OUT/c_L.0 > /dev/null 2>&1; $B $BASE -m $M $a --ids $p -n 128 --ctx $c $OPT -o $OUT/p_L.0 > $OUT/p_L.log 2>&1
      cmp -s $OUT/c_L.0 $OUT/p_L.0 && rep "$F long $p $n" 1 1 || rep "$F long $p $n" 0 1; done; done
  for cp in ${CHK[$F]}; do p=${cp%%:*}; r=${cp##*:}
    x=$($B $BASE -m $M --ids $p --check $r --ctx 16384 2>&1 | grep "^CHECK"); y=$($B $BASE -m $M --ids $p --check $r --ctx 16384 $OPT 2>&1 | grep "^CHECK")
    [ -n "$x" ] && [ "$x" = "$y" ] && rep "$F check $p ($y)" 1 1 || rep "$F check $p ($x | $y)" 0 1; done
done
echo "TOTAL pass=$pass fail=$fail"; [ $fail -eq 0 ]
