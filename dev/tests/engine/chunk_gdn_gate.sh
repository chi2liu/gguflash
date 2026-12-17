#!/bin/bash
# Chunked GDN prefill (default on): new-binary invariants and a side-by-side with the sequential kernel (GGUFLASH_GDN_CHUNK=0) of the same binary.
#   GF_DATA=... GF_NEW=./gguflash [GF_GPU=0] [GF_OUT=dir] dev/tests/engine/chunk_gdn_gate.sh [27|36 ...]
set -u
FAMS=${*:-"27 36"}; D=${GF_DATA:?}; B=${GF_NEW:?}; OUT=${GF_OUT:-${TMPDIR:-/tmp}/gf_cgdn}; export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}; mkdir -p $OUT; cd $D
declare -A MODEL=( [27]=models27/Qwen3.8-27B-UD-Q4_K_M.gguf [36]=models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf ); declare -A DRAFT=( [27]=dflash_run/draft27 [36]=dflash_run/draft36 ); declare -A LIST=( [27]=list [36]=list36 )
declare -A LONG=( [27]="q27_long_ids.txt:4096 q27_xl_ids.txt:16384 q27_xxl_ids.txt:32768" [36]="q36_m2_ids.txt:4096 q36_m4_ids.txt:4096 q36_long_ids.txt:4096 q36_p6000_ids.txt:8192" )
declare -A CHK=( [27]="q27_m1_ids.txt:q27ref_m1.txt q27_m2_ids.txt:q27ref_m2.txt q27_m4_ids.txt:q27ref_m4.txt q27_long_ids.txt:q27ref_long.txt q27_xl_ids.txt:q27ref_xl.txt q27_xxl_ids.txt:q27ref_xxl.txt" [36]="q36_m2_ids.txt:q36ref_m2.txt q36_m4_ids.txt:q36ref_m4.txt q36_long_ids.txt:q36ref_long.txt" )
fail=0; rep() { if [ "$2" = "$3" ]; then echo "PASS $1 ($2/$3)"; else echo "FAIL $1 ($2/$3)"; fail=$((fail+1)); fi; }
for F in $FAMS; do M=${MODEL[$F]}; L=$OUT/l$F.txt; : > $L
  for s in mt he gsm; do while read f; do [ $(wc -l < $f) -ge 128 ] && echo $f >> $L; done < bench_data/${LIST[$F]}_$s.txt; done
  for lp in ${LONG[$F]}; do echo $PWD/${lp%%:*} >> $L; done; n=$(wc -l < $L)
  for sa in "g:" "s:--temp 0.7 --top-p 0.95 --seed 5"; do t=${sa%%:*}; a=${sa#*:}
    $B -m $M --mode plain --list $L -n 128 --ctx 32768 $a -o $OUT/p$F$t > /dev/null 2>&1; $B -m $M --mode dflash --df ${DRAFT[$F]} --list $L -n 128 --ctx 32768 $a -o $OUT/d$F$t > /dev/null 2>&1
    GGUFLASH_GDN_CHUNK=0 $B -m $M --mode plain --list $L -n 128 --ctx 32768 $a -o $OUT/q$F$t > /dev/null 2>&1
    sp=0; eq=0; for i in $(seq 0 $((n-1))); do cmp -s $OUT/p$F$t.$i $OUT/d$F$t.$i && sp=$((sp+1)); cmp -s $OUT/p$F$t.$i $OUT/q$F$t.$i && eq=$((eq+1)); done
    rep "$F chunked: speculative == plain ($t, >=128-token benchmark prompts + long prompts)" $sp $n; echo "INFO $F chunked plain == sequential plain ($t) $eq/$n (not expected to be bit-identical)"; done
  ft=0; nl=0; for lp in ${LONG[$F]}; do p=${lp%%:*}; c=${lp##*:}; nl=$((nl+1))
    a=$($B -m $M --ids $p -n 1 --ctx $c -o $OUT/f1.0 >/dev/null 2>&1; head -1 $OUT/f1.0); b=$(GGUFLASH_GDN_CHUNK=0 $B -m $M --ids $p -n 1 --ctx $c -o $OUT/f2.0 >/dev/null 2>&1; head -1 $OUT/f2.0); [ "$a" = "$b" ] && ft=$((ft+1)); done
  rep "$F first token of the long prompts, chunked == sequential" $ft $nl
  for cp in ${CHK[$F]}; do p=${cp%%:*}; r=${cp##*:}
    x=$(GGUFLASH_CHECKPF=1 GGUFLASH_GDN_CHUNK=0 $B -m $M --ids $p --check $r --ctx 32768 2>&1 | grep "^CHECK"); y=$(GGUFLASH_CHECKPF=1 $B -m $M --ids $p --check $r --ctx 32768 2>&1 | grep "^CHECK")
    echo "INFO $F check (big prefill) $p: sequential [$x] chunked [$y]"; done
done
echo "TOTAL fail=$fail"; [ $fail -eq 0 ]
