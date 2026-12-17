#!/bin/bash
# Prefill gate for the qwen35moe family: NEW vs REF binary on every benchmark prompt that reaches the large-batch prefill (>= 128 tokens)
# plus long prompts (945 .. 11K tokens); greedy and sampled, plain and speculative, 192 tokens.  Then prefill speed (best of 3).
#   GF_DATA=... GF_NEW=./gguflash GF_REF=./gguflash_previous [GF_GPU=0] [GF_OUT=dir] dev/tests/engine/prefill_gate.sh [eq|speed|all] [VAR=value ...]
# Extra VAR=value arguments are set for the NEW binary only (for example GGUFLASH_FGEMM=0).
set -u
MODE=${1:-all}; shift || true
D=${GF_DATA:?set GF_DATA}; NEW=${GF_NEW:?set GF_NEW}; REF=${GF_REF:?set GF_REF}; OUT=${GF_OUT:-${TMPDIR:-/tmp}/gf_prefill_gate}; export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}
mkdir -p "$OUT"; cd "$D"
M=models36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; DF=dflash_run/draft36; L=$OUT/l_long.txt; fail=0
if [ "$MODE" != speed ]; then
  : > $L
  for s in mt he gsm; do while read f; do [ $(wc -l < $f) -ge 128 ] && echo $f >> $L; done < bench_data/list36_$s.txt; done
  for p in q36_m2 q36_m4 q36_long q36_p6000 q27_xl; do echo $PWD/${p}_ids.txt >> $L; done
  n=$(wc -l < $L); echo "prompts: $n"
  for SA in "" "--temp 0.7 --top-p 0.95 --seed 5"; do
    tag=$([ -z "$SA" ] && echo greedy || echo sampled)
    for md in plain dflash; do extra=""; [ $md = dflash ] && extra="--df $DF"
      $REF -m $M --mode $md $extra --list $L -n 192 --ctx 12288 $SA -o $OUT/ref_${md}_$tag > $OUT/ref_${md}_$tag.log 2>&1
      env "$@" $NEW -m $M --mode $md $extra --list $L -n 192 --ctx 12288 $SA -o $OUT/new_${md}_$tag > $OUT/new_${md}_$tag.log 2>&1
    done
    a=0; b=0; c=0
    for i in $(seq 0 $((n-1))); do
      cmp -s $OUT/new_plain_$tag.$i $OUT/ref_plain_$tag.$i && a=$((a+1)); cmp -s $OUT/new_dflash_$tag.$i $OUT/ref_dflash_$tag.$i && b=$((b+1))
      cmp -s $OUT/new_plain_$tag.$i $OUT/new_dflash_$tag.$i && c=$((c+1)); done
    for r in "new plain == ref plain:$a" "new spec == ref spec:$b" "new spec == new plain:$c"; do v=${r##*:}
      if [ $v = $n ]; then echo "PASS $tag ${r%%:*} $v/$n"; else echo "FAIL $tag ${r%%:*} $v/$n"; fail=$((fail+1)); fi; done
  done
fi
if [ "$MODE" != eq ]; then
  for B in REF NEW; do bin=$([ $B = REF ] && echo $REF || echo $NEW); out=""
    for p in q36_m2 q36_m4 q36_long q36_p6000 q27_xl; do nt=$(wc -l < ${p}_ids.txt)
      if [ $B = NEW ]; then r=$(env "$@" $bin -m $M --ids ${p}_ids.txt -n 2 --ctx 16384 --rep 3 2>&1 | grep "^run" | sed "s/.*= \([0-9.]*\) tok\/s.*decode.*/\1/" | sort -n | tail -1)
      else r=$($bin -m $M --ids ${p}_ids.txt -n 2 --ctx 16384 --rep 3 2>&1 | grep "^run" | sed "s/.*= \([0-9.]*\) tok\/s.*decode.*/\1/" | sort -n | tail -1); fi
      out="$out $nt:$r"; done
    echo "prefill tok/s $B:$out"; done
fi
echo "TOTAL fail=$fail"; [ $fail -eq 0 ]
