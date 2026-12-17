#!/bin/bash
# Hugging Face loader gate (dense Qwen3): on-load quantization bit-identical to llama-quantize, speculative == plain with the HF-loaded target,
# and HF -> Q4_K_M decoding identically to the llama-quantized GGUF of the same checkpoint.
#   GF_DATA=... GF_NEW=./gguflash GF_HF=/path/to/Qwen3-8B (BF16 checkpoint) GF_HFREF=/dir with Qwen3-8B-Q4_K_M.gguf and Qwen3-8B-Q8_0.gguf made by llama-quantize from it
#   [GF_GPU=0] [GF_OUT=dir] dev/tests/engine/hf_gate.sh
set -u
D=${GF_DATA:?}; B=${GF_NEW:?}; HF=${GF_HF:?}; REF=${GF_HFREF:?}; OUT=${GF_OUT:-${TMPDIR:-/tmp}/gf_hf}; export CUDA_VISIBLE_DEVICES=${GF_GPU:-0}; mkdir -p $OUT; cd $D
fail=0; rep() { if [ "$2" = "$3" ]; then echo "PASS $1 ($2/$3)"; else echo "FAIL $1 ($2/$3)"; fail=$((fail+1)); fi; }
cnt() { local n=0 ok=0; for i in $(seq 0 $(($3 - 1))); do n=$((n+1)); cmp -s $1.$i $2.$i && ok=$((ok+1)); done; echo "$ok $n"; }
for q in q4km:Q4_K_M q8:Q8_0; do m=${q%%:*}; f=${q##*:}
  echo "== $m"; GGUFLASH_HF_QUANT=$m GGUFLASH_HF_COMPARE=$REF/Qwen3-8B-$f.gguf GGUFLASH_HF_COMPARE_ONLY=1 $B -m $HF --ids q8_m4_ids.txt 2>&1 | grep -iE "identical|compare|tensors" | tail -3
  head -20 bench_data/list8_mt.txt > $OUT/l.txt
  for sa in "g:" "s:--temp 0.7 --top-p 0.95 --seed 5"; do t=${sa%%:*}; a=${sa#*:}
    GGUFLASH_HF_QUANT=$m $B -m $HF --mode plain --list $OUT/l.txt -n 256 --ctx 2048 $a -o $OUT/p$m$t > /dev/null 2>&1
    GGUFLASH_HF_QUANT=$m $B -m $HF --mode dflash --df dflash_run/draft_df --list $OUT/l.txt -n 256 --ctx 2048 $a -o $OUT/d$m$t > $OUT/d$m$t.log 2>&1
    rep "$m HF target: speculative == plain ($t)" $(cnt $OUT/p$m$t $OUT/d$m$t 20); done
done
GGUFLASH_HF_QUANT=q4km $B -m $HF --ids q8_m4_ids.txt -n 128 --ctx 4096 -o $OUT/hf_long.0 > /dev/null 2>&1; $B -m $REF/Qwen3-8B-Q4_K_M.gguf --ids q8_m4_ids.txt -n 128 --ctx 4096 -o $OUT/gg_long.0 > /dev/null 2>&1
cmp -s $OUT/hf_long.0 $OUT/gg_long.0 && rep "HF q4km == llama-quantized GGUF on the 2.1K prompt (big prefill)" 1 1 || rep "HF q4km == llama-quantized GGUF on the 2.1K prompt" 0 1
echo "TOTAL fail=$fail"; [ $fail -eq 0 ]
