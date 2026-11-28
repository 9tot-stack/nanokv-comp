#!/bin/bash
cd "$(dirname "$0")"
PY=../.venv-ppl/Scripts/python.exe
run(){ name=$1; shift; echo "=== $name start $(date)"; $PY kv_ppl_eval.py "$@" > $name.log 2>&1; echo "=== $name exit $? $(date)"; }
run ppl_qwen2.5-0.5b_screen40b --model Qwen/Qwen2.5-0.5B --dtype float16 --max-chunks 40 --base-ppl 12.229062787122567 --variants s16_w128,s4hadc_w128,s4_w256 --out ppl_qwen2.5-0.5b_screen40b.json
run ppl_llama3.2-1b_screen40b --model meta-llama/Llama-3.2-1B --dtype float16 --max-chunks 40 --base-ppl 9.293026850972641 --variants s16_w128,s4hadc_w128,s4_w256 --out ppl_llama3.2-1b_screen40b.json
run ppl_qwen2.5-0.5b_s4_w128_full --model Qwen/Qwen2.5-0.5B --dtype float16 --base-ppl 13.070 --variants s4_w128 --out ppl_qwen2.5-0.5b_s4_w128_full.json
run ppl_llama3.2-1b_s4_w128_full --model meta-llama/Llama-3.2-1B --dtype float16 --base-ppl 9.751 --variants s4_w128 --out ppl_llama3.2-1b_s4_w128_full.json
echo ALLDONE
