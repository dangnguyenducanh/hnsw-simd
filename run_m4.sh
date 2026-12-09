#!/usr/bin/env bash
# M4: the five benchmark runs (SPEC 5), as they were launched. Single-thread timing on core 3, 4-thread timing on cores 4-7.
# Two chains: the 1-thread chain (A) and the 4-thread chain (B). B builds its indexes while A is timing, but waits (--wait-for)
# before it times anything, so the two timings never overlap. Usage:  bash run_m4.sh A   |   bash run_m4.sh B   (start both)
# SKIP_GLOVE=1 reruns only the AG News files (done once: the first AG News pass ran at load 39-80, rerun at load ~15).
# Long jobs: start each with  setsid nohup bash run_m4.sh A > logs/run_m4_A.log 2>&1 &
set -u
PY="env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= $HOME/miniconda3/envs/quant/bin/python"
run() {  # run <cores> <name> <dataset> <mode> <threads> [extra args]
  local cores=$1 name=$2; shift 2
  /usr/bin/time -v -o logs/time_${name}.txt taskset -c "$cores" $PY ann_benchmark.py --dataset "$1" --mode "$2" --threads "$3" "${@:4}" > logs/${name}.log 2>&1
}
mkdir -p logs results
case "${1:-}" in
  A)  # agnews_query_t1 (the headline run) was started by hand with the same command before this script existed
      [ -f results/agnews_query_t1.csv ] || run 3 agnews_query_t1 agnews query 1
      run 3 agnews_batch_t1 agnews batch 1 && touch logs/done_agnews_batch_t1
      [ "${SKIP_GLOVE:-0}" = 1 ] || { run 3 glove_query_t1 glove query 1 && touch logs/done_glove_query_t1; } ;;
  B)  run 4-7 agnews_batch_t4 agnews batch 4 --wait-for logs/done_agnews_batch_t1
      [ "${SKIP_GLOVE:-0}" = 1 ] || run 4-7 glove_batch_t4 glove batch 4 --wait-for logs/done_glove_query_t1 ;;
  *)  echo "usage: bash run_m4.sh A|B"; exit 1 ;;
esac
