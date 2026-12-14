#!/bin/bash
# Final Jetson analyses of the chosen model (2026-12-13), one after the other, through the memory guard:
#   1. engines of m2s_b4_seed0 on validation (Jaymarks val + own val): FP16 at 640/480/320, INT8 at 640/320,
#      then FP32 at 640; network latency (trtexec), power, whole reading per photo (median, p95);
#   2. the single final test reading on the Jetson: FP32 and FP16 at 640, Jaymarks test + own test.
# Run on the Jetson, from ~/coen6314, inside tmux:  tmux new -d -s final 'bash code/jetson_final_queue.sh'
# Logs: runs/final_val.log, runs/final_test.log; done marker: runs/final_done.txt
set -e  # stop at the first failed step: no done marker after an error
cd ~/coen6314
G=code/jetson_memory_guard.sh
$G .venv/bin/python code/jetson_resolution.py runs/m2s_b4_seed0 --own > runs/final_val.log 2>&1
$G .venv/bin/python code/jetson_resolution.py runs/m2s_b4_seed0 --own --variants 640:fp32 >> runs/final_val.log 2>&1
$G .venv/bin/python code/jetson_resolution.py runs/m2s_b4_seed0 --test --variants 640:fp32 640:fp16 > runs/final_test.log 2>&1
touch runs/final_done.txt
