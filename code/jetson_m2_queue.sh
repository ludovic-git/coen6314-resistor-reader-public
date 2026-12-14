#!/bin/bash
# M2: every training of M2, one after the other, on the Jetson, through the memory guard.
# Same settings as M1: seed 0 first, its TensorRT engines, then the seeds 1 and 2, then the same analyses on M2
# (one seed each), YOLO26s last (the longest, and the guard stopped it near the end for M1).
# A run that is stopped can be continued with: train_yolo.py --name <run> --resume
#
# Run on the Jetson, from ~/coen6314, inside tmux (it lasts about 18 h):
#   tmux new -d -s m2 'bash code/jetson_m2_queue.sh'
# Done marker: runs/m2_trainings_done.txt; one log per run: runs/<run>.log

cd ~/coen6314
G="code/jetson_memory_guard.sh .venv/bin/python code/train_yolo.py --own --workers 1"
$G --seed 0 --name m2_seed0 > runs/m2_seed0.log 2>&1
# M2 in TensorRT right away (GPU idle between two trainings): FP32, FP16 and INT8 at 640, 480, 320 px,
# scored on Jaymarks val and own val, INT8 calibrated on Jaymarks + own training photos
code/jetson_memory_guard.sh .venv/bin/python code/jetson_resolution.py runs/m2_seed0 --own \
    --variants 640:fp32 640:fp16 480:fp16 320:fp16 640:int8 480:int8 320:int8 > runs/m2_resolution.log 2>&1
$G --seed 1 --name m2_seed1 > runs/m2_seed1.log 2>&1
$G --seed 2 --name m2_seed2 > runs/m2_seed2.log 2>&1
$G --seed 0 --name m2_no_colour_aug --no-colour-augmentation > runs/m2_no_colour_aug.log 2>&1
$G --seed 0 --name m2_no_flips --no-flips > runs/m2_no_flips.log 2>&1
$G --seed 0 --name m2_no_aug --no-augmentation > runs/m2_no_aug.log 2>&1
$G --seed 0 --name m2_own50 --own-share 0.5 > runs/m2_own50.log 2>&1
# batch 8 did not fit in memory for YOLO26s: batch 4 directly
$G --seed 0 --name m2s_b4_seed0 --model yolo26s.pt --batch 4 > runs/m2s_b4_seed0.log 2>&1
touch runs/m2_trainings_done.txt
