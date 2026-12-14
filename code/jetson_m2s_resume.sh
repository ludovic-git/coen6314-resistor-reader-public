#!/bin/bash
# Finish m2s_b4_seed0 (YOLO26s + own photos, batch 4): the memory guard stopped it at epoch 143 of 150
# (2026-12-12, less than 600 MB free). It continues from its last.pt (weights, optimiser and schedule),
# after the M3 queue, since the board cannot train two networks at once (memory). Student's request,
# 2026-12-12; the run is a candidate of the model selection.
#
# Run on the Jetson, from ~/coen6314, inside tmux:
#   tmux new -d -s m2s 'bash code/jetson_m2s_resume.sh'
# Log: runs/m2s_b4_seed0_resume2.log; done marker: runs/m2s_resume_done.txt

cd ~/coen6314
while [ ! -f runs/m3_trainings_done.txt ]; do sleep 300; done
code/jetson_memory_guard.sh .venv/bin/python code/train_yolo.py --name m2s_b4_seed0 --resume --workers 1 \
    > runs/m2s_b4_seed0_resume2.log 2>&1
touch runs/m2s_resume_done.txt
