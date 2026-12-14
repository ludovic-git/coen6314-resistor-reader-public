#!/bin/bash
# Longer training of YOLO26s + own photos (student's request, 2026-12-12): with the results of that evening,
# YOLO26s is the best candidate (own val 12 / 24 against 11 at best for M2; Jaymarks val 187 against 185),
# so it is trained further, with a stricter stop: patience 20 epochs without gain on val (M1, M2: 40).
# Starts from the best weights of the finished m2s_b4_seed0 (150 epochs, after jetson_m2s_resume.sh), same
# data (Jaymarks + own train photos) and settings (seed 0, batch 4); up to 100 more epochs. The schedule starts
# again (warm-up then linear decay), as for the fine-tuning of M3.
#
# Run on the Jetson, from ~/coen6314, inside tmux:
#   tmux new -d -s m2slong 'bash code/jetson_m2s_long.sh'
# Log: runs/m2s_long.log; done marker: runs/m2s_long_done.txt

cd ~/coen6314
while [ ! -f runs/m2s_resume_done.txt ]; do sleep 300; done
code/jetson_memory_guard.sh .venv/bin/python code/train_yolo.py --own --workers 1 --seed 0 --name m2s_long \
    --model runs/m2s_b4_seed0/weights/best.pt --batch 4 --epochs 100 --patience 20 > runs/m2s_long.log 2>&1
touch runs/m2s_long_done.txt
