#!/bin/bash
# M3: two runs aimed at the Jetson camera, after the M2 queue (jetson_m2_queue.sh).
# Both use the own train photos of make_own_augmented.py (colour-gain copies, Jetson x4, iPhone x2,
# Jetson-like iPhone photos), all of Jaymarks, and a wider scale augmentation (+-60 %); val as M2
# (Jaymarks val + own val). Run 1 fine-tunes M2 seed 0 briefly; run 2 trains a stride-4 head (P2)
# from the COCO weights. Every run goes through the memory guard.
#
# Run on the Jetson, from ~/coen6314, inside tmux:
#   tmux new -d -s m3 'bash code/jetson_m3_queue.sh'
# Done marker: runs/m3_trainings_done.txt; one log per run: runs/<run>.log

cd ~/coen6314
# Wait for the M2 queue: the board cannot train two networks at once (memory)
while [ ! -f runs/m2_trainings_done.txt ]; do sleep 300; done

G="code/jetson_memory_guard.sh .venv/bin/python code/train_yolo.py --own --own-augmented --scale 0.6 --workers 1"
# Run 1: fine-tune M2 seed 0 (AdamW 0.0005, 40 epochs, patience 15)
$G --seed 0 --name m3_finetune --model runs/m2_seed0/weights/best.pt --lr0 0.0005 --epochs 40 --patience 15 \
    > runs/m3_finetune.log 2>&1
# Run 2: P2 head (strides 4 to 32), COCO weights where they fit; batch 4 (more memory than yolo26n),
# 100 epochs; batch 2 if batch 4 is stopped by the memory guard before any weights are saved
$G --seed 0 --name m3_p2 --model yolo26n-p2.yaml --transfer yolo26n.pt --batch 4 --epochs 100 \
    > runs/m3_p2.log 2>&1
if [ ! -f runs/m3_p2/weights/best.pt ]; then
    $G --seed 0 --name m3_p2_b2 --model yolo26n-p2.yaml --transfer yolo26n.pt --batch 2 --epochs 100 \
        > runs/m3_p2_b2.log 2>&1
fi
touch runs/m3_trainings_done.txt
