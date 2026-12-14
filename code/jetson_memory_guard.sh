#!/bin/bash
# Run a command on the Jetson without letting it freeze the board.
#
# Why: the Jetson's 7.4 GB are shared by the CPU and the GPU. A YOLO training run filled them
# on 2026-12-01; Linux then spent its time swapping to the microSD, nothing answered (not even
# SSH), and the board had to be power-cycled twice (Jetson guide, section 15).
#
# Two protections, no sudo needed:
#   1. a memory cap (cgroup, MemoryMax) on the command: above it, the command is killed, not
#      the board. GPU memory is probably not counted in it on a Jetson, hence protection 2;
#   2. a watchdog: if the memory still available on the whole board drops below LIMIT_MB,
#      the command is stopped (SIGTERM, then SIGKILL 20 s later).
# A stopped training run continues with: train_yolo.py --name <run> --resume
#
# Usage, from ~/coen6314:
#   code/jetson_memory_guard.sh .venv/bin/python code/train_yolo.py --name m1_seed0
# Log of the watchdog: runs/memory_guard.log

LIMIT_MB=600
CAP=5500M   # 4500M stopped the YOLO training within 5 min (2026-12-02)
LOG=runs/memory_guard.log

mkdir -p runs
systemd-run --user --scope --quiet -p MemoryMax=$CAP -p MemorySwapMax=0 "$@" &
COMMAND_PID=$!

while kill -0 $COMMAND_PID 2>/dev/null; do
    AVAILABLE_MB=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
    echo "$(date '+%F %T') available=${AVAILABLE_MB}MB" >> $LOG
    if [ "$AVAILABLE_MB" -lt "$LIMIT_MB" ]; then
        echo "$(date '+%F %T') below ${LIMIT_MB}MB: stopping the command" | tee -a $LOG
        pkill -TERM -P $COMMAND_PID; kill -TERM $COMMAND_PID
        sleep 20
        pkill -KILL -P $COMMAND_PID; kill -KILL $COMMAND_PID 2>/dev/null
        break
    fi
    sleep 5
done
wait $COMMAND_PID
EXIT_CODE=$?
echo "$(date '+%F %T') command finished, exit code $EXIT_CODE (137 = killed)" | tee -a $LOG
# Return the exit code of the command, so that a queue of runs can stop at the first failure.
exit $EXIT_CODE
