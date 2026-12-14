"""Time M1 (YOLO26n, seed 0) per image on the PC, as jetson_time_post.py does on the Jetson.

The research question compares the reader on the PC it was developed on and on the Jetson.
M0 has been timed on both (time_m0.py); M1 only on the Jetson. Here, on the PC's CPU (PyTorch,
no NVIDIA GPU), for every validation photo already loaded:
  - network alone: one forward pass of the 640 x 640 photo;
  - whole reading: network, then the chosen reader (threshold, band repair, direction cues,
    decoder), exactly the functions of yolo_read.py, as the Jetson's "whole reading".
The first WARM_UP_IMAGES photos are not timed. Nothing else should run on the PC meanwhile.

Run from the project root:
  .venv/bin/python code/time_m1_pc.py outputs/jetson_runs/m1_b8_seed0/weights/best.pt
Output: printed, and written to outputs/jaymarks/yolo/m1_b8_seed0/timing_<machine>.txt
"""

import argparse
import csv
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from hsv_baseline import EVALUATION_SPLIT, PROCESSED_DIR, fit_reading_cues, load_bands
from yolo_read import candidate_boxes, read_image, repair_bands, select_bands

WARM_UP_IMAGES = 20
OUTPUT_DIR = Path("outputs/jaymarks/yolo/m1_b8_seed0")


def p95(values):
    values = sorted(values)
    return values[int(0.95 * len(values)) - 1]  # same rule as time_m0.py


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    network = YOLO(str(args.weights)).model.float().eval()
    cues = fit_reading_cues()
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}

    network_times, reading_times, exact = [], [], 0
    for number, (image_id, bands) in enumerate(load_bands(EVALUATION_SPLIT).items()):
        image = Image.open(PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg").convert("RGB")
        pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1)[None]
        start = time.perf_counter()
        with torch.no_grad():
            network(pixels)
        network_ms = 1000 * (time.perf_counter() - start)

        start = time.perf_counter()
        all_boxes, all_scores = candidate_boxes(network, image)
        boxes, scores = repair_bands(*select_bands(all_boxes, all_scores), all_boxes, all_scores)
        result = read_image(boxes, scores, bands, float(metadata[image_id]["value_ohms"]), cues)[0]
        reading_ms = 1000 * (time.perf_counter() - start)
        if number >= WARM_UP_IMAGES:
            network_times.append(network_ms)
            reading_times.append(reading_ms)
        exact += result["exact_value"]

    machine = platform.node()
    text = (f"M1 (seed 0, PyTorch {torch.__version__}, CPU, {torch.get_num_threads()} threads) on {machine} "
            f"({platform.processor() or platform.machine()})\n"
            f"exact value {exact} / {number + 1} {EVALUATION_SPLIT} images (chosen reader: cues + repair)\n"
            f"network alone: median {statistics.median(network_times):.1f} ms, p95 {p95(network_times):.1f} ms\n"
            f"whole reading: median {statistics.median(reading_times):.1f} ms, p95 {p95(reading_times):.1f} ms "
            f"({len(reading_times)} images after warm-up)")
    (OUTPUT_DIR / f"timing_{machine}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
