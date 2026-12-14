"""On the Jetson: whole reading time of M1 in FP32, FP16 and INT8, chosen reader.

jetson_time_post.py timed the chosen reader (direction cues + band repair) with the FP16 engine
only; jetson_resolution.py gave a median only for the other precisions. Here the three measured
engines of tensorrt/ (640 px: fp32_640, fp16_640, int8_640), only READ, are timed the same way:
per validation photo already loaded, network + threshold + band repair + decoder, after
WARM_UP_IMAGES photos; median and p95. Same functions as jetson_time_post.py.
FP32 is the comparison with the PC (time_m1_pc.py, PyTorch on the CPU, FP32): the PC has no
NVIDIA GPU, so it cannot run TensorRT, FP16 or INT8 engines.

Run on the Jetson, from ~/coen6314, when nothing else uses the GPU, through the memory guard:
  code/jetson_memory_guard.sh .venv/bin/python code/jetson_time_precisions.py runs/m1_b8_seed0
Output: runs/<run>/precision_timing/precision_timing.txt (a separate folder: tensorrt/ is only read)
"""

import argparse
import csv
import statistics
import subprocess
import time
from pathlib import Path

from PIL import Image

from hsv_baseline import EVALUATION_SPLIT, PROCESSED_DIR, fit_reading_cues, load_bands
from jetson_tensorrt import WARM_UP_IMAGES, TensorRTNetwork
from jetson_time_post import read_with

ENGINES = [("FP32", "fp32_640.engine"), ("FP16", "fp16_640.engine"), ("INT8", "int8_640.engine")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    output_dir = args.run_dir / "precision_timing"
    output_dir.mkdir(exist_ok=True)
    cues = fit_reading_cues()
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}
    images = [(image_id, bands,
               Image.open(PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg").convert("RGB"))
              for image_id, bands in load_bands(EVALUATION_SPLIT).items()]
    power_mode = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.splitlines()[0]
    lines = [f"Chosen reader (cues + repair) on the Jetson ({power_mode}), measured engines at 640 px, "
             f"{len(images)} {EVALUATION_SPLIT} photos; times per photo after {WARM_UP_IMAGES} warm-up photos.", ""]
    for precision, file_name in ENGINES:
        network = TensorRTNetwork(args.run_dir / "tensorrt" / file_name)
        exact, times = 0, []
        for number, (image_id, bands, image) in enumerate(images):
            start = time.perf_counter()
            result = read_with([network], image, bands, float(metadata[image_id]["value_ohms"]), cues, True, False)
            elapsed = 1000 * (time.perf_counter() - start)
            if number >= WARM_UP_IMAGES:
                times.append(elapsed)
            exact += result["exact_value"]
        times.sort()
        lines.append(f"   {precision}: exact value {exact:>3} / {len(images)}; whole reading median "
                     f"{statistics.median(times):5.1f} ms, p95 {times[int(0.95 * len(times)) - 1]:5.1f} ms")
        print(lines[-1], flush=True)
        del network
    text = "\n".join(lines)
    (output_dir / "precision_timing.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
