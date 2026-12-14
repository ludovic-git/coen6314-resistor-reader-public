"""On the Jetson: what the post-processing options cost in time, with TensorRT FP16.

The networks are the FP16 engines of jetson_tensorrt.py (built here for the other seeds if
missing); only the reading changes. For each variant, on the validation images: exact value,
and the end-to-end time per image (network passes, box selection, decoding) after 20 warm-up
images, as in jetson_tensorrt.py. Variants:
  old decoder; + direction cues; + band repair; + mirrored image;
  and, if other seeds are given, + their scores averaged.

Run on the Jetson, from ~/coen6314, when nothing else uses the GPU, through the memory guard:
  code/jetson_memory_guard.sh .venv/bin/python code/jetson_time_post.py runs/m1_b8_seed0 \
      --ensemble runs/m1_b8_seed1 runs/m1_b8_seed2
Output: runs/<first run>/tensorrt/post_processing_timing.txt (copied to outputs/jaymarks/yolo/<run>/tensorrt/)
"""

import argparse
import csv
import shutil
import statistics
import subprocess
import time
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from hsv_baseline import EVALUATION_SPLIT, PROCESSED_DIR, fit_reading_cues, load_bands
from jetson_tensorrt import WARM_UP_IMAGES, TensorRTNetwork, build_engine
from yolo_read import (average_scores, candidate_boxes, flipped_candidates, read_image, repair_bands,
                       select_bands)


def fp16_engine(run_dir):
    """The FP16 engine of a run, exported and built if it does not exist yet."""
    engine_path = run_dir / "tensorrt" / "fp16.engine"
    if not engine_path.exists():
        engine_path.parent.mkdir(exist_ok=True)
        exported = YOLO(str(run_dir / "weights" / "best.pt")).export(
            format="onnx", imgsz=640, batch=1, dynamic=False, half=False, simplify=True)
        onnx_path = engine_path.parent / "best.onnx"
        shutil.move(exported, onnx_path)
        build_engine(onnx_path, engine_path, half=True)
    return TensorRTNetwork(engine_path)


def read_with(networks, image, bands, true_value, cues, repair, mirrored):
    """One reading with the chosen options, in the same order as yolo_read.py."""
    all_boxes, all_scores = candidate_boxes(networks[0], image)
    boxes, scores = select_bands(all_boxes, all_scores)
    if repair:
        boxes, scores = repair_bands(boxes, scores, all_boxes, all_scores)
    passes = []
    for number, network in enumerate(networks):
        if number:
            passes.append(candidate_boxes(network, image))
        if mirrored:
            passes.append(flipped_candidates(network, image))
    scores = average_scores(boxes, scores, passes)
    return read_image(boxes, scores, bands, true_value, cues)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="training run folder of the main seed")
    parser.add_argument("--ensemble", type=Path, nargs="*", default=[], help="run folders of other seeds")
    args = parser.parse_args()
    main_network = fp16_engine(args.run_dir)
    others = [fp16_engine(run_dir) for run_dir in args.ensemble]
    cues = fit_reading_cues()
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}
    images = [(image_id, bands,
               Image.open(PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg").convert("RGB"))
              for image_id, bands in load_bands(EVALUATION_SPLIT).items()]
    variants = [("old decoder", [main_network], None, False, False),
                ("+ direction cues", [main_network], cues, False, False),
                ("+ cues + band repair", [main_network], cues, True, False),
                ("+ cues + repair + mirrored", [main_network], cues, True, True)]
    if others:
        count = 1 + len(others)
        variants += [(f"+ cues + repair + {count} seeds", [main_network, *others], cues, True, False),
                     (f"+ cues + repair + mirrored + {count} seeds", [main_network, *others], cues, True, True)]
    power_mode = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.splitlines()[0]
    lines = [f"Post-processing options on the Jetson ({power_mode}), TensorRT FP16, {len(images)} "
             f"{EVALUATION_SPLIT} images; times per image after {WARM_UP_IMAGES} warm-up images.", ""]
    for label, networks, variant_cues, repair, mirrored in variants:
        exact, times = 0, []
        for number, (image_id, bands, image) in enumerate(images):
            start = time.perf_counter()
            result = read_with(networks, image, bands, float(metadata[image_id]["value_ohms"]),
                               variant_cues, repair, mirrored)
            elapsed = 1000 * (time.perf_counter() - start)
            if number >= WARM_UP_IMAGES:
                times.append(elapsed)
            exact += result["exact_value"]
        times.sort()
        passes = len(networks) * (2 if mirrored else 1)
        lines.append(f"   {label:<40} network passes {passes}; exact value {exact:>3} / {len(images)}; "
                     f"median {statistics.median(times):5.1f} ms, p95 {times[int(0.95 * len(times)) - 1]:5.1f} ms")
    text = "\n".join(lines)
    (args.run_dir / "tensorrt" / "post_processing_timing.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
