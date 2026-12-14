"""On the Jetson: M1 at a smaller input size (640, 480, 320 pixels) and in INT8, against FP16 at 640.

The embedded trade-off: a smaller image or a coarser number format makes the network faster,
but the bands of a resistor are only a few pixels wide. Same weights as M1 (trained at 640,
seed 0); no retraining. For each variant:
  - the network is exported to ONNX at that size and built into a TensorRT engine;
  - FP16 and FP32 (TF32 off) as in jetson_tensorrt.py; INT8 (8-bit integers) needs the range of every layer's
    values: TensorRT measures it on CALIBRATION_IMAGES training photos (never validation),
    with its entropy calibrator; layers that cannot run in INT8 stay in FP16;
  - the photo (640 x 640) is resized to the input size, and the boxes are scaled back to 640,
    so the band selection, the repair and the decoder are unchanged;
  - accuracy on the validation photos with the main reading (direction cues + band
    repair) and with the old decoder; network latency by trtexec and board power, as in
    jetson_tensorrt.py; whole reading per image after 20 warm-up images.

Run on the Jetson, from ~/coen6314, when nothing else uses the GPU, through the memory guard:
  code/jetson_memory_guard.sh .venv/bin/python code/jetson_resolution.py runs/m1_b8_seed0
Only some variants, added at the end of resolution_summary.txt (the others are not rebuilt):
  ... code/jetson_resolution.py runs/m1_b8_seed0 --variants 640:fp32 480:int8
M2: --own scores the own val photos too (one more line per variant, files ending in _own),
and draws the INT8 calibration photos from the Jaymarks AND own training photos (M2 learned both):
  ... code/jetson_resolution.py runs/m2_seed0 --own
Final test, once, with every choice frozen: --test reads the Jaymarks test and the own test photos
(make_own_test.py; no band boxes, image-level scores) with the given FP variants, into test_summary.txt:
  ... code/jetson_resolution.py runs/m2s_b4_seed0 --test --variants 640:fp32 640:fp16
Outputs (runs/<run>/tensorrt/, copied to outputs/jaymarks/yolo/<run>/tensorrt/):
  resolution_summary.txt                     one line per variant
  predictions_val_<size>_<precision>.csv     as yolo_read.py (main reading)
"""

import argparse
import csv
import random
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from PIL import Image
from ultralytics import YOLO

from hsv_baseline import EVALUATION_SPLIT, IMAGE_SIZE, OWN_DIR, PROCESSED_DIR, fit_reading_cues, image_path, load_bands
from jetson_tensorrt import WARM_UP_IMAGES, TensorRTNetwork, build_engine, mean_power_while, trtexec
from yolo_read import OWN_TEST_DIR, candidate_boxes, read_image, repair_bands, select_bands

VARIANTS = [(640, "fp16"), (480, "fp16"), (320, "fp16"), (640, "int8"), (320, "int8")]
CALIBRATION_IMAGES = 200  # training photos, drawn at random (seed 0)


class TrainingCalibrator(trt.IInt8EntropyCalibrator2):
    """Gives TensorRT one training photo at a time, so it can measure the range of each layer."""

    def __init__(self, image_paths, size):
        super().__init__()
        self.image_paths, self.size = list(image_paths), size
        self.batch = torch.empty((1, 3, size, size), device="cuda")

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if not self.image_paths:
            return None  # no more photos: calibration is over
        image = Image.open(self.image_paths.pop()).convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        self.batch.copy_(torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1)[None])
        return [self.batch.data_ptr()]

    def read_calibration_cache(self):
        return None  # always calibrate from the photos

    def write_calibration_cache(self, cache):
        pass


def build_int8_engine(onnx_path, engine_path, calibrator):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError(parser.get_error(0))
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)  # for the layers that cannot run in INT8
    config.int8_calibrator = calibrator
    engine_path.write_bytes(builder.build_serialized_network(network, config))


def read(network, size, image, bands, true_value, cues):
    """Main reading (cues + repair) on the photo resized to size, its time in ms, and the old decoder."""
    start = time.perf_counter()
    all_boxes, all_scores = candidate_boxes(network, image.resize((size, size), Image.BILINEAR))
    all_boxes = all_boxes * (IMAGE_SIZE / size)  # back to the 640-pixel photo
    first_boxes, first_scores = select_bands(all_boxes, all_scores)
    boxes, scores = repair_bands(first_boxes, first_scores, all_boxes, all_scores)
    result = read_image(boxes, scores, bands, true_value, cues)[0]
    elapsed = 1000 * (time.perf_counter() - start)  # the old decoder below is not timed
    return result, elapsed, read_image(first_boxes, first_scores, bands, true_value)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="training run folder, with weights/best.pt")
    parser.add_argument("--variants", nargs="+", metavar="SIZE:PRECISION",
                        help="only these variants (e.g. 640:fp32 480:int8), added to the summary")
    parser.add_argument("--own", action="store_true", help="M2: also score the own val photos; calibrate on both")
    parser.add_argument("--test", action="store_true",
                        help="final test reading: Jaymarks test + own test, FP variants only, test_summary.txt")
    args = parser.parse_args()
    if args.test and (not args.variants or any(v.endswith("int8") for v in args.variants)):
        raise SystemExit("--test needs --variants, FP32 / FP16 only (declared before the test)")
    split = "test" if args.test else EVALUATION_SPLIT
    summary_name = "test_summary.txt" if args.test else "resolution_summary.txt"
    variants = [(int(size), precision) for size, precision in (v.split(":") for v in args.variants)] \
        if args.variants else VARIANTS
    output_dir = args.run_dir / "tensorrt"
    output_dir.mkdir(exist_ok=True)
    cues = fit_reading_cues()
    data_dirs = {"": PROCESSED_DIR, "_own": OWN_TEST_DIR if args.test else OWN_DIR} if args.own or args.test \
        else {"": PROCESSED_DIR}
    metadata, images = {}, {}  # images: {"" or "_own": [(id, true bands, photo), ...]}
    for name, data_dir in data_dirs.items():
        with open(data_dir / "metadata.csv", encoding="utf-8") as csv_file:
            metadata.update({row["id"]: row for row in csv.DictReader(csv_file)})
        images[name] = [(image_id, bands, Image.open(image_path(split, image_id, data_dir)).convert("RGB"))
                        for image_id, bands in load_bands(split, data_dir).items()]
    training_photos = sorted(path for data_dir in ([PROCESSED_DIR, OWN_DIR] if args.own else [PROCESSED_DIR])
                             for path in (data_dir / "images" / "train").iterdir())
    calibration_photos = random.Random(0).sample(training_photos, CALIBRATION_IMAGES)
    power_mode = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.splitlines()[0]

    lines = [f"{args.run_dir.name} (trained at 640) at other input sizes and in INT8, TensorRT {trt.__version__} on the "
             f"Jetson ({power_mode}); {', '.join(f'{len(i)} {split}{n} photos' for n, i in images.items())}. "
             f"INT8 calibrated on {CALIBRATION_IMAGES} training photos{' (Jaymarks and own)' if args.own else ''}.",
             "Exact value: main reading (cues + repair) / old decoder. Network: trtexec, batch 1. "
             f"Whole reading: per photo, after {WARM_UP_IMAGES} warm-up photos.", ""]
    if args.variants and (output_dir / summary_name).exists():  # keep the variants measured before
        lines = (output_dir / summary_name).read_text(encoding="utf-8").rstrip("\n").splitlines()
    for size, precision in variants:
        onnx_path = output_dir / f"best_{size}.onnx"
        if not onnx_path.exists():
            exported = YOLO(str(args.run_dir / "weights" / "best.pt")).export(
                format="onnx", imgsz=size, batch=1, dynamic=False, half=False, simplify=True)
            shutil.move(exported, onnx_path)
        engine_path = output_dir / f"{precision}_{size}.engine"
        if precision == "int8":
            build_int8_engine(onnx_path, engine_path, TrainingCalibrator(calibration_photos, size))
        else:
            build_engine(onnx_path, engine_path, half=precision == "fp16")
        (median, p95), power = mean_power_while(
            lambda: trtexec(engine_path, output_dir / f"trtexec_{precision}_{size}.log"))
        network = TensorRTNetwork(engine_path)
        for name, scored in images.items():
            rows, times, old_exact = [], [], 0
            for number, (image_id, bands, image) in enumerate(scored):
                result, elapsed, old = read(network, size, image, bands, float(metadata[image_id]["value_ohms"]), cues)
                if number >= WARM_UP_IMAGES:
                    times.append(elapsed)
                old_exact += old["exact_value"]
                rows.append({"id": image_id, "resistor": metadata[image_id]["resistor"], **result})
            with open(output_dir / f"predictions_{split}{name}_{size}_{precision}.csv", "w", newline="",
                      encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            times.sort()
            exact = sum(row["exact_value"] for row in rows)
            timing = (f"; network median {median:5.2f} ms (p95 {p95:5.2f}), {power / 1000:.2f} W; whole reading "
                      f"median {statistics.median(times):5.1f} ms (p95 {times[int(0.95 * (len(times) - 1))]:5.1f})") \
                if not name else ""  # timed on the Jaymarks photos
            lines.append(f"   {size} px {precision.upper()}{f' own {split}' if name else ''}: exact value {exact:>3} / "
                         f"{old_exact:>3} of {len(rows)}, right number of bands "
                         f"{sum(row['band_count_right'] for row in rows):>3}{timing}")
            print(lines[-1], flush=True)
    text = "\n".join(lines)
    (output_dir / summary_name).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
