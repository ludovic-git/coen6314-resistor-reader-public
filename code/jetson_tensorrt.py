"""On the Jetson: M1 in TensorRT, FP32 against FP16, on the same validation images.

The proposal's precision question: how much accuracy is lost when the model runs in half
precision (FP16) instead of full precision (FP32), on the same device, with the same runtime
(TensorRT) and the same images. Steps:
  1. export best.pt to ONNX (Ultralytics), batch 1, 640 x 640, raw output (no NMS inside);
  2. build two TensorRT engines with trtexec: FP32 (with --noTF32, otherwise the Orin's GPU
     silently uses TF32, a reduced precision, for "FP32") and FP16;
  3. latency of the network alone, measured by trtexec on the built engine: batch 1, 2 s of
     warm-up, 20 s of runs; median and 95th percentile; the board's power (VDD_IN) read with
     tegrastats during these runs only, and at rest for comparison;
  4. accuracy of the whole reading on the validation images, with the same thresholds and
     decoder as yolo_read.py (only the network changes), and the end-to-end time per image
     (preparing the image, the network, selecting the boxes, decoding), after 20 warm-up images.
The power mode is printed with the results: compare runs only in the same mode.

Run on the Jetson, from ~/coen6314, through the memory guard:
  code/jetson_memory_guard.sh .venv/bin/python code/jetson_tensorrt.py runs/m1_b8_seed0
Outputs (runs/<run>/tensorrt/):
  best.onnx, fp32.engine, fp16.engine, trtexec_<precision>.log
  predictions_val_<precision>.csv   as yolo_read.py
  summary.txt                       accuracy, latency and power, FP32 against FP16
"""

import argparse
import csv
import re
import shutil
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path

import tensorrt as trt
import torch
from PIL import Image
from ultralytics import YOLO

from hsv_baseline import EVALUATION_SPLIT, PROCESSED_DIR, load_bands
from yolo_read import CONFIDENCE, OVERLAP, candidate_boxes, read_image, select_bands

TRTEXEC = "/usr/src/tensorrt/bin/trtexec"
WARM_UP_IMAGES = 20


class TensorRTNetwork:
    """A TensorRT engine called like the PyTorch network: pixels in, raw output (1 x 16 x 8400) out."""

    def __init__(self, engine_path):
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(index) for index in range(self.engine.num_io_tensors)]
        self.input_name = next(name for name in names
                               if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT)
        self.output_name = next(name for name in names
                                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT)
        # The engine reads and writes GPU memory: one buffer for the image, one for the output.
        self.input = torch.empty(tuple(self.engine.get_tensor_shape(self.input_name)), device="cuda")
        self.output = torch.empty(tuple(self.engine.get_tensor_shape(self.output_name)), device="cuda")
        self.context.set_tensor_address(self.input_name, self.input.data_ptr())
        self.context.set_tensor_address(self.output_name, self.output.data_ptr())
        self.stream = torch.cuda.Stream()

    def __call__(self, pixels):
        self.input.copy_(pixels)
        self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.output.cpu()


def build_engine(onnx_path, engine_path, half):
    """Build a TensorRT engine from the ONNX file, without running it."""
    command = [TRTEXEC, f"--onnx={onnx_path}", f"--saveEngine={engine_path}", "--skipInference"]
    command.append("--fp16" if half else "--noTF32")
    subprocess.run(command, capture_output=True, text=True, check=True)


def trtexec(engine_path, log_path):
    """Measure the network's latency with a built engine; returns (median ms, p95 ms)."""
    command = [TRTEXEC, f"--loadEngine={engine_path}", "--warmUp=2000", "--duration=20",
               "--percentile=50,95", "--useSpinWait"]
    log = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    log_path.write_text(log, encoding="utf-8")
    # trtexec prints e.g. "Latency: min = ... ms, max = ..., mean = ..., median = 2.1 ms, percentile(50%) = ..."
    line = next(line for line in log.splitlines() if "Latency: min" in line)
    median = float(re.search(r"median = ([\d.]+) ms", line).group(1))
    p95 = float(re.search(r"percentile\(95%\) = ([\d.]+) ms", line).group(1))
    return median, p95


def mean_power_while(function):
    """Run function while tegrastats samples the board's input power; returns (result, mean mW)."""
    sampler = subprocess.Popen(["tegrastats", "--interval", "500"], stdout=subprocess.PIPE, text=True)
    try:
        result = function()
    finally:
        sampler.terminate()
    samples = [int(match.group(1)) for line in sampler.stdout
               if (match := re.search(r"VDD_IN (\d+)mW", line))]
    return result, (statistics.mean(samples) if samples else float("nan"))


def evaluate(network, images, metadata):
    """Read every validation image; returns the per-image rows and the end-to-end times in ms."""
    rows, times = [], []
    for number, (image_id, bands, image) in enumerate(images):
        start = time.perf_counter()
        boxes, scores = select_bands(*candidate_boxes(network, image))
        result, _ = read_image(boxes, scores, bands, float(metadata[image_id]["value_ohms"]))
        elapsed = 1000 * (time.perf_counter() - start)
        if number >= WARM_UP_IMAGES:
            times.append(elapsed)
        rows.append({"id": image_id, "resistor": metadata[image_id]["resistor"], **result})
    # The warm-up images are timed out, not scored out: every image counts for the accuracy.
    return rows, times


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="training run folder, with weights/best.pt")
    args = parser.parse_args()
    output_dir = args.run_dir / "tensorrt"
    output_dir.mkdir(exist_ok=True)

    exported = YOLO(str(args.run_dir / "weights" / "best.pt")).export(
        format="onnx", imgsz=640, batch=1, dynamic=False, half=False, simplify=True)
    onnx_path = output_dir / "best.onnx"
    shutil.move(exported, onnx_path)

    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}
    images = [(image_id, bands,
               Image.open(PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg").convert("RGB"))
              for image_id, bands in load_bands(EVALUATION_SPLIT).items()]
    power_mode = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.splitlines()[0]
    _, idle_power = mean_power_while(lambda: time.sleep(10))

    summary = [f"M1 in TensorRT {trt.__version__} on the Jetson ({power_mode}); thresholds "
               f"CONFIDENCE={CONFIDENCE}, OVERLAP={OVERLAP}; {len(images)} {EVALUATION_SPLIT} images.",
               f"Board power at rest (10 s, this script loaded): {idle_power / 1000:.2f} W", ""]
    readings = {}
    for precision in ["fp32", "fp16"]:
        engine_path = output_dir / f"{precision}.engine"
        build_engine(onnx_path, engine_path, precision == "fp16")
        (median, p95), power = mean_power_while(
            lambda: trtexec(engine_path, output_dir / f"trtexec_{precision}.log"))
        rows, times = evaluate(TensorRTNetwork(engine_path), images, metadata)
        readings[precision] = rows
        with open(output_dir / f"predictions_{EVALUATION_SPLIT}_{precision}.csv", "w", newline="",
                  encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        times.sort()
        exact = sum(row["exact_value"] for row in rows)
        summary += [f"{precision.upper()}:",
                    f"  exact value {exact} / {len(rows)} ({100 * exact / len(rows):.1f} %), "
                    f"right number of bands {sum(row['band_count_right'] for row in rows)} / {len(rows)}",
                    f"  network alone (trtexec, batch 1): median {median:.2f} ms, p95 {p95:.2f} ms; "
                    f"board power while running {power / 1000:.2f} W",
                    f"  whole reading in Python, per image: median {statistics.median(times):.1f} ms, "
                    f"p95 {times[int(0.95 * len(times)) - 1]:.1f} ms ({len(times)} images after warm-up)"]
    same = Counter(a["read_colours"] == b["read_colours"] for a, b in zip(readings["fp32"], readings["fp16"]))
    summary += ["", f"FP32 and FP16 give the same colour sequence on {same[True]} / {len(images)} images."]
    text = "\n".join(summary)
    (output_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
