"""On the Jetson: why does a rebuilt INT8 engine read differently from the measured one?

jetson_features.py rebuilt M1 in INT8 at 640 px with an extra output and the 200 calibration
photos of jetson_resolution.py: 123 exact values against 156 for the measured engine. Possible
causes: the calibration (new INT8 scales), the extra output (another compilation), or the
build itself (TensorRT picks its kernels by timing them, so two builds can differ). Each
experiment changes one thing and reads the 190 validation photos with the same post-processing
(main reading: cues + band repair), compared photo by photo with the measured engine.

  A  measured engine (tensorrt/int8_640.engine), loaded read-only: is it still 156?
  B  plain ONNX (copy of the measured one) + the calibration saved by jetson_features.py
  C  same as B, built a second time: are two builds with the same calibration the same?
  D  plain ONNX + a new calibration (same 200 photos): is the calibration reproducible?
     (its cache is compared byte by byte with the saved one)
  E  ONNX with the extra output + the saved calibration, rebuilt: is 123 reproducible?
  F  the sequence of the measured run of Dec. 2: FP16 engines at 640, 480 and 320 px, each
     benchmarked by trtexec and read, THEN INT8 at 640 with a new calibration: do the build
     conditions (a GPU already busy) explain 156?
  G1..G9  more INT8 builds with the saved calibration: the spread between builds.
  H1..H9  the residual block of layer 2 (/model.2/m.0/cv2 + Add) forced to FP16, all else free:
          jetson_int8_layers.py found it in INT8 in every engine near 120 and not in those near 155.
  I1..I9  the same block forced to INT8 (control).
  HD, ID  as H and I, built with detailed profiling: the engine then records the precision of
          every layer (summarised by jetson_int8_precisions.py).
Each line also gives the engine's make-up (number of layers, of INT8/FP16 reformatting
layers), read with TensorRT's engine inspector; the measured engine is only read.

SAFETY: everything is written in runs/<run>/int8_investigation/; the ONNX and calibration
used are copies; the script refuses to write anywhere in tensorrt/, tensorrt_features/ or
weights/. Validation and training photos only; the test split is never read.

Run on the Jetson, from ~/coen6314, when nothing else uses the GPU, through the memory guard:
  code/jetson_memory_guard.sh .venv/bin/python code/jetson_int8_check.py runs/m1_b8_seed0 [A B ...]
Outputs (runs/<run>/int8_investigation/):
  predictions_<experiment>.csv   colours read on each validation photo
  int8_check.txt                 one line per experiment, appended as each one ends
"""

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import tensorrt as trt
from PIL import Image

from hsv_baseline import EVALUATION_SPLIT, IMAGE_SIZE, PROCESSED_DIR, fit_reading_cues, load_bands
from jetson_features import FEATURE_TENSOR, SavedCalibrator, TwoOutputNetwork
from jetson_resolution import CALIBRATION_IMAGES
from jetson_tensorrt import build_engine, trtexec
from yolo_read import candidate_boxes, read_image, repair_bands, select_bands

SIZE = 640
PROTECTED = ("tensorrt", "tensorrt_features", "weights")


def safe(path, output_dir):
    """Only paths inside the investigation folder may be written."""
    path = Path(path).resolve()
    if output_dir.resolve() not in path.parents or any(part in PROTECTED for part in path.parts):
        raise SystemExit(f"refused to write {path}")
    return path


LAYER_2_BLOCK = ("/model.2/m.0/cv2/", "/model.2/m.0/Add")


def build(onnx_path, engine_path, calibrator, output_dir, block_precision=None, detailed=False):
    """INT8 engine as in jetson_resolution.py; the extra output, if any, in FP16 (jetson_features.py);
    block_precision: trt.float16 or trt.int8 for the layers of LAYER_2_BLOCK, the others left free."""
    engine_path = safe(engine_path, output_dir)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        raise RuntimeError(parser.get_error(0))
    for index in range(network.num_outputs):
        if network.get_output(index).name == FEATURE_TENSOR:
            network.get_output(index).dtype = trt.float16
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)
    config.int8_calibrator = calibrator
    if detailed:  # keep the precision and format of every layer in the engine (no effect on the maths)
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if block_precision is not None:
        forced = 0
        for index in range(network.num_layers):
            layer = network.get_layer(index)
            # INT8: only the convolution (the activation and the add have no INT8 kernel of their own)
            if layer.name.startswith(LAYER_2_BLOCK) and (block_precision != trt.int8 or layer.name.endswith("/Conv")):
                layer.precision = block_precision
                forced += 1
        if forced == 0:
            raise RuntimeError("no layer of LAYER_2_BLOCK found")
        print(f"{forced} layers forced to {block_precision}", flush=True)
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT could not build {engine_path}")
    engine_path.write_bytes(serialized)
    return engine_path


def make_up(engine_path):
    """Number of layers and of reformatting layers (changes of precision or layout) of an engine."""
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(Path(engine_path).read_bytes())
    layers = json.loads(engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON))["Layers"]
    return f"{len(layers)} layers, {sum('Reformatting' in name for name in layers)} reformatting"


def read_all(engine_path, images, metadata, cues, size=SIZE):
    """Main reading of every validation photo, exactly as jetson_resolution.py."""
    network = TwoOutputNetwork(engine_path)
    rows = []
    for image_id, bands in images:
        image = Image.open(PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg").convert("RGB")
        all_boxes, all_scores = candidate_boxes(network, image.resize((size, size), Image.BILINEAR))
        all_boxes = all_boxes * (IMAGE_SIZE / size)
        boxes, scores = repair_bands(*select_bands(all_boxes, all_scores), all_boxes, all_scores)
        result = read_image(boxes, scores, bands, float(metadata[image_id]["value_ohms"]), cues)[0]
        rows.append({"id": image_id, "read_colours": result["read_colours"], "exact_value": result["exact_value"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("experiments", nargs="*", default=["A", "B", "D", "C", "E"])
    args = parser.parse_args()
    output_dir = args.run_dir / "int8_investigation"
    output_dir.mkdir(exist_ok=True)
    # Copies of the inputs: the originals are only read.
    plain_onnx = safe(output_dir / "best_640.onnx", output_dir)
    feature_onnx = safe(output_dir / "best_640_features_flat.onnx", output_dir)
    saved_cache = safe(output_dir / "calibration_640_saved.cache", output_dir)
    for source, copy in ((args.run_dir / "tensorrt" / "best_640.onnx", plain_onnx),
                         (args.run_dir / "tensorrt_features" / "best_640_features_flat.onnx", feature_onnx),
                         (args.run_dir / "tensorrt_features" / "calibration_640.cache", saved_cache)):
        if not copy.exists():
            shutil.copyfile(source, copy)

    cues = fit_reading_cues()
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}
    images = list(load_bands(EVALUATION_SPLIT).items())
    photos = random.Random(0).sample(sorted((PROCESSED_DIR / "images" / "train").glob("*.jpg")), CALIBRATION_IMAGES)
    with open(args.run_dir / "tensorrt" / f"predictions_{EVALUATION_SPLIT}_640_int8.csv", encoding="utf-8") as f:
        measured = {row["id"]: row["read_colours"] for row in csv.DictReader(f)}
    with open(args.run_dir / "tensorrt_features" / "check_640_int8.csv", encoding="utf-8") as f:
        first_rebuild = {row["id"]: row["read_colours"] for row in csv.DictReader(f)}

    for name in args.experiments:
        if name == "A":
            engine, label = args.run_dir / "tensorrt" / "int8_640.engine", "measured engine, read-only"
        elif name in ("B", "C"):
            engine = build(plain_onnx, output_dir / f"int8_640_{name}.engine",
                           SavedCalibrator(photos, SIZE, saved_cache), output_dir)
            label = "plain ONNX + saved calibration" + (" (second build)" if name == "C" else "")
        elif name == "D":
            new_cache = safe(output_dir / "calibration_640_new.cache", output_dir)
            engine = build(plain_onnx, output_dir / "int8_640_D.engine",
                           SavedCalibrator(photos, SIZE, new_cache), output_dir)
            same_cache = new_cache.read_bytes() == saved_cache.read_bytes()
            label = f"plain ONNX + new calibration (cache {'identical to' if same_cache else 'DIFFERENT from'} saved)"
        elif name == "E":
            engine = build(feature_onnx, output_dir / "int8_640_E.engine",
                           SavedCalibrator(photos, SIZE, saved_cache), output_dir)
            label = "ONNX with extra output + saved calibration, rebuilt"
        elif name.startswith("F"):  # F, F2, ...: the same sequence again
            for size in (640, 480, 320):  # as jetson_resolution.py on Dec. 2, before INT8
                source = args.run_dir / "tensorrt" / f"best_{size}.onnx"
                if not source.exists():  # an export would write next to weights/: skipped instead
                    print(f"F: no {source}, FP16 {size} px skipped", flush=True)
                    continue
                onnx_copy = safe(output_dir / f"best_{size}.onnx", output_dir)
                if not onnx_copy.exists():
                    shutil.copyfile(args.run_dir / "tensorrt" / f"best_{size}.onnx", onnx_copy)
                fp16 = safe(output_dir / f"fp16_{size}_{name}.engine", output_dir)
                build_engine(onnx_copy, fp16, half=True)
                trtexec(fp16, safe(output_dir / f"trtexec_fp16_{size}_{name}.log", output_dir))
                read_all(fp16, images, metadata, cues, size)
            engine = build(plain_onnx, output_dir / f"int8_640_{name}.engine", SavedCalibrator(
                photos, SIZE, safe(output_dir / f"calibration_640_{name}.cache", output_dir)), output_dir)
            label = "Dec. 2 sequence (3 FP16 builds and benchmarks first), new calibration"
        elif name[0] in "HI":
            engine = build(plain_onnx, output_dir / f"int8_640_{name}.engine",
                           SavedCalibrator(photos, SIZE, saved_cache), output_dir,
                           trt.float16 if name[0] == "H" else trt.int8, detailed=name.endswith("D"))
            label = f"layer-2 residual block forced to {'FP16' if name[0] == 'H' else 'INT8'}"
        elif name.startswith("G"):
            engine = build(plain_onnx, output_dir / f"int8_640_{name}.engine",
                           SavedCalibrator(photos, SIZE, saved_cache), output_dir)
            label = "plain ONNX + saved calibration, another build"
        rows = read_all(engine, images, metadata, cues)
        with open(safe(output_dir / f"predictions_{name}.csv", output_dir), "w", newline="",
                  encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        exact = sum(row["exact_value"] for row in rows)
        same_measured = sum(row["read_colours"] == measured[row["id"]] for row in rows)
        same_first = sum(row["read_colours"] == first_rebuild[row["id"]] for row in rows)
        line = (f"{name}  {label} [{make_up(engine)}]: exact value {exact} / {len(rows)}; same colours as the measured engine "
                f"{same_measured} / {len(rows)}, as the first rebuild with extra output {same_first} / {len(rows)}")
        with open(safe(output_dir / "int8_check.txt", output_dir), "a", encoding="utf-8") as summary:
            summary.write(line + "\n")
        print(line, flush=True)


if __name__ == "__main__":
    main()
