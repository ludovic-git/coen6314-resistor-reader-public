"""On the Jetson: the band features of M1 inside the TensorRT engines (FP32, FP16, INT8).

feature_spaces.py reads the features of M1 in PyTorch on the PC. The deployed engines do not
show their inner layers, so here, in a SEPARATE folder (runs/<run>/tensorrt_features/; the
measured engines, ONNX files and predictions in tensorrt/ are not touched):
  1. the ONNX file measured in tensorrt/ is copied and one output is added to it: the output
     of layer 16 (the input of the detection head at stride 8); nothing else changes in the graph;
  2. an engine is built from it for each variant, as in jetson_resolution.py (INT8: same 200
     training photos, seed 0; this time the calibration is saved in the folder and reused if
     the engine is rebuilt; the layer-16 output is in FP16 in INT8, see build_feature_int8_engine);
  3. check: the engine reads the 190 validation photos with the main reading (cues + repair);
     its colours are compared with the predictions of the measured engine (tensorrt/);
  4. features: layer 16 averaged inside each labelled band box (roi_align), for the training
     and the validation bands, saved for feature_spaces.py.
Validation and training only; the test split is never read. Nothing is tuned.

Run on the Jetson, from ~/coen6314, when nothing else uses the GPU, through the memory guard:
  code/jetson_memory_guard.sh .venv/bin/python code/jetson_features.py runs/m1_b8_seed0
Outputs (runs/<run>/tensorrt_features/, copied to outputs/jaymarks/yolo/<run>/tensorrt_features/):
  features_<size>_<precision>.npz   train and val features with their colours
  check_<size>_<precision>.csv      per validation photo: colours of this engine and of the measured one
  features_summary.txt              one line per variant: photos read the same as the measured engine
"""

import argparse
import csv
import random
import shutil
from pathlib import Path

import numpy as np
import onnx
import tensorrt as trt
import torch
from PIL import Image
from torchvision.ops import roi_align

from hsv_baseline import COLOURS, EVALUATION_SPLIT, IMAGE_SIZE, PROCESSED_DIR, fit_reading_cues, load_bands
from jetson_resolution import CALIBRATION_IMAGES, TrainingCalibrator
from jetson_tensorrt import build_engine
from yolo_read import candidate_boxes, read_image, repair_bands, select_bands, true_boxes

VARIANTS = [(640, "fp32"), (640, "fp16"), (640, "int8"), (480, "int8")]
LAYER_TENSOR = "/model.16/cv2/act/Mul_output_0"  # output of layer 16 in the Ultralytics ONNX export
FEATURE_TENSOR = "band_features"  # that output flattened (1 x C x H*W): a reshape TensorRT cannot fuse
                                  # into the INT8 convolution (otherwise: no INT8 kernel, Error Code 10)
STRIDE = 8


class SavedCalibrator(TrainingCalibrator):
    """The calibrator of jetson_resolution.py, but its result is kept in a file."""

    def __init__(self, image_paths, size, cache_path):
        super().__init__(image_paths, size)
        self.cache_path = cache_path

    def read_calibration_cache(self):
        # A saved calibration is reused: a rebuilt engine then has exactly the same INT8 scales.
        return self.cache_path.read_bytes() if self.cache_path.exists() else None

    def write_calibration_cache(self, cache):
        self.cache_path.write_bytes(bytes(cache))


def build_feature_int8_engine(onnx_path, engine_path, calibrator):
    """As build_int8_engine of jetson_resolution.py, but the layer-16 output is given in FP16:
    TensorRT has no INT8 kernel for that fused layer that writes FP32 (Error Code 10)."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError(parser.get_error(0))
    for index in range(network.num_outputs):
        if network.get_output(index).name == FEATURE_TENSOR:
            network.get_output(index).dtype = trt.float16
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)  # for the layers that cannot run in INT8
    config.int8_calibrator = calibrator
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT could not build {engine_path}")
    engine_path.write_bytes(serialized)


class TwoOutputNetwork:
    """A TensorRT engine with two outputs: the raw detections (as the measured engine) and layer 16."""

    def __init__(self, engine_path):
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.context = self.engine.create_execution_context()
        self.buffers = {}
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            dtype = torch.float16 if self.engine.get_tensor_dtype(name) == trt.float16 else torch.float32
            self.buffers[name] = torch.empty(tuple(self.engine.get_tensor_shape(name)), dtype=dtype, device="cuda")
            self.context.set_tensor_address(name, self.buffers[name].data_ptr())
        self.input_name = next(name for name in self.buffers
                               if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT)
        self.stream = torch.cuda.Stream()

    def __call__(self, pixels):
        self.buffers[self.input_name].copy_(pixels)
        self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.buffers["output0"].cpu()

    def features(self, size):
        flat = self.buffers[FEATURE_TENSOR]
        return flat.reshape(1, flat.shape[1], size // STRIDE, size // STRIDE)


def add_feature_output(measured_onnx, new_onnx):
    """Copy of the measured ONNX graph with layer 16, flattened, as a second output."""
    model = onnx.load(measured_onnx)
    inferred = onnx.shape_inference.infer_shapes(model)
    info = next(value for value in inferred.graph.value_info if value.name == LAYER_TENSOR)
    _, channels, height, width = [dimension.dim_value for dimension in info.type.tensor_type.shape.dim]
    shape = onnx.helper.make_tensor("band_features_shape", onnx.TensorProto.INT64, [3], [1, channels, height * width])
    model.graph.initializer.append(shape)
    model.graph.node.append(onnx.helper.make_node("Reshape", [LAYER_TENSOR, "band_features_shape"], [FEATURE_TENSOR]))
    model.graph.output.append(onnx.helper.make_tensor_value_info(
        FEATURE_TENSOR, onnx.TensorProto.FLOAT, [1, channels, height * width]))
    onnx.save(model, new_onnx)


def band_features(network, size, image, bands):
    """Layer 16 averaged inside each labelled band box, for the photo resized to size."""
    candidates = candidate_boxes(network, image.resize((size, size), Image.BILINEAR))
    boxes = true_boxes(bands) * (size / IMAGE_SIZE)
    rois = torch.cat([torch.zeros(len(boxes), 1), boxes], dim=1).cuda()
    pooled = roi_align(network.features(size).float(), rois, output_size=1, spatial_scale=1 / STRIDE, aligned=True)
    return candidates, pooled.flatten(1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="training run folder, with tensorrt/ already measured")
    args = parser.parse_args()
    measured_dir, output_dir = args.run_dir / "tensorrt", args.run_dir / "tensorrt_features"
    output_dir.mkdir(exist_ok=True)
    cues = fit_reading_cues()
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}
    splits = {split: list(load_bands(split).items()) for split in ("train", EVALUATION_SPLIT)}
    training_photos = sorted((PROCESSED_DIR / "images" / "train").glob("*.jpg"))
    calibration_photos = random.Random(0).sample(training_photos, CALIBRATION_IMAGES)

    lines = [f"M1 features inside TensorRT {trt.__version__} engines (layer 16 added as an output); "
             "check against the measured engines of tensorrt/ (main reading, colours per photo).", ""]
    for size, precision in VARIANTS:
        check_path = output_dir / f"check_{size}_{precision}.csv"
        if check_path.exists() and (output_dir / f"features_{size}_{precision}.npz").exists():
            with open(check_path, encoding="utf-8") as csv_file:  # done in an earlier run: not rebuilt
                check_rows = list(csv.DictReader(csv_file))
            same = sum(row["read_colours"] == row["measured_colours"] for row in check_rows)
            exact = sum(row["exact_value"] == "True" for row in check_rows)
            lines.append(f"   {size} px {precision.upper()}: same colours as the measured engine on {same} / "
                         f"{len(check_rows)} photos; exact value {exact} (earlier run)")
            continue
        onnx_path = output_dir / f"best_{size}_features_flat.onnx"  # best_{size}_features.onnx: first try
        if not onnx_path.exists():
            add_feature_output(measured_dir / f"best_{size}.onnx", onnx_path)
        engine_path = output_dir / f"{precision}_{size}.engine"
        if engine_path.exists() and precision == "int8":
            pass  # built in an earlier run from best_<size>_features_flat.onnx and the saved calibration
        elif precision == "int8":
            build_feature_int8_engine(onnx_path, engine_path, SavedCalibrator(
                calibration_photos, size, output_dir / f"calibration_{size}.cache"))
        else:
            build_engine(onnx_path, engine_path, half=precision == "fp16")
        network = TwoOutputNetwork(engine_path)

        with open(measured_dir / f"predictions_{EVALUATION_SPLIT}_{size}_{precision}.csv", encoding="utf-8") as f:
            measured = {row["id"]: row for row in csv.DictReader(f)}
        saved, check_rows = {}, []
        for split, images in splits.items():
            vectors, colours = [], []
            for image_id, bands in images:  # photos opened one at a time: little memory
                image = Image.open(PROCESSED_DIR / "images" / split / f"{image_id}.jpg").convert("RGB")
                (all_boxes, all_scores), features = band_features(network, size, image, bands)
                vectors.append(features)
                colours += [colour for colour, _ in bands]
                if split == EVALUATION_SPLIT:  # the reading, exactly as jetson_resolution.py
                    all_boxes = all_boxes * (IMAGE_SIZE / size)
                    boxes, scores = repair_bands(*select_bands(all_boxes, all_scores), all_boxes, all_scores)
                    result = read_image(boxes, scores, bands, float(metadata[image_id]["value_ohms"]), cues)[0]
                    check_rows.append({"id": image_id, "read_colours": result["read_colours"],
                                       "measured_colours": measured[image_id]["read_colours"],
                                       "exact_value": result["exact_value"]})
            saved[f"{split}_features"] = np.concatenate(vectors)
            saved[f"{split}_colours"] = np.array([COLOURS.index(colour) for colour in colours])
        np.savez_compressed(output_dir / f"features_{size}_{precision}.npz", **saved)
        with open(output_dir / f"check_{size}_{precision}.csv", "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(check_rows[0].keys()))
            writer.writeheader()
            writer.writerows(check_rows)
        same = sum(row["read_colours"] == row["measured_colours"] for row in check_rows)
        exact = sum(row["exact_value"] for row in check_rows)
        lines.append(f"   {size} px {precision.upper()}: same colours as the measured engine on {same} / "
                     f"{len(check_rows)} photos; exact value {exact} (measured engine: "
                     f"{sum(row['exact_value'] == 'True' for row in measured.values())})")
        print(lines[-1], flush=True)
        del network
        torch.cuda.empty_cache()
    text = "\n".join(lines)
    (output_dir / "features_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
