"""On the Jetson: how much of an "INT8" engine really runs in INT8?

The engines HD and ID of jetson_int8_check.py were built with detailed profiling, so TensorRT's
engine inspector gives, for every layer, the type of its output (Int8, Half, Float). HD has the
layer-2 residual block forced to FP16 (the family near 155 exact values), ID its convolution
forced to INT8 (the family near 120). For each engine: number of layers by output type, the
same for the convolution layers only, and the layers whose type differs between the two.
The engines are only read.

Run on the Jetson, from ~/coen6314, after jetson_int8_check.py ... HD ID:
  .venv/bin/python code/jetson_int8_precisions.py runs/m1_b8_seed0
Output: runs/<run>/int8_investigation/int8_precisions.txt
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import tensorrt as trt


def layers(engine_path):
    """{layer name: (layer type, output type)} from the detailed engine information."""
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(Path(engine_path).read_bytes())
    information = json.loads(engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON))
    found = {}
    for layer in information["Layers"]:
        outputs = layer.get("Outputs") or [{}]
        text = outputs[0].get("Format/Datatype", "")
        kind = "INT8" if "Int8" in text else "FP16" if "Half" in text else "FP32" if "Float" in text else "other"
        found[layer["Name"]] = (layer.get("LayerType", "?"), kind)
    return found


def summary(name, found):
    convolutions = [kind for layer_type, kind in found.values() if "Conv" in layer_type]
    every = Counter(kind for _, kind in found.values())
    conv = Counter(convolutions)
    return [f"{name}: {len(found)} layers, output type: " + ", ".join(f"{k} {v}" for k, v in every.most_common()),
            f"   convolutions: {len(convolutions)}, output type: " + ", ".join(f"{k} {v}" for k, v in conv.most_common())
            + f" ({100 * conv['INT8'] / max(len(convolutions), 1):.0f} % in INT8)"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    folder = args.run_dir / "int8_investigation"
    engines = {"HD (block in FP16)": layers(folder / "int8_640_HD.engine"),
               "ID (block conv in INT8)": layers(folder / "int8_640_ID.engine")}
    lines = []
    for name, found in engines.items():
        lines += summary(name, found)
    first, second = engines.values()
    lines += ["", "Layers present in both with a different output type:"]
    lines += [f"   {layer}: {first[layer][1]} -> {second[layer][1]}" for layer in first
              if layer in second and first[layer][1] != second[layer][1]]
    text = "\n".join(lines)
    (folder / "int8_precisions.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
