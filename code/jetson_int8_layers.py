"""On the Jetson: which layers differ between the INT8 engines that read well and those that do not?

The INT8 builds of jetson_int8_check.py fall into two groups: about 155 exact values (like the
measured engine) or about 120. TensorRT chooses, layer by layer, between INT8 and FP16 kernels by
timing them, and adds a "Reformatting" layer where the precision or the memory layout changes.
The engine inspector gives the layer names (the engines were built without detailed profiling,
so the names are all there is). This script lists the layer names found in EVERY engine of one
group and in NO engine of the other: the places where the two groups are built differently.
All engines are only read (the measured one included).

Run on the Jetson, from ~/coen6314, after jetson_int8_check.py:
  .venv/bin/python code/jetson_int8_layers.py runs/m1_b8_seed0
Output: runs/<run>/int8_investigation/int8_layers.txt
"""

import argparse
import json
import re
from pathlib import Path

import tensorrt as trt

HIGH = 145  # exact values: the two groups are about 155 and about 120, nothing in between


def layer_names(engine_path):
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(Path(engine_path).read_bytes())
    return set(json.loads(engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON))["Layers"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    folder = args.run_dir / "int8_investigation"
    groups = {"high": {}, "low": {}}
    for line in (folder / "int8_check.txt").read_text(encoding="utf-8").splitlines():
        name, exact = line.split()[0], int(re.search(r"exact value (\d+)", line).group(1))
        if name == "E":
            continue  # extra output: a different network, not comparable layer by layer
        path = args.run_dir / "tensorrt" / "int8_640.engine" if name == "A" else folder / f"int8_640_{name}.engine"
        groups["high" if exact >= HIGH else "low"][name] = (exact, layer_names(path))
    lines = [f"{group}: " + ", ".join(f"{name} ({exact})" for name, (exact, _) in members.items())
             for group, members in groups.items()]
    for group, other in (("high", "low"), ("low", "high")):
        common = set.intersection(*(names for _, names in groups[group].values()))
        never_in_other = set.union(*(names for _, names in groups[other].values()))
        only = sorted(common - never_in_other)
        lines += ["", f"Layers in every {group} engine and in no {other} engine ({len(only)}):"]
        lines += [f"   {name}" for name in only]
    text = "\n".join(lines)
    (folder / "int8_layers.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
