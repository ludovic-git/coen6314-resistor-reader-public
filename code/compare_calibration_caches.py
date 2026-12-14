"""Are the INT8 calibrations of the investigation the same?

A TensorRT calibration cache has one line per tensor: its name and its scale (a 32-bit float
written in hexadecimal). The files differ byte by byte, so this compares the scales themselves,
tensor by tensor, on the tensors present in every file (TensorRT numbers a few internal tensors,
ONNXTRT_Broadcast_<n>, differently at each build).

Run from the project root, after copying the investigation folder from the Jetson:
  .venv/bin/python code/compare_calibration_caches.py
Output: outputs/jaymarks/yolo/m1_b8_seed0/int8_investigation/calibration_comparison.txt
"""

import struct
from itertools import combinations
from pathlib import Path

FOLDER = Path("outputs/jaymarks/yolo/m1_b8_seed0/int8_investigation")


def scales(path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:  # first line: the calibrator's name
        name, value = line.rsplit(": ", 1)
        values[name] = struct.unpack(">f", bytes.fromhex(value))[0]
    return values


def main():
    caches = {path.stem.removeprefix("calibration_640_"): scales(path)
              for path in sorted(FOLDER.glob("calibration_640_*.cache"))}
    common = set.intersection(*(set(values) for values in caches.values())) - {"images"}
    lines = [f"{len(caches)} calibrations ({', '.join(caches)}), {len(common)} tensors in all of them"]
    for first, second in combinations(caches, 2):
        different = sum(caches[first][name] != caches[second][name] for name in common)
        lines.append(f"   {first} vs {second}: {different} of {len(common)} scales differ")
    text = "\n".join(lines)
    (FOLDER / "calibration_comparison.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
