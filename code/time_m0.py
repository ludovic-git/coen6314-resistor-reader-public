"""Time M0 (the HSV baseline, full pipeline without labels) per image, on the PC or the Jetson.

The research question asks whether the learned model still beats the HSV pipeline under the
100 ms per frame target on the board. This script runs exactly hsv_find_bands.py's reading
(find the resistor, colour profile, cut the bands, colour costs, code-constrained decoder)
on every validation image and times it. Learning the colour models and the resistor
histogram from the training images happens once, before, and is not timed (as for M1, whose
training is not timed either). The first WARM_UP_IMAGES images are not timed.

M0 runs on the CPU only (NumPy and SciPy), on one process. Compare with jetson_tensorrt.py's
"whole reading in Python" time for M1.

Run from the project root (PC) or from ~/coen6314 (Jetson):
  .venv/bin/python code/time_m0.py
Output: printed, and written to outputs/jaymarks/hsv_baseline/timing_<machine>.txt
"""

import csv
import math
import platform
import statistics
import time

import numpy as np
from PIL import Image

from hsv_baseline import (EVALUATION_SPLIT, OUTPUT_DIR, PROCESSED_DIR, code_reading, colour_costs, colour_features,
                          decode, fit_colour_models, hsv_cone, load_bands)
from hsv_find_bands import colour_profile, cut_bands, find_resistor, fit_resistor_score

WARM_UP_IMAGES = 20


def read_one(image, models, resistor_score):
    """M0's reading of one image, as in hsv_find_bands.py; returns the value in ohms or None."""
    resistor = find_resistor(image, resistor_score)
    bands = cut_bands(colour_profile(hsv_cone(image), *resistor)) if resistor else []
    if len(bands) < 3:
        return None
    costs = colour_costs(models, np.array([colour for _, _, colour in bands]))
    return decode(code_reading(costs, [position for position, _, _ in bands]))


def main():
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}
    train_features, train_rows = colour_features("train", load_bands("train"))
    models = fit_colour_models(train_features, [colour for _, colour in train_rows])
    resistor_score = fit_resistor_score()

    times, exact = [], 0
    for number, image_id in enumerate(load_bands(EVALUATION_SPLIT)):
        image = Image.open(PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg").convert("RGB")
        start = time.perf_counter()
        value = read_one(image, models, resistor_score)
        elapsed = 1000 * (time.perf_counter() - start)
        if number >= WARM_UP_IMAGES:
            times.append(elapsed)
        exact += value is not None and math.isclose(value, float(metadata[image_id]["value_ohms"]))
    times.sort()
    machine = platform.node()
    text = (f"M0 (HSV, full pipeline) on {machine} ({platform.machine()}), CPU, one process\n"
            f"exact value {exact} / {number + 1} {EVALUATION_SPLIT} images\n"
            f"per image: median {statistics.median(times):.1f} ms, p95 {times[int(0.95 * len(times)) - 1]:.1f} ms "
            f"({len(times)} images after warm-up)")
    (OUTPUT_DIR / f"timing_{machine}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
