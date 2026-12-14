"""Two plots of the Jetson measurements, from files already saved; nothing is run here.

1. Accuracy against network time and against board power, one point per input size and
   precision (resolution_summary.txt, written by jetson_resolution.py).
2. What INT8 changes: for the photos where FP16 and INT8 find the same number of bands, each
   band's colour in FP16 (rows) against its colour in INT8 (columns), at 640 and 480 px
   (predictions_val_<size>_<precision>.csv, chosen reader).
Validation only; the test split is never read.

Run from the project root:
  .venv/bin/python code/deployment_plots.py
Outputs (outputs/jaymarks/analysis/):
  deployment_tradeoff.pdf   exact values against network time and board power
  int8_changes.pdf          FP16 colour -> INT8 colour, 640 and 480 px
  int8_changes.txt          the counts of the second figure
"""

import csv
import re
from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hsv_baseline import COLOURS

TENSORRT = Path("outputs/jaymarks/yolo/m1_b8_seed0/tensorrt")
OUTPUT_DIR = Path("outputs/jaymarks/analysis")
LINE = re.compile(r"(\d+) px (\w+): exact value\s+(\d+) /.*network median\s+([\d.]+) ms.*?([\d.]+) W")
MARKERS = {"FP32": "D", "FP16": "o", "INT8": "^"}


def readings(size, precision):
    with open(TENSORRT / f"predictions_val_{size}_{precision}.csv", encoding="utf-8") as csv_file:
        return {row["id"]: row["read_colours"].split() for row in csv.DictReader(csv_file)}


def main():
    figure_style.apply()
    points = [(int(size), precision, int(exact), float(time), float(power))
              for size, precision, exact, time, power in LINE.findall(
                  (TENSORRT / "resolution_summary.txt").read_text(encoding="utf-8"))]

    # --- 1. Accuracy against time and power -------------------------------------------------
    figure, axes = plt.subplots(1, 2, figsize=(7.16, 2.0))
    for axis, column, label in ((axes[0], 3, "network time, median (ms)"), (axes[1], 4, "board power (W)")):
        for point in points:
            axis.scatter(point[column], point[2], marker=MARKERS[point[1]], color="#333333", s=14)
            axis.annotate(f"{point[0]} {point[1]}", (point[column], point[2]), fontsize=5.5,
                          xytext=(3, 2), textcoords="offset points")
        axis.set_xlabel(label)
        axis.set_ylabel("exact values (of 190)")
        axis.set_ylim(50, 200)
        axis.margins(x=0.18)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "deployment_tradeoff.pdf")
    plt.close(figure)

    # --- 2. FP16 colour -> INT8 colour ------------------------------------------------------
    figure, axes = plt.subplots(1, 2, figsize=(7.16, 3.2))
    lines = ["FP16 colour (rows) -> INT8 colour (columns), bands of the photos where both find "
             "the same number of bands"]
    for axis, size in zip(axes, (640, 480)):
        fp16, int8 = readings(size, "fp16"), readings(size, "int8")
        counts = np.zeros((len(COLOURS), len(COLOURS)), dtype=int)
        for image_id, colours in fp16.items():
            if len(colours) == len(int8[image_id]):
                for before, after in zip(colours, int8[image_id]):
                    counts[COLOURS.index(before), COLOURS.index(after)] += 1
        changed = counts.sum() - np.trace(counts)
        shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        axis.imshow(shares, cmap="Greys", vmin=0, vmax=1)
        for row in range(len(COLOURS)):
            for column in range(len(COLOURS)):
                if counts[row, column]:
                    axis.text(column, row, counts[row, column], ha="center", va="center", fontsize=5,
                              color="white" if shares[row, column] > 0.5 else "black")
        axis.set_xticks(range(len(COLOURS)), COLOURS, rotation=90)
        axis.set_yticks(range(len(COLOURS)), COLOURS)
        axis.set_xlabel("colour in INT8")
        axis.set_ylabel("colour in FP16")
        axis.set_title(f"{size} px: {changed} of {counts.sum()} bands change colour", fontsize=7)
        lines += ["", f"{size} px: {changed} of {counts.sum()} bands change colour; largest changes:"]
        moves = sorted(((counts[a, b], COLOURS[a], COLOURS[b]) for a in range(len(COLOURS))
                        for b in range(len(COLOURS)) if a != b and counts[a, b]), reverse=True)
        lines += [f"   {before} -> {after}: {count}" for count, before, after in moves[:8]]
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "int8_changes.pdf")
    plt.close(figure)
    text = "\n".join(lines)
    (OUTPUT_DIR / "int8_changes.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
