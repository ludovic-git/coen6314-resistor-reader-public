"""Look at a trained YOLO run: learning curves and the first-layer filters.

1. Learning curves (lecture 9, p. 105; lecture 10, p. 40 and p. 100, point 3): training and
   validation losses per epoch, and the validation mAP, from Ultralytics' results.csv. A
   validation loss that rises while the training loss falls would mean overfitting (the
   "training clinic", lecture 9, pp. 94-102). best.pt is the epoch chosen on validation.
2. First-layer filters (lecture 10, pp. 42 and 53): the first convolution sees the RGB pixels
   directly, so each of its 3 x 3 x 3 filters can be drawn as a tiny colour image. Some may
   respond to colours, others to edges; that is an interpretation to check, not a proof.

Run from the project root:
  .venv/bin/python code/inspect_yolo.py outputs/jetson_runs/<run name>
Outputs (outputs/jaymarks/yolo/<run name>/):
  learning_curves.pdf   losses (train and val) and validation mAP50 per epoch
  first_filters.pdf     the first-layer filters, each scaled to its own range
"""

import argparse
import csv
from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

OUTPUT_ROOT = Path("outputs/jaymarks/yolo")
FIGURE_WIDTH = 3.5  # inches: one IEEE column


def learning_curves(run_dir, output_dir):
    with open(run_dir / "results.csv", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    epochs = [int(row["epoch"]) for row in rows]
    figure, (losses, quality) = plt.subplots(2, 1, figsize=(FIGURE_WIDTH, 3.4), sharex=True)
    for name, colour in [("box_loss", "#2b5c8a"), ("cls_loss", "#c0392b")]:
        losses.plot(epochs, [float(row[f"train/{name}"]) for row in rows], color=colour, label=f"train {name}")
        losses.plot(epochs, [float(row[f"val/{name}"]) for row in rows], color=colour, linestyle="--",
                    label=f"val {name}")
    losses.set_ylabel("loss")
    losses.legend(fontsize=6, frameon=False, ncol=2)
    map50 = [float(row["metrics/mAP50(B)"]) for row in rows]
    quality.plot(epochs, map50, color="#333333", label="val mAP50")
    quality.plot(epochs, [float(row["metrics/mAP50-95(B)"]) for row in rows], color="#888888", label="val mAP50-95")
    best = int(np.argmax([float(row["metrics/mAP50-95(B)"]) for row in rows]))
    quality.axvline(epochs[best], color="#c0392b", linewidth=0.8, linestyle=":")
    quality.text(epochs[best], 0.45, f"highest val mAP50-95 (epoch {epochs[best]}) ", fontsize=6,
                 color="#c0392b", ha="right")
    quality.set_xlabel("epoch")
    quality.set_ylabel("validation")
    quality.set_ylim(0, 1)
    quality.legend(fontsize=6, frameon=False, loc="lower right", ncol=2)
    figure.tight_layout()
    figure.savefig(output_dir / "learning_curves.pdf")
    plt.close(figure)
    return epochs[best], len(rows)


def first_filters(weights, output_dir):
    network = YOLO(str(weights)).model.float()
    first = next(module for module in network.modules() if isinstance(module, torch.nn.Conv2d))
    filters = first.weight.detach().numpy()  # (number of filters, 3 colour channels, height, width)
    columns = 8
    rows = int(np.ceil(len(filters) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(FIGURE_WIDTH, FIGURE_WIDTH * rows / columns))
    for axis, kernel in zip(axes.flat, filters):
        image = kernel.transpose(1, 2, 0)  # height, width, RGB
        image = (image - image.min()) / (image.max() - image.min() + 1e-9)  # each filter on its own scale
        axis.imshow(image, interpolation="nearest")
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout(pad=0.2)
    figure.savefig(output_dir / "first_filters.pdf")
    plt.close(figure)
    return filters.shape


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="a training run folder (with results.csv and weights/)")
    args = parser.parse_args()
    output_dir = OUTPUT_ROOT / args.run_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_style.apply()
    best_epoch, epoch_count = learning_curves(args.run_dir, output_dir)
    shape = first_filters(args.run_dir / "weights" / "best.pt", output_dir)
    print(f"{epoch_count} epochs; highest validation mAP50-95 at epoch {best_epoch}; "
          f"first layer: {shape[0]} filters of {shape[1]} x {shape[2]} x {shape[3]}")


if __name__ == "__main__":
    main()
