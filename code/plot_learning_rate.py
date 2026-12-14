"""How Ultralytics chose M1's learning rate (optimizer=auto), and how it varies over the epochs.

Rules read in the Ultralytics 8.4.224 source (engine/trainer.py: build_optimizer, _setup_train,
_setup_scheduler, _do_train), used for every M1 run:
  1. Optimizer. With optimizer=auto, lr0 given by the user is ignored. Ultralytics counts the
     optimizer steps: ceil(train images / max(batch, nbs)) * epochs, with nbs = 64 (nominal
     batch). Above 10 000 steps it takes MuSGD with lr 0.01; otherwise AdamW with
     lr0 = round(0.002 * 5 / (4 + number of classes), 6) and beta1 = 0.9. A fitted rule of thumb
     from Ultralytics, not a search: no learning-rate finder is run on our data.
  2. Gradient accumulation. The gradients of round(nbs / batch) batches are summed before each
     step: with batch 8, one step every 8 batches, an effective batch of 64.
  3. Warm-up. During the first warmup_epochs (3) the learning rate rises in a straight line from
     0 to its scheduled value, batch by batch (and the accumulation from 1 to 8).
  4. Schedule. During epoch k (0-based) the learning rate is lr0 * lf(k), with
     lf(k) = (1 - k / epochs) * (1 - lrf) + lrf: a straight line from lr0 down to lrf * lr0
     (lrf = 0.01) at the last epoch (cos_lr=False).
  5. Close mosaic. The mosaic augmentation is switched off for the last close_mosaic (10) epochs.

The script rebuilds the learning rate batch by batch from these rules and checks it against
the value Ultralytics logged at the end of each epoch (results.csv, lr/pg0), then plots it with
the validation mAP50-95 of each seed. Training data only; nothing is evaluated here.

Run from the project root:
  .venv/bin/python code/plot_learning_rate.py outputs/jetson_runs/m1_b8_seed0 outputs/jetson_runs/m1_b8_seed1 \
      outputs/jetson_runs/m1_b8_seed2
Outputs (outputs/jaymarks/analysis/):
  learning_rate.txt   the numbers of the rules above for M1, and the check against the logs
  learning_rate.pdf   learning rate per epoch (rebuilt and logged) and validation mAP50-95
"""

import argparse
import csv
import math
from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

OUTPUT_DIR = Path("outputs/jaymarks/analysis")
DATA_FILE = Path("data/processed/jaymarks/data.yaml")
TRAIN_IMAGES = Path("data/processed/jaymarks/images/train")
NOMINAL_BATCH = 64  # Ultralytics' nbs (not in args.yaml when left at its default)
FIGURE_WIDTH = 3.5  # inches: one IEEE column


def read_results(run_dir):
    with open(run_dir / "results.csv", encoding="utf-8") as csv_file:
        return [{key.strip(): float(value) for key, value in row.items()} for row in csv.DictReader(csv_file)]


def rebuilt_learning_rate(lr0, lrf, epochs, warmup_epochs, batches_per_epoch):
    """Learning rate of every batch, from rules 3 and 4."""
    warmup_batches = round(warmup_epochs * batches_per_epoch)
    rates = []
    for batch in range(epochs * batches_per_epoch):
        epoch = batch // batches_per_epoch
        scheduled = lr0 * ((1 - epoch / epochs) * (1 - lrf) + lrf)
        rates.append(np.interp(batch, [0, warmup_batches], [0, scheduled]) if batch <= warmup_batches else scheduled)
    return np.array(rates)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", type=Path, nargs="+", help="training run folders (first one: settings)")
    args = parser.parse_args()
    figure_style.apply()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    settings = yaml.safe_load((args.run_dirs[0] / "args.yaml").read_text(encoding="utf-8"))
    classes = len(yaml.safe_load(DATA_FILE.read_text(encoding="utf-8"))["names"])
    images = len(list(TRAIN_IMAGES.glob("*.jpg")))
    batch, epochs = settings["batch"], settings["epochs"]
    steps = math.ceil(images / max(batch, NOMINAL_BATCH)) * epochs
    lr0 = round(0.002 * 5 / (4 + classes), 6)
    batches_per_epoch = math.ceil(images / batch)
    accumulate = max(round(NOMINAL_BATCH / batch), 1)
    rates = rebuilt_learning_rate(lr0, settings["lrf"], epochs, settings["warmup_epochs"], batches_per_epoch)

    lines = ["Learning rate of M1 with optimizer=auto (Ultralytics 8.4.224). Training split only.", "",
             f"1. Optimizer steps = ceil({images} images / max(batch {batch}, nbs {NOMINAL_BATCH})) * {epochs} epochs "
             f"= {steps} (<= 10000) -> AdamW, beta1 0.9",
             f"   lr0 = round(0.002 * 5 / (4 + {classes} classes), 6) = {lr0} (args.yaml: {settings['lr0']}; "
             f"the lr0 0.01 asked for is ignored)",
             f"2. Accumulation: round({NOMINAL_BATCH} / {batch}) = {accumulate} batches per step "
             f"(effective batch {batch * accumulate}); weight decay {settings['weight_decay']}",
             f"3. Warm-up: {settings['warmup_epochs']:g} epochs = {round(settings['warmup_epochs'] * batches_per_epoch)} "
             f"batches ({batches_per_epoch} per epoch), from 0 to lr0",
             f"4. Linear decay to lrf * lr0 = {settings['lrf'] * lr0:.3g} (lrf {settings['lrf']}); "
             f"cosine schedule: {settings['cos_lr']}",
             f"5. Mosaic off for the last {settings['close_mosaic']} epochs", "",
             "Check: rebuilt learning rate at the last batch of each epoch against results.csv (lr/pg0)"]
    end_of_epoch = rates[batches_per_epoch - 1::batches_per_epoch]
    figure, axes = plt.subplots(figsize=(FIGURE_WIDTH, 2.4))
    axes.plot(np.arange(len(rates)) / batches_per_epoch, rates * 1e4, color="black", linewidth=1.0,
              label="rebuilt (each batch)", zorder=3)
    other = axes.twinx()
    for number, run_dir in enumerate(args.run_dirs):
        results = read_results(run_dir)
        logged = np.array([row["lr/pg0"] for row in results])
        gap = np.max(np.abs(logged - end_of_epoch[:len(logged)]) / logged)
        scores = [row["metrics/mAP50-95(B)"] for row in results]
        best = int(np.argmax(scores))
        lines.append(f"   {run_dir.name}: largest relative difference {100 * gap:.3f} % over {len(logged)} epochs; "
                     f"best val mAP50-95 {scores[best]:.3f} at epoch {best + 1}, last {scores[-1]:.3f}, "
                     f"epoch 125 {scores[124]:.3f}")
        if number == 0:
            axes.plot(np.arange(1, len(logged) + 1), logged * 1e4, "o", markersize=0.8, color="0.6",
                      label="logged (end of epoch)")
        other.plot(np.arange(1, len(scores) + 1), scores, linewidth=0.7, linestyle="--",
                   label="val mAP50-95" if number == 0 else None, color=("C0", "C1", "C2")[number % 3])
    axes.axvspan(epochs - settings["close_mosaic"], epochs, color="0.9", zorder=0)
    axes.set_xlabel("epoch")
    axes.set_ylabel(r"learning rate ($\times 10^{-4}$)")
    other.set_ylabel("val mAP50-95 (3 seeds)")
    other.set_ylim(0.3, 0.8)
    handles = axes.get_legend_handles_labels()[0] + other.get_legend_handles_labels()[0]
    axes.legend(handles=handles, frameon=False, fontsize=6, loc="lower center")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "learning_rate.pdf")
    lines += ["", "Grey band on the figure: last epochs, mosaic off. In the last epochs the step is tiny,",
              "so the model is only polished: a best epoch at or near the end comes with this schedule",
              "and does not show by itself that more epochs are needed."]
    text = "\n".join(lines)
    (OUTPUT_DIR / "learning_rate.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
