"""Compare M1 trained in other ways with M1 itself, on the same validation photos.

Each run changes one thing against M1 (seed 0): the share of training resistors (learning
curve), one augmentation removed (ablation), the network size, the learning rate or the
class weights of the loss. Every run is read the same
way with yolo_read.py: the old decoder and the main reading (direction cues + band
repair). The yardstick is the seed spread: seeds 0, 1 and 2 of M1 differ by about 1 photo.
These runs evaluate M1; none of them replaces it for the test. Validation only.

Run from the project root, after yolo_read.py on each run (without options and with --cues --repair):
  .venv/bin/python code/compare_trainings.py
Outputs (outputs/jaymarks/analysis/):
  trainings.txt          one line per run, and each run against M1 (bootstrap over resistors)
  learning_curve.pdf     exact value against the share of training resistors
"""

import csv
import statistics
from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_models import is_true, paired_difference_interval, read_csv
from hsv_baseline import PROCESSED_DIR

YOLO_DIR = Path("outputs/jaymarks/yolo")
RUNS_DIR = Path("outputs/jetson_runs")
OUTPUT_DIR = Path("outputs/jaymarks/analysis")
REFERENCE = "m1_b8_seed0"
SEEDS = ["m1_b8_seed0", "m1_b8_seed1", "m1_b8_seed2"]
# (run, what changes, share of training resistors)
RUNS = [("m1_b8_seed0", "M1 (reference)", 1.0), ("m1_b8_seed1", "seed 1", 1.0), ("m1_b8_seed2", "seed 2", 1.0),
        ("m1_share25", "25 % of the training resistors", 0.25), ("m1_share50", "50 % of the training resistors", 0.5),
        ("m1_no_colour_aug", "no colour augmentation", 1.0), ("m1_no_flips", "no flips", 1.0),
        ("m1s_b4_seed0", "YOLO26s, batch 4 (larger model)", 1.0),
        # learning rate (auto: AdamW 0.000625), then class weights in the classification loss
        ("m1_lr0003125", "learning rate 0.0003125 (x0.5)", 1.0), ("m1_lr00125", "learning rate 0.00125 (x2)", 1.0),
        ("m1_lr0025", "learning rate 0.0025 (x4)", 1.0),
        ("m1_clspw05", "class weights, cls_pw 0.5", 1.0), ("m1_clspw10", "class weights, cls_pw 1.0", 1.0),
        ("m1_e300", "300 epochs (auto learning rate)", 1.0)]
TRAIN_RESISTORS = 88  # Jaymarks training split
FIGURE_WIDTH = 3.5  # inches: one IEEE column


def exact(run, suffix):
    path = YOLO_DIR / run / f"predictions_val{suffix}.csv"
    return {row["id"]: int(is_true(row["exact_value"])) for row in read_csv(path)} if path.exists() else None


def best_map(run):
    with open(RUNS_DIR / run / "results.csv", encoding="utf-8") as csv_file:
        rows = [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(csv_file)]
    scores = [float(row["metrics/mAP50-95(B)"]) for row in rows]
    best = max(range(len(scores)), key=scores.__getitem__)
    return scores[best], best + 1


def main():
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        resistor_of = {row["id"]: row["resistor"] for row in csv.DictReader(csv_file)}
    reference = exact(REFERENCE, "_cues_repair")
    lines = ["M1 trained in other ways, validation, 190 photos. Exact value: old decoder / "
             "main reading (cues + repair).", "Against M1 (seed 0), main reading, same photos: "
             "photos gained and lost, 95 % interval of the difference by bootstrap over resistors.", ""]
    main_counts = {}
    for run, label, _ in RUNS:
        old, new = exact(run, ""), exact(run, "_cues_repair")
        if old is None or new is None:
            lines.append(f"   {label:<32} (not run)")
            continue
        main_counts[run] = sum(new.values())
        score, epoch = best_map(run)
        line = (f"   {label:<32} exact value {sum(old.values()):>3} / {main_counts[run]:>3}; "
                f"best val mAP50-95 {score:.4f} (epoch {epoch})")
        if run != REFERENCE:
            low, high = paired_difference_interval(reference, new, resistor_of)
            line += (f"; vs M1 +{sum(new[i] > reference[i] for i in new)} / -{sum(new[i] < reference[i] for i in new)},"
                     f" {100 * low:+.1f} to {100 * high:+.1f} points")
        lines.append(line)
    seeds = [main_counts[run] for run in SEEDS if run in main_counts]
    if len(seeds) > 1:
        lines += ["", f"Seed spread, main reading: mean {statistics.mean(seeds):.1f}, "
                      f"standard deviation {statistics.stdev(seeds):.1f} (seeds 0, 1, 2)"]
    text = "\n".join(lines)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "trainings.txt").write_text(text + "\n", encoding="utf-8")
    print(text)

    curve = [(share, main_counts[run]) for run, _, share in RUNS if run in main_counts and share < 1]
    if curve and seeds:
        figure_style.apply()
        figure, axes = plt.subplots(figsize=(FIGURE_WIDTH, 1.9))
        shares = [share for share, _ in curve] + [1.0]
        colour = figure_style.MODEL_COLOURS["M1"]
        axes.plot(shares, [count for _, count in curve] + [statistics.mean(seeds)], "-", color=colour, linewidth=0.8)
        axes.plot([share for share, _ in curve], [count for _, count in curve], "^", color=colour, markersize=4)
        axes.plot([1.0] * len(seeds), seeds, "^", color=colour, markersize=3, label="100 %: seeds 0, 1, 2 (line: mean)")
        for share, count in curve:
            axes.annotate(f"{count}", (share, count), xytext=(5, -2), textcoords="offset points", fontsize=5.5)
        axes.legend(loc="lower right", fontsize=5.5)
        axes.set_xticks(shares, [f"{round(100 * share)} %\n({round(TRAIN_RESISTORS * share)} resistors)" for share in shares])
        axes.set_xlabel("share of the training resistors")
        axes.set_ylabel("exact value (/190)")
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / "learning_curve.pdf")


if __name__ == "__main__":
    main()
