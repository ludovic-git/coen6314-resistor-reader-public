"""Compare M0 (HSV baseline) and M1 (YOLO) on the validation split: where each one fails, and why.

Reads the prediction files written by hsv_baseline.py, hsv_find_bands.py and yolo_read.py;
it does not run any model. Validation only: the test split is kept for the final evaluation.

1. Per colour (lecture 7, pp. 2-16 and 63-66): precision, recall and F1 of each colour from the
   band confusion matrices, then macro F1 (every colour counts the same, rare ones included)
   and micro F1 (every band counts the same, so frequent colours dominate).
2. Paired comparison of the exact value (lecture 7, pp. 76-78): on the same images, how many
   both models get right, only M0, only M1, neither. The difference M1 - M0 gets a 95 %
   interval by bootstrap over resistors (lecture 7, pp. 73-75): the 10 photos of a resistor
   are not independent, so whole resistors are resampled.
3. Subgroups (lecture 7, pp. 53-54): 4-band against 5-band resistors, resistors with a rare
   colour (blue, violet, grey, white, silver) against the others.
4. Error types (lecture 7, pp. 55-57): wrong number of bands; right number but some colours
   wrong (which pairs); right colours in the reverse order; exact.
5. Honest baseline (lecture 9, p. 106): always answer the most common value of the training
   resistors.

Run from the project root, after the three model scripts:
  .venv/bin/python code/compare_models.py outputs/jaymarks/yolo/<run name>
Outputs (outputs/jaymarks/analysis/):
  model_comparison.txt    the five analyses above
  colour_f1.pdf           F1 per colour, M0 (bands given) against M1 (matched bands)
"""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hsv_baseline import COLOURS, PROCESSED_DIR

HSV_DIR = Path("outputs/jaymarks/hsv_baseline")
OUTPUT_DIR = Path("outputs/jaymarks/analysis")
RARE = {"blue", "violet", "grey", "white", "silver"}
BOOTSTRAP_DRAWS = 2000


def read_csv(path):
    with open(path, encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def read_confusion(path):
    """{(true, predicted): bands} from a confusion file (rows: true colour, columns: predicted)."""
    counts = {}
    for row in read_csv(path):
        true = row.pop("true \\ predicted")
        for predicted, number in row.items():
            counts[(true, predicted)] = int(number)
    return counts


def colour_scores(confusion):
    """Precision, recall and F1 per colour, then macro and micro F1."""
    scores = {}
    for colour in COLOURS:
        right = confusion[(colour, colour)]
        said = sum(confusion[(true, colour)] for true in COLOURS)
        present = sum(confusion[(colour, predicted)] for predicted in COLOURS)
        precision = right / said if said else 0.0
        recall = right / present if present else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores[colour] = (precision, recall, f1, present)
    macro = np.mean([f1 for _, _, f1, present in scores.values() if present])
    # Micro F1 over single-label bands equals the share of bands with the right colour.
    micro = sum(confusion[(colour, colour)] for colour in COLOURS) / sum(confusion.values())
    return scores, macro, micro


def is_true(text):
    return text == "True"


def paired_difference_interval(m0, m1, resistor_of, seed=0):
    """95 % interval of accuracy(M1) - accuracy(M0) on exact values, resampling resistors."""
    by_resistor = defaultdict(list)
    for image_id in m0:
        by_resistor[resistor_of[image_id]].append((m0[image_id], m1[image_id]))
    groups = list(by_resistor.values())
    generator = random.Random(seed)
    differences = []
    for _ in range(BOOTSTRAP_DRAWS):
        drawn = [pair for _ in groups for pair in generator.choice(groups)]
        differences.append(sum(b - a for a, b in drawn) / len(drawn))
    differences.sort()
    return differences[int(0.025 * BOOTSTRAP_DRAWS)], differences[int(0.975 * BOOTSTRAP_DRAWS) - 1]


def error_type(true_colours, read_colours):
    true_colours, read_colours = true_colours.split(), read_colours.split()
    if read_colours == true_colours:
        return "exact sequence"
    if len(read_colours) != len(true_colours):
        return "wrong number of bands"
    if read_colours == true_colours[::-1]:
        return "right colours, reverse order"
    return "right number, some colours wrong"


def colour_swaps(rows):
    """Most frequent (true -> read) colour pairs in the images with the right number of bands."""
    swaps = Counter()
    for row in rows:
        true_colours, read_colours = row["true_colours"].split(), row["read_colours"].split()
        if len(true_colours) == len(read_colours):
            # Compare in the direction that matches best, so a reversed reading is not counted as swaps.
            backward = read_colours[::-1]
            if sum(a == b for a, b in zip(true_colours, backward)) > sum(a == b for a, b in zip(true_colours, read_colours)):
                read_colours = backward
            swaps.update((a, b) for a, b in zip(true_colours, read_colours) if a != b)
    return swaps


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("yolo_dir", type=Path, help="output folder of yolo_read.py for one run")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure_style.apply()

    metadata = {row["id"]: row for row in read_csv(PROCESSED_DIR / "metadata.csv")}
    resistor_of = {image_id: row["resistor"] for image_id, row in metadata.items()}
    m0_bands = read_confusion(HSV_DIR / "confusion_val.csv")
    m1_bands = read_confusion(args.yolo_dir / "confusion_val.csv")
    m0_rows = read_csv(HSV_DIR / "full_predictions_val.csv")
    m1_rows = read_csv(args.yolo_dir / "predictions_val.csv")
    lines = [f"M0 = HSV baseline (hsv_find_bands.py, no labels); M1 = YOLO ({args.yolo_dir.name}). "
             f"Validation: {len(m1_rows)} images, {len({row['resistor'] for row in m1_rows})} resistors.", ""]

    # --- 1. Per colour ---------------------------------------------------------------------
    m0_scores, m0_macro, m0_micro = colour_scores(m0_bands)
    m1_scores, m1_macro, m1_micro = colour_scores(m1_bands)
    lines += ["1. Colour of each band. M0: band outlines given (hsv_baseline.py); M1: bands it found and matched.",
              f"   {'colour':<7} {'bands':>5}  {'M0 P / R / F1':>17}  {'M1 P / R / F1':>17}"]
    for colour in COLOURS:
        p0, r0, f0, n0 = m0_scores[colour]
        p1, r1, f1, _ = m1_scores[colour]
        lines.append(f"   {colour:<7} {n0:>5}  {p0:5.2f} {r0:5.2f} {f0:5.2f}  {p1:5.2f} {r1:5.2f} {f1:5.2f}")
    lines += [f"   macro F1 (each colour counts the same): M0 {m0_macro:.3f}, M1 {m1_macro:.3f}",
              f"   micro F1 (each band counts the same):   M0 {m0_micro:.3f}, M1 {m1_micro:.3f}", ""]

    figure, axis = plt.subplots(figsize=(figure_style.COLUMN, 2.0))
    positions = np.arange(len(COLOURS))
    axis.bar(positions - 0.2, [m0_scores[colour][2] for colour in COLOURS], 0.4, label="M0, HSV (true band outlines)",
             color=figure_style.MODEL_COLOURS["M0"])
    axis.bar(positions + 0.2, [m1_scores[colour][2] for colour in COLOURS], 0.4, label="M1, YOLO26n (bands found)",
             color=figure_style.MODEL_COLOURS["M1"])
    figure_style.colour_ticks(axis, COLOURS, "x")
    axis.set_ylabel("F1 on validation bands")
    axis.set_ylim(0, 1.05)
    axis.legend(fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "colour_f1.pdf")
    plt.close(figure)

    # --- 2. Paired comparison of the exact value ---------------------------------------------
    m0_exact = {row["id"]: is_true(row["exact_value"]) for row in m0_rows}
    m1_exact = {row["id"]: is_true(row["exact_value"]) for row in m1_rows}
    pairs = Counter((m0_exact[image_id], m1_exact[image_id]) for image_id in m1_exact)
    low, high = paired_difference_interval(m0_exact, m1_exact, resistor_of)
    count = len(m1_exact)
    lines += ["2. Exact value, paired on the same images:",
              f"   both right {pairs[(True, True)]}, only M0 {pairs[(True, False)]}, "
              f"only M1 {pairs[(False, True)]}, neither {pairs[(False, False)]}",
              f"   M0 {100 * sum(m0_exact.values()) / count:.1f} %, M1 {100 * sum(m1_exact.values()) / count:.1f} %; "
              f"difference M1 - M0: 95 % interval over resistors {100 * low:+.1f} to {100 * high:+.1f} points", ""]

    # --- 3. Subgroups ----------------------------------------------------------------------
    lines.append("3. Exact value by subgroup (images; resistors in brackets):")
    groups = {"4 bands": lambda row: row["true_colours"].count(" ") == 3,
              "5 bands": lambda row: row["true_colours"].count(" ") == 4,
              "with a rare colour": lambda row: bool(RARE & set(row["true_colours"].split())),
              "without a rare colour": lambda row: not RARE & set(row["true_colours"].split())}
    for name, keep in groups.items():
        chosen = [row for row in m1_rows if keep(row)]
        ids = [row["id"] for row in chosen]
        resistors = len({row["resistor"] for row in chosen})
        lines.append(f"   {name:<22} {len(ids):>3} images ({resistors:>2}):  "
                     f"M0 {100 * np.mean([m0_exact[i] for i in ids]):5.1f} %   M1 {100 * np.mean([m1_exact[i] for i in ids]):5.1f} %")
    lines.append("")

    # --- 4. Error types --------------------------------------------------------------------
    lines.append("4. Error types (images):")
    for name, rows in [("M0", m0_rows), ("M1", m1_rows)]:
        types = Counter(error_type(row["true_colours"], row["read_colours"]) for row in rows)
        lines.append(f"   {name}: " + ", ".join(f"{kind} {number}" for kind, number in types.most_common()))
        swaps = colour_swaps(rows)
        lines.append(f"       most frequent colour swaps (true -> read): "
                     + ", ".join(f"{a}->{b} {number}" for (a, b), number in swaps.most_common(5)))
    lines.append("")

    # --- 5. Honest baseline ----------------------------------------------------------------
    train_values = Counter((row["value_ohms"], row["tolerance_percent"]) for row in metadata.values()
                           if row["split"] == "train")
    common, _ = train_values.most_common(1)[0]
    hits = sum((metadata[row["id"]]["value_ohms"], metadata[row["id"]]["tolerance_percent"]) == common
               for row in m1_rows)
    lines += [f"5. Most common training value ({float(common[0]):g} ohm, {common[1]} %), always answered: "
              f"{hits} / {count} validation images ({100 * hits / count:.1f} %)"]

    # --- 6. PC against Jetson ---------------------------------------------------------------
    # Same model and images; the PC runs PyTorch on its CPU (yolo_read.py), the Jetson runs
    # TensorRT on its GPU (jetson_tensorrt.py). Do they read the same colours?
    pc_reading = {row["id"]: row["read_colours"] for row in m1_rows}
    for precision in ["fp32", "fp16"]:
        path = args.yolo_dir / "tensorrt" / f"predictions_val_{precision}.csv"
        if path.exists():
            jetson_rows = read_csv(path)
            same = sum(row["read_colours"] == pc_reading[row["id"]] for row in jetson_rows)
            exact = sum(is_true(row["exact_value"]) for row in jetson_rows)
            lines.append(f"6. PC (PyTorch, CPU) against Jetson (TensorRT {precision.upper()}): same colour sequence on "
                         f"{same} / {len(jetson_rows)} images; exact value {exact} on the Jetson, "
                         f"{sum(m1_exact.values())} on the PC")

    text = "\n".join(lines)
    (OUTPUT_DIR / "model_comparison.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
