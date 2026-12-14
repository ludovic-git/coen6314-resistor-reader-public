"""Reading direction: how often a colour code can be read both ways, and what the gaps and the value range fix.

A detector that finds every colour right can still read a resistor backwards: brown green
black red brown (15 kOhm, 1 %) read from the other end is brown red black green brown
(12 MOhm, 1 %), also a valid standard value. Only a cue outside the colours can choose.

1. Ambiguity of the colour code (no data, no model). Every valid code with a standard value
   (E24 for 4 bands, E96 or E24 for 5 bands, the decoder's plausibility() == 2) between
   1 Ohm and 10 MOhm: how many are still valid and standard when read backwards?
   The same count on the Jaymarks train and validation resistors (test never read).
2. The two cues of the decoder, learned on the training split only:
   - gap: log(gap before the last band / gap after the first band), on the 5-band photos,
     from the upright boxes around the true bands; above 0 = the tolerance band follows the
     larger gap;
   - value range: share of training resistors per decade of ohms.
3. Old decoder against the decoder with cues, on the same validation images, for the
   three pipelines: exact value, the images that change, and a 95 % interval of the
   difference by bootstrap over resistors (lecture 7, pp. 73-78). Variants: both cues, gap
   only, value range only.

Run from the project root, after hsv_baseline.py, hsv_find_bands.py and yolo_read.py, each
without and with --cues, --cues gap and --cues range:
  .venv/bin/python code/reading_direction.py outputs/jaymarks/yolo/m1_b8_seed0
Outputs (outputs/jaymarks/analysis/):
  reading_direction.txt   the three analyses above
  reading_gaps.pdf        gap cue on the 5-band training and validation photos
"""

import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from band_labels import format_ohms
from compare_models import is_true, paired_difference_interval, read_csv
from hsv_baseline import (COLOURS, DIGIT_OF_COLOUR, EXPONENT_OF_COLOUR, PROCESSED_DIR, TOLERANCE_COLOURS, along_axis,
                          decode, fit_reading_cues, gap_log_ratio, load_bands, plausibility)

HSV_DIR = Path("outputs/jaymarks/hsv_baseline")
OUTPUT_DIR = Path("outputs/jaymarks/analysis")
LOWEST, HIGHEST = 1.0, 10e6  # the usual range of through-hole resistors, in ohms
FIGURE_WIDTH = 3.5  # inches: one IEEE column


def all_standard_codes(band_count):
    """Every reading with plausibility 2 (valid code, standard value) between LOWEST and HIGHEST."""
    digits = [colour for colour in COLOURS if colour in DIGIT_OF_COLOUR]
    codes = []
    for colours in itertools.product(digits, repeat=band_count - 2):
        for multiplier in EXPONENT_OF_COLOUR:
            for tolerance in sorted(TOLERANCE_COLOURS):
                reading = [*colours, multiplier, tolerance]
                if plausibility(reading) == 2 and LOWEST <= decode(reading) <= HIGHEST:
                    codes.append(reading)
    return codes


def true_gaps(split):
    """Gap cue of each 5-band photo of a split, in the true reading direction, with its resistor."""
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        resistor_of = {row["id"]: row["resistor"] for row in csv.DictReader(csv_file)}
    gaps = []
    for image_id, bands in load_bands(split).items():
        if len(bands) == 5:
            boxes = [[(min(x for x, _ in points), min(y for _, y in points)),
                      (max(x for x, _ in points), max(y for _, y in points))] for _, points in bands]
            order, positions = along_axis(boxes)
            backward = order[0] == len(bands) - 1
            gaps.append((resistor_of[image_id], -gap_log_ratio(positions) if backward else gap_log_ratio(positions)))
    return gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("yolo_dir", type=Path, help="outputs/jaymarks/yolo/<run name>")
    args = parser.parse_args()
    figure_style.apply()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cues = fit_reading_cues()
    lines = ["Reading direction. Validation only; the test split is never read.", ""]

    # --- 1. Ambiguity of the colour code ----------------------------------------------------
    lines.append(f"1. Standard codes between {format_ohms(LOWEST)} and {format_ohms(HIGHEST)} that are "
                 "also valid and standard when read backwards")
    for band_count in (4, 5):
        codes = all_standard_codes(band_count)
        by_tolerance = defaultdict(lambda: [0, 0])
        range_prefers_true = 0
        for reading in codes:
            reverse = reading[::-1]
            ambiguous = plausibility(reverse) == 2
            by_tolerance[reading[-1]][0] += ambiguous
            by_tolerance[reading[-1]][1] += 1
            if ambiguous:
                share = cues["decade_log_share"]
                range_prefers_true += (share[math.floor(math.log10(decode(reading)))]
                                       > share[math.floor(math.log10(decode(reverse)))])
        ambiguous_total = sum(count for count, _ in by_tolerance.values())
        lines.append(f"   {band_count} bands: {ambiguous_total} / {len(codes)} codes "
                     f"({100 * ambiguous_total / len(codes):.1f} %) can be read both ways")
        for tolerance, (count, total) in sorted(by_tolerance.items()):
            lines.append(f"      tolerance {tolerance:<7} {count:>4} / {total:<4} ({100 * count / total:5.1f} %)")
        if ambiguous_total:
            lines.append(f"      the value-range cue picks the code itself for {range_prefers_true} / {ambiguous_total} "
                         "(about half: over all codes it is a bet on common values, not a physical cue)")
    sequences = defaultdict(set)
    for split in ("train", "val"):
        for image_id, bands in load_bands(split).items():
            sequences[split].add(tuple(colour for colour, _ in bands))
    for split in ("train", "val"):
        ambiguous = [sequence for sequence in sequences[split] if plausibility(list(sequence[::-1])) == 2]
        lines.append(f"   Jaymarks {split}: {len(ambiguous)} / {len(sequences[split])} resistors can be read both ways"
                     + (": " + ", ".join(f"{format_ohms(decode(list(sequence)))} <-> "
                                          f"{format_ohms(decode(list(sequence[::-1])))}"
                                          for sequence in sorted(ambiguous)) if split == "val" else ""))
    lines.append("")

    # --- 2. The two cues ----------------------------------------------------------------------
    gaps = {split: true_gaps(split) for split in ("train", "val")}
    slope = 2 * cues["gap_mean"] / cues["gap_spread"] ** 2
    lines.append("2. Cues learned on the training split")
    lines.append(f"   Gap, x = log(gap before the tolerance band / gap at the other end), 5-band photos: "
                 f"mean {cues['gap_mean']:.3f}, spread {cues['gap_spread']:.3f} "
                 f"(the tolerance gap is {100 * (math.exp(cues['gap_mean']) - 1):.0f} % larger on average)")
    lines.append(f"   Log-likelihood ratio of a direction = {slope:.1f} * x")
    for split in ("train", "val"):
        values = np.array([gap for _, gap in gaps[split]])
        lines.append(f"   {split}: x > 0 on {int((values > 0).sum())} / {len(values)} photos "
                     f"({100 * (values > 0).mean():.1f} %)")
    by_resistor = defaultdict(list)
    for resistor, gap in gaps["val"]:
        by_resistor[resistor].append(gap)
    for resistor, values in sorted(by_resistor.items()):
        if min(values) <= 0:
            lines.append(f"   val {resistor}: x from {min(values):+.2f} to {max(values):+.2f}, "
                         f"median {np.median(values):+.2f} (gap cue weak or wrong)")
    lines.append("   Value range, share of the " f"{cues['train_resistors']} training resistors per decade "
                 "(+1 per decade):")
    lines.append("      " + ", ".join(f"{format_ohms(10.0 ** decade)}: {math.exp(share):.3f}"
                                     for decade, share in cues["decade_log_share"].items() if -1 <= decade <= 8))
    lines.append("")

    # --- 3. Old decoder against the decoder with cues ---------------------------------------
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        resistor_of = {row["id"]: row["resistor"] for row in csv.DictReader(csv_file)}
    lines.append("3. Exact value on validation, old decoder against the decoder with cues, same images")
    pipelines = [("M0, bands given", HSV_DIR / "predictions_val{}.csv"),
                 ("M0, full (no labels)", HSV_DIR / "full_predictions_val{}.csv"),
                 ("M1 (YOLO)", args.yolo_dir / "predictions_val{}.csv")]
    for name, pattern in pipelines:
        old = {row["id"]: is_true(row["exact_value"]) for row in read_csv(str(pattern).format(""))}
        lines.append(f"   {name}: old decoder {sum(old.values())} / {len(old)}")
        for variant, suffix in [("both cues", "_cues"), ("gap only", "_cues_gap"), ("range only", "_cues_range")]:
            new = {row["id"]: is_true(row["exact_value"]) for row in read_csv(str(pattern).format(suffix))}
            gained = sum(new[image] and not old[image] for image in old)
            lost = sum(old[image] and not new[image] for image in old)
            low, high = paired_difference_interval({i: int(v) for i, v in old.items()},
                                                   {i: int(v) for i, v in new.items()}, resistor_of)
            lines.append(f"      {variant:<11} {sum(new.values()):>3} / {len(new)}   "
                         f"gained {gained}, lost {lost}; difference 95 % interval over resistors "
                         f"{100 * low:+.1f} to {100 * high:+.1f} points")
    lines.append("   Not a clean measurement: a first version, where the value range could also change the colours,")
    lines.append("   was rejected after looking at these validation results. Only the test split, read once,")
    lines.append("   will say whether the gain holds.")

    text = "\n".join(lines)
    (OUTPUT_DIR / "reading_direction.txt").write_text(text + "\n", encoding="utf-8")
    print(text)

    # --- Figure: gap cue -----------------------------------------------------------------------
    figure, axes = plt.subplots(figsize=(FIGURE_WIDTH, 2.2))
    bins = np.linspace(-0.3, 0.45, 31)
    axes.hist([gap for _, gap in gaps["train"]], bins=bins, color="0.6", label="train (5-band photos)")
    axes.hist([gap for _, gap in gaps["val"]], bins=bins, histtype="step", color="black", linewidth=1.2,
              label="val")
    axes.axvline(0, color="black", linestyle=":", linewidth=0.8)
    axes.set_xlabel("log(gap before tolerance band / gap at other end)")
    axes.set_ylabel("photos")
    axes.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "reading_gaps.pdf")


if __name__ == "__main__":
    main()
