"""Compare the post-processing options of M0 and M1 on the same validation images.

The networks and the colour models never change here: every variant reads the same model
outputs, with another decoding. Reads the prediction files written by hsv_find_bands.py and
yolo_read.py with their options; it runs no model. Validation only: the test split is never read.

For each variant: exact value, right number of bands, and, against the reference (the old
old decoder), the images gained and lost and a 95 % interval of the difference by
bootstrap over resistors (lecture 7, pp. 73-78).

Seeds: with --seeds, the same M1 variants for each training seed alone, to show how much
the result moves when only the seed changes.

Run from the project root, after the model scripts with their options:
  .venv/bin/python code/compare_post_processing.py outputs/jaymarks/yolo/m1_b8_seed0 \
      --seeds outputs/jaymarks/yolo/m1_b8_seed1 outputs/jaymarks/yolo/m1_b8_seed2
Output: outputs/jaymarks/analysis/post_processing.txt
"""

import argparse
import csv
import statistics
from pathlib import Path

from results_io import HSV_DIR, is_true, paired_difference_interval, read_csv
from hsv_baseline import PROCESSED_DIR

OUTPUT_DIR = Path("outputs/jaymarks/analysis")
# (label, file suffix); the first one is the reference.
M0_VARIANTS = [("old decoder", ""), ("+ direction cues", "_cues"),
               ("+ cues + band repair", "_cues_repair"), ("band repair only", "_repair")]
M1_VARIANTS = [("old decoder", ""), ("+ direction cues", "_cues"),
               ("+ cues + band repair", "_cues_repair"), ("+ cues + mirrored image", "_cues_tta"),
               ("+ cues + repair + mirrored", "_cues_repair_tta"), ("band repair only", "_repair"),
               ("+ cues + repair + 3 seeds", "_cues_repair_ens3"),
               ("+ cues + repair + mirrored + 3 seeds", "_cues_repair_tta_ens3")]
SEED_VARIANTS = [("old decoder", ""), ("+ direction cues", "_cues"), ("+ cues + repair", "_cues_repair"),
                 ("+ cues + repair + mirrored", "_cues_repair_tta")]


def compare(name, pattern, variants, resistor_of):
    lines = [f"{name}"]
    reference = None
    for label, suffix in variants:
        path = Path(str(pattern).format(suffix))
        if not path.exists():
            lines.append(f"   {label:<38} (not run)")
            continue
        rows = {row["id"]: row for row in read_csv(path)}
        exact = {image: int(is_true(row["exact_value"])) for image, row in rows.items()}
        count_right = sum(is_true(row["band_count_right"]) for row in rows.values())
        line = (f"   {label:<38} exact value {sum(exact.values()):>3} / {len(exact)}, "
                f"right number of bands {count_right:>3}")
        if reference is None:
            reference = exact
        else:
            gained = sum(exact[image] > reference[image] for image in exact)
            lost = sum(exact[image] < reference[image] for image in exact)
            low, high = paired_difference_interval(reference, exact, resistor_of)
            line += f"; vs old: +{gained} / -{lost}, 95 % interval {100 * low:+.1f} to {100 * high:+.1f} points"
        lines.append(line)
    return lines


def seed_spread(yolo_dirs):
    """Exact value of each seed alone, per variant, with the mean and the spread over seeds."""
    lines = [f"M1, each seed alone ({', '.join(path.name for path in yolo_dirs)})"]
    for label, suffix in SEED_VARIANTS:
        counts = [sum(is_true(row["exact_value"]) for row in read_csv(path / f"predictions_val{suffix}.csv"))
                  for path in yolo_dirs]
        lines.append(f"   {label:<38} {' / '.join(f'{count:>3}' for count in counts)}; "
                     f"mean {statistics.mean(counts):.1f}, standard deviation {statistics.stdev(counts):.1f}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("yolo_dir", type=Path, help="outputs/jaymarks/yolo/<run name>")
    parser.add_argument("--seeds", type=Path, nargs="*", default=[], help="outputs of the other seeds")
    args = parser.parse_args()
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        resistor_of = {row["id"]: row["resistor"] for row in csv.DictReader(csv_file)}
    lines = ["Post-processing on validation: same model outputs, other decodings.", ""]
    lines += compare("M0, HSV (no labels)", HSV_DIR / "full_predictions_val{}.csv", M0_VARIANTS, resistor_of)
    lines.append("")
    lines += compare("M1, YOLO26n", args.yolo_dir / "predictions_val{}.csv", M1_VARIANTS, resistor_of)
    if args.seeds:
        lines += [""] + seed_spread([args.yolo_dir, *args.seeds])
    lines += ["", "The options were designed after looking at validation errors; their thresholds come from",
              "the training photos. Validation is therefore optimistic; the test split, read once, decides."]
    text = "\n".join(lines)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "post_processing.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
