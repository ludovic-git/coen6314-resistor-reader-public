"""LaTeX tables for the Dec. 6 report (models, evaluation and insights), from the result files.

Every number is read from the files written by the model scripts, so the report cannot drift
from the results (same rule as make_report_tables.py):
  - outputs/jaymarks/hsv_baseline/   M0: confusion_val.csv, full_predictions_val.csv, timing_*.txt
  - outputs/jaymarks/yolo/<run>/     M1: confusion_val.csv, predictions_val.csv, tensorrt/summary.txt
  - outputs/jaymarks/analysis/       m1_probes.txt, trainings.txt (compare_trainings.py)

Run from the project root, after the model and analysis scripts:
  .venv/bin/python code/make_model_tables.py outputs/jaymarks/yolo/m1_b8_seed0
Outputs (latex/images_and_graphs/plots/):
  table_models.tex   every reading on validation, with 95 % intervals over resistors: M0, M1
                     (old decoder), M0, M0b, H1, M1 with the direction cues, M0 and M1 with
                     the band repair and the mirrored photo, and the true-outline readings
                     (merged with table_baselines on 2026-12-06)
  table_deploy.tex   accuracy, time per image and power: M0 on both CPUs, M1 on the PC (PyTorch FP32)
                     and on the Jetson in FP32, FP16 and INT8 at 640, 480 and 320 px
                     (merged with table_resolution on 2026-12-06)
  table_probes.tex   M1 on modified validation images (robustness and occlusion), in two columns
  table_baselines.tex who finds the bands and who names the colours: M0, M0b, H1, M1
  table_resolution.tex M1 at other input sizes and in INT8 on the Jetson
  table_trainings.tex  M1 trained in other ways: data share, augmentation, size, learning rate
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

from results_io import HSV_DIR, colour_scores, read_confusion, read_csv
from yolo_read import bootstrap_interval

OUTPUT_DIR = Path("latex/images_and_graphs/plots")


def percent(share):
    return f"{100 * share:.1f}"


def model_row(name, rows, confusion):
    """One table row: macro F1 of the band colours, then image-level shares with intervals."""
    for row in rows:
        for key in ("band_count_right", "exact_sequence", "exact_value"):
            row[key] = row[key] == "True"
    count = len(rows)
    cells = [name, f"{colour_scores(confusion)[1]:.2f}"]
    for key in ("band_count_right", "exact_value"):
        share = sum(row[key] for row in rows) / count
        low, high = bootstrap_interval(rows, key)
        cells.append(f"{percent(share)} [{percent(low)}, {percent(high)}]")
    by_resistor = defaultdict(list)
    for row in rows:
        by_resistor[row["resistor"]].append(row["exact_value"])
    majority = sum(sum(values) > len(values) / 2 for values in by_resistor.values())
    cells.append(f"{majority} / {len(by_resistor)}")
    return " & ".join(cells) + r" \\"


def exact_cell(path):
    """Exact value in % with its 95 % interval over resistors, from a prediction file."""
    rows = read_csv(path)
    for row in rows:
        row["exact_value"] = row["exact_value"] == "True"
    low, high = bootstrap_interval(rows, "exact_value")
    share = sum(row["exact_value"] for row in rows) / len(rows)
    return f"{percent(share)} [{percent(low)}, {percent(high)}]"


def share_cell(rows, key):
    """Share in % with its 95 % interval over resistors, or -- when the file has no such column."""
    if key not in rows[0]:
        return "--"
    values = [dict(row, **{key: row[key] == "True"}) for row in rows]
    low, high = bootstrap_interval(values, key)
    share = sum(row[key] for row in values) / len(values)
    return f"{percent(share)} [{percent(low)}, {percent(high)}]"


def reading_row(name, bands_by, colours_by, path, f1="--"):
    """One row of the merged model table, from a prediction file."""
    rows = read_csv(path)
    exact = sum(row["exact_value"] == "True" for row in rows)
    return (f"{name} & {bands_by} & {colours_by} & {f1} & {share_cell(rows, 'band_count_right')} & "
            f"{share_cell(rows, 'exact_value')} & {exact} \\\\")


def number(pattern, text):
    return float(re.search(pattern, text).group(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("yolo_dir", type=Path, help="output folder of yolo_read.py for one run")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Every reading on validation (merged models + baselines table, 2026-12-06) ----------------
    relative_dir, hybrid_dir = Path("outputs/jaymarks/hsv_relative"), Path("outputs/jaymarks/hybrid")
    m0_f1 = f"{colour_scores(read_confusion(HSV_DIR / 'confusion_val.csv'))[1]:.2f}"
    m1_f1 = f"{colour_scores(read_confusion(args.yolo_dir / 'confusion_val.csv'))[1]:.2f}"
    def group(title):
        return [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{{title}}} \\"]
    table = [r"\begin{tabular}{@{}lllcccc@{}}", r"\toprule",
             r"Reading & Band & Colour & Conditional & Correct band & Exact value & Exact \\",
             r" & detection & classification & macro F1 & count (\%) & accuracy (\%) & (/190) \\",
             *group("Initial decoder"),
             reading_row("M0, HSV", "M0 profile", "HSV", HSV_DIR / "full_predictions_val.csv", m0_f1),
             reading_row("M1, YOLO26n", "YOLO", "YOLO", args.yolo_dir / "predictions_val.csv", m1_f1),
             *group("With the direction cues"),
             reading_row("M0, HSV", "M0 profile", "HSV", HSV_DIR / "full_predictions_val_cues.csv"),
             reading_row("M0b, band + body", "M0 profile", "Lab, band + body",
                         relative_dir / "predictions_val_full_lab_body.csv"),
             reading_row("H1, hybrid", "YOLO", "HSV", hybrid_dir / "predictions_val_cues.csv"),
             reading_row("M1, YOLO26n", "YOLO", "YOLO", args.yolo_dir / "predictions_val_cues.csv"),
             *group("With the direction cues and the band repair"),
             reading_row("M0, HSV", "M0 + spacing", "HSV", HSV_DIR / "full_predictions_val_cues_repair.csv"),
             reading_row("M1, chosen reader", "YOLO + spacing", "YOLO",
                         args.yolo_dir / "predictions_val_cues_repair.csv"),
             reading_row("M1 + mirrored photo", "YOLO + spacing", "YOLO, 2 passes",
                         args.yolo_dir / "predictions_val_cues_repair_tta.csv"),
             *group("True band outlines given (oracle), with the direction cues"),
             reading_row("M0 colours", "labels", "HSV", HSV_DIR / "predictions_val_cues.csv"),
             reading_row("M0b colours", "labels", "Lab, band + body",
                         relative_dir / "predictions_val_outlines_lab_body.csv"),
             r"\bottomrule", r"\end{tabular}"]
    (OUTPUT_DIR / "table_models.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

    # --- Deployment: PC and Jetson, every size and precision (merged with resolution, 2026-12-06) --
    tensorrt = args.yolo_dir / "tensorrt"
    rows = []
    for path in sorted(HSV_DIR.glob("timing_*.txt"), reverse=True):  # PC first
        text = path.read_text(encoding="utf-8")
        machine = "Jetson CPU" if "aarch64" in text else "PC CPU"
        rows.append(f"M0, HSV & {machine} & -- & -- & -- / {int(number(r'exact value (\d+) /', text))} & -- & -- & "
                    f"{number(r'median ([\d.]+) ms', text):.0f} & {number(r'p95 ([\d.]+) ms', text):.0f} & -- \\\\")
    for path in sorted(args.yolo_dir.glob("timing_*.txt")):  # M1 on the PC, PyTorch on the CPU
        text = path.read_text(encoding="utf-8")
        rows.append(f"M1 & PC CPU, PyTorch & FP32 & 640 & {int(number(r'exact value (\d+) /', text))} / -- & -- & "
                    f"{number(r'network alone: median ([\d.]+) ms', text):.1f} & "
                    f"{number(r'whole reading: median ([\d.]+) ms', text):.1f} & "
                    f"{number(r'whole reading: .*?p95 ([\d.]+) ms', text):.1f} & -- \\\\")
    # Whole reading with the chosen reader, measured engines at 640 px (jetson_time_precisions.py).
    whole = {match.group(1): (match.group(2), match.group(3)) for match in re.finditer(
        r"(\w+): exact value \d+ / 190; whole reading median\s+([\d.]+) ms, p95\s+([\d.]+) ms",
        (args.yolo_dir / "precision_timing" / "precision_timing.txt").read_text(encoding="utf-8"))}
    resolution = (tensorrt / "resolution_summary.txt").read_text(encoding="utf-8")
    jetson = []
    for match in re.finditer(r"(\d+) px (\w+): exact value\s+(\d+) /\s+(\d+) of 190, right number of bands (\d+); "
                             r"network median\s+([\d.]+) ms .*?, ([\d.]+) W", resolution):
        size, precision, main_reading, old, bands, network, power = match.groups()
        median, p95 = whole[precision] if size == "640" else ("--", "--")
        jetson.append((precision, -int(size), f"M1 & Jetson, TensorRT & {precision} & {size} & {main_reading} / {old} & "
                       f"{bands} & {float(network):.1f} & {median} & {p95} & {float(power):.1f} \\\\"))
    order = {"FP32": 0, "FP16": 1, "INT8": 2}
    rows += [row for _, _, row in sorted(jetson, key=lambda item: (order[item[0]], item[1]))]
    table = [r"\begin{tabular}{@{}llcccccccc@{}}", r"\toprule",
             r"Model & Runs on & Precision & Input & Exact (/190) & Right number & Network & "
             r"\multicolumn{2}{c}{Whole reading (ms)} & Power \\",
             r" & & & (px) & main / old & of bands & median (ms) & median & p95 & (W) \\", r"\midrule",
             *rows[:2], r"\midrule", *rows[2:], r"\bottomrule", r"\end{tabular}"]
    (OUTPUT_DIR / "table_deploy.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    summary = (tensorrt / "summary.txt").read_text(encoding="utf-8")
    rest = number(r"at rest .*?: ([\d.]+) W", summary)
    power_mode = re.search(r"\(NV Power Mode: (\w+)\)", summary).group(1)
    print(f"Jetson power mode {power_mode}, board at rest {rest} W (for the caption)")

    # --- Probes of M1, two columns ------------------------------------------------------------
    probes = (Path("outputs/jaymarks/analysis") / "m1_probes.txt").read_text(encoding="utf-8")
    cells = []
    for line in probes.split("2-3.")[0].splitlines():
        match = re.match(r"\s{3}(\S.*?)\s+(\d+) / \d+ .*?right number of bands (\d+)", line)
        if match:
            cells.append(f"{match.group(1).replace(' deg', r'$^\circ$')} & {match.group(2)} & {match.group(3)}")
    for line in probes.split("2-3.")[1].split("4.")[0].splitlines():
        match = re.match(r"\s{3}(\S.*?)\s+exact value\s+(\d+) /", line)
        if match and match.group(1) != "original":
            cells.append(f"{match.group(1)} & {match.group(2)} & --")
    half = (len(cells) + 1) // 2
    left, right = cells[:half], cells[half:] + [" & & "] * (2 * half - len(cells))
    rows = [f"{a} & {b} \\\\" for a, b in zip(left, right)]
    table = [r"\begin{tabular}{@{}lcc@{\hspace{8mm}}lcc@{}}", r"\toprule",
             r"Validation photos & Exact (/190) & Correct count (/190) & Validation photos & Exact (/190) & "
             r"Correct count (/190) \\", r"\midrule",
             *rows, r"\bottomrule", r"\end{tabular}"]
    (OUTPUT_DIR / "table_probes.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    # --- Who finds the bands, who names the colours (all with the direction cues) -----------
    relative_dir, hybrid_dir = Path("outputs/jaymarks/hsv_relative"), Path("outputs/jaymarks/hybrid")
    lines = [("M0, HSV (approved baseline)", "M0 profile", "HSV colour", HSV_DIR / "full_predictions_val_cues.csv"),
             ("M0b, band + body (chosen on val)", "M0 profile", "Lab band + body", relative_dir / "predictions_val_full_lab_body.csv"),
             ("H1, hybrid", "YOLO", "HSV colour", hybrid_dir / "predictions_val_cues.csv"),
             ("M1, YOLO26n", "YOLO", "YOLO", args.yolo_dir / "predictions_val_cues.csv"),
             ("M1 + repair + mirrored", "YOLO + spacing", "YOLO, 2 passes",
              args.yolo_dir / "predictions_val_cues_repair_tta.csv"),
             ("M0 colours, true bands", "labels", "HSV colour", HSV_DIR / "predictions_val_cues.csv"),
             ("M0b colours, true bands", "labels", "Lab band + body", relative_dir / "predictions_val_outlines_lab_body.csv")]
    rows = [f"{name} & {bands} & {colours} & {exact_cell(path)} \\\\" for name, bands, colours, path in lines]
    rows.insert(-2, r"\midrule")
    table = [r"\begin{tabular}{@{}lllc@{}}", r"\toprule",
             r"Reading & Bands found by & Colours named by & Exact value (\%) \\", r"\midrule", *rows,
             r"\bottomrule", r"\end{tabular}"]
    (OUTPUT_DIR / "table_baselines.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

    # --- Input size and INT8 on the Jetson, same weights ----------------------------------
    resolution = (args.yolo_dir / "tensorrt" / "resolution_summary.txt").read_text(encoding="utf-8")
    rows = []
    for match in re.finditer(r"(\d+) px (\w+): exact value\s+(\d+) /\s+(\d+) of 190, right number of bands (\d+); "
                             r"network median\s+([\d.]+) ms .*?, ([\d.]+) W", resolution):
        size, precision, main_reading, old, bands, network, power = match.groups()
        rows.append(f"{size} & {precision} & {main_reading} & {old} & {bands} & {float(network):.1f} & "
                    f"{float(power):.1f} \\\\")
    order = {"FP32": 0, "FP16": 1, "INT8": 2}  # by precision, then from the largest input
    rows.sort(key=lambda row: (order[row.split(" & ")[1]], -int(row.split(" & ")[0])))
    table = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
             r"Input (px) & Precision & \multicolumn{2}{c}{Exact value (/190)} & Right number & Network & Power \\",
             r" & & main & old decoder & of bands & median (ms) & (W) \\", r"\midrule", *rows,
             r"\bottomrule", r"\end{tabular}"]
    (OUTPUT_DIR / "table_resolution.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

    # --- M1 trained in other ways, from compare_trainings.py ------------------------
    trainings = (Path("outputs/jaymarks/analysis") / "trainings.txt").read_text(encoding="utf-8")
    rows = []
    for match in re.finditer(r"^\s{3}(\S.*?)\s{2,}exact value (\d+) / (\d+); best val mAP50-95 ([\d.]+) "
                             r"\(epoch \d+\)(?:; vs M1 \+(\d+) / -(\d+), (\S+) to (\S+) points)?", trainings, re.M):
        name, old, main_reading, best_map, gained, lost, low, high = match.groups()
        low, high = (bound.replace("-", "$-$") for bound in (low, high)) if gained else (low, high)
        versus = f"+{gained} / $-${lost} & [{low}, {high}]" if gained else "-- & --"
        rows.append(f"{name.replace('%', r'\%').replace('_', r'\_')} & {best_map} & {main_reading} & {old} & {versus} \\\\")
    rows.insert(3, r"\midrule")   # after the 3 seeds
    rows.insert(9, r"\midrule")   # after the size and augmentation runs; the learning-rate runs follow
    table = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Run (one change against M1) & Best val & \multicolumn{2}{c}{Exact value (/190)} & "
             r"Against M1 & 95\,\% interval \\",
             r" & mAP50-95 & main & old decoder & (photos) & (points) \\", r"\midrule", *rows,
             r"\bottomrule", r"\end{tabular}"]
    (OUTPUT_DIR / "table_trainings.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("written:", *(OUTPUT_DIR / name for name in ("table_models.tex", "table_deploy.tex", "table_probes.tex",
                                                       "table_baselines.tex", "table_resolution.tex",
                                                       "table_trainings.tex")))


if __name__ == "__main__":
    main()
