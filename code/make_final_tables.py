"""Column-wide LaTeX tables for the final IEEE report (two columns), from the same result files.

The tables of make_model_tables.py are as wide as a page; in the two-column IEEE template a float
as wide as the page cannot stay where it is written, so the final report uses these narrower
versions: same numbers, fewer columns (the dropped columns are given in the text).

Run from the project root, after make_model_tables.py:
  .venv/bin/python code/make_final_tables.py outputs/jaymarks/yolo/m1_b8_seed0
Outputs (latex/images_and_graphs/plots/final/):
  models.tex     every reading on validation: right band count, exact values and their 95 % interval
  trainings.tex  M1 trained in other ways (compare_trainings.py)
  deploy.tex     accuracy, time and power on the PC and the Jetson
  probes.tex     M1 on modified validation photos
"""

import argparse
import re
from pathlib import Path

from compare_models import HSV_DIR, read_csv
from make_model_tables import number, share_cell

OUTPUT_DIR = Path("latex/images_and_graphs/plots/final")


def write(name, header, rows, columns):
    table = [rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule", *header, r"\midrule", *rows,
             r"\bottomrule", r"\end{tabular}"]
    (OUTPUT_DIR / name).write_text("\n".join(table) + "\n", encoding="utf-8")


def reading_row(name, path):
    rows = read_csv(path)
    count = sum(row.get("band_count_right") == "True" for row in rows) if "band_count_right" in rows[0] else "--"
    exact = sum(row["exact_value"] == "True" for row in rows)
    return f"{name} & {count} & {exact} & {share_cell(rows, 'exact_value')} \\\\"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("yolo_dir", type=Path, help="output folder of yolo_read.py for M1")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    relative_dir, hybrid_dir, m1 = Path("outputs/jaymarks/hsv_relative"), Path("outputs/jaymarks/hybrid"), args.yolo_dir

    # --- Every reading on validation -----------------------------------------------------------
    def group(title):
        return [r"\midrule", rf"\multicolumn{{4}}{{@{{}}l}}{{{title}}} \\"]
    rows = [*group("Initial decoder")[1:],
            reading_row("M0, HSV", HSV_DIR / "full_predictions_val.csv"),
            reading_row("M1, YOLO26n", m1 / "predictions_val.csv"),
            *group("With the direction cues"),
            reading_row("M0, HSV", HSV_DIR / "full_predictions_val_cues.csv"),
            reading_row("M0b, band + body", relative_dir / "predictions_val_full_lab_body.csv"),
            reading_row("H1, M1 boxes + M0 colours", hybrid_dir / "predictions_val_cues.csv"),
            reading_row("M1, YOLO26n", m1 / "predictions_val_cues.csv"),
            *group("With the direction cues and the band repair"),
            reading_row("M0, HSV", HSV_DIR / "full_predictions_val_cues_repair.csv"),
            reading_row("M1, final pipeline", m1 / "predictions_val_cues_repair.csv"),
            reading_row("M1 + mirrored photo", m1 / "predictions_val_cues_repair_tta.csv"),
            *group("True band outlines given, with the direction cues"),
            reading_row("M0 colours", HSV_DIR / "predictions_val_cues.csv"),
            reading_row("M0b colours", relative_dir / "predictions_val_outlines_lab_body.csv")]
    write("models.tex", [r"Reading & Correct count & Exact & Accuracy (\%) \\",
                         r" & (/190) & (/190) & [95\,\% interval] \\"], rows, "lrrr")

    # --- M1 trained in other ways --------------------------------------------------------------
    trainings = Path("outputs/jaymarks/analysis/trainings.txt").read_text(encoding="utf-8")
    rows = []
    for match in re.finditer(r"^\s{3}(\S.*?)\s{2,}exact value (\d+) / (\d+); best val mAP50-95 ([\d.]+) "
                             r"\(epoch \d+\)(?:; vs M1 \+(\d+) / -(\d+), (\S+) to (\S+) points)?", trainings, re.M):
        name, old, main_reading, best_map, gained, lost, low, high = match.groups()
        interval = "[{}, {}]".format(*(bound.replace("-", "$-$") for bound in (low, high))) if gained else "--"
        name = name.replace(" (larger model)", "").replace(" (auto learning rate)", "")
        name = re.sub(r"\bx(\d)", r"$\\times$\1", name).replace("cls_pw", "power")  # x0.5 -> ×0.5
        rows.append(f"{name.replace('%', r'\%').replace('_', r'\_')} & {best_map} & {main_reading} & {old} & {interval} \\\\")
    rows.insert(3, r"\midrule")   # after the 3 seeds
    rows.insert(9, r"\midrule")   # learning rate, class weights and epochs follow
    write("trainings.tex", [r"Run (one change) & Best & \multicolumn{2}{c}{Exact (/190)} & Against M1 \\",
                            r" & mAP50-95 & final & init. & (points) \\"], rows, "lrrrr")

    # --- Deployment ----------------------------------------------------------------------------
    rows = []
    for path in sorted(HSV_DIR.glob("timing_*.txt"), reverse=True):  # PC first
        text = path.read_text(encoding="utf-8")
        machine = "Jetson CPU" if "aarch64" in text else "PC CPU"
        rows.append(f"M0, {machine} & -- / {int(number(r'exact value (\d+) /', text))} & -- & -- & "
                    f"{number(r'median ([\d.]+) ms', text):.0f} & {number(r'p95 ([\d.]+) ms', text):.0f} & -- \\\\")
    rows.append(r"\midrule")
    for path in sorted(m1.glob("timing_*.txt")):
        text = path.read_text(encoding="utf-8")
        rows.append(f"M1, PC CPU, FP32 & {int(number(r'exact value (\d+) /', text))} / -- & -- & "
                    f"{number(r'network alone: median ([\d.]+) ms', text):.1f} & "
                    f"{number(r'whole reading: median ([\d.]+) ms', text):.1f} & "
                    f"{number(r'whole reading: .*?p95 ([\d.]+) ms', text):.1f} & -- \\\\")
    whole = {match.group(1): (match.group(2), match.group(3)) for match in re.finditer(
        r"(\w+): exact value \d+ / 190; whole reading median\s+([\d.]+) ms, p95\s+([\d.]+) ms",
        (m1 / "precision_timing" / "precision_timing.txt").read_text(encoding="utf-8"))}
    resolution = (m1 / "tensorrt" / "resolution_summary.txt").read_text(encoding="utf-8")
    jetson = []
    for match in re.finditer(r"(\d+) px (\w+): exact value\s+(\d+) /\s+(\d+) of 190, right number of bands (\d+); "
                             r"network median\s+([\d.]+) ms .*?, ([\d.]+) W; whole reading median\s+([\d.]+) ms", resolution):
        size, precision, main_reading, old, bands, network, power, resolution_median = match.groups()
        median, p95 = whole[precision] if size == "640" else (resolution_median, "--")
        jetson.append((precision, -int(size), f"Jetson {precision}, {size} & {main_reading} / {old} & {bands} & "
                       f"{float(network):.1f} & {median} & {p95} & {float(power):.1f} \\\\"))
    order = {"FP32": 0, "FP16": 1, "INT8": 2}
    rows += [row for _, _, row in sorted(jetson, key=lambda item: (order[item[0]], item[1]))]
    write("deploy.tex", [r"Model, device, & Correct values & Band & Infer. & \multicolumn{2}{c}{Total (ms)} & Power \\",
                         r"precision, input & final / init. & count & (ms) & median & p95 & (W) \\"], rows, "lrrrrrr")

    # --- Probes of M1, one column ---------------------------------------------------------------
    probes = Path("outputs/jaymarks/analysis/m1_probes.txt").read_text(encoding="utf-8")
    rows = []
    for line in probes.split("2-3.")[0].splitlines():
        match = re.match(r"\s{3}(\S.*?)\s+(\d+) / \d+ .*?right number of bands (\d+)", line)
        if match:
            rows.append(f"{re.sub(r'\bx(\d)', r'$\\times$\1', match.group(1)).replace(' deg', r'$^\circ$')} & {match.group(2)} & {match.group(3)} \\\\")
    for line in probes.split("2-3.")[1].split("4.")[0].splitlines():
        match = re.match(r"\s{3}(\S.*?)\s+exact value\s+(\d+) /", line)
        if match and match.group(1) != "original":
            rows.append(f"{match.group(1)} & {match.group(2)} & -- \\\\")
    write("probes.tex", [r"Validation photos & Exact (/190) & Correct count (/190) \\"], rows, "lcc")
    print("written:", *sorted(OUTPUT_DIR.glob("*.tex")))


if __name__ == "__main__":
    main()
