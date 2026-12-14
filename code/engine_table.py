"""Table of the TensorRT engines of the chosen model on the Jetson (validation), for the final report.

Parses runs/<run>/tensorrt/resolution_summary.txt (jetson_resolution.py --own, copied to
outputs/jaymarks/yolo/<run>/tensorrt/) and writes latex/images_and_graphs/plots/final/chosen_engines.tex.
Run from the project root:  .venv/bin/python code/engine_table.py
"""

import re
from pathlib import Path

SUMMARY = Path("outputs/jaymarks/yolo/m2s_b4_seed0/tensorrt/resolution_summary.txt")
OUT = Path("latex/images_and_graphs/plots/final/chosen_engines.tex")
ORDER = ["640 FP32", "640 FP16", "480 FP16", "320 FP16", "640 INT8", "320 INT8"]


def main():
    engines, own = {}, {}
    for line in SUMMARY.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s+(\d+) px (\w+)( own val)?: exact value\s+(\d+) /", line)
        if not match:
            continue
        key = f"{match[1]} {match[2]}"
        if match[3]:
            own[key] = match[4]
            continue
        timing = re.search(r"network median\s+([\d.]+) ms.*?([\d.]+) W; whole reading median\s+([\d.]+) ms \(p95\s+([\d.]+)\)",
                           line)
        engines[key] = (match[4], *timing.groups())
    rows = [rf"{key.replace(' ', r'\,px ')} & {engines[key][0]} & {own[key]} & {float(engines[key][1]):.1f} & {engines[key][3]} & "
            rf"{engines[key][4]} & {float(engines[key][2]):.1f} \\" for key in ORDER if key in engines]
    table = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"Engine & Public & Custom & Infer. & Total & Total & Power \\",
             r" & (/190) & (/24) & (ms) & med. (ms) & p95 (ms) & (W) \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    OUT.write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))


if __name__ == "__main__":
    main()
