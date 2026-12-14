"""LaTeX tables for the data report, computed from the processed Jaymarks dataset.

Every number in the tables comes from data/processed/jaymarks/ (metadata.csv and
bands.csv), so the report cannot drift from the data. Run after clean_and_split_jaymarks.py.

Run from the project root:
  .venv/Scripts/python code/make_report_tables.py
Outputs:
  latex/images_and_graphs/plots/table_split.tex     resistors, images and bands per split
  latex/images_and_graphs/plots/table_colours.tex   bands and resistors per colour and split
"""

import csv
from collections import defaultdict
from pathlib import Path

PROCESSED_DIR = Path("data/processed/jaymarks")
OUTPUT_DIR = Path("latex/images_and_graphs/plots")
SPLITS = ["train", "val", "test"]
COLOURS = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet",
           "grey", "white", "gold", "silver"]


def thousands(number):
    """1259 -> 1{,}259, the way LaTeX prints a thousands separator in a table."""
    return f"{number:,}".replace(",", "{,}")


def main():
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        images = list(csv.DictReader(csv_file))
    with open(PROCESSED_DIR / "bands.csv", encoding="utf-8") as csv_file:
        bands = list(csv.DictReader(csv_file))
    resistor_of = {image["id"]: image["resistor"] for image in images}
    band_count_of = {image["resistor"]: int(image["band_count"]) for image in images}

    # --- Table: split --------------------------------------------------------------
    rows = []
    for split in SPLITS + ["total"]:
        split_images = [image for image in images if split == "total" or image["split"] == split]
        resistors = {image["resistor"] for image in split_images}
        band_total = sum(1 for band in bands if split == "total" or band["split"] == split)
        four = sum(band_count_of[resistor] == 4 for resistor in resistors)
        rows.append(f"{split} & {len(resistors)} & {four} & {len(resistors) - four} & "
                    f"{thousands(len(split_images))} & {thousands(band_total)} \\\\")
    rows.insert(3, "\\midrule")
    table = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
             "Split & Resistors & 4-band & 5-band & Images & Bands \\\\", "\\midrule",
             *rows, "\\bottomrule", "\\end{tabular}"]
    (OUTPUT_DIR / "table_split.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

    # --- Table: colours (bands and resistors carrying the colour, per split) ---------
    band_counts = defaultdict(int)
    resistors_with = defaultdict(set)
    for band in bands:
        band_counts[(band["split"], band["colour"])] += 1
        resistors_with[(band["split"], band["colour"])].add(resistor_of[band["id"]])
    header = " & ".join(f"\\rotatebox{{90}}{{{colour}}}" for colour in COLOURS)
    lines = ["\\begin{tabular}{@{}ll" + "r" * len(COLOURS) + "@{}}", "\\toprule",
             f" & & {header} \\\\", "\\midrule"]
    for unit, counter in [("Bands", band_counts), ("Resistors", resistors_with)]:
        for position, split in enumerate(SPLITS):
            label = f"\\multirow{{3}}{{*}}{{{unit}}}" if position == 0 else ""
            cells = []
            for colour in COLOURS:
                value = counter[(split, colour)]
                count = len(value) if isinstance(value, set) else value
                # One or two resistors cannot give a reliable per-colour estimate.
                cells.append(f"\\textbf{{{count}}}" if unit == "Resistors" and count <= 2 else str(count))
            lines.append(f"{label} & {split} & " + " & ".join(cells) + " \\\\")
        if unit == "Bands":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUTPUT_DIR / "table_colours.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written:", OUTPUT_DIR / "table_split.tex", OUTPUT_DIR / "table_colours.tex")


if __name__ == "__main__":
    main()
