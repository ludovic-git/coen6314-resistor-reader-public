"""Check the band labels of the Jaymarks dataset against the value written in each file name.

The file names look like "5B-3K-T1-5": 5 bands, 3 kOhm, 1 % tolerance, photo number 5.
From the value we know which colours the bands must have, in which order, so every
image can be checked without looking at it.

Needs the audit outputs in outputs/jaymarks/audit/ (included; the audit script itself, which also draws a figure, is
kept in the private development repository). Run from the project root:
  .venv/Scripts/python code/check_filename_values.py
Outputs:
  outputs/jaymarks/audit/value_check.csv   one row per image: expected and labelled colours, status
  outputs/jaymarks/audit/value_check.txt   summary
"""

import csv
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from band_labels import order_bands, read_bands

ZIP_PATH = Path("data/raw/Resistor and Band Detection.v1i.yolov8.zip")
AUDIT_DIR = Path("outputs/jaymarks/audit")

FILE_NAME = re.compile(r"^(?P<bands>[45])B-(?P<value>\d+[RKM]\d*)-T(?P<tolerance>\d+)-(?P<photo>\d+)$")
COLOUR_OF_DIGIT = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "grey", "white"]
MULTIPLIER_COLOUR = {-2: "silver", -1: "gold", **{exponent: COLOUR_OF_DIGIT[exponent] for exponent in range(10)}}
TOLERANCE_COLOUR = {1: "brown", 2: "red", 5: "gold", 10: "silver"}
# Jaymarks calls violet "purple"; the colour code calls it violet.
RENAME = {"purple": "violet"}


def colour_name(name: str) -> str:
    """The colour-code name of a Jaymarks class (purple -> violet, the others unchanged)."""
    return RENAME.get(name, name)


def parse_value(text):
    """'3K' -> 3000, '4R7' -> 4.7, '2M2' -> 2200000: the letter is the multiplier and the decimal point."""
    match = re.fullmatch(r"(\d+)([RKM])(\d*)", text)
    if match is None:
        raise ValueError(f"not a resistor value: {text!r}")
    whole, letter, decimals = match.groups()
    return float(f"{whole}.{decimals or 0}") * {"R": 1, "K": 1e3, "M": 1e6}[letter]


def expected_colours(value_ohms, band_count, tolerance_percent):
    """Colours of the bands in reading order: significant digits, multiplier, tolerance."""
    significant_count = band_count - 2  # 4 bands: 2 digits; 5 bands: 3 digits
    exponent = math.floor(math.log10(value_ohms)) - (significant_count - 1)
    significant = round(value_ohms / 10 ** exponent)
    digits = [COLOUR_OF_DIGIT[int(character)] for character in str(significant)]
    return digits + [MULTIPLIER_COLOUR[exponent], TOLERANCE_COLOUR[tolerance_percent]]


def compare(expected, labelled):
    """How the labelled colours (in band order along the resistor) match the expected ones."""
    if labelled == expected or labelled[::-1] == expected:
        return "exact match"
    if len(labelled) != len(expected):
        return "wrong number of bands"
    if sorted(labelled) == sorted(expected):
        return "right colours, wrong order"
    return "different colours"


def main():
    with open(AUDIT_DIR / "images.csv", encoding="utf-8") as csv_file:
        audit_rows = list(csv.DictReader(csv_file))

    results = []
    with zipfile.ZipFile(ZIP_PATH) as archive:
        class_names = yaml.safe_load(archive.read("data.yaml"))["names"]
        for row in audit_rows:
            match = FILE_NAME.match(row["source_name"])
            if not match:
                continue  # breadboard photos: several resistors, no value in the name
            expected = expected_colours(parse_value(match["value"]), int(match["bands"]),
                                        int(match["tolerance"]))
            label_path = f"{row['split']}/labels/{row['file_name'].rsplit('.', 1)[0]}.txt"
            bands = order_bands(read_bands(archive.read(label_path).decode("utf-8"), class_names))
            labelled = [colour_name(name) for name, _ in bands]
            results.append({
                "split": row["split"],
                "source_name": row["source_name"],
                "resistor": row["source_name"].rsplit("-", 1)[0],  # file name without the photo number
                "expected": " ".join(expected),
                "labelled": " ".join(labelled),
                "status": compare(expected, labelled),
            })

    with open(AUDIT_DIR / "value_check.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    summary = [f"Images with a value in their name: {len(results)} "
               f"(other images: {len(audit_rows) - len(results)})"]
    for status, count in Counter(result["status"] for result in results).most_common():
        summary.append(f"  {status:<28} {count:>5}  ({100 * count / len(results):.1f} %)")

    photos_of = defaultdict(list)
    for result in results:
        photos_of[result["resistor"]].append(result)
    summary.append("")
    summary.append(f"Resistors (file name without the photo number): {len(photos_of)}")
    summary.append(f"  photos per resistor: {dict(sorted(Counter(len(p) for p in photos_of.values()).items()))}")
    spread = sum(len({photo['split'] for photo in photos}) > 1 for photos in photos_of.values())
    summary.append(f"  resistors whose photos are in more than one Roboflow split: {spread}")
    all_exact = sum(all(photo["status"] == "exact match" for photo in photos) for photos in photos_of.values())
    summary.append(f"  resistors whose photos all match their value: {all_exact}")

    summary.append("")
    summary.append("Most frequent differences (expected -> labelled):")
    differences = Counter(f"{r['expected']}  ->  {r['labelled']}" for r in results if r["status"] != "exact match")
    for difference, count in differences.most_common(15):
        summary.append(f"  {count:>3}  {difference}")

    summary_text = "\n".join(summary)
    (AUDIT_DIR / "value_check.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
