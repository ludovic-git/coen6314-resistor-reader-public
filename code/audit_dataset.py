"""Audit of a Roboflow export in YOLOv8 format (one polygon per colour band).

The zip is read directly, so the raw download is never modified. Outputs, in the
output folder (outputs/resistor_color_detection/audit by default):
  images.csv           one row per image: split, source name, size, bands, pHash, problems
  near_duplicates.csv  pairs of images whose perceptual hashes are close
  near_duplicates.png  the closest pairs side by side, to check them by eye
  summary.txt          the numbers used in the data report

Run from the project root:
  .venv/Scripts/python code/audit_dataset.py                       (resistor color detection)
  .venv/Scripts/python code/audit_dataset.py "data/raw/Resistor and Band Detection.v1i.yolov8.zip" outputs/jaymarks/audit
"""

import argparse
import csv
import hashlib
import io
import re
import zipfile
from collections import Counter
from itertools import combinations
from pathlib import Path

import imagehash
import yaml
from PIL import Image, ImageDraw

from band_labels import box_corners

DEFAULT_ZIP_PATH = Path("data/raw/resistor color detection.v1i.yolov8.zip")
DEFAULT_OUTPUT_DIR = Path("outputs/resistor_color_detection/audit")
SPLITS = ["train", "valid", "test"]

# Two images whose 64-bit perceptual hashes differ by at most this many bits are
# listed as possible near-duplicates. The list is then checked by eye.
NEAR_DUPLICATE_MAX_DISTANCE = 10
PAIRS_SHOWN_IN_FIGURE = 24

# Roboflow renames "resbody-53.jpg" to "resbody-53_jpg.rf.<hash>.jpg".
ROBOFLOW_FILE_NAME = re.compile(
    r"^(?P<source>.+)_(?:jpg|jpeg|png)\.rf\.[0-9a-f]+\.(?:jpg|jpeg|png)$", re.IGNORECASE
)


def read_class_names(archive):
    # The export contains data.yaml three times with the same content; any copy works.
    data_yaml = yaml.safe_load(archive.read("data.yaml"))
    return data_yaml["names"]


def label_path_for(image_path):
    """train/images/x.jpg -> train/labels/x.txt"""
    stem = image_path.rsplit(".", 1)[0]
    return stem.replace("/images/", "/labels/") + ".txt"


def parse_label_file(text, number_of_classes):
    """Return the class id of each band, the label formats used and the problems found.

    A line is a box ("class x_centre y_centre width height") or a polygon
    ("class x1 y1 ... xn yn", at least 3 points).
    """
    class_ids = []
    formats = set()
    problems = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        values = line.split()
        if not values:
            continue
        class_id = int(values[0])
        coordinates = [float(value) for value in values[1:]]
        class_ids.append(class_id)

        if not 0 <= class_id < number_of_classes:
            problems.append(f"line {line_number}: unknown class {class_id}")
        if len(coordinates) == 4:
            formats.add("box")
            corners = box_corners(*coordinates)
            coordinates = [value for corner in corners for value in corner]
        elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
            formats.add("polygon")
        else:
            problems.append(f"line {line_number}: {len(coordinates)} coordinates")
            continue
        if any(value < 0 or value > 1 for value in coordinates):
            problems.append(f"line {line_number}: coordinate outside the image")
        x_values = coordinates[0::2]
        y_values = coordinates[1::2]
        if max(x_values) == min(x_values) or max(y_values) == min(y_values):
            problems.append(f"line {line_number}: flat shape")
    return class_ids, formats, problems


def remove_black_padding(image):
    """Crop the black edges added by Roboflow's "Fit (black edges)" resize.

    Without this, two different resistors with the same padding layout can get
    similar hashes. JPEG compression makes the padding almost black, not exactly 0,
    hence the threshold.
    """
    mask = image.convert("L").point(lambda value: 255 if value > 15 else 0)
    content_box = mask.getbbox()
    return image.crop(content_box) if content_box else image


def save_pairs_figure(archive, pairs, split_of, figure_path):
    """Put the closest pairs side by side, with their distance, in one PNG."""
    thumbnail_size = 160
    caption_height = 30
    pairs_per_row = 3
    pair_width = 2 * thumbnail_size + 20
    row_height = thumbnail_size + caption_height
    row_count = (len(pairs) + pairs_per_row - 1) // pairs_per_row
    sheet = Image.new("RGB", (pairs_per_row * pair_width, max(row_count, 1) * row_height), "white")
    draw = ImageDraw.Draw(sheet)

    for index, (distance, path_a, path_b) in enumerate(pairs):
        left = (index % pairs_per_row) * pair_width
        top = (index // pairs_per_row) * row_height
        for offset, path in [(0, path_a), (thumbnail_size, path_b)]:
            image = Image.open(io.BytesIO(archive.read(path))).convert("RGB")
            image.thumbnail((thumbnail_size, thumbnail_size))
            sheet.paste(image, (left + offset, top))
        name_a = short_name(path_a)
        name_b = short_name(path_b)
        draw.text((left, top + thumbnail_size + 2), f"d={distance}  {name_a} / {name_b}", fill="black")
        draw.text((left, top + thumbnail_size + 15), f"{split_of[path_a]} / {split_of[path_b]}", fill="gray")
    sheet.save(figure_path)


def short_name(image_path):
    match = ROBOFLOW_FILE_NAME.match(Path(image_path).name)
    return match["source"] if match else Path(image_path).stem


def main(zip_path, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    with zipfile.ZipFile(zip_path) as archive:
        class_names = read_class_names(archive)
        # "Side-Gold" in one dataset, "gold" in the other.
        gold_silver_class_ids = {i for i, name in enumerate(class_names)
                                 if name.lower().removeprefix("side-") in ("gold", "silver")}
        names_in_zip = set(archive.namelist())

        rows = []
        split_of = {}           # image path -> split
        perceptual_hash_of = {}  # image path -> 64-bit pHash
        file_md5_of = {}         # image path -> md5 of the file bytes (exact duplicates)
        band_counts_per_split = {split: Counter() for split in SPLITS}

        for split in SPLITS:
            image_paths = sorted(
                name for name in names_in_zip
                if name.startswith(f"{split}/images/") and not name.endswith("/")
            )
            for image_path in image_paths:
                image_bytes = archive.read(image_path)
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

                label_path = label_path_for(image_path)
                if label_path in names_in_zip:
                    label_text = archive.read(label_path).decode("utf-8")
                    class_ids, formats, problems = parse_label_file(label_text, len(class_names))
                    if not class_ids:
                        problems.append("empty label file")
                else:
                    class_ids, formats, problems = [], set(), ["no label file"]

                band_counts_per_split[split].update(class_names[i] for i in class_ids
                                                    if 0 <= i < len(class_names))
                split_of[image_path] = split
                perceptual_hash_of[image_path] = imagehash.phash(remove_black_padding(image))
                file_md5_of[image_path] = hashlib.md5(image_bytes).hexdigest()

                rows.append({
                    "split": split,
                    "file_name": Path(image_path).name,
                    "source_name": short_name(image_path),
                    "width": image.width,
                    "height": image.height,
                    "band_count": len(class_ids),
                    "label_format": "+".join(sorted(formats)) or "none",
                    "gold_silver_band_count": sum(i in gold_silver_class_ids for i in class_ids),
                    "bands": "|".join(class_names[i] for i in class_ids if 0 <= i < len(class_names)),
                    "phash": str(perceptual_hash_of[image_path]),
                    "problems": "; ".join(problems),
                })

        # --- Near-duplicates: compare every pair of images once -----------------
        close_pairs = []
        nearest_distance = {path: 64 for path in perceptual_hash_of}
        for (path_a, hash_a), (path_b, hash_b) in combinations(perceptual_hash_of.items(), 2):
            distance = hash_a - hash_b  # number of differing bits
            nearest_distance[path_a] = min(nearest_distance[path_a], distance)
            nearest_distance[path_b] = min(nearest_distance[path_b], distance)
            if distance <= NEAR_DUPLICATE_MAX_DISTANCE:
                close_pairs.append((distance, path_a, path_b))
        close_pairs.sort()

        save_pairs_figure(archive, close_pairs[:PAIRS_SHOWN_IN_FIGURE], split_of,
                          output_dir / "near_duplicates.png")

    # --- Files ------------------------------------------------------------------
    with open(output_dir / "images.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(output_dir / "near_duplicates.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["distance", "image_a", "split_a", "image_b", "split_b"])
        for distance, path_a, path_b in close_pairs:
            writer.writerow([distance, short_name(path_a), split_of[path_a],
                             short_name(path_b), split_of[path_b]])

    # --- Summary ----------------------------------------------------------------
    summary.append(f"Classes ({len(class_names)}): {', '.join(class_names)}")
    summary.append("")
    summary.append("Images and bands per split")
    for split in SPLITS:
        image_count = sum(row["split"] == split for row in rows)
        band_count = sum(band_counts_per_split[split].values())
        summary.append(f"  {split:<6} {image_count:>4} images  {band_count:>5} bands")
    summary.append(f"  total  {len(rows):>4} images  "
                   f"{sum(sum(c.values()) for c in band_counts_per_split.values()):>5} bands")

    summary.append("")
    summary.append("Bands per class (train / valid / test / total)")
    for name in class_names:
        counts = [band_counts_per_split[split][name] for split in SPLITS]
        summary.append(f"  {name:<12} {counts[0]:>5} {counts[1]:>5} {counts[2]:>5} {sum(counts):>6}")

    summary.append("")
    summary.append(f"Image sizes: {dict(Counter((row['width'], row['height']) for row in rows))}")
    summary.append(f"Label format per image: {dict(Counter(row['label_format'] for row in rows))}")
    summary.append(f"Bands per image: {dict(sorted(Counter(row['band_count'] for row in rows).items()))}")
    summary.append("Gold or silver bands per image: "
                   f"{dict(sorted(Counter(row['gold_silver_band_count'] for row in rows).items()))}")

    source_counts = Counter(row["source_name"] for row in rows)
    repeated_sources = {name: count for name, count in source_counts.items() if count > 1}
    summary.append(f"Distinct source names: {len(source_counts)} (repeated: {repeated_sources or 'none'})")
    # Only for names like "resbody-53", where the number is a photo counter.
    source_numbers = sorted(int(name.rsplit("-", 1)[1]) for name in source_counts
                            if re.fullmatch(r"[^-]+-\d+", name))
    if source_numbers:
        summary.append(f"Source numbering: {len(source_numbers)} numbers between "
                       f"{source_numbers[0]} and {source_numbers[-1]}")

    md5_counts = Counter(file_md5_of.values())
    exact_duplicate_files = sum(count - 1 for count in md5_counts.values() if count > 1)
    summary.append(f"Exact duplicate files (same bytes): {exact_duplicate_files}")

    summary.append("")
    summary.append(f"Near-duplicate pairs (pHash distance <= {NEAR_DUPLICATE_MAX_DISTANCE}): {len(close_pairs)}")
    cross_split_pairs = sum(split_of[a] != split_of[b] for _, a, b in close_pairs)
    summary.append(f"  of which across two different splits: {cross_split_pairs}")
    for limit in [0, 2, 4, 6, 8, 10]:
        image_count = sum(distance <= limit for distance in nearest_distance.values())
        summary.append(f"  images whose nearest neighbour is at distance <= {limit:>2}: {image_count}")

    rows_with_problems = [row for row in rows if row["problems"]]
    summary.append("")
    summary.append(f"Images with label problems: {len(rows_with_problems)}")
    for row in rows_with_problems[:20]:
        summary.append(f"  {row['split']}/{row['source_name']}: {row['problems']}")

    summary_text = "\n".join(summary)
    (output_dir / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip_path", nargs="?", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("output_dir", nargs="?", type=Path, default=DEFAULT_OUTPUT_DIR)
    arguments = parser.parse_args()
    main(arguments.zip_path, arguments.output_dir)
