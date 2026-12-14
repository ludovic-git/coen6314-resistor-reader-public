"""Clean the Jaymarks export and write the processed dataset, split by physical resistor.

Steps:
  1. Keep only the photos of a single resistor (the 15 breadboard photos are left out).
  2. Apply the human decisions of data/corrections/jaymarks.csv: drop a resistor, drop an
     image, or delete an outline that is not a band (its old colour is checked first).
  3. Rename purple to violet, then give every band the colour implied by the value in the
     file name: the paint colour. The polygons are kept. When the labelled colours differ,
     the reading direction that changes the fewest bands is used.
  4. Split by resistor: all photos of a resistor go to the same split, about 70/15/15 of
     the resistors, drawn separately for 4-band and 5-band resistors with a fixed seed. If
     a colour is missing from one of the splits, the next seed is tried: every colour must
     be learned (train) and measured (val and test).
  5. Write the images under neutral ids, YOLO detection labels (one box per band), the
     polygons, and a metadata table that keeps the link to the original file names.

The output folder is regenerated from scratch at every run: never edit it by hand.
data.yaml holds the absolute path of the folder, so run the script again on another machine.

Run from the project root:
  .venv/Scripts/python code/clean_and_split_jaymarks.py
Outputs in data/processed/jaymarks/:
  images/{train,val,test}/<id>.jpg   copied byte for byte from the zip (no re-encoding)
  labels/{train,val,test}/<id>.txt   "class x_centre y_centre width height", normalised
  data.yaml                          dataset description for Ultralytics
  metadata.csv                       one row per image: id, split, resistor, value, original name...
  bands.csv                          one row per band: id, position, colour, polygon
  summary.txt                        the numbers for the report
"""

import csv
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import re

import yaml

from band_labels import order_bands, polygon_to_yolo_box, read_bands
from check_filename_values import FILE_NAME, colour_name, expected_colours, parse_value

# Roboflow export names: <source>_jpg.rf.<hash>.jpg (as in the audit of the original export)
ROBOFLOW_FILE_NAME = re.compile(
    r"^(?P<source>.+)_(?:jpg|jpeg|png)\.rf\.[0-9a-f]+\.(?:jpg|jpeg|png)$", re.IGNORECASE
)


def short_name(image_path):
    match = ROBOFLOW_FILE_NAME.match(Path(image_path).name)
    return match["source"] if match else Path(image_path).stem

ZIP_PATH = Path("data/raw/Resistor and Band Detection.v1i.yolov8.zip")
CORRECTIONS_PATH = Path("data/corrections/jaymarks.csv")
OUTPUT_DIR = Path("data/processed/jaymarks")

# Class index = digit of the colour code for black to white, then gold and silver.
CLASS_NAMES = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet",
               "grey", "white", "gold", "silver"]
SPLITS = ["train", "val", "test"]
VAL_SHARE = 0.15
TEST_SHARE = 0.15  # the rest goes to train
FIRST_SPLIT_SEED = 2026
MAX_SPLIT_ATTEMPTS = 100
ID_SEED = 2026  # shuffles the images before numbering them, so the ids reveal nothing


def read_corrections():
    """The human decisions, grouped by action."""
    dropped_resistors = {}
    dropped_images = {}
    deleted_bands = {}
    with open(CORRECTIONS_PATH, encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            if row["action"] == "drop_resistor":
                dropped_resistors[row["target"]] = row["reason"]
            elif row["action"] == "drop_image":
                dropped_images[row["target"]] = row["reason"]
            elif row["action"] == "delete_band":
                deleted_bands[row["target"]] = (int(row["band"]), row["old_colour"])
            else:
                raise ValueError(f"unknown action {row['action']!r} in {CORRECTIONS_PATH}")
    return dropped_resistors, dropped_images, deleted_bands


def recolour(bands, expected):
    """Give each band the colour expected from the file name, keeping its polygon.

    The bands are in order along the resistor, but the axis can start from either end, so
    both directions are tried and the one that changes the fewest colours is kept. The
    bands are returned in reading order (first digit first, tolerance last), with the
    list of (old colour, new colour) changes.
    """
    labelled = [name for name, _ in bands]
    changes_forward = sum(old != new for old, new in zip(labelled, expected))
    changes_backward = sum(old != new for old, new in zip(labelled[::-1], expected))
    if changes_backward < changes_forward:
        bands = bands[::-1]  # the axis started at the tolerance end
        labelled = labelled[::-1]
    changes = [(old, new) for old, new in zip(labelled, expected) if old != new]
    return [(new, points) for new, (_, points) in zip(expected, bands)], changes


def split_resistors(resistors, band_count_of, seed):
    """Assign each resistor to a split; the 4-band and 5-band resistors are drawn separately."""
    random_generator = random.Random(seed)
    split_of = {}
    for band_count in sorted(set(band_count_of.values())):
        group = sorted(resistor for resistor in resistors if band_count_of[resistor] == band_count)
        random_generator.shuffle(group)
        test_count = round(len(group) * TEST_SHARE)
        val_count = round(len(group) * VAL_SHARE)
        for position, resistor in enumerate(group):
            if position < test_count:
                split_of[resistor] = "test"
            elif position < test_count + val_count:
                split_of[resistor] = "val"
            else:
                split_of[resistor] = "train"
    return split_of


def main():
    dropped_resistors, dropped_images, deleted_bands = read_corrections()
    excluded = []  # (original name, reason)
    images = []    # one dict per kept image
    colour_changes = Counter()

    with zipfile.ZipFile(ZIP_PATH) as archive:
        zip_class_names = yaml.safe_load(archive.read("data.yaml"))["names"]
        image_paths = sorted(name for name in archive.namelist()
                             if "/images/" in name and not name.endswith("/"))
        for image_path in image_paths:
            original_name = short_name(image_path)
            match = FILE_NAME.match(original_name)
            if not match:
                excluded.append((original_name, "not a single-resistor photo (breadboard)"))
                continue
            resistor = original_name.rsplit("-", 1)[0]
            if resistor in dropped_resistors:
                excluded.append((original_name, dropped_resistors[resistor]))
                continue
            if original_name in dropped_images:
                excluded.append((original_name, dropped_images[original_name]))
                continue

            label_path = image_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            bands = order_bands(read_bands(archive.read(label_path).decode("utf-8"), zip_class_names))
            bands = [(colour_name(name), points) for name, points in bands]
            deleted_outlines = 0
            if original_name in deleted_bands:
                position, old_colour = deleted_bands[original_name]
                if bands[position - 1][0] != old_colour:
                    raise ValueError(f"{original_name}: band {position} is {bands[position - 1][0]}, "
                                     f"the corrections file expects {old_colour}")
                del bands[position - 1]
                bands = order_bands(bands)  # recompute the axis without the wrong outline
                deleted_outlines = 1

            band_count = int(match["bands"])
            expected = expected_colours(parse_value(match["value"]), band_count, int(match["tolerance"]))
            if len(bands) != len(expected):
                excluded.append((original_name, f"{len(bands)} labelled bands for a {band_count}-band resistor"))
                continue
            bands, changes = recolour(bands, expected)
            colour_changes.update(changes)

            images.append({
                "original_name": original_name,
                "original_split": image_path.split("/", 1)[0],
                "zip_path": image_path,
                "resistor": resistor,
                "band_count": band_count,
                "value_ohms": parse_value(match["value"]),
                "tolerance_percent": int(match["tolerance"]),
                "recoloured_bands": len(changes),
                "deleted_outlines": deleted_outlines,
                "bands": bands,
            })

        # --- Split by resistor -------------------------------------------------------
        resistors = sorted({image["resistor"] for image in images})
        band_count_of = {image["resistor"]: image["band_count"] for image in images}
        colours_in_data = {name for image in images for name, _ in image["bands"]}
        rejected_draws = []  # (seed, {split: missing colours}), reported in the summary
        for seed in range(FIRST_SPLIT_SEED, FIRST_SPLIT_SEED + MAX_SPLIT_ATTEMPTS):
            split_of = split_resistors(resistors, band_count_of, seed)
            colours_per_split = {split: {name for image in images if split_of[image["resistor"]] == split
                                         for name, _ in image["bands"]} for split in SPLITS}
            if all(colours == colours_in_data for colours in colours_per_split.values()):
                break
            rejected_draws.append((seed, {split: sorted(colours_in_data - colours)
                                          for split, colours in colours_per_split.items()
                                          if colours != colours_in_data}))
        else:
            raise RuntimeError("no seed puts every colour in every split")
        for image in images:
            image["split"] = split_of[image["resistor"]]

        # --- Neutral ids: numbered after a shuffle, so the id reveals neither the resistor
        # nor the original order.
        shuffled = list(images)
        random.Random(ID_SEED).shuffle(shuffled)
        for number, image in enumerate(shuffled, start=1):
            image["id"] = f"j{number:04d}"

        # --- Files ---------------------------------------------------------------------
        if OUTPUT_DIR.exists():
            shutil.rmtree(OUTPUT_DIR)
        for split in SPLITS:
            (OUTPUT_DIR / "images" / split).mkdir(parents=True)
            (OUTPUT_DIR / "labels" / split).mkdir(parents=True)
        for image in sorted(images, key=lambda image: image["id"]):
            image_file = OUTPUT_DIR / "images" / image["split"] / f"{image['id']}.jpg"
            image_file.write_bytes(archive.read(image["zip_path"]))
            label_lines = []
            for name, points in image["bands"]:
                x_centre, y_centre, width, height = polygon_to_yolo_box(points)
                label_lines.append(f"{CLASS_NAMES.index(name)} {x_centre:.6f} {y_centre:.6f} "
                                   f"{width:.6f} {height:.6f}")
            label_file = OUTPUT_DIR / "labels" / image["split"] / f"{image['id']}.txt"
            label_file.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

    images.sort(key=lambda image: image["id"])
    metadata_columns = ["id", "split", "resistor", "band_count", "value_ohms", "tolerance_percent",
                        "original_name", "original_split", "recoloured_bands", "deleted_outlines"]
    with open(OUTPUT_DIR / "metadata.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=metadata_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(images)
    with open(OUTPUT_DIR / "bands.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["id", "split", "position", "colour", "polygon"])
        for image in images:
            for position, (name, points) in enumerate(image["bands"], start=1):
                polygon = " ".join(f"{x:.6f} {y:.6f}" for x, y in points)
                writer.writerow([image["id"], image["split"], position, name, polygon])
    data_yaml = {"path": str(OUTPUT_DIR.resolve()), "train": "images/train", "val": "images/val",
                 "test": "images/test", "names": dict(enumerate(CLASS_NAMES))}
    (OUTPUT_DIR / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    # --- Summary -----------------------------------------------------------------------
    summary = [f"Source: {ZIP_PATH}", ""]
    summary.append(f"Excluded images: {len(excluded)}")
    for reason, count in Counter(reason for _, reason in excluded).most_common():
        summary.append(f"  {count:>3}  {reason}")
    summary.append("")
    summary.append(f"Kept: {len(images)} images of {len(resistors)} resistors "
                   f"({sum(c == 4 for c in band_count_of.values())} four-band, "
                   f"{sum(c == 5 for c in band_count_of.values())} five-band)")
    summary.append(f"Recoloured from the file name: {sum(i['recoloured_bands'] > 0 for i in images)} images, "
                   f"{sum(colour_changes.values())} bands; outlines deleted: "
                   f"{sum(i['deleted_outlines'] for i in images)}")
    for (old, new), count in colour_changes.most_common():
        summary.append(f"  {count:>3}  {old} -> {new}")
    summary.append("")
    summary.append(f"Split by resistor, seed {seed} ({seed - FIRST_SPLIT_SEED + 1} draws until every "
                   f"colour was in every split). Rejected draws (missing colours):")
    for rejected_seed, missing in rejected_draws:
        summary.append(f"  seed {rejected_seed}: " + "; ".join(f"{split} lacks {', '.join(colours)}"
                                                           for split, colours in missing.items()))
    summary.append(f"  {'split':<6} {'resistors':>9} {'4-band':>7} {'5-band':>7} {'images':>7} {'bands':>6}")
    for split in SPLITS:
        split_resistor_list = [r for r in resistors if split_of[r] == split]
        split_images = [image for image in images if image["split"] == split]
        summary.append(f"  {split:<6} {len(split_resistor_list):>9} "
                       f"{sum(band_count_of[r] == 4 for r in split_resistor_list):>7} "
                       f"{sum(band_count_of[r] == 5 for r in split_resistor_list):>7} "
                       f"{len(split_images):>7} {sum(len(i['bands']) for i in split_images):>6}")
    summary.append("")
    summary.append("Bands per colour (train / val / test / total):")
    colour_counts = {split: Counter(name for image in images if image["split"] == split
                                    for name, _ in image["bands"]) for split in SPLITS}
    for name in CLASS_NAMES:
        counts = [colour_counts[split][name] for split in SPLITS]
        summary.append(f"  {name:<7} {counts[0]:>5} {counts[1]:>5} {counts[2]:>5} {sum(counts):>6}")
    # The resistor is the unit of evidence: a colour seen on one resistor only cannot be
    # measured reliably, however many photos that resistor has.
    summary.append("")
    summary.append("Resistors carrying each colour (train / val / test / total):")
    resistors_with = {split: {name: {image["resistor"] for image in images if image["split"] == split
                                     and name in [band_name for band_name, _ in image["bands"]]}
                              for name in CLASS_NAMES} for split in SPLITS}
    for name in CLASS_NAMES:
        counts = [len(resistors_with[split][name]) for split in SPLITS]
        summary.append(f"  {name:<7} {counts[0]:>5} {counts[1]:>5} {counts[2]:>5} {sum(counts):>6}")

    summary_text = "\n".join(summary)
    (OUTPUT_DIR / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
