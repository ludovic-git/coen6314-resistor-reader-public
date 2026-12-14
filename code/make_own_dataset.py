"""The own train/val photos laid out like data/processed/jaymarks, for M2.

Reads the 640 squares (data/raw/own_photos/<session>/640/) and the reviewed labels
(data/processed/own_photos_prelabels/labels/, review_labels.py) of the TRAIN and VAL references
only; the test photos are never copied. Nothing in data/raw is changed: the photos are copied.

Same layout as data/processed/jaymarks, so that train_yolo.py, yolo_read.py and
jetson_resolution.py read both datasets the same way:
  images/{train,val}/<id>.png    the 640 squares (PNG, as taken: no new compression)
  labels/{train,val}/<id>.txt    YOLO boxes, one per band (class = colour)
  metadata.csv                   id, split, resistor (= catalogue reference), band count, value,
                                 tolerance, piece, lighting, camera
  bands.csv                      one row per band, in READING order (the order of the catalogue
                                 colours), outline = the four corners of the box, as Jaymarks

Run from the project root, after review_labels.py:
  .venv/bin/python code/make_own_dataset.py
"""

import csv
import shutil
from pathlib import Path

from hsv_baseline import COLOURS
from review_labels import order_along, read_labels

LABELS = Path("data/processed/own_photos_prelabels")
PHOTOS = Path("data/raw/own_photos")
CATALOGUE = Path("resistor_catalog.csv")
OUT = Path("data/processed/own_photos")


def main():
    with open(CATALOGUE, encoding="utf-8") as f:
        catalogue = {row["reference_id"]: row for row in csv.DictReader(f)}
    with open(LABELS / "prelabels.csv", encoding="utf-8") as f:
        photos = list(csv.DictReader(f))
    if OUT.exists():
        shutil.rmtree(OUT)  # rebuilt from the sources every time: never edited by hand
    metadata, bands = [], []
    for row in photos:
        split, stem = row["split"], row["photo"]
        if split not in ("train", "val") or catalogue[row["reference_id"]]["split"] != split:
            raise SystemExit(f"{stem}: split {split} is not train/val or does not match the catalogue")
        reference, piece, lighting, camera = stem.split("_")
        boxes = order_along(read_labels(LABELS / "labels" / split / f"{stem}.txt"))
        colours = [COLOURS[int(box[4])] for box in boxes]
        expected = row["expected"].split("-")
        if colours[::-1] == expected:
            boxes = boxes[::-1]
        elif colours != expected:
            raise SystemExit(f"{stem}: labels {colours} are not the catalogue colours {expected}")
        for folder in ("images", "labels"):
            (OUT / folder / split).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(next(PHOTOS.glob(f"*/640/{stem}.png")), OUT / "images" / split / f"{stem}.png")
        shutil.copyfile(LABELS / "labels" / split / f"{stem}.txt", OUT / "labels" / split / f"{stem}.txt")
        entry = catalogue[row["reference_id"]]
        metadata.append({"id": stem, "split": split, "resistor": row["reference_id"], "band_count": len(boxes),
                         "value_ohms": float(entry["nominal_ohm"]), "tolerance_percent": entry["tolerance_pct"],
                         "piece": piece, "lighting": lighting, "camera": camera})
        for position, (x1, y1, x2, y2, colour) in enumerate(boxes, start=1):
            corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            bands.append({"id": stem, "split": split, "position": position, "colour": COLOURS[int(colour)],
                          "polygon": " ".join(f"{x / 640:.6f} {y / 640:.6f}" for x, y in corners)})
    for name, rows in (("metadata.csv", metadata), ("bands.csv", bands)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    for split in ("train", "val"):
        chosen = [m for m in metadata if m["split"] == split]
        print(f"{split}: {len(chosen)} photos, {len({m['resistor'] for m in chosen})} references, "
              f"{sum(m['band_count'] for m in chosen)} bands")


if __name__ == "__main__":
    main()
