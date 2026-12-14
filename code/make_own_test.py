"""The own TEST photos laid out like data/processed/own_photos, for the single final reading.

Copies the 640 squares (data/raw/own_photos/<session>/640/, as taken, the same squares the val photos
come from) of the references that resistor_catalog.csv puts in TEST. The test photos were never
pre-labelled or reviewed, so there are no band boxes: bands.csv gives each band's true colour,
in reading order, with an empty outline. The true colours are the colour code of the catalogue value,
as for the val labels (make_verification_sheet.expected_bands). Scores on these photos are therefore
image-level only (value, colour sequence, band count). Nothing in data/raw is changed.

Run once, from the project root, right before the final test reading:
  .venv/bin/python code/make_own_test.py
Output: data/processed/own_test/ (images/test/<id>.png, metadata.csv, bands.csv)
"""

import csv
import shutil
from decimal import Decimal
from pathlib import Path

from make_verification_sheet import expected_bands

PHOTOS = Path("data/raw/own_photos")
CATALOGUE = Path("resistor_catalog.csv")
OUT = Path("data/processed/own_test")
FRENCH = {"noir": "black", "marron": "brown", "rouge": "red", "orange": "orange", "jaune": "yellow",
          "vert": "green", "bleu": "blue", "violet": "violet", "gris": "grey", "blanc": "white",
          "or": "gold", "argent": "silver"}  # as prelabel_own_photos.py


def main():
    with open(CATALOGUE, encoding="utf-8") as f:
        catalogue = {row["reference_id"]: row for row in csv.DictReader(f)}
    if OUT.exists():
        shutil.rmtree(OUT)  # rebuilt from the sources every time
    (OUT / "images" / "test").mkdir(parents=True)
    metadata, bands = [], []
    for square in sorted(PHOTOS.glob("*/640/R*.png")):
        stem = square.stem
        reference, piece, lighting, camera = stem.split("_")
        entry = catalogue[f"AI-{reference}"]
        if entry["split"] != "test":
            continue
        colours = [FRENCH[c] for c in expected_bands(Decimal(entry["nominal_ohm"]), int(float(entry["tolerance_pct"])))]
        shutil.copyfile(square, OUT / "images" / "test" / f"{stem}.png")
        metadata.append({"id": stem, "split": "test", "resistor": entry["reference_id"], "band_count": len(colours),
                         "value_ohms": float(entry["nominal_ohm"]), "tolerance_percent": entry["tolerance_pct"],
                         "piece": piece, "lighting": lighting, "camera": camera})
        bands += [{"id": stem, "split": "test", "position": k, "colour": c, "polygon": ""}
                  for k, c in enumerate(colours, start=1)]
    for name, rows in (("metadata.csv", metadata), ("bands.csv", bands)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    cameras = {m["camera"] for m in metadata}
    print(f"test: {len(metadata)} photos, {len({m['resistor'] for m in metadata})} references, "
          + ", ".join(f"{c} {sum(m['camera'] == c for m in metadata)}" for c in sorted(cameras)))


if __name__ == "__main__":
    main()
