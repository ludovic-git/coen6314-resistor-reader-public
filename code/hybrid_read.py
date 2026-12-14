"""Hybrid diagnostic H1: M1's band boxes, M0's colour rules, the same decoder.

Where does M1's lead over M0 come from: finding the bands, or naming their colours? This
script keeps the boxes found by YOLO (M1) but names each band with M0's 12 Gaussian colours
(median HSV-cone colour at the box centre, hsv_baseline.py), then decodes with the common
decoder. Comparing it with M0 (both steps classical) and M1 (both steps learned) splits the gap:
  H1 - M0 = what better band finding gives, with the same colour rules;
  M1 - H1 = what better colour naming gives, with the same boxes.
No training: M1's weights and M0's colour models (fitted on train) are reused as they are.
Validation only; the test split is never read.

Run from the project root:
  .venv/bin/python code/hybrid_read.py outputs/jetson_runs/m1_b8_seed0/weights/best.pt
Outputs (outputs/jaymarks/hybrid/):
  predictions_val.csv, predictions_val_cues.csv   one row per image, old decoder and decoder with cues
  summary.txt                                     exact values, and the split of the gap
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from band_labels import box_corners
from results_io import HSV_DIR, is_true, read_csv
from hsv_baseline import (EVALUATION_SPLIT, IMAGE_SIZE, PROCESSED_DIR, along_axis, band_colour, code_reading,
                          colour_costs, colour_features, decode, fit_colour_models, fit_reading_cues, hsv_cone,
                          load_bands)
from yolo_read import candidate_boxes, select_bands

OUTPUT_DIR = Path("outputs/jaymarks/hybrid")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("weights", type=Path, help="best.pt of M1")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    network = YOLO(str(args.weights)).model.float().eval()
    train_features, train_rows = colour_features("train", load_bands("train"))
    models = fit_colour_models(train_features, [colour for _, colour in train_rows])
    cues = fit_reading_cues()
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}

    results = {"": [], "_cues": []}
    for image_id, bands in load_bands(EVALUATION_SPLIT).items():
        image = Image.open(PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg").convert("RGB")
        boxes, _ = select_bands(*candidate_boxes(network, image))  # M1's boxes; its colour scores are dropped
        true_colours = [colour for colour, _ in bands]
        true_value = float(metadata[image_id]["value_ohms"])
        outlines = [box_corners((x1 + x2) / 2 / IMAGE_SIZE, (y1 + y2) / 2 / IMAGE_SIZE,
                                (x2 - x1) / IMAGE_SIZE, (y2 - y1) / IMAGE_SIZE) for x1, y1, x2, y2 in boxes.tolist()]
        for suffix, reading_cues in [("", None), ("_cues", cues)]:
            reading = []
            if len(outlines) >= 3:
                cone = hsv_cone(image)
                order, positions = along_axis(outlines)
                costs = colour_costs(models, np.array([band_colour(cone, outlines[index]) for index in order]))
                reading = code_reading(costs, positions, reading_cues, cost_unit=2)  # costs are -2 log
            value = decode(reading) if reading else None
            results[suffix].append({
                "id": image_id, "resistor": metadata[image_id]["resistor"],
                "true_colours": " ".join(true_colours), "read_colours": " ".join(reading),
                "bands_found": len(outlines), "band_count_right": len(outlines) == len(true_colours),
                "exact_sequence": reading == true_colours,
                "exact_value": value is not None and math.isclose(value, true_value)})

    for suffix, rows in results.items():
        with open(OUTPUT_DIR / f"predictions_{EVALUATION_SPLIT}{suffix}.csv", "w", newline="",
                  encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def exact(path):
        return sum(is_true(row["exact_value"]) for row in read_csv(path))

    yolo_dir = Path("outputs/jaymarks/yolo") / args.weights.parent.parent.name
    summary = [f"H1: M1's boxes ({args.weights}), M0's Gaussian colours, common decoder. "
               f"Scored on: {EVALUATION_SPLIT}, {len(results[''])} images.", "",
               "Exact value (old decoder / decoder with direction cues):"]
    table = [("M0, HSV, finds its own bands", HSV_DIR / "full_predictions_val{}.csv"),
             ("H1, M1's boxes + M0's colours", OUTPUT_DIR / "predictions_val{}.csv"),
             ("M0's colours on the true band outlines", HSV_DIR / "predictions_val{}.csv"),
             ("M1, YOLO boxes and colours", yolo_dir / "predictions_val{}.csv")]
    counts = {}
    for label, pattern in table:
        counts[label] = [exact(str(pattern).format(suffix)) for suffix in ("", "_cues")]
        summary.append(f"   {label:<40} {counts[label][0]:>3} / {counts[label][1]:>3}")
    m0, h1, m1 = (counts[label][1] for label in (table[0][0], table[1][0], table[3][0]))
    summary += ["", f"With cues: better band finding (H1 - M0) +{h1 - m0} images; "
                    f"better colour naming (M1 - H1) +{m1 - h1} images."]
    text = "\n".join(summary)
    (OUTPUT_DIR / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
