"""Own val Jetson photos: 640 squares remade from the originals with and without the sharpening of capture_app.py.

1. remake = same crop + same sharpening as capture_app.py -> must equal the current copy (checks the recipe)
2. raw    = same crop, no sharpening
Then reads every val photo with the given weights (cues + repair), Jetson photos in the 3 versions.
Usage: .venv/bin/python code/no_sharpen.py <best.pt> [<best.pt> ...]
Output: outputs/personal/analysis/no_sharpen.txt (also printed).
Rewritten on 2026-12-12: the first version was lost in a PC crash.
"""
import csv, hashlib, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "code"))

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from ultralytics import YOLO
from hsv_baseline import OWN_DIR, fit_reading_cues, image_path, load_bands
from yolo_read import candidate_boxes, select_bands, repair_bands, read_image

copies = {}
for log in Path("data/raw/own_photos").glob("*/640/copies.csv"):
    for row in csv.DictReader(open(log)):
        copies[Path(row["copy"]).stem] = row  # the last copy of a photo wins (retakes)


def sharpen(image):  # same as capture_app.sharpen
    return image.filter(ImageFilter.MedianFilter(3)).filter(ImageFilter.UnsharpMask(radius=2, percent=120, threshold=2))


metadata = {r["id"]: r for r in csv.DictReader(open(OWN_DIR / "metadata.csv"))}
val = load_bands("val", OWN_DIR)
versions = {}
report = []  # lines written to the output file
for image_id in val:
    if metadata[image_id]["camera"] != "jetson":
        continue
    row = copies[image_id]
    source = Path(row["source"])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == row["source_sha256"], f"{source} changed"
    box = tuple(int(v) for v in list(row.values())[4].split()[1:5])
    square = ImageOps.exif_transpose(Image.open(source)).convert("RGB").crop(box)
    remake = sharpen(square)
    current = Image.open(image_path("val", image_id, OWN_DIR)).convert("RGB")
    diff = np.abs(np.asarray(remake, int) - np.asarray(current, int)).max()
    report.append(f"{image_id}: remake vs current copy, max difference {diff}")
    versions[image_id] = {"current": current, "remake": remake, "raw": square}

cues = fit_reading_cues("both")
for weights in sys.argv[1:]:
    network = YOLO(weights).model.float().eval()
    score = {"iphone current": 0, "jetson current": 0, "jetson remake": 0, "jetson raw": 0}
    lines = []
    for image_id, bands in val.items():
        value = float(metadata[image_id]["value_ohms"])
        todo = versions.get(image_id) or {"current": Image.open(image_path("val", image_id, OWN_DIR)).convert("RGB")}
        out = []
        for name, image in todo.items():
            all_boxes, all_scores = candidate_boxes(network, image)
            boxes, scores = repair_bands(*select_bands(all_boxes, all_scores), all_boxes, all_scores)
            r = read_image(boxes, scores, bands, value, cues)[0]
            score[f"{metadata[image_id]['camera']} {name}"] += r["exact_value"]
            out.append(f"{name}: {'OK ' if r['exact_value'] else '-- '}{r['read_colours']} ({len(boxes)})")
        if image_id in versions:
            lines.append(f"  {image_id:22s} " + " | ".join(out))
    report.append(f"{Path(weights).parent.parent.name}: " + ", ".join(f"{k} {v}/12" for k, v in score.items()))
    report.extend(lines)
text = "\n".join(report) + "\n"
print(text, end="")
(ROOT / "outputs/personal/analysis/no_sharpen.txt").write_text(text, encoding="utf-8")
