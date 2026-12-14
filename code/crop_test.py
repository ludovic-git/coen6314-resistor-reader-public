"""Own val photos: crop around the resistor and enlarge before reading (own val photos), with yolo_read's reading.

Modes:
  full    the 640 photo as it is (= yolo_read --own --cues --repair)
  auto    first pass on the full photo; window of 640/zoom px centred on the found bands, enlarged to 640
  oracle  same window, but centred on the TRUE bands (upper bound: what a perfect resistor finder would give)
Usage: .venv/bin/python code/crop_test.py <best.pt> [zoom ...]
Output: outputs/personal/analysis/crop_test_<run>.txt (also printed).
Rewritten on 2026-12-12: the first version was lost in a PC crash.
"""
import csv, os, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "code"))

import torch
from PIL import Image
from ultralytics import YOLO
from hsv_baseline import OWN_DIR, IMAGE_SIZE, fit_reading_cues, image_path, load_bands
from yolo_read import candidate_boxes, select_bands, repair_bands, read_image

weights = Path(sys.argv[1]); zooms = [float(z) for z in sys.argv[2:]] or [2.0]
network = YOLO(str(weights)).model.float().eval()
cues = fit_reading_cues("both")
metadata = {r["id"]: r for r in csv.DictReader(open(OWN_DIR / "metadata.csv"))}


def read(image, bands, value):
    all_boxes, all_scores = candidate_boxes(network, image)
    boxes, scores = repair_bands(*select_bands(all_boxes, all_scores), all_boxes, all_scores)
    return read_image(boxes, scores, bands, value, cues)[0], boxes


def crop(image, bands, centre, zoom):
    side = IMAGE_SIZE / zoom
    x0 = min(max(centre[0] - side / 2, 0), IMAGE_SIZE - side)
    y0 = min(max(centre[1] - side / 2, 0), IMAGE_SIZE - side)
    big = image.crop((round(x0), round(y0), round(x0 + side), round(y0 + side))).resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    moved = [(c, [((x * IMAGE_SIZE - x0) * zoom / IMAGE_SIZE, (y * IMAGE_SIZE - y0) * zoom / IMAGE_SIZE) for x, y in pts])
             for c, pts in bands]
    return big, moved


score = defaultdict(lambda: [0, 0, 0])  # (mode, camera) -> exact value, right band count, photos
lines = []
for image_id, bands in load_bands("val", OWN_DIR).items():
    camera = metadata[image_id]["camera"]; value = float(metadata[image_id]["value_ohms"])
    image = Image.open(image_path("val", image_id, OWN_DIR)).convert("RGB")
    result, boxes = read(image, bands, value)
    runs = [("full", result)]
    if len(boxes):
        auto_centre = ((boxes[:, 0] + boxes[:, 2]) / 2).mean().item(), ((boxes[:, 1] + boxes[:, 3]) / 2).mean().item()
    else:
        auto_centre = (IMAGE_SIZE / 2, IMAGE_SIZE / 2)  # nothing found: centre of the photo
    xs = [x for _, pts in bands for x, _ in pts]; ys = [y for _, pts in bands for _, y in pts]
    true_centre = ((min(xs) + max(xs)) / 2 * IMAGE_SIZE, (min(ys) + max(ys)) / 2 * IMAGE_SIZE)
    for zoom in zooms:
        for mode, centre in (("auto", auto_centre), ("oracle", true_centre)):
            runs.append((f"{mode} x{zoom:g}", read(*crop(image, bands, centre, zoom), value)[0]))
    for mode, r in runs:
        s = score[(mode, camera)]; s[0] += r["exact_value"]; s[1] += r["band_count_right"]; s[2] += 1
    lines.append(f"{image_id:22s} " + " | ".join(f"{m}: {'OK ' if r['exact_value'] else '-- '}{r['read_colours']}"
                                                  for m, r in runs))

out = [f"weights {weights.relative_to(ROOT) if weights.is_absolute() else weights}"]
modes = list(dict.fromkeys(m for m, _ in score))
for mode in modes:
    out.append(f"{mode:12s} " + "   ".join(f"{cam}: value {score[(mode, cam)][0]:2d}/{score[(mode, cam)][2]}, "
                                         f"band count {score[(mode, cam)][1]:2d}/{score[(mode, cam)][2]}"
                                         for cam in ("iphone", "jetson")))
text = "\n".join(out + [""] + lines) + "\n"
print(text, end="")
report = ROOT / "outputs/personal/analysis" / f"crop_test_{weights.parent.parent.name}.txt"
report.write_text(text, encoding="utf-8")
