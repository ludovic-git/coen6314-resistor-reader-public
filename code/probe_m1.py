"""Probe M1 (YOLO) on the validation images: robustness, occlusion, shortcut, and its errors.

Four questions from lectures 9 and 10:
1. Robustness (lecture 10, pp. 44-48): is the value still read on modified copies
   of the images (darker, brighter, blurred, shifted, rotated, warmer or colder light)?
   Each condition is scored on its own; the original images are the reference.
2. Occlusion (lecture 10, pp. 97 and 100, point 7): does M1 need what is around the bands?
   - "bands only": every pixel outside the true band boxes is painted grey (the body, the
     leads and the background disappear);
   - "bands hidden": the true band boxes are painted grey (sanity check: nothing should be read).
3. Body-colour shortcut (lecture 10, pp. 96-97): in Jaymarks a blue body always goes with a
   brown 1 % tolerance band, a beige body with a gold 5 % band. If M1 relied on the body for
   the tolerance band, hiding the body ("bands only") would break the tolerance band more than
   the other bands. Measured: tolerance band right, and other bands right, with and without
   the body.
4. Errors (lecture 7, pp. 55-57; lecture 9, p. 110): the images M1 reads wrong, drawn with the
   bands it found and their scores; and how confident M1 was on its right and wrong readings.

Validation only; the test split is never read. The model, thresholds and decoder are those of
yolo_read.py.

Run from the project root:
  .venv/bin/python code/probe_m1.py outputs/jetson_runs/m1_b8_seed0/weights/best.pt
Outputs (outputs/jaymarks/analysis/):
  m1_probes.txt     robustness, occlusion, shortcut and confidence results
  m1_errors.pdf     the misread validation images (Jaymarks, CC BY 4.0)
"""

import argparse
import csv
import math
from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from ultralytics import YOLO

from hsv_baseline import COLOURS, EVALUATION_SPLIT, IMAGE_SIZE, PROCESSED_DIR, load_bands
from yolo_read import candidate_boxes, read_image, select_bands, true_boxes

OUTPUT_DIR = Path("outputs/jaymarks/analysis")
GREY = (128, 128, 128)


def colour_cast(image, red, blue):
    """Warmer (red > 1) or colder (blue > 1) light: scale the red and blue channels."""
    pixels = np.asarray(image, dtype=np.float32)
    pixels[..., 0] *= red
    pixels[..., 2] *= blue
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def shift(image, pixels):
    """Move the image right and down by pixels; the uncovered border is black, like the letterbox."""
    moved = Image.new("RGB", image.size)
    moved.paste(image, (pixels, pixels))
    return moved


CONDITIONS = {
    "original": lambda image: image,
    "darker (x0.6)": lambda image: ImageEnhance.Brightness(image).enhance(0.6),
    "brighter (x1.4)": lambda image: ImageEnhance.Brightness(image).enhance(1.4),
    "blurred (radius 2 px)": lambda image: image.filter(ImageFilter.GaussianBlur(2)),
    "darker and blurred": lambda image: ImageEnhance.Brightness(image).enhance(0.6).filter(ImageFilter.GaussianBlur(2)),
    "shifted 40 px": lambda image: shift(image, 40),
    "rotated 30 deg": lambda image: image.rotate(30, fillcolor=(0, 0, 0)),
    "warmer light (red x1.15)": lambda image: colour_cast(image, 1.15, 1.0),
    "colder light (blue x1.15)": lambda image: colour_cast(image, 1.0, 1.15),
}


def occlude(image, boxes, keep_bands):
    """Paint grey either everything outside the band boxes (keep_bands) or the band boxes."""
    if keep_bands:
        covered = Image.new("RGB", image.size, GREY)
        for x1, y1, x2, y2 in boxes.tolist():
            region = (int(x1), int(y1), int(math.ceil(x2)), int(math.ceil(y2)))
            covered.paste(image.crop(region), region[:2])
        return covered
    covered = image.copy()
    draw = ImageDraw.Draw(covered)
    for x1, y1, x2, y2 in boxes.tolist():
        draw.rectangle((x1, y1, x2, y2), fill=GREY)
    return covered


def band_hits(result):
    """(tolerance band right?, number of other bands right, number of other bands) for one image."""
    true_colours, read_colours = result["true_colours"].split(), result["read_colours"].split()
    if len(read_colours) != len(true_colours):
        return False, 0, len(true_colours) - 1
    return (read_colours[-1] == true_colours[-1],
            sum(a == b for a, b in zip(true_colours[:-1], read_colours[:-1])), len(true_colours) - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("weights", type=Path, help="best.pt of a training run")
    args = parser.parse_args()
    figure_style.apply()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    network = YOLO(str(args.weights)).model.float().eval()
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}
    images = [(image_id, bands, Image.open(PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg").convert("RGB"))
              for image_id, bands in load_bands(EVALUATION_SPLIT).items()]

    def read_all(transform):
        rows = []
        for image_id, bands, image in images:
            boxes, scores = select_bands(*candidate_boxes(network, transform(image, bands)))
            result, _ = read_image(boxes, scores, bands, float(metadata[image_id]["value_ohms"]))
            rows.append((image_id, bands, boxes, scores, result))
        return rows

    lines = [f"M1 probes on {len(images)} {EVALUATION_SPLIT} images ({args.weights})", "",
             "1. Robustness: exact value on modified copies (each condition alone)"]
    original = None
    for name, change in CONDITIONS.items():
        rows = read_all(lambda image, bands: change(image))
        if name == "original":
            original = rows
        exact = sum(row[4]["exact_value"] for row in rows)
        count_right = sum(row[4]["band_count_right"] for row in rows)
        lines.append(f"   {name:<28} {exact:>3} / {len(rows)} ({100 * exact / len(rows):5.1f} %)   "
                     f"right number of bands {count_right}")

    lines += ["", "2-3. Occlusion and body-colour shortcut (true band boxes used as masks)"]
    for name, rows in [("original", original),
                       ("bands only (body hidden)", read_all(lambda image, bands: occlude(image, true_boxes(bands), True))),
                       ("bands hidden", read_all(lambda image, bands: occlude(image, true_boxes(bands), False)))]:
        exact = sum(row[4]["exact_value"] for row in rows)
        hits = [band_hits(row[4]) for row in rows]
        tolerance = sum(hit[0] for hit in hits)
        others, other_total = sum(hit[1] for hit in hits), sum(hit[2] for hit in hits)
        found = sum(row[4]["bands_found"] for row in rows)
        lines.append(f"   {name:<26} exact value {exact:>3} / {len(rows)}; tolerance band right {tolerance} / {len(rows)} "
                     f"({100 * tolerance / len(rows):.0f} %); other bands right {others} / {other_total} "
                     f"({100 * others / other_total:.0f} %); bands found {found}")

    # --- 4. Errors and confidence -----------------------------------------------------------
    def confidence(scores):
        return float(scores.max(dim=1).values.min()) if len(scores) else 0.0  # weakest kept band

    right = [confidence(row[3]) for row in original if row[4]["exact_value"]]
    wrong = [(confidence(row[3]), row) for row in original if not row[4]["exact_value"]]
    lines += ["", "4. Confidence = score of the weakest band kept in the image",
              f"   right readings: median {np.median(right):.2f} ({len(right)} images)",
              f"   wrong readings: median {np.median([value for value, _ in wrong]):.2f} ({len(wrong)} images)",
              "   wrong readings, most confident first:"]
    wrong.sort(key=lambda pair: -pair[0])
    for value, (image_id, _, _, _, result) in wrong:
        lines.append(f"     {image_id} weakest band {value:.2f}  true: {result['true_colours']:<34} "
                     f"read: {result['read_colours']}")

    columns = 4
    figure_rows = math.ceil(len(wrong) / columns)
    figure, axes = plt.subplots(figure_rows, columns, figsize=(7.16, 1.9 * figure_rows))  # IEEE: two columns wide
    for axis in axes.flat:
        axis.axis("off")
    for axis, (_, (image_id, bands, boxes, scores, result)) in zip(axes.flat, wrong):
        drawing = images[[item[0] for item in images].index(image_id)][2].copy()
        draw = ImageDraw.Draw(drawing)
        for (x1, y1, x2, y2), band_scores in zip(boxes.tolist(), scores):
            draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 255), width=3)
            draw.text((x1, y1 - 12), f"{COLOURS[int(band_scores.argmax())]} {float(band_scores.max()):.2f}",
                      fill=(255, 255, 0))
        # Crop around the bands so they stay visible at column width.
        corners = boxes.tolist() + true_boxes(bands).tolist()
        left = max(0, min(box[0] for box in corners) - 60)
        top = max(0, min(box[1] for box in corners) - 60)
        right_edge = min(IMAGE_SIZE, max(box[2] for box in corners) + 60)
        bottom = min(IMAGE_SIZE, max(box[3] for box in corners) + 60)
        axis.imshow(drawing.crop((int(left), int(top), int(right_edge), int(bottom))))
        axis.set_title(f"{image_id}\ntrue: {result['true_colours']}\nread: {result['read_colours'] or '-'}",
                       fontsize=5.5)
    figure.text(0.5, 0.005, "Validation images from Jaymarks, Resistor and Band Detection (CC BY 4.0); "
                "magenta: bands found by M1, with colour and score.", ha="center", fontsize=5.5)
    figure.tight_layout(rect=(0, 0.02, 1, 1))
    figure.savefig(OUTPUT_DIR / "m1_errors.pdf", dpi=200)
    plt.close(figure)

    text = "\n".join(lines)
    (OUTPUT_DIR / "m1_probes.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
