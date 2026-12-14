"""Pre-labels of the own photos (train and val only), to be checked by hand before M2.

For each pair (iPhone + Jetson, 640 x 640 copies of data/raw/own_photos/<session>/640/):
  1. iPhone: M1 finds the band boxes. The resistor is small in the 640 square, so M1 first
     runs on 2x zoomed tiles to locate it, then on a zoomed window around it (several zooms,
     the one whose band count is closest to the expected count is kept).
  2. Colours: never M1's guess. The expected colours come from the catalogue (IEC 60062
     code of the nominal value, as on the verification sheet) and are matched to the boxes
     in order along the resistor; M1's colour scores only choose the reading direction and,
     when bands are missing, which ones.
  3. Jetson: the cameras did not move while one lighting was photographed, so one homography
     (fitted on SIFT matches of the screen background between the iPhone and Jetson squares)
     carries the iPhone boxes into the Jetson square. The resistor lies 2-3 mm above the
     screen, so the carried boxes are then moved by the parallax shift measured on each photo
     (review_labels.parallax_shift).

Outputs (data/processed/own_photos_prelabels/, out of git like every label folder):
  labels/<split>/<photo>.txt   YOLO boxes, "class x_centre y_centre width height" (normalised)
  images/review/<photo>.jpg    the square with the numbered boxes, for checking
  prelabels.csv                one row per photo: bands found / expected, "check" when incomplete
  homographies.json            iPhone square -> Jetson square, per session and lighting

The test photos are never read (the test is read once, at the end).

Run from the project root:
  .venv/bin/python code/prelabel_own_photos.py data/raw/own_photos/2026-12-11
"""

import argparse
import csv
import itertools
import json
import sys
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from hsv_baseline import COLOURS  # the 12 class names, in the order of the YOLO classes
from make_verification_sheet import expected_bands
from review_labels import parallax_shift
from yolo_read import candidate_boxes, select_bands

WEIGHTS = Path("outputs/jetson_runs/m1_b8_seed0/weights/best.pt")  # M1
CATALOGUE = Path("resistor_catalog.csv")
OUT = Path("data/processed/own_photos_prelabels")
SPLITS = ("train", "val")
FRENCH = {"noir": "black", "marron": "brown", "rouge": "red", "orange": "orange", "jaune": "yellow",
          "vert": "green", "bleu": "blue", "violet": "violet", "gris": "grey", "blanc": "white",
          "or": "gold", "argent": "silver"}
LOCATE_TILE = 320               # tiles used to find the resistor (2x zoom), stride half a tile
WINDOWS = (320, 256, 213)       # windows tried around the resistor (2x, 2.5x, 3x zoom)
CONFIDENCE = 0.15               # as in yolo_read.py
HOMOGRAPHIES = OUT / "homographies.json"  # "<session>/<lighting>": 3 x 3, iPhone square -> Jetson square
MIN_INLIERS = 50                # a pair whose background matches this well helps fit the homography


def detect(network, image, x0, y0, size, confidence=CONFIDENCE):
    """M1 on the window (x0, y0, size) enlarged to 640; boxes back in the square's pixels."""
    window = image.crop((x0, y0, x0 + size, y0 + size)).resize((640, 640), Image.BICUBIC)
    boxes, scores = select_bands(*candidate_boxes(network, window), confidence=confidence)
    return boxes * size / 640 + torch.tensor([x0, y0, x0, y0]), scores


def locate(network, image):
    """Centre of the resistor: score-weighted centre of the boxes of the most confident tile."""
    best_total, centre = 0.0, (320.0, 320.0)
    for x0, y0 in itertools.product(range(0, 640 - LOCATE_TILE + 1, LOCATE_TILE // 2), repeat=2):
        boxes, scores = detect(network, image, x0, y0, LOCATE_TILE, confidence=0.1)
        weights = scores.max(dim=1).values
        if len(boxes) and weights.sum() > best_total:
            best_total = weights.sum().item()
            centres = (boxes[:, :2] + boxes[:, 2:]) / 2
            centre = tuple(((centres * weights[:, None]).sum(0) / weights.sum()).tolist())
    return centre


def find_bands(network, image, band_count):
    """Boxes and scores from the window whose band count is closest to the expected one."""
    centre_x, centre_y = locate(network, image)
    found = []
    for size in WINDOWS:
        x0 = int(min(max(centre_x - size / 2, 0), 640 - size))
        y0 = int(min(max(centre_y - size / 2, 0), 640 - size))
        boxes, scores = detect(network, image, x0, y0, size)
        mean_score = scores.max(dim=1).values.mean().item() if len(boxes) else 0.0
        found.append((abs(len(boxes) - band_count), -mean_score, size, boxes, scores))
    _, _, _, boxes, scores = min(found, key=lambda item: item[:3])
    return boxes, scores


def order_along(boxes):
    """Indices of the boxes from one end of the resistor to the other (main axis of the centres)."""
    centres = ((boxes[:, :2] + boxes[:, 2:]) / 2).numpy()
    if len(centres) < 2:
        return list(range(len(centres)))
    axis = np.linalg.svd(centres - centres.mean(0))[2][0]
    return list(np.argsort((centres - centres.mean(0)) @ axis))


def match_colours(scores, colours):
    """Give each box (in order along the resistor) a catalogue band, keeping the order.

    Both reading directions and, when the counts differ, every choice of which bands (or
    boxes) are missing are tried; M1's scores pick the most likely one. Returns a list of
    (box index, colour) pairs.
    """
    log_scores = torch.log(scores.clamp(min=1e-6))
    classes = [COLOURS.index(colour) for colour in colours]
    best = (-float("inf"), [])
    for sequence in (classes, classes[::-1]):
        shared = min(len(sequence), len(scores))
        for boxes_kept in itertools.combinations(range(len(scores)), shared):
            for bands_kept in itertools.combinations(range(len(sequence)), shared):
                pairs = [(box, sequence[band]) for box, band in zip(boxes_kept, bands_kept)]
                total = sum(log_scores[box, colour].item() for box, colour in pairs)
                if total > best[0]:
                    best = (total, pairs)
    return best[1]


def fit_homography(pairs):
    """iPhone square -> Jetson square, from the SIFT matches of the well-matched pairs."""
    sift = cv2.SIFT_create(4000)
    source, target = [], []
    for iphone, jetson in pairs:
        points_a, features_a = sift.detectAndCompute(cv2.imread(str(iphone), 0), None)
        points_b, features_b = sift.detectAndCompute(cv2.imread(str(jetson), 0), None)
        if features_a is None or features_b is None:
            continue
        good = [m for m, n in cv2.BFMatcher().knnMatch(features_a, features_b, k=2) if m.distance < 0.75 * n.distance]
        if len(good) < 8:
            continue
        a = np.float32([points_a[m.queryIdx].pt for m in good])
        b = np.float32([points_b[m.trainIdx].pt for m in good])
        _, inliers = cv2.findHomography(a, b, cv2.RANSAC, 3)
        if inliers is not None and inliers.sum() >= MIN_INLIERS:
            source.append(a[inliers.ravel() == 1])
            target.append(b[inliers.ravel() == 1])
    if not source:
        raise SystemExit("no pair matches well enough to fit the homography")
    homography, inliers = cv2.findHomography(np.vstack(source), np.vstack(target), cv2.RANSAC, 3)
    print(f"homography: {len(source)} pairs, {int(inliers.sum())} matched points")
    return homography


def carry(boxes, homography):
    """Upright boxes around the iPhone boxes' corners once carried into the Jetson square."""
    corners = np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]] for x1, y1, x2, y2 in boxes.tolist()])
    carried = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), homography).reshape(-1, 4, 2)
    return torch.tensor(np.concatenate([carried.min(1), carried.max(1)], axis=1))


def save(stem, split, image, boxes, labels):
    """YOLO label file and review picture of one photo; labels = [(box index, class)]."""
    folder = OUT / "labels" / split
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for box, colour in labels:
        x1, y1, x2, y2 = [min(max(v, 0.0), 640.0) / 640 for v in boxes[box].tolist()]
        lines.append(f"{colour} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    (folder / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    review = image.copy()
    draw = ImageDraw.Draw(review)
    for number, (box, colour) in enumerate(labels, start=1):
        x1, y1, x2, y2 = boxes[box].tolist()
        draw.rectangle([x1, y1, x2, y2], outline="magenta", width=1)
        draw.text((x2 + 2, y1 - 2), f"{number} {COLOURS[colour]}", fill="magenta")
    (OUT / "images" / "review").mkdir(parents=True, exist_ok=True)
    review.save(OUT / "images" / "review" / f"{stem}.jpg", quality=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session", type=Path, help="data/raw/own_photos/<date>")
    parser.add_argument("--overwrite", action="store_true",
                        help="redo photos that already have a label file (by default they are kept: hand corrections are never lost)")
    args = parser.parse_args()
    squares = args.session / "640"
    network = YOLO(WEIGHTS).model.eval()
    with open(CATALOGUE, newline="") as f:
        catalogue = {row["reference_id"]: row for row in csv.DictReader(f) if row["split"] in SPLITS}

    all_pairs = []
    for reference in catalogue:
        for iphone in sorted(squares.glob(f"{reference.removeprefix('AI-')}_*_iphone.png")):
            jetson = iphone.with_name(iphone.name.replace("_iphone", "_jetson"))
            if jetson.exists():
                all_pairs.append((reference, iphone, jetson))
    # one homography per lighting, fitted on all the pairs of the session: the set-up may be moved
    # between the two lightings. Saved for the review tool (review_labels.py).
    lighting_of = lambda path: path.stem.split("_")[2]
    homographies = {light: fit_homography([(i, j) for _, i, j in all_pairs if lighting_of(i) == light])
                    for light in sorted({lighting_of(i) for _, i, _ in all_pairs})}
    OUT.mkdir(parents=True, exist_ok=True)
    saved = json.loads(HOMOGRAPHIES.read_text()) if HOMOGRAPHIES.exists() else {}
    saved.update({f"{args.session.name}/{light}": h.tolist() for light, h in homographies.items()})
    HOMOGRAPHIES.write_text(json.dumps(saved, indent=1))

    pairs = [(reference, iphone, jetson) for reference, iphone, jetson in all_pairs if args.overwrite
             or not (OUT / "labels" / catalogue[reference]["split"] / f"{iphone.stem}.txt").exists()]
    if not pairs:
        print("nothing new to pre-label (use --overwrite to redo)")
        return

    rows = []
    for reference, iphone, jetson in pairs:
        row = catalogue[reference]
        colours = [FRENCH[c] for c in expected_bands(Decimal(row["nominal_ohm"]), int(float(row["tolerance_pct"])))]
        image = Image.open(iphone).convert("RGB")
        boxes, scores = find_bands(network, image, len(colours))
        order = order_along(boxes)
        boxes, scores = boxes[order], scores[order]
        labels = match_colours(scores, colours) if len(boxes) else []
        status = "complete" if len(labels) == len(colours) == len(boxes) else "check"
        save(iphone.stem, row["split"], image, boxes, labels)
        if len(boxes):
            homography = homographies[lighting_of(iphone)]
            jetson_image = Image.open(jetson).convert("RGB")
            # the resistor is 2-3 mm above the screen: move the carried boxes by the parallax shift
            dx, dy = parallax_shift(image, jetson_image, [[*b, 0] for b in boxes.tolist()], homography)
            save(jetson.stem, row["split"], jetson_image, carry(boxes, homography) + torch.tensor([dx, dy, dx, dy]), labels)
        else:
            save(jetson.stem, row["split"], Image.open(jetson).convert("RGB"), boxes, [])
        for camera, stem in (("iphone", iphone.stem), ("jetson", jetson.stem)):
            rows.append({"photo": stem, "split": row["split"], "reference_id": reference, "camera": camera,
                         "expected": "-".join(colours), "bands_found": len(boxes), "bands_expected": len(colours),
                         "labelled": "-".join(COLOURS[c] for _, c in labels), "status": status})
        print(f"{iphone.stem:<22} {len(boxes)}/{len(colours)} {status}")

    summary = OUT / "prelabels.csv"
    if summary.exists() and not args.overwrite:  # keep the rows of the photos done before
        with open(summary, newline="") as f:
            rows = list(csv.DictReader(f)) + rows
    with open(summary, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    complete = sum(r["status"] == "complete" for r in rows[-2 * len(pairs):] if r["camera"] == "iphone")
    print(f"{complete}/{len(pairs)} new pairs complete; the others are marked 'check' in {OUT / 'prelabels.csv'}")


if __name__ == "__main__":
    main()
