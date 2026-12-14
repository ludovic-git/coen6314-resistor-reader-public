"""iPhone against Jetson camera on the own train/val photos: what the network sees.

The same resistors were photographed by both cameras in the same position, so any difference
between the two 640 x 640 squares comes from the camera (sensor, lens, processing). Measured on
the photos of data/processed/own_photos (make_own_dataset.py; the test photos are never read):
1. Size: mean band box and resistor length (first to last band), in pixels of the 640 input,
   against the Jaymarks training bands at 640 (letterbox: longest side to 640).
2. Sharpness: variance of the Laplacian inside the box around the bands (higher = more edges;
   sharpening halos also raise it).
3. Background: mean colour farther than 60 px from the bands (brightness, R/G and B/G for the
   colour cast).
4. Band colours: median H, S, V (OpenCV scale: H 0-180) of the central half of each band box,
   per colour, camera and lighting.
A contact sheet shows the val pairs side by side, cropped around the bands, same size.
Nothing is tuned here.

Run from the project root, after make_own_dataset.py:
  .venv/bin/python code/compare_cameras.py
Outputs (outputs/personal/analysis/):
  camera_comparison.txt     the numbers above, then one line per val photo
  val_iphone_vs_jetson.jpg  the contact sheet (image: kept out of git)
"""

import csv
from pathlib import Path

import figure_style

import cv2
import numpy as np
from PIL import Image

from hsv_baseline import COLOURS, OWN_DIR

JAYMARKS = Path("data/processed/jaymarks")
OUT = Path("outputs/personal/analysis")
MARGIN = 60          # background = farther than this from the bands (px)
SHEET_CELL = (330, 110)  # width, height of one crop on the contact sheet


def boxes(split, stem, size):
    """True band boxes in pixels: (colour index, x1, y1, x2, y2)."""
    out = []
    for line in open(OWN_DIR / "labels" / split / f"{stem}.txt"):
        colour, x, y, w, h = map(float, line.split())
        out.append((int(colour), (x - w / 2) * size, (y - h / 2) * size, (x + w / 2) * size, (y + h / 2) * size))
    return out


def measure(split, stem, camera, lighting):
    image = cv2.imread(str(OWN_DIR / "images" / split / f"{stem}.png"))
    size = image.shape[0]
    bands = boxes(split, stem, size)
    x1, y1 = int(min(b[1] for b in bands)), int(min(b[2] for b in bands))
    x2, y2 = int(max(b[3] for b in bands)), int(max(b[4] for b in bands))
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    outside = np.ones(grey.shape, bool)
    outside[max(0, y1 - MARGIN):y2 + MARGIN, max(0, x1 - MARGIN):x2 + MARGIN] = False
    blue, green, red = image[outside].astype(float).mean(axis=0)
    colours = []
    for colour, a, b, c, d in bands:  # central half of the box: less body around the band
        qa, qb, qc, qd = int(a + (c - a) / 4), int(b + (d - b) / 4), int(c - (c - a) / 4), int(d - (d - b) / 4)
        colours.append((COLOURS[colour], *np.median(hsv[qb:qd + 1, qa:qc + 1].reshape(-1, 3), axis=0)))
    return {"stem": stem, "split": split, "camera": camera, "lighting": lighting,
            "band_w": np.mean([b[3] - b[1] for b in bands]), "band_h": np.mean([b[4] - b[2] for b in bands]),
            "length": x2 - x1, "sharpness": cv2.Laplacian(grey[y1:y2, x1:x2], cv2.CV_64F).var(),
            "background": max(blue, green, red), "r_g": red / green, "b_g": blue / green, "colours": colours,
            "crop": image[max(0, y1 - 30):y2 + 30, max(0, x1 - 30):x2 + 30]}


def jaymarks_band_sizes():
    """Width and height of the Jaymarks training bands at the network input (letterbox to 640)."""
    widths, heights = [], []
    for label in sorted((JAYMARKS / "labels" / "train").glob("*.txt")):
        image = next((JAYMARKS / "images" / "train").glob(label.stem + ".*"))
        width, height = Image.open(image).size
        scale = 640 / max(width, height)
        for line in open(label):
            _, _, _, w, h = map(float, line.split())
            widths.append(w * width * scale)
            heights.append(h * height * scale)
    return np.array(widths), np.array(heights)


def contact_sheet(photos):
    by_stem = {p["stem"]: p for p in photos}
    rows = []
    for pair in sorted({p["stem"].rsplit("_", 1)[0] for p in photos}):
        cells = []
        for camera in ("iphone", "jetson"):
            crop = cv2.resize(by_stem[f"{pair}_{camera}"]["crop"], SHEET_CELL, interpolation=cv2.INTER_CUBIC)
            label = np.full((30, SHEET_CELL[0], 3), 255, dtype=np.uint8)
            camera_name = "iPhone" if camera == "iphone" else "IMX219"
            cv2.putText(label, f"{pair}   {camera_name}", (4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.60,
                        (30, 30, 30), 1, cv2.LINE_AA)
            cells.append(np.vstack((label, crop)))
        separator = np.full((cells[0].shape[0], 6, 3), 255, dtype=np.uint8)
        rows.append(np.hstack([cells[0], separator, cells[1]]))
    # Two six-pair panels keep corresponding views adjacent at print size.
    middle = len(rows) // 2
    gap = np.full((middle * rows[0].shape[0], 20, 3), 255, dtype=np.uint8)
    sheet = np.hstack((np.vstack(rows[:middle]), gap, np.vstack(rows[middle:])))
    cv2.imwrite(str(OUT / "val_iphone_vs_jetson.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OWN_DIR / "metadata.csv", encoding="utf-8") as f:
        photos = [measure(row["split"], row["id"], row["camera"], row["lighting"]) for row in csv.DictReader(f)]
    lines = ["Own photos, iPhone against Jetson (640 x 640 squares, true band boxes)", ""]
    for split in ("train", "val"):
        for camera in ("iphone", "jetson"):
            chosen = [p for p in photos if p["split"] == split and p["camera"] == camera]
            lines.append(f"{split:5s} {camera:6s} {len(chosen):3d} photos: band {np.mean([p['band_w'] for p in chosen]):5.1f}"
                         f" x {np.mean([p['band_h'] for p in chosen]):5.1f} px, resistor {np.mean([p['length'] for p in chosen]):4.0f} px,"
                         f" sharpness (median) {np.median([p['sharpness'] for p in chosen]):5.0f},"
                         f" background {np.mean([p['background'] for p in chosen]):4.0f},"
                         f" R/G {np.mean([p['r_g'] for p in chosen]):.2f}, B/G {np.mean([p['b_g'] for p in chosen]):.2f}")
    widths, heights = jaymarks_band_sizes()
    lines += ["", f"Jaymarks train, {len(widths)} bands at 640: median {np.median(widths):.1f} x {np.median(heights):.1f} px, "
                  f"10th percentile {np.percentile(widths, 10):.1f} x {np.percentile(heights, 10):.1f} px",
              "", "Band colours on val, median H S V (OpenCV, H 0-180), iPhone | Jetson:"]
    val = [p for p in photos if p["split"] == "val"]
    for lighting in ("5000K", "2700K"):
        for colour in COLOURS:
            cells = []
            for camera in ("iphone", "jetson"):
                found = [c[1:] for p in val if p["camera"] == camera and p["lighting"] == lighting
                         for c in p["colours"] if c[0] == colour]
                if found:
                    h, s, v = np.median(found, axis=0)
                    cells.append(f"H {h:3.0f} S {s:3.0f} V {v:3.0f} (n={len(found)})")
            if len(cells) == 2:
                lines.append(f"  {lighting} {colour:7s} " + " | ".join(cells))
    lines += ["", "Per val photo:"]
    lines += [f"  {p['stem']:22s} band {p['band_w']:4.1f} x {p['band_h']:4.1f} px, sharpness {p['sharpness']:5.0f}, "
              f"background {p['background']:4.0f}" for p in val]
    (OUT / "camera_comparison.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    contact_sheet(val)
    print("\n".join(lines[:12]))
    print("written:", OUT / "camera_comparison.txt", OUT / "val_iphone_vs_jetson.jpg")


if __name__ == "__main__":
    main()
