"""Own TRAINING photos multiplied and made to look like the Jetson camera, for M3.

Why: M2 reads 9 / 12 iPhone photos of the own val but 0-2 / 12 Jetson photos: on the
Jetson squares the bands are half as large (about 15 px) and the colours have a cyan cast.
This script writes, from the reviewed own TRAIN photos only (the val and test photos are never
read; data/raw is never changed):
1. Colour-gain copies. Each photo is copied with random gains on the red and blue channels
   (green fixed), as another camera or white balance would give for the same surface (Afifi and
   Brown, ICCV 2019). The gains stay within the range measured between the two cameras on the
   training pairs (step 0 below), so they do not turn one band colour into another.
   Jetson photos: 4 copies (the first one unchanged), iPhone photos: 2 copies (the first one
   unchanged): the own photos weigh more against the 879 Jaymarks photos, the Jetson ones most.
2. "Jetson-like" iPhone photos. For each iPhone photo, a 1280 x 1280 square of the ORIGINAL photo,
   centred on the same spot as its 640 square, is reduced to 640: the resistor gets the size it
   has on the Jetson (about half). Then a slight blur, the Jetson/iPhone colour ratio measured in
   step 0 for that lighting, and a little noise. The labels are the iPhone labels moved and halved.
Step 0 (measure): for every training pair (same resistor, same lighting, both cameras), the mean
R, G, B inside the box around the bands (the lamp-lit resistor, not the screen); the ratio
Jetson / iPhone of R/G and B/G, median per lighting.

Run from the project root, after make_own_dataset.py:
  .venv/bin/python code/make_own_augmented.py
Output: data/processed/own_augmented/{images,labels}/train/ and own_augmented.txt (what was done
and the measured ratios). Rebuilt from the sources every time.
"""

import csv
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

OWN = Path("data/processed/own_photos")
OUT = Path("data/processed/own_augmented")
COPIES = {"jetson": 4, "iphone": 2}   # copies per photo, the first one unchanged
BLUR_SIGMA = 0.6                       # px, after the reduction
NOISE_SIGMA = 2.0                      # grey levels
SEED = 0


def read_boxes(path):
    return [list(map(float, line.split())) for line in open(path) if line.strip()]


def write_boxes(path, boxes):
    path.write_text("".join(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes))


def band_area_mean(image, boxes):
    """Mean B, G, R of the pixels in the box around all the bands (the resistor)."""
    size = image.shape[0]
    x1 = int(min(x - w / 2 for _, x, _, w, _ in boxes) * size)
    x2 = int(max(x + w / 2 for _, x, _, w, _ in boxes) * size)
    y1 = int(min(y - h / 2 for _, _, y, _, h in boxes) * size)
    y2 = int(max(y + h / 2 for _, _, y, _, h in boxes) * size)
    return image[y1:y2, x1:x2].reshape(-1, 3).astype(float).mean(axis=0)


def apply_gains(image, red, blue):
    out = image.astype(np.float32)
    out[..., 2] *= red
    out[..., 0] *= blue
    return np.clip(out, 0, 255).astype(np.uint8)


def crop_boxes():
    """Crop box (in the EXIF-turned original) of each 640 square, from the copy logs (last copy wins)."""
    boxes = {}
    for log in Path("data/raw/own_photos").glob("*/640/copies.csv"):
        for row in csv.DictReader(open(log)):
            processing = list(row.values())[4].split()  # "crop x1 y1 x2 y2 [+ sharpening]"
            boxes[Path(row["copy"]).stem] = (row["source"], tuple(int(v) for v in processing[1:5]))
    return boxes


def main():
    rng = random.Random(SEED)
    noise_rng = np.random.default_rng(SEED)
    with open(OWN / "metadata.csv", encoding="utf-8") as f:
        train = [row for row in csv.DictReader(f) if row["split"] == "train"]
    if OUT.exists():
        shutil.rmtree(OUT)  # rebuilt from the sources every time
    for folder in ("images", "labels"):
        (OUT / folder / "train").mkdir(parents=True)

    # Step 0: Jetson / iPhone colour ratio on the training pairs, per lighting
    ratios = {}
    for row in train:
        if row["camera"] != "iphone":
            continue
        pair = {}
        for camera in ("iphone", "jetson"):
            stem = row["id"].replace("_iphone", f"_{camera}")
            image = cv2.imread(str(OWN / "images" / "train" / f"{stem}.png"))
            b, g, r = band_area_mean(image, read_boxes(OWN / "labels" / "train" / f"{stem}.txt"))
            pair[camera] = (r / g, b / g)
        ratios.setdefault(row["lighting"], []).append(
            (pair["jetson"][0] / pair["iphone"][0], pair["jetson"][1] / pair["iphone"][1]))
    cast = {light: tuple(np.median(values, axis=0)) for light, values in ratios.items()}
    every = np.array([value for values in ratios.values() for value in values])
    # Gain range per channel (red, blue): 10th to 90th percentile of the pair ratios and their
    # inverses, so that both cameras are covered both ways without the few extreme pairs
    p10, p90 = np.percentile(every, 10, axis=0), np.percentile(every, 90, axis=0)
    low = np.minimum(1.0, np.minimum(p10, 1 / p90))
    high = np.maximum(1.0, np.maximum(p90, 1 / p10))

    report = [f"Jetson / iPhone ratio of R/G and B/G inside the band box, training pairs (median per lighting):"]
    report += [f"  {light}: R/G x{r:.3f}, B/G x{b:.3f} ({len(ratios[light])} pairs)" for light, (r, b) in cast.items()]
    report += [f"Gain range for the colour copies: red {low[0]:.3f} to {high[0]:.3f}, blue {low[1]:.3f} to {high[1]:.3f}", ""]

    # 1. Colour-gain copies
    count = 0
    for row in train:
        stem, camera = row["id"], row["camera"]
        image = cv2.imread(str(OWN / "images" / "train" / f"{stem}.png"))
        boxes = read_boxes(OWN / "labels" / "train" / f"{stem}.txt")
        for copy in range(COPIES[camera]):
            red, blue = (1.0, 1.0) if copy == 0 else (rng.uniform(low[0], high[0]), rng.uniform(low[1], high[1]))
            name = f"{stem}_g{copy}"
            cv2.imwrite(str(OUT / "images" / "train" / f"{name}.png"), apply_gains(image, red, blue))
            write_boxes(OUT / "labels" / "train" / f"{name}.txt", boxes)
            count += 1
    report.append(f"Colour-gain copies: {count} photos (Jetson x{COPIES['jetson']}, iPhone x{COPIES['iphone']})")

    # 2. Jetson-like iPhone photos: twice the field of view, reduced to 640
    crops, made = crop_boxes(), 0
    for row in train:
        if row["camera"] != "iphone":
            continue
        stem = row["id"]
        source, (x1, y1, x2, y2) = crops[stem]
        original = np.array(ImageOps.exif_transpose(Image.open(source)).convert("RGB"))[..., ::-1]  # BGR
        height, width = original.shape[:2]
        side = 2 * (x2 - x1)
        left = min(max((x1 + x2) // 2 - side // 2, 0), width - side)
        top = min(max((y1 + y2) // 2 - side // 2, 0), height - side)
        small = cv2.resize(original[top:top + side, left:left + side], (640, 640), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), BLUR_SIGMA)
        red, blue = cast[row["lighting"]]
        small = apply_gains(small, red, blue).astype(np.float32)
        small = np.clip(small + noise_rng.normal(0, NOISE_SIGMA, small.shape), 0, 255).astype(np.uint8)
        moved = []
        for c, x, y, w, h in read_boxes(OWN / "labels" / "train" / f"{stem}.txt"):
            # 640-square coordinates -> original pixels -> the 1280 square -> its 640 reduction
            moved.append((c, (x1 + x * 640 - left) / side, (y1 + y * 640 - top) / side, w * 640 / side, h * 640 / side))
        name = f"{stem}_jetsonlike"
        cv2.imwrite(str(OUT / "images" / "train" / f"{name}.png"), small)
        write_boxes(OUT / "labels" / "train" / f"{name}.txt", moved)
        made += 1
    report.append(f"Jetson-like iPhone photos: {made} (field of view x2, blur {BLUR_SIGMA} px, "
                  f"Jetson/iPhone colour ratio of the lighting, noise {NOISE_SIGMA})")
    total = len(list((OUT / "images" / "train").glob("*.png")))
    report.append(f"Total own training images: {total} (from {len(train)} photos)")
    (OUT / "own_augmented.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
