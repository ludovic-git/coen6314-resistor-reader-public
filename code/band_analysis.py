"""Per-band view of M1's chosen reader on validation: what it names, what it misses, and why.

1. Confusion matrix of the bands (lectures 9-10), with a "missed" column: a labelled band with
   no kept box overlapping it (IoU > 0.5) is missed. The colour F1 leaves these bands out.
2. Found bands against the contrast with the body: contrast = colour difference (CIE Lab,
   Delta E 1976) between the centre of the band and the body halfway to the nearest band.
3. Found bands against their size in the input: the network is run on the photo resized to
   640, 480 and 320 px (PyTorch on the PC, FP32; the Jetson numbers of the report are TensorRT
   FP16). Jaymarks labels are upright boxes, so the band thickness itself is not known; the
   size used is the distance to the nearest band centre (band pitch), in pixels of that input.
Boxes: threshold, then band repair (yolo_read.py --cues --repair), at each size.
Validation only; the test split is never read.

Run from the project root:
  .venv/bin/python code/band_analysis.py outputs/jetson_runs/m1_b8_seed0/weights/best.pt
Outputs (outputs/jaymarks/analysis/):
  band_confusion.pdf   confusion matrix with the missed column (640 px)
  band_found.pdf       share of bands found against the band pitch, at each input size
  band_analysis.txt    the numbers of both figures
"""

import argparse
from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision.ops import box_iou
from ultralytics import YOLO

from hsv_baseline import COLOURS, EVALUATION_SPLIT, IMAGE_SIZE, PROCESSED_DIR, load_bands
from yolo_read import MATCH_OVERLAP, candidate_boxes, repair_bands, select_bands, true_boxes

OUTPUT_DIR = Path("outputs/jaymarks/analysis")
SIZES = [640, 480, 320]
CONTRAST_BINS = [0, 10, 20, 30, 45, 200]
WIDTH_BINS = [0, 10, 14, 18, 24, 200]


def lab(rgb):
    """sRGB (0-255) to CIE Lab, the standard formulas."""
    rgb = np.asarray(rgb, dtype=float) / 255
    linear = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = linear @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz = xyz / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def patch(pixels, x, y, half):
    """Median colour of a small square."""
    top, left = max(0, int(y - half)), max(0, int(x - half))
    return np.median(pixels[top:int(y + half) + 1, left:int(x + half) + 1].reshape(-1, 3), axis=0)


def pitches(boxes):
    """Distance from each band centre to the nearest other band centre."""
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    distances = np.linalg.norm(centres[:, None].numpy() - centres[None].numpy(), axis=2)
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1)


def contrasts(image, boxes):
    """Delta E between each band's centre and the body halfway to its nearest band."""
    pixels = np.asarray(image)
    centres = ((boxes[:, :2] + boxes[:, 2:]) / 2).numpy()
    values = []
    for index, (x, y) in enumerate(centres):
        others = np.delete(centres, index, axis=0)
        neighbour = others[np.linalg.norm(others - (x, y), axis=1).argmin()]
        half = max(1.5, 0.15 * float(min(boxes[index, 2] - boxes[index, 0], boxes[index, 3] - boxes[index, 1])))
        band, body = patch(pixels, x, y, half), patch(pixels, *((np.array((x, y)) + neighbour) / 2), half)
        values.append(float(np.linalg.norm(lab(band) - lab(body))))
    return values


def chosen_boxes(network, image):
    all_boxes, all_scores = candidate_boxes(network, image)
    return repair_bands(*select_bands(all_boxes, all_scores), all_boxes, all_scores)


def share_by_bin(values, found, bins):
    rows = []
    for low, high in zip(bins[:-1], bins[1:]):
        inside = [hit for value, hit in zip(values, found) if low <= value < high]
        rows.append((f"{low}-{high}", len(inside), np.mean(inside) if inside else np.nan))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("weights", type=Path, help="best.pt of M1 (seed 0)")
    args = parser.parse_args()
    figure_style.apply()
    network = YOLO(str(args.weights)).model.float().eval()
    confusion = np.zeros((len(COLOURS), len(COLOURS) + 1), dtype=int)  # last column: missed
    bands_info = []  # (contrast, {size: (width, found)})
    for image_id, bands in load_bands(EVALUATION_SPLIT).items():
        image = Image.open(PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg").convert("RGB")
        truth = true_boxes(bands)
        band_contrasts = contrasts(image, truth)
        per_size = []
        for size in SIZES:
            scale = size / IMAGE_SIZE
            boxes, scores = chosen_boxes(network, image.resize((size, size), Image.Resampling.BILINEAR))
            found = np.zeros(len(bands), dtype=bool)
            if len(boxes):
                overlaps = box_iou(truth * scale, boxes)
                for number, (colour, _) in enumerate(bands):
                    best = int(overlaps[number].argmax())
                    found[number] = overlaps[number, best] > MATCH_OVERLAP
                    if size == IMAGE_SIZE and found[number]:
                        confusion[COLOURS.index(colour), int(scores[best].argmax())] += 1
            if size == IMAGE_SIZE:
                for number, (colour, _) in enumerate(bands):
                    if not found[number]:
                        confusion[COLOURS.index(colour), -1] += 1
            widths = (pitches(truth) * scale).tolist()
            per_size.append(list(zip(widths, found)))
        for number in range(len(bands)):
            bands_info.append((band_contrasts[number], bands[number][0],
                               {size: per_size[index][number] for index, size in enumerate(SIZES)}))

    # --- 1. Confusion matrix, rows normalised --------------------------------------------------
    shares = confusion / confusion.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(3.5, 3.1))
    axis.imshow(shares, cmap="Greys", vmin=0, vmax=1)
    for row in range(len(COLOURS)):
        for column in range(len(COLOURS) + 1):
            if confusion[row, column]:
                axis.text(column, row, confusion[row, column], ha="center", va="center", fontsize=5.5,
                          color="white" if shares[row, column] > 0.5 else "black")
    axis.set_xticks(range(len(COLOURS) + 1), COLOURS + ["missed"], rotation=90)
    axis.set_yticks(range(len(COLOURS)), COLOURS)
    axis.set_xlabel("named by M1")
    axis.set_ylabel("labelled")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "band_confusion.pdf")
    plt.close(figure)

    # --- 2-3. Share of bands found -----------------------------------------------------------
    by_contrast = share_by_bin([info[0] for info in bands_info],
                               [info[2][IMAGE_SIZE][1] for info in bands_info], CONTRAST_BINS)
    by_width = {size: share_by_bin([info[2][size][0] for info in bands_info],
                                   [info[2][size][1] for info in bands_info], WIDTH_BINS) for size in SIZES}
    figure, axis = plt.subplots(figsize=(figure_style.COLUMN, 1.9))
    for size, marker, grey in zip(SIZES, ["o", "s", "^"], ["#000000", "#555555", "#999999"]):
        axis.plot(range(len(WIDTH_BINS) - 1), [100 * share for _, _, share in by_width[size]],
                  marker=marker, label=f"M1, input {size} px", color=grey, linewidth=0.8, markersize=3)
    # Median pitch of the own photos (analyse_own_photos.py), placed inside its bin
    for name, pitch in (("Jetson", 9.8), ("phone", 19.8)):
        k = next(i for i, (low, high) in enumerate(zip(WIDTH_BINS[:-1], WIDTH_BINS[1:])) if low <= pitch < high)
        x = k - 0.5 + (pitch - WIDTH_BINS[k]) / (WIDTH_BINS[k + 1] - WIDTH_BINS[k])
        axis.axvline(x, color=figure_style.SOURCE_COLOURS[name], linestyle="--", linewidth=0.8)
        axis.text(x + (0.05 if name == "Jetson" else -0.05), 8, f"{figure_style.SOURCE_NAMES[name]} median\n{pitch} px", fontsize=5.5,
                  color=figure_style.SOURCE_COLOURS[name], ha="left" if name == "Jetson" else "right")
    axis.set_xticks(range(len(WIDTH_BINS) - 1), [label.replace("-200", "+") for label, _, _ in by_width[IMAGE_SIZE]])
    axis.set_ylim(0, 105)
    axis.set_xlabel("band pitch in the network input (px)")
    axis.set_ylabel("bands found (%)")
    axis.legend(loc="lower right", fontsize=5.5)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "band_found.pdf")
    plt.close(figure)

    lines = [f"{len(bands_info)} validation bands, chosen reader (threshold + band repair)", "",
             "1. Confusion at 640 px (rows: labelled; last column: missed)",
             f"{'':<8}" + "".join(f"{name[:5]:>6}" for name in COLOURS + ["miss"])]
    for row, name in enumerate(COLOURS):
        lines.append(f"{name:<8}" + "".join(f"{value:>6}" for value in confusion[row]))
    lines += ["", "2. Bands found by contrast with the body (Delta E), 640 px"]
    lines += [f"   {label:<8} {count:>4} bands  {100 * share:5.1f} %" for label, count, share in by_contrast]
    white = [info[0] for info in bands_info if info[1] == "white"]
    lines.append(f"   median contrast: all bands {np.median([info[0] for info in bands_info]):.1f}, "
                 f"white bands {np.median(white):.1f}")
    lines += ["", "3. Bands found by band pitch in the input (pixels)"]
    for size in SIZES:
        lines.append(f"   {size} px: " + "; ".join(f"{label}: {count} bands {100 * share:.0f} %"
                                                    for label, count, share in by_width[size]))
        lines.append(f"      all: {100 * np.mean([info[2][size][1] for info in bands_info]):.1f} % found, "
                     f"median pitch {np.median([info[2][size][0] for info in bands_info]):.1f} px")
    text = "\n".join(lines)
    (OUTPUT_DIR / "band_analysis.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
