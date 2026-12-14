"""How well does each model separate the 12 band colours? Same bands, four feature spaces.

Spaces compared, one vector per labelled band (training and validation):
  - HSV: the 3 HSV-cone features of the HSV baseline (median colour of the band, hsv_baseline.py);
  - Lab, band + body: the 6 features of M0b (Lab of the band and of the body beside it, hsv_relative.py);
  - M1 at the start: YOLO26n with the COCO weights M1 started from (never saw a resistor);
  - M1: YOLO26n fine-tuned on Jaymarks (seed 0);
  - YOLO26s: the larger model fine-tuned on Jaymarks.
For a YOLO network, the vector is its feature map at layer 16 (the finest scale given to the
detection head, stride 8, the one that sees small objects), averaged inside the band's box
with torchvision's roi_align. The whole photo goes through the network, as when it reads.

Each feature is standardised with the training bands (mean 0, spread 1). Then, on the
validation bands (other resistors than training):
  - nearest-neighbour accuracy: each validation band takes the colour of the closest training
    band; the number that compares the spaces;
  - silhouette per colour (lecture 8, pp. 53-57; same function as analyse_colours.py);
  - picture: the two directions that best separate the colours (Fisher's linear discriminant),
    found on the TRAINING bands only, with the validation bands drawn in them. PCA is not used
    for the picture: its main directions in the YOLO features are not about colour (checked).
Silhouettes in spaces of different sizes (3 against 64 to 128 features) are not strictly on
the same scale; they show a trend, not a ranking to the second decimal.
Nothing is tuned here; the test split is never read.

Run from the project root (the COCO weights are downloaded by Ultralytics on first use):
  .venv/bin/python code/feature_spaces.py
Outputs (outputs/jaymarks/analysis/):
  feature_spaces.pdf   the four spaces seen along their two discriminant directions
  feature_spaces.txt   nearest-neighbour accuracy and silhouette per colour and space
  feature_precisions.pdf / .txt   the same for M1 inside the Jetson engines (FP32, FP16, INT8),
                       if the features of jetson_features.py were copied from the Jetson
"""

from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from torchvision.ops import roi_align
from ultralytics import YOLO

from analyse_colours import DRAW, silhouettes
from hsv_baseline import COLOURS, EVALUATION_SPLIT, PROCESSED_DIR, colour_features, load_bands
from yolo_read import true_boxes

OUTPUT_DIR = Path("outputs/jaymarks/analysis")
NETWORKS = {"M1 at the start (COCO weights)": "weights/yolo26n.pt",
            "M1 (YOLO26n fine-tuned)": "outputs/jetson_runs/m1_b8_seed0/weights/best.pt",
            "YOLO26s fine-tuned": "outputs/jetson_runs/m1s_b4_seed0/weights/best.pt"}
ENGINE_DIR = Path("outputs/jaymarks/yolo/m1_b8_seed0/tensorrt_features")
LAYER = 16   # input of the detection head at stride 8
STRIDE = 8


def network_features(weights, split, bands_of):
    """One vector per band: the layer-16 feature map averaged inside the band's box."""
    network = YOLO(weights).model.float().eval()
    stored = {}
    network.model[LAYER].register_forward_hook(lambda module, inputs, output: stored.update(map=output))
    vectors = []
    for image_id, bands in bands_of.items():
        image = Image.open(PROCESSED_DIR / "images" / split / f"{image_id}.jpg").convert("RGB")
        pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1)[None]
        with torch.no_grad():
            network(pixels)
            boxes = torch.cat([torch.zeros(len(bands), 1), true_boxes(bands)], dim=1)  # batch index 0
            pooled = roi_align(stored["map"], boxes, output_size=1, spatial_scale=1 / STRIDE, aligned=True)
        vectors.append(pooled.flatten(1).numpy())
    return np.concatenate(vectors)


def m0b_features(split, bands_of):
    """M0b's measure of each band: Lab of the band and Lab of the body next to it (hsv_relative.py)."""
    from hsv_relative import outline_features
    vectors = []
    for image_id, bands in bands_of.items():
        image = Image.open(PROCESSED_DIR / "images" / split / f"{image_id}.jpg").convert("RGB")
        vectors += outline_features(image, [points for _, points in bands])["lab+body"]
    return np.array(vectors)


def discriminant_directions(features, colours):
    """Fisher's linear discriminant: the 2 directions where the colour means are far apart
    compared with the spread inside each colour (a small ridge keeps the inverse stable)."""
    centre = features.mean(axis=0)
    within = np.zeros((features.shape[1], features.shape[1]))
    between = np.zeros_like(within)
    for colour in COLOURS:
        group = features[colours == colour]
        within += (group - group.mean(axis=0)).T @ (group - group.mean(axis=0))
        offset = (group.mean(axis=0) - centre)[:, None]
        between += len(group) * offset @ offset.T
    within += 1e-3 * np.trace(within) / len(within) * np.eye(len(within))
    _, vectors = eigh(between, within)  # eigenvalues in increasing order
    return vectors[:, ::-1][:, :2]


def compare(spaces, train_colours, colours, figure_path):
    """Nearest-neighbour accuracy, silhouette and discriminant picture of each space; text lines."""
    figure, axes = plt.subplots(1, len(spaces), figsize=(figure_style.FULL, 1.95))
    accuracy, silhouette = {}, {}
    for axis, (name, (train, val)) in zip(axes, spaces.items()):
        spread = train.std(axis=0)
        spread = np.where(spread > 0, spread, 1)
        train_standard = (train - train.mean(axis=0)) / spread
        val_standard = (val - train.mean(axis=0)) / spread
        nearest = cdist(val_standard, train_standard).argmin(axis=1)
        accuracy[name] = train_colours[nearest] == colours
        silhouette[name] = silhouettes(val_standard, colours)
        projected = val_standard @ discriminant_directions(train_standard, train_colours)
        for colour in COLOURS:
            chosen = colours == colour
            axis.scatter(projected[chosen, 0], projected[chosen, 1], s=3, color=DRAW[colour], label=colour,
                         edgecolors="#555555" if colour in ("white", "silver") else "none", linewidths=0.2)
        axis.set_title(f"({'abcdefgh'[list(spaces).index(name)]}) {name}\nnearest neighbour right: "
                       f"{100 * accuracy[name].mean():.0f} %", fontsize=6.5)
        low, high = np.percentile(projected, [1, 99], axis=0)  # a few far points would squeeze the rest
        margin = (high - low) * 0.08
        axis.set_xlim(low[0] - margin[0], high[0] + margin[0])
        axis.set_ylim(low[1] - margin[1], high[1] + margin[1])
        axis.set_xticks([])
        axis.set_yticks([])
    figure.legend(handles=figure_style.swatch_handles(COLOURS), ncol=12, loc="upper center",
                  bbox_to_anchor=(0.5, 0.06), handletextpad=0.1, columnspacing=0.9)
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.1, top=0.8, wspace=0.08)
    figure.savefig(figure_path)
    plt.close(figure)

    lines = [f"{len(train_colours)} training bands (reference), {len(colours)} validation bands (scored)", ""]
    short = [name.split(" (")[0] for name in spaces]
    for title, table in (("Nearest-neighbour accuracy per colour (% of its validation bands)", accuracy),
                         ("Silhouette per colour (1 = well apart, < 0 = closer to another colour)", silhouette)):
        lines += [title, f"{'colour':<8}{'bands':>6}" + "".join(f"{name:>20}" for name in short)]
        scale = 100 if table is accuracy else 1
        for colour in COLOURS + ["all"]:
            chosen = colours == colour if colour != "all" else np.ones(len(colours), bool)
            lines.append(f"{colour:<8}{chosen.sum():>6}" + "".join(f"{scale * values[chosen].mean():>20.2f}"
                                                                   for values in table.values()))
        lines.append("")
    return lines


def main():
    figure_style.apply()
    train_bands, val_bands = load_bands("train"), load_bands(EVALUATION_SPLIT)
    train_hsv, train_rows = colour_features("train", train_bands)  # same band order as load_bands
    val_hsv, val_rows = colour_features(EVALUATION_SPLIT, val_bands)
    train_colours = np.array([colour for _, colour in train_rows])
    colours = np.array([colour for _, colour in val_rows])
    spaces = {"HSV (M0's features)": (train_hsv, val_hsv),
              "Lab, band + body (M0b)": (m0b_features("train", train_bands), m0b_features(EVALUATION_SPLIT, val_bands))}
    for name, weights in NETWORKS.items():
        spaces[name] = (network_features(weights, "train", train_bands),
                        network_features(weights, EVALUATION_SPLIT, val_bands))
    text = "\n".join(compare(spaces, train_colours, colours, OUTPUT_DIR / "feature_spaces.pdf"))
    (OUTPUT_DIR / "feature_spaces.txt").write_text(text, encoding="utf-8")
    print(text)

    # M1 inside the Jetson engines (jetson_features.py), same bands in the same order
    engine_files = [(f"{size} px {precision.upper()}", ENGINE_DIR / f"features_{size}_{precision}.npz")
                    for size, precision in ((640, "fp32"), (640, "fp16"), (640, "int8"), (480, "int8"))]
    if all(path.exists() for _, path in engine_files):
        spaces = {}
        for name, path in engine_files:
            saved = np.load(path)
            if not (np.array(COLOURS)[saved["train_colours"]] == train_colours).all():
                raise SystemExit(f"{path}: bands not in the same order")
            spaces[f"M1, {name}"] = (saved["train_features"], saved["val_features"])
        text = "\n".join(compare(spaces, train_colours, colours, OUTPUT_DIR / "feature_precisions.pdf"))
        (OUTPUT_DIR / "feature_precisions.txt").write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
