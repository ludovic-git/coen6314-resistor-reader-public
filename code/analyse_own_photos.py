"""The own train/val photos next to Jaymarks, before M2 is trained on them (same analyses as for Jaymarks).

Bands of the own photos: the reviewed labels in data/processed/own_photos_prelabels/labels/
(train and val only; the test photos are never read). They are compared, by camera and lighting,
with the Jaymarks TRAINING bands, the ones M1 learned from:
1. Counts: bands and resistors per colour (as table_colours of the data report).
2. Band size: distance to the nearest band centre (band pitch), in pixels of the 640 input,
   as in band_analysis.py. Small bands are the ones M1 misses.
3. Colour PCA (as analyse_colours.py): the HSV-cone colour of each band (hsv_baseline.py), in the
   two principal directions of the Jaymarks training bands, which stay in grey behind.
4. Feature spaces (as feature_spaces.py): HSV and M1's layer-16 features. The reference is the
   Jaymarks training bands; each own band takes the colour of its nearest Jaymarks band. The
   picture uses the 2 discriminant directions found on the Jaymarks training bands only.
   This tells how far the own photos are from what M1 saw, camera by camera.
Nothing is tuned here.

Run from the project root, after review_labels.py:
  .venv/bin/python code/analyse_own_photos.py
Outputs (outputs/personal/analysis/):
  own_colour_counts.pdf   own bands per colour (train and val), resistors carrying it
  own_band_pitch.pdf      band pitch: Jaymarks train, iPhone, Jetson
  own_colour_pca.pdf      HSV colours of the own bands over the Jaymarks training bands
  own_feature_spaces.pdf  HSV and M1 features, one column per camera and lighting
  own_analysis.txt        the numbers of the four figures
"""

import csv
from collections import Counter
from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.spatial.distance import cdist
from torchvision.ops import roi_align
from ultralytics import YOLO

from analyse_colours import DRAW, silhouettes
from feature_spaces import LAYER, STRIDE, discriminant_directions, network_features
from hsv_baseline import COLOURS, band_colour, colour_features, hsv_cone, load_bands
from review_labels import read_labels
from yolo_read import true_boxes

OWN = Path("data/processed/own_photos_prelabels")
PHOTOS = Path("data/raw/own_photos")
OUTPUT_DIR = Path("outputs/personal/analysis")
M1 = "outputs/jetson_runs/m1_b8_seed0/weights/best.pt"
DOMAINS = ["iphone 5000K", "iphone 2700K", "jetson 5000K", "jetson 2700K"]


def own_bands():
    """{photo stem: (split, domain, image path, [(colour, points), ...])}, points as in load_bands."""
    photos = {}
    with open(OWN / "prelabels.csv", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            stem = row["photo"]
            reference, piece, lighting, camera = stem.split("_")
            bands = [(COLOURS[colour], [(x1 / 640, y1 / 640), (x2 / 640, y1 / 640), (x2 / 640, y2 / 640), (x1 / 640, y2 / 640)])
                     for x1, y1, x2, y2, colour in read_labels(OWN / "labels" / row["split"] / f"{stem}.txt")]
            photos[stem] = (row["split"], f"{camera} {lighting}", next(PHOTOS.glob(f"*/640/{stem}.png")), bands)
    return photos


def pitches(bands):
    """Distance from each band centre to the nearest other band centre, in pixels of the 640 input."""
    centres = true_boxes(bands).numpy()
    centres = np.stack([(centres[:, 0] + centres[:, 2]) / 2, (centres[:, 1] + centres[:, 3]) / 2], axis=1)
    distances = cdist(centres, centres) + np.diag(np.full(len(centres), np.inf))
    return distances.min(axis=1)


def own_features(network, image_path, bands, stored):
    """M1's layer-16 feature map averaged inside each band's box (as network_features)."""
    image = Image.open(image_path).convert("RGB")
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1)[None]
    with torch.no_grad():
        network(pixels)
        boxes = torch.cat([torch.zeros(len(bands), 1), true_boxes(bands)], dim=1)
        pooled = roi_align(stored["map"], boxes, output_size=1, spatial_scale=1 / STRIDE, aligned=True)
    return pooled.flatten(1).numpy()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure_style.apply()
    photos = own_bands()
    rows = [(stem, split, domain, colour) for stem, (split, domain, _, bands) in photos.items() for colour, _ in bands]
    colours = np.array([colour for *_, colour in rows])
    domains = np.array([domain for _, _, domain, _ in rows])
    splits = np.array([split for _, split, _, _ in rows])
    references = np.array([stem.split("_")[0] for stem, *_ in rows])
    lines = [f"Own photos: {len(photos)} ({Counter(split for split, *_ in photos.values())}), {len(rows)} bands; "
             "the test photos are not read.", ""]

    # --- 1. Counts ---------------------------------------------------------------------------
    jaymarks_train = load_bands("train")
    jaymarks_colours = np.array([colour for bands in jaymarks_train.values() for colour, _ in bands])
    lines += ["Bands per colour (one photo = one camera and one lighting; resistors = references carrying it)",
              f"{'colour':<8}{'Jaymarks train':>15}{'own train':>10}{'own val':>9}{'own refs':>9}"]
    for colour in COLOURS:
        chosen = colours == colour
        lines.append(f"{colour:<8}{(jaymarks_colours == colour).sum():>15}{(chosen & (splits == 'train')).sum():>10}"
                     f"{(chosen & (splits == 'val')).sum():>9}{len(set(references[chosen])):>9}")
    lines.append("")
    figure, axis = plt.subplots(figsize=(3.5, 2.0))
    train_counts = [(colours[splits == "train"] == c).sum() for c in COLOURS]
    val_counts = [(colours[splits == "val"] == c).sum() for c in COLOURS]
    axis.bar(COLOURS, train_counts, color=[DRAW[c] for c in COLOURS], edgecolor="#555555", linewidth=0.3, label="train")
    axis.bar(COLOURS, val_counts, bottom=train_counts, color="white", edgecolor=[DRAW[c] for c in COLOURS],
             hatch="////", linewidth=0.6, label="val")
    for k, colour in enumerate(COLOURS):
        axis.text(k, train_counts[k] + val_counts[k] + 2, len(set(references[colours == colour])), ha="center", fontsize=6)
    axis.set_ylabel("bands (number above: resistors)")
    axis.tick_params(axis="x", rotation=90)
    axis.legend(frameon=False, fontsize=6)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "own_colour_counts.pdf")
    plt.close(figure)

    # --- 2. Band size --------------------------------------------------------------------------
    jaymarks_pitch = np.concatenate([pitches(bands) for bands in jaymarks_train.values() if len(bands) > 1])
    own_pitch = {domain: np.concatenate([pitches(bands) for _, d, _, bands in photos.values() if d == domain])
                 for domain in DOMAINS}
    groups = {"Jaymarks train": jaymarks_pitch,
              "iPhone": np.concatenate([own_pitch[d] for d in DOMAINS if d.startswith("iphone")]),
              "Jetson": np.concatenate([own_pitch[d] for d in DOMAINS if d.startswith("jetson")])}
    figure, axis = plt.subplots(figsize=(3.5, 1.8))
    edges = np.linspace(0, 80, 41)
    for (name, values), colour in zip(groups.items(), ("#888888", "#1f4fc4", "#d81e1e")):
        axis.hist(np.clip(values, 0, 80), bins=edges, density=True, histtype="step", color=colour, linewidth=1,
                  label=f"{name} (median {np.median(values):.0f} px)")
    axis.set_xlabel("band pitch in the 640 input (px; 80 = 80 or more)")
    axis.set_ylabel("share of bands")
    axis.set_yticks([])
    axis.legend(frameon=False, fontsize=6)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "own_band_pitch.pdf")
    plt.close(figure)
    lines += ["Band pitch (px in the 640 input): median, 10th percentile"]
    for name, values in list(groups.items()) + list(own_pitch.items()):
        lines.append(f"  {name:<15} {np.median(values):5.1f}  {np.percentile(values, 10):5.1f}  ({len(values)} bands)")
    lines.append("")

    # --- 3. Colour PCA -------------------------------------------------------------------------
    jaymarks_hsv, jaymarks_rows = colour_features("train", jaymarks_train)
    jaymarks_colours = np.array([colour for _, colour in jaymarks_rows])
    own_hsv = np.array([band_colour(hsv_cone(Image.open(path).convert("RGB")), points)
                        for _, _, path, bands in photos.values() for _, points in bands])
    centre = jaymarks_hsv.mean(axis=0)
    _, _, directions = np.linalg.svd(jaymarks_hsv - centre, full_matrices=False)
    jaymarks_scores = (jaymarks_hsv - centre) @ directions[:2].T
    own_scores = (own_hsv - centre) @ directions[:2].T
    figure, axes = plt.subplots(1, 4, figsize=(7.16, 2.0), sharex=True, sharey=True)
    for axis, domain in zip(axes, DOMAINS):
        axis.scatter(jaymarks_scores[:, 0], jaymarks_scores[:, 1], s=1, color="#dddddd")
        for colour in COLOURS:
            chosen = (domains == domain) & (colours == colour)
            axis.scatter(own_scores[chosen, 0], own_scores[chosen, 1], s=5, color=DRAW[colour], label=colour,
                         edgecolors="#555555" if colour in ("white", "silver") else "none", linewidths=0.2)
        axis.set_title(domain.replace("iphone", "iPhone").replace("jetson", "IMX219"), fontsize=7)
        axis.set_xticks([])
        axis.set_yticks([])
    axes[0].set_ylabel("PC2 of Jaymarks train")
    axes[0].legend(ncol=12, fontsize=5.5, markerscale=2, frameon=False, loc="lower left",
                   bbox_to_anchor=(0, 1.12), handletextpad=0.1, columnspacing=0.6)
    figure.subplots_adjust(left=0.03, right=0.99, bottom=0.03, top=0.78, wspace=0.05)
    figure.savefig(OUTPUT_DIR / "own_colour_pca.pdf")
    plt.close(figure)

    # --- 4. Feature spaces ---------------------------------------------------------------------
    network = YOLO(M1).model.float().eval()
    stored = {}
    network.model[LAYER].register_forward_hook(lambda module, inputs, output: stored.update(map=output))
    own_m1 = np.concatenate([own_features(network, path, bands, stored) for _, _, path, bands in photos.values()])
    spaces = {"HSV (M0's features)": (jaymarks_hsv, own_hsv),
              "M1 (YOLO26n fine-tuned)": (network_features(M1, "train", jaymarks_train), own_m1)}
    figure, axes = plt.subplots(2, 4, figsize=(7.16, 3.8))
    accuracy, silhouette = {}, {}
    for row, (name, (reference, own)) in enumerate(spaces.items()):
        spread = reference.std(axis=0)
        spread = np.where(spread > 0, spread, 1)
        reference_standard = (reference - reference.mean(axis=0)) / spread
        own_standard = (own - reference.mean(axis=0)) / spread
        accuracy[name] = jaymarks_colours[cdist(own_standard, reference_standard).argmin(axis=1)] == colours
        projected = own_standard @ discriminant_directions(reference_standard, jaymarks_colours)
        background = reference_standard @ discriminant_directions(reference_standard, jaymarks_colours)
        low, high = np.percentile(background, [1, 99], axis=0)
        margin = (high - low) * 0.15
        silhouette[name] = np.zeros(len(own))
        for column, domain in enumerate(DOMAINS):
            axis = axes[row, column]
            in_domain = domains == domain
            silhouette[name][in_domain] = silhouettes(own_standard[in_domain], colours[in_domain])
            axis.scatter(background[:, 0], background[:, 1], s=1, color="#dddddd")
            for colour in COLOURS:
                chosen = in_domain & (colours == colour)
                axis.scatter(projected[chosen, 0], projected[chosen, 1], s=4, color=DRAW[colour], label=colour,
                             edgecolors="#555555" if colour in ("white", "silver") else "none", linewidths=0.2)
            axis.set_title(f"{name.split(' (')[0]}, {domain}\nnearest Jaymarks band: "
                           f"{100 * accuracy[name][in_domain].mean():.0f} % right", fontsize=6.5)
            axis.set_xlim(low[0] - margin[0], high[0] + margin[0])
            axis.set_ylim(low[1] - margin[1], high[1] + margin[1])
            axis.set_xticks([])
            axis.set_yticks([])
    axes[0, 0].legend(ncol=12, fontsize=5.5, markerscale=2, frameon=False, loc="lower left",
                      bbox_to_anchor=(0, 1.22), handletextpad=0.1, columnspacing=0.6)
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.82, wspace=0.05, hspace=0.32)
    figure.savefig(OUTPUT_DIR / "own_feature_spaces.pdf")
    plt.close(figure)

    short = [name.split(" (")[0] for name in spaces]
    for title, table, scale in (("Nearest Jaymarks training band has the right colour (% of the own bands)", accuracy, 100),
                                ("Silhouette per colour, inside each camera and lighting (1 = well apart)", silhouette, 1)):
        lines += [title, f"{'colour':<8}{'bands':>6}" + "".join(f"{s + ', ' + d:>20}" for s in short for d in DOMAINS)]
        for colour in COLOURS + ["all"]:
            chosen = colours == colour if colour != "all" else np.ones(len(colours), bool)
            cells = []
            for values in table.values():
                for domain in DOMAINS:
                    picked = chosen & (domains == domain)
                    cells.append(f"{scale * values[picked].mean():>20.2f}" if picked.any() else f"{'-':>20}")
            lines.append(f"{colour:<8}{chosen.sum():>6}" + "".join(cells))
        lines.append("")
    text = "\n".join(lines)
    (OUTPUT_DIR / "own_analysis.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
