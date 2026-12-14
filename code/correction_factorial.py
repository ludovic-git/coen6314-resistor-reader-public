"""Colour correction x enlargement, without retraining: where do the own-photo readings fail? (E0-E3)

Question: on the own val photos (R016, R038; 12 iPhone, 12 Jetson), M2 reads 9 / 5 / 9 iPhone
photos but 0-2 Jetson photos. Is it the colour of the Jetson camera, the small size of its
bands (about 15 px against 48 x 62 for the median Jaymarks band), or both? Each trained network is
run, unchanged, on four versions of every photo (a 2 x 2 design):
  E0  the photo as it is;
  E1  colour corrected (Jetson photos only: the iPhone is the reference, so E1 = E0 on the iPhone);
  E2  enlarged: a first pass finds the bands; a square around them is cut and resized to 640 so
      that the bands get the median size of the Jaymarks training bands (factor 1 to MAX_ZOOM);
      a second pass reads it;
  E3  colour corrected, then enlarged.
Two extra versions isolate each step:
  E1g colour corrected with a gain on red and blue only (a white balance), instead of a matrix;
  E2o enlarged around the TRUE bands (oracle centre and size): the best case of E2.

Oracle readings (diagnostics only: they use the labels, which a real reading never has). They
locate the step where the reading is lost, on the photos as they are (E0):
  O1  the network's boxes, but each box that matches a true band (one to one, IoU > 0.5) gets the
      true colour: what is left is the band finding (missed, extra or merged bands);
  O2  the true band boxes, each with the colour scores of the most confident candidate box of the
      network that overlaps it by more than 0.5 (uniform scores if none): the colour naming alone;
  O3  the true boxes and the true colours: the decoder and the direction cues alone;
  O4  the true boxes, colours from M0b (12 Gaussians on band Lab + body Lab, fitted on the
      Jaymarks training bands, as in hsv_relative.py): how much a hand-made colour measure
      gets from the same pixels;
  O5  as O4, but the Gaussians are fitted on the own TRAINING bands of the same camera (66
      photos, 11 references; green and grey are absent there and get no model): whether the
      colour information is in the pixels of that camera at all.

Colour correction (E1): an affine map RGB_iphone = A . RGB_jetson + b (3 x 4), fitted by least
squares on the TRAINING photo pairs only (same resistor, piece, lighting, both cameras): for each
pair and each band colour, the mean RGB of the central half of the bands of that colour on each
camera. The val photos are never used to fit it.

Measures, per camera (the levels of the reading, as asked in the review of 2026-12-12):
  bands: true bands found (IoU > 0.5 with a kept box, whatever its colour), and kept boxes;
  colour: right colour among the bands found;
  count: photos with the right number of bands;
  value: exact value (main reading: direction cues and band repair);
  and the first failing step of each photo: band count, then colours, then order, else exact.
The val set has 2 references only: the counts are a check, not a precise measure, and no
interval is given.

Run from the project root (PC, CPU, about a minute):
  .venv/bin/python code/correction_factorial.py
Outputs: outputs/personal/analysis/correction_factorial.txt (tables) and .csv (one row per model,
version and photo).
"""

import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

import torch
from torchvision.ops import box_iou

from hsv_baseline import (COLOURS, COVARIANCE_FLOOR, OWN_DIR, PROCESSED_DIR, along_axis, colour_costs,
                          fit_reading_cues, image_path, load_bands)
from hsv_relative import outline_features
from yolo_read import (IMAGE_SIZE, MATCH_OVERLAP, candidate_boxes, read_image, repair_bands, select_bands,
                       true_boxes)

MODELS = {  # name: weights (M1 never saw an own photo; M2 = Jaymarks + own train photos)
    "M1 seed 0": "outputs/jetson_runs/m1_b8_seed0/weights/best.pt",
    "M2 seed 0": "outputs/jetson_runs/m2_seed0/weights/best.pt",
    "M2 seed 1": "outputs/jetson_runs/m2_seed1/weights/best.pt",
    "M2 seed 2": "outputs/jetson_runs/m2_seed2/weights/best.pt",
}
VERSIONS = ["E0", "E1", "E1g", "E2", "E2o", "E3"]
ORACLES = ["O1", "O2"]          # per network
FIXED_ORACLES = ["O3", "O4", "O5"]  # no network
M0B_MEASURE = "lab+body"
NO_MODEL_COST = 1e6             # cost of a colour without a Gaussian (absent from the training bands)
MAX_ZOOM = 4.0
OUTPUT = Path("outputs/personal/analysis/correction_factorial")


def outline_box(points):
    xs, ys = [x for x, _ in points], [y for _, y in points]
    return min(xs), min(ys), max(xs), max(ys)


def band_rgb(image, points):
    """Mean RGB of the central half of a band (its edges hold body pixels)."""
    x1, y1, x2, y2 = (value * IMAGE_SIZE for value in outline_box(points))
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 4, (y2 - y1) / 4
    patch = image[int(cy - h):int(cy + h) + 1, int(cx - w):int(cx + w) + 1]
    return patch.reshape(-1, 3).astype(float).mean(axis=0)


def fit_colour_maps():
    """Affine map and plain gains Jetson -> iPhone, from the bands of the TRAINING pairs."""
    bands = load_bands("train", OWN_DIR)
    jetson, iphone = [], []
    for image_id in bands:
        if not image_id.endswith("_iphone"):
            continue
        pair = {}
        for camera in ("iphone", "jetson"):
            stem = image_id.replace("_iphone", f"_{camera}")
            image = np.asarray(Image.open(image_path("train", stem, OWN_DIR)).convert("RGB"))
            by_colour = defaultdict(list)
            for colour, points in bands[stem]:
                by_colour[colour].append(band_rgb(image, points))
            pair[camera] = {colour: np.mean(values, axis=0) for colour, values in by_colour.items()}
        for colour in pair["iphone"].keys() & pair["jetson"].keys():
            jetson.append(pair["jetson"][colour])
            iphone.append(pair["iphone"][colour])
    jetson, iphone = np.array(jetson), np.array(iphone)
    design = np.hstack([jetson, np.ones((len(jetson), 1))])
    affine = np.linalg.lstsq(design, iphone, rcond=None)[0]       # 4 x 3
    gains = np.median(iphone / np.maximum(jetson, 1), axis=0)
    gains = gains / gains[1]                                       # green fixed: a white balance
    before = np.abs(iphone - jetson).mean()
    after = np.abs(design @ affine - iphone).mean()
    after_gains = np.abs(jetson * gains - iphone).mean()
    note = (f"Colour maps fitted on {len(jetson)} band colours of the training pairs (Jetson -> iPhone): "
            f"mean |RGB difference| {before:.1f} as is, {after_gains:.1f} with the gains "
            f"(R x{gains[0]:.3f}, B x{gains[2]:.3f}), {after:.1f} with the affine map")
    return affine, gains, note


def apply_affine(image, affine):
    flat = image.reshape(-1, 3).astype(np.float32)
    out = np.hstack([flat, np.ones((len(flat), 1), np.float32)]) @ affine.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8).reshape(image.shape)


def apply_gains(image, gains):
    return np.clip(image.astype(np.float32) * gains.astype(np.float32), 0, 255).astype(np.uint8)


def band_size(boxes):
    """Median of sqrt(width x height) of boxes in pixels (x1, y1, x2, y2)."""
    return float(np.median(np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))))


def jaymarks_band_size():
    boxes = np.array([outline_box(points) for bands in load_bands("train", PROCESSED_DIR).values()
                      for _, points in bands]) * IMAGE_SIZE
    return band_size(boxes)


def find_bands(network, image):
    all_boxes, all_scores = candidate_boxes(network, image)
    boxes, scores = select_bands(all_boxes, all_scores)
    return repair_bands(boxes, scores, all_boxes, all_scores)


def enlarge(image, bands, centre, size, target):
    """Cut a square around centre so that bands of this size reach the target size; resize to 640.

    Returns the enlarged image, the true bands moved into it, and the zoom factor.
    """
    zoom = min(max(target / size, 1.0), MAX_ZOOM)
    side = IMAGE_SIZE / zoom
    left = min(max(centre[0] - side / 2, 0), IMAGE_SIZE - side)
    top = min(max(centre[1] - side / 2, 0), IMAGE_SIZE - side)
    window = image[int(round(top)):int(round(top + side)), int(round(left)):int(round(left + side))]
    big = cv2.resize(window, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
    moved = [(colour, [((x * IMAGE_SIZE - left) / side, (y * IMAGE_SIZE - top) / side) for x, y in points])
             for colour, points in bands]
    return big, moved, zoom


def one_hot(colours):
    scores = torch.zeros(len(colours), len(COLOURS))
    for row, colour in enumerate(colours):
        scores[row, COLOURS.index(colour)] = 1.0
    return scores


def true_colours_on_boxes(boxes, scores, bands):
    """O1: boxes matched one to one to true bands (IoU > 0.5, best pairs first) take the true colour."""
    scores = scores.clone()
    if len(boxes):
        overlaps = box_iou(true_boxes(bands), boxes)
        while overlaps.max() > MATCH_OVERLAP:
            band, box = divmod(int(overlaps.argmax()), overlaps.shape[1])
            scores[box] = one_hot([bands[band][0]])[0]
            overlaps[band, :] = 0
            overlaps[:, box] = 0
    return scores


def network_colours_on_true_boxes(network, image, bands):
    """O2: the true boxes, each with the scores of the most confident candidate box that overlaps it.

    Among the candidates that overlap a true band by more than MATCH_OVERLAP, the one with the highest
    best-colour score gives its 12 scores: the box that non-maximum suppression would keep there. (The
    candidate that overlaps most is often a weak duplicate with other scores.) A band without such a
    candidate gets uniform scores.
    """
    all_boxes, all_scores = candidate_boxes(network, image)
    boxes = true_boxes(bands)
    scores = torch.full((len(bands), len(COLOURS)), 1.0 / len(COLOURS))
    if len(all_boxes):
        overlapping = box_iou(boxes, all_boxes) > MATCH_OVERLAP
        confidence = all_scores.max(dim=1).values
        for band in range(len(bands)):
            if overlapping[band].any():
                chosen = torch.where(overlapping[band], confidence, torch.tensor(-1.0)).argmax()
                scores[band] = all_scores[chosen]
    return boxes, scores


def m0b_scores(models, image, bands):
    """O4/O5: M0b colour costs on the true outlines, turned into scores (cost = -2 log score)."""
    outlines = [points for _, points in bands]
    order, _ = along_axis(outlines)
    features = np.array(outline_features(Image.fromarray(image), [outlines[i] for i in order])[M0B_MEASURE])
    costs = np.empty((len(bands), len(COLOURS)))
    costs[order] = np.column_stack([colour_costs([model], features)[:, 0] if model is not None
                                    else np.full(len(features), NO_MODEL_COST) for model in models])
    return torch.from_numpy(np.exp(-(costs - costs.min(axis=1, keepdims=True)) / 2)).float()


def fit_m0b(data_dir, camera=None):
    """12 Gaussians on the training bands (true outlines); None for a colour with under 3 bands."""
    features, colours = [], []
    for image_id, bands in load_bands("train", data_dir).items():
        if camera and not image_id.endswith(camera):
            continue
        outlines = [points for _, points in bands]
        order, _ = along_axis(outlines)
        image = Image.open(image_path("train", image_id, data_dir)).convert("RGB")
        features += outline_features(image, [outlines[i] for i in order])[M0B_MEASURE]
        colours += [bands[i][0] for i in order]
    features, colours = np.array(features), np.array(colours)
    models = []
    for name in COLOURS:  # as fit_colour_models, colour by colour
        examples = features[colours == name]
        if len(examples) < 3:
            models.append(None)
            continue
        covariance = np.cov(examples.T) + COVARIANCE_FLOOR * np.eye(examples.shape[1])
        models.append((examples.mean(axis=0), np.linalg.inv(covariance), np.log(np.linalg.det(covariance))))
    return models


def first_failure(result):
    if result["exact_value"]:
        return "exact"
    if not result["band_count_right"]:
        return "band count"
    if sorted(result["read_colours"].split()) == sorted(result["true_colours"].split()):
        return "order"
    return "colours"


def main():
    affine, gains, note = fit_colour_maps()
    target = jaymarks_band_size()
    cues = fit_reading_cues("both")
    with open(OWN_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}
    val_bands = load_bands("val", OWN_DIR)
    jaymarks_m0b = fit_m0b(PROCESSED_DIR)
    m0b = {"O4": {"iphone": jaymarks_m0b, "jetson": jaymarks_m0b}}
    m0b["O5"] = {camera: fit_m0b(OWN_DIR, camera) for camera in ("iphone", "jetson")}
    rows = []

    def record(model_name, version, image_id, camera, bands, zoom, boxes, scores, read_bands, value):
        result, matches = read_image(boxes, scores, read_bands, value, cues)
        rows.append({"model": model_name, "version": version, "id": image_id, "camera": camera,
                     "reference": image_id.split("_")[0], "lighting": metadata[image_id]["lighting"],
                     "zoom": round(zoom, 2), "true_bands": len(bands), "boxes": len(boxes),
                     "bands_found": len(matches), "colours_right": sum(true == read for true, read in matches),
                     "band_count_right": result["band_count_right"], "exact_value": result["exact_value"],
                     "exact_sequence": result["exact_sequence"], "first_failure": first_failure(result),
                     "true_colours": result["true_colours"], "read_colours": result["read_colours"]})

    for image_id, bands in val_bands.items():
        camera = metadata[image_id]["camera"]
        value = float(metadata[image_id]["value_ohms"])
        photo = np.asarray(Image.open(image_path("val", image_id, OWN_DIR)).convert("RGB"))
        boxes = true_boxes(bands)
        record("none", "O3", image_id, camera, bands, 1.0, boxes, one_hot([c for c, _ in bands]), bands, value)
        for version in ("O4", "O5"):
            record("none", version, image_id, camera, bands, 1.0, boxes,
                   m0b_scores(m0b[version][camera], photo, bands), bands, value)
    for model_name, weights in MODELS.items():
        network = YOLO(weights).model.float().eval()
        for image_id, bands in val_bands.items():
            camera = metadata[image_id]["camera"]
            value = float(metadata[image_id]["value_ohms"])
            photo = np.asarray(Image.open(image_path("val", image_id, OWN_DIR)).convert("RGB"))
            coloured = {"E0": photo, "E1": photo, "E1g": photo}
            if camera == "jetson":
                coloured["E1"] = apply_affine(photo, affine)
                coloured["E1g"] = apply_gains(photo, gains)
            for version in VERSIONS:
                image = coloured["E1" if version == "E3" else "E0" if version in ("E2", "E2o") else version]
                read_bands, zoom = bands, 1.0
                if version in ("E2", "E3"):
                    boxes, _ = find_bands(network, image)
                    if len(boxes):
                        centre = ((boxes[:, :2] + boxes[:, 2:]) / 2).mean(dim=0).tolist()
                        image, read_bands, zoom = enlarge(image, bands, centre, band_size(boxes.numpy()), target)
                elif version == "E2o":
                    true = np.array([outline_box(points) for _, points in bands]) * IMAGE_SIZE
                    centre = ((true[:, 0] + true[:, 2]) / 2).mean(), ((true[:, 1] + true[:, 3]) / 2).mean()
                    image, read_bands, zoom = enlarge(image, bands, centre, band_size(true), target)
                boxes, scores = find_bands(network, image)
                record(model_name, version, image_id, camera, bands, zoom, boxes, scores, read_bands, value)
            boxes, scores = find_bands(network, photo)
            record(model_name, "O1", image_id, camera, bands, 1.0, boxes,
                   true_colours_on_boxes(boxes, scores, bands), bands, value)
            record(model_name, "O2", image_id, camera, bands, 1.0,
                   *network_colours_on_true_boxes(network, photo, bands), bands, value)
        print(f"{model_name}: done")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT.with_suffix(".csv"), "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [__doc__.splitlines()[0], "", note,
             f"Enlargement target: median Jaymarks training band, sqrt(w x h) = {target:.1f} px; zoom 1 to {MAX_ZOOM:g}.",
             "Photos per camera: 12 (6 per reference). 'M2 seeds' sums the three M2 seeds (36 photos per camera).", ""]
    groups = [(name, [name]) for name in MODELS] + [("M2 seeds", [name for name in MODELS if name.startswith("M2")])]
    header = (f"{'model':<10} {'version':<4} {'zoom':>5} {'bands found':>12} {'boxes':>6} {'colour right':>13} "
              f"{'count right':>12} {'exact':>7} {'R016':>5} {'R038':>5} {'2700K':>6} {'5000K':>6}"
              f"   first failure (count/colours/order)")

    def line(group, version, sub):
        true_bands = sum(r["true_bands"] for r in sub)
        found = sum(r["bands_found"] for r in sub)
        right = sum(r["colours_right"] for r in sub)
        fails = defaultdict(int)
        for r in sub:
            fails[r["first_failure"]] += 1
        exact = lambda key, value: sum(r["exact_value"] for r in sub if r[key] == value)  # noqa: E731
        return (f"{group:<10} {version:<4} {np.median([r['zoom'] for r in sub]):>5.2f} "
                f"{found:>4}/{true_bands:<3} {100 * found / true_bands:3.0f}% {sum(r['boxes'] for r in sub):>6} "
                f"{right:>4}/{found:<3} {100 * right / max(found, 1):3.0f}% "
                f"{sum(r['band_count_right'] for r in sub):>5}/{len(sub):<3}  "
                f"{sum(r['exact_value'] for r in sub):>3}/{len(sub):<3} {exact('reference', 'R016'):>5} "
                f"{exact('reference', 'R038'):>5} {exact('lighting', '2700K'):>6} {exact('lighting', '5000K'):>6}   "
                f"{fails['band count']}/{fails['colours']}/{fails['order']}")

    for camera in ("iphone", "jetson"):
        lines += [f"=== {camera}: colour correction x enlargement", header]
        for group, names in groups:
            for version in VERSIONS:
                lines.append(line(group, version, [r for r in rows if r["model"] in names
                                                   and r["version"] == version and r["camera"] == camera]))
            lines.append("")
        lines += [f"=== {camera}: oracle readings (diagnostic, labels used)", header]
        for group, names in groups:
            for version in ["E0"] + ORACLES:
                lines.append(line(group, version, [r for r in rows if r["model"] in names
                                                   and r["version"] == version and r["camera"] == camera]))
            lines.append("")
        for version in FIXED_ORACLES:
            lines.append(line("none", version, [r for r in rows if r["version"] == version and r["camera"] == camera]))
        lines.append("")
    # Paired view against E0: photos that a version fixes and breaks, M2 seeds together
    lines.append("=== Paired against E0, M2 seeds together (photos fixed / broken)")
    m2 = [name for name in MODELS if name.startswith("M2")]
    base = {(r["model"], r["id"]): r["exact_value"] for r in rows if r["version"] == "E0"}
    for camera in ("iphone", "jetson"):
        cells = []
        for version in VERSIONS[1:] + ORACLES:
            sub = [r for r in rows if r["model"] in m2 and r["version"] == version and r["camera"] == camera]
            fixed = sum(r["exact_value"] and not base[(r["model"], r["id"])] for r in sub)
            broken = sum(base[(r["model"], r["id"])] and not r["exact_value"] for r in sub)
            cells.append(f"{version} +{fixed}/-{broken}")
        lines.append(f"  {camera:<7} " + "   ".join(cells))
    text = "\n".join(lines) + "\n"
    OUTPUT.with_suffix(".txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
