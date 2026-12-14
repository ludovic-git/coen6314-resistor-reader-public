"""Model M1: read the resistor value from the YOLO band detections, with the HSV baseline's decoder.

For each image, the trained YOLO gives boxes around the bands, each with a score for each of
the 12 colours. The value is then read exactly as in hsv_baseline.py: the bands are
sorted along the resistor (along_axis), and the decoder keeps, among the 3 cheapest colours
of each band, the cheapest reading that is a valid IEC 60062 code with a standard value
(code_reading). Only the colour costs differ: here they come from YOLO, not from Gaussians.
The comparison M0 / M1 therefore measures the band finding and the colour naming, not the
decoder.

Why not Ultralytics' predict(): it keeps only the best colour of each box. The decoder needs
the score of every colour, so this script reads the network's raw output (4 box numbers and
12 colour scores per candidate box) and does the selection itself:
  1. keep the candidates whose best colour score is at least CONFIDENCE;
  2. remove the duplicates of the same band (non-maximum suppression, overlap above OVERLAP);
  3. keep at most MAX_BANDS boxes, the most confident ones.
CONFIDENCE, OVERLAP and MAX_BANDS are chosen on validation data, never on test.

Colour cost of a band: -log of the colour's share of the 12 scores (low = likely).

Run from the project root, after training (train_yolo.py):
  .venv/bin/python code/yolo_read.py outputs/jetson_runs/m1_b8_seed0/weights/best.pt --sweep   # choose thresholds
  .venv/bin/python code/yolo_read.py outputs/jetson_runs/m1_b8_seed0/weights/best.pt           # results
  .venv/bin/python code/yolo_read.py outputs/jetson_runs/m1_b8_seed0/weights/best.pt --cues    # + gap and range cues
  ... --cues --repair --tta --ensemble <seed1 best.pt> <seed2 best.pt>    # post-processing options, any combination
  ... --own     on the own val photos (R016, R038; make_own_dataset.py) instead of Jaymarks val;
  ... --test    the single final reading of the TEST split, only with every choice frozen; with --own,
                the own test photos (make_own_test.py, no band boxes: image-level scores only);
                the output files end in _own (M1 and M2)
Outputs (outputs/jaymarks/yolo/<run name>/; each option adds its name to the predictions and summary,
e.g. predictions_val_cues_repair_tta.csv):
  predictions_val.csv   one row per validation image: true and read colours, value
  confusion_val.csv     true colour (rows) x predicted colour (columns), matched bands
  summary.txt           band detection, colours, sequence and value, as for the HSV baseline
"""

import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_iou, nms
from ultralytics import YOLO

from band_labels import box_corners
from hsv_baseline import (COLOURS, EVALUATION_SPLIT, IMAGE_SIZE, OWN_DIR, PROCESSED_DIR, along_axis, code_reading,
                          decode, fit_reading_cues, free_reading, image_path, load_bands)

# Chosen on validation with --sweep (m1_b8_seed0, 2026-12-02): 177/190 exact values against
# 174 with Ultralytics' defaults (0.25, 0.5); the sweep is nearly flat (168-177).
CONFIDENCE = 0.15  # minimum best-colour score of a kept box
OVERLAP = 0.5      # two boxes overlapping more than this (IoU) are the same band
MAX_BANDS = 5      # Jaymarks resistors have 4 or 5 bands
OWN_TEST_DIR = Path("data/processed/own_test")  # own test photos, read once (make_own_test.py)
MATCH_OVERLAP = 0.5  # a found box matches a true band if they overlap more than this (IoU)
# Band spacing, from the true bands of the TRAINING photos: the smallest gap is never below
# 0.58 times the median gap, and the largest gap is below 1.70 times the others on 99 % of them.
DUPLICATE_GAP = 0.5  # two bands closer than this fraction of the median gap are one band seen twice
HOLE_GAP = 1.7       # with 4 bands, a gap this many times the others has a 5th band missing inside
BOOTSTRAP_DRAWS = 2000
SWEEP_CONFIDENCES = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
SWEEP_OVERLAPS = [0.3, 0.5, 0.7]
OUTPUT_ROOT = Path("outputs/jaymarks/yolo")


def candidate_boxes(network, image, floor=0.05):
    """All candidate boxes (pixels, x1 y1 x2 y2) whose best colour score reaches floor, with their 12 scores.

    The network runs once; select_bands then applies the thresholds, so several thresholds
    can be compared without running the network again.
    """
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1)[None]
    with torch.no_grad():
        output = network(pixels)
    candidates = (output[0] if isinstance(output, (list, tuple)) else output)[0].T  # 8400 x (4 + 12)
    candidates = candidates[candidates[:, 4:].max(dim=1).values >= floor]
    x, y, width, height = candidates[:, :4].unbind(dim=1)
    boxes = torch.stack([x - width / 2, y - height / 2, x + width / 2, y + height / 2], dim=1)
    return boxes, candidates[:, 4:]


def select_bands(boxes, scores, confidence=CONFIDENCE, overlap=OVERLAP):
    """Keep the confident boxes, remove the duplicates of a band, keep at most MAX_BANDS."""
    best = scores.max(dim=1).values
    keep = best >= confidence
    boxes, scores, best = boxes[keep], scores[keep], best[keep]
    kept = nms(boxes, best, overlap)[:MAX_BANDS]  # nms returns them by decreasing score
    return boxes[kept], scores[kept]


def detect_bands(network, image):
    """Boxes (pixels, x1 y1 x2 y2) and their 12 colour scores, for one 640 x 640 image."""
    return select_bands(*candidate_boxes(network, image))


def pixel_outlines(boxes):
    return [box_corners((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes.tolist()]


def repair_bands(boxes, scores, all_boxes, all_scores):
    """Use the regular spacing of the bands to fix how many were found.

    1. Duplicates: two neighbouring bands closer than DUPLICATE_GAP times the median gap are
       one band found twice; the less confident box is dropped.
    2. Missing band: a resistor has at least 4 bands, so with 3 bands one is missing; with 4,
       a 5th is missing only if one gap is larger than HOLE_GAP times the others. The missing
       band is searched in the largest gap, among the candidate boxes the confidence
       threshold had removed: the most confident one whose centre lies in the middle half of
       that gap, close to the line of the bands, and that does not overlap a kept box.
    """
    while len(boxes) >= 3:
        order, positions = along_axis(pixel_outlines(boxes))
        gaps = np.diff(positions)
        smallest = int(gaps.argmin())
        if gaps[smallest] >= DUPLICATE_GAP * np.median(gaps):
            break
        pair = [order[smallest], order[smallest + 1]]
        weaker = min(pair, key=lambda index: float(scores[index].max()))
        keep = [index for index in range(len(boxes)) if index != weaker]
        boxes, scores = boxes[keep], scores[keep]
    if len(boxes) not in (3, 4):
        return boxes, scores
    order, positions = along_axis(pixel_outlines(boxes))
    gaps = np.diff(positions)
    largest = int(gaps.argmax())
    if len(boxes) == 4 and gaps[largest] < HOLE_GAP * np.median(np.delete(gaps, largest)):
        return boxes, scores
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    start, end = centres[order[largest]], centres[order[largest + 1]]
    direction = (end - start) / torch.linalg.norm(end - start)
    band_length = float(torch.median(torch.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])))
    candidate_centres = (all_boxes[:, :2] + all_boxes[:, 2:]) / 2
    offsets = candidate_centres - start
    along = offsets @ direction / torch.linalg.norm(end - start)  # 0 at one band, 1 at the next
    across = (offsets[:, 0] * direction[1] - offsets[:, 1] * direction[0]).abs()
    free = box_iou(all_boxes, boxes).max(dim=1).values <= OVERLAP
    inside = (along > 0.25) & (along < 0.75) & (across < band_length / 2) & free
    if not inside.any():
        return boxes, scores
    best = int(torch.where(inside, all_scores.max(dim=1).values, torch.tensor(-1.0)).argmax())
    return torch.cat([boxes, all_boxes[best:best + 1]]), torch.cat([scores, all_scores[best:best + 1]])


def average_scores(boxes, scores, other_passes):
    """Average the 12 colour scores of each kept box with the same band in other passes.

    other_passes: (candidate boxes, their scores) from the flipped image or another seed. In
    each pass, the candidate that overlaps the kept box most (IoU above OVERLAP) gives its
    scores; a pass without such a candidate is left out for that box.
    """
    if not len(boxes):
        return scores
    total, count = scores.clone(), torch.ones(len(boxes), 1)
    for other_boxes, other_scores in other_passes:
        if len(other_boxes):
            overlaps = box_iou(boxes, other_boxes)
            best = overlaps.argmax(dim=1)
            found = overlaps.max(dim=1).values > OVERLAP
            total[found] += other_scores[best[found]]
            count[found] += 1
    return total / count


def flipped_candidates(network, image):
    """candidate_boxes on the mirrored image, with the boxes mirrored back."""
    boxes, scores = candidate_boxes(network, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    return torch.stack([IMAGE_SIZE - boxes[:, 2], boxes[:, 1], IMAGE_SIZE - boxes[:, 0], boxes[:, 3]], dim=1), scores


def read_image(boxes, scores, bands, true_value, cues=None):
    """Value reading of one image, and the matching of its true bands (for the band confusion)."""
    matches = []  # (true colour, predicted colour) of each true band matched to a found box
    if len(boxes) and all(points for _, points in bands):  # own test: no band outlines, no band matching
        overlaps = box_iou(true_boxes(bands), boxes)
        for band_number, (colour, _) in enumerate(bands):
            best_box = int(overlaps[band_number].argmax())
            if overlaps[band_number, best_box] > MATCH_OVERLAP:
                matches.append((colour, COLOURS[int(scores[best_box].argmax())]))
    # Same decoder as the HSV baseline.
    reading, free_value = [], None
    if len(boxes) >= 3:
        outlines = [box_corners((x1 + x2) / 2 / IMAGE_SIZE, (y1 + y2) / 2 / IMAGE_SIZE,
                                (x2 - x1) / IMAGE_SIZE, (y2 - y1) / IMAGE_SIZE)
                    for x1, y1, x2, y2 in boxes.tolist()]
        order, positions = along_axis(outlines)
        shares = scores[order] / scores[order].sum(dim=1, keepdim=True)
        costs = -torch.log(shares.clamp(min=1e-9)).numpy()
        reading = code_reading(costs, positions, cues)  # costs are -log: cost_unit 1
        free_value = decode(free_reading(costs, positions))
    value = decode(reading) if reading else None
    true_colours = [colour for colour, _ in bands]
    result = {
        "true_colours": " ".join(true_colours),
        "read_colours": " ".join(reading),
        "bands_found": len(boxes),
        "band_count_right": len(boxes) == len(true_colours),
        "exact_sequence": reading == true_colours,
        "exact_value": value is not None and math.isclose(value, true_value),
        "exact_value_free_reading": free_value is not None and math.isclose(free_value, true_value),
    }
    return result, matches


def true_boxes(bands):
    """Upright boxes (pixels) around the true band outlines."""
    return torch.tensor([[min(x for x, _ in points) * IMAGE_SIZE, min(y for _, y in points) * IMAGE_SIZE,
                          max(x for x, _ in points) * IMAGE_SIZE, max(y for _, y in points) * IMAGE_SIZE]
                         for _, points in bands])


def bootstrap_interval(results, key, seed=0):
    """95 % interval of the share of images where key is true, resampling whole resistors.

    The 10 photos of a resistor are not independent, so the resistors are drawn with
    replacement, with all their photos.
    """
    by_resistor = defaultdict(list)
    for result in results:
        by_resistor[result["resistor"]].append(result[key])
    groups = list(by_resistor.values())
    generator = random.Random(seed)
    shares = []
    for _ in range(BOOTSTRAP_DRAWS):
        drawn = [generator.choice(groups) for _ in groups]
        shares.append(sum(sum(group) for group in drawn) / sum(len(group) for group in drawn))
    shares.sort()
    return shares[int(0.025 * BOOTSTRAP_DRAWS)], shares[int(0.975 * BOOTSTRAP_DRAWS) - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("weights", type=Path, help="best.pt of a training run")
    parser.add_argument("--sweep", action="store_true",
                        help="only compare thresholds on validation (writes threshold_sweep_val.csv)")
    parser.add_argument("--cues", nargs="?", const="both", choices=["both", "gap", "range"],
                        help="add the gap and value-range cues to the decoder; gap or range for one only")
    parser.add_argument("--repair", action="store_true", help="fix the number of bands from their spacing")
    parser.add_argument("--tta", action="store_true", help="average the colour scores with the mirrored image")
    parser.add_argument("--ensemble", type=Path, nargs="+", default=[],
                        help="best.pt of other seeds: average their colour scores with this run's")
    parser.add_argument("--own", action="store_true", help="score the own val photos instead of Jaymarks val")
    parser.add_argument("--test", action="store_true",
                        help="the single final test reading: test split instead of val, every choice frozen")
    args = parser.parse_args()
    if args.test and (args.sweep or args.tta or args.ensemble):
        raise SystemExit("--test reads the frozen main reading only: no sweep, mirror or ensemble on test")
    evaluation_split = "test" if args.test else EVALUATION_SPLIT
    data_dir = (OWN_TEST_DIR if args.test else OWN_DIR) if args.own else PROCESSED_DIR
    cues = fit_reading_cues(args.cues) if args.cues else None
    suffix = {None: "", "both": "_cues"}.get(args.cues, f"_cues_{args.cues}")
    suffix += "_repair" * args.repair + "_tta" * args.tta + (f"_ens{1 + len(args.ensemble)}" if args.ensemble else "")
    split_name = evaluation_split + "_own" * args.own  # name of the scored photos in the output files
    run_name = args.weights.parent.parent.name
    output_dir = OUTPUT_ROOT / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    network = YOLO(str(args.weights)).model.float().eval()
    others = [YOLO(str(path)).model.float().eval() for path in args.ensemble]
    with open(data_dir / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}
    images = []  # (id, true bands, candidate boxes, their scores, other passes): each network runs once per image
    for image_id, bands in load_bands(evaluation_split, data_dir).items():
        image = Image.open(image_path(evaluation_split, image_id, data_dir)).convert("RGB")
        passes = [flipped_candidates(network, image)] if args.tta else []
        for other in others:
            passes.append(candidate_boxes(other, image))
            if args.tta:
                passes.append(flipped_candidates(other, image))
        images.append((image_id, bands, *candidate_boxes(network, image), passes))

    if args.sweep:
        # Lecture 7, pp. 17-20: compare thresholds on validation, never on test.
        rows = []
        for confidence in SWEEP_CONFIDENCES:
            for overlap in SWEEP_OVERLAPS:
                readings = [read_image(*select_bands(boxes, scores, confidence, overlap), bands,
                                       float(metadata[image_id]["value_ohms"]))[0]
                            for image_id, bands, boxes, scores, _ in images]
                rows.append({"confidence": confidence, "overlap": overlap,
                             **{key: sum(reading[key] for reading in readings)
                                for key in ("band_count_right", "exact_sequence", "exact_value")}})
                print(rows[-1])
        with open(output_dir / f"threshold_sweep_{split_name}.csv", "w", newline="",
                  encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return

    results, confusion = [], Counter()
    found_total = matched_total = true_total = 0
    for image_id, bands, all_boxes, all_scores, passes in images:
        boxes, scores = select_bands(all_boxes, all_scores)
        if args.repair:
            boxes, scores = repair_bands(boxes, scores, all_boxes, all_scores)
        scores = average_scores(boxes, scores, passes)
        result, matches = read_image(boxes, scores, bands, float(metadata[image_id]["value_ohms"]), cues)
        found_total += len(boxes)
        true_total += len(bands)
        matched_total += len(matches)
        confusion.update(matches)
        results.append({"id": image_id, "resistor": metadata[image_id]["resistor"], **result})

    with open(output_dir / f"predictions_{split_name}{suffix}.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    with open(output_dir / f"confusion_{split_name}.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)  # matched bands only, same layout as the HSV baseline's file
        writer.writerow(["true \\ predicted"] + COLOURS)
        for true in COLOURS:
            writer.writerow([true] + [confusion[(true, guess)] for guess in COLOURS])

    count = len(results)
    correct = sum(confusion[(colour, colour)] for colour in COLOURS)
    summary = [f"YOLO (M1), weights {args.weights}, decoded with the HSV baseline's decoder"
               + (f", with cues: {args.cues}" if cues else "")
               + (", band repair" if args.repair else "") + (", mirrored image" if args.tta else "")
               + (f", averaged with {', '.join(map(str, args.ensemble))}" if args.ensemble else ""),
               f"Scored on: {split_name}, {count} images. CONFIDENCE={CONFIDENCE}, OVERLAP={OVERLAP}, "
               f"MAX_BANDS={MAX_BANDS}.", "",
               f"Bands: {true_total} true, {found_total} found, {matched_total} matched (IoU > {MATCH_OVERLAP})",
               f"Matched bands, colour right: {correct} / {matched_total} "
               f"({100 * correct / max(matched_total, 1):.1f} %)",
               "Per colour (matched bands right / matched bands, then the most frequent wrong answers):"]
    for colour in COLOURS:
        total = sum(confusion[(colour, guess)] for guess in COLOURS)
        if total:
            mistakes = sorted(((guess, confusion[(colour, guess)]) for guess in COLOURS
                               if guess != colour and confusion[(colour, guess)]), key=lambda pair: -pair[1])
            wrong = ", ".join(f"{guess} {number}" for guess, number in mistakes[:3])
            summary.append(f"  {colour:<7} {confusion[(colour, colour)]:>4} / {total:<4} "
                           f"({100 * confusion[(colour, colour)] / total:5.1f} %)   {wrong}")
    for key, label in [("band_count_right", "right number of bands"),
                       ("exact_value_free_reading", "exact value, free reading"),
                       ("exact_sequence", "exact colour sequence, code-constrained reading"),
                       ("exact_value", "exact value, code-constrained reading")]:
        right = sum(result[key] for result in results)
        low, high = bootstrap_interval(results, key)
        summary.append(f"Images, {label}: {right} / {count} ({100 * right / count:.1f} %), "
                       f"95 % interval over resistors {100 * low:.1f}-{100 * high:.1f} %")
    resistors = defaultdict(list)
    for result in results:
        resistors[result["resistor"]].append(result["exact_value"])
    majority = sum(sum(values) > len(values) / 2 for values in resistors.values())
    summary.append(f"Resistors whose value is exact on most of their photos: {majority} / {len(resistors)}")
    summary_text = "\n".join(summary)
    (output_dir / f"summary{'_test' * args.test}{'_own' * args.own}{suffix}.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
