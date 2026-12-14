"""HSV baseline, colour step: name the colour of each band, then decode the resistor value.

The band outlines are taken from the labels, so this measures the colour rules and the
decoder alone, with a perfect band localisation. hsv_find_bands.py finds the bands without
labels and reuses the functions of this file.

For each band, the colour is the median HSV colour of a small square at the centre of its
box: the boxes are upright, so their corners also contain body and background pixels.
Each of the 12 colours is a Gaussian (the mean and the spread of its training bands), and
each colour gets a cost for each band: low when the band fits that colour's cloud.
The decoder sorts the bands along the resistor and keeps, among the 3 cheapest colours of
each band, the cheapest reading that is a valid IEC 60062 code with a standard value.

Only the training bands are used for the colour models; the score is computed on the
validation split. The test split is kept for the final evaluation and is never read here.

Run from the project root, after clean_and_split_jaymarks.py:
  .venv/bin/python code/hsv_baseline.py          # old decoder
  .venv/bin/python code/hsv_baseline.py --cues   # decoder with the gap and value-range cues
Outputs (outputs/jaymarks/hsv_baseline/; with --cues, "_cues" is added to the first and last names):
  predictions_val.csv   one row per validation image: true and predicted colours and value
  confusion_val.csv     true colour (rows) x predicted colour (columns), in bands
  summary.txt           accuracies per band, per colour and per image
"""

import argparse
import csv
import itertools
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from band_labels import E24, order_bands, polygon_centre
from check_filename_values import COLOUR_OF_DIGIT, MULTIPLIER_COLOUR, TOLERANCE_COLOUR

PROCESSED_DIR = Path("data/processed/jaymarks")
OWN_DIR = Path("data/processed/own_photos")  # own train/val photos, same layout (make_own_dataset.py)
OUTPUT_DIR = Path("outputs/jaymarks/hsv_baseline")
EVALUATION_SPLIT = "val"  # never "test" while the method is being designed
IMAGE_SIZE = 640
CENTRE_FRACTION = 0.2  # half-side of the sampled square, as a fraction of the box's smaller side
COLOURS = COLOUR_OF_DIGIT + ["gold", "silver"]
COVARIANCE_FLOOR = 1e-4  # added to each variance: white and silver have only 30 training bands
TOP_COLOURS = 3  # colours tried per band by the code-constrained reading
DECADES = range(-2, 12)  # decades of ohms a valid code can give: 0.1 Ohm (silver) to 999 GOhm (white)

DIGIT_OF_COLOUR = {colour: digit for digit, colour in enumerate(COLOUR_OF_DIGIT)}
EXPONENT_OF_COLOUR = {colour: exponent for exponent, colour in MULTIPLIER_COLOUR.items()}
TOLERANCE_COLOURS = set(TOLERANCE_COLOUR.values())
# E96: the standard values of 1 % resistors, 3 significant digits.
E96 = [100, 102, 105, 107, 110, 113, 115, 118, 121, 124, 127, 130, 133, 137, 140, 143, 147, 150,
       154, 158, 162, 165, 169, 174, 178, 182, 187, 191, 196, 200, 205, 210, 215, 221, 226, 232,
       237, 243, 249, 255, 261, 267, 274, 280, 287, 294, 301, 309, 316, 324, 332, 340, 348, 357,
       365, 374, 383, 392, 402, 412, 422, 432, 442, 453, 464, 475, 487, 499, 511, 523, 536, 549,
       562, 576, 590, 604, 619, 634, 649, 665, 681, 698, 715, 732, 750, 768, 787, 806, 825, 845,
       866, 887, 909, 931, 953, 976]


def hsv_cone(image):
    """Each pixel as a point of the HSV cone: (S*V*cos H, S*V*sin H, V).

    Hue is an angle, so red at 350 degrees and red at 5 degrees must be close: cos and sin
    do that. Multiplying by S*V makes the hue count less when the colour is grey or dark,
    where it is mostly noise (black, grey, white and silver have no real hue).
    """
    hsv = np.asarray(image.convert("HSV"), dtype=float) / 255  # Pillow stores H, S, V in 0..255
    angle = hsv[..., 0] * 2 * math.pi
    chroma = hsv[..., 1] * hsv[..., 2]
    return np.stack([chroma * np.cos(angle), chroma * np.sin(angle), hsv[..., 2]], axis=-1)


def band_colour(cone, points):
    """Median colour of a small square at the centre of the band's upright box."""
    x_values = [x * IMAGE_SIZE for x, _ in points]
    y_values = [y * IMAGE_SIZE for _, y in points]
    x_centre = (min(x_values) + max(x_values)) / 2
    y_centre = (min(y_values) + max(y_values)) / 2
    half = max(2, CENTRE_FRACTION * min(max(x_values) - min(x_values), max(y_values) - min(y_values)))
    top, bottom = max(0, int(y_centre - half)), min(IMAGE_SIZE, int(y_centre + half) + 1)
    left, right = max(0, int(x_centre - half)), min(IMAGE_SIZE, int(x_centre + half) + 1)
    # The median ignores the small white reflections that run along the resistor body.
    return np.median(cone[top:bottom, left:right].reshape(-1, 3), axis=0)


def image_path(split, image_id, processed_dir=PROCESSED_DIR):
    """The photo of an image id (Jaymarks photos are JPEG, the own photos PNG)."""
    return next((processed_dir / "images" / split).glob(f"{image_id}.*"))


def load_bands(split, processed_dir=PROCESSED_DIR):
    """The bands of one split, grouped by image: {id: [(true colour, points), ...]} in reading order."""
    bands_of = defaultdict(list)
    with open(processed_dir / "bands.csv", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            if row["split"] == split:
                coordinates = [float(value) for value in row["polygon"].split()]
                bands_of[row["id"]].append((row["colour"], list(zip(coordinates[0::2], coordinates[1::2]))))
    return bands_of


def colour_features(split, bands_of):
    """One feature vector per band (median cone colour), with the image id and the true colour."""
    features, rows = [], []
    for image_id, bands in bands_of.items():
        cone = hsv_cone(Image.open(PROCESSED_DIR / "images" / split / f"{image_id}.jpg").convert("RGB"))
        for colour, points in bands:
            features.append(band_colour(cone, points))
            rows.append((image_id, colour))
    return np.array(features), rows


def fit_colour_models(train_features, train_colours):
    """Each colour as a Gaussian: mean, inverse covariance and log-determinant of its training bands."""
    models = []
    for name in COLOURS:
        examples = train_features[[colour == name for colour in train_colours]]
        covariance = np.cov(examples.T) + COVARIANCE_FLOOR * np.eye(examples.shape[1])
        models.append((examples.mean(axis=0), np.linalg.inv(covariance), np.log(np.linalg.det(covariance))))
    return models


def colour_costs(models, features):
    """Cost of every colour for every band (rows: bands, columns: COLOURS); lower fits better.

    The cost is -2 log of the Gaussian density, without its constant: the squared
    Mahalanobis distance (the distance counted in units of that colour's own spread) plus
    the log of the spread's volume, so that a wide colour does not win every band. All
    colours are equally likely before looking at the band.
    """
    costs = np.empty((len(features), len(COLOURS)))
    for column, (mean, inverse, log_determinant) in enumerate(models):
        offsets = features - mean
        costs[:, column] = ((offsets @ inverse) * offsets).sum(axis=1) + log_determinant
    return costs


def decode(colours):
    """Value in ohms of a reading (digits, multiplier, tolerance), or None if it is not a valid code."""
    digit_count = len(colours) - 2
    digits = colours[:digit_count]
    if (digit_count not in (2, 3) or any(colour not in DIGIT_OF_COLOUR for colour in digits)
            or digits[0] == "black" or colours[-2] not in EXPONENT_OF_COLOUR
            or colours[-1] not in TOLERANCE_COLOURS):
        return None
    significant = int("".join(str(DIGIT_OF_COLOUR[colour]) for colour in digits))
    return significant * 10.0 ** EXPONENT_OF_COLOUR[colours[-2]]


def plausibility(colours):
    """0: not a valid code; 1: valid; 2: valid and a standard value (E24, or E96 for 3 digits)."""
    if decode(colours) is None:
        return 0
    significant = int("".join(str(DIGIT_OF_COLOUR[colour]) for colour in colours[:-2]))
    standard = significant in E24 if len(colours) == 4 else significant in E96 or significant / 10 in E24
    return 2 if standard else 1


def along_axis(outlines):
    """Order of the bands along the resistor and their positions, from the outlines alone.

    order_bands needs a name per band; band numbers are given, so its tolerance rule (written
    for dataset 1) never applies. The position is the distance from the first band centre.
    """
    ordered = order_bands([(str(number), points) for number, points in enumerate(outlines)])
    centres = [polygon_centre(points) for _, points in ordered]
    positions = [0.0]
    for previous, current in zip(centres, centres[1:]):
        positions.append(positions[-1] + math.dist(previous, current))
    return [int(name) for name, _ in ordered], positions


def first_gap_larger(positions):
    """The tolerance band follows the larger gap (93 % of the train and val 5-band photos)."""
    return len(positions) >= 3 and positions[1] - positions[0] > positions[-1] - positions[-2]


def free_reading(costs, positions):
    """Each band takes its cheapest colour; the more plausible direction wins, then the gap rule."""
    forward = [COLOURS[column] for column in costs.argmin(axis=1)]
    backward = forward[::-1]
    if plausibility(forward) != plausibility(backward):
        return max(forward, backward, key=plausibility)
    return backward if first_gap_larger(positions) else forward


def gap_log_ratio(positions):
    """log(last gap / first gap) along the axis: above 0 when the last band follows the larger gap."""
    return math.log(max(positions[-1] - positions[-2], 1e-6) / max(positions[1] - positions[0], 1e-6))


def fit_reading_cues(kind="both"):
    """Two cues for the decoder, learned on the training split only.

    kind: "both", or "gap" / "range" to keep one cue only (the other then says nothing).

    1. Gap. On the 5-band training photos, x = gap_log_ratio in the true reading direction,
       from the upright boxes around the true bands (YOLO gives upright boxes too). x is a
       Gaussian of mean gap_mean and spread gap_spread. Read in the other direction, x becomes
       -x, so the log-likelihood ratio of "this direction" against "the reverse" is
       2 * gap_mean * x / gap_spread**2. On 4-band photos the gap says nothing: not used.
    2. Value range. The share of training resistors in each decade of ohms (1-9.9 Ohm,
       10-99 Ohm, ...), with 1 added to every decade (Laplace smoothing) so that no value is
       impossible, only less likely.
    """
    gaps = []
    for bands in load_bands("train").values():
        if len(bands) == 5:
            boxes = [[(min(x for x, _ in points), min(y for _, y in points)),
                      (max(x for x, _ in points), max(y for _, y in points))] for _, points in bands]
            order, positions = along_axis(boxes)
            backward = order[0] == len(bands) - 1  # the true last band comes first along the axis
            gaps.append(-gap_log_ratio(positions) if backward else gap_log_ratio(positions))
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        train_values = {row["resistor"]: float(row["value_ohms"])
                        for row in csv.DictReader(csv_file) if row["split"] == "train"}
    counts = Counter(math.floor(math.log10(value)) for value in train_values.values())
    total = sum(counts[decade] + 1 for decade in DECADES)
    decade_log_share = {decade: math.log((counts[decade] + 1) / total) for decade in DECADES}
    if kind == "gap":
        decade_log_share = {decade: 0.0 for decade in DECADES}
    gap_mean = 0.0 if kind == "range" else float(np.mean(gaps))  # a zero mean makes both directions equal
    return {"gap_mean": gap_mean, "gap_spread": float(np.std(gaps)), "gap_photos": len(gaps),
            "decade_log_share": decade_log_share, "train_resistors": len(train_values)}


def cue_cost(reading, positions, backward, cues):
    """Extra cost of a valid reading from the two cues, in nats (-log probability).

    backward: the reading runs against the axis (its last band is the first position).
    """
    cost = -cues["decade_log_share"][math.floor(math.log10(decode(reading)))]
    if len(reading) == 5 and len(positions) == 5:
        x = -gap_log_ratio(positions) if backward else gap_log_ratio(positions)
        log_ratio = 2 * cues["gap_mean"] * x / cues["gap_spread"] ** 2
        cost += np.logaddexp(0, -log_ratio)  # -log P(this direction | gaps) = log(1 + e^-ratio)
    return cost


def code_reading(costs, positions, cues=None, cost_unit=1.0):
    """The cheapest reading that is a valid code with a standard value.

    costs has one row per band, in order along the axis. Only the TOP_COLOURS cheapest
    colours of each band are tried (3**5 = 243 combinations at most). A combination and its
    reverse cost the same, so on a tie the gap rule picks the direction. Without any
    standard reading, it falls back to the free reading.

    With cues (from fit_reading_cues), the cues only choose the direction: when a
    combination of colours is valid both ways, the direction the cues find less likely pays
    the difference of the two cue costs, times cost_unit, the unit of the colour costs (1 for
    -log, 2 for -2 log). The colours themselves are never pushed by the cues. Without cues
    the reading is exactly the one of the old decoder.
    """
    candidates = [np.argsort(band_costs)[:TOP_COLOURS] for band_costs in costs]
    prefer_backward = first_gap_larger(positions)
    best, best_key = None, None
    for combination in itertools.product(*candidates):
        total = sum(costs[band, column] for band, column in enumerate(combination))
        forward = [COLOURS[column] for column in combination]
        both = [(forward, False), (forward[::-1], True)]
        valid = [(reading, backward) for reading, backward in both if plausibility(reading) == 2]
        cue_costs = [cue_cost(reading, positions, backward, cues) if cues and len(valid) == 2 else 0.0
                     for reading, backward in valid]
        for (reading, backward), cue in zip(valid, cue_costs):
            extra = cost_unit * (cue - min(cue_costs))
            key = (total + extra, backward != prefer_backward)  # lower cost first, then the gap rule
            if best_key is None or key < best_key:
                best, best_key = reading, key
    return best if best is not None else free_reading(costs, positions)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cues", nargs="?", const="both", choices=["both", "gap", "range"],
                        help="add the gap and value-range cues to the decoder; gap or range for one only")
    args = parser.parse_args()
    cues = fit_reading_cues(args.cues) if args.cues else None
    suffix = {None: "", "both": "_cues"}.get(args.cues, f"_cues_{args.cues}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}

    train_features, train_rows = colour_features("train", load_bands("train"))
    models = fit_colour_models(train_features, [colour for _, colour in train_rows])
    evaluation_bands = load_bands(EVALUATION_SPLIT)
    features, rows = colour_features(EVALUATION_SPLIT, evaluation_bands)
    costs = colour_costs(models, features)
    predicted = [COLOURS[column] for column in costs.argmin(axis=1)]  # the colour rule alone

    # --- Per band ------------------------------------------------------------------------
    confusion = Counter((true, guess) for (_, true), guess in zip(rows, predicted))
    with open(OUTPUT_DIR / f"confusion_{EVALUATION_SPLIT}.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["true \\ predicted"] + COLOURS)
        for true in COLOURS:
            writer.writerow([true] + [confusion[(true, guess)] for guess in COLOURS])

    # --- Per image: same outlines, colour costs, then the decoder --------------------------
    rows_of = defaultdict(list)
    for row_number, (image_id, _) in enumerate(rows):
        rows_of[image_id].append(row_number)
    results = []
    for image_id, bands in evaluation_bands.items():
        true_colours = [colour for colour, _ in bands]
        # The decoder never sees the true order: only the outlines and the colour costs.
        order, positions = along_axis([points for _, points in bands])
        image_costs = costs[rows_of[image_id]][order]
        reading = code_reading(image_costs, positions, cues, cost_unit=2)  # costs are -2 log
        free_value = decode(free_reading(image_costs, positions))
        # Same direction rule on the true colours (cost 0 for the true colour, 1 for the others).
        true_costs = np.array([[0.0 if name == colour else 1.0 for name in COLOURS] for colour in true_colours])
        value = decode(reading)
        true_value = float(metadata[image_id]["value_ohms"])
        results.append({
            "id": image_id,
            "resistor": metadata[image_id]["resistor"],
            "true_colours": " ".join(true_colours),
            "predicted_colours": " ".join(reading),
            "true_ohms": true_value,
            "predicted_ohms": "" if value is None else value,
            "exact_sequence": reading == true_colours,
            "exact_value": value is not None and math.isclose(value, true_value),
            "exact_value_free_reading": free_value is not None and math.isclose(free_value, true_value),
            "direction_ok_with_true_colours": free_reading(true_costs[order], positions) == true_colours,
        })
    with open(OUTPUT_DIR / f"predictions_{EVALUATION_SPLIT}{suffix}.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # --- Summary ---------------------------------------------------------------------------
    correct = sum(true == guess for (_, true), guess in zip(rows, predicted))
    summary = ["HSV baseline, colour step (band outlines from the labels), 12 Gaussian colours"
               + (f", decoder with cues: {args.cues}" if cues else ""),
               f"Colour models from {len(train_rows)} training bands. Scored on: {EVALUATION_SPLIT}.",
               "",
               f"Bands, cheapest colour: {correct} / {len(rows)} correct ({100 * correct / len(rows):.1f} %)",
               "Per colour (bands correct / bands, then the most frequent wrong answers):"]
    for colour in COLOURS:
        total = sum(confusion[(colour, guess)] for guess in COLOURS)
        if total:
            mistakes = [(guess, confusion[(colour, guess)]) for guess in COLOURS
                        if guess != colour and confusion[(colour, guess)]]
            mistakes.sort(key=lambda pair: -pair[1])
            wrong = ", ".join(f"{guess} {count}" for guess, count in mistakes[:3])
            summary.append(f"  {colour:<7} {confusion[(colour, colour)]:>4} / {total:<4} "
                           f"({100 * confusion[(colour, colour)] / total:5.1f} %)   {wrong}")
    image_count = len(results)
    for key, label in [("exact_value_free_reading", "exact value, free reading"),
                       ("exact_sequence", "exact colour sequence, code-constrained reading"),
                       ("exact_value", "exact value, code-constrained reading"),
                       ("direction_ok_with_true_colours", "reading direction right, with the true colours")]:
        count = sum(result[key] for result in results)
        summary.append(f"Images, {label}: {count} / {image_count} ({100 * count / image_count:.1f} %)")
    resistors = defaultdict(list)
    for result in results:
        resistors[result["resistor"]].append(result["exact_value"])
    majority = sum(sum(values) > len(values) / 2 for values in resistors.values())
    summary.append(f"Resistors whose value is exact on most of their photos: {majority} / {len(resistors)}")

    summary_text = "\n".join(summary)
    (OUTPUT_DIR / f"summary{suffix}.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
