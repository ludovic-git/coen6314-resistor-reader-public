"""HSV baseline, full pipeline: find the resistor and its bands without labels, then read them.

This is the classical pipeline of the proposal: colour profile along the resistor axis, band
segmentation, nearest-colour rules, then the same decoder as hsv_baseline.py.

1. Resistor: each pixel gets a "resistor" score from its HSV colour (a colour histogram
   learned on training images: resistor pixels against background pixels). The largest
   smoothed region above 0.5 is the resistor.
2. Axis: the main direction of that region (principal component of its pixel positions).
3. Profile: along the axis, the median colour across the body at each step.
4. Bands: the body colour is the median of the profile; runs of the profile far from it are
   the bands.
5. Colours and value: the 12 Gaussian colours of hsv_baseline.py give a cost per colour
   and band; the code-constrained reading keeps the cheapest valid, standard reading.

Everything learned (the histogram, the colour models) comes from the training split;
the settings were chosen by looking at the validation split. The test split is never
read here.

Run from the project root, after clean_and_split_jaymarks.py:
  .venv/bin/python code/hsv_find_bands.py          # old decoder
  .venv/bin/python code/hsv_find_bands.py --cues   # decoder with the gap and value-range cues
  .venv/bin/python code/hsv_find_bands.py --cues --repair   # + band count fixed from the spacing
Outputs (outputs/jaymarks/hsv_baseline/; with --cues, "_cues" is added before the extension):
  full_predictions_val.csv   one row per validation image: true and read colours, value
  full_summary.txt           how often the resistor, the band count and the value are right
  full_examples_val.png      16 validation images with the bands found (magenta lines)
"""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from hsv_baseline import (EVALUATION_SPLIT, IMAGE_SIZE, OUTPUT_DIR, PROCESSED_DIR, code_reading, colour_costs,
                          colour_features, decode, fit_colour_models, fit_reading_cues, free_reading, hsv_cone,
                          image_path, load_bands)

OWN_TEST_DIR = Path("data/processed/own_test")  # own test photos, read once (make_own_test.py)

HISTOGRAM_BINS = (16, 8, 8)  # hue, saturation, value
PADDING_MARGIN = 10  # pixels ignored next to the black letterbox edges (their border is blurred)
SMOOTHING = 21  # side of the square over which the resistor score is averaged, in pixels
CLOSING = 21  # fills the dark bands, whose colours also appear in backgrounds
OPENING = 9  # removes thin objects such as the leads
BAND_DISTANCE = 0.10  # distance from the body colour above which a profile step is a band
MIN_BAND_LENGTH = 3  # shorter runs are noise, in pixels along the axis
MAX_BANDS = 5
# Band spacing, same rule and thresholds as yolo_read.py (from the training photos).
DUPLICATE_GAP = 0.5  # two bands closer than this fraction of the median gap are one band cut twice
HOLE_GAP = 1.7       # with 4 bands, a gap this many times the others has a 5th band missing inside


def histogram_bins(image):
    """The histogram cell of every pixel: hue, saturation and value cut into HISTOGRAM_BINS levels."""
    hsv = np.asarray(image.convert("HSV")).astype(int)
    return tuple(hsv[..., channel] * HISTOGRAM_BINS[channel] // 256 for channel in range(3))


def resistor_and_background(bands, shape):
    """Masks of surely-resistor and surely-background pixels in a training image, from its bands.

    The resistor lies along the line through the two farthest band centres. Resistor: close
    to that line, a bit beyond the outer bands (the end caps). Background: far from it.
    """
    centres = np.array([np.mean(points, axis=0) for _, points in bands]) * IMAGE_SIZE
    band_size = np.median([min(np.ptp(np.array(points), axis=0)) for _, points in bands]) * IMAGE_SIZE
    distances = ((centres[:, None] - centres[None]) ** 2).sum(axis=-1)
    first, last = np.unravel_index(distances.argmax(), distances.shape)
    length = max(np.linalg.norm(centres[last] - centres[first]), 1.0)
    along = (centres[last] - centres[first]) / length
    across = np.array([-along[1], along[0]])
    rows, columns = np.mgrid[0:shape[0], 0:shape[1]]
    offsets = np.stack([columns, rows], axis=-1) - centres[first]
    position, side = offsets @ along, np.abs(offsets @ across)
    resistor = (position > -0.3 * length) & (position < 1.3 * length) & (side < 0.4 * band_size)
    near = (position > -1.0 * length) & (position < 2.0 * length) & (side < 2.0 * band_size)
    return resistor, ~near


def fit_resistor_score():
    """Share of resistor pixels in each colour cell, over all training images."""
    counts = {"resistor": np.zeros(HISTOGRAM_BINS), "background": np.zeros(HISTOGRAM_BINS)}
    for image_id, bands in load_bands("train").items():
        image = Image.open(PROCESSED_DIR / "images" / "train" / f"{image_id}.jpg").convert("RGB")
        cells = histogram_bins(image)
        photo = np.asarray(image).sum(axis=-1) > 30  # not the black letterbox edges
        resistor, background = resistor_and_background(bands, photo.shape)
        for name, mask in [("resistor", resistor & photo), ("background", background & photo)]:
            np.add.at(counts[name], tuple(cell[mask] for cell in cells), 1)
    # Normalised first, so that the larger number of background pixels does not dominate.
    resistor = counts["resistor"] / counts["resistor"].sum()
    background = counts["background"] / counts["background"].sum()
    return resistor / (resistor + background + 1e-12)


def find_resistor(image, resistor_score):
    """Centre, axis direction, cross direction, extent along the axis and half-width of the resistor."""
    photo = ndimage.binary_erosion(np.asarray(image).sum(axis=-1) > 30, iterations=PADDING_MARGIN)
    score = ndimage.uniform_filter(resistor_score[histogram_bins(image)], SMOOTHING) * photo
    mask = ndimage.binary_closing(score > 0.5, structure=np.ones((CLOSING, CLOSING)))
    mask = ndimage.binary_opening(mask, structure=np.ones((OPENING, OPENING)))
    regions, region_count = ndimage.label(mask)
    if region_count == 0:
        return None
    largest = regions == ndimage.sum(mask, regions, range(1, region_count + 1)).argmax() + 1
    rows, columns = np.nonzero(largest)
    points = np.stack([columns, rows], axis=1).astype(float)
    centre = points.mean(axis=0)
    # eigh sorts the eigenvalues in increasing order: the last vector is the main direction.
    directions = np.linalg.eigh(np.cov((points - centre).T))[1]
    along, across = directions[:, -1], directions[:, 0]
    position = (points - centre) @ along
    half_width = np.percentile(np.abs((points - centre) @ across), 90)
    return centre, along, across, position.min(), position.max(), half_width


def colour_profile(cone, centre, along, across, start, end, half_width):
    """Median cone colour across the central half of the body, at each pixel along the axis."""
    positions = np.arange(start, end)
    sides = np.linspace(-0.5 * half_width, 0.5 * half_width, 9)
    points = centre + positions[:, None, None] * along + sides[None, :, None] * across
    columns = points[..., 0].round().astype(int).clip(0, IMAGE_SIZE - 1)
    rows = points[..., 1].round().astype(int).clip(0, IMAGE_SIZE - 1)
    return np.median(cone[rows, columns], axis=1)


def cut_bands(profile):
    """The bands of a profile: (position, length, colour) of each run far from the body colour."""
    body = np.median(profile, axis=0)
    contrast = np.linalg.norm(profile - body, axis=1)
    runs, run_count = ndimage.label(contrast > BAND_DISTANCE)
    bands = []
    for run in range(1, run_count + 1):
        steps = np.nonzero(runs == run)[0]
        # Runs that touch an end of the profile are the caps, the leads or the background.
        if len(steps) >= MIN_BAND_LENGTH and steps[0] > 0 and steps[-1] < len(profile) - 1:
            bands.append((steps.mean(), len(steps), contrast[steps].mean(), np.median(profile[steps], axis=0)))
    if len(bands) > MAX_BANDS:  # keep the longest and most contrasted runs, in their order
        bands = sorted(sorted(bands, key=lambda band: -band[1] * band[2])[:MAX_BANDS])
    return [(position, length, colour) for position, length, _, colour in bands]


def repair_profile_bands(profile, bands):
    """Use the regular spacing of the bands to fix how many were cut, as yolo_read.py does.

    1. Duplicates: two bands closer than DUPLICATE_GAP times the median gap are one band; the
       shorter run is dropped.
    2. Missing band: with 3 bands one is missing; with 4, a 5th only if one gap is larger than
       HOLE_GAP times the others. In the middle half of the largest gap, the step farthest from
       the body colour is taken, with the steps around it that are at least half as far as
       BAND_DISTANCE: a band too faint for cut_bands.
    """
    while len(bands) >= 3:
        gaps = np.diff([position for position, _, _ in bands])
        smallest = int(gaps.argmin())
        if gaps[smallest] >= DUPLICATE_GAP * np.median(gaps):
            break
        shorter = min(smallest, smallest + 1, key=lambda index: bands[index][1])
        bands = bands[:shorter] + bands[shorter + 1:]
    if len(bands) not in (3, 4):
        return bands
    gaps = np.diff([position for position, _, _ in bands])
    largest = int(gaps.argmax())
    if len(bands) == 4 and gaps[largest] < HOLE_GAP * np.median(np.delete(gaps, largest)):
        return bands
    contrast = np.linalg.norm(profile - np.median(profile, axis=0), axis=1)
    left, right = bands[largest][0], bands[largest + 1][0]
    low, high = int(left + 0.25 * (right - left)), int(left + 0.75 * (right - left)) + 1
    peak = low + int(contrast[low:high].argmax())
    if contrast[peak] < BAND_DISTANCE / 2:
        return bands
    first, last = peak, peak
    while first > low and contrast[first - 1] >= BAND_DISTANCE / 2:
        first -= 1
    while last < high - 1 and contrast[last + 1] >= BAND_DISTANCE / 2:
        last += 1
    steps = np.arange(first, last + 1)
    new_band = (steps.mean(), len(steps), np.median(profile[steps], axis=0))
    return bands[:largest + 1] + [new_band] + bands[largest + 1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repair", action="store_true", help="fix the number of bands from their spacing")
    parser.add_argument("--cues", nargs="?", const="both", choices=["both", "gap", "range"],
                        help="add the gap and value-range cues to the decoder; gap or range for one only")
    parser.add_argument("--test", action="store_true",
                        help="the single final test reading: Jaymarks test, every choice frozen")
    parser.add_argument("--own-test", action="store_true",
                        help="with --test: the own test photos (make_own_test.py) instead of the Jaymarks test")
    args = parser.parse_args()
    if args.own_test and not args.test:
        raise SystemExit("--own-test goes with --test")
    split = "test" if args.test else EVALUATION_SPLIT
    data_dir = OWN_TEST_DIR if args.own_test else PROCESSED_DIR
    split_name = split + "_own" * args.own_test
    cues = fit_reading_cues(args.cues) if args.cues else None
    suffix = {None: "", "both": "_cues"}.get(args.cues, f"_cues_{args.cues}") + "_repair" * args.repair
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}
    train_features, train_rows = colour_features("train", load_bands("train"))
    models = fit_colour_models(train_features, [colour for _, colour in train_rows])
    resistor_score = fit_resistor_score()

    results, examples = [], []
    for number, (image_id, true_bands) in enumerate(load_bands(split, data_dir).items()):
        image = Image.open(image_path(split, image_id, data_dir)).convert("RGB")
        true_colours = [colour for colour, _ in true_bands]
        resistor = find_resistor(image, resistor_score)
        profile = colour_profile(hsv_cone(image), *resistor) if resistor else None
        bands = cut_bands(profile) if resistor else []
        if args.repair and resistor:
            bands = repair_profile_bands(profile, bands)
        reading, free_value = [], None
        if len(bands) >= 3:
            costs = colour_costs(models, np.array([colour for _, _, colour in bands]))
            positions = [position for position, _, _ in bands]
            reading = code_reading(costs, positions, cues, cost_unit=2)  # costs are -2 log
            free_value = decode(free_reading(costs, positions))
        value = decode(reading) if reading else None
        true_value = float(metadata[image_id]["value_ohms"])
        outlined = all(points for _, points in true_bands)  # the own test photos have no band outlines
        true_centre = np.mean([np.mean(points, axis=0) for _, points in true_bands], axis=0) * IMAGE_SIZE if outlined else None
        results.append({
            "id": image_id,
            "resistor": metadata[image_id]["resistor"],
            # "Found" here: the centre of the region is within 40 pixels of the true bands' centre.
            "resistor_found": (resistor is not None and np.linalg.norm(resistor[0] - true_centre) < 40) if outlined else "",
            "true_colours": " ".join(true_colours),
            "read_colours": " ".join(reading),  # empty when fewer than 3 bands were found
            "bands_found": len(bands),
            "band_count_right": len(bands) == len(true_colours),
            "exact_sequence": reading == true_colours,
            "exact_value": value is not None and math.isclose(value, true_value),
            "exact_value_free_reading": free_value is not None and math.isclose(free_value, true_value),
        })
        if number % 12 == 0 and len(examples) < 16:
            drawing = image.copy()
            draw = ImageDraw.Draw(drawing)
            if resistor:
                centre, along, across, start, _, half_width = resistor
                for position, _, _ in bands:
                    middle = centre + (start + position) * along
                    draw.line([*(middle - half_width * across), *(middle + half_width * across)],
                              fill=(255, 0, 255), width=3)
            draw.text((5, 85), f"read: {' '.join(reading)}\ntrue: {' '.join(true_colours)}", fill=(255, 255, 0))
            examples.append(drawing)

    with open(OUTPUT_DIR / f"full_predictions_{split_name}{suffix}.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    sheet = Image.new("RGB", (4 * IMAGE_SIZE, 4 * IMAGE_SIZE))
    for index, example in enumerate(examples):
        sheet.paste(example, ((index % 4) * IMAGE_SIZE, (index // 4) * IMAGE_SIZE))
    sheet.resize((2 * IMAGE_SIZE, 2 * IMAGE_SIZE)).save(OUTPUT_DIR / f"full_examples_{split_name}{suffix}.png")

    count = len(results)
    summary = ["HSV baseline, full pipeline (no labels at inference): resistor, axis, profile, bands, colours"
               + (f", decoder with cues: {args.cues}" if cues else "")
               + (", band repair" if args.repair else ""),
               f"Scored on: {split_name}, {count} images.", ""]
    for key, label in [("resistor_found", "resistor found")] * outlined + [("band_count_right", "right number of bands"),
                       ("exact_value_free_reading", "exact value, free reading"),
                       ("exact_sequence", "exact colour sequence, code-constrained reading"),
                       ("exact_value", "exact value, code-constrained reading")]:
        right = sum(result[key] for result in results)
        summary.append(f"Images, {label}: {right} / {count} ({100 * right / count:.1f} %)")
    differences = Counter(result["bands_found"] - len(result["true_colours"].split()) for result in results)
    summary.append(f"Bands found minus true bands (images): {dict(sorted(differences.items()))}")
    resistors = defaultdict(list)
    for result in results:
        resistors[result["resistor"]].append(result["exact_value"])
    majority = sum(sum(values) > len(values) / 2 for values in resistors.values())
    summary.append(f"Resistors whose value is exact on most of their photos: {majority} / {len(resistors)}")
    summary_text = "\n".join(summary)
    (OUTPUT_DIR / f"full_summary{('_' + split_name) * args.test}{suffix}.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
