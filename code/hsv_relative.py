"""M0b (H2): the HSV baseline with a better colour measure, relative to the resistor body.

M0 names a band from its own median colour in the HSV cone. In that space the colours overlap
(silhouette -0.02 on the training bands, analyse_colours.py): a brown band under warm light
looks like a red one under cold light. M0b changes only the colour measure; the 12 Gaussian
colour models, the band finding and the decoder are those of M0.

Colour measures compared (one vector per band, from the median of a small square, as in M0):
  cone      M0's measure, (S*V*cos H, S*V*sin H, V): the reference;
  lab       the band in CIE Lab (lightness, green-red, blue-yellow), closer to how colours differ
            for the eye;
  relative  band Lab minus body Lab: the body next to the band is the same paint under the same
            light, so the difference removes part of the lighting (a local white balance);
  lab+body  band Lab and body Lab side by side (6 numbers): the Gaussian learns how each colour
            looks on each body.
The body colour of a band is measured halfway to each neighbouring band (one side for the end
bands). Colour models are fitted on the training bands only (true outlines); the measure is
chosen on validation (design data), the test split is never read.

Two settings, as for M0:
  outlines  the true band outlines (colour step alone);
  full      the bands found by M0's pipeline without labels (hsv_find_bands.py).
Both use the decoder with the direction cues.

Run from the project root:
  .venv/bin/python code/hsv_relative.py
Outputs (outputs/jaymarks/hsv_relative/):
  summary.txt                         band accuracy and exact value, per measure and setting, and each
                                      measure against cone on the same images (bootstrap over resistors)
  predictions_val_<setting>_<measure>.csv
"""

import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image

from hsv_baseline import (COLOURS, EVALUATION_SPLIT, IMAGE_SIZE, PROCESSED_DIR, along_axis, band_colour,
                          code_reading, colour_costs, decode, fit_colour_models, fit_reading_cues, hsv_cone,
                          load_bands)
from results_io import paired_difference_interval
from hsv_find_bands import colour_profile, cut_bands, find_resistor, fit_resistor_score

OUTPUT_DIR = Path("outputs/jaymarks/hsv_relative")
MEASURES = ["cone", "lab", "relative", "lab+body"]
BODY_STEPS = 2  # full setting: the body is the median of the profile within 2 steps of the gap's middle
SRGB_TO_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
WHITE_D65 = np.array([0.9505, 1.0, 1.089])


def lab_image(image):
    """CIE Lab of every pixel (sRGB, D65 white), divided by 100 so that L runs from 0 to 1."""
    rgb = np.asarray(image, dtype=float) / 255
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ SRGB_TO_XYZ.T / WHITE_D65
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])],
                    axis=-1) / 100


def combine(measure, cone_band, lab_band, lab_body):
    return {"cone": cone_band, "lab": lab_band, "relative": lab_band - lab_body,
            "lab+body": np.concatenate([lab_band, lab_body])}[measure]


def outline_features(image, outlines):
    """{measure: one vector per band}, bands in the given order (along the resistor)."""
    cone, lab = hsv_cone(image), lab_image(image)
    centres = [np.mean(points, axis=0) for points in outlines]
    features = {measure: [] for measure in MEASURES}
    for index, points in enumerate(outlines):
        bodies = []
        for neighbour in (index - 1, index + 1):
            if 0 <= neighbour < len(outlines):
                shift = (centres[neighbour] - centres[index]) / 2  # the same box, moved halfway to the neighbour
                bodies.append(band_colour(lab, [(x + shift[0], y + shift[1]) for x, y in points]))
        lab_body = np.mean(bodies, axis=0)
        for measure in MEASURES:
            features[measure].append(combine(measure, band_colour(cone, points), band_colour(lab, points), lab_body))
    return features


def profile_features(cone_profile, lab_profile, bands):
    """Same measures for the bands cut from a profile: (position, length, colour) in profile steps."""
    positions = [position for position, _, _ in bands]
    features = {measure: [] for measure in MEASURES}
    for index, (position, length, cone_band) in enumerate(bands):
        steps = np.arange(int(position - length / 2), int(position + length / 2) + 1).clip(0, len(lab_profile) - 1)
        bodies = []
        for neighbour in (index - 1, index + 1):
            if 0 <= neighbour < len(bands):
                middle = int((position + positions[neighbour]) / 2)
                bodies.append(np.median(lab_profile[max(0, middle - BODY_STEPS):middle + BODY_STEPS + 1], axis=0))
        lab_body = np.mean(bodies, axis=0)
        for measure in MEASURES:
            features[measure].append(combine(measure, cone_band, np.median(lab_profile[steps], axis=0), lab_body))
    return features


def read(costs, positions, cues, true_colours, true_value):
    reading = code_reading(costs, positions, cues, cost_unit=2)  # costs are -2 log
    value = decode(reading)
    return reading, value is not None and math.isclose(value, true_value)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        metadata = {row["id"]: row for row in csv.DictReader(csv_file)}
    cues = fit_reading_cues()

    # Colour models: training bands, true outlines, in reading order.
    train_features, train_colours = {measure: [] for measure in MEASURES}, []
    for image_id, bands in load_bands("train").items():
        image = Image.open(PROCESSED_DIR / "images" / "train" / f"{image_id}.jpg").convert("RGB")
        for measure, vectors in outline_features(image, [points for _, points in bands]).items():
            train_features[measure] += vectors
        train_colours += [colour for colour, _ in bands]
    models = {measure: fit_colour_models(np.array(vectors), train_colours)
              for measure, vectors in train_features.items()}

    resistor_score = fit_resistor_score()
    rows = {(setting, measure): [] for setting in ("outlines", "full") for measure in MEASURES}
    bands_right = {measure: 0 for measure in MEASURES}
    band_total = 0
    for image_id, bands in load_bands(EVALUATION_SPLIT).items():
        image = Image.open(PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg").convert("RGB")
        true_colours = [colour for colour, _ in bands]
        true_value = float(metadata[image_id]["value_ohms"])
        # Outlines: the decoder sees the outlines and colour costs, never the true order.
        order, positions = along_axis([points for _, points in bands])
        features = outline_features(image, [bands[index][1] for index in order])
        band_total += len(bands)
        for measure in MEASURES:
            costs = colour_costs(models[measure], np.array(features[measure]))
            bands_right[measure] += sum(COLOURS[column] == true_colours[index]
                                        for column, index in zip(costs.argmin(axis=1), order))
            reading, exact = read(costs, positions, cues, true_colours, true_value)
            rows[("outlines", measure)].append({"id": image_id, "resistor": metadata[image_id]["resistor"],
                                                "true_colours": " ".join(true_colours),
                                                "read_colours": " ".join(reading), "exact_value": exact})
        # Full: M0's resistor, axis and bands, then the measures on the profiles.
        resistor = find_resistor(image, resistor_score)
        cut = cut_bands(colour_profile(hsv_cone(image), *resistor)) if resistor else []
        if len(cut) >= 3:
            features = profile_features(colour_profile(hsv_cone(image), *resistor),
                                        colour_profile(lab_image(image), *resistor), cut)
        for measure in MEASURES:
            reading, exact = [], False
            if len(cut) >= 3:
                costs = colour_costs(models[measure], np.array(features[measure]))
                reading, exact = read(costs, [position for position, _, _ in cut], cues, true_colours, true_value)
            rows[("full", measure)].append({"id": image_id, "resistor": metadata[image_id]["resistor"],
                                            "true_colours": " ".join(true_colours),
                                            "read_colours": " ".join(reading), "exact_value": exact,
                                            "band_count_right": len(cut) == len(true_colours)})

    for (setting, measure), setting_rows in rows.items():
        name = measure.replace("+", "_")
        with open(OUTPUT_DIR / f"predictions_{EVALUATION_SPLIT}_{setting}_{name}.csv", "w", newline="",
                  encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(setting_rows[0].keys()))
            writer.writeheader()
            writer.writerows(setting_rows)
    count = len(rows[("outlines", "cone")])
    summary = ["M0b: M0 with other colour measures (12 Gaussians fitted on the training bands), decoder with cues.",
               f"Scored on: {EVALUATION_SPLIT}, {count} images, {band_total} bands. "
               "The measure is chosen on validation; the test split is never read.", "",
               f"{'measure':<10} {'bands right (outlines)':>24} {'exact value, outlines':>23} {'exact value, full':>19}"]
    for measure in MEASURES:
        outlines = sum(row["exact_value"] for row in rows[("outlines", measure)])
        full = sum(row["exact_value"] for row in rows[("full", measure)])
        summary.append(f"{measure:<10} {bands_right[measure]:>12} / {band_total} ({100 * bands_right[measure] / band_total:4.1f} %)"
                       f" {outlines:>13} / {count} {full:>13} / {count}")
    summary.append("")
    resistor_of = {image_id: row["resistor"] for image_id, row in metadata.items()}
    for setting in ("outlines", "full"):
        reference = {row["id"]: int(row["exact_value"]) for row in rows[(setting, "cone")]}
        for measure in MEASURES[1:]:
            new = {row["id"]: int(row["exact_value"]) for row in rows[(setting, measure)]}
            low, high = paired_difference_interval(reference, new, resistor_of)
            summary.append(f"{setting:<8} {measure:<9} vs cone: +{sum(new[i] > reference[i] for i in new)} / "
                           f"-{sum(new[i] < reference[i] for i in new)} images, 95 % interval over resistors "
                           f"{100 * low:+.1f} to {100 * high:+.1f} points")
    text = "\n".join(summary)
    (OUTPUT_DIR / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
