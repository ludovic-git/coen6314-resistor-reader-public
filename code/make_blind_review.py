"""Blind review page for the Jaymarks images whose band labels disagree with their file name.

The page shows neither the file name, nor the value, nor the labelled colours: only a
zoomed view of the resistor, and the same view with every band outlined in one neutral
colour and numbered along the resistor. The reviewer writes the colour of band 1, 2, 3...
A later step compares that reading with the label and with the file name:
  reading = file name  -> the label is wrong and is corrected
  reading = label      -> the file name is wrong for this photo
  neither, or unsure   -> the image is dropped

The images appear in a shuffled order (fixed seed) under neutral ids (B01, B02...), so
neighbouring images do not reveal which photos come from the same resistor.

Needs outputs/jaymarks/audit/value_check.csv (check_filename_values.py). Run from the project root:
  .venv/Scripts/python code/make_blind_review.py
Outputs:
  outputs/jaymarks/review/blind_review.html      the page to look at
  outputs/jaymarks/review/blind_review_key.csv   id -> image; open it only after the review
  data/corrections/jaymarks_blind_review.csv     one line per id, to fill in (a human record,
                                                 so it lives with the other corrections)
"""

import csv
import html
import io
import math
import random
import zipfile
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

from band_labels import order_bands, polygon_centre, read_bands
from make_review_pages import figure_tag, write_page

ZIP_PATH = Path("data/raw/Resistor and Band Detection.v1i.yolov8.zip")
AUDIT_DIR = Path("outputs/jaymarks/audit")
OUTPUT_DIR = Path("outputs/jaymarks/review")
ANSWERS_PATH = Path("data/corrections/jaymarks_blind_review.csv")

# A resistor with at least this many mismatching photos (out of 10) is suspect as a whole:
# its file name may be wrong, so all its photos are reviewed, the matching ones too.
SUSPECT_RESISTOR_MIN_MISMATCHES = 5
SHUFFLE_SEED = 2026
ZOOM_SIZE = 480  # pixels, longer side of the zoomed view
COLOUR_WORDS = "black, brown, red, orange, yellow, green, blue, violet, grey, white, gold, silver"


def zoom_on_bands(image, bands):
    """Crop around all the bands with a margin, then enlarge, so that thin bands are readable.

    Returns the enlarged crop and the band polygons in the pixel coordinates of that crop.
    """
    x_values = [x * image.width for _, points in bands for x, _ in points]
    y_values = [y * image.height for _, points in bands for _, y in points]
    margin = 0.5 * max(max(x_values) - min(x_values), max(y_values) - min(y_values))
    left = int(max(min(x_values) - margin, 0))
    top = int(max(min(y_values) - margin, 0))
    right = int(min(max(x_values) + margin, image.width))
    bottom = int(min(max(y_values) + margin, image.height))
    scale = ZOOM_SIZE / max(right - left, bottom - top)

    crop = image.crop((left, top, right, bottom))
    crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.LANCZOS)
    polygons = [[((x * image.width - left) * scale, (y * image.height - top) * scale) for x, y in points]
                for _, points in bands]
    return crop, polygons


def numbered_outlines(crop, polygons):
    """Copy of the crop with each band outlined in white and numbered beside the resistor.

    The number is placed off the resistor axis (perpendicular to the line from the first
    to the last band), so it never covers a neighbouring band.
    """
    image = crop.copy()
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    centres = [polygon_centre(polygon) for polygon in polygons]
    axis_x = centres[-1][0] - centres[0][0]
    axis_y = centres[-1][1] - centres[0][1]
    axis_length = math.hypot(axis_x, axis_y) or 1.0
    perpendicular = (-axis_y / axis_length, axis_x / axis_length)

    for number, (polygon, centre) in enumerate(zip(polygons, centres), start=1):
        draw.polygon(polygon, outline="white", width=2)
        band_length = max(math.dist(a, b) for a in polygon for b in polygon)
        offset = band_length / 2 + 18
        label_position = (centre[0] + perpendicular[0] * offset - 6, centre[1] + perpendicular[1] * offset - 11)
        draw.text(label_position, str(number), fill="white", font=font, stroke_width=3, stroke_fill="black")
    return image


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_DIR / "value_check.csv", encoding="utf-8") as csv_file:
        checks = list(csv.DictReader(csv_file))
    with open(AUDIT_DIR / "images.csv", encoding="utf-8") as csv_file:
        audit_row_of = {row["source_name"]: row for row in csv.DictReader(csv_file)}

    mismatches_per_resistor = Counter(check["resistor"] for check in checks if check["status"] != "exact match")
    suspect_resistors = {resistor for resistor, count in mismatches_per_resistor.items()
                         if count >= SUSPECT_RESISTOR_MIN_MISMATCHES}
    selected = [check["source_name"] for check in checks
                if check["status"] != "exact match" or check["resistor"] in suspect_resistors]
    random.Random(SHUFFLE_SEED).shuffle(selected)

    key_rows = []
    sections = []
    with zipfile.ZipFile(ZIP_PATH) as archive:
        class_names = yaml.safe_load(archive.read("data.yaml"))["names"]
        for number, source_name in enumerate(selected, start=1):
            review_id = f"B{number:02d}"
            row = audit_row_of[source_name]
            image_path = f"{row['split']}/images/{row['file_name']}"
            label_path = image_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            image = Image.open(io.BytesIO(archive.read(image_path))).convert("RGB")
            bands = order_bands(read_bands(archive.read(label_path).decode("utf-8"), class_names))

            crop, polygons = zoom_on_bands(image, bands)
            sections.append(f"<section><h3>{review_id}: {len(bands)} bands</h3>"
                            f"{figure_tag(crop, 'zoom')}"
                            f"{figure_tag(numbered_outlines(crop, polygons), 'bands numbered along the resistor')}"
                            f"</section>")
            key_rows.append({"review_id": review_id, "source_name": source_name,
                             "split": row["split"], "file_in_zip": image_path})

    with open(OUTPUT_DIR / "blind_review_key.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(key_rows[0].keys()))
        writer.writeheader()
        writer.writerows(key_rows)
    if not ANSWERS_PATH.exists():  # never overwrite answers already written
        with open(ANSWERS_PATH, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["review_id", "reading", "raw_answer", "comment"])
            writer.writerows([row["review_id"], "", "", ""] for row in key_rows)

    instructions = (f"<p>{len(key_rows)} images. For each id, write the colour of every band in the order "
                    f"of the numbers (1, 2, 3...), using: {html.escape(COLOUR_WORDS)}. "
                    f"Write <b>?</b> for a band you cannot read, <b>x</b> for an outline that is not a "
                    f"band, or <b>drop</b> if the image is unusable. "
                    f"Answers go in {ANSWERS_PATH} (or in the chat). "
                    f"Do not open blind_review_key.csv before the end.</p>")
    write_page(OUTPUT_DIR / "blind_review.html", "Blind review: band colours", instructions + "".join(sections))
    print(f"{len(key_rows)} images to review ({len(suspect_resistors)} suspect resistors reviewed in full: "
          f"{', '.join(sorted(suspect_resistors))})")


if __name__ == "__main__":
    main()
