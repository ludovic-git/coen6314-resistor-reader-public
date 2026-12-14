"""Pages to check by eye the findings of the audit before cleaning the data.

1. Near-duplicate groups: images whose perceptual hashes are at most
   DUPLICATE_MAX_DISTANCE bits apart, with their labels drawn on them.
2. The images with a band labelled "Blue", with the value their bands give if that band
   is blue (6) or violet (7). One image per near-duplicate group.
3. The cases that need a human decision: images that are not 3 colour bands + 1
   tolerance band, duplicate groups whose colour bands still differ, and images whose
   colours give a value that is not in the E24 series.

Pages 2 and 3 leave out the images that already have a decision in data/corrections/resistor_color_detection.csv,
so they show what remains to check. On every image the bands are numbered in reading
order (tolerance band last), the order used by the "band" column of data/corrections/resistor_color_detection.csv.

Needs the outputs of audit_dataset.py. Run from the project root:
  .venv/Scripts/python code/make_review_pages.py
Outputs (open the .html files in a browser):
  outputs/resistor_color_detection/review/duplicate_groups.csv
  outputs/resistor_color_detection/review/duplicates.html
  outputs/resistor_color_detection/review/blue_bands.html
  outputs/resistor_color_detection/review/to_check.html
"""

import base64
import csv
import html
import io
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from band_labels import first_two_in_e24, is_tolerance, order_bands, read_bands, value_if_blue_is

ZIP_PATH = Path("data/raw/resistor color detection.v1i.yolov8.zip")
AUDIT_DIR = Path("outputs/resistor_color_detection/audit")
OUTPUT_DIR = Path("outputs/resistor_color_detection/review")
CORRECTIONS_PATH = Path("data/corrections/resistor_color_detection.csv")

# Chosen by looking at outputs/audit/near_duplicates.png: up to 8 bits apart the pairs
# are the same photo; at 10 bits some pairs are different resistors.
DUPLICATE_MAX_DISTANCE = 8

# Outline colour of each class on the review pages (black bands get a white outline).
OUTLINE_COLOUR = {
    "Black": "white", "Brown": "saddlebrown", "Red": "red", "Orange": "orange",
    "Yellow": "yellow", "Green": "lime", "Blue": "cyan", "Side-Gold": "gold", "Side-Silver": "silver",
}

PAGE_STYLE = """
body { font-family: sans-serif; margin: 16px; background: #f4f4f4; }
section { background: white; margin: 12px 0; padding: 8px 12px; border-left: 6px solid #4a4; }
section.conflict { border-left-color: #d33; }
figure { display: inline-block; margin: 6px; vertical-align: top; }
figcaption { font-size: 13px; max-width: 432px; }
td, th { padding: 2px 10px; text-align: left; }
"""


def source_number(source_name):
    """resbody-180 -> 180, used to sort images in a natural order."""
    return int(re.search(r"\d+$", source_name).group())


def reading_text(ordered_bands):
    return " > ".join(name for name, _ in ordered_bands)


def draw_bands(image, ordered_bands):
    """Copy of the image with each band outlined and labelled with its reading position."""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for position, (name, points) in enumerate(ordered_bands, start=1):
        pixels = [(x * image.width, y * image.height) for x, y in points]
        draw.polygon(pixels, outline=OUTLINE_COLOUR[name], width=2)
        draw.text(pixels[0], f"{position} {name.replace('Side-', '')}", fill=OUTLINE_COLOUR[name])
    return image


def figure_tag(image, caption):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return (f'<figure><img src="data:image/jpeg;base64,{data}">'
            f"<figcaption>{caption}</figcaption></figure>")


def group_near_duplicates(pairs):
    """Join pairs that share an image into groups (A~B and B~C give the group A, B, C)."""
    neighbours = defaultdict(set)
    for image_a, image_b in pairs:
        neighbours[image_a].add(image_b)
        neighbours[image_b].add(image_a)
    groups = []
    already_grouped = set()
    for start in sorted(neighbours, key=source_number):
        if start in already_grouped:
            continue
        group = []
        to_visit = [start]
        already_grouped.add(start)
        while to_visit:
            image = to_visit.pop()
            group.append(image)
            for other in neighbours[image]:
                if other not in already_grouped:
                    already_grouped.add(other)
                    to_visit.append(other)
        groups.append(sorted(group, key=source_number))
    return groups


def write_page(path, title, body):
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{PAGE_STYLE}</style></head><body><h1>{html.escape(title)}</h1>{body}</body></html>")
    path.write_text(page, encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(AUDIT_DIR / "images.csv", encoding="utf-8") as csv_file:
        audit_row_of = {row["source_name"]: row for row in csv.DictReader(csv_file)}
    with open(AUDIT_DIR / "near_duplicates.csv", encoding="utf-8") as csv_file:
        duplicate_pairs = [(row["image_a"], row["image_b"]) for row in csv.DictReader(csv_file)
                           if int(row["distance"]) <= DUPLICATE_MAX_DISTANCE]
    action_of = {}  # image -> "relabel", "confirm" or "drop"
    if CORRECTIONS_PATH.exists():
        with open(CORRECTIONS_PATH, encoding="utf-8") as csv_file:
            action_of = {row["image"]: row["action"] for row in csv.DictReader(csv_file)}
    decided = set(action_of)

    all_images = sorted(audit_row_of, key=source_number)
    groups = group_near_duplicates(duplicate_pairs)
    group_of = {image: group for group in groups for image in group}

    def needs_check(name):
        """Not decided yet, and no copy of the same photo has been checked (relabelled or
        confirmed): a checked copy stands for its group. A dropped copy does not."""
        copies = group_of.get(name, [name])
        if any(action_of.get(copy) in ("relabel", "confirm") for copy in copies):
            return False
        undecided_copies = [copy for copy in copies if copy not in decided]
        return bool(undecided_copies) and undecided_copies[0] == name

    with zipfile.ZipFile(ZIP_PATH) as archive:
        class_names = yaml.safe_load(archive.read("data.yaml"))["names"]

        def paths_of(source_name):
            """Image and label paths of one source image inside the zip."""
            row = audit_row_of[source_name]
            image_path = f"{row['split']}/images/{row['file_name']}"
            label_path = image_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            return image_path, label_path

        def load_bands(source_name):
            """Bands of one image, in reading order."""
            _, label_path = paths_of(source_name)
            return order_bands(read_bands(archive.read(label_path).decode("utf-8"), class_names))

        def load(source_name):
            """Image, path in the zip and bands (in reading order) of one source image."""
            image_path, _ = paths_of(source_name)
            image = Image.open(io.BytesIO(archive.read(image_path))).convert("RGB")
            return image, image_path, load_bands(source_name)

        # --- 1. Near-duplicate groups ----------------------------------------------
        csv_rows = []
        sections = []
        conflict_count = 0
        cross_split_count = 0
        for group_number, group in enumerate(groups, start=1):
            loaded = {name: load(name) for name in group}
            band_sets = {tuple(sorted(name for name, _ in loaded[image][2])) for image in group}
            labels_differ = len(band_sets) > 1
            splits = {audit_row_of[image]["split"] for image in group}
            conflict_count += labels_differ
            cross_split_count += len(splits) > 1

            figures = []
            for image_name in group:
                image, image_path, bands = loaded[image_name]
                csv_rows.append({"group": group_number, "labels_differ": labels_differ,
                                 "split": audit_row_of[image_name]["split"],
                                 "source_name": image_name, "file_in_zip": image_path,
                                 "bands_in_reading_order": reading_text(bands)})
                caption = (f"<b>{image_name}</b> ({audit_row_of[image_name]['split']})<br>"
                           f"{html.escape(reading_text(bands))}<br><small>{html.escape(image_path)}</small>")
                figures.append(figure_tag(draw_bands(image, bands), caption))
            status = "labels differ" if labels_differ else "same labels"
            sections.append(f"<section class='{'conflict' if labels_differ else ''}'>"
                            f"<h3>Group {group_number}: {status}, splits: {', '.join(sorted(splits))}</h3>"
                            f"{''.join(figures)}</section>")

        with open(OUTPUT_DIR / "duplicate_groups.csv", "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        introduction = (f"<p>{len(groups)} groups (pHash distance ≤ {DUPLICATE_MAX_DISTANCE}), "
                        f"{len(csv_rows)} images. Labels differ inside {conflict_count} groups (red). "
                        f"{cross_split_count} groups are spread over two splits.</p>")
        write_page(OUTPUT_DIR / "duplicates.html", "Near-duplicate groups",
                   introduction + "".join(sections))

        # --- 2. Bands labelled Blue ------------------------------------------------
        # Only images that still need a check, one per near-duplicate group.
        blue_images = [name for name in all_images
                       if "Blue" in audit_row_of[name]["bands"].split("|") and needs_check(name)]

        reading_counts = Counter()
        sections = []
        for image_name in blue_images:
            image, image_path, bands = load(image_name)
            names = [name for name, _ in bands]
            reading_counts[reading_text(bands)] += 1
            other_copies = [other for other in group_of.get(image_name, []) if other != image_name]
            copies_note = f"<br>same photo as: {', '.join(other_copies)}" if other_copies else ""
            caption = (f"<b>{image_name}</b> ({audit_row_of[image_name]['split']})<br>"
                       f"{html.escape(reading_text(bands))}<br>"
                       f"if blue: {value_if_blue_is(names, 6)}<br>"
                       f"if violet: {value_if_blue_is(names, 7)}{copies_note}")
            sections.append(f"<section>{figure_tag(image, caption)}"
                            f"{figure_tag(draw_bands(image, bands), 'bands numbered in reading order')}"
                            f"</section>")

        table_rows = "".join(f"<tr><td>{html.escape(reading)}</td><td>{count}</td>"
                             f"<td>{value_if_blue_is(reading.split(' > '), 6)}</td>"
                             f"<td>{value_if_blue_is(reading.split(' > '), 7)}</td></tr>"
                             for reading, count in reading_counts.most_common())
        introduction = (f"<p>{len(blue_images)} images with a band labelled Blue, one per group of "
                        f"near-duplicates; images already decided in {CORRECTIONS_PATH} are left out. "
                        f"Reading order found from the band positions (tolerance band last):</p><table>"
                        f"<tr><th>reading order</th><th>images</th><th>if blue</th><th>if violet</th></tr>"
                        f"{table_rows}</table>")
        write_page(OUTPUT_DIR / "blue_bands.html", "Bands labelled Blue",
                   introduction + "".join(sections))

        # --- 3. Cases that need a human decision -------------------------------------
        # Gold and Silver are treated here as one tolerance band: their labels disagree
        # too often to be trusted (see duplicates.html).
        reading_of = {}
        for image_name in all_images:
            reading_of[image_name] = ["Tolerance" if is_tolerance(name) else name
                                      for name, _ in load_bands(image_name)]

        def is_normal(reading):
            """Three colour bands followed by one tolerance band."""
            return len(reading) == 4 and reading.count("Tolerance") == 1 and reading[-1] == "Tolerance"

        def shown(image_name):
            image, _, bands = load(image_name)
            caption = (f"<b>{image_name}</b> ({audit_row_of[image_name]['split']})<br>"
                       f"{html.escape(' > '.join(reading_of[image_name]))}")
            return figure_tag(draw_bands(image, bands), caption)

        abnormal = [name for name in all_images
                    if not is_normal(reading_of[name]) and needs_check(name)]

        still_differ = []
        for group in groups:
            if any(name in decided for name in group):
                continue
            kept = [name for name in group if is_normal(reading_of[name])]
            if len({tuple(reading_of[name]) for name in kept}) > 1:
                still_differ.append(kept)

        non_standard = defaultdict(list)  # first three bands -> images with that reading
        for name in all_images:
            reading = reading_of[name]
            if (is_normal(reading) and not first_two_in_e24(reading, blue_digit=7)
                    and needs_check(name)):
                non_standard[" > ".join(reading[:3])].append(name)

        part_a = "".join(shown(name) for name in abnormal)
        part_b = "".join(f"<section class='conflict'>{''.join(shown(name) for name in group)}</section>"
                         for group in still_differ)
        part_c = "".join(f"<section><h3>{html.escape(reading)}: {len(names)} images</h3>"
                         f"<p>{', '.join(names)}</p>{''.join(shown(name) for name in names)}</section>"
                         for reading, names in sorted(non_standard.items(), key=lambda item: -len(item[1])))
        non_standard_count = sum(len(names) for names in non_standard.values())
        body = (f"<p>{len(decided)} images already decided in {CORRECTIONS_PATH} are not shown.</p>"
                f"<h2>A. {len(abnormal)} images that are not 3 colour bands + 1 tolerance band</h2>{part_a}"
                f"<h2>B. {len(still_differ)} duplicate groups whose colour bands still differ</h2>"
                f"<p>Tolerance colour ignored, images of part A left out.</p>{part_b}"
                f"<h2>C. {non_standard_count} images whose value is not in the E24 series</h2>"
                f"<p>Blue counted as violet (7). Grouped by reading.</p>{part_c}")
        write_page(OUTPUT_DIR / "to_check.html", "Cases to check by eye", body)

    print(f"{len(groups)} duplicate groups, {len(csv_rows)} images, labels differ in {conflict_count}, "
          f"{cross_split_count} spread over two splits")
    print(f"Blue page: {len(blue_images)} images; readings: {dict(reading_counts)}")
    print(f"Still to check ({len(decided)} images already decided): {len(abnormal)} abnormal images, "
          f"{len(still_differ)} duplicate groups whose colours differ, {non_standard_count} images "
          f"with a non-E24 value ({len(non_standard)} readings)")
    for reading, names in sorted(non_standard.items(), key=lambda item: -len(item[1])):
        print(f"  {reading:<25} {', '.join(names)}")


if __name__ == "__main__":
    main()
