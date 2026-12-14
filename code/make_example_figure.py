"""Three validation photos for the report: a right reading, an error the chosen reader corrects,
and an error that remains.

Top row, for each photo: the crop around its bands, with the boxes M1 keeps for the chosen reader
(threshold, then band repair, as in yolo_read.py --cues --repair), each with its colour and
score; the true colours, the reading of the old decoder and the reading of the chosen
reader (direction cues + band repair). The network runs once per photo on the CPU; the
reading is checked against the prediction files of yolo_read.py.
Bottom row: where M1 looks, with Ultralytics' built-in class activation map (LayerCAM,
predict(visualize=True), same confidence threshold), on the same crop.
Validation only; the test split is never read.

Run from the project root:
  .venv/bin/python code/make_example_figure.py outputs/jetson_runs/m1_b8_seed0/weights/best.pt
Output: outputs/jaymarks/analysis/m1_examples.pdf (Jaymarks photos, CC BY 4.0)
"""

import argparse
import csv
import tempfile
from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from ultralytics import YOLO

from hsv_baseline import COLOURS, EVALUATION_SPLIT, IMAGE_SIZE, PROCESSED_DIR, fit_reading_cues, load_bands
from yolo_read import CONFIDENCE, candidate_boxes, read_image, repair_bands, select_bands

RUN = Path("outputs/jaymarks/yolo/m1_b8_seed0")
OUTPUT = Path("outputs/jaymarks/analysis/m1_examples.pdf")
EXAMPLES = [("j0001", "right with both readers"),
            ("j0315", "read backwards, corrected"),
            ("j1113", "white band missed, still wrong")]
MARGIN = 60  # pixels kept around the bands


def readings(path):
    with open(path, encoding="utf-8") as csv_file:
        return {row["id"]: row for row in csv.DictReader(csv_file)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("weights", type=Path, help="best.pt of M1 (seed 0)")
    args = parser.parse_args()
    figure_style.apply()
    network = YOLO(str(args.weights)).model.float().eval()
    cues = fit_reading_cues("both")
    old = readings(RUN / "predictions_val.csv")
    chosen = readings(RUN / "predictions_val_cues_repair.csv")
    with open(PROCESSED_DIR / "metadata.csv", encoding="utf-8") as csv_file:
        values = {row["id"]: float(row["value_ohms"]) for row in csv.DictReader(csv_file)}
    bands_of = load_bands(EVALUATION_SPLIT)

    with tempfile.TemporaryDirectory() as folder:  # Ultralytics writes one <id>_cam.jpg per photo
        YOLO(str(args.weights)).predict([PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg"
                                         for image_id, _ in EXAMPLES], visualize=True, conf=CONFIDENCE,
                                        project=folder, name="cam", verbose=False)
        maps = {image_id: Image.open(Path(folder) / "cam" / f"{image_id}_cam.jpg").convert("RGB").copy()
                for image_id, _ in EXAMPLES}

    figure, axes = plt.subplots(2, len(EXAMPLES), figsize=(7.16, 3.9))
    for axis, cam_axis, (image_id, label) in zip(axes[0], axes[1], EXAMPLES):
        image = Image.open(PROCESSED_DIR / "images" / EVALUATION_SPLIT / f"{image_id}.jpg").convert("RGB")
        all_boxes, all_scores = candidate_boxes(network, image)
        boxes, scores = repair_bands(*select_bands(all_boxes, all_scores), all_boxes, all_scores)
        result, _ = read_image(boxes, scores, bands_of[image_id], values[image_id], cues)
        if result["read_colours"] != chosen[image_id]["read_colours"]:  # same model, same rules
            raise SystemExit(f"{image_id}: {result['read_colours']} differs from the prediction file")

        drawing = image.copy()
        draw = ImageDraw.Draw(drawing)
        for (x1, y1, x2, y2), band_scores in zip(boxes.tolist(), scores):
            draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 255), width=2)
            draw.text((x1, y1 - 11), f"{COLOURS[int(band_scores.argmax())]} {float(band_scores.max()):.2f}",
                      fill=(255, 255, 0))
        points = [point for _, outline in bands_of[image_id] for point in outline]
        xs = [x * IMAGE_SIZE for x, _ in points] + [value for box in boxes.tolist() for value in box[0::2]]
        ys = [y * IMAGE_SIZE for _, y in points] + [value for box in boxes.tolist() for value in box[1::2]]
        crop = (max(0, min(xs) - MARGIN), max(0, min(ys) - MARGIN),
                min(IMAGE_SIZE, max(xs) + MARGIN), min(IMAGE_SIZE, max(ys) + MARGIN))
        axis.imshow(drawing.crop(tuple(int(value) for value in crop)))
        axis.axis("off")
        cam_axis.imshow(maps[image_id].crop(tuple(int(value) for value in crop)))
        cam_axis.axis("off")
        axis.set_title(f"{image_id}: {label}\ntrue: {old[image_id]['true_colours']}\n"
                       f"initial decoder: {old[image_id]['read_colours'] or '-'}\n"
                       f"final pipeline: {chosen[image_id]['read_colours'] or '-'}", fontsize=6)
    figure.tight_layout()
    figure.savefig(OUTPUT, dpi=200)
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
