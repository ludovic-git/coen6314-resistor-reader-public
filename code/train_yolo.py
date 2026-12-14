"""Train the YOLO nano band detector with Ultralytics: M1 (Jaymarks only) or M2 (Jaymarks + own photos).

Each band is a box with one of 12 colour classes; the value is read afterwards by
sorting the bands along the resistor and decoding them (same decoder as the HSV baseline).

Choices:
  - augmentation on the training split only, drawn at random at each epoch (Ultralytics);
  - hue shift at most about +-5 deg (hsv_h = 5/360 = 0.014): the hue IS the class;
  - small saturation change, moderate brightness change (lighting), no strong colour change;
  - mild rotation, scale, translation and perspective (camera geometry); flips are allowed,
    because the band order is computed after detection, not learned;
  - mosaic kept (Ultralytics default): more background variety;
  - images letterboxed to 640, as prepared by clean_and_split_jaymarks.py.

The test split is never given to Ultralytics: the data file written here has no "test" entry,
so the test images cannot be read by mistake during training or validation.

Run from the project root (on the Jetson: ~/coen6314):
  .venv/bin/python code/train_yolo.py --epochs 2 --name trial     # short trial
  .venv/bin/python code/train_yolo.py --name m1_seed0              # full training
  .venv/bin/python code/train_yolo.py --name m1_seed0 --resume     # continue after a stop
Analyses, each changes one thing against M1:
  --train-share 0.25      learning curve: train on a share of the training RESISTORS (all their
                          photos), drawn with seed 0; the 25 % resistors are inside the 50 % ones
  --no-colour-augmentation / --no-flips   ablation of one augmentation
  --model yolo26s.pt      a larger network
M2: Jaymarks + the own train photos (data/processed/own_photos, make_own_dataset.py),
same settings as M1; the val is Jaymarks val + own val, so the best epoch sees both:
  --own                   add the own photos (train and val; the test photos are never there)
  --own-share 0.5         learning curve on the own photos: a share of the own train REFERENCES
                          (all their photos, seed 0), with all of Jaymarks
  --no-augmentation       no augmentation at all (colour, geometry, flips, mosaic): letterbox only
M3, aimed at the Jetson camera:
  --own-augmented         the own train photos of make_own_augmented.py (colour-gain copies, Jetson
                          x4 and iPhone x2, Jetson-like iPhone photos) instead of the own train photos
  --scale 0.6             scale augmentation +-60 % (M1: +-30 %): Jaymarks bands shrink to the Jetson size
  --model runs/m2_seed0/weights/best.pt   fine-tune from M2 (with --lr0 and a short --epochs)
  --model yolo26n-p2.yaml --transfer yolo26n.pt   a stride-4 head (P2), COCO weights where they fit
Learning rate and class weights:
  --lr0 0.00125           AdamW at this learning rate instead of optimizer=auto (which ignores lr0
                          and picks AdamW at 0.000625); with --epochs, the schedule length
  --cls-pw 0.5            weight of each colour in the classification loss = (1 / its number of
                          training boxes) ** cls-pw, scaled to a mean of 1 (0 = no weighting, M1)
On the Jetson, start it through code/jetson_memory_guard.sh (memory cap + watchdog).
Outputs:
  runs/<name>/   weights (best.pt, last.pt), args.yaml, results.csv, plots (Ultralytics)
  runs/<name>/versions.txt   Python, torch, CUDA and Ultralytics versions, GPU name
"""

import argparse
import csv
import platform
import random
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO

PROCESSED_DIR = Path("data/processed/jaymarks")
OWN_DIR = Path("data/processed/own_photos")
OWN_AUGMENTED_DIR = Path("data/processed/own_augmented")
RUNS_DIR = Path("runs")
CLASS_NAMES = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "grey",
               "white", "gold", "silver"]

AUGMENTATION = {
    "hsv_h": 0.014,      # hue +-5 deg at most
    "hsv_s": 0.15,       # saturation +-15 %
    "hsv_v": 0.3,        # brightness +-30 %
    "degrees": 10.0,     # rotation +-10 deg
    "translate": 0.1,
    "scale": 0.3,
    "shear": 0.0,
    "perspective": 0.0005,
    "fliplr": 0.5,
    "flipud": 0.5,
    "mosaic": 1.0,
    "mixup": 0.0,        # mixing two photos would blend band colours
}


def share_of_photos(processed_dir, share):
    """The training photos of a share of the training resistors (drawn with seed 0, nested shares)."""
    with open(processed_dir / "metadata.csv", encoding="utf-8") as csv_file:
        rows = [row for row in csv.DictReader(csv_file) if row["split"] == "train"]
    resistors = sorted({row["resistor"] for row in rows})
    random.Random(0).shuffle(resistors)  # same order for every share: the smaller shares are nested
    kept = set(resistors[:round(share * len(resistors))])
    paths = [str(next((processed_dir / "images" / "train").glob(f"{row['id']}.*")).resolve())
             for row in rows if row["resistor"] in kept]
    print(f"{processed_dir.name}: training on {len(kept)} / {len(resistors)} resistors, {len(paths)} photos")
    return paths


def training_list(paths, output_path):
    """A text file listing the training photos (Ultralytics reads it as the train set)."""
    output_path.write_text("\n".join(paths) + "\n", encoding="utf-8")
    return output_path


def write_data_file(processed_dir, output_path, train="images/train", val="images/val"):
    """A data file for Ultralytics with train and val only (no test), with an absolute path."""
    data = {"path": str(processed_dir.resolve()), "train": str(train),
            "val": val, "names": dict(enumerate(CLASS_NAMES))}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as yaml_file:
        yaml.safe_dump(data, yaml_file, sort_keys=False)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="run name, e.g. m1_seed0")
    parser.add_argument("--model", default="yolo26n.pt", help="pretrained weights (nano by default)")
    parser.add_argument("--train-share", type=float, default=1.0, help="share of the training resistors")
    parser.add_argument("--no-colour-augmentation", action="store_true", help="no hue, saturation or brightness change")
    parser.add_argument("--no-flips", action="store_true", help="no left-right or up-down flip")
    parser.add_argument("--no-augmentation", action="store_true", help="no augmentation at all")
    parser.add_argument("--own", action="store_true", help="M2: add the own train/val photos")
    parser.add_argument("--own-share", type=float, default=1.0, help="share of the own train references (with --own)")
    parser.add_argument("--own-augmented", action="store_true",
                        help="M3: own train photos from make_own_augmented.py (with --own)")
    parser.add_argument("--scale", type=float, default=None, help="scale augmentation (M1: 0.3)")
    parser.add_argument("--transfer", default=None, help="weights loaded into --model where the layers match")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=40, help="stop after N epochs without gain on val")
    # Batch 8: batch 16 filled the Jetson's memory. Ultralytics accumulates gradients up to a
    # nominal batch of 64, so the batch size changes the learning little.
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=None,
                        help="AdamW learning rate; default: optimizer=auto (AdamW at 0.000625)")
    parser.add_argument("--cls-pw", type=float, default=0.0,
                        help="class weighting power, 0 to 1: more weight to rare colours (0 = none, M1)")
    parser.add_argument("--seed", type=int, default=0)
    # 2 loader processes: with more, the Jetson's 7.4 GB (shared by CPU and GPU) filled up
    # and the training stalled on swap (trial of 2026-12-01).
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true",
                        help="continue runs/<name> from its last.pt, with the settings it was started with")
    args = parser.parse_args()

    run_dir = RUNS_DIR / args.name
    if args.resume:
        # Ultralytics reads the original settings back from the checkpoint; the number of loader
        # processes may be changed (it does not change the learning, only the memory used).
        YOLO(str(run_dir / "weights" / "last.pt")).train(resume=True, workers=args.workers)
    else:
        augmentation = dict(AUGMENTATION)
        if args.no_colour_augmentation:
            augmentation.update(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)
        if args.no_flips:
            augmentation.update(fliplr=0.0, flipud=0.0)
        if args.no_augmentation:
            augmentation = {key: 0.0 for key in AUGMENTATION}
        if args.scale is not None:
            augmentation["scale"] = args.scale
        if args.own:
            if args.own_augmented:  # every own training image written by make_own_augmented.py
                own = sorted(str(path.resolve()) for path in (OWN_AUGMENTED_DIR / "images" / "train").glob("*.png"))
                print(f"{OWN_AUGMENTED_DIR.name}: {len(own)} images")
            else:
                own = share_of_photos(OWN_DIR, args.own_share)
            paths = share_of_photos(PROCESSED_DIR, args.train_share) + own
            train = training_list(paths, RUNS_DIR / f"{args.name}_train.txt")
            val = [str((directory / "images" / "val").resolve()) for directory in (PROCESSED_DIR, OWN_DIR)]
            data_file = write_data_file(PROCESSED_DIR, RUNS_DIR / f"{args.name}_data.yaml", train.resolve(), val)
        elif args.train_share < 1:
            train = training_list(share_of_photos(PROCESSED_DIR, args.train_share), RUNS_DIR / f"{args.name}_train.txt")
            data_file = write_data_file(PROCESSED_DIR, RUNS_DIR / f"{args.name}_data.yaml", train.resolve())
        else:
            data_file = write_data_file(PROCESSED_DIR, RUNS_DIR / "data_train_val.yaml")
        optimizer = {}
        if args.lr0 is not None:
            # Same settings as optimizer=auto, except lr0: auto also sets beta1 to 0.9 and
            # starts the bias warm-up at 0, so both are copied here.
            optimizer = {"optimizer": "AdamW", "lr0": args.lr0, "momentum": 0.9, "warmup_bias_lr": 0.0}
        model = YOLO(args.model)
        if args.transfer:
            model.load(args.transfer)  # copies the weights of the layers that match (backbone, neck)
        model.train(data=str(data_file), imgsz=640, epochs=args.epochs, patience=args.patience,
                    batch=args.batch, seed=args.seed, deterministic=True, workers=args.workers,
                    project=str(RUNS_DIR.resolve()), name=args.name, exist_ok=False,
                    device=0 if torch.cuda.is_available() else "cpu", cls_pw=args.cls_pw, **augmentation, **optimizer)

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    # On a resume, --model keeps its default (yolo26n.pt) and args.yaml now points to last.pt, so the network
    # is read from the checkpoint itself (its yaml_file: yolo26n.yaml or yolo26s.yaml).
    model_name = args.model
    if args.resume:
        architecture = YOLO(str(run_dir / "weights" / "last.pt")).model.yaml.get("yaml_file", "unknown")
        model_name = f"{architecture} (resumed from weights/last.pt)"
    (run_dir / "versions.txt").write_text(
        f"python {platform.python_version()}\ntorch {torch.__version__} (CUDA {torch.version.cuda})\n"
        f"ultralytics {ultralytics.__version__}\ngpu {gpu}\nmodel {model_name}\n", encoding="utf-8")
    print("run saved in", run_dir)


if __name__ == "__main__":
    main()
