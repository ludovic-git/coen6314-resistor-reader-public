# COEN 6314 – Reading resistor colour codes, from a PC to a Jetson Orin Nano

Individual project (proposal 6, approved on October 7, 2026), final report of December 13, 2026.
The project reads the value of through-hole resistors from their colour bands. It compares a classical
HSV pipeline (M0) with YOLO band detectors (M1, M2, M2s, M3), trained and deployed on an NVIDIA Jetson
Orin Nano with TensorRT, and measures what reduced precision (FP16, INT8) and the change of camera cost.

- Final report: `report/report_final.pdf`. Technical annex on the headless Jetson set-up and operation:
  `report/jetson_headless_note.pdf`.
- This repository holds the code needed to run the project (data preparation, M0, training, reading,
  deployment on the Jetson, photo bench) and its results. The figures of the report are given as images
  (`outputs/`, list in [Figures](#2-figures-of-the-report)); the scripts that only draw figures or build the
  report are kept in my private development repository.
- Code comments: I first wrote most of them in French. For this submission they were translated into English and
  rewritten with an AI assistant, and the references to my internal working notes were removed; the files whose
  comments were translated say so in their first lines. The user interface of the capture tools stays in French.

## Three ways to check the work

| Goal | What you need | Section |
|---|---|---|
| Check every test number without running a model | this repository only (Python, no GPU) | [1](#1-check-the-test-numbers) |
| See where each figure of the report is | this repository only | [2](#2-figures-of-the-report) |
| Reproduce the data, the training and the deployment | this repository (exports and photos included), a Jetson | [3](#3-reproduce-the-pipeline) |

## Set-up

Linux, Python 3.13, from the project root:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# YOLO part (CPU on the PC): see the header of requirements-yolo.txt for the exact torch command
.venv/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-yolo.txt
# capture tools (only to take new photos on the bench)
.venv/bin/python -m pip install -r requirements-capture.txt
```

This one venv runs every PC script. Exceptions: `ble_shutter.py` uses the system's dbus bindings
(`/usr/bin/python3`), and the TensorRT scripts (`jetson_*.py`) run on the Jetson, in its own venv.

The Jetson set-up (JetPack 7.2.1, CUDA 13, TensorRT 10.16, PyTorch cu130 wheels) is given in
`requirements-yolo.txt` and in the technical note. Every training run writes its software versions
to `versions.txt` in its run folder.

## 1. Check the test numbers

The test splits were read **once**, after every choice was frozen. The per-photo
predictions of that reading are in the repository, so the test numbers can be recomputed without
re-running any model. Their analysis (intervals over resistors, per camera and light, paired comparisons)
is in `outputs/final_figures/test_results.txt`. Each count is the number of rows whose `exact_value` is
`True`, for example:

```bash
.venv/bin/python -c "import csv; r=list(csv.DictReader(open('outputs/jaymarks/yolo/m2s_b4_seed0/predictions_test_own_cues_repair.csv'))); print(sum(x['exact_value']=='True' for x in r if x['id'].endswith('iphone')), 'of', sum(x['id'].endswith('iphone') for x in r))"
```

The files:

| Reader | Jaymarks test (190 photos) | Own test (360 photos, both cameras) |
|---|---|---|
| M0 (HSV) | `outputs/jaymarks/hsv_baseline/full_predictions_test_cues_repair.csv` | `.../full_predictions_test_own_cues_repair.csv` |
| M1 | `outputs/jaymarks/yolo/m1_b8_seed0/predictions_test_cues_repair.csv` | `.../predictions_test_own_cues_repair.csv` |
| Chosen model (M2s), PC | `outputs/jaymarks/yolo/m2s_b4_seed0/predictions_test_cues_repair.csv` | `.../predictions_test_own_cues_repair.csv` |
| Chosen model, Jetson TensorRT | `outputs/jaymarks/yolo/m2s_b4_seed0/tensorrt/predictions_test_640_fp{32,16}.csv` | `.../predictions_test_own_640_fp{32,16}.csv` |

Expected: chosen model 182/190 on Jaymarks, 75/180 phone and 15/180 Jetson photos on the own test;
on the same pieces, 11 pairs right on both cameras, 64 on the phone only, 4 on the Jetson only.

The validation numbers come from the same kind of files (`predictions_val*.csv`, `summary*.txt`) in
each run folder of `outputs/jaymarks/yolo/`. **Do not re-run the `--test` readings**: the test is read once.

## 2. Figures of the report

Every figure of the report is in the repository as the image the report includes, next to the text file
of its numbers when there is one (`.txt`, same name):

- `outputs/final_figures/`: the final figures (classes, band sizes, camera samples, progression, band
  confusions, INT8 builds, deployment trade-off, where the reading is lost, corrections, validation and test
  results, paired cameras, own representations);
- `outputs/jaymarks/analysis/`: colour analysis, F1 per colour, bands found, feature spaces, INT8 changes,
  learning rate and curves, M1 examples and errors, reading gaps;
- `outputs/jaymarks/yolo/m1_b8_seed0/`: first-layer filters and training curves of M1;
- `outputs/personal/analysis/`: own bands over the Jaymarks bands, the 12 own validation pairs;
- `outputs/photos/bench.jpg`: the photo bench.

## 3. Reproduce the pipeline

### Data

| Dataset | Licence | How to get it | Role |
|---|---|---|---|
| Jaymarks Workspace, *Resistor and Band Detection*, version 2 (2026-04-18) | CC BY 4.0 | Roboflow Universe: fork the dataset and export it in YOLOv8 format with **"Fit (black edges)" 640×640 and no augmentation**. The export used is included unchanged: `data/raw/Resistor and Band Detection.v1i.yolov8.zip` (SHA-256 `8ac0352d0991a8de1f1f09149abe11140731b38a40dbf0e2c1026814873824dd`). Page: https://universe.roboflow.com/jaymarks-workspace/resistor-and-band-detection-cloe1 | main public dataset |
| resister, *resistor color detection*, version 3 (2022) | CC BY 4.0 | Roboflow Universe, same export, Fit black edges 432; included unchanged: `data/raw/resistor color detection.v1i.yolov8.zip` (SHA-256 `6196b2957ea6145157e294900938fafbb55e75a24c580937186b48ac5e641ac6`) | audited, then rejected (report §III-A) |
| Own photos: 43 references, 516 photos, phone + Jetson camera | own work, CC BY 4.0 | the 640 × 640 copies that every model reads are included: `data/processed/own_photos/` (train and val, with the band labels checked by hand) and `data/processed/own_test/` (test, 360 photos). The full-size originals (1.7 GB) are not included; the SHA-256 of every original is in `data/raw/own_photos/*/manifest.csv` (the Jetson's network address is replaced by `JETSON_IP` in its `source` column) and the 640 copies are listed in `640/copies.csv` | camera study, M2/M3 training, own test |
| Background textures of the photo bench | CC0 (Poly Haven) | list and authors in `data/backgrounds/sources.csv` | backgrounds only |

Captures of the dataset pages (licence, version, preprocessing) are in `data/sources/`. Raw data in
`data/raw/` are never modified: every correction is a line of a CSV in `data/corrections/`, applied by
the code. The full-size own photos can be shared on request; their fingerprints make any change detectable.
`data/processed/jaymarks/images` and `labels` are not included: `code/clean_and_split_jaymarks.py` rebuilds
them from the export. `code/make_own_augmented.py` rebuilds the augmented own photos used by M3.

### Public data: audit, cleaning, split

```bash
.venv/bin/python code/check_filename_values.py      # uses the audit outputs included in outputs/jaymarks/audit/
.venv/bin/python code/compare_blind_review.py       # blind review, done by hand on a page of the photos
.venv/bin/python code/clean_and_split_jaymarks.py   # -> data/processed/jaymarks/ (split by resistor, seed 2029)
.venv/bin/python code/make_report_tables.py
```

### M0, the classical baseline (validation)

```bash
.venv/bin/python code/hsv_baseline.py                  # colour step, true band outlines
.venv/bin/python code/hsv_find_bands.py --cues --repair  # full pipeline, no labels (main reading)
.venv/bin/python code/hsv_relative.py                  # M0b
```

### Networks (on the Jetson)

On the Jetson the project lives in `~/coen6314` (code and `data/processed/`, never the test split during
development). Every run goes through the memory guard, inside `tmux`:

```bash
G="code/jetson_memory_guard.sh .venv/bin/python code/train_yolo.py --workers 1"
$G --name m1_b8_seed0 --batch 8 --seed 0                                    # M1 (seeds 0, 1, 2)
$G --own --name m2_seed0 --seed 0                                           # M2 (seeds 0, 1, 2; ablations in code/jetson_m2_queue.sh)
$G --own --name m2s_b4_seed0 --model yolo26s.pt --batch 4 --seed 0          # M2s, the chosen model
$G --name m2s_b4_seed0 --resume                                             # it was stopped at epoch 143 and resumed
```

M3 (`code/jetson_m3_queue.sh`) uses the augmented own photos of `code/make_own_augmented.py`. The own
train/val photos are prepared with `prelabel_own_photos.py`, checked by hand with `review_labels.py`,
then laid out by `make_own_dataset.py`. Copy the runs back with
`rsync -av <board>:~/coen6314/runs/ outputs/jetson_runs/`. Only two sets of weights are included:
M1 (`outputs/jetson_runs/m1_b8_seed0/weights/best.pt`) and the chosen model
(`outputs/jetson_runs/m2s_b4_seed0/weights/best.pt`); TensorRT engines are rebuilt on the board.

Provenance note: the `versions.txt` of `m2s_b4_seed0` says `model yolo26n.pt` because it was written
after the resume, when `--model` kept its default; the run is a YOLO26s (`args.yaml` of
`outputs/jetson_runs/m2s_b4_seed0_e143/`, and the `yaml_file` of its weights). `train_yolo.py` now reads
the architecture from the checkpoint on a resume.

### Reading the networks (PC, CPU)

```bash
.venv/bin/python code/yolo_read.py outputs/jetson_runs/m1_b8_seed0/weights/best.pt --cues --repair        # Jaymarks val
.venv/bin/python code/yolo_read.py outputs/jetson_runs/m2s_b4_seed0/weights/best.pt --cues --repair --own  # own val
```

`--cues --repair` is the main reading of the report. Results go to
`outputs/jaymarks/yolo/<run>/` (`summary*.txt`, `predictions*.csv`).

### Deployment (on the Jetson)

```bash
code/jetson_memory_guard.sh .venv/bin/python code/jetson_tensorrt.py runs/m1_b8_seed0         # FP32 vs FP16
code/jetson_memory_guard.sh .venv/bin/python code/jetson_resolution.py runs/m1_b8_seed0       # 480/320 px, INT8
code/jetson_memory_guard.sh .venv/bin/python code/jetson_time_precisions.py runs/m1_b8_seed0  # whole reading
bash code/jetson_final_queue.sh                                                                # chosen model
```

Power mode 25 W for every measurement, remote desktop closed. FP32 is true FP32 (TF32 disabled).
Times are those of a photo already in memory (camera excluded).

### Tables of the final report

```bash
.venv/bin/python code/make_report_tables.py
.venv/bin/python code/make_final_tables.py outputs/jaymarks/yolo/m1_b8_seed0
.venv/bin/python code/engine_table.py
```

They write the LaTeX tables of the report (`latex/images_and_graphs/plots/`) from the result files.

Scripts that rebuild a generated folder (`make_own_dataset.py`, `make_own_test.py`,
`make_own_augmented.py`, `clean_and_split_jaymarks.py`) delete their own output folder first; they never
touch `data/raw/`.

## Scripts

| Step | Scripts |
|---|---|
| Data cleaning | `band_labels.py`, `check_filename_values.py`, `compare_blind_review.py`, `clean_and_split_jaymarks.py` |
| M0 / M0b / H1 | `hsv_baseline.py`, `hsv_find_bands.py`, `hsv_relative.py`, `hybrid_read.py`, `time_m0.py` |
| Networks | `train_yolo.py`, `yolo_read.py` (shared decoder of `hsv_baseline.py`), `compare_post_processing.py`, `results_io.py` (shared result helpers), `time_m1_pc.py` |
| Jetson | `jetson_memory_guard.sh`, `jetson_tensorrt.py`, `jetson_resolution.py`, `jetson_time_precisions.py`, `jetson_time_post.py`, `jetson_features.py`, `jetson_int8_*.py`, `compare_calibration_caches.py`, `jetson_*_queue.sh`, `jetson_live.py` (live demo), `jetson_camera_calibration.py`, `jetson_focus.py`, `jetson_fan_sweep.sh` |
| Own photos | `resistor_catalog.csv`, `make_verification_sheet.py`, `make_verification_form.py`, `read_verification_form.py`, `fetch_backgrounds.py`, `capture_app.py`, `capture_session.py`, `iphone_shot.py`, `ble_shutter.py`, `letterbox.py`, `prelabel_own_photos.py`, `review_labels.py`, `make_own_dataset.py`, `make_own_augmented.py`, `make_own_test.py` |
| Camera gap analyses | `correction_factorial.py`, `crop_test.py`, `no_sharpen.py` |
| Report tables | `make_report_tables.py`, `make_final_tables.py`, `make_model_tables.py`, `engine_table.py` |

The capture tools (`capture_app.py`, `capture_session.py`, `iphone_shot.py`, `ble_shutter.py`) drive the
author's bench (phone over USB or Wi-Fi, Jetson over SSH); they document how the photos were taken and are
not needed to check the results.

## Tools, data and licences

| Item | Licence | Use |
|---|---|---|
| Jaymarks, *Resistor and Band Detection* | CC BY 4.0 | main dataset (credited in the report, changes listed in §III-A) |
| resister, *resistor color detection* | CC BY 4.0 | audited, not used for training |
| Poly Haven textures | CC0 | bench backgrounds |
| Ultralytics 8.4.224 (YOLO26n, YOLO26s) | AGPL-3.0 | training and inference |
| PyTorch, torchvision | BSD | computation |
| NumPy, SciPy, Pillow, OpenCV, ImageHash, PyYAML, ONNX | BSD / MIT / Apache-2.0 / HPND | scripts |
| NVIDIA JetPack, TensorRT | NVIDIA licence | deployment on the Jetson |

## Project rules

- The test splits are read once, at the end; every setting is chosen on validation.
- The split is grouped by physical resistor (Jaymarks) or by manufacturer reference (own photos).
- Raw data are never modified; each correction is a CSV line applied by the code.
- Augmentation on the training split only, hue within ±5° (the hue is the class).
- Intervals are bootstrapped over resistors or references, since the photos of one resistor are not
  independent.
- Every number of the report comes from a script (the figure scripts are kept in the private development repository;
  their numbers are in the `.txt` files next to the figures).
- The code was written with the help of AI assistants, with the instructor's permission; the author must
  understand and be able to explain every line (report, "Use of AI").
