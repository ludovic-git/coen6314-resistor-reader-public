"""Figures of the final report built from results already computed.

Every figure uses figure_style.py. Nothing is trained here; the networks are only run forward,
on validation photos (Jaymarks val and own val) and on the Jaymarks training photos for the
feature references. The test splits are never read: the final-results figure shows
validation only until the test is read once, with every choice frozen.

Figures (outputs/final_figures/):
  class_distribution.pdf  share of bands per colour: Jaymarks train, own train, own val
  band_size.pdf           band box size and band pitch per source, with the network strides
  camera_samples.pdf      a resistor as the network sees it: Jaymarks, phone, Jetson (same pixel scale)
  progression.pdf         M0 -> M0b -> H1 -> M1 with the same decoder, bootstrap intervals
  band_confusion.pdf      band confusion with missed bands: M1 on Jaymarks val, M2 on own phone / Jetson
  int8_builds.pdf         exact values of 19 INT8 engine builds, by precision of the layer-2 block
  deployment_tradeoff.pdf exact values against network and whole-reading time, and board power
  where_lost.pdf          where M2 loses the own photos (band, photo and light levels, oracle diagnostics)
  corrections.pdf         colour and size corrections without retraining (E0-E3)
  final_results.pdf       M1 / M2 (/ M3) on Jaymarks val, phone val and Jetson val, seeds and selection
  own_representations.pdf colour separability of the own val bands in each representation, M1 against M2
The numbers drawn are also written next to each figure (<figure>.txt).

Run from the project root (PC, CPU):
  .venv/bin/python code/make_final_figures.py            # every figure
  .venv/bin/python code/make_final_figures.py where_lost corrections   # some of them
Feature caches (forward passes only): outputs/final_figures/features/*.npz; delete them to recompute.
"""

import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.spatial.distance import cdist
from torchvision.ops import box_iou

import figure_style as fs
from analyse_own_photos import own_features, pitches
from feature_spaces import LAYER, discriminant_directions, network_features
from hsv_baseline import COLOURS, OWN_DIR, PROCESSED_DIR, colour_features, image_path, load_bands
from yolo_read import IMAGE_SIZE, MATCH_OVERLAP, candidate_boxes, repair_bands, select_bands, true_boxes

OUT = Path("outputs/final_figures")
YOLO_DIR = Path("outputs/jaymarks/yolo")
RUNS = Path("outputs/jetson_runs")
FACTORIAL = Path("outputs/personal/analysis/correction_factorial.csv")
BOOTSTRAP_DRAWS = 2000
# Runs of each model (seeds 0, 1, 2) and the run selected before any test reading (None: not chosen yet;
# M2 / M3 are chosen on validation after M3, then frozen).
MODEL_RUNS = {"M1": ["m1_b8_seed0", "m1_b8_seed1", "m1_b8_seed2"],
              "M2": ["m2_seed0", "m2_seed1", "m2_seed2"],
              "M3": ["m3_finetune", "m3_p2"],
              "M2s": ["m2s_b4_seed0", "m2s_long"]}
# Frozen rule applied on 2026-12-13: YOLO26s with own photos after 150 epochs wins (own val 12 / 24,
# Jaymarks val 187); below 10 / 12 phone and 4 / 12 Jetson, so one model per camera, and it is also the best on
# each camera (phone: 9 / 12, tie broken by Jaymarks val; Jetson: 3 / 12): the same run reads both.
SELECTED = {"M1": "m1_b8_seed0", "M2": None, "M3": None, "M2s": "m2s_b4_seed0"}
# Runs per position, left to right: M1, M2 seeds 0, 1, 2; M3 fine-tune, P2 head; M2s 150 epochs, then +21 (m2s_long).
LOG = []
FACTORIAL_ROWS = []


# --- helpers ---------------------------------------------------------------------------------
def read(path):
    with open(path, encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def yes(value):
    return value in (True, "True")


def bootstrap(rows, key="exact_value", group="resistor", seed=0):
    """95 % interval of the share of rows where key is true, resampling whole resistors."""
    by_group = defaultdict(list)
    for row in rows:
        by_group[row[group]].append(yes(row[key]))
    groups = list(by_group.values())
    generator = random.Random(seed)
    shares = sorted(sum(sum(g) for g in drawn) / sum(len(g) for g in drawn)
                    for drawn in ([generator.choice(groups) for _ in groups] for _ in range(BOOTSTRAP_DRAWS)))
    return shares[int(0.025 * BOOTSTRAP_DRAWS)], shares[int(0.975 * BOOTSTRAP_DRAWS) - 1]


def note(*lines):
    LOG.extend(lines)


def camera_of(image_id):
    return "phone" if image_id.endswith("iphone") else "Jetson"


def box_size(bands):
    boxes = true_boxes(bands).numpy()
    return np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))


# --- D1: class distribution ---------------------------------------------------------------------
def class_distribution():
    sets = {"Jaymarks train": load_bands("train"), "own train": load_bands("train", OWN_DIR),
            "own val": load_bands("val", OWN_DIR)}
    counts = {name: Counter(colour for bands in sets[name].values() for colour, _ in bands) for name in sets}
    figure, axis = plt.subplots(figsize=(fs.COLUMN, 2.6))
    styles = {"Jaymarks train": dict(color="black"), "own train": dict(color="#8c8c8c"),
              "own val": dict(color="white", edgecolor="black", linewidth=0.5)}
    height = 0.26
    for offset, name in zip((-height, 0, height), sets):
        total = sum(counts[name].values())
        shares = [100 * counts[name][colour] / total for colour in COLOURS]
        axis.barh(np.arange(len(COLOURS)) + offset, shares, height=height, label=f"{name.replace('own', 'custom')} ({total} bands)",
                  **styles[name])
    fs.colour_ticks(axis, COLOURS)
    axis.invert_yaxis()
    axis.set_xlabel("share of the bands of the set (%)")
    axis.legend(loc="center right", bbox_to_anchor=(1.0, 0.42))
    fs.save(figure, OUT / "class_distribution.pdf", width=fs.COLUMN)
    note("D1 bands per colour (Jaymarks train / own train / own val):",
         *[f"  {c:<7} {counts['Jaymarks train'][c]:>5} {counts['own train'][c]:>5} {counts['own val'][c]:>5}"
           for c in COLOURS], "")


# --- D5: band size and pitch ------------------------------------------------------------------
def band_size():
    jaymarks = load_bands("train")
    own = {**load_bands("train", OWN_DIR), **load_bands("val", OWN_DIR)}
    groups = {"Jaymarks": list(jaymarks.values()),
              "phone": [b for i, b in own.items() if camera_of(i) == "phone"],
              "Jetson": [b for i, b in own.items() if camera_of(i) == "Jetson"]}
    figure, axes = plt.subplots(1, 2, figsize=(fs.COLUMN, 1.75), sharey=False)
    lines = ["D5 band size and pitch in the 640 input (median, 10th percentile, bands):"]
    for axis, (title, measure, top) in zip(axes, (("band box, $\\sqrt{w h}$ (px)", box_size, 100),
                                                  ("band pitch (px)", pitches, 70))):
        edges = np.linspace(0, top, 36)
        for name, photo_bands in groups.items():
            values = np.concatenate([measure(b) for b in photo_bands if len(b) > 1])
            axis.hist(np.clip(values, 0, top), bins=edges, density=True, histtype="step", linewidth=1.0,
                      color=fs.SOURCE_COLOURS[name], label=f"{fs.SOURCE_NAMES[name]}, median {np.median(values):.0f}")
            lines.append(f"  {title[:9]:<9} {name:<9} {np.median(values):5.1f} {np.percentile(values, 10):5.1f} "
                         f"({len(values)})")
        axis.set_xlabel(title)
        axis.set_yticks([])
        axis.set_xlim(0, top)
        axis.legend(loc="upper right", fontsize=5.5)
    for stride in (8, 4):
        axes[1].axvline(stride, color="#666666", linestyle=":", linewidth=0.7)
    handles, labels = axes[1].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#666666", linestyle=":", linewidth=0.7))
    labels.append("grid stride 8 (P2: 4)")
    axes[1].legend(handles, labels, loc="upper right", fontsize=5.5)
    axes[0].set_ylabel("share of bands")
    fs.panel_label(axes[0], "a")
    fs.panel_label(axes[1], "b")
    figure.tight_layout(w_pad=0.6)
    fs.save(figure, OUT / "band_size.pdf", width=fs.COLUMN)
    note(*lines, "")


# --- D4: camera samples -----------------------------------------------------------------------
def camera_samples(window=256):
    jaymarks_val = load_bands("val")
    jaymarks_id = next(i for i, b in jaymarks_val.items() if len(b) == 4 and b[-1][0] == "gold")
    own_val = load_bands("val", OWN_DIR)
    samples = [("Jaymarks (val)", "val", jaymarks_id, PROCESSED_DIR, jaymarks_val[jaymarks_id]),
               ("iPhone, R016, 5000 K", "val", "R016_a_5000K_iphone", OWN_DIR, own_val["R016_a_5000K_iphone"]),
               ("IMX219, R016, 5000 K", "val", "R016_a_5000K_jetson", OWN_DIR, own_val["R016_a_5000K_jetson"])]
    figure, axes = plt.subplots(1, 3, figsize=(fs.FULL, 2.55))
    for axis, (title, split, image_id, folder, bands), letter in zip(axes, samples, "abc"):
        image = np.asarray(Image.open(image_path(split, image_id, folder)).convert("RGB"))
        boxes = true_boxes(bands).numpy()
        cx, cy = (boxes[:, 0] + boxes[:, 2]).mean() / 2, (boxes[:, 1] + boxes[:, 3]).mean() / 2
        left = int(np.clip(cx - window / 2, 0, IMAGE_SIZE - window))
        top = int(np.clip(cy - window / 2, 0, IMAGE_SIZE - window))
        axis.imshow(image[top:top + window, left:left + window], interpolation="nearest",
                    extent=(left, left + window, top + window, top))
        for grid in range((left // 8 + 1) * 8, left + window, 8):
            axis.axvline(grid, color="white", linewidth=0.25, alpha=0.35)
        for grid in range((top // 8 + 1) * 8, top + window, 8):
            axis.axhline(grid, color="white", linewidth=0.25, alpha=0.35)
        pitch = np.median(pitches(bands))
        axis.set_title(f"({letter}) {title}: band pitch {pitch:.0f} px", fontsize=7)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.tight_layout(w_pad=0.5)
    fs.save(figure, OUT / "camera_samples.pdf", width=fs.FULL)
    note(f"D4 samples: {jaymarks_id}, R016_a_5000K_iphone, R016_a_5000K_jetson; {window} x {window} px of the 640 input", "")


# --- L2: progression M0 -> M1 -------------------------------------------------------------------
def progression():
    hsv, rel, hyb = Path("outputs/jaymarks/hsv_baseline"), Path("outputs/jaymarks/hsv_relative"), Path("outputs/jaymarks/hybrid")
    readings = [  # (label, model, files of the runs, oracle)
        ("M0: HSV bands and colours", "M0", [hsv / "full_predictions_val_cues.csv"], False),
        ("M0b: HSV bands, Lab colours", "M0b", [rel / "predictions_val_full_lab_body.csv"], False),
        ("H1: YOLO boxes, HSV colours", "H1", [hyb / "predictions_val_cues.csv"], False),
        ("M1: YOLO boxes and colours", "M1", [YOLO_DIR / r / "predictions_val_cues.csv" for r in MODEL_RUNS["M1"]], False),
        ("M1 + band repair (final)", "M1", [YOLO_DIR / r / "predictions_val_cues_repair.csv" for r in MODEL_RUNS["M1"]], False),
        ("true boxes, HSV colours", "M0", [hsv / "predictions_val_cues.csv"], True),
        ("true boxes, Lab colours", "M0b", [rel / "predictions_val_outlines_lab_body.csv"], True),
    ]
    figure, axis = plt.subplots(figsize=(fs.COLUMN, 2.15))
    lines = ["L2 exact values on Jaymarks val (/190), direction cues; first file = selected or only run; "
             "95 % bootstrap interval over the 19 resistors:"]
    for row, (label, model, files, oracle) in enumerate(readings):
        rows = read(files[0])
        share = np.mean([yes(r["exact_value"]) for r in rows])
        low, high = bootstrap(rows)
        colour = fs.MODEL_COLOURS[model]
        axis.errorbar(100 * share, row, xerr=[[100 * (share - low)], [100 * (high - share)]], fmt="none",
                      ecolor=colour, elinewidth=0.8, capsize=1.5)
        axis.plot(100 * share, row, marker=fs.MODEL_MARKERS[model], markersize=5, linestyle="",
                  markerfacecolor="white" if oracle else colour, markeredgecolor=fs.SELECTED_EDGE if not oracle else colour,
                  markeredgewidth=0.6)
        for other in files[1:]:
            seed_share = np.mean([yes(r["exact_value"]) for r in read(other)])
            axis.plot(100 * seed_share, row + 0.22, marker=fs.MODEL_MARKERS[model], markersize=2.5, linestyle="",
                      color=colour)
        axis.text(101.5, row, f"{round(share * len(rows))}", va="center", fontsize=6)
        lines.append(f"  {label:<40} {round(share * len(rows)):>4} ({100 * low:.1f}-{100 * high:.1f} %)"
                     + (" seeds 1-2: " + ", ".join(str(sum(yes(r['exact_value']) for r in read(f))) for f in files[1:])
                        if len(files) > 1 else ""))
    axis.axhline(4.5, color="#999999", linewidth=0.5, linestyle="--")
    axis.text(1, 4.42, "oracle: true band boxes given", fontsize=5.5, color="#555555", va="bottom")
    axis.set_yticks(range(len(readings)), [label for label, *_ in readings])
    axis.invert_yaxis()
    axis.set_xlim(0, 108)
    axis.set_xlabel("exact values on Jaymarks val (% of 190)")
    fs.save(figure, OUT / "progression.pdf", width=fs.COLUMN)
    note(*lines, "")


# --- L4: band confusion with missed bands ---------------------------------------------------------
def confusion(weights, data_dir, keep=lambda image_id: True):
    from ultralytics import YOLO
    network = YOLO(str(weights)).model.float().eval()
    matrix = np.zeros((len(COLOURS), len(COLOURS) + 1), dtype=int)
    for image_id, bands in load_bands("val", data_dir).items():
        if not keep(image_id):
            continue
        image = Image.open(image_path("val", image_id, data_dir)).convert("RGB")
        all_boxes, all_scores = candidate_boxes(network, image)
        boxes, scores = repair_bands(*select_bands(all_boxes, all_scores), all_boxes, all_scores)
        overlaps = box_iou(true_boxes(bands), boxes) if len(boxes) else None
        for number, (colour, _) in enumerate(bands):
            if overlaps is not None and overlaps[number].max() > MATCH_OVERLAP:
                matrix[COLOURS.index(colour), int(scores[int(overlaps[number].argmax())].argmax())] += 1
            else:
                matrix[COLOURS.index(colour), -1] += 1
    return matrix


def band_confusion():
    panels = [("M1, Jaymarks val", confusion(RUNS / "m1_b8_seed0/weights/best.pt", PROCESSED_DIR)),
              ("M2, custom val, iPhone", confusion(RUNS / "m2_seed0/weights/best.pt", OWN_DIR, lambda i: i.endswith("iphone"))),
              ("M2, custom val, IMX219", confusion(RUNS / "m2_seed0/weights/best.pt", OWN_DIR, lambda i: i.endswith("jetson")))]
    rows_of = [[c for c, k in zip(COLOURS, m.sum(axis=1)) if k] for _, m in panels]
    figure, axes = plt.subplots(1, 3, figsize=(fs.FULL, 2.7),
                                gridspec_kw={"width_ratios": [1, 1, 1], "wspace": 0.55})
    lines = ["L4 band confusion (seed 0, main reading; rows labelled, columns named, last column missed):"]
    columns = COLOURS + ["missed"]
    for axis, (title, matrix), rows, letter in zip(axes, panels, rows_of, "abc"):
        sub = matrix[[COLOURS.index(c) for c in rows]]
        shares = sub / sub.sum(axis=1, keepdims=True)
        axis.imshow(shares, cmap="Greys", vmin=0, vmax=1, aspect="auto")
        for r in range(len(rows)):
            for c in range(len(columns)):
                if sub[r, c]:
                    axis.text(c, r, sub[r, c], ha="center", va="center", fontsize=5,
                              color="white" if shares[r, c] > 0.5 else "black")
        fs.colour_ticks(axis, rows, "y")
        fs.colour_ticks(axis, columns, "x")
        axis.add_patch(Rectangle((len(COLOURS) - 0.5, -0.5), 1, len(rows), fill=False, edgecolor="#D55E00", linewidth=0.8))
        axis.set_title(f"{title} ({sub.sum()} bands)", fontsize=7)
        axis.spines[:].set_visible(True)
        fs.panel_label(axis, letter, x=-0.05)
        lines.append(f"  {title}: " + "; ".join(f"{c} {sub[i, COLOURS.index(c)]}/{sub[i].sum()} right, missed {sub[i, -1]}"
                                               for i, c in enumerate(rows)))
    axes[0].set_ylabel("labelled colour")
    axes[1].set_xlabel("colour named by the network (last column: band missed)")
    fs.save(figure, OUT / "band_confusion.pdf", width=fs.FULL)
    note(*lines, "")


# --- P3: INT8 builds ------------------------------------------------------------------------------
def int8_builds():
    text = Path("outputs/jaymarks/yolo/m1_b8_seed0/int8_investigation/int8_check.txt").read_text(encoding="utf-8")
    builds = re.findall(r"^(\w+)\s+(.*?): exact value (\d+) / 190", text, flags=re.M)
    groups = {"as built by TensorRT": [], "layer-2 block forced to FP16": [], "layer-2 block forced to INT8": []}
    for name, description, exact in builds:
        key = ("layer-2 block forced to FP16" if "forced to FP16" in description
               else "layer-2 block forced to INT8" if "forced to INT8" in description else "as built by TensorRT")
        groups[key].append((name, int(exact)))
    figure, axis = plt.subplots(figsize=(fs.COLUMN, 1.45))
    generator = np.random.default_rng(0)
    lines = ["P3 INT8 engine builds at 640 px, exact values /190 (main reading):"]
    for row, (group, values) in enumerate(groups.items()):
        exacts = np.array([v for _, v in values])
        axis.scatter(exacts, row + generator.uniform(-0.18, 0.18, len(exacts)), s=11, marker="X",
                     color=fs.PRECISION_COLOURS["INT8"], edgecolors="white", linewidths=0.3, zorder=3)
        axis.text(193, row, f"n = {len(values)}", va="center", fontsize=6)
        lines.append(f"  {group:<30} " + ", ".join(f"{n} {v}" for n, v in values))
        if group.startswith("as built"):
            measured = dict(values)["A"]
            axis.annotate("engine measured\nfor the timings", (measured, row), xytext=(measured - 33, row - 0.45),
                          fontsize=5.5, arrowprops=dict(arrowstyle="-", linewidth=0.4, color="#555555"), va="center")
    axis.axvline(186, color=fs.PRECISION_COLOURS["FP16"], linewidth=0.8, linestyle="--")
    axis.text(185, 2.55, "FP16 and FP32: 186", ha="right", fontsize=5.5, color=fs.PRECISION_COLOURS["FP16"])
    axis.set_yticks(range(len(groups)), list(groups))
    axis.invert_yaxis()
    axis.set_ylim(2.7, -0.6)
    axis.set_xlim(105, 205)
    axis.set_xlabel("exact values on Jaymarks val (/190), INT8 at 640 px")
    fs.save(figure, OUT / "int8_builds.pdf", width=fs.COLUMN)
    note(*lines, "")


# --- P1: deployment trade-off ----------------------------------------------------------------------
def number(pattern, text):
    return float(re.search(pattern, text).group(1))


def deployment_tradeoff():
    yolo = YOLO_DIR / "m1_b8_seed0"
    resolution = (yolo / "tensorrt" / "resolution_summary.txt").read_text(encoding="utf-8")
    engines = [(int(size), precision, int(exact), float(network), float(power)) for size, precision, exact, _, _, network, power
               in re.findall(r"(\d+) px (\w+): exact value\s+(\d+) /\s+(\d+) of 190, right number of bands (\d+); "
                             r"network median\s+([\d.]+) ms .*?, ([\d.]+) W", resolution)]
    whole = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in re.finditer(
        r"(\w+): exact value \d+ / 190; whole reading median\s+([\d.]+) ms, p95\s+([\d.]+) ms",
        (yolo / "precision_timing" / "precision_timing.txt").read_text(encoding="utf-8"))}
    figure, (left, right) = plt.subplots(1, 2, figsize=(fs.FULL, 2.2), gridspec_kw={"width_ratios": [1.6, 1]})
    lines = ["P1 deployment (Jaymarks val /190, main reading): size, precision, exact, network median, "
             "whole median / p95, board power with the network alone"]
    for size, precision, exact, network, power in engines:
        colour, marker = fs.PRECISION_COLOURS[precision], fs.PRECISION_MARKERS[precision]
        msize = {640: 5.5, 480: 4.2, 320: 3.0}[size]
        left.plot(network, exact, marker=marker, markersize=msize, linestyle="", markerfacecolor="white",
                  markeredgecolor=colour, markeredgewidth=0.8)
        if size == 640 and precision in whole:
            median, p95 = whole[precision]
            left.plot([network, median], [exact, exact], color=colour, linewidth=0.5, linestyle=":")
            left.plot([median, p95], [exact, exact], color=colour, linewidth=1.2)
            left.plot(median, exact, marker=marker, markersize=msize, linestyle="", color=colour,
                      markeredgecolor="black", markeredgewidth=0.4)
        right.plot(power, exact, marker=marker, markersize=msize, linestyle="", color=colour,
                   markeredgecolor="black", markeredgewidth=0.4)
        right.annotate(f"{size}", (power, exact), xytext=(3, -2), textcoords="offset points", fontsize=5.5)
        lines.append(f"  Jetson {precision} {size}: {exact}, net {network}, whole "
                     f"{whole.get(precision) if size == 640 else 'p95 unavailable'}, {power} W")
    # PC and M0 references (whole reading)
    pc = next(yolo.glob("timing_*.txt")).read_text(encoding="utf-8")
    pc_exact = int(number(r"exact value (\d+) /", pc))
    pc_net, pc_med, pc_p95 = (number(r"network alone: median ([\d.]+) ms", pc), number(r"whole reading: median ([\d.]+) ms", pc),
                              number(r"whole reading: .*?p95 ([\d.]+) ms", pc))
    colour = fs.PRECISION_COLOURS["CPU"]
    left.plot(pc_net, pc_exact, marker="s", markersize=5, linestyle="", markerfacecolor="white", markeredgecolor=colour)
    left.plot([pc_med, pc_p95], [pc_exact, pc_exact], color=colour, linewidth=1.2)
    left.plot(pc_med, pc_exact, marker="s", markersize=5, linestyle="", color=colour, markeredgecolor="black", markeredgewidth=0.4)
    left.annotate("M1, PC CPU", (pc_p95, pc_exact), xytext=(4, 3), textcoords="offset points", fontsize=5.5)
    lines.append(f"  M1 PC CPU: {pc_exact}, net {pc_net}, whole {pc_med} / {pc_p95}")
    for path in sorted(Path("outputs/jaymarks/hsv_baseline").glob("timing_*.txt")):
        text = path.read_text(encoding="utf-8")
        machine = "Jetson CPU" if "aarch64" in text else "PC CPU"
        exact, median, p95 = int(number(r"exact value (\d+) /", text)), number(r"median ([\d.]+) ms", text), number(r"p95 ([\d.]+) ms", text)
        left.plot([median, p95], [exact, exact], color=fs.MODEL_COLOURS["M0"], linewidth=1.2)
        left.plot(median, exact, marker=fs.MODEL_MARKERS["M0"], markersize=4.5, linestyle="", color=fs.MODEL_COLOURS["M0"],
                  markeredgecolor="black", markeredgewidth=0.4)
        left.annotate(f"M0, {machine}", (median, exact), xytext=(-2, 5), textcoords="offset points", fontsize=5.5, ha="center")
        lines.append(f"  M0 {machine}: {exact}, whole {median} / {p95}")
    left.axvline(100, color="#999999", linestyle="--", linewidth=0.6)
    left.text(97, 120, "100 ms target", rotation=90, fontsize=5.5, color="#666666", ha="right")
    left.set_xscale("log")
    left.set_xticks([2, 5, 10, 20, 50, 100, 200, 500], ["2", "5", "10", "20", "50", "100", "200", "500"])
    left.minorticks_off()
    left.set_xlabel("time per photo (ms, log scale)")
    left.set_ylabel("exact values on Jaymarks val (/190)")
    right.set_xlabel("board power, network alone (W)")
    handles = [Line2D([], [], marker=fs.PRECISION_MARKERS[p], linestyle="", color=fs.PRECISION_COLOURS[p], label=f"Jetson {p}")
               for p in ("FP32", "FP16", "INT8")]
    handles += [Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor="#555555", label="inference only (median)"),
                Line2D([], [], marker="o", linestyle="-", linewidth=1.2, color="#555555", markeredgecolor="black",
                       label="total processing (median to p95)"),
                Line2D([], [], marker="o", linestyle="", color="#555555", markersize=5.5, label="marker size: 640 / 480 / 320 px")]
    left.legend(handles=handles, loc="center", fontsize=5.5, bbox_to_anchor=(0.42, 0.45))
    fs.panel_label(left, "a")
    fs.panel_label(right, "b")
    figure.tight_layout(w_pad=1.0)
    fs.save(figure, OUT / "deployment_tradeoff.pdf", width=fs.FULL)
    note(*lines, "  whole median-to-p95 intervals shown for the dedicated 640 px timing runs only", "")


# --- S1/S2: where the reading is lost ---------------------------------------------------------------
def factorial_rows(version, camera, models=("M2 seed 0", "M2 seed 1", "M2 seed 2"), light=None):
    if not FACTORIAL_ROWS:
        FACTORIAL_ROWS.extend(read(FACTORIAL))
    return [r for r in FACTORIAL_ROWS if r["version"] == version and camera_of(r["id"]) == camera
            and (r["model"] in models or r["model"] == "none") and (light is None or r["lighting"] == light)]


def shares(rows, measure, per_seed=True):
    """(share, numerator, denominator, per-seed shares) of one measure."""
    if measure == "found":
        num, den = sum(int(r["bands_found"]) for r in rows), sum(int(r["true_bands"]) for r in rows)
    elif measure == "colour":
        num, den = sum(int(r["colours_right"]) for r in rows), sum(int(r["bands_found"]) for r in rows)
    else:
        num, den = sum(yes(r[measure]) for r in rows), len(rows)
    seeds = []
    for model in sorted({r["model"] for r in rows} - {"none"}) if per_seed else []:
        seeds.append(shares([r for r in rows if r["model"] == model], measure, per_seed=False)[0])
    return (num / den if den else 0.0), num, den, seeds


def bar_rows(axis, items, cameras=("phone", "Jetson")):
    """Horizontal bars: items = [(label, {camera: (share, num, den, seeds)} or None, oracle)]."""
    height = 0.36
    for row, (label, values, oracle) in enumerate(items):
        for k, camera in enumerate(cameras):
            if values is None or camera not in values:
                continue
            share, num, den, seeds = values[camera]
            y = row + (k - 0.5) * height
            colour = fs.SOURCE_COLOURS[camera]
            axis.barh(y, 100 * share, height=height, color="white" if oracle else colour,
                      edgecolor=colour, hatch=fs.ORACLE_HATCH if oracle else None, linewidth=0.6)
            for seed_share in seeds:
                axis.plot(100 * seed_share, y, marker="o", markersize=1.8, color="black", linestyle="")
            axis.text(103, y, f"{num}/{den}", va="center", fontsize=6.2, color="#294d65" if camera == "phone" else "#973c16")
    axis.set_yticks(range(len(items)), [label for label, *_ in items])
    axis.invert_yaxis()
    axis.set_xlim(0, 130)
    axis.set_xticks([0, 25, 50, 75, 100])
    axis.axvline(100, color="#cccccc", linewidth=0.4, zorder=0)


def where_lost():
    def both(version, measure, light=None):
        return {camera: shares(factorial_rows(version, camera, light=light), measure) for camera in ("phone", "Jetson")}

    band_items = [("bands found (IoU > 0.5)", both("E0", "found"), False),
                  ("correct colour, found bands", both("E0", "colour"), False),
                  ("correct colour, true boxes", both("O2", "colour"), True),
                  ("M0b, true boxes", both("O4", "colour"), True),
                  ("M0b, refitted per camera", both("O5", "colour"), True)]
    photo_items = [("correct band count", both("E0", "band_count_right"), False),
                   ("exact value", both("E0", "exact_value"), False),
                   ("predicted boxes, true colours", both("O1", "exact_value"), True),
                   ("true boxes, predicted colours", both("O2", "exact_value"), True),
                   ("true boxes and colours", both("O3", "exact_value"), True)]
    light_items = []
    for light in ("2700K", "5000K"):
        light_items += [(f"{light[:4]} K: correct band count", both("E0", "band_count_right", light), False),
                        (f"{light[:4]} K: right colour, found", both("E0", "colour", light), False),
                        (f"{light[:4]} K: true colours", both("O1", "exact_value", light), True)]
    figure, axes = plt.subplots(1, 3, figsize=(fs.FULL, 2.4), gridspec_kw={"wspace": 1.2})
    for axis, items, title, letter in zip(axes, (band_items, photo_items, light_items),
                                          ("bands, 3 seeds", "photos, 3 seeds $\\times$ 12", "photos by light, 3 seeds $\\times$ 6"),
                                          "abc"):
        bar_rows(axis, items)
        axis.set_title(f"({letter}) {title}", fontsize=7)
        axis.set_xlabel("share (%)")
    handles = [Patch(facecolor=fs.SOURCE_COLOURS[c], edgecolor=fs.SOURCE_COLOURS[c], label="iPhone" if c == "phone" else "IMX219") for c in ("phone", "Jetson")]
    handles += [Patch(facecolor="white", edgecolor="#555555", hatch=fs.ORACLE_HATCH, label="oracle diagnostic (labels used)"),
                Line2D([], [], marker="o", markersize=2, color="black", linestyle="", label="one seed")]
    figure.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fs.save(figure, OUT / "where_lost.pdf", width=fs.FULL)
    note("S1/S2 where M2 loses the own val photos (M2 seeds 0-2; O3-O5 need no network):",
         *[f"  {label:<44} " + "  ".join(f"{c} {v[c][1]}/{v[c][2]}" for c in v)
           for label, v, _ in band_items + photo_items + light_items], "")


# --- S3: corrections without retraining ---------------------------------------------------------------
def corrections():
    versions = [("E0: photo as it is", "E0", False), ("E1: colour matrix", "E1", False), ("E1g: red/blue gains", "E1g", False),
                ("E2: enlarged (found bands)", "E2", False), ("E2o: enlarged (true bands)", "E2o", True),
                ("E3: colour matrix + enlarged", "E3", False)]
    figure, axes = plt.subplots(1, 3, figsize=(fs.FULL, 1.9), sharey=True, gridspec_kw={"wspace": 0.12})
    lines = ["S3 corrections without retraining (M2 seeds 0-2, own val; E1/E1g leave the phone unchanged):"]
    for axis, (measure, title), letter in zip(axes, (("found", "bands found (%)"), ("colour", "correct colour, found bands (%)"),
                                                     ("exact_value", "exact values (%)")), "abc"):
        items = []
        for label, version, oracle in versions:
            values = {camera: shares(factorial_rows(version, camera), measure) for camera in ("phone", "Jetson")}
            if version in ("E1", "E1g"):
                values.pop("phone")  # the phone is the reference of the colour map
            items.append((label, values, oracle))
            lines.append(f"  {measure:<11} {label:<30} " + ", ".join(f"{c} {v[1]}/{v[2]}" for c, v in values.items()))
        bar_rows(axis, items)
        axis.set_xlabel(title)
        fs.panel_label(axis, letter, x=-0.02)
    handles = [Patch(facecolor=fs.SOURCE_COLOURS[c], edgecolor=fs.SOURCE_COLOURS[c], label="iPhone" if c == "phone" else "IMX219") for c in ("phone", "Jetson")]
    handles += [Patch(facecolor="white", edgecolor="#555555", hatch=fs.ORACLE_HATCH, label="oracle (true band positions)"),
                Line2D([], [], marker="o", markersize=2, color="black", linestyle="", label="one seed")]
    figure.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fs.save(figure, OUT / "corrections.pdf", width=fs.FULL)
    note(*lines, "")


# --- S5: final results (validation only until the test is read once) --------------------------------------
def final_results():
    sources = [("Jaymarks val: 190 photos, 19 resistors", "predictions_val_cues_repair.csv", None, (150, 190)),
               ("iPhone: 12 photos, 2 references", "predictions_val_own_cues_repair.csv", "phone", (0, 12)),
               ("IMX219: 12 photos, 2 references", "predictions_val_own_cues_repair.csv", "Jetson", (0, 12))]
    models = [m for m in MODEL_RUNS if any((YOLO_DIR / r / sources[0][1]).exists() for r in MODEL_RUNS[m])]
    figure, axes = plt.subplots(1, 3, figsize=(fs.FULL, 2.18), gridspec_kw={"wspace": 0.28})
    lines = ["S5 validation results per run (exact values), main reading; selected runs: "
             + ", ".join(f"{m} {SELECTED[m]}" for m in models)]
    for axis, (title, filename, camera, (low_y, high_y)), letter in zip(axes, sources, "abc"):
        for position, model in enumerate(models):
            colour, marker = fs.MODEL_COLOURS[model], fs.MODEL_MARKERS[model]
            runs = MODEL_RUNS[model]
            for k, run in enumerate(runs):
                path = YOLO_DIR / run / filename
                if not path.exists():
                    continue
                rows = [r for r in read(path) if camera is None or camera_of(r["id"]) == camera]
                exact = sum(yes(r["exact_value"]) for r in rows)
                selected = run == SELECTED[model]
                x = position + (k - (len(runs) - 1) / 2) * 0.3
                axis.plot(x, exact, marker=marker, linestyle="", color=colour, markersize=5.5 if selected else 4,
                          markeredgecolor=fs.SELECTED_EDGE if selected else colour, markeredgewidth=0.8 if selected else 0.3,
                          zorder=3)
                anchor = exact
                if selected and camera is None:  # value under the lower end of its interval
                    low, high = bootstrap(rows)
                    anchor, offset = low * len(rows), (0, -2)
                elif camera is None:
                    offset = (0, 4)
                elif len(runs) > 1 and k % 2 and exact > low_y:
                    offset = (0, -5)
                else:
                    offset = (0, 4)
                axis.annotate(str(exact), (x, anchor), xytext=offset, textcoords="offset points",
                              ha="right" if offset[0] else "center",
                              va="top" if offset[1] < 0 else "bottom", fontsize=6)
                if selected and camera is None:
                    low, high = bootstrap(rows)
                    axis.errorbar(x, exact, yerr=[[exact - low * len(rows)], [high * len(rows) - exact]],
                                  fmt="none", ecolor="black", elinewidth=0.7, capsize=2, zorder=2)
                lines.append(f"  {title.split(':')[0]:<16} {run:<14} {exact}/{len(rows)}" + (" (selected)" if selected else ""))
        axis.set_xticks(range(len(models)), [fs.MODEL_NAMES.get(m, m).replace(" (", "\n(") for m in models])
        axis.set_xlim(-0.6, len(models) - 0.4)
        axis.set_ylim(low_y - (high_y - low_y) * 0.04, high_y + (high_y - low_y) * 0.08)
        axis.set_ylabel("exact values (photos)" if letter == "a" else "")
        axis.set_title(f"({letter}) {title}", fontsize=6.5)
    handles = [Line2D([], [], marker="o", linestyle="", color="#777777", markersize=4, label="one run"),
               Line2D([], [], marker="o", linestyle="", color="#777777", markersize=5.5, markeredgecolor="black",
                      label="selected run, declared before the test"),
               Line2D([], [], color="black", linewidth=0.7, label="95 % bootstrap interval over the resistors (selected run)")]
    figure.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fs.save(figure, OUT / "final_results.pdf", width=fs.FULL)
    note(*lines, "  validation only; the test is read once after every choice is frozen", "")


# --- N2: representations of the own bands ------------------------------------------------------------
def cached(name, compute):
    path = OUT / "features" / f"{name}.npz"
    if path.exists():
        return np.load(path)["features"]
    path.parent.mkdir(parents=True, exist_ok=True)
    features = compute()
    np.savez_compressed(path, features=features)
    return features


def own_val_features(weights, bands_of):
    from ultralytics import YOLO
    network = YOLO(str(weights)).model.float().eval()
    stored = {}
    network.model[LAYER].register_forward_hook(lambda module, inputs, output: stored.update(map=output))
    return np.concatenate([own_features(network, image_path("val", i, OWN_DIR), b, stored) for i, b in bands_of.items()])


def nearest_right(reference, reference_colours, scored, colours):
    spread = reference.std(axis=0)
    spread = np.where(spread > 0, spread, 1)
    centre = reference.mean(axis=0)
    standard_ref, standard = (reference - centre) / spread, (scored - centre) / spread
    return reference_colours[cdist(standard, standard_ref).argmin(axis=1)] == colours, standard_ref, standard


def own_representations():
    from hsv_baseline import band_colour, hsv_cone
    jaymarks_train, jaymarks_val = load_bands("train"), load_bands("val")
    own_val = load_bands("val", OWN_DIR)
    train_colours = np.array([c for b in jaymarks_train.values() for c, _ in b])
    val_colours = np.array([c for b in jaymarks_val.values() for c, _ in b])
    own_colours = np.array([c for b in own_val.values() for c, _ in b])
    own_camera = np.array([camera_of(i) for i, b in own_val.items() for _ in b])
    spaces = {"HSV (M0)": (cached("hsv_train", lambda: colour_features("train", jaymarks_train)[0]),
                           cached("hsv_val", lambda: colour_features("val", jaymarks_val)[0]),
                           cached("hsv_own", lambda: np.array([band_colour(hsv_cone(Image.open(image_path("val", i, OWN_DIR)).convert("RGB")), p)
                                                              for i, b in own_val.items() for _, p in b])))}
    networks = {"COCO (start)": "weights/yolo26n.pt", "M1": RUNS / "m1_b8_seed0/weights/best.pt"}
    for model in ("M2", "M3", "M2s"):
        for run in MODEL_RUNS[model]:
            if (RUNS / run / "weights/best.pt").exists():
                networks[f"{model} {run.split('_', 1)[-1]}"] = RUNS / run / "weights/best.pt"
    for name, weights in networks.items():
        key = name.replace(" ", "_").replace("(", "").replace(")", "")
        spaces[name] = (cached(f"{key}_train", lambda: network_features(str(weights), "train", jaymarks_train)),
                        cached(f"{key}_val", lambda: network_features(str(weights), "val", jaymarks_val)),
                        cached(f"{key}_own", lambda: own_val_features(weights, own_val)))
    figure = plt.figure(figsize=(fs.FULL, 2.3))
    grid = figure.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.25)
    axis = figure.add_subplot(grid[0])
    groups = ["HSV (M0)", "COCO (start)", "M1", "M2", "M3", "M2s"]
    lines = ["N2 nearest Jaymarks training band has the right colour (% of the bands): Jaymarks val / phone val / Jetson val"]
    pictures = {}
    for name, (train, val, own) in spaces.items():
        group = name.split(" ")[0] if name.startswith(("M2", "M3")) else name
        position = groups.index(group)
        right_val, _, _ = nearest_right(train, train_colours, val, val_colours)
        right_own, standard_ref, standard_own = nearest_right(train, train_colours, own, own_colours)
        values = {"Jaymarks": right_val.mean(), "phone": right_own[own_camera == "phone"].mean(),
                  "Jetson": right_own[own_camera == "Jetson"].mean()}
        for k, (source, value) in enumerate(values.items()):
            axis.plot(position + (k - 1) * 0.22, 100 * value, marker=fs.SOURCE_MARKERS[source], linestyle="",
                      color=fs.SOURCE_COLOURS[source], markersize=4 if not name.startswith(("M2", "M3")) else 3.2)
        lines.append(f"  {name:<14} " + " / ".join(f"{100 * v:.0f}" for v in values.values()))
        if name in ("M1", "M2s b4_seed0"):  # before adaptation, and the run selected by the frozen rule
            pictures[name] = (standard_ref, standard_own)
    present = [k for k, g in enumerate(groups) if any(n.split(" ")[0] == g.split(" ")[0] or n == g for n in spaces)]
    axis.set_xticks(present, [groups[k].replace(" (", "\n(") for k in present])
    axis.set_xlim(-0.5, max(present) + 0.5)
    axis.set_ylim(0, 100)
    axis.set_ylabel("nearest training band\nhas the right colour (%)")
    axis.legend(handles=[Line2D([], [], marker=fs.SOURCE_MARKERS[s], linestyle="", color=fs.SOURCE_COLOURS[s],
                                label=f"{fs.SOURCE_NAMES[s]} val") for s in ("Jaymarks", "phone", "Jetson")], loc="lower center",
                bbox_to_anchor=(0.55, 1.0), ncol=3, fontsize=5.5, columnspacing=0.8, handletextpad=0.2, borderaxespad=0.2)
    fs.panel_label(axis, "a")
    for k, (name, (standard_ref, standard_own)) in enumerate(pictures.items()):
        picture = figure.add_subplot(grid[k + 1])
        directions = discriminant_directions(standard_ref, train_colours)
        background, projected = standard_ref @ directions, standard_own @ directions
        picture.scatter(background[:, 0], background[:, 1], s=0.6, color="#dddddd", rasterized=True)
        for camera in ("phone", "Jetson"):
            for colour in sorted(set(own_colours)):
                chosen = (own_camera == camera) & (own_colours == colour)
                picture.scatter(projected[chosen, 0], projected[chosen, 1], s=9, marker=fs.SOURCE_MARKERS[camera],
                                color=fs.BAND_COLOURS[colour], edgecolors="black" if camera == "Jetson" else "white",
                                linewidths=0.3)
        low, high = np.percentile(background, [1, 99], axis=0)
        margin = (high - low) * 0.2
        picture.set_xlim(low[0] - margin[0], high[0] + margin[0])
        picture.set_ylim(low[1] - margin[1], high[1] + margin[1])
        picture.set_xticks([])
        picture.set_yticks([])
        picture.spines[:].set_visible(True)
        picture.set_title(f"({'bc'[k]}) custom val bands, features of {name.replace('M2s b4_seed0', 'M2s (YOLO26s, selected)')}", fontsize=6.5)
    figure.legend(handles=fs.swatch_handles(sorted(set(own_colours), key=COLOURS.index))
                  + [Line2D([], [], marker=fs.SOURCE_MARKERS[c], linestyle="", color="#777777", label=fs.SOURCE_NAMES[c]) for c in ("phone", "Jetson")]
                  + [Line2D([], [], marker="o", linestyle="", color="#dddddd", label="Jaymarks train bands")],
                  loc="lower center", ncol=9, bbox_to_anchor=(0.62, -0.08), fontsize=6)
    fs.save(figure, OUT / "own_representations.pdf", width=fs.FULL)
    note(*lines, "  reference: the Jaymarks TRAINING bands for every representation; own val bands only "
                 "(M2 saw the own train photos, never the val ones)", "")


FIGURES = {f.__name__: f for f in (class_distribution, band_size, camera_samples, progression, band_confusion, int8_builds,
                                   deployment_tradeoff, where_lost, corrections, final_results, own_representations)}


def main():
    fs.apply()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or list(FIGURES):
        print(f"{name} ...", flush=True)
        LOG.clear()
        FIGURES[name]()
        (OUT / f"{name}.txt").write_text("\n".join(LOG).strip() + "\n", encoding="utf-8")
        print("\n".join(LOG))


if __name__ == "__main__":
    main()
