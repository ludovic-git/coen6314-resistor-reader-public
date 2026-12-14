"""Final test results: the single reading of the Jaymarks test and the own test, analysed.

Reads the prediction files written once by the test readings (never reruns a model):
  chosen model  outputs/jaymarks/yolo/m2s_b4_seed0/predictions_test[_own]_cues_repair.csv   (yolo_read.py --test)
  M1            outputs/jaymarks/yolo/m1_b8_seed0/predictions_test[_own]_cues_repair.csv
  M0            outputs/jaymarks/hsv_baseline/full_predictions_test[_own]_cues_repair.csv   (hsv_find_bands.py --test)
  Jetson        outputs/jaymarks/yolo/m2s_b4_seed0/tensorrt/predictions_test[_own]_640_fp{32,16}.csv, if present
and writes, in outputs/final_figures/:
  test_results.txt   exact value and colour sequence per model and set, with 95 % bootstrap intervals over the
                     resistors (Jaymarks) or references (own); own test per camera, light and band count;
                     paired outcomes (chosen vs M1, chosen vs M0) with a paired bootstrap of the difference
  test_results.pdf   the figure of the report (full width)
  paired_camera.pdf  the same pieces seen by both cameras: both right / phone only / Jetson only / neither
  ../../latex/images_and_graphs/plots/final/test_table.tex   exact value and exact sequence per reader and source

Run from the project root:  .venv/bin/python code/test_results.py
"""

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

import figure_style as fs

YOLO = Path("outputs/jaymarks/yolo")
HSV = Path("outputs/jaymarks/hsv_baseline")
OWN_META = Path("data/processed/own_test/metadata.csv")
OUT = Path("outputs/final_figures")
DRAWS = 2000
MODELS = {"M0": (HSV / "full_predictions_test_cues_repair.csv", HSV / "full_predictions_test_own_cues_repair.csv"),
          "M1": (YOLO / "m1_b8_seed0/predictions_test_cues_repair.csv",
                 YOLO / "m1_b8_seed0/predictions_test_own_cues_repair.csv"),
          "M2s": (YOLO / "m2s_b4_seed0/predictions_test_cues_repair.csv",
                  YOLO / "m2s_b4_seed0/predictions_test_own_cues_repair.csv")}
JETSON = {precision: (YOLO / f"m2s_b4_seed0/tensorrt/predictions_test_640_{precision}.csv",
                      YOLO / f"m2s_b4_seed0/tensorrt/predictions_test_own_640_{precision}.csv")
          for precision in ("fp32", "fp16")}
NAMES = {"M0": "M0 (HSV)", "M1": "M1", "M2s": "chosen (M2s)"}  # in test_results.txt (read by the film)
PLOT_NAMES = {"M0": "M0 (HSV)", "M1": "M1", "M2s": "selected (M2s)"}  # in the figures


def yes(value):
    """CSV booleans are written "True" / "False"; anything else is an error, not a silent False."""
    value = str(value).strip()
    if value not in ("True", "False"):
        raise ValueError(f"not a boolean: {value!r}")
    return value == "True"


def read(path, meta=None):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row.update((meta or {}).get(row["id"], {}))
    return rows


def interval(rows, key="exact_value", seed=0):
    """Share and 95 % bootstrap interval, resampling whole resistors (references) with their photos."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["resistor"]].append(yes(row[key]))
    groups = list(groups.values())
    generator = random.Random(seed)
    shares = sorted(sum(map(sum, drawn)) / sum(map(len, drawn))
                    for drawn in ([generator.choice(groups) for _ in groups] for _ in range(DRAWS)))
    right = sum(yes(r[key]) for r in rows)
    return right, len(rows), shares[int(0.025 * DRAWS)], shares[int(0.975 * DRAWS) - 1]


def paired(rows_a, rows_b, seed=0):
    """Both right / only A / only B / neither, and the 95 % paired bootstrap interval of A - B (in photos share)."""
    ids_a, ids_b = [r["id"] for r in rows_a], [r["id"] for r in rows_b]
    if len(set(ids_a)) != len(ids_a) or len(set(ids_b)) != len(ids_b) or set(ids_a) != set(ids_b):
        raise ValueError("paired comparison needs the same photos, each once, on both sides")
    b = {r["id"]: yes(r["exact_value"]) for r in rows_b}
    pairs = [(r["resistor"], yes(r["exact_value"]), b[r["id"]]) for r in rows_a]
    counts = [sum(x and y for _, x, y in pairs), sum(x and not y for _, x, y in pairs),
              sum(y and not x for _, x, y in pairs), sum(not x and not y for _, x, y in pairs)]
    groups = defaultdict(list)
    for resistor, x, y in pairs:
        groups[resistor].append(x - y)
    groups = list(groups.values())
    generator = random.Random(seed)
    differences = sorted(sum(map(sum, drawn)) / sum(map(len, drawn))
                         for drawn in ([generator.choice(groups) for _ in groups] for _ in range(DRAWS)))
    return counts, differences[int(0.025 * DRAWS)], differences[int(0.975 * DRAWS) - 1]


def camera_pairs(own):
    """The same piece under the same light, seen by both cameras: rows renamed so that paired() can match them.
    Ids end with _iphone or _jetson (e.g. R001_a_2700K_iphone)."""
    phone, board = [], []
    for row in own:
        pair_id, camera = row["id"].rsplit("_", 1)
        (phone if camera == "iphone" else board).append(dict(row, id=pair_id))
    return phone, board


def fmt(right, total, low, high):
    return f"{right:>3} / {total} ({100 * right / total:5.1f} %, {100 * low:5.1f}-{100 * high:5.1f})"


def main():
    with open(OWN_META, encoding="utf-8") as f:
        meta = {row["id"]: {k: row[k] for k in ("camera", "lighting", "band_count")} for row in csv.DictReader(f)}
    data = {m: (read(j), read(o, meta)) for m, (j, o) in MODELS.items()}
    jetson = {p: (read(j), read(o, meta)) for p, (j, o) in JETSON.items() if j.exists() and o.exists()}
    lines = ["Final test, read once, main reading (cues + repair). Exact value: right / photos (share, 95 % "
             "bootstrap interval over resistors or references).", "",
             "Jaymarks test (190 photos, 19 resistors) and own test (360 photos, 30 references), PC (PyTorch FP32):"]
    for model, (jaymarks, own) in data.items():
        lines.append(f"  {NAMES[model]:<13} Jaymarks {fmt(*interval(jaymarks))}   own {fmt(*interval(own))}")
        lines.append(f"  {'':<13} exact sequence: Jaymarks {interval(jaymarks, 'exact_sequence')[0]}, "
                     f"own {interval(own, 'exact_sequence')[0]}; right band count: Jaymarks "
                     f"{interval(jaymarks, 'band_count_right')[0]}, own {interval(own, 'band_count_right')[0]}")
    for precision, (jaymarks, own) in jetson.items():
        lines.append(f"  chosen, Jetson TensorRT {precision.upper()} 640: Jaymarks {fmt(*interval(jaymarks))}   "
                     f"own {fmt(*interval(own))}")
    lines += ["", "Own test per camera and light (exact value; references resampled):"]
    for model, (_, own) in data.items():
        for camera in ("iphone", "jetson"):
            parts = []
            for light in ("5000K", "2700K", None):
                chosen = [r for r in own if r["camera"] == camera and (light is None or r["lighting"] == light)]
                parts.append(f"{light or 'both'} {fmt(*interval(chosen))}")
            lines.append(f"  {NAMES[model]:<13} {camera:<6} " + "   ".join(parts))
    lines += ["", "Own test per band count (4 bands: 5 %, beige or other bodies; 5 bands: 1 %):"]
    for model, (_, own) in data.items():
        for camera in ("iphone", "jetson"):
            lines.append(f"  {NAMES[model]:<13} {camera:<6} " + "   ".join(
                f"{n} bands {fmt(*interval([r for r in own if r['camera'] == camera and r['band_count'] == n]))}"
                for n in ("4", "5")))
    with open("resistor_catalog.csv", encoding="utf-8") as f:
        body = {row["reference_id"]: row["expected_body_color"] for row in csv.DictReader(f)}
    lines += ["", "Chosen model, own test per body colour (catalogue) and band count (exact value):"]
    own = data["M2s"][1]
    for colour, count in sorted({(body[r["resistor"]], r["band_count"]) for r in own}):
        for camera in ("iphone", "jetson"):
            rows = [r for r in own if body[r["resistor"]] == colour and r["band_count"] == count and r["camera"] == camera]
            lines.append(f"  {colour:<10} {count} bands {camera:<6} {sum(yes(r['exact_value']) for r in rows):>3} / {len(rows)}"
                         f"  ({len({r['resistor'] for r in rows})} references)")
    lines += ["", "Chosen model, own test: where the reading is lost (no box labels: from the read sequence only):"]
    for camera in ("iphone", "jetson"):
        rows = [r for r in own if r["camera"] == camera]
        counted = [r for r in rows if yes(r["band_count_right"])]
        swaps = Counter()
        for r in rows:
            true, read_ = r["true_colours"].split(), r["read_colours"].split()
            if len(true) == len(read_):
                swaps.update((t, g) for t, g in zip(true, read_) if t != g)
        lines.append(f"  {camera:<6} right band count {len(counted)} / {len(rows)}, of which exact value "
                     f"{sum(yes(r['exact_value']) for r in counted)}; most frequent colour swaps (true -> read) when the "
                     f"read sequence has the right length: " + ", ".join(f"{t}->{g} {n}" for (t, g), n in swaps.most_common(6)))
    lines += ["", "Paired outcomes on the same photos (exact value): both right / only first / only second / neither; "
                  "95 % paired bootstrap interval of the difference (first - second), resampling resistors:"]
    for first, second in (("M2s", "M1"), ("M2s", "M0"), ("M1", "M0")):
        for name, index, cameras in (("Jaymarks", 0, None), ("own phone", 1, "iphone"), ("own Jetson", 1, "jetson")):
            a = [r for r in data[first][index] if cameras is None or r["camera"] == cameras]
            b = [r for r in data[second][index] if cameras is None or r["camera"] == cameras]
            counts, low, high = paired(a, b)
            lines.append(f"  {NAMES[first]} vs {NAMES[second]:<13} {name:<10} {counts[0]:>3} / {counts[1]:>3} / "
                         f"{counts[2]:>3} / {counts[3]:>3}   difference {100 * low:+.1f} to {100 * high:+.1f} points")
    if jetson:
        lines += ["", "Chosen model, PC against Jetson (same photos, exact value): both / only PC / only Jetson / neither:"]
        for precision, (jaymarks, own) in jetson.items():
            for name, pc, board in (("Jaymarks", data["M2s"][0], jaymarks), ("own", data["M2s"][1], own)):
                counts, low, high = paired(pc, board)
                lines.append(f"  {precision.upper()} {name:<9} {counts[0]:>3} / {counts[1]:>3} / {counts[2]:>3} / "
                             f"{counts[3]:>3}   difference {100 * low:+.1f} to {100 * high:+.1f} points")
    lines += ["", "Same piece and light, phone against Jetson camera (exact value): both right / phone only / "
                  "Jetson only / neither; 95 % paired bootstrap interval of phone - Jetson, resampling references:"]
    for model, (_, own) in data.items():
        counts, low, high = paired(*camera_pairs(own))
        lines.append(f"  {NAMES[model]:<13} {counts[0]:>3} / {counts[1]:>3} / {counts[2]:>3} / {counts[3]:>3}   "
                     f"difference {100 * low:+.1f} to {100 * high:+.1f} points")
    if jetson:
        lines += ["", "Chosen model, colour sequences read on the PC and on the Jetson (same photos): identical / photos"]
        for precision, (jaymarks, own) in jetson.items():
            for name, pc, board in (("Jaymarks", data["M2s"][0], jaymarks), ("own", data["M2s"][1], own)):
                read_on_pc = {r["id"]: r["read_colours"] for r in pc}
                same = sum(read_on_pc[r["id"]] == r["read_colours"] for r in board)
                lines.append(f"  {precision.upper()} {name:<9} {same} / {len(board)}")
        if {"fp32", "fp16"} <= set(jetson):
            for index, name in ((0, "Jaymarks"), (1, "own")):
                fp32 = {r["id"]: r["read_colours"] for r in jetson["fp32"][index]}
                same = sum(fp32[r["id"]] == r["read_colours"] for r in jetson["fp16"][index])
                lines.append(f"  FP32 against FP16 {name:<9} {same} / {len(jetson['fp16'][index])}")
    text = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "test_results.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    figure(data, jetson)
    pair_figure(data)
    table(data)


def table(data):
    """LaTeX rows: exact value and exact colour sequence, per reader and test source."""
    sources = [("Jaymarks", 0, None), ("phone", 1, "iphone"), ("Jetson", 1, "jetson")]
    rows = []
    for model, sets in data.items():
        cells = []
        for _, index, camera in sources:
            chosen = [r for r in sets[index] if camera is None or r["camera"] == camera]
            cells.append(f"{sum(yes(r['exact_value']) for r in chosen)} & {sum(yes(r['exact_sequence']) for r in chosen)}")
        rows.append(f"{model} & " + " & ".join(cells) + r" \\")
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Jaymarks (190)} & \multicolumn{2}{c}{iPhone (180)} & \multicolumn{2}{c}{IMX219 (180)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Reader & value & seq. & value & seq. & value & seq. \\", r"\midrule", *rows, r"\bottomrule",
             r"\end{tabular}"]
    path = Path("latex/images_and_graphs/plots/final/test_table.tex")
    path.write_text("% Written by code/test_results.py from the single test reading; do not edit.\n"
                    + "\n".join(lines) + "\n", encoding="utf-8")


def pair_figure(data):
    """Same piece and light seen by both cameras: how many pairs each reader gets right on both, one or neither."""
    fs.apply()
    models = [m for m in data if m != "M0"]   # M0 reads no own test photo at all
    labels = ["both correct", "iPhone only", "IMX219 only", "neither"]
    shades = ["#4d4d4d", fs.SOURCE_COLOURS["phone"], fs.SOURCE_COLOURS["Jetson"], "#e0e0e0"]
    fig, axis = plt.subplots(figsize=(fs.COLUMN, 0.95))
    for y, model in enumerate(models):
        counts, _, _ = paired(*camera_pairs(data[model][1]))
        left = 0
        for count, shade in zip(counts, shades):
            axis.barh(y, count, left=left, color=shade, height=0.55, edgecolor="white", linewidth=0.4)
            if count >= 4:
                axis.text(left + count / 2, y, str(count), ha="center", va="center", fontsize=6,
                          color="white" if shade in shades[:3] else "black")
            left += count
    axis.set_yticks(range(len(models)), [PLOT_NAMES[m] for m in models])
    axis.invert_yaxis()
    axis.set_xlim(0, 180)
    axis.set_xlabel("pairs of photos (same piece and light, 180 pairs)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in shades]
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.12))
    fs.save(fig, OUT / "paired_camera.pdf", width=fs.COLUMN)


def figure(data, jetson):
    fs.apply()
    panels = [("(a) Jaymarks test: 190 photos, 19 resistors", 0, None, None),
              ("(b) custom test, iPhone: 180 photos", 1, "iphone", None),
              ("(c) custom test, IMX219: 180 photos", 1, "jetson", None)]
    fig, axes = plt.subplots(1, 3, figsize=(fs.FULL, 1.9), gridspec_kw={"wspace": 0.25})
    lights = [("all", None, "o"), ("5000 K", "5000K", "^"), ("2700 K", "2700K", "v")]
    for axis, (title, index, camera, _) in zip(axes, panels):
        for position, model in enumerate(data):
            rows = [r for r in data[model][index] if camera is None or r["camera"] == camera]
            for k, (label, light, marker) in enumerate(lights if camera else lights[:1]):
                chosen = [r for r in rows if light is None or r["lighting"] == light]
                right, total, low, high = interval(chosen)
                x = position + {None: 0, "5000K": -0.24, "2700K": 0.24}[light]
                share = 100 * right / total
                axis.errorbar(x, share, yerr=[[share - 100 * low], [100 * high - share]], fmt=marker,
                              color=fs.MODEL_COLOURS[model], markersize=4.5 if light is None else 3.2,
                              markeredgecolor=fs.SELECTED_EDGE if model == "M2s" and light is None else fs.MODEL_COLOURS[model],
                              elinewidth=0.7, capsize=1.5)
                if light is None:
                    axis.annotate(f"{right}", (x, 100 * high), xytext=(0, 2), textcoords="offset points", fontsize=5.3,
                                  ha="center", va="bottom")
        if jetson:
            for k, precision in enumerate(jetson):
                rows = [r for r in jetson[precision][index] if camera is None or r["camera"] == camera]
                share = 100 * sum(yes(r["exact_value"]) for r in rows) / len(rows)
                axis.plot(len(data) - 1 + 0.4 + 0.1 * k, share, marker="D", linestyle="",
                          color=fs.PRECISION_COLOURS[precision.upper()], markersize=3)
        axis.set_xticks(range(len(data)), [PLOT_NAMES[m].replace(" (", "\n(") for m in data])
        axis.set_xlim(-0.5, len(data) - 0.4)
        axis.set_ylim(-3, 108)
        axis.set_ylabel("exact values (% of photos)" if index == 0 else "")
        axis.set_title(title, fontsize=6.5)
    handles = [Line2D([], [], marker=m, linestyle="", color="#777777", markersize=4 if l == "all" else 3.2,
                      label=f"{l} lights" if l == "all" else l) for l, _, m in lights]
    handles.append(Line2D([], [], color="#777777", linewidth=0.7, label="95 % bootstrap interval over resistors or references"))
    handles += [Line2D([], [], marker="D", linestyle="", color=fs.PRECISION_COLOURS[p.upper()], markersize=3,
                       label=f"selected, Jetson TensorRT {p.upper()}") for p in jetson]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fs.save(fig, OUT / "test_results.pdf", width=fs.FULL)


if __name__ == "__main__":
    main()
