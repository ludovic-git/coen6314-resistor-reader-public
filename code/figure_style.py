"""One visual style for every figure of the final report (IEEE two-column paper).

Each figure script calls apply() once, then uses the sizes, colours and markers below, so that a
model, a camera, a numerical precision or an oracle result looks the same in every figure.

Conventions
  sizes      COLUMN = one IEEE column (3.5 in), FULL = both columns (7.16 in); 7 pt serif text
             (STIX, close to the Times of IEEEtran); vector PDF with embedded fonts.
  models     MODEL_COLOURS / MODEL_MARKERS (Okabe-Ito palette, readable with colour blindness):
             M0 grey, M0b dark grey, H1 reddish purple, M1 blue, M2 orange, M3 green, M2s (YOLO26s + own photos) brown.
  sources    SOURCE_COLOURS / SOURCE_MARKERS: Jaymarks black, phone sky blue, Jetson vermilion.
  precisions PRECISION_COLOURS / PRECISION_MARKERS (Tol muted palette, distinct from the above):
             FP32 indigo, FP16 teal, INT8 rose; the PC CPU in grey.
  band colours BAND_COLOURS: the real colour of each class, drawn as a swatch next to its name,
             the name itself always in black (colour_ticks, swatch_handles).
  oracle     any value that uses the labels is drawn hollow and hatched (ORACLE_HATCH) and its
             label ends in "(oracle)": it locates errors, it is not a performance.
  seeds      the runs of one setting with other seeds are small dots; the selected run is a
             larger marker with a black edge (SELECTED_EDGE). Seed spread and bootstrap intervals
             over resistors are never drawn the same way: intervals are error bars, seeds are dots.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

COLUMN = 3.5   # inches
FULL = 7.16    # inches

MODEL_COLOURS = {"M0": "#999999", "M0b": "#555555", "H1": "#CC79A7", "M1": "#0072B2", "M2": "#E69F00",
                 "M3": "#009E73", "M2s": "#8C510A"}
MODEL_MARKERS = {"M0": "o", "M0b": "s", "H1": "D", "M1": "^", "M2": "v", "M3": "P", "M2s": "X"}
MODEL_NAMES = {"M2s": "M2s (YOLO26s)"}  # tick labels where the short key is not enough
SOURCE_COLOURS = {"Jaymarks": "#000000", "phone": "#56B4E9", "Jetson": "#D55E00"}
SOURCE_MARKERS = {"Jaymarks": "o", "phone": "s", "Jetson": "^"}
SOURCE_NAMES = {"Jaymarks": "Jaymarks", "phone": "iPhone", "Jetson": "IMX219"}  # names printed in the figures
PRECISION_COLOURS = {"FP32": "#332288", "FP16": "#44AA99", "INT8": "#CC6677", "CPU": "#999999"}
PRECISION_MARKERS = {"FP32": "D", "FP16": "o", "INT8": "X", "CPU": "s"}
BAND_COLOURS = {"black": "#000000", "brown": "#7a3d12", "red": "#d81e1e", "orange": "#f07c10",
                "yellow": "#f2d21b", "green": "#1e8c3a", "blue": "#1f4fd8", "violet": "#8a3fc8",
                "grey": "#8c8c8c", "white": "#ffffff", "gold": "#c9a227", "silver": "#c0c0c0"}
ORACLE_HATCH = "////"
SELECTED_EDGE = "black"
GRID_COLOUR = "#e5e5e5"


def apply():
    """Set the common matplotlib style (call once, before any figure)."""
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0, "lines.markersize": 4,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID_COLOUR, "grid.linewidth": 0.5,
        "legend.frameon": False, "legend.handlelength": 1.2, "legend.borderaxespad": 0.3,
        "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def save(figure, path, width=None):
    """Save as PDF. With width (COLUMN or FULL), the figure is resized so that its saved (tight) size is
    exactly that width: LaTeX then prints it at 100 %, and its 7 pt text stays 7 pt in the paper."""
    if width:
        for _ in range(4):
            figure.canvas.draw()
            tight = figure.get_tightbbox(figure.canvas.get_renderer()).width
            current = figure.get_figwidth()
            figure.set_size_inches(current + (width - 2 * plt.rcParams["savefig.pad_inches"] - tight),
                                   figure.get_figheight())
    figure.savefig(path)
    plt.close(figure)


def panel_label(axis, letter, x=-0.02, y=1.02):
    """(a), (b), ... at the top left of a panel."""
    axis.text(x, y, f"({letter})", transform=axis.transAxes, ha="right", va="bottom", fontsize=7)


def swatch(colour):
    """Edge colour of a swatch: light colours get a grey outline so that they stay visible."""
    return "#666666" if colour in ("white", "silver", "gold", "yellow") else BAND_COLOURS[colour]


def colour_ticks(axis, names, which="y", positions=None):
    """Write the class names in black as tick labels, with a swatch of each colour between name and axis."""
    figure = axis.figure
    positions = list(range(len(names))) if positions is None else list(positions)
    if which == "y":
        axis.set_yticks(positions, [f"{name}    " for name in names])
        place = offset_copy(axis.get_yaxis_transform(), figure, x=-6, units="points")
        points = [(0, position) for position in positions]
    else:
        axis.set_xticks(positions, [f"{name}    " for name in names], rotation=90)
        place = offset_copy(axis.get_xaxis_transform(), figure, y=-6, units="points")
        points = [(position, 0) for position in positions]
    for (x, y), name in zip(points, names):
        if name in BAND_COLOURS:
            axis.plot([x], [y], transform=place, clip_on=False, linestyle="", marker="s", markersize=4,
                      markerfacecolor=BAND_COLOURS[name], markeredgecolor=swatch(name), markeredgewidth=0.4)


def swatch_handles(names):
    """Legend entries: a coloured square and the class name in black."""
    return [Line2D([], [], linestyle="", marker="s", markersize=5, markerfacecolor=BAND_COLOURS[name],
                   markeredgecolor=swatch(name), markeredgewidth=0.4, label=name) for name in names]
