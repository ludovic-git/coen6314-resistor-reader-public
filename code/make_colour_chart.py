"""Printable colour reference chart for the photo sessions (one US Letter page, vector PDF).

The chart is photographed at the start of every session, with each camera, under the
session's lighting. It is used to CHECK and DOCUMENT the colours (white balance, exposure,
focus, scale), never to correct the images automatically: the photos stay raw.

It is an approximate reference, not a calibrated target: a desktop printer's inks are not
calibrated. Always print it on the same printer and the same matte paper.

Content:
  - a neutral grey ramp (white paper to black): the most reliable part for white balance;
  - one patch per digit colour of the resistor code (black to white), with its name; the
    sRGB values are my own approximations, there is no official RGB value for these colours;
  - gold and silver are metallic and cannot be printed: a note says so;
  - a 100 mm ruler and line gratings (1, 0.5 and 0.25 mm) to check the scale and the focus;
  - a box to write the date, camera, lighting and session by hand.

Run from the project root:
  .venv/bin/python code/make_colour_chart.py
Outputs:
  outputs/calibration/colour_chart_v1.pdf   the page to print (at 100 %, no "fit to page")
  outputs/calibration/colour_chart_v1.csv   each patch: name, sRGB, position in mm
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUTPUT_DIR = Path("outputs/calibration")
VERSION = "v1"
PAGE_MM = (215.9, 279.4)  # US Letter; everything stays inside A4 too (210 x 297 mm)
MARGIN_MM = 15

# Grey ramp, from paper white to black (sRGB value, same on R, G and B).
GREYS = [("white", 255), ("grey 85 %", 217), ("grey 65 %", 166), ("grey 45 %", 115),
         ("grey 25 %", 64), ("black", 0)]

# Digit colours of the resistor code (IEC 60062), as approximate sRGB.
DIGIT_COLOURS = [("0 black", "#000000"), ("1 brown", "#7a3d12"), ("2 red", "#d81e1e"),
                 ("3 orange", "#f07c10"), ("4 yellow", "#f5d50f"), ("5 green", "#1f9a3c"),
                 ("6 blue", "#1f4fc4"), ("7 violet", "#7d3fb5"), ("8 grey", "#8c8c8c"),
                 ("9 white", "#ffffff")]


def mm_axes(fig):
    """One axes covering the whole page, in millimetres, origin at the bottom left."""
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, PAGE_MM[0])
    ax.set_ylim(0, PAGE_MM[1])
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def patch(ax, x, y, width, height, colour, name, rows):
    """Draw one patch with a thin outline and its name below; remember it for the CSV."""
    ax.add_patch(Rectangle((x, y), width, height, facecolor=colour, edgecolor="#000000",
                           linewidth=0.3))
    ax.text(x + width / 2, y - 2.5, name, ha="center", va="top", fontsize=7)
    rows.append({"name": name, "srgb": matplotlib.colors.to_hex(colour), "x_mm": x, "y_mm": y,
                 "width_mm": width, "height_mm": height})


def ruler(ax, x, y, length=100):
    """A ruler with 1 mm ticks, longer every 5 and 10 mm, numbered every 10 mm."""
    ax.plot([x, x + length], [y, y], color="#000000", linewidth=0.4)
    for mm in range(length + 1):
        tick = 4 if mm % 10 == 0 else 2.5 if mm % 5 == 0 else 1.5
        ax.plot([x + mm, x + mm], [y, y + tick], color="#000000", linewidth=0.25)
        if mm % 10 == 0:
            ax.text(x + mm, y + 5, str(mm), ha="center", va="bottom", fontsize=6)
    ax.text(x + length + 3, y, "mm", va="center", fontsize=7)


def grating(ax, x, y, period, size=12):
    """Black and white vertical lines of the given period (in mm): blurred if out of focus."""
    line = period / 2
    position = 0
    while position + line <= size:
        ax.add_patch(Rectangle((x + position, y), line, size, facecolor="#000000",
                               edgecolor="none"))
        position += period
    ax.add_patch(Rectangle((x, y), size, size, facecolor="none", edgecolor="#000000",
                           linewidth=0.3))
    ax.text(x + size / 2, y - 2.5, f"{period:g} mm", ha="center", va="top", fontsize=7)


def corner_marks(ax, length=8):
    """L-shaped marks in the four corners of the printable area, to see if the page is cut."""
    left, bottom = MARGIN_MM, MARGIN_MM
    right, top = PAGE_MM[0] - MARGIN_MM, PAGE_MM[1] - MARGIN_MM
    for x, y, dx, dy in [(left, bottom, 1, 1), (right, bottom, -1, 1), (left, top, 1, -1),
                         (right, top, -1, -1)]:
        ax.plot([x, x + dx * length], [y, y], color="#000000", linewidth=0.6)
        ax.plot([x, x], [y, y + dy * length], color="#000000", linewidth=0.6)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(PAGE_MM[0] / 25.4, PAGE_MM[1] / 25.4))
    ax = mm_axes(fig)
    rows = []
    left = MARGIN_MM + 5
    corner_marks(ax)

    ax.text(left, 252, f"COEN 6314 - colour reference chart {VERSION}", fontsize=12,
            fontweight="bold", va="top")
    ax.text(left, 245, "Print at 100 % (no fit to page), on matte paper. Photograph it at the "
            "start of every session,\nwith each camera, under the session lighting. "
            "Approximate reference, not a calibrated target.", fontsize=7, va="top")

    # Neutral grey ramp.
    ax.text(left, 230, "Neutral greys (white balance and exposure)", fontsize=8,
            fontweight="bold", va="bottom")
    for index, (name, level) in enumerate(GREYS):
        grey = (level / 255,) * 3
        patch(ax, left + index * 29, 203, 25, 25, grey, name, rows)

    # Digit colours, 2 rows of 5.
    ax.text(left, 187, "Digit colours of the resistor code (approximate sRGB)", fontsize=8,
            fontweight="bold", va="bottom")
    for index, (name, colour) in enumerate(DIGIT_COLOURS):
        row, column = divmod(index, 5)
        patch(ax, left + column * 35, 162 - row * 33, 30, 23, colour, name, rows)
    ax.text(left, 120, "Gold (5 %) and silver (10 %) are metallic and cannot be printed: "
            "use a real resistor as reference.", fontsize=7, va="top")

    # Scale and focus.
    ax.text(left, 106, "Scale and focus", fontsize=8, fontweight="bold", va="bottom")
    ruler(ax, left, 92)
    for index, period in enumerate([1, 0.5, 0.25]):
        grating(ax, left + 125 + index * 18, 86, period)

    # Box written by hand.
    ax.text(left, 70, "Session (write by hand)", fontsize=8, fontweight="bold", va="bottom")
    ax.add_patch(Rectangle((left, 25), PAGE_MM[0] - 2 * left, 43, facecolor="none",
                           edgecolor="#000000", linewidth=0.4))
    for index, label in enumerate(["Date / time:", "Camera:", "Lighting:", "Session / pose:"]):
        ax.text(left + 3, 62 - index * 10, label, fontsize=9, va="center")

    ax.text(PAGE_MM[0] - MARGIN_MM - 2, MARGIN_MM + 2, f"code/make_colour_chart.py, {VERSION}",
            fontsize=6, ha="right", va="bottom", color="#555555")

    pdf_path = OUTPUT_DIR / f"colour_chart_{VERSION}.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)
    csv_path = OUTPUT_DIR / f"colour_chart_{VERSION}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("written:", pdf_path, csv_path)


if __name__ == "__main__":
    main()
