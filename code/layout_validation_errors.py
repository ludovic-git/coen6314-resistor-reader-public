"""Lay out the annotated validation crops saved by probe_m1 without running M1."""
from pathlib import Path
import re

from matplotlib import pyplot as plt
from pypdf import PdfReader

from figure_style import FULL, apply

analysis = Path("outputs/jaymarks/analysis")
page = PdfReader(analysis / "m1_errors.pdf").pages[0]
titles = re.findall(r"(j\d+)\ntrue: ([^\n]+)\nread: ([^\n]+)", page.extract_text())
image_keys = [args[0] for args, op in page.get_contents().operations if op == b"Do"]
assert len(titles) == len(image_keys) == 13

apply()
figure = plt.figure(figsize=(FULL, 7.25))
grid = figure.add_gridspec(4, 8, hspace=0.34, top=0.98, bottom=0.015, left=0.015, right=0.985)
# Centre each row, with four examples in the first and three in each remaining row.
positions = [(0, col) for col in (0, 2, 4, 6)] + [(row, col) for row in (1, 2, 3) for col in (1, 3, 5)]
for (row, col), (image_id, expected, predicted), key in zip(positions, titles, image_keys, strict=True):
    axis = figure.add_subplot(grid[row, col:col + 2])
    axis.imshow(page.images[key].image)
    axis.set_title(f"{image_id}\nReference: {expected}\nPredicted: {predicted}", fontsize=6.2, pad=3)
    axis.axis("off")
figure.savefig(analysis / "m1_errors_balanced.pdf", dpi=200)
plt.close(figure)
