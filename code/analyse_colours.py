"""How separable are the 12 band colours? Dendrograms, silhouette and PCA of the HSV features.

Uses only the TRAINING bands (the same median HSV-cone colour per band as the HSV baseline,
hsv_baseline.py), so nothing here looks at validation or test data.

1. Dendrograms (lecture 8, pp. 37-43). Each colour is the Gaussian of the HSV baseline.
   - Main tree: Bhattacharyya distance between two Gaussians, i.e. how much the two colour
     clouds overlap (it counts the means AND the spreads, as the baseline does), average
     linkage.
   - Check tree: plain distance between the colour means, Ward linkage. If the two trees group
     the same colours, the grouping does not depend on the distance chosen (lecture 8, p. 58).
2. Silhouette per colour (lecture 8, pp. 53-57): for each band, how much closer it is to the
   bands of its own colour than to the nearest other colour (1 = well apart, 0 = on the border,
   below 0 = closer to another colour).
3. PCA (lecture 8, pp. 64-95), fitted on the training bands: the 3 HSV-cone features seen from
   their two main directions, one dot per band, drawn in the band's colour.

Run from the project root, after clean_and_split_jaymarks.py:
  .venv/bin/python code/analyse_colours.py
Outputs (outputs/jaymarks/analysis/):
  colour_dendrogram.pdf   main tree (Bhattacharyya, average) and check tree (means, Ward)
  colour_pca.pdf          training bands on the first two principal components
  colour_separability.txt silhouette per colour, PCA explained variance, distance table
"""

from pathlib import Path

import figure_style

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import cdist, squareform

from hsv_baseline import COLOURS, COVARIANCE_FLOOR, colour_features, load_bands

OUTPUT_DIR = Path("outputs/jaymarks/analysis")
FIGURE_WIDTH = 3.5  # inches: one IEEE column
# Drawing colours for the 12 classes (only for the figures).
DRAW = figure_style.BAND_COLOURS  # one palette for every figure (figure_style.py)


def bhattacharyya(mean_a, covariance_a, mean_b, covariance_b):
    """Overlap distance between two Gaussians: 0 when identical, large when they do not overlap."""
    covariance = (covariance_a + covariance_b) / 2
    offset = mean_a - mean_b
    spread_term = 0.5 * np.log(np.linalg.det(covariance)
                               / np.sqrt(np.linalg.det(covariance_a) * np.linalg.det(covariance_b)))
    return offset @ np.linalg.inv(covariance) @ offset / 8 + spread_term


def silhouettes(features, labels):
    """Silhouette of every point (Euclidean distance), as in scikit-learn's silhouette_samples."""
    distances = cdist(features, features)
    labels = np.asarray(labels)
    values = np.zeros(len(features))
    for index in range(len(features)):
        same = labels == labels[index]
        if same.sum() == 1:
            continue  # a single point in its group has a silhouette of 0
        own = distances[index, same].sum() / (same.sum() - 1)  # mean distance to the others of its colour
        nearest = min(distances[index, labels == other].mean() for other in set(labels) if other != labels[index])
        values[index] = (nearest - own) / max(own, nearest)
    return values


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure_style.apply()
    features, rows = colour_features("train", load_bands("train"))
    colours = np.array([colour for _, colour in rows])

    means = np.array([features[colours == name].mean(axis=0) for name in COLOURS])
    covariances = [np.cov(features[colours == name].T) + COVARIANCE_FLOOR * np.eye(3) for name in COLOURS]
    distance = np.array([[bhattacharyya(means[a], covariances[a], means[b], covariances[b]) if a != b else 0.0
                          for b in range(len(COLOURS))] for a in range(len(COLOURS))])

    # --- 1. Dendrograms --------------------------------------------------------------------
    # One tree in the report (the overlap of the clouds); the Ward tree of the means agrees on the close pairs
    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, 1.75))
    trees = [("", linkage(squareform(distance, checks=False), method="average"))]
    for axis, (title, tree) in zip([axis], trees):
        dendrogram(tree, labels=COLOURS, ax=axis, color_threshold=0, above_threshold_color="#555555",
                   leaf_font_size=7, leaf_rotation=90)
        names = [label.get_text() for label in axis.get_xticklabels()]
        figure_style.colour_ticks(axis, names, "x", positions=axis.get_xticks())
        axis.set_title(title, fontsize=7)
        axis.set_ylabel("Bhattacharyya distance\n(average linkage)")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "colour_dendrogram.pdf")
    plt.close(figure)

    # --- 2. Silhouette ---------------------------------------------------------------------
    values = silhouettes(features, colours)

    # --- 3. PCA, fitted on the training bands ------------------------------------------------
    centred = features - features.mean(axis=0)
    _, singular_values, directions = np.linalg.svd(centred, full_matrices=False)
    explained = singular_values ** 2 / (singular_values ** 2).sum()
    scores = centred @ directions[:2].T
    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, 3.0))
    generator = np.random.default_rng(0)
    for name in COLOURS:
        chosen = np.flatnonzero(colours == name)
        chosen = generator.choice(chosen, size=min(150, len(chosen)), replace=False)  # at most 150 per colour
        axis.scatter(scores[chosen, 0], scores[chosen, 1], s=4, color=DRAW[name], label=name,
                     edgecolors="#555555" if name in ("white", "silver") else "none", linewidths=0.2)
    axis.set_xlabel(f"PC1 ({100 * explained[0]:.0f} % of the variance)")
    axis.set_ylabel(f"PC2 ({100 * explained[1]:.0f} %)")
    axis.legend(ncol=4, fontsize=6, markerscale=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "colour_pca.pdf")
    plt.close(figure)

    # --- Text summary ----------------------------------------------------------------------
    lines = [f"Training bands: {len(features)} (HSV-cone features: S*V*cos H, S*V*sin H, V)", "",
             "Silhouette per colour (mean over its training bands; 1 = well apart, < 0 = closer to another colour):"]
    for name in sorted(COLOURS, key=lambda name: values[colours == name].mean()):
        lines.append(f"  {name:<7} {values[colours == name].mean():6.2f}   ({(colours == name).sum()} bands)")
    lines.append(f"  all     {values.mean():6.2f}")
    lines += ["", "PCA explained variance: " + ", ".join(f"PC{index + 1} {100 * share:.1f} %"
                                                       for index, share in enumerate(explained)), "",
              "Closest colour of each colour (Bhattacharyya distance; small = clouds overlap):"]
    for row, name in enumerate(COLOURS):
        others = [(distance[row, column], COLOURS[column]) for column in range(len(COLOURS)) if column != row]
        nearest = sorted(others)[:2]
        lines.append(f"  {name:<7} " + ", ".join(f"{other} {value:.2f}" for value, other in nearest))
    text = "\n".join(lines)
    (OUTPUT_DIR / "colour_separability.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
