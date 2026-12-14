"""Shared helpers to read result files and compare two readers (exact values, paired bootstrap over resistors).

In the public repository, the figure scripts are left out (their figures are given as images in outputs/);
these helpers, used by the reading and table scripts, were taken out of compare_models.py unchanged.
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from hsv_baseline import COLOURS

HSV_DIR = Path("outputs/jaymarks/hsv_baseline")
BOOTSTRAP_DRAWS = 2000


def read_csv(path):
    with open(path, encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def read_confusion(path):
    """{(true, predicted): bands} from a confusion file (rows: true colour, columns: predicted)."""
    counts = {}
    for row in read_csv(path):
        true = row.pop("true \\ predicted")
        for predicted, number in row.items():
            counts[(true, predicted)] = int(number)
    return counts


def colour_scores(confusion):
    """Precision, recall and F1 per colour, then macro and micro F1."""
    scores = {}
    for colour in COLOURS:
        right = confusion[(colour, colour)]
        said = sum(confusion[(true, colour)] for true in COLOURS)
        present = sum(confusion[(colour, predicted)] for predicted in COLOURS)
        precision = right / said if said else 0.0
        recall = right / present if present else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores[colour] = (precision, recall, f1, present)
    macro = np.mean([f1 for _, _, f1, present in scores.values() if present])
    # Micro F1 over single-label bands equals the share of bands with the right colour.
    micro = sum(confusion[(colour, colour)] for colour in COLOURS) / sum(confusion.values())
    return scores, macro, micro


def is_true(text):
    return text == "True"


def paired_difference_interval(m0, m1, resistor_of, seed=0):
    """95 % interval of accuracy(M1) - accuracy(M0) on exact values, resampling resistors."""
    by_resistor = defaultdict(list)
    for image_id in m0:
        by_resistor[resistor_of[image_id]].append((m0[image_id], m1[image_id]))
    groups = list(by_resistor.values())
    generator = random.Random(seed)
    differences = []
    for _ in range(BOOTSTRAP_DRAWS):
        drawn = [pair for _ in groups for pair in generator.choice(groups)]
        differences.append(sum(b - a for a, b in drawn) / len(drawn))
    differences.sort()
    return differences[int(0.025 * BOOTSTRAP_DRAWS)], differences[int(0.975 * BOOTSTRAP_DRAWS) - 1]
