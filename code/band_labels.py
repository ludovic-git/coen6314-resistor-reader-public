"""Reading the band labels of the Roboflow exports, shared by the review and cleaning scripts.

A label line is either a polygon, "class x1 y1 x2 y2 ... xn yn" (the corners drawn
around one colour band), or a box, "class x_centre y_centre width height". All values
are normalised to [0, 1] by the image width and height.
"""

import math
from itertools import combinations

DIGIT_OF = {"Black": 0, "Brown": 1, "Red": 2, "Orange": 3, "Yellow": 4, "Green": 5, "Blue": 6}
E12 = [10, 12, 15, 18, 22, 27, 33, 39, 47, 56, 68, 82]
E24 = [10, 11, 12, 13, 15, 16, 18, 20, 22, 24, 27, 30, 33, 36, 39, 43, 47, 51, 56, 62, 68, 75, 82, 91]


def box_corners(x_centre, y_centre, width, height):
    """The four corners of a box, so that boxes and polygons are handled the same way."""
    left, right = x_centre - width / 2, x_centre + width / 2
    top, bottom = y_centre - height / 2, y_centre + height / 2
    return [(left, top), (right, top), (right, bottom), (left, bottom)]


def polygon_to_yolo_box(points):
    """Smallest upright box around a polygon, as YOLO wants it: x_centre, y_centre, width, height.

    A few annotated corners lie slightly outside the image, so they are clipped to [0, 1].
    """
    x_values = [min(max(x, 0.0), 1.0) for x, _ in points]
    y_values = [min(max(y, 0.0), 1.0) for _, y in points]
    left, right = min(x_values), max(x_values)
    top, bottom = min(y_values), max(y_values)
    return (left + right) / 2, (top + bottom) / 2, right - left, bottom - top


def read_bands(label_text, class_names):
    """Return the bands of one image as (class name, polygon points) pairs."""
    bands = []
    for line in label_text.splitlines():
        values = line.split()
        if values:
            coordinates = [float(value) for value in values[1:]]
            if len(coordinates) == 4:
                points = box_corners(*coordinates)
            else:
                points = list(zip(coordinates[0::2], coordinates[1::2]))
            bands.append((class_names[int(values[0])], points))
    return bands


def is_tolerance(name):
    return name.startswith("Side-") or name == "Tolerance"


def polygon_centre(points):
    x_values = [x for x, _ in points]
    y_values = [y for _, y in points]
    return sum(x_values) / len(x_values), sum(y_values) / len(y_values)


def order_bands(bands):
    """Sort the bands along the resistor, with the tolerance band last.

    The resistor axis is the line through the two band centres that are farthest
    apart. Each band is then placed by its position along that line. Each polygon stays
    attached to its colour, so two bands of the same colour are never mixed up.
    """
    if len(bands) < 2:
        return list(bands)
    centres = [polygon_centre(points) for _, points in bands]
    first, last = max(combinations(range(len(bands)), 2),
                      key=lambda pair: math.dist(centres[pair[0]], centres[pair[1]]))
    axis_x = centres[last][0] - centres[first][0]
    axis_y = centres[last][1] - centres[first][1]
    positions = [(x - centres[first][0]) * axis_x + (y - centres[first][1]) * axis_y
                 for x, y in centres]
    ordered = [band for _, band in sorted(zip(positions, bands), key=lambda pair: pair[0])]
    if is_tolerance(ordered[0][0]) and not is_tolerance(ordered[-1][0]):
        ordered.reverse()
    return ordered


def format_ohms(ohms):
    for factor, unit in [(1e6, "MOhm"), (1e3, "kOhm")]:
        if ohms >= factor:
            return f"{ohms / factor:g} {unit}"
    return f"{ohms:g} Ohm"


def value_if_blue_is(names_in_order, blue_digit):
    """Value of a 4-band reading (digit, digit, multiplier, tolerance) with Blue = blue_digit."""
    colour_bands = [name for name in names_in_order if not is_tolerance(name)]
    if len(colour_bands) != 3:
        return "not a 3-colour reading"
    digits = [blue_digit if name == "Blue" else DIGIT_OF[name] for name in colour_bands]
    significant = 10 * digits[0] + digits[1]
    series = "E12" if significant in E12 else "E24 only" if significant in E24 else "not in E12/E24"
    return f"{format_ohms(significant * 10 ** digits[2])} ({series})"


def first_two_in_e24(colour_reading, blue_digit):
    """True when the first two bands of a reading form a number of the E24 series."""
    first, second = (blue_digit if name == "Blue" else DIGIT_OF[name] for name in colour_reading[:2])
    return 10 * first + second in E24
