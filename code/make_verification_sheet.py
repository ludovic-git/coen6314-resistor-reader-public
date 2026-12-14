# Comments translated from French and rewritten with an AI assistant for the submission.
"""Paper sheet to check the 43 own references before the photos, from resistor_catalog.csv.

For each reference: its split, value, tolerance, expected body colour and the bands
expected from the colour code (IEC 60062): 1 % -> 5 bands (3 digits, multiplier, brown),
5 % -> 4 bands (2 digits, multiplier, gold). What matches is ticked by hand and what differs is
written down; the answers then go into the actual_* columns of the catalogue.

Run from the project root:
  .venv/bin/python code/make_verification_sheet.py
Output: outputs/personal/fiche_verification.md (in French)
"""

import csv
import datetime
from decimal import Decimal
from pathlib import Path

CATALOGUE = Path("resistor_catalog.csv")
OUTPUT = Path("outputs/personal/fiche_verification.md")
DIGIT_COLOURS = ["noir", "marron", "rouge", "orange", "jaune", "vert", "bleu", "violet", "gris", "blanc"]
MULTIPLIER_COLOURS = {-2: "argent", -1: "or", **{power: DIGIT_COLOURS[power] for power in range(10)}}
TOLERANCE_COLOURS = {1: "marron", 5: "or"}
BODY_COLOURS = {"beige": "beige", "blue": "bleu", "blue_gray": "bleu-gris", "light_green": "vert clair",
                "red": "rouge", "reddish_brown": "brun-rouge"}
SPLIT_ORDER = {"test": 0, "val": 1, "train": 2}


def expected_bands(ohms, tolerance):
    """Colour code of a value: digits, multiplier, tolerance."""
    digit_count = 3 if tolerance == 1 else 2
    power = ohms.adjusted() - (digit_count - 1)  # ohms = digits x 10^power, e.g. 1 ohm = 100 x 10^-2
    digits = ohms.scaleb(-power)
    if digits != digits.to_integral_value():
        raise ValueError(f"{ohms} ohms needs more than {digit_count} digits")
    return ([DIGIT_COLOURS[int(digit)] for digit in f"{int(digits):0{digit_count}d}"]
            + [MULTIPLIER_COLOURS[power], TOLERANCE_COLOURS[tolerance]])


def readable(ohms):
    for limit, unit in ((Decimal(10) ** 6, "MΩ"), (Decimal(10) ** 3, "kΩ")):
        if ohms >= limit:
            return f"{(ohms / limit).normalize():f} {unit}".replace(".", ",")
    return f"{ohms.normalize():f} Ω".replace(".", ",")


def main():
    with open(CATALOGUE, encoding="utf-8") as csv_file:
        references = list(csv.DictReader(csv_file))
    references.sort(key=lambda row: (SPLIT_ORDER[row["split"]], row["reference_id"]))
    lines = ["# Fiche de vérification des 43 références", "",
             f"Générée par `code/make_verification_sheet.py` depuis `resistor_catalog.csv` ({datetime.date.today()}).",
             "Bandes **attendues** d'après la valeur et la tolérance : cocher si la résistance réelle correspond,",
             "sinon écrire ce que vous voyez. Valeur mesurée au multimètre (facultatif).", "",
             "| Réf | Split | Valeur | Tol. | Corps attendu | Bandes attendues | OK ? | Bandes réelles si différent "
             "| Corps réel | Mesuré |",
             "|---|---|---|---|---|---|:---:|---|---|---|"]
    for row in references:
        ohms, tolerance = Decimal(row["nominal_ohm"]), int(row["tolerance_pct"])
        bands = expected_bands(ohms, tolerance)
        lines.append(f"| {row['reference_id']} | {row['split']} | {readable(ohms)} | {tolerance} % | "
                     f"{BODY_COLOURS[row['expected_body_color']]} | {len(bands)} : {'-'.join(bands)} | ☐ | | | |")
    counts = {split: sum(row["split"] == split for row in references) for split in SPLIT_ORDER}
    lines += ["", f"Total : {len(references)} références ({counts['test']} test, {counts['val']} val, "
                  f"{counts['train']} train). Ne jamais mélanger les sachets de test avec les autres."]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-1:]))


if __name__ == "__main__":
    main()
