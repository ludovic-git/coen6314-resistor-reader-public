"""Read the filled verification form back into resistor_catalog.csv.

The form is made by make_verification_form.py and filled in a web PDF viewer. For each
reference, this script fills the columns actual_body_color, actual_band_count,
actual_band_colors (English colour names, as in the Jaymarks classes) and measured_ohm:
  - "Conforme" ticked and no real bands written: the expected bands are taken;
  - real bands written: they are taken as written (French names, any separator);
  - body menu empty or "comme attendu": the expected body colour;
  - a note replaces the "Verify ..." note of the catalogue.
A reference with nothing filled is left empty and listed. Any word that is not a colour, or a
value that is not a number, stops the script before anything is written.
Measured values more than (tolerance + 2 %) away from the nominal value are listed, not changed.

Run from the project root:
  .venv/bin/python code/read_verification_form.py outputs/personal/fiche_verification_remplie.pdf
"""

import csv
import re
import sys
from decimal import Decimal, InvalidOperation

from pypdf import PdfReader

from make_verification_sheet import BODY_COLOURS, CATALOGUE, expected_bands

FRENCH_TO_ENGLISH = {"noir": "black", "marron": "brown", "brun": "brown", "rouge": "red", "orange": "orange",
                     "jaune": "yellow", "vert": "green", "bleu": "blue", "violet": "violet", "gris": "grey",
                     "blanc": "white", "or": "gold", "argent": "silver"}
BODY_FROM_FRENCH = {french: english for english, french in BODY_COLOURS.items()}


def band_colours(text):
    """'marron noir, noir-argent' -> ['brown', 'black', 'black', 'silver']."""
    words = [word for word in re.split(r"[\s,;/-]+", text.strip().lower()) if word]
    unknown = [word for word in words if word not in FRENCH_TO_ENGLISH]
    if unknown:
        raise ValueError(f"not a band colour: {unknown}")
    return [FRENCH_TO_ENGLISH[word] for word in words]


def ohms(text):
    """'1,02' -> 1.02, '4,7k' -> 4700, '1M' -> 1000000 (units Ω and 'ohm' allowed)."""
    clean = text.strip().replace(",", ".").replace("Ω", "").replace("ohms", "").replace("ohm", "").replace(" ", "")
    factor = {"k": Decimal(1000), "K": Decimal(1000), "M": Decimal(10) ** 6}.get(clean[-1:], Decimal(1))
    if factor != 1:
        clean = clean[:-1]
    try:
        return Decimal(clean) * factor
    except InvalidOperation:
        raise ValueError(f"not a value in ohms: {text!r}") from None


def main(form_path):
    fields = {name: field.get("/V") for name, field in PdfReader(form_path).get_fields().items()}
    with open(CATALOGUE, encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        columns, rows = reader.fieldnames, list(reader)

    missing, differ, far = [], [], []
    for row in rows:
        reference = row["reference_id"]
        ticked = fields.get(f"{reference}-ok") not in (None, "/Off", "Off", "")
        bands_text = (fields.get(f"{reference}-bands") or "").strip()
        body_text = (fields.get(f"{reference}-body") or "").strip()
        ohm_text = (fields.get(f"{reference}-ohm") or "").strip()
        note = (fields.get(f"{reference}-note") or "").strip()
        if not (ticked or bands_text or body_text not in ("", "comme attendu")):
            missing.append(reference)
            continue
        expected = [FRENCH_TO_ENGLISH[colour]
                    for colour in expected_bands(Decimal(row["nominal_ohm"]), int(row["tolerance_pct"]))]
        try:
            bands = band_colours(bands_text) if bands_text else expected
            body = row["expected_body_color"] if body_text in ("", "comme attendu") else BODY_FROM_FRENCH[body_text]
            measured = ohms(ohm_text) if ohm_text else None
        except (ValueError, KeyError) as error:
            sys.exit(f"{reference}: {error}. Nothing written; correct the form and run again.")
        row["actual_body_color"] = body
        row["actual_band_count"] = str(len(bands))
        row["actual_band_colors"] = "-".join(bands)
        row["measured_ohm"] = f"{measured.normalize():f}" if measured is not None else ""
        row["notes"] = note or "Checked"
        if bands != expected:
            differ.append(reference)
        if measured is not None:
            nominal = Decimal(row["nominal_ohm"])
            gap = abs(measured - nominal) / nominal * 100
            if gap > int(row["tolerance_pct"]) + 2:
                far.append(f"{reference}: measured {measured.normalize():f} ohm, nominal {row['nominal_ohm']}, "
                           f"gap {gap:.1f} %")

    with open(CATALOGUE, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)  # CRLF, as the catalogue
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows) - len(missing)} of {len(rows)} references written to {CATALOGUE}")
    print("Bands different from the expected ones:", ", ".join(differ) or "none")
    print("Not filled:", ", ".join(missing) or "none")
    print("Measured value far from nominal (tolerance + 2 %):", "; ".join(far) or "none")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
