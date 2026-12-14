"""Fillable PDF form to check the 43 own references, from resistor_catalog.csv.

Same content as the paper sheet (make_verification_sheet.py), but with form fields that a web
PDF viewer can fill (Firefox: open the PDF, type, then save it with Ctrl+S).
For each reference:
  - "Conforme": tick if the bands and the body are as expected;
  - "Bandes réelles": only if they differ, colours in French, in reading order
    (e.g. "marron noir noir argent marron");
  - "Corps réel": only if it differs (menu);
  - "Mesuré": multimeter value in ohms, "k" and "M" allowed (e.g. 1,02  4,7k  1M);
  - "Note": anything else.
The filled PDF is read back by code/read_verification_form.py.

Run from the project root (needs pdflatex):
  .venv/bin/python code/make_verification_form.py
Output: outputs/personal/fiche_verification.pdf
"""

import csv
import shutil
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path

from make_verification_sheet import BODY_COLOURS, CATALOGUE, SPLIT_ORDER, expected_bands, readable

OUTPUT = Path("outputs/personal/fiche_verification.pdf")
SPLIT_TITLES = {"test": "Test (ne jamais mélanger avec les autres sachets)", "val": "Val", "train": "Train"}

HEADER = r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[letterpaper,landscape,margin=1cm]{geometry}
\usepackage{array}
\usepackage[hidelinks]{hyperref}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.45}
% Form fields: one line high, thin grey border
\renewcommand{\DefaultHeightofText}{1.1em}
\renewcommand{\DefaultHeightofChoiceMenu}{1.1em}
\renewcommand{\DefaultHeightofCheckBox}{1.1em}
\newcommand{\field}[2]{\TextField[name=#1,width=#2,charsize=8pt,bordercolor=0.6 0.6 0.6]{}}
\begin{document}
\begin{Form}
{\Large\bfseries Fiche de vérification des 43 références}\par\smallskip
Cocher «~Conforme~» si les bandes et le corps sont ceux attendus. Sinon, écrire les bandes réelles
dans l'ordre de lecture («~marron noir noir argent marron~») et choisir le corps réel.
Mesuré : en ohms, «~k~» et «~M~» acceptés (1,02 \quad 4,7k \quad 1M).
Firefox : remplir, puis Ctrl+S. Relu par \texttt{code/read\_verification\_form.py}.\par
"""

TABLE_START = r"""\medskip{\bfseries %s}\par\smallskip
\footnotesize
\begin{tabular}{@{}l l r l l c l l l l@{}}
Réf & Valeur & Tol. & Corps attendu & Bandes attendues & Conforme & Bandes réelles si différent & Corps réel & Mesuré & Note \\
\hline
"""


def body_menu(name):
    """Menu of body colours (French names); left empty, it means 'as expected'."""
    choices = ",".join(["comme attendu"] + list(BODY_COLOURS.values()))
    return rf"\ChoiceMenu[combo,name={name},width=2.3cm,charsize=8pt,bordercolor=0.6 0.6 0.6]{{}}{{{choices}}}"


def row_tex(row):
    reference = row["reference_id"]
    ohms, tolerance = Decimal(row["nominal_ohm"]), int(row["tolerance_pct"])
    bands = expected_bands(ohms, tolerance)
    value = readable(ohms).replace("Ω", r"$\Omega$")
    cells = [reference.removeprefix("AI-"), value, f"{tolerance}\\,\\%", BODY_COLOURS[row["expected_body_color"]],
             f"{len(bands)} : {'-'.join(bands)}",
             rf"\CheckBox[name={reference}-ok,width=1.1em,bordercolor=0 0 0]{{}}",
             rf"\field{{{reference}-bands}}{{4.6cm}}", body_menu(f"{reference}-body"),
             rf"\field{{{reference}-ohm}}{{1.6cm}}", rf"\field{{{reference}-note}}{{3.4cm}}"]
    return " & ".join(cells) + r" \\"


def main():
    with open(CATALOGUE, encoding="utf-8") as csv_file:
        references = list(csv.DictReader(csv_file))
    references.sort(key=lambda row: (SPLIT_ORDER[row["split"]], row["reference_id"]))
    tex = [HEADER]
    for split in SPLIT_ORDER:
        rows = [row for row in references if row["split"] == split]
        if split == "val":  # test fills the first page; val and train go on the second
            tex.append(r"\newpage")
        tex.append(TABLE_START % f"{SPLIT_TITLES[split]} : {len(rows)} références")
        tex += [row_tex(row) for row in rows]
        tex.append(r"\end{tabular}\par")
    tex.append(r"\end{Form}" "\n" r"\end{document}")
    with tempfile.TemporaryDirectory() as build:
        source = Path(build) / "fiche_verification.tex"
        source.write_text("\n".join(tex) + "\n", encoding="utf-8")
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", source.name],
                       cwd=build, check=True, stdout=subprocess.DEVNULL)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(build) / "fiche_verification.pdf", OUTPUT)
    print(f"{OUTPUT}: {len(references)} references")


if __name__ == "__main__":
    main()
