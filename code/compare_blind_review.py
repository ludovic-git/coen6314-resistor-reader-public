"""Compare the blind-review readings of the Jaymarks mismatches with the labels and the file names.

For each reviewed image, three colour sequences are compared, all in the band order of the
review page (order_bands): the student's reading, the labelled colours, and the colours
expected from the value in the file name (in either reading direction, since the page
numbers the bands from an arbitrary end).

Categories, checked in this order:
  not readable            a band read as "?", or the whole image marked "drop"
  reading = file name     the label is wrong; the file name is confirmed
  reading = label         both humans see the same colours, which contradict the file name
  reading ~ file name     equal to the file name except for colour pairs the student found
                          hard to tell apart (AMBIGUOUS_PAIRS), or an uncertain band ("green?")
  reading ~ label         the same, against the label
  neither

A resistor is "reliable" when at least RELIABLE_MIN_PHOTOS of its 10 photos support its
file name: exact match in the value check, or "reading = file name" in this review.

Needs data/corrections/jaymarks_blind_review.csv (the answers), the review key and the value check.
Run from the project root:
  .venv/Scripts/python code/compare_blind_review.py
Outputs:
  outputs/jaymarks/review/blind_review_comparison.csv
  outputs/jaymarks/review/blind_review_comparison.txt
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

ANSWERS_PATH = Path("data/corrections/jaymarks_blind_review.csv")
KEY_PATH = Path("outputs/jaymarks/review/blind_review_key.csv")
VALUE_CHECK_PATH = Path("outputs/jaymarks/audit/value_check.csv")
OUTPUT_DIR = Path("outputs/jaymarks/review")

# Pairs the student said they could not always tell apart (answer of 2026-10-27).
AMBIGUOUS_PAIRS = [{"blue", "green"}, {"brown", "violet"}, {"silver", "grey"}, {"orange", "red"}]
RELIABLE_MIN_PHOTOS = 8
CATEGORY_ORDER = ["reading = file name", "reading ~ file name", "reading = label", "reading ~ label",
                  "neither", "not readable"]


def same_up_to_ambiguity(colours_a, colours_b):
    """Same length, and every difference is a pair of colours that are hard to tell apart."""
    return len(colours_a) == len(colours_b) and all(
        a == b or {a, b} in AMBIGUOUS_PAIRS for a, b in zip(colours_a, colours_b))


def categorise(reading_tokens, labelled, expected):
    """Category of one image, and the labelled colours of the outlines that really are bands."""
    if "drop" in reading_tokens or "?" in reading_tokens:
        return "not readable", labelled
    if len(reading_tokens) != len(labelled):
        return "neither", labelled
    # "x" = the outline is not a band: remove it from both the reading and the label.
    band_labels = [colour for colour, token in zip(labelled, reading_tokens) if token != "x"]
    tokens = [token for token in reading_tokens if token != "x"]
    has_uncertain_band = any(token.endswith("?") for token in tokens)
    reading = [token.rstrip("?") for token in tokens]
    expected_either_way = [expected, expected[::-1]]

    if not has_uncertain_band and reading in expected_either_way:
        return "reading = file name", band_labels
    if not has_uncertain_band and reading == band_labels:
        return "reading = label", band_labels
    if any(same_up_to_ambiguity(reading, sequence) for sequence in expected_either_way):
        return "reading ~ file name", band_labels
    if same_up_to_ambiguity(reading, band_labels):
        return "reading ~ label", band_labels
    return "neither", band_labels


def main():
    with open(ANSWERS_PATH, encoding="utf-8") as csv_file:
        answer_of = {row["review_id"]: row for row in csv.DictReader(csv_file)}
    with open(KEY_PATH, encoding="utf-8") as csv_file:
        source_of = {row["review_id"]: row["source_name"] for row in csv.DictReader(csv_file)}
    with open(VALUE_CHECK_PATH, encoding="utf-8") as csv_file:
        check_of = {row["source_name"]: row for row in csv.DictReader(csv_file)}

    results = []
    for review_id, answer in answer_of.items():
        check = check_of[source_of[review_id]]
        category, band_labels = categorise(answer["reading"].split(), check["labelled"].split(),
                                           check["expected"].split())
        results.append({
            "review_id": review_id,
            "source_name": check["source_name"],
            "resistor": check["resistor"],
            "expected_from_file_name": check["expected"],
            "labelled": " ".join(band_labels),
            "reading": answer["reading"],
            "category": category,
        })

    # Support for each resistor's file name: exact matches outside the review + confirmed in it.
    reviewed = {result["source_name"] for result in results}
    support = Counter(check["resistor"] for check in check_of.values()
                      if check["status"] == "exact match" and check["source_name"] not in reviewed)
    support.update(result["resistor"] for result in results if result["category"] == "reading = file name")
    for result in results:
        result["file_name_support"] = f"{support[result['resistor']]}/10"
        result["resistor_reliable"] = support[result["resistor"]] >= RELIABLE_MIN_PHOTOS

    results.sort(key=lambda result: (result["resistor"], result["review_id"]))
    with open(OUTPUT_DIR / "blind_review_comparison.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    summary = [f"Reviewed images: {len(results)}"]
    counts = Counter(result["category"] for result in results)
    for category in CATEGORY_ORDER:
        reliable = sum(r["category"] == category and r["resistor_reliable"] for r in results)
        summary.append(f"  {category:<22} {counts[category]:>3}   (of which on a reliable resistor: {reliable})")
    summary.append("")
    summary.append("Per resistor (review id: category):")
    by_resistor = defaultdict(list)
    for result in results:
        by_resistor[result["resistor"]].append(result)
    for resistor, photos in sorted(by_resistor.items()):
        summary.append(f"  {resistor:<12} file name support {photos[0]['file_name_support']:>5}   "
                       f"expected {photos[0]['expected_from_file_name']}")
        for photo in photos:
            summary.append(f"      {photo['review_id']}  {photo['category']:<21} label: {photo['labelled']:<34} "
                           f"reading: {photo['reading']}")
    summary_text = "\n".join(summary)
    (OUTPUT_DIR / "blind_review_comparison.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
