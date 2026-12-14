#!/usr/bin/env python3
# Comments translated from French and rewritten with an AI assistant for the submission.
"""Backgrounds for the screen bench: desk, table and workshop surfaces seen from
above, shown on the LG screen under the resistor.

Two sources, both free of rights:
  - Poly Haven textures (CC0 licence, https://polyhaven.com/license), 2k, "Diffuse" map;
  - a few workshop surfaces drawn by this script (cutting mat, antistatic mat, graph
    paper, perfboard, printed circuit board), fixed seed.

    python3 code/fetch_backgrounds.py

Writes data/backgrounds/*.jpg (not in git) and data/backgrounds/sources.csv (in git):
name, origin, authors, licence, URL, SHA-256 fingerprint, contrast.

Backgrounds that are too plain are set aside (moved to data/backgrounds/rejected/): on
the screen, a plain surface lets the screen pixels show under the resistor.
Rule: standard deviation of the luminance < MIN_STD on the image scaled to 512 px.
"""
import csv
import hashlib
import json
import random
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageStat

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "backgrounds"
USER_AGENT = "coen6314-capture-bench/1.0"  # Poly Haven asks for a client name
SIZE = (2048, 2048)
MIN_STD = 9.0  # below this, the background is too plain (measured on 2026-12-11 on the first 24)

POLYHAVEN = [
    # desks, tables, boards and wooden floors
    "dark_wood", "kitchen_wood", "lacquered_cherry_wood", "oak_veneer_01", "american_walnut_veneer",
    "grey_oak_veneer_01", "coated_pine", "laminate_floor_02", "black_painted_planks",
    "fine_grained_wood", "bamboo_veneer", "plank_flooring", "plank_flooring_02", "plank_flooring_03",
    "herringbone_parquet", "diagonal_parquet", "rectangular_parquet", "wooden_floor_01",
    "wooden_floor_02", "old_wooden_floor_01", "raw_wooden_floor_01", "oak_wood_planks",
    "oriented_strand_board", "dark_wooden_planks", "hinoki_planks", "japanese_cedar_planks",
    "distressed_painted_planks", "dark_paneled_wood", "laminate_floor", "laminate_floor_03",
    # metal workbenches, desk mats, tiles
    "metal_plate", "metal_plate_02", "blue_metal_plate", "brown_leather", "leather_white",
    "fabric_leather_02", "interior_tiles", "terrazzo_tiles", "floor_tiles_06", "long_white_tiles",
    "old_linoleum_flooring_01", "rough_concrete", "polystyrene",
    # fabrics (tablecloths, bags, clothes lying on the table)
    "rough_linen", "denim_fabric", "denim_fabric_03", "gingham_check", "fabric_pattern_05",
    "fabric_pattern_07", "floral_jacquard", "quatrefoil_jacquard_fabric", "curly_teddy_checkered",
    "book_pattern", "poly_wool_herringbone", "hessian_380", "ribbed_corduroy", "waffle_pique_cotton",
]


def get_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def download(url, dest):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        dest.write_bytes(response.read())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contrast(path):
    """Standard deviation of the luminance (0-255) on the image scaled to 512 x 512."""
    grey = Image.open(path).convert("L").resize((512, 512))
    return ImageStat.Stat(grey).stddev[0]


# ---------------------------------------------------- drawn surfaces

def cutting_mat(rng):
    img = Image.new("RGB", SIZE, (34, 110, 74))
    d = ImageDraw.Draw(img)
    for i in range(0, SIZE[0], 40):               # 1 cm grid
        width = 3 if i % 400 == 0 else 1
        d.line([(i, 0), (i, SIZE[1])], fill=(190, 225, 200), width=width)
        d.line([(0, i), (SIZE[0], i)], fill=(190, 225, 200), width=width)
    for _ in range(25):                           # cutter marks
        x, y = rng.randrange(SIZE[0]), rng.randrange(SIZE[1])
        d.line([(x, y), (x + rng.randint(-400, 400), y + rng.randint(-400, 400))], fill=(60, 135, 95), width=2)
    return img


def esd_mat(rng):
    img = Image.new("RGB", SIZE, (60, 92, 140))
    pixels = img.load()
    for _ in range(200000):                       # rubber grain
        x, y = rng.randrange(SIZE[0]), rng.randrange(SIZE[1])
        v = rng.randint(-12, 12)
        r, g, b = pixels[x, y]
        pixels[x, y] = (r + v, g + v, b + v)
    d = ImageDraw.Draw(img)
    d.ellipse([1700, 1700, 1800, 1800], fill=(200, 200, 205))  # grounding stud
    return img.filter(ImageFilter.GaussianBlur(0.8))


def graph_paper(rng):
    img = Image.new("RGB", SIZE, (246, 244, 236))
    d = ImageDraw.Draw(img)
    for i in range(0, SIZE[0], 20):
        colour = (150, 185, 210) if i % 100 == 0 else (200, 220, 232)
        d.line([(i, 0), (i, SIZE[1])], fill=colour)
        d.line([(0, i), (SIZE[0], i)], fill=colour)
    return img


def perfboard(rng):
    img = Image.new("RGB", SIZE, (196, 150, 88))
    d = ImageDraw.Draw(img)
    for x in range(30, SIZE[0], 50):              # holes at a 2.54 mm pitch (enlarged)
        for y in range(30, SIZE[1], 50):
            d.ellipse([x - 13, y - 13, x + 13, y + 13], fill=(184, 115, 51))
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(40, 30, 20))
    return img


def pcb(rng):
    img = Image.new("RGB", SIZE, (22, 92, 48))
    d = ImageDraw.Draw(img)
    for _ in range(140):                          # right-angle tracks and pads
        x, y = rng.randrange(SIZE[0]), rng.randrange(SIZE[1])
        for _ in range(rng.randint(2, 5)):
            if rng.random() < 0.5:
                nx, ny = x + rng.randint(-300, 300), y
            else:
                nx, ny = x, y + rng.randint(-300, 300)
            d.line([(x, y), (nx, ny)], fill=(60, 150, 80), width=rng.choice([6, 10, 14]))
            x, y = nx, ny
        d.ellipse([x - 14, y - 14, x + 14, y + 14], fill=(205, 175, 90))
    return img


DRAWN = {"cutting_mat": cutting_mat, "esd_mat": esd_mat, "graph_paper": graph_paper,
         "perfboard": perfboard, "pcb": pcb}  # esd_mat and graph_paper are set aside by MIN_STD


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rejected").mkdir(exist_ok=True)
    candidates = []
    for asset in POLYHAVEN:
        dest = OUT / f"polyhaven_{asset}.jpg"
        if not dest.exists() and not (OUT / "rejected" / dest.name).exists():
            files = get_json(f"https://api.polyhaven.com/files/{asset}")
            try:
                url = files["Diffuse"]["2k"]["jpg"]["url"]
            except KeyError:
                print(f"! {asset} : pas de carte Diffuse 2k en JPEG, ignoré")
                continue
            download(url, dest)
        info = get_json(f"https://api.polyhaven.com/info/{asset}")
        candidates.append((dest, {"origin": "Poly Haven", "name": info["name"],
                                  "authors": "; ".join(info.get("authors", {})), "license": "CC0",
                                  "url": f"https://polyhaven.com/a/{asset}"}))
    rng = random.Random(6314)
    for name, draw in DRAWN.items():
        dest = OUT / f"drawn_{name}.jpg"
        draw(rng).save(dest, quality=92)
        candidates.append((dest, {"origin": "code/fetch_backgrounds.py (graine 6314)", "name": name,
                                  "authors": "", "license": "dessiné par le script", "url": ""}))
    rows = []
    for dest, row in candidates:
        if not dest.exists():  # set aside by an earlier run
            dest = OUT / "rejected" / dest.name
        score = contrast(dest)
        if score < MIN_STD:
            if dest.parent == OUT:
                dest.rename(OUT / "rejected" / dest.name)  # moved, not deleted
            print(f"✗ {dest.name} trop uni ({score:.1f})")
            continue
        if dest.parent != OUT:  # apply the rule again (if MIN_STD was lowered)
            dest = dest.rename(OUT / dest.name)
        rows.append({"file": dest.name, **row, "sha256": sha256(dest), "contrast": f"{score:.1f}"})
        print(f"✓ {dest.name} ({score:.1f})")
    with open(OUT / "sources.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} fonds gardés dans {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
