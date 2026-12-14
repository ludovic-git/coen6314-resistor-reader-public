"""Review tool for the band labels of the own photos: check and correct the pre-labels.

Shows the 640 x 640 square of each train/val photo, zoomed on the resistor, with its band boxes
(numbered in order along the resistor, colour written next to each box). The labels are the
pre-labels of prelabel_own_photos.py until a photo is saved here; saving overwrites them and
records the photo in reviewed.csv.

Mouse
  drag on the photo        draw a new box
  click a box / drag it    select it / move it
  drag the right-click     pan the view
Keys
  0-9 o a                  colour of the selected box (digit colours, o = or/gold, a = argent/silver)
  c                        colours of the catalogue, in order along the resistor
  i                        reverse the reading direction (then the catalogue colours again)
  arrows / Shift+arrows    move the selected box by 1 px / widen or heighten it (Ctrl: shrink)
  Alt+arrows               move all the boxes of the photo by 1 px (Jetson: a whole shift)
  Delete                   delete the selected box
  + / - or mouse wheel     zoom in / out (the wheel zooms on the pointer)
  v                        whole square (when the resistor is outside the view)
  Tab                      iPhone <-> Jetson
  j                        Jetson boxes = iPhone boxes carried by the homography, then moved by
                           the parallax shift (done on save unless the Jetson boxes were edited by hand)
  Enter                    save both cameras and go to the next photo to review
  PageDown / PageUp        next / previous photo without saving

Run from the project root (after prelabel_own_photos.py):
  .venv/bin/python code/review_labels.py             # pass 1: iPhone (progress in reviewed.csv)
  .venv/bin/python code/review_labels.py --jetson    # pass 2: Jetson squares (progress in reviewed_jetson.csv)
"""

import argparse
import csv
import json
import tkinter as tk
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

OUT = Path("data/processed/own_photos_prelabels")
PHOTOS = Path("data/raw/own_photos")
REVIEWED = OUT / "reviewed.csv"
# YOLO classes, in the order of data/processed/jaymarks/data.yaml
COLOURS = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "grey", "white", "gold", "silver"]
FRENCH = ["noir", "marron", "rouge", "orange", "jaune", "vert", "bleu", "violet", "gris", "blanc", "or", "argent"]
DRAW = {"black": "#000000", "brown": "#8b4513", "red": "#ff0000", "orange": "#ff8c00", "yellow": "#ffff00",
        "green": "#00c000", "blue": "#0050ff", "violet": "#b000ff", "grey": "#909090", "white": "#ffffff",
        "gold": "#d4af37", "silver": "#c0c0c0"}
KEY_COLOUR = {**{str(digit): digit for digit in range(10)}, "o": 10, "a": 11}
CANVAS = 720                                # side of the view, screen pixels
START_VIEW = {"iphone": 240, "jetson": 90}  # side of the shown part of the square, image pixels
PARALLAX_SEARCH = 12                        # largest shift tried between carried boxes and the Jetson resistor, px


def read_labels(path):
    """[[x1, y1, x2, y2, class], ...] in pixels of the 640 square, from a YOLO label file."""
    boxes = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                colour, x, y, w, h = line.split()
                x, y, w, h = (float(v) * 640 for v in (x, y, w, h))
                boxes.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2, int(colour)])
    return boxes


def write_labels(path, boxes):
    lines = []
    for x1, y1, x2, y2, colour in boxes:
        x1, x2 = sorted((min(max(x1, 0), 640), min(max(x2, 0), 640)))
        y1, y2 = sorted((min(max(y1, 0), 640), min(max(y2, 0), 640)))
        lines.append(f"{colour} {(x1 + x2) / 1280:.6f} {(y1 + y2) / 1280:.6f} {(x2 - x1) / 640:.6f} {(y2 - y1) / 640:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def order_along(boxes):
    """The boxes sorted from one end of the resistor to the other (main axis of their centres)."""
    if len(boxes) < 2:
        return list(boxes)
    centres = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes])
    axis = np.linalg.svd(centres - centres.mean(0))[2][0]
    if abs(axis[0]) >= abs(axis[1]):
        axis = axis if axis[0] > 0 else -axis  # left to right, or top to bottom: a stable order
    else:
        axis = axis if axis[1] > 0 else -axis
    return [boxes[k] for k in np.argsort((centres - centres.mean(0)) @ axis)]


def carry(boxes, homography):
    """Upright boxes around the corners of the iPhone boxes once carried into the Jetson square."""
    carried = []
    for x1, y1, x2, y2, colour in boxes:
        corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]]) @ np.array(homography).T
        corners = corners[:, :2] / corners[:, 2:]
        carried.append([*corners.min(0), *corners.max(0), colour])
    return carried


def parallax_shift(iphone_image, jetson_image, boxes, homography):
    """Shift (dx, dy) that puts the carried boxes on the resistor in the Jetson square.

    The homography maps the screen plane, but the resistor lies 2-3 mm above the screen, so in
    the Jetson it shows a few pixels away from where the homography puts it (parallax: +4 to
    +5 px in x on the bench of 11 Dec.). The iPhone square, warped into the Jetson square and
    blurred to about the Jetson's sharpness, is compared with the Jetson square inside the
    carried boxes, for every shift up to PARALLAX_SEARCH px; the best correlation wins.
    """
    iphone = cv2.GaussianBlur(np.asarray(iphone_image.convert("L"), np.float32), (0, 0), 1.5)
    warped = cv2.warpPerspective(iphone, np.array(homography), (640, 640))
    jetson = cv2.GaussianBlur(np.asarray(jetson_image.convert("L"), np.float32), (0, 0), 0.7)
    inside = np.zeros((640, 640), bool)
    for x1, y1, x2, y2, _ in carry(boxes, homography):
        inside[max(int(y1), 0):int(y2) + 1, max(int(x1), 0):int(x2) + 1] = True
    ys, xs = np.nonzero(inside)
    m = PARALLAX_SEARCH
    top, bottom = max(ys.min(), m), min(ys.max() + 1, 640 - m)
    left, right = max(xs.min(), m), min(xs.max() + 1, 640 - m)
    mask = inside[top:bottom, left:right]
    template = warped[top:bottom, left:right][mask]
    template = template - template.mean()
    best = (-2.0, 0, 0)
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            seen = jetson[top + dy:bottom + dy, left + dx:right + dx][mask]
            seen = seen - seen.mean()
            score = (template * seen).sum() / (np.linalg.norm(template) * np.linalg.norm(seen) + 1e-6)
            if score > best[0]:
                best = (score, dx, dy)
    return best[1], best[2]


def carry_to_jetson_square(boxes, homography, iphone_image, jetson_image):
    """iPhone boxes carried into the Jetson square, then moved by the parallax shift."""
    if not boxes:
        return []
    dx, dy = parallax_shift(iphone_image, jetson_image, boxes, homography)
    return [[x1 + dx, y1 + dy, x2 + dx, y2 + dy, colour] for x1, y1, x2, y2, colour in carry(boxes, homography)]


def same_boxes(a, b, tolerance=0.3):
    """True when two box lists are the same (count, colours and corners within tolerance px)."""
    return len(a) == len(b) and all(
        x[4] == y[4] and max(abs(u - v) for u, v in zip(x[:4], y[:4])) <= tolerance
        for x, y in zip(order_along(a), order_along(b)))


class Review:
    def __init__(self, root, first_camera="iphone"):
        self.root = root
        self.first_camera = first_camera
        self.reviewed_file = REVIEWED if first_camera == "iphone" else OUT / "reviewed_jetson.csv"
        with open(OUT / "prelabels.csv", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["camera"] == "iphone"]
        self.reviewed = set()
        if self.reviewed_file.exists():
            with open(self.reviewed_file, newline="") as f:
                self.reviewed = {r["photo"] for r in csv.DictReader(f)}
        # photos to check first, then the complete ones, each in catalogue order
        self.photos = sorted(rows, key=lambda r: (r["status"] != "check", r["photo"]))
        self.homographies = json.loads((OUT / "homographies.json").read_text())

        left = tk.Frame(root)
        left.pack(side="left", fill="y", padx=6, pady=6)
        self.listbox = tk.Listbox(left, width=34, height=18, font=("monospace", 10), exportselection=False)
        self.listbox.pack(fill="y", expand=True)
        self.listbox.bind("<<ListboxSelect>>", lambda e: self.load(self.listbox.curselection()[0]))
        self.info = tk.Label(left, justify="left", anchor="w", font=("monospace", 10))
        self.info.pack(fill="x", pady=4)
        palette = tk.Frame(left)
        palette.pack(fill="x")
        for k, (colour, french) in enumerate(zip(COLOURS, FRENCH)):
            key = [key for key, value in KEY_COLOUR.items() if value == k][0]
            tk.Button(palette, text=f"{key} {french}", width=9, bg=DRAW[colour],
                      fg="white" if colour in ("black", "brown", "blue", "violet") else "black",
                      command=lambda k=k: self.set_colour(k)).grid(row=k // 3, column=k % 3)
        for text, command in (("Couleurs du catalogue  [c]", self.catalogue_colours),
                              ("Inverser le sens  [i]", self.reverse),
                              ("iPhone / Jetson  [Tab]", self.switch),
                              ("Jetson = iPhone reporté  [j]", self.carry_to_jetson),
                              ("Enregistrer et suivante  [Entrée]", self.save)):
            tk.Button(left, text=text, command=command, width=32).pack(pady=1)
        self.canvas = tk.Canvas(root, width=CANVAS, height=CANVAS, bg="grey20", highlightthickness=0)
        self.canvas.pack(side="left", padx=6, pady=6)

        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<ButtonPress-3>", lambda e: setattr(self, "pan_from", (e.x, e.y, *self.centre)))
        self.canvas.bind("<B3-Motion>", self.pan)
        self.canvas.bind("<MouseWheel>", lambda e: self.wheel(e, 0.8 if e.delta > 0 else 1.25))
        self.canvas.bind("<Button-4>", lambda e: self.wheel(e, 0.8))  # wheel on older Tk under X11
        self.canvas.bind("<Button-5>", lambda e: self.wheel(e, 1.25))
        for key, command in (("<Delete>", self.delete), ("<BackSpace>", self.delete), ("c", self.catalogue_colours),
                             ("i", self.reverse), ("<Tab>", self.switch), ("j", self.carry_to_jetson),
                             ("<Return>", self.save), ("<Next>", lambda: self.step(1)), ("<Prior>", lambda: self.step(-1)),
                             ("<plus>", lambda: self.zoom(0.8)), ("<KP_Add>", lambda: self.zoom(0.8)), ("<equal>", lambda: self.zoom(0.8)),
                             ("<minus>", lambda: self.zoom(1.25)), ("<KP_Subtract>", lambda: self.zoom(1.25)),
                             ("v", self.whole)):
            root.bind(key, lambda e, command=command: (command(), "break")[1])
        for key in KEY_COLOUR:
            root.bind(key, lambda e, key=key: self.set_colour(KEY_COLOUR[key]))
        for arrow, (dx, dy) in {"Left": (-1, 0), "Right": (1, 0), "Up": (0, -1), "Down": (0, 1)}.items():
            root.bind(f"<{arrow}>", lambda e, d=(dx, dy): self.nudge(*d, "move"))
            root.bind(f"<Shift-{arrow}>", lambda e, d=(dx, dy): self.nudge(*d, "grow"))
            root.bind(f"<Control-{arrow}>", lambda e, d=(dx, dy): self.nudge(*d, "shrink"))
            root.bind(f"<Alt-{arrow}>", lambda e, d=(dx, dy): self.shift_all(*d))
        self.refresh_list()
        self.load(0)

    # ------------------------------------------------------------ photos

    def refresh_list(self):
        self.listbox.delete(0, "end")
        for r in self.photos:
            mark = "✓" if r["photo"] in self.reviewed else ("?" if r["status"] == "check" else "·")
            self.listbox.insert("end", f"{mark} {r['photo'].removesuffix('_iphone')}  {r['bands_found']}/{r['bands_expected']}")

    def path(self, camera, kind):
        stem = self.row["photo"].replace("_iphone", f"_{camera}")
        if kind == "label":
            return OUT / "labels" / self.row["split"] / f"{stem}.txt"
        return next(PHOTOS.glob(f"*/640/{stem}.png"))

    def load(self, index):
        self.index = index
        self.row = self.photos[index]
        self.images = {camera: Image.open(self.path(camera, "image")).convert("RGB") for camera in ("iphone", "jetson")}
        self.boxes = {camera: read_labels(self.path(camera, "label")) for camera in ("iphone", "jetson")}
        session = self.path("iphone", "image").parent.parent.name
        self.homography = self.homographies[f"{session}/{self.row['photo'].split('_')[2]}"]
        # Jetson boxes edited by hand are kept; otherwise they are carried again from the iPhone on save
        self.jetson_edited = bool(self.boxes["jetson"]) and not same_boxes(
            self.boxes["jetson"], carry_to_jetson_square(self.boxes["iphone"], self.homography, *self.images.values()))
        self.camera = self.first_camera
        self.selected = None
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(index)
        self.listbox.see(index)
        self.canvas.focus_set()  # keys go to the photo, not to the list (arrows would change photo)
        self.reset_view()

    def step(self, direction):
        self.load((self.index + direction) % len(self.photos))

    def save(self):
        if not self.jetson_edited:
            self.carry_to_jetson()
        for camera in ("iphone", "jetson"):
            write_labels(self.path(camera, "label"), order_along(self.boxes[camera]))
        new = not self.reviewed_file.exists()
        with open(self.reviewed_file, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["photo", "time", "bands"])
            writer.writerow([self.row["photo"], datetime.now().isoformat(timespec="seconds"), len(self.boxes[self.camera])])
        self.reviewed.add(self.row["photo"])
        self.refresh_list()
        todo = [k for k, r in enumerate(self.photos) if r["photo"] not in self.reviewed]
        later = [k for k in todo if k > self.index]
        self.load((later or todo or [self.index])[0])

    # ------------------------------------------------------------ view

    def reset_view(self):
        boxes = self.boxes[self.camera]
        if boxes:
            self.centre = [float(np.mean([(b[0] + b[2]) / 2 for b in boxes])), float(np.mean([(b[1] + b[3]) / 2 for b in boxes]))]
        else:
            self.centre = [320.0, 320.0]
        self.view = START_VIEW[self.camera]
        self.draw()

    def whole(self):
        self.centre, self.view = [320.0, 320.0], 640
        self.draw()

    def wheel(self, event, factor):
        """Zoom keeping the point under the mouse in place."""
        x, y = self.to_image(event.x, event.y)
        self.view = min(max(self.view * factor, 30), 640)
        self.centre = [x - (event.x - CANVAS / 2) * self.view / CANVAS, y - (event.y - CANVAS / 2) * self.view / CANVAS]
        self.draw()

    def zoom(self, factor):
        self.view = min(max(self.view * factor, 30), 640)
        self.draw()

    def pan(self, event):
        x, y, cx, cy = self.pan_from
        scale = CANVAS / self.view
        self.centre = [cx - (event.x - x) / scale, cy - (event.y - y) / scale]
        self.draw()

    def to_canvas(self, x, y):
        scale = CANVAS / self.view
        return (x - self.centre[0]) * scale + CANVAS / 2, (y - self.centre[1]) * scale + CANVAS / 2

    def to_image(self, x, y):
        scale = CANVAS / self.view
        return (x - CANVAS / 2) / scale + self.centre[0], (y - CANVAS / 2) / scale + self.centre[1]

    def draw(self):
        x0, y0 = self.centre[0] - self.view / 2, self.centre[1] - self.view / 2
        part = self.images[self.camera].crop((round(x0), round(y0), round(x0 + self.view), round(y0 + self.view)))
        self.photo = ImageTk.PhotoImage(part.resize((CANVAS, CANVAS), Image.NEAREST if self.view < 120 else Image.BICUBIC))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        boxes = self.boxes[self.camera]
        for number, box in enumerate(order_along(boxes), start=1):
            x1, y1 = self.to_canvas(*box[:2])
            x2, y2 = self.to_canvas(*box[2:4])
            chosen = box is self.selected
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="magenta" if chosen else "cyan", width=3 if chosen else 1)
            # small number with a patch of the box's colour; the colour names are listed on the left
            text = self.canvas.create_text(x1, y1 - 2, anchor="sw", text=str(number), font=("", 8, "bold"),
                                           fill="white" if COLOURS[box[4]] in ("black", "brown", "blue", "violet") else "black")
            back = self.canvas.create_rectangle(self.canvas.bbox(text), fill=DRAW[COLOURS[box[4]]], outline="white")
            self.canvas.tag_lower(back, text)
        expected = self.row["expected"].split("-")
        found = [COLOURS[b[4]] for b in order_along(boxes)]
        self.info.configure(text=f"{self.row['photo'].removesuffix('_iphone')}   {self.row['split']}\n"
                                 f"vue : {self.camera}{'' if self.camera == 'iphone' or not self.jetson_edited else ' (modifiée)'}\n"
                                 f"catalogue : {'-'.join(FRENCH[COLOURS.index(c)] for c in expected)}\n"
                                 f"boîtes    : {'-'.join(FRENCH[COLOURS.index(c)] for c in found) or '—'}\n"
                                 f"            ({' '.join(f'{n}={FRENCH[COLOURS.index(c)]}' for n, c in enumerate(found, 1))})\n"
                                 f"{len(boxes)}/{len(expected)} bandes")

    # ------------------------------------------------------------ editing

    def edited(self):
        if self.camera == "jetson":
            self.jetson_edited = True
        self.draw()

    def box_at(self, x, y):
        inside = [b for b in self.boxes[self.camera] if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        return min(inside, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if inside else None  # smallest on top

    def press(self, event):
        x, y = self.to_image(event.x, event.y)
        self.selected = self.box_at(x, y)
        self.start = (x, y)
        self.moved_from = list(self.selected[:4]) if self.selected else None
        self.new_box = None
        self.draw()

    def drag(self, event):
        x, y = self.to_image(event.x, event.y)
        if self.selected:
            dx, dy = x - self.start[0], y - self.start[1]
            x1, y1, x2, y2 = self.moved_from
            self.selected[:4] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
            self.edited()
        else:
            self.draw()
            self.canvas.create_rectangle(*self.to_canvas(*self.start), event.x, event.y, outline="yellow")
            self.new_box = (self.start, (x, y))

    def release(self, event):
        if self.new_box:
            (x1, y1), (x2, y2) = self.new_box
            if abs(x2 - x1) * CANVAS / self.view > 4 and abs(y2 - y1) * CANVAS / self.view > 4:
                box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), self.next_colour()]
                self.boxes[self.camera].append(box)
                self.selected = box
            self.new_box = None
            self.edited()

    def next_colour(self):
        """A new box takes the catalogue colour of the first band not yet used, black otherwise."""
        used = [COLOURS[b[4]] for b in self.boxes[self.camera]]
        for colour in self.row["expected"].split("-"):
            if colour in used:
                used.remove(colour)
            else:
                return COLOURS.index(colour)
        return 0

    def delete(self):
        if self.selected:
            self.boxes[self.camera].remove(self.selected)
            self.selected = None
            self.edited()

    def nudge(self, dx, dy, how):
        if not self.selected:
            return
        b = self.selected
        if how == "move":
            b[:4] = [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy]
        else:  # grow or shrink symmetrically, by 1 px on each side
            sign = 1 if how == "grow" else -1
            gx, gy = abs(dx) * sign, abs(dy) * sign
            if b[2] - b[0] + 2 * gx > 1 and b[3] - b[1] + 2 * gy > 1:
                b[:4] = [b[0] - gx, b[1] - gy, b[2] + gx, b[3] + gy]
        self.edited()

    def shift_all(self, dx, dy):
        for b in self.boxes[self.camera]:
            b[:4] = [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy]
        self.edited()

    def set_colour(self, colour):
        if self.selected:
            self.selected[4] = colour
            self.edited()

    def catalogue_colours(self, reverse=False):
        """Catalogue colours on the boxes in order along the resistor (when the counts match)."""
        boxes = order_along(self.boxes[self.camera])
        expected = self.row["expected"].split("-")
        if len(boxes) != len(expected):
            self.info.configure(text=self.info.cget("text") + f"\n! {len(boxes)} boîtes pour {len(expected)} bandes")
            return
        for box, colour in zip(boxes, expected[::-1] if reverse else expected):
            box[4] = COLOURS.index(colour)
        self.edited()

    def reverse(self):
        boxes = order_along(self.boxes[self.camera])
        now = [COLOURS[b[4]] for b in boxes]
        expected = self.row["expected"].split("-")
        self.catalogue_colours(reverse=(now == expected))

    def switch(self):
        self.camera = "jetson" if self.camera == "iphone" else "iphone"
        self.selected = None
        self.reset_view()

    def carry_to_jetson(self):
        self.boxes["jetson"] = carry_to_jetson_square(self.boxes["iphone"], self.homography, *self.images.values())
        self.jetson_edited = False
        self.draw()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jetson", action="store_true", help="second pass: open every photo on its Jetson square")
    args = parser.parse_args()
    root = tk.Tk()
    root.title("Relecture des labels — photos perso train/val" + (" — Jetson" if args.jetson else ""))
    Review(root, "jetson" if args.jetson else "iphone")
    root.mainloop()


if __name__ == "__main__":
    main()
