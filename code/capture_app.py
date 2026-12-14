#!/usr/bin/env python3
# Comments translated from French and rewritten with an AI assistant for the submission.
"""Capture app for the own photos: choose the resistor, take the Jetson + iPhone
pair, see both photos, and change the background shown under the resistor on the
LG screen at every shot. (The interface itself is in French.)

"Connexions" panel: status and connect button for the Jetson (editable address;
"Chercher" finds it again on the network if its address changed), the iPhone
(Wi-Fi address) and the Bluetooth shutter ("Lancer" starts it and leaves it running
after the app). Before shooting: Lumina open and locked, Jetson LED covered, lamp set.

    .venv/bin/python code/capture_app.py

Jetson settings: "Réglages Jetson" panel (automatic, or fixed exposure / gain / ISP;
"Essai Jetson seule" to see the result); they are kept in data/reglages/jetson_settings.json.
640 copies: 640 x 640 square cut from each photo, at the original resolution.

Shortcut: Space = take the photo.
Photos: data/raw/own_photos/<session>/ (session = today's date by default), same
naming and same manifest as code/capture_session.py, plus the name of the background shown.
Backgrounds: data/backgrounds/ (code/fetch_backgrounds.py).
"""
import argparse
import asyncio
import csv
import io
import json
import os
import random
import re
import shlex
import subprocess
import threading
import tkinter as tk
from tkinter import messagebox
import types
from datetime import date, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageTk

import capture_session as cs
import jetson_camera_calibration as jcc
import letterbox as lb
from iphone_shot import IP_CACHE

BACKGROUNDS = cs.ROOT / "data" / "backgrounds"
SHUTTER = Path(__file__).resolve().parent / "ble_shutter.py"
SHUTTER_LOG = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "ble_shutter.log"
GREEN, ORANGE, RED = "#1a7f37", "#b35900", "#c62828"
ORIGINAL_PREVIEW = (480, 360)  # the whole photo, scaled down, with the cut square in red
CROP_PREVIEW = (360, 360)      # the cut 640 x 640 square, slightly scaled down
CROP = 640                     # side of the square cut from the photo, in original pixels
CHART_CSV = cs.ROOT / "outputs" / "calibration" / "colour_chart_v1.csv"
SETUP_ROOT = cs.ROOT / "data" / "reglages"  # photos of the set-up mode, kept apart from the dataset
CHART_POSITION = SETUP_ROOT / "chart_position.json"  # centre and size of the chart on the screen
JETSON_SETTINGS = SETUP_ROOT / "jetson_settings.json"
SETTING_KEYS = ("jetson_exposure_ms", "jetson_gain", "jetson_isp_gain", "jetson_wbmode")
# white balance of nvarguscamerasrc; on the bench (LG screen, 11 Dec.), "fluorescent" gives neutral
# greys, "auto" pulls towards pinkish red
WB_MODES = {"auto": 1, "incandescent": 2, "fluorescent": 3, "fluo. chaud": 4, "lumière du jour": 5,
            "nuageux": 6, "crépuscule": 7, "ombre": 8}
# LG screen driven from a terminal (remote set-up): write "mire" (chart), "blanc" (white), "fonds"
# (backgrounds), "grille" (grid), "noir" (black), "repere" (placement square) or "paire" (trial pair)
SCREEN_CMD = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "capture_app_screen"  # Jetson settings chosen in the app


PLACEMENT = SETUP_ROOT / "placement.json"  # where to place the resistor (screen) and where to cut (photos)


def placement():
    """{"screen": {"cx", "cy", "size"} as fractions of the LG screen, "jetson"/"iphone": [x, y] in pixels
    of the upright photo}; the centre everywhere until something is set."""
    return json.loads(PLACEMENT.read_text()) if PLACEMENT.exists() else {}


def crop_box(width, height, camera=None):
    """CROP x CROP square around the place where the resistor lies in this camera's photo
    (centre of the photo by default), in original pixels, kept inside the photo."""
    cx, cy = placement().get(camera) or (width / 2, height / 2)
    left = min(max(round(cx - CROP / 2), 0), width - CROP)
    top = min(max(round(cy - CROP / 2), 0), height - CROP)
    return left, top, left + CROP, top + CROP


def crop_640(image, camera=None):
    """640 x 640 square cut from the upright photo, without scaling or black borders."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    box = crop_box(*image.size, camera)
    return image.crop(box), box


def sharpen(image):
    """Soft sharpening of the Jetson copies (chosen on 2026-12-11): 3 x 3 median against the noise, then
    a light unsharp mask. Applied to the original pixels of the square, never to the original photo."""
    return image.filter(ImageFilter.MedianFilter(3)).filter(
        ImageFilter.UnsharpMask(radius=2, percent=120, threshold=2))


SHARPEN_NOTE = "median 3 + unsharp r2 120% t2"


def photo_stats(image):
    """Mean brightness and share of burned pixels (all three channels at the Jetson's ceiling)."""
    a = np.asarray(image.convert("RGB"), dtype=float)
    return a.mean(), float((a.min(axis=2) >= jcc.BURNED_LEVEL).mean())


def screen_geometry(name):
    """Size and position of a screen (e.g. DP-1) from xrandr: (width, height, x, y)."""
    out = subprocess.run(["xrandr", "--listmonitors"], capture_output=True, text=True).stdout
    m = re.search(rf"(\d+)/\d+x(\d+)/\d+\+(\d+)\+(\d+)\s+{re.escape(name)}\b", out)
    return tuple(int(v) for v in m.groups()) if m else None


def chart_position():
    """Centre (fraction of the screen) and size (fraction of the largest possible) of the chart."""
    if CHART_POSITION.exists():
        return json.loads(CHART_POSITION.read_text())
    return {"cx": 0.5, "cy": 0.5, "size": 0.9}


class BackgroundWindow:
    """Borderless full-screen window on the LG screen that shows a random background."""

    def __init__(self, root, geometry, seed):
        self.files = sorted(BACKGROUNDS.glob("*.jpg"))
        if not self.files:
            raise SystemExit("Aucun fond : lancer d'abord python3 code/fetch_backgrounds.py")
        width, height, x, y = geometry
        self.size = (width, height)
        self.rng = random.Random(seed)
        self.window = tk.Toplevel(root)
        self.window.overrideredirect(True)
        self.window.geometry(f"{width}x{height}+{x}+{y}")
        self.label = tk.Label(self.window, bg="black", bd=0)
        self.label.pack(fill="both", expand=True)
        self.current = None
        self.base = None

    def show(self, image, marker):
        """Show image; marker = the resistor's placement square on top (never during the shot)."""
        self.base = image
        if marker:
            image = image.copy()
            draw = ImageDraw.Draw(image)
            place = placement().get("screen", {"cx": 0.5, "cy": 0.5, "size": 0.12})
            half = place["size"] * self.size[0] / 2
            cx, cy = place["cx"] * self.size[0], place["cy"] * self.size[1]
            for grow, colour in ((6, "black"), (0, "white"), (-6, "black")):  # visible on every background
                r = half + grow
                draw.rectangle([cx - r, cy - r, cx + r, cy + r], outline=colour, width=6)
        self.photo = ImageTk.PhotoImage(image)
        self.label.configure(image=self.photo)

    def hide_marker(self):
        if self.base is not None:
            self.show(self.base, marker=False)

    def next(self):
        choices = [f for f in self.files if f != self.current]
        self.current = self.rng.choice(choices)
        self.show(ImageOps.fit(Image.open(self.current).convert("RGB"), self.size), marker=True)  # fills the screen
        return self.current.name

    def show_grid(self):
        """Labelled grid (in % of the screen), to find where the resistor is."""
        width, height = self.size
        image = Image.new("RGB", self.size, "white")
        draw = ImageDraw.Draw(image)
        try:
            from PIL import ImageFont
            font = ImageFont.load_default(size=30)
        except TypeError:
            font = None
        for i in range(0, 101, 5):
            bold = i % 10 == 0
            x, y = i * (width - 1) / 100, i * (height - 1) / 100
            draw.line([x, 0, x, height], fill="black" if bold else "#999", width=4 if bold else 2)
            draw.line([0, y, width, y], fill="black" if bold else "#999", width=4 if bold else 2)
        for i in range(10, 100, 10):
            for j in range(10, 100, 10):
                draw.text((i * width / 100 + 6, j * height / 100 + 4), f"{i},{j}", fill="red", font=font)
        self.current = None
        self.show(image, marker=False)

    def show_chart(self):
        """Show the chart (same patches as the printed chart v1), enlarged to the whole screen."""
        with open(CHART_CSV, newline="") as f:
            patches = [{k: (v if k in ("name", "srgb") else float(v)) for k, v in p.items()}
                       for p in csv.DictReader(f)]
        left = min(p["x_mm"] for p in patches)
        right = max(p["x_mm"] + p["width_mm"] for p in patches)
        bottom = min(p["y_mm"] for p in patches)
        top = max(p["y_mm"] + p["height_mm"] for p in patches)
        place = chart_position()
        scale = place["size"] * min(self.size[0] / (right - left), self.size[1] / (top - bottom))  # px/mm
        dx = place["cx"] * self.size[0] - (right - left) * scale / 2
        dy = place["cy"] * self.size[1] - (top - bottom) * scale / 2
        image = Image.new("RGB", self.size, "white")
        draw = ImageDraw.Draw(image)
        for p in patches:  # the CSV counts y from the bottom of the page
            x = dx + (p["x_mm"] - left) * scale
            y = dy + (top - p["y_mm"] - p["height_mm"]) * scale
            draw.rectangle([x, y, x + p["width_mm"] * scale, y + p["height_mm"] * scale],
                           fill=p["srgb"], outline="black", width=3)
        self.current = None
        self.show(image, marker=False)
        return "colour_chart_v1 (écran)"

    def show_white(self):
        """All-white screen, for the "white sheet" photo (lighting reference)."""
        self.current = None
        self.show(Image.new("RGB", self.size, "white"), marker=False)
        return "blanc (écran)"


class App:
    def __init__(self, root, args):
        self.root = root
        saved = json.loads(JETSON_SETTINGS.read_text()) if JETSON_SETTINGS.exists() else {}
        args.jetson_wbmode = None
        for key in SETTING_KEYS:
            if getattr(args, key) is None:
                setattr(args, key, saved.get(key))  # nothing saved: automatic mode
        if not args.jetson_extra:
            # other nvarguscamerasrc options (sharpness, denoising, saturation), checked as on the command line
            args.jetson_extra = [o for o in saved.get("jetson_extra", []) if re.fullmatch(r"[a-z-]+=[\w.\" -]+", o)]
        self.jetson_args = args
        session_args = types.SimpleNamespace(
            session=args.session, lighting="5000K", jetson=args.jetson,
            jetson_exposure_ms=args.jetson_exposure_ms, jetson_gain=args.jetson_gain,
            jetson_isp_gain=args.jetson_isp_gain or 1, jetson_wbmode=args.jetson_wbmode,
            jetson_extra=args.jetson_extra)
        # two sessions: the real photos, and the set-up mode (separate folder, data/reglages/)
        self.sessions = {"photos": cs.Session(session_args), "réglage": cs.Session(session_args, SETUP_ROOT)}
        for session in self.sessions.values():
            session.log = lambda msg: root.after(0, self.log, msg)
        self.session = self.sessions["photos"]
        self.chart_pinned = False  # chart or white screen left on screen during set-up
        self.pinned = None  # "chart", "white" or None
        with open(cs.CATALOG, newline="") as f:
            self.catalog = list(csv.DictReader(f))

        # asyncio loop in a separate thread: the interface does not freeze during a shot
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

        geometry = screen_geometry(args.screen)
        self.background = BackgroundWindow(root, geometry, args.seed) if geometry else None
        self.build_ui()
        if self.background is None:
            self.log(f"! écran {args.screen} introuvable : pas de fond affiché")
        else:
            self.background_name = self.background.next()
            self.log(f"Fond : {self.background_name}")
        self.show_folder()
        self.refresh_list()
        if args.jetson == "auto":
            self.find_jetson()
        else:
            self.connect_jetson()
        self.connect_iphone()
        self.poll_shutter()
        self.poll_screen_cmd()

    # ------------------------------------------------------------ interface

    def build_ui(self):
        self.root.title("Prise de vue — Resistor Reader")
        left = tk.Frame(self.root, padx=8, pady=8)
        left.pack(side="left", fill="y")
        right = tk.Frame(self.root, padx=8, pady=8)
        right.pack(side="left", fill="both", expand=True)

        self.folder_label = tk.Label(left, font=("", 11, "bold"), anchor="w")
        self.folder_label.pack(anchor="w")
        self.setup_mode = tk.BooleanVar(value=False)
        tk.Checkbutton(left, text="Mode réglage (photos à part, hors dataset)", variable=self.setup_mode,
                       command=self.toggle_mode).pack(anchor="w")
        chart = tk.LabelFrame(left, text="Mire sur l'écran LG", padx=4, pady=2)
        chart.pack(anchor="w", fill="x")
        self.chart_button = tk.Button(chart, text="Afficher la mire", command=self.toggle_chart, width=14)
        self.chart_button.grid(row=0, column=0)
        self.white_button = tk.Button(chart, text="Écran blanc", command=self.toggle_white, width=14)
        self.white_button.grid(row=1, column=0)
        for col, (text, move) in enumerate((("←", (-0.03, 0, 0)), ("→", (0.03, 0, 0)), ("↑", (0, -0.03, 0)),
                                            ("↓", (0, 0.03, 0)), ("+", (0, 0, 0.1)), ("−", (0, 0, -0.1))), start=1):
            tk.Button(chart, text=text, width=2,
                      command=lambda m=move: self.move_chart(*m)).grid(row=0, column=col)

        links = tk.LabelFrame(left, text="Connexions", padx=4, pady=4)
        links.pack(anchor="w", fill="x", pady=(4, 8))
        self.state = {}
        host = self.session.host.split("@")[-1]
        if host == "auto":
            host = cs.JETSON_CACHE.read_text().strip() if cs.JETSON_CACHE.exists() else ""
        self.jetson_addr = tk.StringVar(value=host)
        self.iphone_addr = tk.StringVar(value=IP_CACHE.read_text().strip() if IP_CACHE.exists() else "")
        rows = (("Jetson", self.jetson_addr, (("Connecter", self.connect_jetson), ("Chercher", self.find_jetson))),
                ("iPhone", self.iphone_addr, (("Connecter", self.connect_iphone),)),
                ("Déclencheur", None, (("Lancer", self.start_shutter),)))
        for line, (name, address, actions) in enumerate(rows):
            tk.Label(links, text=name, width=11, anchor="w").grid(row=line, column=0, sticky="w")
            self.state[name] = tk.Label(links, text="● ?", fg=ORANGE, width=16, anchor="w")
            self.state[name].grid(row=line, column=1, sticky="w")
            if address is not None:
                tk.Entry(links, textvariable=address, width=13).grid(row=line, column=2)
            for col, (text, command) in enumerate(actions, start=3):
                tk.Button(links, text=text, command=command).grid(row=line, column=col, padx=1)
        self.build_jetson_settings(left)
        self.split = tk.StringVar(value="train")
        self.piece = tk.StringVar(value="a")
        self.lighting = tk.StringVar(value="5000K")
        self.small = tk.BooleanVar(value=False)
        for label, var, values in (("Ensemble", self.split, ("train", "val", "test")),
                                   ("Pièce", self.piece, ("a", "b", "c")),
                                   ("Éclairage", self.lighting, ("5000K", "2700K"))):
            row = tk.Frame(left)
            row.pack(anchor="w", pady=2)
            tk.Label(row, text=label, width=9, anchor="w").pack(side="left")
            for value in values:
                tk.Radiobutton(row, text=value, variable=var, value=value,
                               command=self.refresh_list).pack(side="left")
        tk.Checkbutton(left, text="résistance petite dans le cadre", variable=self.small).pack(anchor="w")

        tk.Label(left, text="Référence  (✓ = paire déjà prise pour a, b, c à cet éclairage)").pack(anchor="w", pady=(8, 0))
        self.refs = tk.Listbox(left, width=52, height=16, font=("monospace", 10), exportselection=False)
        self.refs.pack(anchor="w")
        self.refs.bind("<<ListboxSelect>>", lambda e: self.first_missing_piece())

        self.buttons = []
        for text, command in (("Prendre la photo  [Espace]", lambda: self.shoot("photo")),
                              ("Refaire la dernière", self.redo),
                              ("Mire début", lambda: self.shoot("chart", "start")),
                              ("Mire fin", lambda: self.shoot("chart", "end")),
                              ("Feuille blanche", lambda: self.shoot("flat")),
                              ("Mise au point Jetson", self.focus),
                              ("Paire d'essai", lambda: self.shoot("test")),
                              ("Changer le fond", self.change_background)):
            button = tk.Button(left, text=text, command=command, width=30)
            button.pack(anchor="w", pady=1)
            self.buttons.append(button)
        self.buttons[0].configure(font=("", 11, "bold"))
        self.root.bind("<space>", lambda e: self.shoot("photo"))

        pictures = tk.Frame(right)
        pictures.pack(anchor="w")
        self.previews, self.titles = {}, {}
        self.originals = {}
        self.blank = ImageTk.PhotoImage(Image.new("RGB", ORIGINAL_PREVIEW, "#222"))  # empty frame before the 1st photo
        self.blank_crop = ImageTk.PhotoImage(Image.new("RGB", CROP_PREVIEW, "#222"))
        for column, cam in enumerate(("jetson", "iphone")):
            self.titles[cam] = tk.Label(pictures, text=f"{cam.capitalize()} : photo entière", font=("", 11, "bold"))
            self.titles[cam].grid(row=0, column=column)
            label = tk.Label(pictures, image=self.blank, bg="#222", cursor="hand2")
            label.grid(row=1, column=column, padx=4)
            label.bind("<Button-1>", lambda e, cam=cam: self.show_large(cam, "original"))
            self.originals[cam] = label
            tk.Label(pictures, text="carré 640 découpé au centre").grid(row=2, column=column)
            label = tk.Label(pictures, image=self.blank_crop, bg="#222", cursor="hand2")
            label.grid(row=3, column=column, padx=4)
            label.bind("<Button-1>", lambda e, cam=cam: self.show_large(cam, "crop"))
            self.previews[cam] = label
        tk.Label(right, text="Cliquer sur une photo pour la voir en grand").pack(anchor="w")
        self.last_files = {}
        self.messages = tk.Text(right, height=12, width=100, state="disabled")
        self.messages.pack(anchor="w", pady=(8, 0), fill="x")

    def log(self, msg):
        self.messages.configure(state="normal")
        self.messages.insert("end", msg + "\n")
        self.messages.see("end")
        self.messages.configure(state="disabled")

    def done_pieces(self, ref):
        """Pieces whose pair already exists (all sessions), at the chosen lighting."""
        stem = ref.removeprefix("AI-")
        done = ""
        for piece in "abc":
            files = [p.name for p in cs.OUT_ROOT.glob(f"*/{stem}_{piece}_{self.lighting.get()}_*.*")]
            pair = any("_jetson" in n for n in files) and any("_iphone" in n for n in files)
            done += "✓" if pair else "·"
        return done

    def refresh_list(self, goto=None, advance=False):
        """Rebuild the list, keeping the chosen resistor visible. advance=True (after a pair): if
        its three pieces are taken, move to the next unfinished one and set the piece to the first
        missing one (R001 a b c -> R002 a b c...). Resistor missing from the list (set changed):
        first unfinished one."""
        selected = goto or self.selected_ref()
        self.refs.delete(0, "end")
        self.shown = [r for r in self.catalog if r["split"] == self.split.get()]
        if not self.shown:
            return
        done = [self.done_pieces(r["reference_id"]) for r in self.shown]
        for r, d in zip(self.shown, done):
            self.refs.insert("end", f"{r['reference_id']}  {d}  "
                                    f"{r['expected_body_color']:<12} {r['nominal_ohm']:>8} Ω  {r['tolerance_pct']} %")
        ids = [r["reference_id"] for r in self.shown]
        todo = [k for k, d in enumerate(done) if "·" in d]
        moved = selected not in ids
        i = (todo[0] if todo else 0) if moved else ids.index(selected)
        if advance and "·" not in done[i] and todo:
            i = ([k for k in todo if k > i] or todo)[0]  # next unfinished one (otherwise start again from the top)
            moved = True
        if advance and not todo:
            self.log(f"✓ toutes les résistances {self.split.get()} sont faites à {self.lighting.get()}")
        self.refs.selection_clear(0, "end")
        self.refs.selection_set(i)
        self.refs.activate(i)
        self.refs.see(i)  # the list no longer jumps back to the top
        if moved or advance:
            self.first_missing_piece(done[i])

    def first_missing_piece(self, done=None):
        """Set "Pièce" to the first piece of the chosen resistor not yet taken."""
        ref = self.selected_ref()
        if ref is None:
            return
        done = done or self.done_pieces(ref)
        if "·" in done:
            self.piece.set("abc"[done.index("·")])

    def selected_ref(self):
        sel = self.refs.curselection() if hasattr(self, "shown") else ()
        return self.shown[sel[0]]["reference_id"] if sel else None

    def set_busy(self, busy):
        for button in self.buttons:
            button.configure(state="disabled" if busy else "normal")
        self.busy = busy

    # ------------------------------------------------------------ actions

    def run(self, coroutine, on_done):
        """Run an asyncio task in the separate thread and call on_done back in the interface."""
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        future.add_done_callback(lambda f: self.root.after(0, on_done, f))

    def set_state(self, name, text, colour):
        self.state[name].configure(text=f"● {text}", fg=colour)

    def connect_jetson(self):
        self.session.host = f"jetson@{self.jetson_addr.get().strip()}"
        self.set_state("Jetson", "connexion…", ORANGE)

        async def test():
            proc = await asyncio.create_subprocess_exec("ssh", *self.session.ssh_opts, self.session.host, "true")
            return await proc.wait() == 0

        def done(future):
            if future.result():
                cs.remember_jetson(self.session.host.split("@")[-1])
                self.set_state("Jetson", "connectée", GREEN)
            else:
                self.set_state("Jetson", "injoignable", RED)

        self.run(test(), done)

    def find_jetson(self):
        """Search the Surface's networks for the Jetson: SSH open AND the same key as the known Jetson."""
        typed = self.jetson_addr.get().strip()
        self.set_state("Jetson", "recherche…", ORANGE)

        def found(future):
            ip = future.result()
            if ip:
                self.jetson_addr.set(ip)
                for session in self.sessions.values():
                    session.host = f"{cs.JETSON_USER}@{ip}"
                self.set_state("Jetson", "connectée", GREEN)
                self.log(f"Jetson trouvée : {ip}")
            else:
                self.set_state("Jetson", "introuvable", RED)
                self.log("Jetson introuvable : allumée ? sur le même Wi-Fi que la Surface ?")

        self.run(cs.find_jetson(typed or None), found)

    def connect_iphone(self):
        address = self.iphone_addr.get().strip()
        if address:
            os.environ["IPHONE_IP"] = address  # read by iphone_shot.connect_wifi()
        self.session.afc = None
        self.set_state("iPhone", "connexion…", ORANGE)

        def done(future):
            try:
                future.result()
                self.set_state("iPhone", "connecté", GREEN)
            except Exception as e:
                self.set_state("iPhone", "injoignable", RED)
                self.log(f"✗ {e}")

        self.run(self.session.iphone_connect(), done)

    def poll_shutter(self):
        """Every 2 s: is the shutter running, is the iPhone subscribed to it?"""
        reply = cs.shutter_cmd("status")
        if reply == "ok":
            self.set_state("Déclencheur", "iPhone abonné", GREEN)
        elif "absent" in reply:
            self.set_state("Déclencheur", "arrêté", RED)
        else:
            self.set_state("Déclencheur", "iPhone pas abonné", ORANGE)
        self.root.after(2000, self.poll_shutter)

    def start_shutter(self):
        if "absent" not in cs.shutter_cmd("status"):
            self.log("Le déclencheur tourne déjà. Si l'iPhone n'est pas abonné : Réglages > Bluetooth "
                     "sur l'iPhone, appuyer sur le nom du PC.")
            return
        # Started separately (system python3, for dbus) and left running after the app:
        # restarting it would force the iPhone to subscribe again.
        subprocess.Popen(["/usr/bin/python3", str(SHUTTER)], stdin=subprocess.DEVNULL,
                         stdout=open(SHUTTER_LOG, "a"), stderr=subprocess.STDOUT, start_new_session=True)
        self.log(f"Déclencheur lancé (journal : {SHUTTER_LOG})")

    def shoot(self, kind, moment=""):
        if getattr(self, "busy", False):
            return
        self.session.lighting = light = self.lighting.get()
        ref, piece = "", ""
        if kind == "photo":
            ref, piece = self.selected_ref(), self.piece.get()
            if ref is None:
                self.log("! choisir une référence")
                return
            if self.small.get():
                kind = "small"
            stem = f"{ref.removeprefix('AI-')}_{piece}_{light}" + ("_small" if kind == "small" else "")
        elif kind == "chart":
            stem = f"CHART_{moment}_{light}"
        elif kind == "flat":
            stem = f"FLAT_{light}"
        else:
            stem = f"TEST_{datetime.now():%H%M%S}_{light}"
        background = self.background_name if self.background else ""
        self.set_busy(True)
        if kind in ("chart", "flat") and self.background:
            # the chart, or the all-white screen for the white sheet, is shown on the LG screen
            background = self.background.show_chart() if kind == "chart" else self.background.show_white()
            take = self.session.take(kind, stem, ref, piece, background)
            self.root.after(500, lambda: self.run(take, self.after_shoot))  # time for the screen to change
            return
        take = self.session.take(kind, stem, ref, piece, background)
        if self.background and not self.chart_pinned:
            self.background.hide_marker()  # the placement square must not be in the photo
            self.root.after(500, lambda: self.run(take, self.after_shoot))  # time for the screen to change
            return
        self.run(take, self.after_shoot)

    def after_shoot(self, future):
        self.set_busy(False)
        try:
            rows = future.result()
        except Exception as e:
            self.log(f"✗ erreur : {e}")
            return
        for row in rows:
            copy = self.save_640(row)
            self.show_pair(row["camera"], cs.ROOT / row["file"], copy)
        pair = len(rows) == 2 and rows[0]["kind"] in ("photo", "small")
        if len(rows) == 2 or (rows and rows[0]["kind"] in ("chart", "flat")):
            self.change_background()  # new background (and end of the chart or white screen)
        self.refresh_list(advance=pair)  # next piece, then next resistor after c

    def save_640(self, row):
        """640 x 640 copy: square cut around the placement point, at the original resolution
        (no scaling, no black borders, no colour correction); Jetson: soft sharpening as well.
        The original stays untouched; each copy is recorded in 640/copies.csv with the position
        of the square and the processing."""
        source = cs.ROOT / row["file"]
        square, box = crop_640(Image.open(source), row["camera"])
        processing = "crop {} {} {} {}".format(*box)
        if row["camera"] == "jetson":
            square = sharpen(square)
            processing += f" + {SHARPEN_NOTE}"
        folder = self.session.dir / "640"
        folder.mkdir(exist_ok=True)
        copy = folder / f"{source.stem}.png"
        square.save(copy)
        log = folder / "copies.csv"
        new = not log.exists()
        with open(log, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["time", "copy", "source", "source_sha256", "processing"])
            writer.writerow([datetime.now().isoformat(timespec="seconds"), copy.name, row["file"],
                             row["sha256"], processing])
        return copy

    def show_pair(self, camera, original, crop):
        """Show the whole photo (cut square in red) and the cut 640 square."""
        full = ImageOps.exif_transpose(Image.open(original)).convert("RGB")
        box = crop_box(*full.size, camera)
        mean, burned = photo_stats(full)
        shown = full.copy()
        shown.thumbnail(ORIGINAL_PREVIEW)
        k = shown.width / full.width
        ImageDraw.Draw(shown).rectangle([round(v * k) for v in box], outline="red", width=2)
        small = Image.open(crop).convert("RGB")
        small.thumbnail(CROP_PREVIEW)
        for widgets, picture in ((self.originals, shown), (self.previews, small)):
            image = ImageTk.PhotoImage(picture)
            widgets[camera].configure(image=image)
            widgets[camera].image = image  # keep a reference, otherwise Tk drops it
        self.titles[camera].configure(text=f"{camera.capitalize()} : moyenne {mean:.0f}, brûlé {burned:.0%}",
                                      fg=RED if burned > 0.02 else "black")
        self.last_files[camera] = {"original": original, "crop": crop}

    def show_large(self, camera, which):
        """The whole photo or the cut square, large; click or Escape to close."""
        if camera not in self.last_files:
            return
        path = self.last_files[camera][which]
        if not path.exists():  # photo set aside ("Refaire") since it was shown
            self.log(f"  {path.name} n'est plus là (mise de côté ?)")
            return
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        if which == "crop":
            image = image.resize((960, 960), Image.NEAREST)  # original pixels, enlarged as they are
        else:
            image.thumbnail((1400, 1000))
        window = tk.Toplevel(self.root)
        window.title(f"{path.name}  (clic ou Échap pour fermer)")
        photo = ImageTk.PhotoImage(image)
        label = tk.Label(window, image=photo, cursor="hand2")
        label.image = photo
        label.pack()
        label.bind("<Button-1>", lambda e: window.destroy())
        window.bind("<Escape>", lambda e: window.destroy())

    # ------------------------------------------------------------ Jetson settings

    def poll_screen_cmd(self):
        """Read SCREEN_CMD every 0.5 s: "mire", "blanc" or "fonds" on the LG screen."""
        if SCREEN_CMD.exists():
            word = SCREEN_CMD.read_text().strip().lower()
            SCREEN_CMD.unlink()
            what = {"mire": "chart", "blanc": "white", "fonds": None}.get(word, "?")
            if what != "?":
                self.pin(what)
                self.log(f"Écran LG : {word} (commande à distance)")
            elif word == "noir" and self.background:  # paper chart lying on the screen: no light underneath
                self.pin("black")
                self.log("Écran LG : noir (commande à distance)")
            elif word == "grille" and self.background:
                self.pin("grid")
                self.log("Écran LG : grille (commande à distance)")
            elif word == "repere" and self.background:
                self.background.show(self.background.base, marker=True)
            elif word == "paire":
                self.shoot("test")
        self.root.after(500, self.poll_screen_cmd)

    def build_jetson_settings(self, parent):
        frame = tk.LabelFrame(parent, text="Réglages Jetson", padx=4, pady=2)
        frame.pack(anchor="w", fill="x", pady=(0, 6))
        a = self.jetson_args
        self.jetson_auto = tk.BooleanVar(value=a.jetson_exposure_ms is None)
        self.jetson_exposure = tk.DoubleVar(value=a.jetson_exposure_ms or 20)
        self.jetson_gain_var = tk.DoubleVar(value=a.jetson_gain or 1)
        self.jetson_isp = tk.DoubleVar(value=a.jetson_isp_gain or 1)
        tk.Checkbutton(frame, text="Expo auto", variable=self.jetson_auto,
                       command=self.update_jetson_widgets).grid(row=0, column=0, sticky="w")
        self.jetson_spins = []
        for col, (label, var, low, high, step) in enumerate(
                (("expo ms", self.jetson_exposure, 0.1, 60, 1), ("gain", self.jetson_gain_var, 1, 16, 0.5),
                 ("ISP", self.jetson_isp, 1, 8, 0.5)), start=1):
            tk.Label(frame, text=label).grid(row=0, column=2 * col - 1, sticky="e")
            spin = tk.Spinbox(frame, textvariable=var, from_=low, to=high, increment=step, width=5)
            spin.grid(row=0, column=2 * col)
            self.jetson_spins.append(spin)
        names = {v: k for k, v in WB_MODES.items()}
        self.jetson_wb = tk.StringVar(value=names.get(a.jetson_wbmode, "auto"))
        tk.Label(frame, text="balance des blancs").grid(row=1, column=0, sticky="w")
        tk.OptionMenu(frame, self.jetson_wb, *WB_MODES).grid(row=1, column=1, columnspan=3, sticky="w")
        tk.Button(frame, text="Appliquer", command=self.apply_jetson_settings).grid(row=2, column=0, sticky="w")
        tk.Button(frame, text="Essai Jetson seule", command=self.jetson_test).grid(row=2, column=1, columnspan=3,
                                                                                   sticky="w")
        self.jetson_current = tk.Label(frame, anchor="w", fg="#555")
        self.jetson_current.grid(row=3, column=0, columnspan=7, sticky="w")
        self.update_jetson_widgets()
        self.show_jetson_settings()

    def update_jetson_widgets(self):
        for spin in self.jetson_spins:
            spin.configure(state="disabled" if self.jetson_auto.get() else "normal")

    def show_jetson_settings(self):
        a = self.jetson_args
        wb = {v: k for k, v in WB_MODES.items()}.get(a.jetson_wbmode, "auto")
        text = ("en cours : exposition automatique" if a.jetson_exposure_ms is None else
                f"en cours : {a.jetson_exposure_ms:g} ms, gain {a.jetson_gain:g}, ISP {a.jetson_isp_gain or 1:g}")
        text += f", blancs {wb}" + (f", {' '.join(a.jetson_extra)}" if a.jetson_extra else "")
        self.jetson_current.configure(text=text)

    def apply_jetson_settings(self):
        """New settings for both sessions (photos and set-up), kept for next time."""
        a = self.jetson_args
        try:
            a.jetson_wbmode = WB_MODES[self.jetson_wb.get()]
            if self.jetson_auto.get():
                a.jetson_exposure_ms = a.jetson_gain = a.jetson_isp_gain = None
            else:
                a.jetson_exposure_ms = float(self.jetson_exposure.get())
                a.jetson_gain = float(self.jetson_gain_var.get())
                a.jetson_isp_gain = float(self.jetson_isp.get())
        except (tk.TclError, ValueError):
            self.log("! réglage Jetson : un nombre attendu")
            return
        options = cs.Session.jetson_source_options(types.SimpleNamespace(
            jetson_exposure_ms=a.jetson_exposure_ms, jetson_gain=a.jetson_gain,
            jetson_isp_gain=a.jetson_isp_gain or 1, jetson_wbmode=a.jetson_wbmode, jetson_extra=a.jetson_extra))
        for session in self.sessions.values():
            session.src_opts = options
        JETSON_SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        JETSON_SETTINGS.write_text(json.dumps({**{k: getattr(a, k) for k in SETTING_KEYS},
                                               "jetson_extra": a.jetson_extra}))
        self.show_jetson_settings()
        self.log(f"Réglages Jetson : {options}")

    def jetson_test(self):
        """Jetson-only photo with the current settings, filed apart (data/reglages/<date>/essais_jetson/)."""
        if getattr(self, "busy", False):
            return
        folder = SETUP_ROOT / date.today().isoformat() / "essais_jetson"
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"essai_{datetime.now():%H%M%S}.jpg"
        self.set_busy(True)
        self.log(f"Essai Jetson ({self.jetson_current.cget('text')})…")

        def done(future):
            self.set_busy(False)
            try:
                future.result()
            except Exception as e:
                self.log(f"✗ essai Jetson : {e}")
                return
            square, _ = crop_640(Image.open(dest), "jetson")
            square = sharpen(square)  # like the Jetson 640 copies of the dataset
            crop = dest.with_name(dest.stem + "_640.png")
            square.save(crop)
            self.show_pair("jetson", dest, crop)
            self.log(f"  {dest.relative_to(cs.ROOT)}")

        self.run(self.session.jetson_capture(dest), done)

    def focus(self):
        """Focus: the Jetson films continuously and gives the sharpness of a square around
        the centre of the screen; the lens is turned until the score is highest."""
        if getattr(self, "busy", False):
            return
        cx, cy = placement().get("jetson") or (1640, 1232)  # where the resistor is placed
        self.set_busy(True)  # the camera is busy: no shot during focusing
        window = tk.Toplevel(self.root)
        window.title("Mise au point Jetson")
        tk.Label(window, text="Tourner l'objectif doucement : le score doit être le plus haut possible",
                 font=("", 11)).pack()
        score = tk.Label(window, text="démarrage…", font=("", 40, "bold"))
        score.pack()
        best_label = tk.Label(window, text="", font=("", 14))
        best_label.pack()
        picture = tk.Label(window, bg="#222")
        picture.pack()
        state = {"best": 0.0, "open": True}
        ssh = ["ssh", *self.session.ssh_opts, self.session.host]

        def show_score(value):
            state["best"] = max(state["best"], value)
            score.configure(text=f"{value:.0f}")
            best_label.configure(text=f"meilleur : {state['best']:.0f}")

        def show_picture(data):
            if not state["open"] or not data:
                return
            try:
                image = Image.open(io.BytesIO(data))
                image.thumbnail((500, 500))
            except OSError:
                return  # frame arrived incomplete over the network: wait for the next one
            photo = ImageTk.PhotoImage(image)
            picture.configure(image=photo)
            picture.image = photo

        async def run():
            upload = await asyncio.create_subprocess_exec(*ssh, "cat > ~/rr_focus.py",
                                                          stdin=asyncio.subprocess.PIPE)
            await upload.communicate((Path(__file__).parent / "jetson_focus.py").read_bytes())
            command = f"timeout 900 python3 ~/rr_focus.py {cx} {cy} 300 {shlex.quote(self.session.src_opts)} 2>/dev/null"
            proc = await asyncio.create_subprocess_exec(*ssh, command, stdout=asyncio.subprocess.PIPE)
            state["proc"] = proc
            last_picture = 0.0
            while state["open"]:
                line = await proc.stdout.readline()
                if not line:
                    break
                text = line.decode().strip()
                if re.fullmatch(r"[0-9.]+", text):
                    self.root.after(0, show_score, float(text))
                if self.loop.time() - last_picture > 2:  # preview of the square every 2 s
                    last_picture = self.loop.time()
                    get = await asyncio.create_subprocess_exec(*ssh, "cat /dev/shm/rr_focus.jpg",
                                                               stdout=asyncio.subprocess.PIPE)
                    data, _ = await get.communicate()
                    self.root.after(0, show_picture, data)

        async def stop():
            if "proc" in state:
                state["proc"].kill()
            await (await asyncio.create_subprocess_exec(*ssh, "pkill -f rr_focus.py")).wait()

        def close():
            state["open"] = False
            self.run(stop(), lambda f: self.set_busy(False))
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close)
        tk.Button(window, text="Terminer", command=close).pack(pady=4)
        self.run(run(), lambda f: None)

    def calibration_file(self, lighting):
        # always in the session of the real photos, even if the chart was taken in set-up mode
        return self.sessions["photos"].dir / f"jetson_calibration_{lighting}.npz"

    def calibrate(self):
        """Colour calibration of the Jetson: click the 6 greys of the chart, from white to black."""
        light = self.lighting.get()
        chart = self.session.dir / f"CHART_start_{light}_jetson.jpg"
        flat = self.session.dir / f"FLAT_{light}_jetson.jpg"
        missing = [b for b, f in (("Mire début", chart), ("Feuille blanche", flat)) if not f.exists()]
        if missing:
            self.log(f"! d'abord : {' et '.join(missing)} (éclairage {light})")
            return
        for button, photo in (("Mire début", chart), ("Feuille blanche", flat)):
            share = jcc.burned_share(photo)
            if share > jcc.BURNED_SHARE:  # otherwise the light greys all sit at 235 and the calibration fails
                self.log(f"✗ {button} brûlée ({share:.0%} de blanc pur, {photo.relative_to(cs.ROOT)}) : "
                         f"la reprendre avec le réglage actuel avant de calibrer")
                return
        self.log(f"  calibration avec {chart.parent.relative_to(cs.ROOT)}/ ({chart.name}, {flat.name})")
        full = Image.open(chart)
        shown = full.copy()
        shown.thumbnail((1100, 800))
        scale = full.width / shown.width
        window = tk.Toplevel(self.root)
        window.title("Calibration Jetson")
        names = ["blanc", "gris 85 %", "gris 65 %", "gris 45 %", "gris 25 %", "noir"]
        hint = tk.Label(window, text=f"Cliquez le centre du carré : {names[0]}", font=("", 12, "bold"))
        hint.pack()
        canvas = tk.Canvas(window, width=shown.width, height=shown.height)
        canvas.pack()
        photo = ImageTk.PhotoImage(shown)
        canvas.create_image(0, 0, image=photo, anchor="nw")
        canvas.image = photo
        greys = []

        def click(event):
            greys.append((round(event.x * scale), round(event.y * scale)))  # in pixels of the whole photo
            canvas.create_oval(event.x - 6, event.y - 6, event.x + 6, event.y + 6, outline="red", width=2)
            if len(greys) < 6:
                hint.configure(text=f"Cliquez le centre du carré : {names[len(greys)]}")
                return
            try:
                jcc.fit(flat, chart, greys, self.calibration_file(light))
                self.log(f"✓ calibration Jetson {light} enregistrée : les aperçus Jetson seront corrigés")
            except ValueError as e:
                self.log(f"✗ calibration refusée : {e}")
                if "does not rise" in str(e):
                    self.log("  → cliquer bien au centre des 6 carrés de la rangée des gris, du plus clair au plus foncé")
            window.destroy()

        canvas.bind("<Button-1>", click)

    def redo(self):
        last = [r for r in self.session.last if r.get("reference_id")]
        if not self.session.last:  # app restarted: offer the pair of the selection
            ref = self.selected_ref()
            if ref is None:
                return
            stem = f"{ref.removeprefix('AI-')}_{self.piece.get()}_{self.lighting.get()}"
            files = [p for cam in ("jetson", "iphone") for p in self.session.dir.glob(f"{stem}_{cam}.*")]
            if not files or not messagebox.askyesno("Refaire", f"Mettre de côté {stem} pour la reprendre ?"):
                self.log("  rien à refaire" if not files else "  annulé")
                return
            self.session.reject(files)
        else:
            self.session.redo()
        if last:  # go back to the resistor and piece set aside
            self.refresh_list(goto=last[0]["reference_id"])
            self.piece.set(last[0]["piece"] or self.piece.get())
        else:
            self.refresh_list()

    def show_folder(self):
        setup = self.setup_mode.get()
        self.folder_label.configure(
            text=f"{'MODE RÉGLAGE' if setup else 'Séance'} : {self.session.dir.relative_to(cs.ROOT)}",
            fg=ORANGE if setup else "black")

    def toggle_mode(self):
        new = self.sessions["réglage" if self.setup_mode.get() else "photos"]
        new.host, new.afc, new.lighting = self.session.host, self.session.afc, self.session.lighting
        self.session = new  # same connections, other folder
        self.show_folder()
        self.log(f"→ les photos vont dans {self.session.dir.relative_to(cs.ROOT)}")

    def pin(self, what):
        """Leave the chart ("chart") or the white screen ("white") on the LG screen; None = back to backgrounds."""
        if not self.background:
            return
        self.pinned = what
        self.chart_pinned = what is not None
        self.chart_button.configure(text="Revenir aux fonds" if what == "chart" else "Afficher la mire")
        self.white_button.configure(text="Revenir aux fonds" if what == "white" else "Écran blanc")
        if what == "chart":
            self.background.show_chart()
        elif what == "white":
            self.background.show_white()
        elif what == "grid":
            self.background.show_grid()
        elif what == "black":
            self.background.current = None
            self.background.show(Image.new("RGB", self.background.size, "black"), marker=False)
        else:
            self.change_background()

    def toggle_chart(self):
        self.pin(None if self.pinned == "chart" else "chart")

    def toggle_white(self):
        self.pin(None if self.pinned == "white" else "white")

    def move_chart(self, dx, dy, dsize):
        place = chart_position()
        place["cx"] = min(max(place["cx"] + dx, 0.1), 0.9)
        place["cy"] = min(max(place["cy"] + dy, 0.1), 0.9)
        place["size"] = min(max(place["size"] + dsize, 0.2), 1.0)
        CHART_POSITION.parent.mkdir(parents=True, exist_ok=True)
        CHART_POSITION.write_text(json.dumps(place))
        if self.background:
            self.pin("chart")  # the new position shows at once

    def change_background(self):
        if self.chart_pinned:
            self.pin(self.pinned)  # the chart or white screen stays shown while adjusting
            return
        if self.background:
            self.background_name = self.background.next()
            self.log(f"Fond : {self.background_name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=date.today().isoformat(), help="dossier de la séance (défaut : date du jour)")
    ap.add_argument("--screen", default="DP-1", help="écran des fonds (nom xrandr, défaut DP-1 = écran LG)")
    ap.add_argument("--seed", type=int, default=6314, help="graine du tirage des fonds")
    ap.add_argument("--jetson", default="auto",
                    help="utilisateur@adresse de la Jetson ; « auto » (défaut) la cherche sur le réseau")
    # default: the settings chosen in the app ("Réglages Jetson" panel), otherwise automatic
    ap.add_argument("--jetson-exposure-ms", type=float, default=None)
    ap.add_argument("--jetson-gain", type=float, default=None)
    ap.add_argument("--jetson-isp-gain", type=float, default=None)
    ap.add_argument("--jetson-extra", nargs="*", default=[])
    args = ap.parse_args()
    root = tk.Tk()
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
