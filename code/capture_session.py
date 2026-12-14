#!/usr/bin/env python3
# Comments translated from French and rewritten with an AI assistant for the submission.
"""Photo session: Jetson (IMX219, over SSH) and iPhone (Lumina, Bluetooth shutter)
at the same time; photos are named and written to the manifest.

Before starting:
  - code/ble_shutter.py runs in another terminal, iPhone connected;
  - iPhone plugged in over USB, Lumina open, settings locked;
  - Jetson camera LED covered, lamp set.

    .venv/bin/python code/capture_session.py --session 2026-12-07_train \\
        --lighting 5000K [--jetson-exposure-ms 20 --jetson-gain 1]

Commands during the session (typed in French, Enter to confirm):
  R016 a            Jetson + iPhone pair of piece a of AI-R016
  R016 a petite     same, resistor deliberately small in the frame
  mire debut | mire fin   colour chart (start / end of the lighting)
  blanc             white sheet filling the frame (Jetson calibration)
  test              trial pair (TEST_<time>), to check both cameras
  eclairage 2700K   change the lighting written in the names
  refaire           set the last shot aside (rejected/ folder) to take it again
  q                 quit

Files: data/raw/own_photos/<session>/<ref>_<piece>_<lighting>_<camera>.jpg
(no value in the name) and manifest.csv (SHA-256 fingerprint of each photo,
never rewritten: retakes are appended with the status rejected).
No model runs here: photos are taken and filed, nothing else.
"""
import argparse
import asyncio
import csv
import hashlib
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from pymobiledevice3.services.afc import AfcService

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iphone_shot import SOCK_PATH, connect, newest_photo, wait_new_photo  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "resistor_catalog.csv"
OUT_ROOT = ROOT / "data" / "raw" / "own_photos"
MANIFEST_FIELDS = ["time", "session", "status", "kind", "reference_id", "split", "piece",
                   "lighting", "camera", "file", "sha256", "bytes", "source", "background", "note"]
JETSON_FRAMES = 30  # frames filmed per shot (the sensor has time to settle)
JETSON_AVERAGE = 20  # the last 20 are averaged on the Jetson: less noise (fixed exposure,
                     # camera still; chosen on 2026-12-11 when the dataset was restarted)
JETSON_USER = "jetson"
JETSON_CACHE = Path.home() / ".cache" / "resistor-reader" / "jetson_ip"  # last address found
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "HostKeyAlias=jetson-orin",
            "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3"]


# ------------------------------------------------------------------ tools

def local_prefixes():
    """IPv4 networks of the Surface ("192.168.1" for 192.168.1.20), except Docker bridges and loopback."""
    out = subprocess.run(["ip", "-4", "-o", "addr", "show", "scope", "global"],
                         capture_output=True, text=True).stdout
    prefixes = []
    for line in out.splitlines():
        fields = line.split()
        if fields[1].startswith(("docker", "br-", "veth")):
            continue
        prefix = fields[3].split("/")[0].rsplit(".", 1)[0]
        if prefix not in prefixes:
            prefixes.append(prefix)
    return prefixes


async def is_jetson(ip):
    """True if ip accepts our SSH key and presents the Jetson's host key (HostKeyAlias jetson-orin)."""
    proc = await asyncio.create_subprocess_exec(
        "ssh", "-o", "ConnectTimeout=3", *SSH_OPTS, f"{JETSON_USER}@{ip}", "true",
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    return await proc.wait() == 0


async def find_jetson(hint=None):
    """Find the Jetson: the given address, then the last one found, then every network of the Surface
    (port 22 open, then key checked). Keeps the address found for next time; None if nothing."""
    async def port_open(ip):
        try:
            _, writer = await asyncio.wait_for(asyncio.open_connection(ip, 22), 0.7)
            writer.close()
            return ip
        except (OSError, asyncio.TimeoutError):
            return None

    cached = JETSON_CACHE.read_text().strip() if JETSON_CACHE.exists() else None
    tried = []
    for ip in (hint, cached):
        if ip and ip not in tried:
            tried.append(ip)
            if await port_open(ip) and await is_jetson(ip):
                return remember_jetson(ip)
    for prefix in local_prefixes():
        found = await asyncio.gather(*(port_open(f"{prefix}.{i}") for i in range(1, 255)))
        for ip in found:
            if ip and ip not in tried and await is_jetson(ip):
                return remember_jetson(ip)
    return None


def remember_jetson(ip):
    JETSON_CACHE.parent.mkdir(parents=True, exist_ok=True)
    JETSON_CACHE.write_text(ip + "\n")
    return ip


def shutter_cmd(cmd):
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(2)
            s.connect(SOCK_PATH)
            s.sendall(cmd.encode() + b"\n")
            return s.recv(256).decode().strip()
    except OSError:
        return "err déclencheur absent : lancer code/ble_shutter.py"


def load_catalog():
    with open(CATALOG, newline="") as f:
        return {row["reference_id"]: row["split"] for row in csv.DictReader(f)}


def normalise_ref(text):
    m = re.fullmatch(r"(?:ai-)?r?0*(\d{1,3})", text.strip().lower())
    return f"AI-R{int(m.group(1)):03d}" if m else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Session:
    def __init__(self, args, out_root=OUT_ROOT):
        self.name = args.session
        self.lighting = args.lighting
        self.dir = out_root / self.name  # out_root: data/reglages for the app's set-up mode
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest = self.dir / "manifest.csv"
        if not self.manifest.exists():
            with open(self.manifest, "w", newline="") as f:
                csv.DictWriter(f, MANIFEST_FIELDS).writeheader()
        with open(self.manifest, newline="") as f:
            self.fields = next(csv.reader(f))  # an older manifest keeps its columns
        self.catalog = load_catalog()
        self.host = args.jetson
        # HostKeyAlias: the Jetson's key is checked under a fixed name, its address may change
        # (no shared SSH connection: its background process kept the output open and
        # blocked the app)
        self.ssh_opts = list(SSH_OPTS)
        self.src_opts = self.jetson_source_options(args)
        self.last = []  # manifest rows of the last shot (for "refaire")
        self.afc = None
        self.log = print  # the GUI replaces print with its own display

    @staticmethod
    def jetson_source_options(args):
        opts = ["sensor-id=0"]
        if args.jetson_exposure_ms is not None:
            ns = int(args.jetson_exposure_ms * 1e6)
            opts.append(f'exposuretimerange="{ns} {ns}"')
        if args.jetson_gain is not None:
            isp = getattr(args, "jetson_isp_gain", 1)  # digital gain of the ISP, after the sensor
            opts += [f'gainrange="{args.jetson_gain} {args.jetson_gain}"', f'ispdigitalgainrange="{isp} {isp}"']
        wbmode = getattr(args, "jetson_wbmode", None)  # white balance (1 = auto, 3 = fluorescent...)
        if wbmode is not None:
            opts.append(f"wbmode={int(wbmode)}")
        opts += args.jetson_extra
        return " ".join(opts)

    def write_rows(self, rows):
        if "background" not in self.fields:  # older manifest without a "background" column
            rows = [dict(r, note=(r["note"] + f" background={r['background']}").strip()) for r in rows]
        with open(self.manifest, "a", newline="") as f:
            csv.DictWriter(f, self.fields, extrasaction="ignore").writerows(rows)

    # ---------------------------------------------------------- Jetson

    async def jetson_capture(self, dest):
        # The frames stay raw in memory on the Jetson (the last JETSON_AVERAGE), their mean is
        # computed there and only the mean is encoded: nothing heavy goes over the Wi-Fi,
        # and a single JPEG comes back.
        raw = f"/dev/shm/rr_capture_{os.getpid()}"
        average = (
            "python3 -c 'import glob, numpy as np; "
            f"files = sorted(glob.glob(\"{raw}_[0-9]*.yuv\")); "
            "total = sum(np.fromfile(f, np.uint8).astype(np.uint32) for f in files); "
            f"((total + len(files) // 2) // len(files)).astype(np.uint8).tofile(\"{raw}_avg.yuv\")'"
        )
        pipeline = (
            f"env -u DISPLAY -u WAYLAND_DISPLAY gst-launch-1.0 -q -e nvarguscamerasrc {self.src_opts} "
            f"num-buffers={JETSON_FRAMES} ! "
            "'video/x-raw(memory:NVMM),width=3280,height=2464,framerate=21/1' ! nvvidconv ! "
            "'video/x-raw,format=I420' ! "
            f"multifilesink max-files={JETSON_AVERAGE} location={raw}_%02d.yuv >/dev/null "
            f"&& {average} "
            f"&& gst-launch-1.0 -q filesrc location={raw}_avg.yuv ! "
            "rawvideoparse width=3280 height=2464 format=i420 framerate=1/1 ! jpegenc quality=95 ! "
            f"filesink location={raw}.jpg >/dev/null && cat {raw}.jpg; "
            f"status=$?; rm -f {raw}_*.yuv {raw}.jpg; exit $status"
        )
        proc = await asyncio.create_subprocess_exec(
            "ssh", *self.ssh_opts, self.host, pipeline,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), 45)  # never blocked forever
        except asyncio.TimeoutError:
            proc.kill()
            raise RuntimeError("Jetson : pas de réponse en 45 s (Wi-Fi de la Jetson ?)")
        if proc.returncode != 0 or not out.startswith(b"\xff\xd8"):
            raise RuntimeError(f"Jetson : capture ratée ({err.decode(errors='replace').strip()[-300:]})")
        dest.write_bytes(out)
        return f"{self.host}:nvarguscamerasrc mean of frames {JETSON_FRAMES - JETSON_AVERAGE + 1}-{JETSON_FRAMES}"

    # ---------------------------------------------------------- iPhone

    async def iphone_connect(self):
        if self.afc is None:
            try:
                self.afc = await AfcService(await connect()).__aenter__()
            except SystemExit as e:  # connect() already says what to do
                raise RuntimeError(str(e))

    async def iphone_capture(self, dest):
        # Reconnecting is allowed only BEFORE the trigger: after it, a retry
        # would take a second photo.
        for attempt in (1, 2):
            try:
                await self.iphone_connect()
                before = await newest_photo(self.afc)
                break
            except Exception as e:
                self.afc = None
                if attempt == 2:
                    raise RuntimeError(f"iPhone injoignable en USB ({type(e).__name__}: {e})")
        reply = shutter_cmd("press")
        if reply != "ok":
            raise RuntimeError(f"déclencheur : {reply}")
        try:
            path = await wait_new_photo(self.afc, before, timeout=15)
            if path is None:
                raise RuntimeError("pas de nouvelle photo en 15 s (Lumina ouverte, iPhone déverrouillé ?)")
            ext = Path(path).suffix.lower()
            dest = dest.with_suffix(".jpg" if ext in (".jpg", ".jpeg") else ext)
            dest.write_bytes(await self.afc.get_file_contents(path))
            return dest, path
        except RuntimeError:
            raise
        except Exception as e:
            self.afc = None
            raise RuntimeError(f"iPhone : USB perdu pendant la copie ({type(e).__name__}: {e}) ; "
                               "la photo est peut-être sur l'iPhone, « refaire » puis reprendre")

    # ---------------------------------------------------------- shot

    async def take(self, kind, stem, reference_id="", piece="", background=""):
        """Take the pair and return the manifest rows written (empty if nothing was taken)."""
        split = self.catalog.get(reference_id, "")
        targets = {cam: self.dir / f"{stem}_{cam}.jpg" for cam in ("jetson", "iphone")}
        existing = [p for cam in ("jetson", "iphone") for p in self.dir.glob(f"{stem}_{cam}.*")]
        if existing and kind in ("chart", "flat"):
            self.reject(existing)  # a new chart or white sheet replaces the old one
            existing = []
        if existing:
            self.log(f"  ! {existing[0].name} existe déjà : « refaire » d'abord si c'est une reprise.")
            return []
        self.log(f"  … {stem} : ne touche plus au banc")
        t0 = time.monotonic()
        # Both cameras start together; the Jetson takes 2 to 3 s (sensor start-up
        # + 30 frames), the iPhone less than a second: the bench must not move meanwhile.
        results = await asyncio.gather(self.jetson_capture(targets["jetson"]),
                                       asyncio.wait_for(self.iphone_capture(targets["iphone"]), 45),
                                       return_exceptions=True)
        rows, now = [], datetime.now().isoformat(timespec="seconds")
        for cam, res in zip(("jetson", "iphone"), results):
            if isinstance(res, Exception):
                self.log(f"  ✗ {cam} : {res or 'pas de réponse en 45 s'}")
                continue
            path, source = (targets["jetson"], res) if cam == "jetson" else res
            rows.append({"time": now, "session": self.name, "status": "ok", "kind": kind,
                         "reference_id": reference_id, "split": split, "piece": piece,
                         "lighting": self.lighting, "camera": cam,
                         "file": path.relative_to(ROOT).as_posix(), "sha256": sha256(path),
                         "bytes": path.stat().st_size, "source": source, "background": background,
                         "note": ""})
            self.log(f"  ✓ {path.name} ({path.stat().st_size / 1e6:.1f} Mo)")
        self.write_rows(rows)
        self.last = rows
        if len(rows) == 2:
            self.log(f"  paire complète en {time.monotonic() - t0:.1f} s")
        elif rows:
            self.log("  ! paire incomplète : « refaire » puis reprendre")
        return rows

    def redo(self):
        """Set the last shot aside (rejected/ folder), to take it again."""
        if not self.last:
            self.log("  rien à refaire")
            return
        self.reject([ROOT / row["file"] for row in self.last])
        self.last = []

    def reject(self, files):
        """Move photos to rejected/ (nothing is deleted) and record it in the manifest."""
        with open(self.manifest, newline="") as f:
            known = {row["file"]: row for row in csv.DictReader(f) if row["status"] == "ok"}
        rejected = self.dir / "rejected"
        rejected.mkdir(exist_ok=True)
        rows = []
        for src in files:
            if not src.exists():
                continue
            dest = rejected / f"{datetime.now():%H%M%S}_{src.name}"
            shutil.move(src, dest)
            copy_640 = self.dir / "640" / f"{src.stem}.png"  # its 640 copy goes with it
            if copy_640.exists():
                shutil.move(copy_640, rejected / f"{datetime.now():%H%M%S}_640_{copy_640.name}")
            name = src.relative_to(ROOT).as_posix()
            row = known.get(name, {"session": self.name, "camera": "", "kind": ""})
            rows.append(dict(row, time=datetime.now().isoformat(timespec="seconds"), status="rejected",
                             file=dest.relative_to(ROOT).as_posix(), note=f"was {name}"))
            self.log(f"  → {src.name} mis de côté")
        self.write_rows(rows)

    # ---------------------------------------------------------- loop

    async def check(self):
        print(f"Séance « {self.name} », éclairage {self.lighting}, dossier {self.dir.relative_to(ROOT)}")
        if self.host == "auto":
            print("  recherche de la Jetson sur le réseau…")
            ip = await find_jetson()
            if ip is None:
                sys.exit("Jetson introuvable : allumée ? sur le même Wi-Fi que la Surface ?")
            self.host = f"{JETSON_USER}@{ip}"
        proc = await asyncio.create_subprocess_exec("ssh", *self.ssh_opts, self.host, "true")
        if await proc.wait() != 0:
            sys.exit(f"Jetson injoignable en SSH ({self.host})")
        print(f"  ✓ Jetson ({self.host}), caméra : nvarguscamerasrc {self.src_opts}")
        if "exposuretimerange" not in self.src_opts:
            print("  ! exposition Jetson automatique : --jetson-exposure-ms et --jetson-gain pour la figer")
        reply = shutter_cmd("status")
        if reply != "ok":
            sys.exit(f"Déclencheur : {reply}")
        print("  ✓ déclencheur Bluetooth, iPhone connecté")
        await self.iphone_connect()
        print("  ✓ iPhone joignable (USB ou Wi-Fi)")
        print("Rappel : LED Jetson couverte, Lumina verrouillée, mire au début et à la fin de chaque éclairage.\n")

    async def run(self):
        await self.check()
        loop = asyncio.get_running_loop()
        while True:
            line = (await loop.run_in_executor(None, input, f"[{self.lighting}] > ")).strip()
            words = line.lower().split()
            if not words:
                continue
            if words[0] in ("q", "quit", "quitter"):
                break
            if words[0] == "refaire":
                self.redo()
            elif words[0] in ("eclairage", "éclairage") and len(words) == 2:
                self.lighting = words[1].upper() if words[1].upper().endswith("K") else words[1] + "K"
                print(f"  éclairage noté : {self.lighting}")
            elif words[0] == "mire" and len(words) == 2 and words[1] in ("debut", "début", "fin"):
                moment = "start" if words[1] != "fin" else "end"
                await self.take("chart", f"CHART_{moment}_{self.lighting}")
            elif words[0] == "test":
                await self.take("test", f"TEST_{datetime.now():%H%M%S}_{self.lighting}")
            elif words[0] == "blanc":
                await self.take("flat", f"FLAT_{self.lighting}")
            elif normalise_ref(words[0]) and len(words) >= 2 and words[1] in ("a", "b", "c"):
                ref = normalise_ref(words[0])
                if ref not in self.catalog:
                    print(f"  ! {ref} n'est pas dans resistor_catalog.csv")
                    continue
                small = len(words) > 2 and words[2].startswith("pet")
                kind = "small" if small else "photo"
                stem = f"{ref.removeprefix('AI-')}_{words[1]}_{self.lighting}" + ("_small" if small else "")
                print(f"  {ref} ({self.catalog[ref]}), pièce {words[1]}")
                await self.take(kind, stem, ref, words[1])
            else:
                print("  commandes : « test », « R016 a », « R016 a petite », « mire debut », « mire fin », "
                      "« blanc », « eclairage 2700K », « refaire », « q »")
        if self.afc is not None:
            await self.afc.__aexit__(None, None, None)
        print(f"Manifest : {self.manifest.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="nom de la séance, ex. 2026-12-07_train")
    ap.add_argument("--lighting", required=True, choices=["5000K", "2700K"])
    ap.add_argument("--jetson", default="auto",
                    help="utilisateur@adresse de la Jetson ; « auto » (défaut) la cherche sur le réseau")
    ap.add_argument("--jetson-exposure-ms", type=float, help="exposition fixe de la Jetson (ms)")
    ap.add_argument("--jetson-gain", type=float, help="gain analogique fixe de la Jetson")
    ap.add_argument("--jetson-isp-gain", type=float, default=1, help="gain numérique fixe de la Jetson")
    ap.add_argument("--jetson-extra", nargs="*", default=[],
                    help="autres options de nvarguscamerasrc, ex. awblock=true wbmode=5")
    args = ap.parse_args()
    for opt in args.jetson_extra:
        if not re.fullmatch(r"[a-z-]+=[\w.\" -]+", opt):
            sys.exit(f"option Jetson refusée : {shlex.quote(opt)}")
    try:
        asyncio.run(Session(args).run())
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
