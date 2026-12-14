#!/usr/bin/env python3
# Comments translated from French and rewritten with an AI assistant for the submission.
"""iPhone photos over USB or Wi-Fi (pymobiledevice3, AFC on the DCIM camera roll).

    .venv/bin/python code/iphone_shot.py latest [--out DIR]
        copy the latest photo of the iPhone.
    .venv/bin/python code/iphone_shot.py shoot [--out DIR] [--name NAME]
        trigger the iPhone (code/ble_shutter.py must be running, Camera app
        open), wait for the new photo and copy it at once.

    .venv/bin/python code/iphone_shot.py wifi-setup
        once, with the iPhone plugged in over USB: allow access over Wi-Fi.
        After that the cable is no longer needed (same Wi-Fi network as the PC).

Connection: USB if the iPhone is plugged in, otherwise Wi-Fi (last known address,
then a search on the network). IPHONE_IP=... forces the address.

The first time, the iPhone asks "Trust this computer?": answer Yes and type the
passcode. Files keep their extension (.JPG if the iPhone is set to "Most
Compatible", otherwise .HEIC).
"""
import argparse
import asyncio
import os
import re
import socket
import sys
import time
from pathlib import Path

from pymobiledevice3.lockdown import create_using_mobdev2, create_using_usbmux, get_mobdev2_lockdowns
from pymobiledevice3.exceptions import AfcFileNotFoundError
from pymobiledevice3.services.afc import AfcService

IMAGE_EXT = {".jpg", ".jpeg", ".heic", ".png", ".dng"}
SOCK_PATH = os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "ble_shutter.sock")
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "iphone_inbox"
IP_CACHE = Path.home() / ".cache" / "resistor-reader" / "iphone_ip"


def _num(name):
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else -1


async def newest_photo(afc):
    """Path of the most recent photo in DCIM (or None)."""
    folders = sorted(f for f in await afc.listdir("/DCIM") if re.fullmatch(r"\d{3}APPLE", f))  # not the import folders (1xxIMPRT)
    for folder in reversed(folders):
        files = [f for f in await afc.listdir(f"/DCIM/{folder}")
                 if Path(f).suffix.lower() in IMAGE_EXT]
        if files:
            return f"/DCIM/{folder}/{max(files, key=lambda f: (_num(f), f))}"
    return None


async def wait_new_photo(afc, before, timeout):
    """Wait for a photo newer than `before`, and for the iPhone to finish writing it.

    The app may first create a temporary file and then rename it
    (IMG_3118.HEIC -> IMG_3118D.HEIC): wait until the name and size of the
    latest photo stay the same over two reads in a row.
    """
    last, end = None, time.monotonic() + timeout
    while time.monotonic() < end:
        path = await newest_photo(afc)
        if path and path != before:
            try:
                state = (path, (await afc.stat(path))["st_size"])
            except AfcFileNotFoundError:
                state = None  # temporary file already renamed
            if state and state[1] > 0 and state == last:
                return path
            last = state
        await asyncio.sleep(0.2)
    return None


async def download(afc, path, out_dir, name=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(path).suffix.upper()
    dest = out_dir / ((name + ext) if name else Path(path).name)
    if dest.exists():
        raise FileExistsError(f"{dest} existe déjà : rien n'est écrasé")
    dest.write_bytes(await afc.get_file_contents(path))
    return dest


def press_shutter(key="up"):
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(2)
            s.connect(SOCK_PATH)
            s.sendall(b"press\n" if key == "up" else b"press-down\n")
            reply = s.recv(256).decode().strip()
    except OSError:
        raise SystemExit("Déclencheur absent : lancer d'abord code/ble_shutter.py")
    if reply != "ok":
        raise SystemExit(f"Déclencheur : {reply}")


async def connect_usb():
    if not os.path.exists("/var/run/usbmuxd"):
        return None  # usbmuxd only runs when an iPhone is plugged in
    try:
        return await create_using_usbmux(pair_timeout=60)
    except Exception:
        return None


async def connect_wifi():
    ip = os.environ.get("IPHONE_IP") or (IP_CACHE.read_text().strip() if IP_CACHE.exists() else None)
    if ip:
        try:
            lockdown = await asyncio.wait_for(create_using_mobdev2(hostname=ip), 5)
            IP_CACHE.parent.mkdir(parents=True, exist_ok=True)
            IP_CACHE.write_text(ip + "\n")
            return lockdown
        except Exception:
            pass  # the address may have changed: search the network
    found = None
    async for address, lockdown in get_mobdev2_lockdowns(only_paired=True, timeout=5):
        if found is None:
            found = lockdown
            IP_CACHE.parent.mkdir(parents=True, exist_ok=True)
            IP_CACHE.write_text(address.split("%")[0] + "\n")
        else:
            await lockdown.close()
    return found


async def connect():
    lockdown = await connect_usb() or await connect_wifi()
    if lockdown is None:
        raise SystemExit("iPhone introuvable, ni en USB ni en Wi-Fi. Wi-Fi : même réseau que le PC, "
                         "iPhone déverrouillé, accès autorisé une fois (wifi-setup, en USB). "
                         "USB : si l'iPhone est branché mais pas vu, sudo systemctl restart usbmuxd "
                         "puis le rebrancher.")
    return lockdown


async def wifi_setup():
    lockdown = await connect_usb()
    if lockdown is None:
        raise SystemExit("Brancher l'iPhone en USB sur le PC (pas sur l'écran), déverrouillé, puis relancer.")
    await lockdown.set_enable_wifi_connections(True)
    print("Accès Wi-Fi autorisé :", await lockdown.get_enable_wifi_connections())
    await lockdown.close()
    print("Débrancher l'iPhone, puis : .venv/bin/python code/iphone_shot.py latest")


async def latest(out_dir, name=None):
    lockdown = await connect()
    async with AfcService(lockdown) as afc:
        path = await newest_photo(afc)
        if path is None:
            raise SystemExit("Aucune photo dans la pellicule")
        return path, await download(afc, path, out_dir, name)


async def shoot(out_dir, name=None, timeout=15.0, key="up"):
    """Trigger the iPhone and return (iPhone path, local file, delay in s)."""
    lockdown = await connect()
    async with AfcService(lockdown) as afc:
        before = await newest_photo(afc)
        t0 = time.monotonic()
        press_shutter(key)
        path = await wait_new_photo(afc, before, timeout)
        if path:
            dest = await download(afc, path, out_dir, name)
            return path, dest, time.monotonic() - t0
    raise SystemExit(f"Pas de nouvelle photo après {timeout:.0f} s : "
                     "l'appli photo (Lumina) est-elle ouverte, iPhone déverrouillé ?")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["latest", "shoot", "wifi-setup"])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"dossier (défaut : {DEFAULT_OUT})")
    ap.add_argument("--key", choices=["up", "down"], default="up",
                    help="touche envoyée : volume + (défaut) ou volume -")
    ap.add_argument("--name", help="nom du fichier sans extension (défaut : nom iPhone)")
    args = ap.parse_args()

    if args.action == "wifi-setup":
        asyncio.run(wifi_setup())
    elif args.action == "latest":
        src, dest = asyncio.run(latest(args.out, args.name))
        print(f"{src} -> {dest}")
    else:
        src, dest, dt = asyncio.run(shoot(args.out, args.name, key=args.key))
        print(f"{src} -> {dest}  ({dt:.1f} s après le déclenchement)")


if __name__ == "__main__":
    sys.exit(main())
