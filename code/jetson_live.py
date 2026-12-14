"""Live demo on the Jetson: hold a resistor in front of the camera, its value appears in the terminal.

Same chain as the own Jetson photos, frame by frame:
  - the camera with the bench settings (data/reglages/jetson_settings.json, the copy on the Jetson);
  - a 640 x 640 square cut at full resolution around the resting spot (data/reglages/placement.json),
    done by nvvidconv on the Jetson, as capture_app.crop_640; then the soft sharpening of capture_app.sharpen;
  - the chosen model (m2s_b4_seed0) as a TensorRT FP16 engine at 640, and the main reading
    (direction cues + band repair), as jetson_resolution.py. No true value here, only the read one.
Differences with the photos, to state: one frame (the photos were the mean of 20 frames), resistor held by hand.
A value is called "stable" when the last STABLE_FRAMES frames gave the same one.

Run on the Jetson, from ~/coen6314, when nothing else uses the camera or the GPU (Ctrl+C to stop):
  .venv/bin/python code/jetson_live.py
  .venv/bin/python code/jetson_live.py --save runs/live    # also saves each frame with its boxes and value
Real conditions (outside the bench): --side 2464 --centre --auto reads the largest square of the whole
120-degree field, scaled down to 640, with automatic exposure and white balance. The scale-down makes the bands
SIDE / 640 times smaller than in the photos, so the resistor must come closer to be read; each line gives the
median size of the band boxes in the 640 image, to follow this.
Each frame's times go to runs/live_times.csv (camera wait, reading, frame to frame).
"""

import argparse
import csv
import json
import statistics
import subprocess
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from band_labels import box_corners
from hsv_baseline import IMAGE_SIZE, along_axis, code_reading, decode, fit_reading_cues
from jetson_tensorrt import TensorRTNetwork
from yolo_read import candidate_boxes, repair_bands, select_bands

ENGINE = Path("runs/m2s_b4_seed0/tensorrt/fp16_640.engine")
SETTINGS = Path("data/reglages/jetson_settings.json")
PLACEMENT = Path("data/reglages/placement.json")
SENSOR_WIDTH, SENSOR_HEIGHT = 3280, 2464  # full resolution, as the photos
STABLE_FRAMES = 5


def camera_command(side=IMAGE_SIZE, centre=False, auto=False):
    """gst-launch command that writes a side x side square of each frame, scaled to 640 x 640 (BGRx bytes)."""
    if auto:  # automatic exposure, gains and white balance
        source = ["nvarguscamerasrc", "sensor-id=0", "wbmode=1"]
    else:     # the bench settings of the photos
        settings = json.loads(SETTINGS.read_text())
        exposure = int(settings["jetson_exposure_ms"] * 1e6)
        gain, isp = settings["jetson_gain"], settings["jetson_isp_gain"]
        source = ["nvarguscamerasrc", "sensor-id=0", f"exposuretimerange={exposure} {exposure}",
                  f"gainrange={gain} {gain}", f"ispdigitalgainrange={isp} {isp}",
                  f"wbmode={settings['jetson_wbmode']}", *settings.get("jetson_extra", [])]
    # Square centred on the resting spot (as capture_app.crop_box) or on the sensor, kept inside the frame.
    cx, cy = (SENSOR_WIDTH / 2, SENSOR_HEIGHT / 2) if centre else json.loads(PLACEMENT.read_text())["jetson"]
    left = min(max(round(cx - side / 2), 0), SENSOR_WIDTH - side)
    top = min(max(round(cy - side / 2), 0), SENSOR_HEIGHT - side)
    return ["gst-launch-1.0", "-q", *source, "!",
            f"video/x-raw(memory:NVMM),width={SENSOR_WIDTH},height={SENSOR_HEIGHT},framerate=21/1", "!",
            "nvvidconv", f"left={left}", f"top={top}", f"right={left + side}", f"bottom={top + side}", "!",
            f"video/x-raw,format=BGRx,width={IMAGE_SIZE},height={IMAGE_SIZE}", "!", "fdsink", "fd=1"]


def sharpen(pixels):
    """Same filter as capture_app.sharpen (median 3 + unsharp r2 120% t2), applied to the Jetson training photos.
    The median is OpenCV's: same pixels as PIL's MedianFilter(3) (checked on a Jetson photo: 0 differences),
    13 ms instead of 126 ms on the Jetson."""
    return Image.fromarray(cv2.medianBlur(pixels, 3)).filter(ImageFilter.UnsharpMask(radius=2, percent=120, threshold=2))


def read_value(network, image, cues):
    """Boxes, scores, colours read (in order) and value in ohms (None if no valid code); as yolo_read.read_image."""
    all_boxes, all_scores = candidate_boxes(network, image)
    boxes, scores = repair_bands(*select_bands(all_boxes, all_scores), all_boxes, all_scores)
    if len(boxes) < 3:
        return boxes, [], None
    outlines = [box_corners((x1 + x2) / 2 / IMAGE_SIZE, (y1 + y2) / 2 / IMAGE_SIZE,
                            (x2 - x1) / IMAGE_SIZE, (y2 - y1) / IMAGE_SIZE) for x1, y1, x2, y2 in boxes.tolist()]
    order, positions = along_axis(outlines)
    shares = scores[order] / scores[order].sum(dim=1, keepdim=True)
    reading = code_reading(-torch.log(shares.clamp(min=1e-9)).numpy(), positions, cues)
    return boxes, reading, decode(reading) if reading else None


def ohms_text(value):
    if value is None:
        return "no valid code"
    for factor, prefix in ((1e6, "M"), (1e3, "k"), (1, "")):
        if value >= factor:
            return f"{value / factor:.3g} {prefix}ohm"
    return f"{value:.3g} ohm"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", type=Path, help="folder for the annotated frames (JPEG)")
    parser.add_argument("--side", type=int, default=IMAGE_SIZE,
                        help=f"side of the square cut from the sensor, scaled to {IMAGE_SIZE} (default {IMAGE_SIZE}: no scaling; "
                             f"at most {SENSOR_HEIGHT}: the whole height of the field)")
    parser.add_argument("--centre", action="store_true", help="square centred on the sensor, not on the resting spot")
    parser.add_argument("--auto", action="store_true", help="automatic exposure and white balance, not the bench settings")
    parser.add_argument("--frames", type=int, default=0, help="stop after this many frames (default: run until Ctrl+C)")
    args = parser.parse_args()
    if not IMAGE_SIZE <= args.side <= SENSOR_HEIGHT:
        raise SystemExit(f"--side must be between {IMAGE_SIZE} and {SENSOR_HEIGHT}")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    network, cues = TensorRTNetwork(ENGINE), fit_reading_cues()
    frame_bytes = IMAGE_SIZE * IMAGE_SIZE * 4
    camera = subprocess.Popen(camera_command(args.side, args.centre, args.auto), stdout=subprocess.PIPE, bufsize=frame_bytes)
    recent = deque(maxlen=STABLE_FRAMES)
    times_file = open("runs/live_times.csv", "w", newline="", encoding="utf-8")
    times = csv.writer(times_file)
    times.writerow(["frame", "camera_wait_ms", "reading_ms", "frame_to_frame_ms", "colours", "value_ohms", "band_px"])
    readings, previous, number = [], time.perf_counter(), 0
    print(f"Camera started: {args.side} px square {'at the centre of the sensor' if args.centre else 'around the resting spot'}"
          f"{', scaled to ' + str(IMAGE_SIZE) if args.side > IMAGE_SIZE else ''}, "
          f"{'automatic exposure' if args.auto else 'bench settings'}. Ctrl+C to stop.")
    try:
        while True:
            start = time.perf_counter()
            data = camera.stdout.read(frame_bytes)
            if len(data) < frame_bytes:
                print("camera stopped")
                break
            got = time.perf_counter()
            pixels = np.frombuffer(data, np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 4)[:, :, 2::-1]  # BGRx -> RGB
            image = sharpen(np.ascontiguousarray(pixels))
            boxes, reading, value = read_value(network, image, cues)
            done = time.perf_counter()
            number += 1
            recent.append(value)
            stable = len(recent) == STABLE_FRAMES and value is not None and recent.count(value) == STABLE_FRAMES
            reading_ms, frame_ms = 1000 * (done - got), 1000 * (done - previous)
            # median side of the band boxes, in pixels of the 640 image (the photos: about 15 x 18 px on the Jetson)
            band_px = torch.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).median().item() if len(boxes) else 0.0
            previous = done
            if number > 20:  # warm-up frames left out of the summary
                readings.append(reading_ms)
            times.writerow([number, f"{1000 * (got - start):.1f}", f"{reading_ms:.1f}", f"{frame_ms:.1f}",
                            " ".join(reading), value if value is not None else "", f"{band_px:.1f}"])
            times_file.flush()
            print(f"{number:5d}  {'STABLE ' if stable else '       '}{ohms_text(value):>14}  "
                  f"{' '.join(reading):<36} bands {band_px:4.1f} px  reading {reading_ms:5.1f} ms  {1000 / frame_ms:4.1f} img/s",
                  flush=True)
            if args.frames and number >= args.frames:
                break
            if args.save:
                draw = ImageDraw.Draw(image)
                for box in boxes.tolist():
                    draw.rectangle(box, outline="#00ff00", width=2)
                draw.rectangle((0, 0, IMAGE_SIZE, 34), fill="#000000")
                draw.text((8, 8), f"{ohms_text(value)}   {' '.join(reading)}", fill="#ffffff")
                image.save(args.save / f"{number:05d}.jpg", quality=90)
    except KeyboardInterrupt:
        pass
    finally:
        camera.terminate()
        times_file.close()
    if readings:
        readings.sort()
        print(f"\n{number} frames; reading (frame in memory to value, sharpening included) median {statistics.median(readings):.1f} ms, "
              f"p95 {readings[int(0.95 * (len(readings) - 1))]:.1f} ms; times in runs/live_times.csv")


if __name__ == "__main__":
    main()
