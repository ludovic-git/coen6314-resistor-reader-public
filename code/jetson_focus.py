#!/usr/bin/env python3
# Comments translated from French and rewritten with an AI assistant for the submission.
"""Focus aid for the Jetson camera. Runs ON the Jetson, started by
code/capture_app.py ("Mise au point" button): the camera films continuously and the
script prints, for each frame, the sharpness of a square around the resistor
(variance of the Laplacian: the higher, the sharper). Every 5 frames the square is
saved to /dev/shm/rr_focus.jpg for the preview.

    python3 jetson_focus.py CX CY HALF_SIDE "nvarguscamerasrc OPTIONS"
"""
import sys

import cv2

cx, cy, half = (int(v) for v in sys.argv[1:4])
source_options = sys.argv[4]
pipeline = (f"nvarguscamerasrc {source_options} ! "
            "video/x-raw(memory:NVMM),width=3280,height=2464,framerate=21/1 ! nvvidconv ! "
            "video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! "
            "appsink drop=true max-buffers=1")
camera = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
count = 0
while True:
    ok, frame = camera.read()
    if not ok:
        print("erreur caméra", flush=True)
        break
    square = frame[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half]
    grey = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    print(f"{cv2.Laplacian(grey, cv2.CV_64F).var():.1f}", flush=True)
    count += 1
    if count % 5 == 0:
        cv2.imwrite("/dev/shm/rr_focus.jpg", square, [cv2.IMWRITE_JPEG_QUALITY, 85])
