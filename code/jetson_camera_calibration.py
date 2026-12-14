"""Colour correction of the Jetson camera (IMX219), fitted once per photo session.

The camera has three defects, found with control photos on 2026-12-02:
  1. the module's red LED lights the sensor: it stays covered (blue tack or foil), nothing to
     correct here;
  2. the dark tones lean magenta (residual black level in the ISP): even a fully dark frame is
     R 48, G 23, B 44;
  3. the lens shading: a white sheet is pink in the centre and green-cyan at the edges.

Correction, in two steps, each fitted at the start of the session (same lamp, same framing):
  - shading: each channel is divided by its own brightness map, measured on a photo of a white
    sheet that fills the frame (smoothed, then divided by its mean);
  - level: one curve per channel, through the six grey patches of the colour chart v1 (white to
    black), maps each channel to the green value of that patch: the greys become neutral.
The same calibration is then applied, unchanged, to every Jetson photo of the session. Raw
photos are never modified: corrected copies are written next to them, in PNG.

Run from the project root:
  .venv/bin/python code/jetson_camera_calibration.py fit --flat SHEET.jpg --chart CHART.jpg \
      --greys "x,y x,y x,y x,y x,y x,y" --out SESSION.npz
      (--greys: pixel centres of the white, 85 %, 65 %, 45 %, 25 % and black patches, in order)
  .venv/bin/python code/jetson_camera_calibration.py apply --calibration SESSION.npz --out-dir DIR PHOTO.jpg ...
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SHADING_SIZE = (328, 246)  # the shading map is kept small: it varies slowly across the image
SHADING_BLUR = 4           # pixels of the small map: removes the paper texture and the noise
PATCH_HALF = 30            # half side of the square measured in each patch (full-size pixels)
WHITE_FRACTION = 0.4       # white area of the flat photo: brighter than 40 % of its near-maximum (the surroundings stay under 30 %)
FULL_FRAME_SHARE = 0.9     # white area over 90 % of the frame: the sheet fills it, map measured as is
MIN_SHADING = 0.3          # floor of the fitted lens map, so far corners are not blown up
BURNED_LEVEL = 225         # the ISP output tops out near 235: a pixel whose three channels pass this is burned
BURNED_SHARE = 0.05        # more than 5 % of burned pixels: the photo is overexposed, refuse it


def burned_share(path):
    """Share of the photo's pixels burned to white (all three channels near the ISP ceiling)."""
    return float((load(path).min(axis=2) >= BURNED_LEVEL).mean())


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=float)


def patch_colour(image, x, y):
    return np.median(image[y - PATCH_HALF:y + PATCH_HALF, x - PATCH_HALF:x + PATCH_HALF].reshape(-1, 3), axis=0)


def shading_map(flat_path):
    """Small map, per channel: brightness on the white sheet divided by its mean.

    When the white area does not fill the frame (white screen of the bench, 2026-12-11), the map
    is not measured outside it: a smooth lens model (radial terms plus a tilt) is fitted on the
    white area alone and extended to the whole frame. Otherwise the dark surroundings would be
    taken for vignetting and pushed up to grey."""
    small = Image.open(flat_path).convert("RGB").resize(SHADING_SIZE, Image.BILINEAR)
    small = np.asarray(small.filter(ImageFilter.GaussianBlur(SHADING_BLUR)), dtype=float)
    light = small.mean(axis=2)
    white = light > WHITE_FRACTION * np.percentile(light, 99)
    # pull the mask in from its edges: the screen border and the blur would bias the fit
    white = np.asarray(Image.fromarray(white.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(5))) > 0
    if white.mean() > FULL_FRAME_SHARE:
        return small / small.mean(axis=(0, 1))  # the sheet fills the frame: measured map
    h, w = light.shape
    y, x = np.mgrid[0:h, 0:w]
    x = (x - w / 2) / (w / 2)
    y = (y - h / 2) / (w / 2)  # same scale on both axes: the lens is round
    # beyond the white area the model is held at its edge value instead of being extrapolated
    x = x.clip(x[white].min(), x[white].max())
    y = y.clip(y[white].min(), y[white].max())
    r2 = np.minimum(x * x + y * y, (x * x + y * y)[white].max())
    terms = np.stack([np.ones_like(x), x, y, r2, r2 * r2], axis=-1)
    # on the white area itself the measured map is kept (it also holds the screen's own colour
    # shift with viewing angle, which the smooth model cannot follow); the model fills the rest,
    # with a soft seam between the two
    weight = np.asarray(Image.fromarray((white * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)),
                        dtype=float) / 255
    weight = np.where(white, 1.0, weight)
    maps = []
    for c in range(3):
        coef, *_ = np.linalg.lstsq(terms[white], small[..., c][white], rcond=None)
        model = terms @ coef
        model = np.maximum(model, MIN_SHADING * model[white].max())  # corners far from the screen
        mixed = weight * small[..., c] + (1 - weight) * model
        maps.append(mixed / mixed[white].mean())
    return np.stack(maps, axis=-1)


def remove_shading(image, shading):
    size = (image.shape[1], image.shape[0])
    full = np.stack([np.asarray(Image.fromarray(shading[..., c].astype(np.float32)).resize(size, Image.BILINEAR))
                     for c in range(3)], axis=-1)
    return image / full


def correct(image, calibration):
    """Corrected copy of a photo (array H x W x 3, 0-255): shading, then the grey curves."""
    image = remove_shading(image, calibration["shading"])
    channels = [np.interp(image[..., c], calibration["inputs"][c], calibration["targets"]) for c in range(3)]
    return np.stack(channels, axis=-1).clip(0, 255)


def fit(flat_path, chart_path, greys, output_path):
    for label, path in (("white sheet", flat_path), ("chart", chart_path)):
        share = burned_share(path)
        if share > BURNED_SHARE:
            raise ValueError(f"the {label} photo is overexposed ({share:.0%} of it burned to white, "
                             f"{path.name}): take it again with a lower exposure")
    shading = shading_map(flat_path)
    chart = remove_shading(load(chart_path), shading)
    measured = np.array([patch_colour(chart, x, y) for x, y in greys])  # 6 patches x 3 channels
    order = np.argsort(measured[:, 1])  # patches from dark to light, the same order on every channel
    targets = np.r_[0, measured[order, 1], 255]
    inputs = np.array([np.r_[0, measured[order, c], 255] for c in range(3)])
    if np.any(np.diff(inputs, axis=1) <= 0):
        raise ValueError("a channel does not rise from black to white: check the patch positions")
    np.savez(output_path, shading=shading, inputs=inputs, targets=targets)
    corrected = correct(load(chart_path), {"shading": shading, "inputs": inputs, "targets": targets})
    print(f"Calibration written to {output_path}. Grey patches, R/G and B/G before -> after:")
    before = load(chart_path)
    for name, (x, y) in zip(["white", "grey 85 %", "grey 65 %", "grey 45 %", "grey 25 %", "black"], greys):
        r0, g0, b0 = patch_colour(before, x, y)
        r1, g1, b1 = patch_colour(corrected, x, y)
        print(f"  {name:<10} {r0 / g0:.2f} {b0 / g0:.2f} -> {r1 / g1:.2f} {b1 / g1:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fit_parser = commands.add_parser("fit", help="fit the calibration of one session")
    fit_parser.add_argument("--flat", type=Path, required=True, help="photo of a white sheet filling the frame")
    fit_parser.add_argument("--chart", type=Path, required=True, help="photo of the colour chart v1")
    fit_parser.add_argument("--greys", required=True, help="six patch centres 'x,y', white to black")
    fit_parser.add_argument("--out", type=Path, required=True, help="calibration file (.npz)")
    apply_parser = commands.add_parser("apply", help="write corrected copies of photos")
    apply_parser.add_argument("--calibration", type=Path, required=True)
    apply_parser.add_argument("--out-dir", type=Path, required=True)
    apply_parser.add_argument("photos", type=Path, nargs="+")
    args = parser.parse_args()

    if args.command == "fit":
        greys = [tuple(int(value) for value in pair.split(",")) for pair in args.greys.split()]
        if len(greys) != 6:
            raise ValueError("--greys needs six positions")
        fit(args.flat, args.chart, greys, args.out)
    else:
        calibration = dict(np.load(args.calibration))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for photo in args.photos:
            corrected = correct(load(photo), calibration)
            Image.fromarray(corrected.round().astype(np.uint8)).save(args.out_dir / f"{photo.stem}.png")
            print(f"{photo} -> {args.out_dir / (photo.stem + '.png')}")


if __name__ == "__main__":
    main()
