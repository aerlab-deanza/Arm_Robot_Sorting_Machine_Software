"""Measure HSV profiles from hand-labeled cap interiors on a rectified tray image."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


COLORS = ("red", "blue", "purple")
HSV_MAX = (179, 255, 255)


def load_colors(path):
    """Read a profile and reject malformed or incomplete HSV bounds."""
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or set(profile) != set(COLORS):
        raise ValueError("color profile must contain red, blue and purple")
    for boxes in profile.values():
        if not isinstance(boxes, list) or not boxes:
            raise ValueError("each color needs at least one HSV interval")
        for box in boxes:
            if (not isinstance(box, list) or len(box) != 2 or
                    any(not isinstance(row, list) or len(row) != 3 for row in box)):
                raise ValueError("an HSV interval requires two HSV triples")
            if any(type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= maximum
                   for lo, hi, maximum in zip(*box, HSV_MAX)):
                raise ValueError("HSV interval bounds are out of range or inverted")
    return profile


def save_colors(path, profile):
    Path(path).write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")


def measure_colors(image, samples, radius=5, margin=(5, 20, 25)):
    """Use labeled interior clicks to derive robust HSV intervals, including hue wrap."""
    if not isinstance(samples, dict) or set(samples) != set(COLORS):
        raise ValueError("sample one or more cap interiors for each of red, blue and purple")
    if radius < 1:
        raise ValueError("sample radius must be positive")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    offsets = np.arange(-radius, radius + 1)
    dx, dy = np.meshgrid(offsets, offsets)
    disk = dx**2 + dy**2 <= radius**2
    profile = {}
    for name in COLORS:
        patches = []
        for x, y in samples[name]:
            if (type(x) is not int or type(y) is not int or
                    not radius <= x < width - radius or not radius <= y < height - radius):
                raise ValueError(f"{name} sample patch lies outside the image")
            patches.append(hsv[y + dy[disk], x + dx[disk]])
        if not patches:
            raise ValueError(f"missing {name} sample")
        pixels = np.concatenate(patches).astype(int)
        hue = np.sort(pixels[:, 0])
        # Cut the hue circle at its largest empty gap, then take quantiles on a line.
        gaps = np.diff(np.r_[hue, hue[0] + 180])
        start = hue[(np.argmax(gaps) + 1) % len(hue)]
        pixels[:, 0] = (pixels[:, 0] - start) % 180
        lower = np.floor(np.percentile(pixels, 5, axis=0)).astype(int) - margin
        upper = np.ceil(np.percentile(pixels, 95, axis=0)).astype(int) + margin
        lower[1:] = np.maximum(lower[1:], 0)
        upper[1:] = np.minimum(upper[1:], 255)
        lo, hi = int(lower[0] + start), int(upper[0] + start)
        if hi - lo >= 179:
            spans = [(0, 179)]
        elif lo // 180 != hi // 180:
            spans = [(0, hi % 180), (lo % 180, 179)]
        else:
            spans = [(lo % 180, hi % 180)]
        profile[name] = [[[a, *lower[1:].tolist()], [b, *upper[1:].tolist()]]
                         for a, b in spans]
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="saved top-down tray image")
    parser.add_argument("samples", help="JSON mapping each color to a list of [x, y] pixels")
    parser.add_argument("output", help="output HSV profile JSON")
    args = parser.parse_args()
    try:
        image = cv2.imread(args.image)
        if image is None:
            raise ValueError(f"could not read image {args.image}")
        samples = json.loads(Path(args.samples).read_text(encoding="utf-8"))
        save_colors(args.output, measure_colors(image, samples))
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
