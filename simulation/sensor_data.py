"""Fake tension sensor data, with the arm's TRUE tip and curvature next to every reading.

The true shape comes from a fine Cosserat solve (with gravity). The model in
Tasks 7-10 never sees it: it only gets the tension.

Run from the project folder:  python simulation/sensor_data.py
"""

import csv
import os
import sys

import numpy as np

if __name__ == "__main__":
    # Run as a script: let Python find the "simulation" and "vision" folders.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulation.arm_parameters import (BENDING_STIFFNESS, LENGTH_MM, TENDON_OFFSET_MM,
                                       WEIGHT_PER_MM)
from vision.shape_models import cosserat_planar_static

FIELDS = ["time_s", "tension_n", "true_tip_x_mm", "true_tip_y_mm", "true_kappa_per_mm"]


def mean_curvature(backbone):
    """How much the arm turns per mm. backbone = array (N, 2) of points, base first."""
    backbone = np.asarray(backbone, dtype=float)
    steps = np.diff(backbone, axis=0)
    angles = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
    step_lengths = np.hypot(steps[:, 0], steps[:, 1])
    # The angles belong to the middles of the first and last steps.
    length_between = step_lengths.sum() - step_lengths[0] / 2 - step_lengths[-1] / 2
    return float((angles[-1] - angles[0]) / length_between)


def true_shape(tension_n, weight_per_mm=WEIGHT_PER_MM):
    """The arm's real shape for one tension: {"tip": [x, y], "kappa": k, "backbone": points}."""
    backbone = cosserat_planar_static(LENGTH_MM, BENDING_STIFFNESS, tension_n * TENDON_OFFSET_MM,
                                      weight_per_mm, n=400)
    return {
        "tip": [float(backbone[-1, 0]), float(backbone[-1, 1])],
        "kappa": mean_curvature(backbone),
        "backbone": backbone,
    }


def make_tension_series(seconds=12.0, rate_hz=10, peak_n=12.0):
    """Returns (time_s, tension_n), two numpy arrays.

    Up for 40% of the time, hold for 20%, back down for 40%.
    """
    time_s = np.arange(int(round(seconds * rate_hz))) / rate_hz
    tension_n = np.interp(time_s, [0, 0.4 * seconds, 0.6 * seconds, seconds], [0, peak_n, peak_n, 0])
    return time_s, tension_n


def make_sensor_rows(seconds=12.0, rate_hz=10, peak_n=12.0, weight_per_mm=WEIGHT_PER_MM):
    """One dict per reading, with exactly the names in FIELDS."""
    rows = []
    for t, tension in zip(*make_tension_series(seconds, rate_hz, peak_n)):
        shape = true_shape(float(tension), weight_per_mm)
        rows.append({
            "time_s": round(float(t), 3),
            "tension_n": round(float(tension), 3),
            "true_tip_x_mm": round(shape["tip"][0], 3),
            "true_tip_y_mm": round(shape["tip"][1], 3),
            "true_kappa_per_mm": round(shape["kappa"], 7),
        })
    return rows


def write_sensor_csv(rows, path):
    folder = os.path.dirname(os.fspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_sensor_csv(path):
    """The rows back, every value a float."""
    with open(path, newline="") as file:
        return [{name: float(value) for name, value in row.items()} for row in csv.DictReader(file)]


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tension.csv")
    rows = make_sensor_rows()
    write_sensor_csv(rows, out)
    print(f"Wrote {len(rows)} rows to {out}")
