"""Generate a deterministic ramp, plateau and release with numerical reference labels."""
import argparse
import csv
from pathlib import Path

import numpy as np

from simulation.arm_parameters import BENDING_STIFFNESS, LENGTH_MM, TENDON_OFFSET_MM, WEIGHT_PER_MM
from simulation.model import mean_curvature
from vision.shape_models import cosserat_planar_static


FIELDS = ("time_s", "tension_n", "true_tip_x_mm", "true_tip_y_mm", "true_kappa_per_mm")
DEFAULT_CSV = Path(__file__).with_name("data") / "tension.csv"


def true_shape(tension_n, weight_per_mm=WEIGHT_PER_MM):
    """Numerical reference at higher resolution than the prediction model."""
    backbone = cosserat_planar_static(
        LENGTH_MM, BENDING_STIFFNESS, tension_n * TENDON_OFFSET_MM, weight_per_mm, n=400,
    )
    return {"tip": backbone[-1].tolist(), "kappa": mean_curvature(backbone), "backbone": backbone}


def make_tension_series(seconds=12.0, rate_hz=10, peak_n=12.0):
    time_s = np.arange(int(seconds * rate_hz)) / rate_hz
    tension_n = np.interp(time_s, [0, 0.4 * seconds, 0.6 * seconds, seconds], [0, peak_n, peak_n, 0])
    return time_s, tension_n


def make_sensor_rows(seconds=12.0, rate_hz=10, peak_n=12.0, weight_per_mm=WEIGHT_PER_MM):
    time_s, tension_n = make_tension_series(seconds, rate_hz, peak_n)
    rows = []
    for timestamp, tension in zip(time_s, tension_n):
        shape = true_shape(tension, weight_per_mm)
        values = (round(float(timestamp), 6), round(float(tension), 6),
                  *(round(value, 4) for value in shape["tip"]), round(shape["kappa"], 8))
        rows.append(dict(zip(FIELDS, values)))
    return rows


def write_sensor_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_sensor_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("unexpected sensor CSV columns")
        return [{key: float(value) for key, value in row.items()} for row in reader]


def add_sensor_noise(tension_n, sigma_n=0.2, spike_chance=0.05, spike_n=2.0, seed=0):
    """Apply seeded Gaussian noise and occasional positive or negative spikes."""
    tension_n = np.asarray(tension_n, dtype=float)
    rng = np.random.default_rng(seed)
    noisy = tension_n + rng.normal(0, sigma_n, tension_n.shape)
    spikes = rng.random(tension_n.shape) < spike_chance
    noisy[spikes] += spike_n * rng.choice((-1, 1), size=np.count_nonzero(spikes))
    return noisy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    write_sensor_csv(make_sensor_rows(), args.output)


if __name__ == "__main__":
    main()
