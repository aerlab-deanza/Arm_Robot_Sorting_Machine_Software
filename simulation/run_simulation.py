"""Replay synthetic sensor data and print a tip estimate for each reading."""
import argparse
import json
from pathlib import Path

from simulation.arm_parameters import WEIGHT_PER_MM
from simulation.model import shape_from_tension, TensionFilter
from simulation.sensor_data import DEFAULT_CSV, add_sensor_noise, read_sensor_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--window", type=int, default=15, help="odd median window in samples")
    args = parser.parse_args()
    rows = read_sensor_csv(args.input)
    tensions = [row["tension_n"] for row in rows]
    readings = add_sensor_noise(tensions, seed=args.seed) if args.noise else tensions
    filter_ = TensionFilter(args.window)
    for row, reading in zip(rows, readings):
        used = filter_.update(reading) if args.noise else reading
        shape = shape_from_tension(used, WEIGHT_PER_MM)
        print(json.dumps({"time_s": row["time_s"], "tension_n": float(reading),
                          "filtered_tension_n": float(used), **shape}))


if __name__ == "__main__":
    main()
