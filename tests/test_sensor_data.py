import numpy as np

from simulation.arm_parameters import BENDING_STIFFNESS, TENDON_OFFSET_MM
from simulation.sensor_data import (make_sensor_rows, make_tension_series, read_sensor_csv,
                                    true_shape, write_sensor_csv)


def test_tension_goes_up_holds_and_comes_back():
    time_s, tension_n = make_tension_series(seconds=12.0, rate_hz=10, peak_n=12.0)
    assert len(time_s) == len(tension_n) == 120
    assert tension_n[0] == 0 and abs(tension_n.max() - 12.0) < 1e-9
    assert np.all(tension_n[50:58] == 12.0)          # the hold in the middle
    assert tension_n[-1] < 0.5                       # almost back to zero


def test_no_gravity_arm_is_an_arc():
    shape = true_shape(8.0, weight_per_mm=0.0)
    assert abs(shape["kappa"] - 8.0 * TENDON_OFFSET_MM / BENDING_STIFFNESS) < 1e-6


def test_gravity_pulls_the_tip_down():
    assert true_shape(8.0)["tip"][1] < true_shape(8.0, weight_per_mm=0.0)["tip"][1]


def test_csv_round_trip(tmp_path):
    rows = make_sensor_rows(seconds=2.0, rate_hz=10)
    path = tmp_path / "data.csv"
    write_sensor_csv(rows, path)
    back = read_sensor_csv(path)
    assert len(back) == 20
    assert set(back[0]) == {"time_s", "tension_n", "true_tip_x_mm", "true_tip_y_mm", "true_kappa_per_mm"}
    assert abs(back[5]["true_tip_x_mm"] - rows[5]["true_tip_x_mm"]) < 1e-3
