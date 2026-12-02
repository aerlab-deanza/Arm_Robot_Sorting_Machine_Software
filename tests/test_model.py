import numpy as np

from simulation.arm_parameters import LENGTH_MM
from simulation.model import shape_from_tension
from simulation.sensor_data import true_shape


def distance(a, b):
    return float(np.hypot(*(np.array(a) - np.array(b))))


def test_no_gravity_arm_is_worked_out():
    for tension in (0.0, 2.0, 6.0, 12.0):
        truth = true_shape(tension, weight_per_mm=0.0)
        got = shape_from_tension(tension)
        assert distance(got["tip"], truth["tip"]) < 0.5            # mm
        assert abs(got["kappa"] - truth["kappa"]) < 1e-5


def test_zero_tension_is_a_straight_arm():
    got = shape_from_tension(0.0)
    assert distance(got["tip"], [0.0, LENGTH_MM]) < 0.5 and got["kappa"] == 0.0
