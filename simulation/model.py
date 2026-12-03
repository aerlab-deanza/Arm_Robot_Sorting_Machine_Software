"""Estimate the tip and mean curvature from tendon tension."""
from collections import deque

import numpy as np

from simulation.arm_parameters import BENDING_STIFFNESS, LENGTH_MM, TENDON_OFFSET_MM
from vision.shape_models import cosserat_planar_static, pcc_points


def mean_curvature(backbone):
    """Estimate signed mean curvature from the change of segment headings."""
    steps = np.diff(backbone, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    angles = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
    mid_to_mid = np.sum(lengths) - (lengths[0] + lengths[-1]) / 2
    return float((angles[-1] - angles[0]) / mid_to_mid)


def shape_from_tension(tension_n, weight_per_mm=0.0):
    """Return tip coordinates in mm and curvature in inverse mm."""
    moment = tension_n * TENDON_OFFSET_MM
    if weight_per_mm:
        backbone = cosserat_planar_static(LENGTH_MM, BENDING_STIFFNESS, moment, weight_per_mm)
        curvature = mean_curvature(backbone)
    else:
        curvature = moment / BENDING_STIFFNESS
        backbone = pcc_points(curvature, LENGTH_MM)
    return {"tip": backbone[-1].tolist(), "kappa": float(curvature)}


class TensionFilter:
    """Causal median of the last few finite tension readings."""

    def __init__(self, window=15):
        if window < 1 or window % 2 == 0:
            raise ValueError("tension filter window must be positive and odd")
        self.readings = deque(maxlen=window)

    def update(self, tension_n):
        if not np.isfinite(tension_n):
            raise ValueError("tension must be finite")
        self.readings.append(tension_n)
        return float(np.median(self.readings))
