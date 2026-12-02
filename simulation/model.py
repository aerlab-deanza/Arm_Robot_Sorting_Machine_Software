"""Work out the arm's tip and curvature from the tendon tension.

The tendon pulls at distance d from the arm's middle line, so it bends the arm
with a moment T * d. The arm resists with its stiffness EI, so the curvature is
kappa = T * d / EI. Constant curvature means one circular arc (PCC model).
"""

from simulation.arm_parameters import BENDING_STIFFNESS, LENGTH_MM, TENDON_OFFSET_MM
from vision.shape_models import pcc_points


def shape_from_tension(tension_n, weight_per_mm=0.0):
    """Tension (N) -> {"tip": [x, y] in mm, "kappa": curvature per mm}. weight_per_mm 0 = no gravity.

    Task 7: one arc, no gravity. weight_per_mm is not used yet (Task 8 adds it).
    """
    moment = tension_n * TENDON_OFFSET_MM
    kappa = moment / BENDING_STIFFNESS
    tip = pcc_points(kappa, LENGTH_MM, 100)[-1]
    return {"tip": [float(tip[0]), float(tip[1])], "kappa": float(kappa)}
