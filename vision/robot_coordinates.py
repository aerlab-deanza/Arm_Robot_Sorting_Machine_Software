"""Map rectified tray coordinates to a surveyed planar robot base frame."""
import json
from pathlib import Path

import cv2
import numpy as np


class TrayToRobot:
    """The four surveyed robot-frame (x, y) corners in mm, clockwise from top-left."""

    def __init__(self, corners_mm):
        corners = np.asarray(corners_mm, dtype=np.float32)
        if (corners.shape != (4, 2) or not np.isfinite(corners).all()
                or not cv2.isContourConvex(corners)):
            raise ValueError("provide four finite robot-frame corners forming a convex quad")
        unit_square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        self.matrix = cv2.getPerspectiveTransform(unit_square, corners)
        if not np.isfinite(self.matrix).all() or np.linalg.matrix_rank(self.matrix) < 3:
            raise ValueError("tray-to-robot transform is singular")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "tray_corners_robot_mm" not in data:
            raise ValueError("robot calibration requires tray_corners_robot_mm")
        return cls(data["tray_corners_robot_mm"])

    def point_mm(self, u, v):
        x, y, scale = self.matrix @ [u, v, 1.0]
        return float(x / scale), float(y / scale)
