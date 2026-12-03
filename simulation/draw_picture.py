"""Render a synthetic single-camera view of an arm backbone."""
import cv2
import numpy as np


def draw_arm_picture(backbone_mm, px_per_mm=1.0, base_px=(320, 440),
                     width_px=22, size=(480, 640)):
    image = np.full((*size, 3), 235, dtype=np.uint8)
    points = np.asarray(backbone_mm) * (px_per_mm * np.array([1, -1])) + base_px
    cv2.polylines(image, [np.rint(points).astype(np.int32)], False, (20, 20, 20), width_px,
                  cv2.LINE_AA)
    return image
