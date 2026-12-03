"""Measure tray, color and arm tracking behavior through their normal entry points."""
import json
import sys

import cv2
import numpy as np
import pytest

from vision import arm_vision as arm_cli
from vision import tray_object_pipeline as tray_cli
from vision.arm_vision import ShapeSmoother, estimate_shape
from vision.caps import find_objects
from vision.shape_models import pcc_points
from vision.tray import find_tray_corners, order_corners


def tray_frame(corners, obstruction=None):
    frame = np.full((360, 480, 3), 210, dtype=np.uint8)
    cv2.fillConvexPoly(frame, corners, (30, 30, 30))
    top = (corners[0] + corners[1]) // 2
    if obstruction == "thin cable":
        cv2.line(frame, tuple(top + (-18, -46)), tuple(top + (0, 7)), (30, 30, 30), 4)
    elif obstruction == "connector":
        cv2.rectangle(frame, tuple(top + (-19, -24)), tuple(top + (28, 8)), (30, 30, 30), -1)
    elif obstruction == "edge blob":
        side = (corners[1] + corners[2]) // 2
        cv2.circle(frame, tuple(side), 18, (30, 30, 30), -1)
    return frame


@pytest.mark.parametrize("corners", [
    ((90, 100), (390, 100), (390, 285), (90, 285)),
    ((110, 105), (375, 78), (420, 278), (70, 304)),
], ids=["straight", "perspective"])
@pytest.mark.parametrize("obstruction", [None, "thin cable", "connector", "edge blob"])
def test_tray_corner_error(corners, obstruction):
    corners = np.array(corners, dtype=np.int32)
    detected, _ = find_tray_corners(
        tray_frame(corners, obstruction), 0, 179, 0, 0, 255, 85, 0.04, 9
    )
    assert detected is not None
    error = np.linalg.norm(detected - order_corners(corners), axis=1).max()
    print(f"corner max error ({obstruction}): {error:.3f} px")
    assert error <= 3


def color_scene(hsv_values):
    centers = {"red": (55, 70), "blue": (145, 110), "purple": (240, 65)}
    hsv = np.full((180, 300, 3), (105, 105, 53), dtype=np.uint8)
    for name, center in centers.items():
        cv2.circle(hsv, center, 16, hsv_values[name], -1)
    cv2.circle(hsv, (210, 130), 13, (106, 90, 117), -1)  # blue-ish reflection
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), centers


def test_measured_colors_generalize_to_a_second_frame(tmp_path):
    from vision.caps import make_color_masks

    train, centers = color_scene({"red": (179, 205, 205), "blue": (97, 193, 165),
                                  "purple": (157, 128, 180)})
    held_out, _ = color_scene({"red": (1, 213, 198), "blue": (95, 186, 156),
                               "purple": (160, 121, 173)})
    normal, _, _ = make_color_masks(held_out, 70, 45)
    default_count = len(find_objects(held_out, normal, 0.0005))
    print(f"default color detections: {default_count}/3")
    from vision.color_calibration import load_colors, measure_colors, save_colors

    profile = measure_colors(train, {name: [xy] for name, xy in centers.items()})
    path = tmp_path / "colors.json"
    save_colors(path, profile)
    assert load_colors(path) == profile
    masks, _, _ = make_color_masks(held_out, 70, 45, color_ranges=load_colors(path))
    objects = find_objects(held_out, masks, 0.0005)
    print(f"calibrated color detections: {len(objects)}/3")
    assert {obj["color"] for obj in objects} == centers.keys()
    assert len(objects) == 3
    for obj in objects:
        assert np.linalg.norm(np.array(centers[obj["color"]]) -
                              (obj["center_x"], obj["center_y"])) < 2
    empty = cv2.cvtColor(np.full((180, 300, 3), (105, 105, 53), np.uint8), cv2.COLOR_HSV2BGR)
    empty_masks, _, _ = make_color_masks(empty, 70, 45, color_ranges=profile)
    assert not find_objects(empty, empty_masks, 0.0005)


@pytest.mark.parametrize("headless", [False, True], ids=["gui", "headless"])
def test_cli_logs_each_detection_without_clobbering_previous_runs(
    monkeypatch, tmp_path, capsys, headless
):
    frame = tray_frame(np.array([(70, 80), (410, 80), (410, 300), (70, 300)]))
    cv2.circle(frame, (168, 155), 17, (40, 40, 220), -1)
    cv2.circle(frame, (300, 228), 16, (200, 60, 60), -1)
    class Camera:
        frames = 26
        released = False

        def read(self):
            self.frames -= 1
            return (True, frame.copy()) if self.frames >= 0 else (False, None)

        def release(self):
            self.released = True

    camera = Camera()
    seen = []
    process = tray_cli.TrayCapPipeline.process_frame

    def capture_results(self, image, timestamp):
        result = process(self, image, timestamp)
        seen.append(result)
        return result

    log = tmp_path / "sessions" / "caps.jsonl"
    log.parent.mkdir()
    log.write_text('{"frame": 0}\n', encoding="utf-8")
    argv = ["tray", "--camera-index", "0", "--log-file", str(log)]
    if headless:
        argv.append("--no-gui")
    else:
        snapshot = tmp_path / "tray.png"
        argv.extend(["--snapshot", str(snapshot)])
    ticks = iter(np.arange(0, 3, 0.1))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(tray_cli.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(tray_cli, "open_capture", lambda *args: camera)
    monkeypatch.setattr(tray_cli.TrayCapPipeline, "process_frame", capture_results)
    monkeypatch.setattr(tray_cli, "arrange_preview_windows", lambda: None)
    monkeypatch.setattr(tray_cli, "show_results", lambda *args: None)
    keys = iter([0] * 16 + [ord("s")] + [0] * 10)
    monkeypatch.setattr(tray_cli.cv2, "waitKey", lambda *args: next(keys))
    monkeypatch.setattr(tray_cli.cv2, "destroyAllWindows", lambda: None)
    with pytest.raises(SystemExit, match="frames stopped"):
        tray_cli.main()
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert camera.released
    assert records[0] == {"frame": 0}
    expected = [(i, cap["color"]) for i, result in enumerate(seen, 1) for cap in result.objects]
    assert len(expected) >= 30
    assert [(r["frame"], r["color"]) for r in records[1:]] == expected
    assert set(records[1]) == {
        "frame", "time_ms", "color", "u", "v", "center_x", "center_y", "box", "area",
    }
    if headless:
        assert len([json.loads(line) for line in capsys.readouterr().out.splitlines()]) == 26
    else:
        saved = cv2.imread(str(snapshot))
        np.testing.assert_array_equal(saved, seen[16].straight_tray)
    print(f"detection records: {len(records) - 1}/{len(expected)}")


def draw_arm(backbone, base=(320, 440), width=22):
    image = np.full((480, 640, 3), 230, dtype=np.uint8)
    pixels = np.rint(backbone * [1, -1] + base).astype(np.int32)
    cv2.polylines(image, [pixels], False, (38, 38, 38), width, cv2.LINE_8)
    return image


@pytest.mark.parametrize("curvature", [0.0, 0.0025, 0.0055])
def test_base_clicks_give_consistent_base_and_tip(curvature):
    image = draw_arm(pcc_points(curvature, 300, n=200))
    clicks = [(320, 440), (325, 430), (313, 431), (320, 425), (320, 450)]
    estimates = [estimate_shape(image, click) for click in clicks]
    assert all(item["found"] for item in estimates)
    spreads = []
    for key in ("base_px", "tip"):
        points = np.array([item[key] for item in estimates])
        spreads.append(np.max(np.linalg.norm(points[:, None] - points, axis=-1)))
    print(f"base and tip spreads at {curvature:g}/px: {spreads[0]:.3f}, {spreads[1]:.3f} px")
    assert max(spreads) < 1


def test_tip_filter_small_jitter_and_real_motion():
    rng = np.random.default_rng(91)
    truth = np.tile([32.0, 260.0], (240, 1))
    truth[120:160, 0] += np.linspace(0, 36, 40)
    truth[160:, 0] += 36
    samples = truth + rng.normal(0, 1.8, truth.shape)
    samples[[32, 65, 88, 172, 194]] += [14, -12]
    smoother = ShapeSmoother()
    positions = []
    for tip in samples:
        assert smoother.update({"found": True, "tip": tip,
                                "pcc": {"kappa": 0.005, "length": 300.0},
                                "poly": {"rms_px": 1.0}})
        positions.append(smoother.tip.copy())
    positions = np.asarray(positions)
    jitter = np.sqrt(np.mean(np.sum((positions[12:120] - truth[12:120]) ** 2, axis=1)))
    final_error = np.linalg.norm(positions[172] - truth[172])
    print(f"still tip RMS: {jitter:.3f} px; error 12 frames after motion: {final_error:.3f} px")
    assert jitter < 1.2
    assert final_error < 3
    assert np.max(np.linalg.norm(positions[130:160] - truth[130:160], axis=1)) < 8


def test_shape_quality_gate_is_independent_of_the_length_units():
    accepted = []
    for scale in (None, 0.5, 2, 3):
        accepted.append(ShapeSmoother().update(
            {"found": True, "tip": [12, 100], "px_per_mm": scale,
             "pcc": {"length": 300 / (scale or 1), "kappa": 0.005},
             "poly": {"rms_px": 6.0}}
        ))
    print(f"accepted equivalent fits: {sum(accepted)}/{len(accepted)}")
    assert all(accepted)


def test_tray_to_robot_interpolates_unrounded_cap_and_preserves_legacy_json(tmp_path):
    from vision.robot_coordinates import TrayToRobot

    millimetres = [[-70, 190], [170, 270], [130, 390], [-110, 310]]
    path = tmp_path / "robot.json"
    path.write_text(json.dumps({"tray_corners_robot_mm": millimetres}), encoding="utf-8")
    mapping = tray_cli.parse_args(["--robot-calibration", str(path)]).robot_mapping
    u, v = 0.42245, 0.28176
    expected = [-70 + 240 * u - 40 * v, 190 + 80 * u + 120 * v]
    result = tray_cli.FrameResult(None, None, objects=[{"color": "red", "u": u, "v": v,
                                           "center_x": 30, "center_y": 20,
                                           "box": (20, 10, 20, 20), "area": 350}])
    cap = json.loads(tray_cli.result_to_json(1, 2, result))["caps"][0]
    assert "robot_x_mm" not in cap
    cap = json.loads(tray_cli.result_to_json(1, 2, result, mapping))["caps"][0]
    np.testing.assert_allclose([cap["robot_x_mm"], cap["robot_y_mm"]], expected, atol=0.001)
    with pytest.raises(ValueError):
        TrayToRobot([[0, 0], [10, 10], [10, 0], [0, 10]])


def test_arm_cli_honors_measured_scale(tmp_path, monkeypatch, capsys):
    image = draw_arm(pcc_points(0.0025, 300, n=200))
    path = tmp_path / "arm.png"
    assert cv2.imwrite(str(path), image)
    monkeypatch.setattr(sys, "argv", ["arm", "--image", str(path), "--no-gui",
                                     "--base", "320", "440", "--px-per-mm", "1.25"])
    arm_cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["used"] and result["px_per_mm"] == 1.25
    expected = estimate_shape(image, (320, 440), px_per_mm=1.25)
    np.testing.assert_allclose(result["tip"], expected["tip"], atol=0.005)
