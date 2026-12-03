"""Compare the tension model with closed form, grid refinement and synthetic vision."""
import cv2
import numpy as np

from vision.arm_vision import estimate_shape
from vision.shape_models import cosserat_planar_static, pcc_points


def test_simulation_model_matches_analytic_and_refined_backbones():
    length, stiffness, offset, weight = (300.0, 20000.0, 10.0, 0.001)
    tensions = [0.0, 1.2, 2.0, 4.3, 6.0, 8.4, 10.5, 12.0]
    reference = {
        t: cosserat_planar_static(length, stiffness, t * offset, weight, n=1600)[-1]
        for t in tensions
    }
    arc_errors = [np.linalg.norm(pcc_points(t * offset / stiffness, length)[-1] - reference[t])
                  for t in tensions]
    print(f"gravity ignored, refined-reference worst tip error: {max(arc_errors):.4f} mm")

    from simulation.model import shape_from_tension
    from simulation.sensor_data import true_shape

    gravity_errors = []
    for tension in tensions:
        kappa = tension * offset / stiffness
        angle = kappa * length
        arc_tip = [(np.cos(angle) - 1) / kappa, np.sin(angle) / kappa] if kappa else [0, length]
        arc = shape_from_tension(tension)
        np.testing.assert_allclose(arc["tip"], arc_tip, atol=1e-9)
        assert abs(arc["kappa"] - kappa) < 1e-9

        model = shape_from_tension(tension, weight)
        gravity_errors.append(np.linalg.norm(np.array(model["tip"]) - reference[tension]))
        assert abs(model["kappa"] - true_shape(tension)["kappa"]) < 0.0001
    print(f"gravity model, refined-reference worst tip error: {max(gravity_errors):.4f} mm")
    assert max(gravity_errors) < 0.5 and max(arc_errors) > 10


def test_csv_round_trip_has_120_rows_in_order(tmp_path):
    from simulation.sensor_data import FIELDS, make_sensor_rows, read_sensor_csv, write_sensor_csv

    path = tmp_path / "generated" / "tension.csv"
    rows = make_sensor_rows()
    write_sensor_csv(rows, path)
    assert read_sensor_csv(path) == rows
    assert set(rows[0]) == set(FIELDS)
    assert len(rows) == 120
    assert rows[0]["tension_n"] == 0
    assert rows[60]["tension_n"] == 12
    assert 0 < rows[-1]["tension_n"] < 0.3
    assert [row["time_s"] for row in rows] == sorted(row["time_s"] for row in rows)


def test_rendered_camera_tip_matches_tension_model():
    from simulation.arm_parameters import WEIGHT_PER_MM
    from simulation.draw_picture import draw_arm_picture
    from simulation.model import shape_from_tension
    from simulation.sensor_data import true_shape

    base = (320, 440)
    for tension in (4.0, 8.0, 12.0):
        model = shape_from_tension(tension, WEIGHT_PER_MM)
        shape = true_shape(tension)["backbone"]
        for scale in (0.8, 1.0, 1.2):
            image = draw_arm_picture(shape, px_per_mm=scale, base_px=base,
                                     width_px=round(22 * scale))
            # Give vision a second, disconnected foreground shape to reject.
            cv2.rectangle(image, (510, 100), (550, 300), (29, 29, 29), -1)
            seen = estimate_shape(image, base_xy=base, px_per_mm=scale)
            assert seen["found"]
            tip_error = np.linalg.norm(np.asarray(seen["tip"]) - model["tip"])
            kappa_error = abs(seen["pcc"]["kappa"] - model["kappa"])
            print(f"camera {tension:g} N, {scale:g} px/mm: {tip_error:.3f} mm, {kappa_error:.6f}/mm")
            assert tip_error < 15.0
            assert kappa_error < 0.0005


def test_filter_reduces_tip_error_on_multiple_noisy_runs_and_tracks_a_step():
    from simulation.arm_parameters import WEIGHT_PER_MM
    from simulation.model import shape_from_tension, TensionFilter
    from simulation.sensor_data import add_sensor_noise

    stable_tension = 8.0
    truth = np.array(shape_from_tension(stable_tension, WEIGHT_PER_MM)["tip"])
    mean_errors = []
    max_errors = []
    for seed in (*range(5), *range(20, 30)):
        readings = add_sensor_noise(np.full(120, stable_tension), seed=seed)
        assert abs(np.median(readings) - stable_tension) < 0.1
        assert (np.abs(readings - stable_tension) > 1.0).any()
        filter_ = TensionFilter()

        def tip_error(reading):
            tip = shape_from_tension(reading, WEIGHT_PER_MM)["tip"]
            return np.linalg.norm(np.array(tip) - truth)

        raw = [tip_error(reading) for reading in readings]
        filtered = [tip_error(filter_.update(reading)) for reading in readings]
        # Compare the same period after filling the filter's window.
        mean_errors.append([np.mean(raw[14:]), np.mean(filtered[14:])])
        max_errors.append([max(raw[14:]), max(filtered[14:])])
    mean_error = np.mean(mean_errors, axis=0)
    max_error = np.max(max_errors, axis=0)
    print(f"sensor tip mean: {mean_error[0]:.3f} -> {mean_error[1]:.3f} mm")
    print(f"sensor tip max: {max_error[0]:.3f} -> {max_error[1]:.3f} mm")
    assert mean_error[1] < min(2.0, mean_error[0] / 2)
    assert max_error[1] < 5.0

    filter_ = TensionFilter()
    for reading in [5.0] * 15:
        filter_.update(reading)
    after_step = [filter_.update(10.0) for _ in range(15)]
    assert after_step[6] == 5 and after_step[7] == 10
