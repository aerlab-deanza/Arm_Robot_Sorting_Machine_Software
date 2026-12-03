# Vision and tension validation

Baseline commit `ac89614`. The original suite passed 49 tests. With the same
22 new cases applied, the baseline passed 6 and failed 16. The completed
branch passed all 71 tests.

```bash
python -m pytest -q -s tests
```

## Vision changes and measurements

The vision cases are in [tests/test_vision_improvements.py](../tests/test_vision_improvements.py).

| Change and source files | How it was measured | Result |
| --- | --- | --- |
| Tray outline in [vision/tray.py](../vision/tray.py) | Draw eight 480 × 360 scenes from two tray shapes and four conditions (clean, thin cable, connector, edge blob). Order the four detected and drawn corners, then take the largest straight-line distance between matching corners across all scenes. | Worst error fell from 76.38 to 2.00 px. |
| Cap color calibration in [vision/color_calibration.py](../vision/color_calibration.py) and [vision/caps.py](../vision/caps.py), wired into [vision/tray_object_pipeline.py](../vision/tray_object_pipeline.py) | Derive hue, saturation and value ranges from labeled cap interiors. Test on a second synthetic image with shifted colors and a reflection, then on an empty tray. | Default thresholds found red and purple. Calibration also recovered blue, and the empty tray produced zero detections. |
| Per-cap logs and snapshots in [vision/tray_object_pipeline.py](../vision/tray_object_pipeline.py) | Run the CLI on 26 mock camera frames in each mode. Compare JSONL rows to the tracker output by frame and color. Check that preview saves the expected rectified image. | All 38 tracker detections logged in each mode. The pre-existing row was preserved. |
| Robot-frame positions in [vision/robot_coordinates.py](../vision/robot_coordinates.py) and [vision/tray_object_pipeline.py](../vision/tray_object_pipeline.py) | Use four supplied robot-frame corners to map normalized tray coordinates into millimetres. Check a synthetic point against coordinates calculated independently. | Both output coordinates agreed within 0.001 mm in that test. A physical survey is still required. |
| Base selection in [vision/arm_vision.py](../vision/arm_vision.py) | Use five nearby base clicks on each of three drawn arm shapes. For each shape, measure the largest pairwise distance between the reported bases and between the reported tips. | Worst base spread fell from 13.03 to 0 px and worst tip spread from 12.60 to 0 px. This measures click repeatability. The tracker snaps the click to a nearby arm endpoint. |
| Tip smoothing and fit acceptance in [vision/arm_vision.py](../vision/arm_vision.py) | Add noise and spikes to a known stationary-then-moving tip trajectory. Compute root-mean-square distance from the true tip during the stationary interval after warm-up. Run a separate fit acceptance check with the same geometry represented at four scale settings. | Still-tip RMS error fell from 2.14 to 1.19 px. Error 12 frames after motion ended fell from 5.62 to 0.72 px. Equivalent fits accepted rose from 2 of 4 to 4 of 4. The tracker applies a seven-frame median before smoothing and compares fit error and length in pixels. |

In the skewed tray with a thin cable, the drawn top-left corner was
`(110, 105)`. The baseline reported `(51.56, 55.81)`. The straight-line
distance was 76.38 px, the largest baseline error among all 32 corner
comparisons. The updated top-left corner matched the drawn corner exactly.
The updated maximum came from the two bottom corners in that same scene,
each 2 px above its drawn position. The new detector reduces the convex hull
to four corners by repeatedly removing the vertex that forms the smallest
triangle with its two neighbours.

## Tension and simulation changes

- [vision/shape_models.py](../vision/shape_models.py) computes the no-gravity arc
  analytically. [simulation/model.py](../simulation/model.py) uses tendon tension
  to estimate tip and curvature with optional gravity. The placeholder model
  constants are in [simulation/arm_parameters.py](../simulation/arm_parameters.py).
- [simulation/sensor_data.py](../simulation/sensor_data.py) generates the
  [120-row CSV](../simulation/data/tension.csv).
  [simulation/run_simulation.py](../simulation/run_simulation.py) runs the
  estimates and [simulation/draw_picture.py](../simulation/draw_picture.py)
  renders the model as a synthetic camera image.

The simulation cases are in [tests/test_tension_simulation.py](../tests/test_tension_simulation.py).
At eight tensions, the largest straight-line tip distance from a 1,600-node
gravity-aware reference fell from 34.02 mm for the no-gravity estimate to
0.009 mm for the gravity-aware estimate. This measures numerical agreement
within the same rod model.

For 15 seeded 8 N plateaus with Gaussian noise and signed spikes, the test
compared the tip from each raw or filtered reading against the same model's
tip at exactly 8 N, after filter warm-up. Mean distance fell from 5.94 to
1.21 mm and worst distance from 60.36 to 4.93 mm. The 15-sample median delays
a sustained step by 0.7 s at 10 Hz. Rendered camera tests at three tensions
and three scales gave at most 13.37 mm tip disagreement and 0.000044 inverse
mm curvature disagreement with the tension model.

## Recorded arm replay

```bash
python vision/arm_vision.py --video arm_raw.mp4 --base 344 346 --no-gui
```

Replay used [vision/arm_vision.py](../vision/arm_vision.py) on the same
[recorded clip](../arm_raw.mp4). Both versions found the arm in 1,289 of 1,290
frames. The filter accepted 1,241 frames before and 1,219 after. For the
1,167 adjacent calibrated frame pairs accepted by both, we measured the
straight-line distance between consecutive reported tips. The 95th percentile
fell from 14.53 to 10.69 mm, and the maximum fell from 173.85 to 23.33 mm.
Each run used its own automatic scale estimate. The recording contains motion
and has no measured tip position.

## Bench checks

The Python software for Tasks 1–10 is implemented. The model still uses
placeholder arm parameters. Remaining work is to sample the real caps under
lab lighting, check arm tip accuracy against a physical reference, survey and
verify the robot-frame calibration, and test the AMB82 onboard build. The
physical pick-and-place controller still needs to consume the planar targets.
