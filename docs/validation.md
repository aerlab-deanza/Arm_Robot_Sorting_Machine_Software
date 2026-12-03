# Vision and tension validation

Baseline commit `ac89614`. The original suite passed 49 tests. With the same
22 new cases applied, the baseline passed 6 and failed 16. The completed
branch passed all 71 tests.

```bash
python -m pytest -q -s tests
```

| Check | Baseline | Result |
| --- | --- | --- |
| Worst tray corner error over straight and skewed trays, with a thin cable, connector, edge blob or clean edge | 76.38 px | 2.00 px |
| Correct caps in a held-out lighting sample, including red across the hue boundary | 2 of 3 | 3 of 3, with zero false detections on the empty tray |
| Per-cap logging and snapshot | No CLI flags | 38 of 38 detections recorded in each mode, with an existing line preserved and the preview snapshot saved |
| Base and tip spread over five nearby clicks and three arm shapes | Up to 13.03 px base and 12.60 px tip | 0 px observed spread |
| Still-tip RMS error with jitter and spikes | 2.14 px | 1.19 px. Error 12 frames after motion ended fell from 5.62 to 0.72 px |
| Identical fit-quality decisions at four scale settings | 2 of 4 accepted | 4 of 4 accepted |
| Robot-frame projection | Normalized `u,v` only | Surveyed planar projection agreed within 0.001 mm in a synthetic check |

The tension simulation includes a 120-row CSV. The no-gravity estimate had
34.02 mm worst tip error against a 1,600-node numerical reference at eight
tensions. The gravity-aware estimate reduced this to 0.009 mm. This measures
numerical agreement within the same rod model.

For 15 seeded 8 N plateaus with Gaussian noise and signed spikes, the raw
and filtered tip errors were **5.94 to 1.21 mm mean** and **60.36 to 4.93 mm
worst** after warm-up. The 15-sample median delays a sustained step by
0.7 s at 10 Hz. Synthetic camera comparisons at three tensions and three
scales gave at most 13.37 mm tip disagreement and 0.000044 inverse mm curvature
disagreement with the tension model.

## Recorded arm replay

```bash
python vision/arm_vision.py --video arm_raw.mp4 --base 344 346 --no-gui
```

Both versions found the arm in 1,289 of 1,290 frames. The filter accepted
1,241 frames before and 1,219 after. Across the same 1,167 adjacent calibrated
frame pairs accepted by both, the 95th-percentile reported tip step fell from
14.53 to 10.69 mm, and the maximum fell from 173.85 to 23.33 mm. Each run used
its own automatic scale estimate. These are changes between reported positions.
The recording contains motion and has no measured tip position.

## Bench checks

The Python software for Tasks 1–10 is implemented. The model still uses
placeholder arm parameters. Remaining work is to sample the real caps under
lab lighting, check arm tip accuracy against a physical reference, survey and
verify the robot-frame calibration, and test the AMB82 onboard build. The
physical pick-and-place controller still needs to consume the planar targets.
