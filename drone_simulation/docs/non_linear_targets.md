# Non-linear target trajectories

Everything you need to configure, understand, and reproduce the
manoeuvring-target scenarios. The math behind the guidance itself lives in
[`pursuit_trajectories.md`](pursuit_trajectories.md); this page is about the
**target** side.

**TL;DR** — the target no longer has to fly straight. Two config fields on
`TargetConfig` produce manoeuvring ground truths, and the whole pipeline
(radar → Kalman filter → plots → PN interceptor) handles them automatically:

| Field | Meaning | Path shape |
|---|---|---|
| `turn_rate_deg_s` | constant horizontal turn rate | closed circle of radius `speed / rate` |
| `turn_segments` | schedule of `(duration_s, turn_rate_deg_s)` pairs | A-to-B transit with arcs and S-turns, **no closed loops** |

Non-empty `turn_segments` overrides `turn_rate_deg_s`; both empty/zero give
the exact old straight line (bit-identical, so nothing else changes).

---

## Quick start

```python
import dataclasses
from config import DEFAULT_CONFIG

# 1. constant 4 deg/s turn -> circle of radius speed/4 deg/s (~420 m here)
cfg = dataclasses.replace(DEFAULT_CONFIG,
    target=dataclasses.replace(DEFAULT_CONFIG.target, turn_rate_deg_s=4.0))

# 2. A-to-B transit (10 km at 150 km/h) with an 8-leg slalom, then a
#    tail-chase interceptor from a ground site astern, firing mid-transit
cfg = dataclasses.replace(DEFAULT_CONFIG,
    time=dataclasses.replace(DEFAULT_CONFIG.time, duration_s=240.0),
    target=dataclasses.replace(DEFAULT_CONFIG.target,
        initial_position_m=(6000.0, 3000.0, 500.0),        # A
        velocity_mps=(-36.0, -21.0, 1.2),                  # 150 km/h
        turn_segments=((26.06, 0.0), (6.52, 9.21), (19.55, 0.0), (8.69, -11.51),
                       (19.55, 0.0), (5.43, 13.81), (17.38, 0.0), (6.52, -9.21),
                       (130.32, 0.0))),
    interceptor=dataclasses.replace(DEFAULT_CONFIG.interceptor,
        launch_position_m=(6655.8, 3382.4, 0.0),           # ground, astern of A
        heading_offset_deg=25.0,
        launch_delay_s=52.0))

from main import run
result = run(cfg)          # truth, radar, KF track, errors, interceptor
```

Run the standard figures for any of these with
`python drone_simulation/main.py --no-show` after pasting the config into
`main.py`, or via the galleries:

```bash
python drone_simulation/main.py --no-show --examples   # straight + 4 turn rates
python drone_simulation/main.py --no-show --sites      # chase launch-site study
```

---

## Model rules

* Every step the **horizontal velocity rotates** by `turn_rate * dt`
  (positive = left turn as seen from above, right-hand rule about Up);
  position advances with the pre-turn velocity.
* **Speed and vertical rate are exactly preserved** — the path is a chain
  of circles/lines at constant climb, never a spiral.
* Turn **radius** is `speed / turn_rate` (e.g. 29.2 m/s at 4 deg/s →
  ~420 m; 150 km/h at 2 deg/s → ~1195 m).
* A schedule executes its segments in order, then flies **straight for the
  rest of the span** — so the total span (`time.duration_s`) can be longer
  than the schedule.
* **No-loops recipe:** keep each leg's heading change well under 180 deg
  (dog-legs of 30–100 deg are realistic and safe). The formal guarantee we
  test: the projection of the path onto the A→B chord increases
  monotonically, so the route can never cross itself. Test:
  `test_turn_schedule_transits_without_loops`.

---

## Demo gallery (committed under `output/`)

| Directory | Scenario | What it shows |
|---|---|---|
| `output/manoeuvre_demo/` | 3.5 km path (default scale), dog-legs at t = 6–18 s and 26–36 s | intercept **mid-turn** (t = 28.1 s, miss 0.63 m, PN pulling 74 m/s²) |
| `output/turn_demo/` | constant 6 deg/s circle | the closed-loop hard case for the tracker |
| `output/trajectory_examples/` | straight + 2/4/6/9 deg/s | tracker RMSE vs turn severity gallery |
| `output/complex_transit_10km/` | 10 km, 8-leg slalom at 150 km/h + tail chase | compact end-to-end chase (24 s pursuit, miss 0.09 m) |
| `output/complex_transit/` | same shape scaled to 46 km | 107 s chase; radar coverage loss and KF coasting |

Top-down view of the 10 km slalom chase (target path, detections, KF
estimate, interceptor pursuit — no self-crossings):

![10 km slalom chase, top-down](../output/complex_transit_10km/trajectory_topdown.png)

Compact manoeuvring case at the default scenario scale:

![Manoeuvring target at default scale](../output/manoeuvre_demo/scene_3d.png)

---

## What manoeuvring breaks — measured (seed 42)

The point of the harder case is that the two halves of the system react
very differently:

| Scenario | KF position RMSE | KF velocity RMSE | Interceptor |
|---|---|---|---|
| straight | 7.55 m | 1.0 m/s | straight flight, hit 0.60 m |
| turn 3 deg/s | 73.5 m | 12.7 m/s | hit, peak \|a\| saturating |
| turn 6 deg/s | 123.2 m | 23.0 m/s | hit 0.60 m at full saturation |
| turn 9 deg/s | 121.8 m | 26.5 m/s | hit 0.62 m |

* **The tracker is what breaks.** The constant-velocity Kalman filter lags
  any turn by an order of magnitude, and its covariance stays overconfident
  (mean NEES 3.67 straight vs 1255 on a 6 deg/s circle — it does *not* see
  its own error coming).
* **PN guidance absorbs it.** The interceptor reads the true target state
  every guidance step and still hits sub-metre up to full command
  saturation.
* **Coverage loss compounds it.** On the long transits the target leaves
  the 10 km radar coverage; the filter then coasts in a straight line for
  minutes and drifts tens of kilometres off (see the dashed line in
  `output/complex_transit/trajectory_topdown.png`). A real system needs
  wider coverage, a second sensor, or a drop-track policy.

---

## Code map

| Piece | Where |
|---|---|
| Config fields (`turn_rate_deg_s`, `turn_segments`) | `config.py::TargetConfig` |
| Constant-turn propagation | `simulation/target_motion.py::simulate_coordinated_turn` |
| Schedule propagation | `simulation/target_motion.py::simulate_turn_schedule` |
| Dispatch (schedule → turn → CV) | `simulation/target_motion.py::simulate_target` |
| Guidance against any trajectory | `simulation/interceptor.py::simulate_intercept(..., target_trajectory=...)` — wired to the truth in `main.run` |
| Turn-geometry and schedule tests | `tests/test_motion.py` |
| Turning-target intercept tests | `tests/test_interceptor.py` |
| CV-filter-lag test | `tests/test_kalman.py::test_cv_filter_lags_on_turning_target` |
| Turn-rate gallery presets | `config.py::TARGET_TURN_EXAMPLES` (`--examples`) |

All **119 tests pass**; `python -m pytest` from `drone_simulation/`
re-verifies everything in ~3 s.

## Realistic mode: guidance from the radar + Kalman track

By default the interceptor "cheats" — guidance reads the perfect ground
truth, so its sub-metre misses are best-case. Set
`interceptor.guidance_source = "track"` (then run `main.run`) to close
the loop: guidance instead consumes the radar + Kalman-filter track,
using only **causal** information (the last scan at or before the current
moment, predicted forward with its estimated velocity). The engagement is
still scored against the truth, so the numbers are honest end-to-end
results:

| Scenario | truth-guided | track-guided | capture 25 m |
|---|---|---|---|
| straight (default scale) | 0.60 m | 8.3 m | hit |
| manoeuvring dog-legs | 0.63 m | **34.8 m** | **misses** |
| 10 km slalom chase | 0.09 m | 24.0 m | barely |

Track-guided flights run at full command saturation (noisy LOS rates);
see `output/guided_by_track_demo/` for the failed-intercept scene.
