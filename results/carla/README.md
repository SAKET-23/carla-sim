# CARLA results

Results from the phases that need a GPU.

**Setup:**
- **Simulator:** CARLA 0.9.16 in synchronous mode, with 0.05 s steps.
- **Hardware:** a RunPod Secure pod with an RTX 4000 Ada (20 GB VRAM) and 16–18 vCPU, at $0.28/h.
- **Vehicle:** CARLA's Tesla Model 3, with our vehicle model calibrated to it.

[Back to the main README](../../README.md)

## Contents

1. [Summary](#1-summary)
2. [G1: pod bring-up](#2-g1-pod-bring-up)
3. [G2: integration check and calibration](#3-g2-integration-check-and-calibration)
   - [3.1 Results by task](#31-results-by-task)
   - [3.2 Driving results](#32-driving-results)
   - [3.3 Simulation replays](#33-simulation-replays)
   - [3.4 Vehicle calibration](#34-vehicle-calibration)
   - [3.5 Performance](#35-performance)
   - [3.6 Open issues](#36-open-issues)
   - [3.7 Bugs found on real CARLA and fixed](#37-bugs-found-on-real-carla-and-fixed)
   - [3.8 Data files](#38-data-files)
4. [G3: perception (paused for GPU budget)](#g3-perception-paused-for-gpu-budget)
   - [G4 development runs: the trained policy in CARLA](#g4-development-runs-the-trained-policy-in-carla)
5. [Appendix: how G2 was run](#4-appendix-how-g2-was-run)

## 1. Summary

| Phase | Status | Pod time | Headline |
|---|---|---|---|
| G1 pod bring-up | **Done (GO)** | 2.1 h | Headless CARLA renders with Vulkan on RunPod; smoke tests pass |
| G2 integration check and calibration | **Done**, open issues logged | 13.2 h (about $3.70) | MPC drives 10/10 CARLA routes; 9/10 with zero infractions under the expert; vehicle model within 3 % of CARLA |
| G4 development runs (trained policy in CARLA), 2026-12-09 to 12-10 | In progress | not summarised here | Policy + NMPC reaches driving score 100 on Town10HD, Town01, wet curve and highway on seeds 9900-9903; merge_deadlock passes 14/19 seeds with `--junction-gap`; see [G4 development runs](#g4-development-runs-the-trained-policy-in-carla) |

> **Who is driving in G2.** Intent comes from a rule-based **expert** or a **constant** action, and the MPC drives. The trained neural policy was not run in CARLA during G2 (Task 8.3 below). It ran from 2026-12-09 on, during G4 development: see [G4 development runs](#g4-development-runs-the-trained-policy-in-carla).

## 2. G1: pod bring-up

2026-11-27, pod time 2.1 h. Verdict: **GO**. Full summary: [`g1/g1_summary.md`](g1/g1_summary.md).

| Finding | Detail |
|---|---|
| Vulkan works | Headless CARLA renders on a RunPod pod once `NVIDIA_DRIVER_CAPABILITIES=all` is set. Smoke tests 01–04 pass; [`g1/smoke04.png`](g1/smoke04.png) is a real rendered camera frame |
| Full `Town03` crashes | CARLA 0.9.16 segfaults on `load_world` every time. `Town03_Opt` has the same roads and loads fine, so it is the default everywhere |
| Python path | The ROS 2 nodes run on the system Python and need the repo and the venv on `PYTHONPATH`; the pod setup adds them |
| ROS with full sensors is slow | About 1.6–1.8 ticks/s at both Low and Epic quality (target 20); investigated in G2, see [3.5](#35-performance) |
| Pinned dependencies | [`g1/pins.txt`](g1/pins.txt) |

## 3. G2: integration check and calibration

2026-11-28/29. Every number in this section comes from the files in [`g2/final/`](g2/final/) (see [3.8](#38-data-files)), produced at commit `15e3a8c`.

### 3.1 Results by task

| Task | Result | Pass bar | Verdict |
|---|---|---|---|
| 1 Integration tests | route 4/4, infractions 8/8, determinism, client, convert, sensors, friction and parity all pass. `features` passes every truth comparison but fails its range check: `target_curvature` reaches −0.178 1/m on Town01 corners, outside ±0.1 | all pass | Pass, 1 range gap |
| 2 Lateral vehicle model | held-out yaw-rate RMSE **0.0028 rad/s**, lateral-speed RMSE **0.045 m/s**, steady-state gain error **3.0 %** | < 0.02 rad/s, < 0.1 m/s, < 10 % | Pass |
| 3 Longitudinal map | throttle table R² **0.941**, coasting damping 0.42 1/s, max deceleration 9.34 m/s² | R² ≥ 0.9 | Pass |
| 4 Wet-curve friction | tyre-friction scale **k\* = 0.1127** gives 3.34 m/s² (0.34 g for a 0.35 target), repeatable to ±0.1 %; wet 3.34 vs dry 9.04 m/s² | wet ≤ 0.6 × dry | Pass |
| 5 Sensor frames | IC-05, IC-13, IC-16 pass | pass | Pass |
| 6 MPC tracking (routes 0–4) | cross-track **0.001–0.052 m**, 0 fallbacks; heading 0.04–1.42° on 4 routes, **1.74°** on route 3; steering jerk 17–110 rad/s³ | < 0.12 m, < 1.5°; jerk < 0.5 reported only | Pass, heading misses on 1 route |
| 7 Layouts | wet curve, merge deadlock and Town10HD all complete, driving score 100 | complete | Pass |
| 8.1 Constant action + MPC, 10 routes | **10/10** complete, no collision | ≥ 9/10 | Pass |
| 8.2 Expert + MPC, 10 routes | **9/10** complete with zero infractions | ≥ 9/10 | Pass |
| 8.3 Trained policy in CARLA | not run in G2 (`run_scenario --source policy:<path>` exists since X1); run from 2026-12-09 in G4 development, results in [`dev_2026-12-10/`](dev_2026-12-10/README.md) | no bar | Not run in G2; done later (G4 dev) |
| 9 ROS graph | parity with the in-process stack passes; a ground-truth ROS episode runs at 1–2 ticks/s | parity | Pass, slow |
| 10 Latency | 10 late policy commands in 1200 ticks; a 2000-tick run did not finish in 30 min | measured | Measured |

### 3.2 Driving results

The final runs: 10 nominal routes with each driver, the 5 MPC-tracking runs and the 3 layouts. All 28 rows are in [`final_runs.csv`](g2/final/final_runs.csv).

| Driver | Routes complete | Zero infractions | Mean driving score |
|---|---|---|---|
| Constant action + MPC | 10/10 | 10/10 | 100.0 |
| Expert + MPC | 9/10 (route 8 timed out at 74 % of the route) | 9/10 | 95.3 |
| Expert, layouts (wet curve, merge, Town10HD) | 3/3 | 3/3 | 100.0 |

![Task 8 driving score per route](g2/final/task8_driving_score.png)

How the expert went from 1 to 9 clean routes as each CARLA bug was fixed (sessions 13–18; the fixes are in [3.7](#37-bugs-found-on-real-carla-and-fixed)):

![Expert routes clean per session](g2/final/task8_expert_progress.png)

### 3.3 Simulation replays

These are top-down replays drawn from each run's recorded trace at 4× real time:
- blue: the ego car (Model 3 footprint);
- orange: the nearest other vehicle;
- grey: the driven path.

The strip underneath shows speed and brake over the whole episode. Static plots of every run are in [`g2/final/episodes/`](g2/final/episodes/).

| Expert, route 0 (clean) | Expert, route 8 (open issue 1: swerve, then timeout) |
|---|---|
| ![Expert route 0](g2/final/replays/expert_route0.gif) | ![Expert route 8](g2/final/replays/expert_route8.gif) |
| **Wet curve** (friction drop) | **Merge deadlock** |
| ![Wet curve](g2/final/replays/layout_wet_curve.gif) | ![Merge deadlock](g2/final/replays/layout_merge_deadlock.gif) |
| **Town10HD** (unseen town) | **Expert, route 5** |
| ![Town10HD](g2/final/replays/layout_town10hd.gif) | ![Expert route 5](g2/final/replays/expert_route5.gif) |

### 3.4 Vehicle calibration

The calibrated files are committed and used by every CARLA run:
- [`configs/vehicle/carla_model3.yaml`](../../configs/vehicle/carla_model3.yaml): lateral model and steering curve;
- [`configs/vehicle/carla_model3_longitudinal.yaml`](../../configs/vehicle/carla_model3_longitudinal.yaml): throttle and brake tables;
- `carla_tire_friction_scale` in [`configs/scenarios/wet_curve.yaml`](../../configs/scenarios/wet_curve.yaml).

What CARLA's physics turned out to be:
- **Steering.** CARLA turns the front wheels less as speed rises (its `steering_curve`: 0.9 at 20 km/h, 0.8 at 60 km/h). Ignoring this left a 12 % gain error at 16 m/s. With the curve in the model and the actuation, the car is close to neutral steer (K = 0.00046) and matches the bicycle model within 3 % from 8 to 16 m/s.
- **Throttle.** Released throttle decelerates the car at about 0.42 × speed (regenerative braking), not by rolling resistance plus drag. The map is therefore a table of net acceleration over speed and throttle, with a coasting row.
- **Brake.** Brake below about 0.1 does almost nothing, then deceleration rises steeply. The map has a brake table, so the controller never asks for brake inside that dead zone.

| Lateral: model vs CARLA | Longitudinal: throttle and brake tables |
|---|---|
| ![Lateral model vs CARLA](g2/final/task2_lateral_gain.png) | ![Longitudinal tables](g2/final/task3_longitudinal_tables.png) |

### 3.5 Performance

**Simulation speed.** Town03_Opt, Low quality. Sources: [`g2/0b_tick_profile/`](g2/0b_tick_profile/tick_profile.csv), [`g2/session1/camera/`](g2/session1/camera/tick_profile.csv) and [`g2/session1/ic40/`](g2/session1/ic40/vram.csv).

| Configuration | Ticks/s | Note |
|---|---|---|
| No sensors, no rendering: CARLA ticking alone, through the ROS bridge | 201.7 | upper bound |
| No sensors, no rendering: our full stack in-process, MPC solved every tick (the training setup) | **37.1** | target ≥ 20: pass |
| Full sensor rig: our full stack in-process | 7.95 | |
| Full sensor rig: through the ROS bridge | 1.78 | the bottleneck |
| Through ROS: 2 cameras at 1280×720 / 960×540 / 640×360 | 2.1 / 3.2 / 4.8 | GPU load 11–20 % |

The cameras cause almost all of the slowdown, and only when their images go through the ROS bridge. The CPU and GPU are both mostly idle, so a bigger pod would not help.

**MPC solve time** on the pod CPU, with BLAS pinned to one thread: **15.1 ms at the median** in the final runs (16.0 ms p50 / 20.5 ms p99 in the session 1 benchmark), against targets of 10 ms and 20 ms. This is a real miss. These are LTV-MPC figures. Solve times of every later configuration (NMPC, cameras on or off) are in one place: the [timing table](timing.md).

### 3.6 Open issues

Status at the end of G2 (2026-11-29). Item 6 was resolved afterwards (see its row); the other items are as they stood then.

| # | Issue | Impact | When |
|---|---|---|---|
| 1 | **The MPC obstacle constraint can dodge instead of braking.** On expert route 8, a crossing car with a green light passed about 4 m ahead while the ego slowed for its red. The obstacle half-plane went into slack, and the MPC chose full throttle and full left lock, leaving the lane by 2.7 m. The half-plane's direction comes from the warm-started straight plan, which runs through the crossing car's path | 1 of 20 runs | Fix before G4 |
| 2 | MPC solve time is 15 ms at the median against 10 ms | Real-time margin | Before G4 |
| 3 | The `target_curvature` range of ±0.1 1/m is too small for Town01's tight corners (−0.178) | One feature saturates | Not changed: the trained policy depends on the feature ranges |
| 4 | Task 6 heading on route 3 is 1.74° against 1.5°; steering jerk misses its 0.5 rad/s³ target on every route | Tracking quality | Tuning |
| 5 | The ROS bridge with full sensors runs at 1–2 ticks/s | Perception runs in G3 | G3 |
| 6 | Task 8.3 needs a policy source in `run_scenario` | No trained-policy result in CARLA at the end of G2 | Resolved: the policy source exists and the policy has driven CARLA since 2026-12-09 ([G4 development runs](#g4-development-runs-the-trained-policy-in-carla)) |

### 3.7 Bugs found on real CARLA and fixed

**Setup and test bugs:**

| What happened | Fix |
|---|---|
| `find_map_features.py` called `world.get_traffic_lights()`, which 0.9.16 doesn't have, so 29 integration tests skipped and no calibration could run | Find lights with `world.get_actors().filter("traffic.traffic_light*")` (`11e1b3e`) |
| The route planner returned waypoints behind the start, so the route heading jumped by π | Drop waypoints behind the previous one (`c230807`) |
| The planner snapped the start onto a crossing road about 8 m away; the car started 90° off the route | Reject routes whose first waypoint is more than 5 m from the spawn (`c230807`) |
| Integration tests used benchmark seed 100000, and G2 may use only training seeds | Seed 0 (`26c5a1b`) |
| Integration tests: a hard-coded port 2000, a straight-line instead of along-route stop distance, a fixed-steer driver on curved routes, the wrong town for a route | Fixed in the tests |
| numpy's BLAS sized its thread pool to the host's 128 cores, not the pod's 13.6-core quota: about 250 spinning threads per process | `OMP_NUM_THREADS=1` (and OpenBLAS, MKL) in the pod environment |
| Timed-out `ros2 launch` runs left nodes running, and they joined the next ROS graph | Kill leftover nodes before and after each ROS step |

**Vehicle identification bugs:**

| What happened | Fix |
|---|---|
| The first identification wrote a rolling resistance of 92 m/s²: the reset sets the start speed in one tick, so `get_acceleration` spiked. Every later run held full throttle and crashed | Hold the start speed for 1.5 s before recording; refuse to write a calibration that fails its gates |
| Lateral steps reached 8.5 m/s² and ran off the road | Size steps by lateral acceleration (1–3 m/s²); unload building and prop layers while identifying; drop segments that collide or never settle |

**Driving bugs** (each fixed one or more expert routes; see the progress chart in [3.2](#32-driving-results)):

| What happened | Fix |
|---|---|
| The car crept over stop lines at 0.09 m/s: the throttle table held coasting deceleration constant down to standstill | Coasting goes to zero at standstill; no throttle below coasting; brake hold when stopped |
| Brake requests fell inside the brake dead zone, and the car overran stop lines | Brake table in the longitudinal map |
| Red lights lasted 26 s instead of 10 s: CARLA cycles each light in a group through green, yellow and its own red | Set every light in the group so the ego's red matches the scenario cycle |
| Stops came 2–3 m late: the drivetrain and brake respond in 0.3–0.5 s | `actuator_lag` in the stopping profile (1.0 s in the CARLA reference config) |
| Routes started 1.5–6.5 m before a red light's stop line at 5–6 m/s | The route picker rejects starts within 30 m of a light's stop line |
| A 3 m stop buffer parked the car just outside the stop-sign zone, and it never moved on | Stop buffer back to 2 m |
| The steady-state tracking metric used the LiteSim route's junctions | Use the CARLA route's own junction intervals |

### 3.8 Data files

Everything is under [`g2/final/`](g2/final/):

| Path | Contents |
|---|---|
| [`final_runs.csv`](g2/final/final_runs.csv) | One row per final run (28): completion, driving score, tracking errors, MPC stats, infractions |
| [`runs/`](g2/final/runs/) | Per run: `metrics.json`; `config.json` (every parameter, with hashes); `git.txt` (the code commit); `trace.npz`, which records every 0.05 s tick (pose, speeds, controls, MPC status and solve time, constraint slacks, nearest object, the 24-D feature vector) |
| [`replays/`](g2/final/replays/) | The animated replays in [3.3](#33-simulation-replays) |
| [`episodes/`](g2/final/episodes/) | Static plots of each episode |
| [`integration/`](g2/final/integration/) | Integration-test JUnit reports (route, features, infractions, determinism) and the step tables of the final two sessions |
| `lateral_identify.json`, `longitudinal_identify.json`, `friction_wet_curve.yaml` | Raw identification and friction-calibration outputs |

The routes are in [`configs/scenarios/carla_routes.yaml`](../../configs/scenarios/carla_routes.yaml): 10 training routes and 10 Town10HD routes of 300–800 m with no lane change.

Reproduce one run:

```bash
uv run python scripts/run_scenario.py --backend carla --mode A --family nominal --seed 8 --source expert \
    --vehicle configs/vehicle/carla_model3.yaml \
    --longitudinal-map configs/vehicle/carla_model3_longitudinal.yaml \
    --reference-config configs/reference/carla_reference.yaml --out runs/carla
```

## G3: perception (paused for GPU budget)

Datasets generated on two pods in parallel (RTX A5000 and RTX 4000 Ada), one CARLA server per map. Town10HD is held out as the test map.

| Dataset | Train (Town01, 03, 04, 05) | Val (Town02) | Test (Town10HD) |
|---|---|---|---|
| Detection (LiDAR, KITTI-style boxes) | 6,400 frames | 800 | 1,000 |
| Segmentation (camera + CARLA labels) | 6,000 frames | 800 | 1,000 |

**PIDNet-S segmentation, trained from scratch, 120 epochs (final model):**

| Split | Road IoU | Vehicle IoU | mIoU | Bars: road ≥ 95 %, mIoU goal ≥ 70 % |
|---|---|---|---|---|
| Val (Town02, seen style) | 99.6 % | 97.9 % | **91.3 %** | pass |
| **Test (Town10HD, unseen)** | 90.1 % | 33.2 % | **53.4 %** | **miss** |

The held-out town exposes a domain gap. Town10HD has elevated rail structures and a building style the training maps lack, and under the rails the model calls the road "static obstacle". Files: [`g3/segmentation/`](g3/segmentation/).

| Typical test frame (camera, prediction, ground truth) | Worst test frame (under the elevated rail) |
|---|---|
| ![median](g3/segmentation/test_median.jpg) | ![worst](g3/segmentation/test_worst.jpg) |

Video of all 500 test frames: [`town10hd_test_segmentation.mp4`](g3/segmentation/town10hd_test_segmentation.mp4).

**PointPillars detection:** trained 67 of 80 epochs (loss 1.65 → 0.16), then paused when the GPU budget ran low. The epoch-67 checkpoint is saved off the pod and training can resume from it. Car AP on Town10HD is still to evaluate. (Status when G3 paused. Training was later resumed to epoch 80: Car AP_R40 0.907 and Cyclist 0.906 on Town10HD, Pedestrian 0.028; see the [main README](../../README.md).)

| PointPillars loss | PIDNet-S loss |
|---|---|
| ![pp](g3/training/pointpillars_loss.png) | ![pid](g3/training/pidnet_loss.png) |

### G3 simulation runs

**Showcase episodes**, recorded with cameras on: the expert sets intent and the MPC drives the calibrated Model 3. Videos are in [`g3/showcase/`](g3/showcase/). Per run, [`g3/showcase/runs/`](g3/showcase/runs/) holds `metrics.json`, `config.json`, `git.txt`, `episode.png` and the full `trace.npz`; the summary table is [`showcase_runs.csv`](g3/showcase/showcase_runs.csv).

| Run | Map | Completion | Score | Cross-track (m) | Heading (°) | Infractions |
|---|---|---|---|---|---|---|
| Nominal route 0 | Town01 | 100 % | 100 | 0.002 | 0.08 | none |
| Nominal route 2 | Town01 | 100 % | 100 | 0.022 | 0.20 | none |
| Town10HD route 0 | Town10HD | 100 % | 100 | 0.021 | 1.05 | none |
| Wet curve | Town03 | 100 % | 100 | 0.042 | 1.50 | none |
| Merge deadlock | Town03 | 100 % | 100 | 0.009 | 1.47 | none |

The MPC solve time (LTV-MPC) was 25.9-33.2 ms at p50 in these runs, against 15.3-16.3 ms in the G2 final runs without cameras; the run notes attribute the rise to camera rendering competing for the same CPU (not isolated by an experiment; see the [timing table](timing.md)).

**KISS-ICP localisation** (Task 6, nominal route 0, ground-truth control):

| | ATE first 100 m, unaligned (P1, < 0.15 m) | ATE first 100 m, SE(2)-aligned | Full-route ATE | RPE |
|---|---|---|---|---|
| Before the anchoring fix | 0.620 m | 0.032 m | 0.667 m | 0.25 % |
| After the anchoring fix | **0.340 m** | 0.033 m | 0.447 m | 0.21 % |

Drift is small and the trajectory shape matches. The remaining error is a rigid offset at the anchor, still to fix. Files: [`g3/localization/`](g3/localization/).

**Datasets:**
- split and class counts: [`detection_split_stats.txt`](g3/datasets/detection_split_stats.txt) and [`segmentation_split_stats.txt`](g3/datasets/segmentation_split_stats.txt);
- bird's-eye LiDAR samples with label boxes: [`detection_bev_samples/`](g3/datasets/detection_bev_samples/);
- camera and label pairs: [`segmentation_samples/`](g3/datasets/segmentation_samples/).

Detection class counts in train are Car 9,533, Cyclist 775 and Pedestrian 12; pedestrians are rare in CARLA's LiDAR range at ≥ 10 points.

| LiDAR sample with labels (Town03) | Camera sample | Its semantic label |
|---|---|---|
| ![bev](g3/datasets/detection_bev_samples/town03_000008.png) | ![rgb](g3/datasets/segmentation_samples/rgb_000000.png) | ![lab](g3/datasets/segmentation_samples/label_000000_colour.png) |

**Pod step logs:** every step's exit code and duration, in [`g3/sessions/`](g3/sessions/).

## G4 development runs: the trained policy in CARLA

From 2026-12-09 the trained base policy (and, for one experiment, a hand-edited copy of it) drove CARLA 0.9.16 in G4 development, on development seeds 9900-9903 and later seeds for the transfer, merge and probe runs. All per-run results, the generator script and the PASSED/FAILED rule are in [`dev_2026-12-10/`](dev_2026-12-10/README.md) ([`runs.csv`](dev_2026-12-10/runs.csv), 172 runs with a result: 143 PASSED, 29 FAILED, plus 19 runs that left no result). Solve times: [timing table](timing.md).

| Run set | Result |
|---|---|
| Policy vs expert, LTV-MPC, safety off, seed 9900 (Town01-style nominal, wet curve, Town10HD) | all 6 runs PASSED, driving score 100 |
| Policy, NMPC + safety, seeds 9900-9902 | Town10HD, Town01, wet curve and highway PASSED on every seed (seed 9900: Town10HD only); merge_deadlock FAILED on 9901 and 9902 (vehicle collision) |
| merge_deadlock with `--junction-gap`, seeds 9901-9919 | 14/19 PASSED; the 5 failures are timeouts, no collision |
| Base vs edited policy (wet curve, hard wet curve, Town10HD) | both policies pass the same runs; the CARLA wet curves do not separate them |
| Scenario probes, evidence drives | passes: cut_in, friction_drop, lead_hard_brake (seed 9903), unprotected_left (route planner), lane_change_gap, gnss_denied_tunnel; failures (timeouts): cross_red, occluded_pedestrian, stopped_vehicle, sensor_failure and the other scenario-family seeds listed there |
| Overtake attempts | none passed; 3 of 5 crashed |

These are development-seed runs, not a held-out evaluation.

## 4. Appendix: how G2 was run

G2 ran in 19 sessions on the pod. Up to five CARLA servers ran in parallel, one per port, using `CARLA_PORT` / `CARLA_TM_PORT`. Each session re-ran what the previous one failed, after a fix on the Mac.

| Sessions | Pod | Pod time | What happened |
|---|---|---|---|
| 1 | `carla-g2` | 1.4 h | First contact: integration tests, camera and tick-rate profiling, MPC benchmark, map scan; 4 setup bugs fixed |
| 2–19 | `carla-g2-migration` | 11.8 h, about $3.30 | 2–12: vehicle identification rebuilt (settle hold, gates, steering curve, step sizing) and route picker. 13–17: friction calibration and the driving fixes (standstill creep, brake table, light timing, actuator lag, route starts). 18: stop buffer fix and the final nominal and MPC runs. 19: the final layout runs |

**Steady-state tracking metrics (Task 0).** `eval/metrics.py::steady_state_mask` drops four kinds of steps from the tracking metrics:
- the first 5 s;
- junction windows, from 5 m before entry to 5 m after exit;
- steps with `brake_flag ≥ 0.5`;
- MPC fallback steps.

Jerk is computed only over continuous runs of kept steps, so a masked gap doesn't create a fake spike.

**Map scan ([`g2/session1/map/`](g2/session1/map/)).**
- Curves with a radius of 28–35 m exist only in Town03_Opt: R 30.5 m over 57°, and R 32.6 m over 80°.
- Junctions with three roads and no lights exist in Town03_Opt and Town04 only.
- Town03_Opt therefore hosts the wet curve (R 32.6 m) and the merge (junction 1932). This departs from the plan's town rule and is logged.

**Session 1 raw files:** [`g2/session1/`](g2/session1/) holds the step outcomes, the JUnit report, the camera profile, the first drive and the IC-40 tick rates.
