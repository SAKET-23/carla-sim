# Hybrid Autonomy: MPC-Shielded Driving with Editable Neural Policies

[![ci](https://github.com/SAKET-23/carla-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/SAKET-23/carla-sim/actions/workflows/ci.yml)
[![ros](https://github.com/SAKET-23/carla-sim/actions/workflows/ros.yml/badge.svg)](https://github.com/SAKET-23/carla-sim/actions/workflows/ros.yml)

A hybrid driving stack, in which a tiny neural policy decides intent and an MPC drives safely, together with an experiment: **can you fix a failing network by editing a handful of its weights by hand, with no retraining?**

The stack runs in two simulators:
- **LiteSim**, a small 2-D simulator written for this project that runs on a laptop CPU;
- **CARLA 0.9.16**, on a rented GPU, through ROS 2 Humble.

## Contents

1. [Results at a glance](#1-results-at-a-glance)
2. [The idea](#2-the-idea)
3. [Architecture](#3-architecture)
4. [Results in LiteSim](#4-results-in-litesim)
5. [Results in CARLA](#5-results-in-carla)
6. [Project status](#6-project-status)
7. [Quick start](#7-quick-start)
8. [Repository layout](#8-repository-layout)

## 1. Results at a glance

| Question | Simulator | Result |
|---|---|---|
| Does the base policy drive normal routes? | LiteSim, 50 seeds | **Yes.** Driving score 100, no collisions |
| Does it fail on situations it never saw? | LiteSim, 50 seeds | **Yes.** It fails every wet-curve run (too fast for the grip) and 84 % of merge runs (waits forever) |
| Can a hand-chosen weight edit fix the wet curve? | LiteSim | **Yes.** 5 weights set, OOD success 0.875, nominal behaviour fully retained (1.000). Random edits of the same size: 0 of 10 accepted |
| Can an edit fix the merge deadlock? | LiteSim | **Not yet.** Best OOD success 0.55 against the 0.80 bar |
| Can an LLM (Claude) find such edits on its own? | LiteSim | **Not yet.** No accepted edit in 3 wet-curve runs and 1 merge run |
| Does the MPC drive real CARLA routes? | CARLA, 10 routes | **Yes.** 10/10 routes complete with a constant-action policy, and 9/10 with zero infractions under the rule-based expert |
| How well does the MPC track the route in CARLA? | CARLA, 5 routes | Cross-track error **0.001–0.052 m**, no solver fallbacks |
| Does the vehicle model match CARLA's physics? | CARLA | Steady-state yaw-rate gain within **3 %** from 8 to 16 m/s, after calibration |
| Can the camera segmenter read CARLA scenes? | CARLA, PIDNet-S | **Yes on familiar maps** (val mIoU **91.3 %**, road 99.6 %). **Not yet on the unseen Town10HD map** (mIoU 53.4 %, road 90.1 %): a domain gap. *G3* |
| Can LiDAR alone localise the car? | CARLA, KISS-ICP | Drift is small (RPE **0.21 %**, aligned error 0.03 m). The unaligned error is **0.34 m** against a 0.15 m target, a rigid anchor offset still to fix. *G3* |
| Can a 3-D detector find cars in CARLA LiDAR? | CARLA, PointPillars | Trained 67 of 80 epochs on 6,400 frames (loss 1.65 → 0.16), then paused to save budget. The checkpoint is saved; Car AP on Town10HD is still to evaluate. *G3* |

## 2. The idea

- **The stack.** A small neural policy (24 → 64 → 64 → 3) reads a 24-number summary of the scene and sets high-level intent: a speed scale, a lane offset and a brake request. A linear time-varying MPC turns that intent into steering and acceleration. It also acts as a safety shield, enforcing friction and obstacle constraints, whatever the policy asks for.
- **The experiment.** The policy fails in situations it never saw in training, such as a wet curve or a dense merge. Instead of retraining, we read the network and change a few weights directly (a *zero-gradient edit*). An edit is accepted only if it fixes the new situation (OOD success ≥ 0.80) without breaking normal driving (retention ≥ 0.95). The edits come from a scripted editor, a random control, or an LLM.

## 3. Architecture

```mermaid
flowchart LR
  S[Sim<br/>LiteSim or CARLA] -->|ego state, actors| F[24-D feature<br/>extractor]
  S -->|LiDAR, radar| P[Perception +<br/>EKF tracker]
  P --> F
  F -->|"z in [-1, 1]^24"| N[CompactPolicy<br/>5,955 params]
  N -->|α_v, offset, brake| R[Reference<br/>generator]
  R --> M[LTV-MPC<br/>OSQP, 266 vars]
  M -->|steer, accel| S
  W[Weight-space editor<br/>scripted / LLM] -. edits .-> N
```

| Package (`src/hybrid_av/`) | What it does |
|---|---|
| `vehicle/` | Dynamic and kinematic bicycle model, blended below 5 m/s; RK4 integration; analytic Jacobians; CARLA steering curve and throttle/brake tables |
| `mpc/` | LTV-MPC: exact ZOH discretisation, slack-softened friction and obstacle constraints, warm-started OSQP |
| `planning/`, `features/` | Routes, reference speed and curvature, the 24-D normalised state, friction estimator |
| `sim/litesim/` | CPU simulator with traffic, lights, friction zones and a rule checker |
| `sim/carla_backend/` | CARLA 0.9.16 backend: sensors, scenarios, routes, traffic lights |
| `policy/`, `rl/` | `CompactPolicy`, single-file PPO, behaviour cloning and DAgger from the MPC expert |
| `weightspace/` | Bundle export, analysis tools, edit-plan schema and validator, the edit loop with acceptance gates; scripted, random and Claude editors |
| `tracking/`, `perception/` | Constant-velocity EKF with radar range-rate fusion; segmentation and 3-D detection backends |
| `eval/` | Metrics, driving score, episode runner and plots |

Outside `src/`: [`ros2_ws/`](ros2_ws/) holds the ROS 2 messages and nodes and a custom CARLA bridge; [`infra/runpod/`](infra/runpod/) holds the GPU pod image (CUDA, ROS 2, Vulkan, CARLA). All the math is in **[EQUATIONS.md](EQUATIONS.md)**.

## 4. Results in LiteSim

LiteSim runs on a laptop CPU. Each scenario is evaluated on 50 development seeds. Full numbers: [`results/litesim/phase3/report.md`](results/litesim/phase3/report.md) for the base policy, and [`results/litesim/phase4/README.md`](results/litesim/phase4/README.md) for the edits.

| Nominal driving (green: MPC predicted horizon) | Wet curve: before / after a 5-weight edit |
|---|---|
| ![nominal](media/mpc_nominal.gif) | ![wet curve](media/wet_curve_before_after.gif) |
| The base policy and the MPC complete the route. | **Before:** enters the low-grip curve too fast; peak lateral-acceleration/grip ratio 1.50 (the car turns red). **After:** brakes on the rough-road cue; ratio 0.70. |

**Merge deadlock.** The base policy waits at the junction for a gap that never comes, and the run is flagged as blocked. Playback is time-lapsed after 25 s.

![merge](media/merge_deadlock.gif)

### 4.1 Base policy

Trained by behaviour cloning plus DAgger from the MPC expert.

| Scenario | Driving score | Failure rate | Collisions |
|---|---|---|---|
| Nominal | 100.0 | 0.00 | 0 |
| Wet curve (μ ≈ 0.35) | 100.0 | 1.00 (grip limit exceeded) | 0 |
| Merge deadlock | 49.8 | 0.84 (blocked) | 0 |

The wet curve keeps a driving score of 100 because the MPC shield prevents a crash. The run still counts as a failure, because the car exceeds the grip limit.

### 4.3 Held-out benchmark (seeds 100000-100049, run once)

Run once on tag `bench-litesim-20261205` (ledger: `results/heldout_ledger.jsonl`); 50 episodes per cell, bootstrap 95 % CIs, numbers as measured, nothing tuned afterwards. The in-sample (development seeds) numbers are in 4.1 and in `results/litesim/m6/README.md`; the two are never merged into one column. M6a/M6b are the PPO fine-tune baselines; both families of M6 fine-tunes FAILED (`results/litesim/m6/d1_diagnosis.md`) and are listed as negative baselines. Collisions are all collisions, not at-fault. Full table: `results/litesim/heldout/report.md`; `retention.json`: edited_wet / base_policy nominal driving score = 1.000.

| method | family | driving score | completion | collisions (total) | off-road frac |
|---|---|---|---|---|---|
| base_policy | merge_deadlock | 49.8 [44.1, 56.2] | 0.505 [0.446, 0.564] | 0 | 0.000 [0.000, 0.000] |
| base_policy | nominal | 100.0 [100.0, 100.0] | 1.000 [1.000, 1.000] | 0 | 0.000 [0.000, 0.000] |
| base_policy | wet_curve | 97.1 [96.4, 97.8] | 1.000 [1.000, 1.000] | 0 | 0.600 [0.460, 0.740] |
| edited_wet | merge_deadlock | 49.8 [44.1, 56.2] | 0.505 [0.446, 0.564] | 0 | 0.000 [0.000, 0.000] |
| edited_wet | nominal | 100.0 [100.0, 100.0] | 1.000 [1.000, 1.000] | 0 | 0.000 [0.000, 0.000] |
| edited_wet | wet_curve | 100.0 [100.0, 100.0] | 1.000 [1.000, 1.000] | 0 | 0.000 [0.000, 0.000] |
| expert | merge_deadlock | 46.3 [41.8, 51.3] | 0.465 [0.418, 0.513] | 0 | 0.000 [0.000, 0.000] |
| expert | nominal | 100.0 [100.0, 100.0] | 1.000 [1.000, 1.000] | 0 | 0.000 [0.000, 0.000] |
| expert | wet_curve | 96.0 [95.0, 97.0] | 1.000 [1.000, 1.000] | 0 | 0.600 [0.460, 0.740] |
| mpc_only | merge_deadlock | 70.3 [60.0, 80.6] | 0.777 [0.700, 0.855] | 20 | 0.160 [0.060, 0.260] |
| mpc_only | nominal | 90.4 [83.3, 96.3] | 0.937 [0.877, 0.986] | 4 | 0.140 [0.060, 0.240] |
| mpc_only | wet_curve | 96.0 [95.0, 97.0] | 1.000 [1.000, 1.000] | 0 | 0.600 [0.460, 0.740] |
| m6a_wet (M6, FAILED) | merge_deadlock | 45.5 [38.2, 53.5] | 0.545 [0.486, 0.613] | 24 | 0.020 [0.000, 0.060] |
| m6a_wet (M6, FAILED) | nominal | 94.0 [87.9, 98.6] | 0.954 [0.907, 0.990] | 4 | 0.000 [0.000, 0.000] |
| m6a_wet (M6, FAILED) | wet_curve | 98.3 [97.7, 98.8] | 1.000 [1.000, 1.000] | 0 | 0.440 [0.300, 0.580] |
| m6b_wet (M6, FAILED) | merge_deadlock | 37.1 [36.5, 37.8] | 0.384 [0.370, 0.410] | 0 | 0.020 [0.000, 0.060] |
| m6b_wet (M6, FAILED) | nominal | 38.7 [31.0, 46.8] | 0.845 [0.773, 0.910] | 7 | 0.760 [0.640, 0.880] |
| m6b_wet (M6, FAILED) | wet_curve | 28.9 [27.4, 30.5] | 1.000 [1.000, 1.000] | 0 | 1.000 [1.000, 1.000] |
| m6a_merge (M6, FAILED) | merge_deadlock | 40.0 [38.4, 42.7] | 0.403 [0.390, 0.428] | 0 | 0.000 [0.000, 0.000] |
| m6a_merge (M6, FAILED) | nominal | 77.6 [67.8, 87.0] | 0.823 [0.740, 0.901] | 12 | 0.000 [0.000, 0.000] |
| m6a_merge (M6, FAILED) | wet_curve | 96.4 [95.1, 97.6] | 1.000 [1.000, 1.000] | 0 | 0.540 [0.400, 0.680] |
| m6b_merge (M6, FAILED) | merge_deadlock | 28.5 [26.4, 30.6] | 0.743 [0.664, 0.820] | 20 | 1.000 [1.000, 1.000] |
| m6b_merge (M6, FAILED) | nominal | 8.7 [7.4, 10.1] | 0.930 [0.882, 0.971] | 3 | 1.000 [1.000, 1.000] |
| m6b_merge (M6, FAILED) | wet_curve | 14.7 [14.6, 14.9] | 1.000 [1.000, 1.000] | 0 | 1.000 [1.000, 1.000] |

### 4.2 Weight-space edits

| Scenario | Editor | Result |
|---|---|---|
| Wet curve | Scripted | **Accepted.** 5 weights set to non-zero values (93 entries changed in all, 1.6 % of the network). OOD success 0.875, retention 1.000, no new collisions |
| Wet curve | Random sparse (control, 10 draws) | 0 of 10 accepted |
| Wet curve | Claude (Sonnet) | Not accepted in 3 runs. It edited the speed output and never used the brake output |
| Merge deadlock | Scripted and Claude | Not accepted. Best OOD success 0.55 |

**What the accepted edit does.** It recruits one hidden unit that fires when road roughness is high and speed is above about 6.5 m/s, and wires that unit to the brake output.

## 5. Results in CARLA

**Setup:**
- CARLA 0.9.16 in synchronous mode (0.05 s steps) on RunPod GPUs: RTX 4000 Ada (20 GB) and RTX A5000 (24 GB), with two pods in parallel in G3;
- the vehicle model calibrated to CARLA's Tesla Model 3;
- up to five CARLA servers in parallel on one pod.

> **Who is driving.** In these CARLA runs, the intent comes from a rule-based **expert** or a **constant** action, and the MPC drives. The trained neural policy has not been run in CARLA yet (planned for G4). That is why the CARLA wet curve scores 100 while the LiteSim policy fails it.

Full report, including calibration, performance, the bugs found and the session history: **[`results/carla/README.md`](results/carla/README.md)**.

### 5.1 Driving results

| Test | Runs | Result | Pass bar |
|---|---|---|---|
| Constant action + MPC, nominal routes | 10 | **10/10** complete, no collisions | ≥ 9/10 |
| Expert + MPC, nominal routes | 10 | **9/10** complete with zero infractions (route 8: timeout, see 5.5) | ≥ 9/10 |
| MPC tracking (routes 0–4) | 5 | cross-track **0.001–0.052 m**, heading ≤ 1.42° on 4 of 5 (1.74° on route 3), 0 fallbacks | < 0.12 m, < 1.5° |
| Wet curve, merge deadlock, Town10HD (expert) | 3 | all complete, driving score 100 | complete |

![Driving score per route](results/carla/g2/final/task8_driving_score.png)

### 5.2 CARLA videos

These are rendered CARLA episodes with the calibrated Model 3, the expert setting intent and the MPC driving. Each shows a chase camera with an inset bird's-eye view. The HUD shows speed, steering, throttle and brake, MPC solve time and route progress. CARLA renders at Low quality, which tints some building materials red. Click a preview for the MP4.

| Nominal route (Town01) | Wet curve (friction drop, Town03) |
|---|---|
| [![Nominal route](results/carla/g3/showcase/nominal_route0.gif)](results/carla/g3/showcase/nominal_route0.mp4) | [![Wet curve](results/carla/g3/showcase/wet_curve.gif)](results/carla/g3/showcase/wet_curve.mp4) |
| **Merge deadlock** (Town03) | **Town10HD** (unseen town) |
| [![Merge deadlock](results/carla/g3/showcase/merge_deadlock.gif)](results/carla/g3/showcase/merge_deadlock.mp4) | [![Town10HD](results/carla/g3/showcase/town10hd_route0.gif)](results/carla/g3/showcase/town10hd_route0.mp4) |
| **Nominal route 2** (Town01) | **All runs and metrics** |
| [![Nominal route 2](results/carla/g3/showcase/nominal_route2.gif)](results/carla/g3/showcase/nominal_route2.mp4) | Each run's metrics, config and full trace: [`results/carla/g3/showcase/runs/`](results/carla/g3/showcase/runs/). Summary: [`showcase_runs.csv`](results/carla/g3/showcase/showcase_runs.csv) |

### 5.3 Top-down replays

These are top-down replays of the CARLA episodes, drawn from the recorded traces at 4× real time:
- blue: the ego car;
- orange: the nearest other vehicle;
- grey: the driven path.

All six replays are in [`results/carla/g2/final/replays/`](results/carla/g2/final/replays/).

| Expert, route 0 (clean run) | Expert, route 8 (open issue: swerve, then timeout) |
|---|---|
| ![Expert route 0](results/carla/g2/final/replays/expert_route0.gif) | ![Expert route 8](results/carla/g2/final/replays/expert_route8.gif) |

### 5.4 Perception (G3, in progress)

Datasets were generated in CARLA with one server per map, across two pods. Town10HD is held out for testing.

| Dataset | Train (Town01, 03, 04, 05) | Val (Town02) | Test (Town10HD) |
|---|---|---|---|
| Detection: LiDAR with 3-D boxes | 6,400 frames | 800 | 1,000 |
| Segmentation: camera with CARLA labels | 6,000 frames | 800 | 1,000 |

**Segmentation, PIDNet-S** (trained from scratch, 120 epochs, final model):

| Split | Road IoU (bar ≥ 95 %) | Vehicle IoU | mIoU (goal ≥ 70 %) |
|---|---|---|---|
| Val, Town02 | **99.6 %** ✅ | 97.9 % | **91.3 %** ✅ |
| Test, Town10HD (unseen) | 90.1 % ❌ | 33.2 % | 53.4 % ❌ |

On familiar-looking maps it is accurate. On Town10HD it fails under elevated rail structures the training maps never show: there it labels the road as an obstacle. More varied training maps and colour augmentation are the planned fix.

| Typical Town10HD test frame: camera, prediction, ground truth | Worst frame, under the elevated rail |
|---|---|
| ![median](results/carla/g3/segmentation/test_median.jpg) | ![worst](results/carla/g3/segmentation/test_worst.jpg) |

Video of 500 test frames: [`town10hd_test_segmentation.mp4`](results/carla/g3/segmentation/town10hd_test_segmentation.mp4).

**Detection, PointPillars** (OpenPCDet): trained 67 of 80 epochs (loss 1.65 → 0.16), then paused when the GPU budget ran low. The epoch-67 checkpoint is saved and training can resume from it; Car AP on Town10HD is still to evaluate. **Localisation, KISS-ICP:** unaligned ATE 0.34 m over the first 100 m (target < 0.15 m); RPE 0.21 %.

| PointPillars training loss | PIDNet-S training loss |
|---|---|
| ![pointpillars](results/carla/g3/training/pointpillars_loss.png) | ![pidnet](results/carla/g3/training/pidnet_loss.png) |

All G3 results, dataset samples and step logs: [`results/carla/README.md`](results/carla/README.md#g3-perception-paused-for-gpu-budget).

### 5.5 Open issues

1. **The MPC can swerve instead of braking.** On expert route 8, a crossing car passed about 4 m ahead. The obstacle constraint went into slack, and the MPC steered out of the lane by 2.7 m instead of braking. This happened in 1 of 20 runs. It must be fixed before G4.
2. **MPC solve time** is 15.1 ms at the median on the pod CPU, against a 10 ms target.
3. **The ROS bridge is slow with the full sensor rig.** It runs at about 2 ticks/s through ROS, against 7.95 ticks/s for the same rig without ROS. The bridge's handling of camera messages is the bottleneck, not the GPU. A fix is committed and still to measure.
4. **Segmentation domain gap** on the unseen Town10HD: mIoU 53 % against 91 % on val.
5. **KISS-ICP anchor offset:** 0.34 m unaligned error against the 0.15 m target.
6. **Pedestrians are rare in the LiDAR dataset:** 12 boxes in train, against 9,533 cars. Car AP is the pass bar; pedestrian AP will not be meaningful.

## 6. Project status

| Phase | What | Status |
|---|---|---|
| 0–7 | Scaffold, vehicle model and MPC, LiteSim, policy and PPO, weight-space pipeline, tracking and perception code, ROS 2 packages, CARLA backend and pod image | Done, tested on CPU |
| G1 | GPU pod bring-up: headless CARLA with Vulkan, ROS 2, smoke tests | **Done** ([summary](results/carla/g1/g1_summary.md)) |
| G2 | CARLA integration check and vehicle calibration | **Done**, open issues logged ([report](results/carla/README.md)) |
| G3 | Perception: CARLA datasets, segmenter and 3-D detector training, TensorRT, LiDAR odometry accuracy | **Paused (GPU budget).** Datasets, segmenter and showcase videos done; detector at epoch 67 of 80 (checkpoint saved). Left: detector evaluation, TensorRT, tracking, latency, perception closed loop ([results](results/carla/README.md#g3-perception-paused-for-gpu-budget)) |
| G4 | Policy training in CARLA, nominal benchmark | Planned |
| G5 | Out-of-distribution scenarios, weight edits and ablations in CARLA | Planned |

## 7. Quick start

Requires Python 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
CI=1 uv run pytest -q -m "not slow and not gpu"   # fast suite, CPU only
```

Drive a scenario and evaluate the trained policy in LiteSim:

```bash
uv run python scripts/run_scenario.py --help
uv run python scripts/eval_policy.py --bench configs/eval/phase3_litesim.yaml \
    --policy results/litesim/phase3/actor_final.pt
```

Run the weight-space edit loop (export a failure bundle, then edit):

```bash
uv run python scripts/export_bundle.py --policy results/litesim/phase3/actor_final.pt \
    --scenario wet_curve --out runs/bundles
uv run python scripts/run_edit_loop.py --bundle runs/bundles/bundle_wet_curve_9c138d3a \
    --editor scripted --out runs/edits/wet_curve_scripted
```

Train the base policy from scratch (about an hour on a laptop):

```bash
uv run python scripts/train_ppo.py --config configs/ppo/litesim_dagger_base.yaml \
    --envs 8 --bc-steps 300000 --dagger-rounds 8 --dagger-steps 100000 --total-steps 0 --launch-weight 1
```

Test the ROS 2 nodes in a Humble container:

```bash
bash infra/dev/run_ros_tests.sh
```

Run a CARLA episode (on a machine with a CARLA 0.9.16 server, for example the pod image in `infra/runpod/`):

```bash
uv run python scripts/run_scenario.py --backend carla --mode A --family nominal --seed 0 --source expert \
    --vehicle configs/vehicle/carla_model3.yaml \
    --longitudinal-map configs/vehicle/carla_model3_longitudinal.yaml \
    --reference-config configs/reference/carla_reference.yaml --out runs/carla
```

## 8. Repository layout

| Path | Contents |
|---|---|
| [`src/hybrid_av/`](src/hybrid_av/) | The library (see [Architecture](#3-architecture)) |
| [`scripts/`](scripts/) | Entry points: run a scenario, train, evaluate, edit, identify the vehicle, pick routes |
| [`configs/`](configs/) | Scenarios, CARLA routes, vehicle calibration, MPC, PPO, weight-space and evaluation configs |
| [`ros2_ws/`](ros2_ws/) | ROS 2 Humble messages, nodes, launch files and the CARLA bridge |
| [`infra/`](infra/) | RunPod image, CARLA launcher, smoke tests, ROS dev container |
| [`tests/`](tests/) | Unit, integration and CARLA tests |
| [`results/`](results/) | [`litesim/`](results/litesim/) (phases 3–4) and [`carla/`](results/carla/) (G1–G2) |
| [`media/`](media/) | The LiteSim GIFs above |
| [`EQUATIONS.md`](EQUATIONS.md) | Vehicle model, MPC, EKF and PPO equations |

## License

No license file yet; all rights reserved by the author.
