# Hybrid Autonomy: MPC-Shielded Driving with Editable Neural Policies

[![ci](https://github.com/SAKET-23/carla-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/SAKET-23/carla-sim/actions/workflows/ci.yml)

**What this is.** A self-driving car stack built from scratch and tested in simulation, from sensors to steering. The end goal is a car that drives a route on its own in the [CARLA](https://carla.org) simulator: it sees the road with cameras, LiDAR and radar, knows where it is, plans where to go and gets there without hitting anything. The stack is layered toward L3/L4-style autonomy, where the car drives itself and a supervisor decides when it must hand over or stop safely.

**The idea.** A small neural network (about 6,000 parameters) decides *what* to do: how fast to go, where in the lane to be, when to brake. A model predictive controller (MPC) decides *how*: it turns that intent into steering and acceleration while enforcing grip and obstacle limits, so it works as a safety shield whatever the network asks for. Around this core sit perception, tracking and prediction, mapping, localisation/SLAM, route and trajectory planning, and a safety supervisor with emergency braking.

**The experiment.** When the network fails in a situation it never saw (a wet curve, a dense merge), can it be fixed by **editing a handful of its weights directly, with no retraining?** For the wet curve, yes: a 5-weight edit fixes 90 of 100 unseen runs.

Everything runs in two simulators: **LiteSim**, a small 2-D simulator written for this project that tests decision logic on a laptop CPU, and **CARLA 0.9.16** on a rented GPU through ROS 2 Humble. Each result is labelled **PASSED** (met a bar set before the run), **FAILED** (missed it) or **THEORETICAL FAILURE** (the setup could not measure the claim). Failures are kept and listed, not hidden.

## Simulations

Each preview is an animated GIF; click it for the full-quality MP4. CARLA clips show a chase camera (left) and a top-down view (right) with the route lane, centreline and driven path. Failures are included.

| | |
|---|---|
| [![nominal_town10hd](media/sim/nominal_town10hd.gif)](media/sim/mp4/nominal_town10hd.mp4) | [![cut_in](media/sim/cut_in.gif)](media/sim/mp4/cut_in.mp4) |
| Nominal route, Town10HD (seed 9903), trained policy + NMPC + safety layer: **PASSED**, driving score 100, cross-track RMSE 0.12 m. Shown at 7x. | Cut-in scenario (seed 9903), NMPC: **PASSED**, driving score 100, min time-to-collision 9.3 s. Shown at 4x. |
| [![lead_hard_brake](media/sim/lead_hard_brake.gif)](media/sim/mp4/lead_hard_brake.mp4) | [![cross_red_failed](media/sim/cross_red_failed.gif)](media/sim/mp4/cross_red_failed.mp4) |
| Lead vehicle brakes hard (seed 9903), NMPC: **PASSED**, driving score 100, min time-to-collision 1.8 s. Shown at 4x. | Crossing at a red light (seed 9903), NMPC: **FAILED**, driving score 6.3; the car waits and the 40 s run times out (route completion 9 %). Shown at 3x. |
| [![merge_9903](media/sim/merge_9903.gif)](media/sim/mp4/merge_9903.mp4) | [![merge_collision_failed](media/sim/merge_collision_failed.gif)](media/sim/mp4/merge_collision_failed.mp4) |
| Busy-junction merge, seed 9903, run *without* the junction fix: **PASSED**, driving score 100 (this seed's traffic left a gap; the fix itself passed on seed 9901). | Same merge before the junction fix (seed 9902): **FAILED**, collision at the junction. |
| [![wet_curve](media/sim/wet_curve.gif)](media/sim/mp4/wet_curve.mp4) | [![planners](media/sim/planners.gif)](media/sim/mp4/planners.mp4) |
| Wet curve (seed 9902), NMPC: **PASSED**, driving score 100. | Planner comparison on a blocked lane (LiteSim): Hybrid A*, informed RRT*, potential fields and Frenet lattice. Potential fields **FAILED** (stuck); the other three succeed. Shown at 4x. |
| [![slam_kitti07](media/sim/slam_kitti07.gif)](media/sim/mp4/slam_kitti07.mp4) | [![slam_carla_failed](media/sim/slam_carla_failed.gif)](media/sim/mp4/slam_carla_failed.mp4) |
| KISS-SLAM on KITTI 07 (3-D map, route, error vs bar): **PASSED** on the pre-set drift bar (RPE 0.63 %/100 m against 1.0); ATE 0.81 m over 695 m, no ATE bar. Shown at 2x. | KISS-ICP on a CARLA Town10HD loop (327 m): **FAILED**, ATE 0.96 m against the 0.15 m plan bar. The on-screen PASSED badge uses a looser drift bar (RPE 0.51 %/100 m), not the ATE bar. |
| [![town10hd_9902](media/sim/town10hd_9902.gif)](media/sim/mp4/town10hd_9902.mp4) | [![slam_kitti07_compare](media/sim/slam_kitti07_compare.gif)](media/sim/mp4/slam_kitti07_compare.mp4) |
| Nominal route, Town10HD (seed 9902), trained policy + NMPC + safety layer, with the lane ribbon (blue), planned route (yellow) and driven path (magenta): **PASSED**, driving score 100. Shown at 7x. | KISS-ICP vs KISS-SLAM on KITTI 07, side by side: KISS-SLAM closes the loop at the end of the drive (ATE 0.81 m vs 0.83 m). Reported, no pass bar. |
| [![slam_carla_compare](media/sim/slam_carla_compare.gif)](media/sim/mp4/slam_carla_compare.mp4) | |
| KISS-ICP vs KISS-SLAM on the CARLA Town10HD loop (327 m): ATE 0.96 m and 1.02 m against the 0.15 m bar: **FAILED**. The route never revisits a place, so no loop closes. The on-screen badge uses a looser drift bar. | |
| [![merge_maneuver_9970](media/sim/merge_maneuver_9970.gif)](media/sim/mp4/merge_maneuver_9970.mp4) | [![lane_change_failed](media/sim/lane_change_failed.gif)](media/sim/mp4/lane_change_failed.mp4) |
| Merge into a traffic stream (seed 9970, 2026-12-11), policy + NMPC + safety layer + gap acceptance: **PASSED**, driving score 100; the car waits for the gap, then merges (5/5 seeds pass). Shown at 2x. | Highway lane change with traffic in all lanes (seed 9970, 2026-12-11): **FAILED**; the car never starts the lane change, stops and times out at 19 % of the route, no collision (0/4 seeds pass). Shown at 4x. |

## Contents

1. [Results at a glance](#1-results-at-a-glance)
2. [How it works](#2-how-it-works)
3. [Results by area](#3-results-by-area)
4. [Videos](#4-videos)
5. [What failed and limitations](#5-what-failed-and-limitations)
6. [How to reproduce](#6-how-to-reproduce)
7. [Repository layout](#7-repository-layout)

## 1. Results at a glance

Strongest verified results first. "Dev seeds" were used during development; "held-out" seeds were never used for training or tuning.

| # | Result | Where | Status | What it means |
|---|---|---|---|---|
| 1 | Held-out CARLA matrix, 150 runs (5 routes x seeds 100000-100009, run once): trained policy **40/47**, rule-based expert **38/46**, constant reference **41/46** passed; no paired difference between any two (McNemar, Holm p = 1.0) | CARLA, held-out | **PASSED** (measurement) | The policy carries over to CARLA at expert level, but on these routes it adds nothing over a constant reference: the MPC and safety layer do the driving ([report](results/carla/heldout/README.md)) |
| 2 | Driving score **100**, 0 infractions on Town10HD, Town01, wet-curve and highway routes (seeds 9900-9902), trained policy + NMPC + safety layer | CARLA | **PASSED** (one seed per route) | The full control stack drives CARLA's vehicle physics end to end |
| 3 | A 5-weight edit fixes the wet curve: **90/100** held-out runs pass (base policy, expert and MPC alone: **0/100**); nominal driving unchanged (98/100) | LiteSim, held-out | **PASSED** | A failing network was repaired by hand-editing weights, with no retraining |
| 4 | PointPillars 3-D detection on an unseen town: AP_R40 **Car 0.907, Cyclist 0.906** | CARLA data | **PASSED** (Pedestrian 0.028: **FAILED**) | The LiDAR detector finds cars and cyclists reliably |
| 5 | KISS-SLAM on KITTI 00/05: **12 loop closures, 0 false**; ATE 13.1 → 10.8 m and 5.1 → 3.4 m | public data | **PASSED** | Loop closure works and removes drift on real-world LiDAR |
| 6 | Six SLAM systems on KITTI 07 in Docker: five run in real time, aligned ATE 0.14-0.50 m | public data | **PASSED** (LIO-SAM: **FAILED**) | 2-D, LiDAR, LiDAR-inertial and stereo SLAM integrated and scored on one track |
| 7 | MPC tracks CARLA routes with cross-track error **0.001-0.052 m**; in-loop NMPC solve p99 **5.0-5.9 ms** with no cameras or rendering and **34.1-38.1 ms** with recording cameras on Town10HD (both < 40 ms; [timing table](results/carla/timing.md)); LTV-MPC linearisation moved to C: step p50 **20.4 → 3.1 ms** on a pod ([timing](results/control/qp_assembly_timing.md)) | CARLA | **PASSED** | The controller is accurate and fast enough for the 20 Hz loop |
| 8 | Camera segmentation (PIDNet-S) mIoU **91.3 %** on a validation town | CARLA data | **PASSED** (unseen Town10HD 53.4 %: **FAILED**) | Accurate on familiar scenery; a domain gap on a new town |
| 9 | Emergency braking: **0 missed, 0 false** triggers; every injected fault reaches its specified supervisor state | LiteSim | **PASSED** | The safety layer reacts correctly in every tested case |
| 10 | IMM multi-object tracker: **53 vs 727** ID switches against the first tracker; p99 **2.9 ms** for 50 tracks | synthetic + LiteSim | **PASSED** | Tracks stay consistent within the real-time budget |
| 11 | Busy-junction merge with the new gap acceptance (`--junction-gap`): **14/19** dev seeds pass in CARLA (9901-9919), 0 collisions, the other 5 stall; held-out merge: policy 7/10, expert 5/10 | CARLA | **FAILED** (pass-rate bar; LiteSim dev seeds 31/50) | The car no longer collides at the junction, but it still hesitates too long |
| 12 | LiDAR odometry on a CARLA Town10HD loop (327 m): ATE **0.96 m** against a 0.15 m bar | CARLA | **FAILED** | CARLA localisation is not accurate enough yet |
| 13 | MPC constraints are active on **14.6 %** of steps in nominal CARLA driving (LiteSim 0.7 %) and **39.6 %** when the lead car brakes hard; the acados NMPC in LiteSim **30.8 %** nominal and **89.5 %** in the cut-in, mostly its terminal speed cap before a stop line | CARLA + LiteSim | reported | The MPC shield is doing real work in CARLA, not idling ([CARLA](results/control/active_constraints_carla.md), [LiteSim](results/control/active_constraints.md), [NMPC](results/control/active_constraints_nmpc.md)) |
| 14 | Planning manoeuvres with a traffic stream (seeds 9970-9974): merge into traffic **5/5**, unprotected left turn **5/5**, highway lane change **0/4** | CARLA | merge and left turn **PASSED**; lane change **FAILED** | The gap-acceptance rule handles the junction manoeuvres with no collision; no lane-change decision is active yet, so the car never changes lane ([runs](results/carla/dev_2026-12-11/README.md)) |
| 15 | The 5-weight edit on a faster CARLA wet curve, two pre-registered confirmations of 30 fresh seeds each: stable runs edited **1/30** and **0/30**, base 12/30 and 7/30 | CARLA | **FAILED** (twice) | The LiteSim repair does not transfer to CARLA on the criterion fixed before the runs ([design and results](results/carla/transfer/a4_confirm_design.md)) |

CARLA driving runs are in [`results/carla/dev_2026-12-10/`](results/carla/dev_2026-12-10/README.md), [`results/carla/dev_2026-12-11/`](results/carla/dev_2026-12-11/README.md) and [`results/carla/heldout/`](results/carla/heldout/README.md). The SLAM runs marked "(2026-12-10)" below have no committed result files yet.

## 2. How it works

```mermaid
flowchart LR
  S[Simulator<br/>LiteSim or CARLA] -->|camera, LiDAR, radar| P[Perception<br/>detection + segmentation]
  S -->|LiDAR, IMU, GNSS| L[Localisation / SLAM]
  P --> T[Tracking + prediction]
  T --> M[Occupancy map / costmap]
  L --> G[Route + behaviour<br/>planner]
  M --> G
  G -->|route, gaps| N[Neural policy<br/>intent: speed, offset, brake]
  N --> C[MPC<br/>LTV/OSQP or NMPC/acados]
  T --> C
  C --> X[Safety supervisor<br/>AEB, fallback, handover]
  X -->|steer, accel| S
  W[Weight-space editor] -. edits .-> N
```

| Component | Method (basic idea) | Code | Reference |
|---|---|---|---|
| Simulators | CARLA 0.9.16 in synchronous mode, bridged to ROS 2 Humble; LiteSim for fast logic tests | [`sim/`](src/hybrid_av/sim/), [`ros2_ws/`](ros2_ws/) | [CARLA](https://carla.readthedocs.io/en/0.9.16/), [ROS 2](https://docs.ros.org/en/humble/) |
| Vehicle model | Dynamic bicycle model calibrated to CARLA's Tesla Model 3 (yaw-rate gain within 3 %) | [`vehicle/`](src/hybrid_av/vehicle/) | [EQUATIONS.md](EQUATIONS.md) |
| Policy | 24 → 64 → 64 → 3 network; behaviour cloning + DAgger from the MPC expert; PPO fine-tuning | [`policy/`](src/hybrid_av/policy/), [`rl/`](src/hybrid_av/rl/) | [DAgger](https://arxiv.org/abs/1011.0686), [PPO](https://arxiv.org/abs/1707.06347) |
| MPC | Linear time-varying MPC solved with OSQP; nonlinear MPC with real-time iteration in acados | [`mpc/`](src/hybrid_av/mpc/) | [OSQP](https://osqp.org), [acados](https://docs.acados.org) |
| Weight editing | Read the network, change a few weights; accept only if the new case is fixed (success ≥ 0.80) and normal driving kept (retention ≥ 0.95) | [`weightspace/`](src/hybrid_av/weightspace/) | [edit results](results/litesim/phase4/README.md) |
| Route planning | Lane graph, Dijkstra/A* global route, lane-change placement | [`planning/`](src/hybrid_av/planning/) | |
| Trajectory planning | Frenet lattice: sampled lateral and longitudinal polynomials, scored and collision-checked | [`lattice.py`](src/hybrid_av/planning/lattice.py) | [Werling et al. 2010](https://doi.org/10.1109/ROBOT.2010.5509799) |
| Planner baselines | Hybrid A*, RRT* / Informed RRT*, artificial potential fields | [`planning/baselines/`](src/hybrid_av/planning/baselines/) | [Dolgov et al. 2010](https://doi.org/10.1177/0278364909359210), [Karaman & Frazzoli 2011](https://arxiv.org/abs/1105.1186), [Gammell et al. 2014](https://arxiv.org/abs/1404.2334), [Khatib 1986](https://doi.org/10.1177/027836498600500106) |
| Perception | PointPillars LiDAR 3-D detection (OpenPCDet); PIDNet-S camera segmentation | [`perception/`](src/hybrid_av/perception/) | [PointPillars](https://arxiv.org/abs/1812.05784), [OpenPCDet](https://github.com/open-mmlab/OpenPCDet), [PIDNet](https://arxiv.org/abs/2206.02066) |
| Tracking + prediction | IMM filter (constant velocity / acceleration / turn rate) with radar fusion; physics and lane-aligned prediction | [`tracking/`](src/hybrid_av/tracking/), [`prediction/`](src/hybrid_av/prediction/) | [IMM](https://doi.org/10.1109/9.1299) |
| Mapping | Voxel occupancy grid, ground segmentation, costmap, shared fleet map, TSDF reconstruction | [`mapping/`](src/hybrid_av/mapping/) | |
| Localisation / SLAM | KISS-ICP / KISS-SLAM; slam_toolbox, FAST-LIO2, LIO-SAM and RTAB-Map in Docker; GNSS/IMU factor graph; scan-to-map matching | [`localization/`](src/hybrid_av/localization/), [`infra/slam/`](infra/slam/) | [KISS-ICP](https://github.com/PRBonn/kiss-icp), [KISS-SLAM](https://github.com/PRBonn/kiss-slam), [slam_toolbox](https://github.com/SteveMacenski/slam_toolbox), [FAST-LIO2](https://arxiv.org/abs/2107.06829), [LIO-SAM](https://arxiv.org/abs/2007.00258), [RTAB-Map](https://introlab.github.io/rtabmap/), [GTSAM](https://gtsam.org) |
| Safety | AEB, fallback chain (MPC → LQR lane keeping), watchdog, operational-domain monitor, supervisor (takeover request, minimal-risk stop) | [`safety/`](src/hybrid_av/safety/) | |

The math (vehicle model, MPC, EKF, PPO) is in [EQUATIONS.md](EQUATIONS.md).

## 3. Results by area

### 3.1 Closed-loop driving in CARLA

**What we did.** Ran the full control stack in CARLA 0.9.16 on rented GPUs. The trained policy (or a rule-based expert) sets intent, the MPC drives the calibrated Model 3, and the safety layer watches. Bar: route complete, driving score 100, no at-fault infraction, MPC solve p99 < 40 ms.

**What we achieved.** On 150 held-out runs the trained policy passes 40 of 47 scored runs, level with the rule-based expert (38/46) and with a constant reference (41/46), so in CARLA the MPC and safety layer, not the policy, carry the driving on these routes. The busy-junction merge collided until a gap-acceptance rule was added; with it, 14 of 19 dev seeds pass and none collide.

| Run | Routes | Result | Status |
|---|---|---|---|
| Policy vs expert, LTV-MPC, seed 9900 | nominal, wet curve, Town10HD | driving score 100 for both, 0 infractions | **PASSED** (MPC p99 57-81 ms, too slow for safety mode) |
| Policy, NMPC + safety, seed 9900 | Town10HD | 100, 0 fallbacks, MPC p99 38.1 ms (recording cameras on) | **PASSED** |
| Policy, NMPC + safety, seed 9901 | Town10HD, nominal, wet curve, highway | 100 each, NMPC p99 5.0-5.9 ms (no cameras or rendering) | **PASSED** |
| Policy, NMPC + safety, seed 9902 (2026-12-10) | Town10HD, Town01, wet curve, highway | 100 each | **PASSED** |
| merge_deadlock, seeds 9901 and 9902 | Town03 junction | vehicle collision (9901: driving score 43.9) | **FAILED** |
| merge_deadlock + `--junction-gap`, seeds 9901-9919 (2026-12-10) | Town03 junction | 14/19 pass, 0 collisions; 9902, 9905, 9909, 9914, 9916 stall until the time limit | **FAILED** (pass-rate bar) |
| unprotected_left + `--junction-gap`, seed 9903 (2026-12-10) | junction | driving score 100 | **PASSED** |
| Earlier: expert + LTV-MPC, 10 nominal routes | Town01 | 9/10 with 0 infractions; cross-track 0.001-0.052 m on routes 0-4 | **PASSED** (bar ≥ 9/10) |

Why the NMPC p99 differs between the seed 9900 and 9901 rows: cameras and rendering were on in one and off in the other; the cause of the extra time is not isolated (see the [timing table](results/carla/timing.md)).

Evidence: [`results/carla/README.md`](results/carla/README.md) (calibration, timing, sessions), [per-run results of the 2026-12-09 and 12-10 policy runs](results/carla/dev_2026-12-10/README.md) ([`runs.csv`](results/carla/dev_2026-12-10/runs.csv): 172 results, 143 PASSED, 29 FAILED), [timing table](results/carla/timing.md), [driving score per route](results/carla/g2/final/task8_driving_score.png).

**Planning manoeuvres (2026-12-11).** Three manoeuvres against a stream of traffic with one guaranteed 9-12 s gap, seeds 9970-9974, policy + NMPC + safety layer. Pass = route complete, no infraction.

| Manoeuvre | Passed | Min time-to-collision | Status |
|---|---|---|---|
| Merge into the stream (Town03 junction) | 5/5 | 1.2-2.7 s | **PASSED** |
| Unprotected left turn (Town05) | 5/5 | 1.8-9.5 s | **PASSED** (the stream crosses from the side, not head-on; no video, the recorded run crashed CARLA) |
| Highway lane change, traffic in all lanes at 25-29 m/s (Town04) | 0/4, one seed no result | no car in the ego path | **FAILED** |

In the lane change the car never leaves its lane: the run used the plain route follower, with no lane-change decision active, and the car stops and times out with no collision. The fix planned is a gap rule on the target lane with lane-based prediction of the nearby cars. The same session re-ran four earlier crossing failures after a "stop short or clear" rule: one now passes, one no longer collides but times out, one still collides. Details: [`results/carla/dev_2026-12-11/README.md`](results/carla/dev_2026-12-11/README.md).

**Held-out CARLA matrix (2026-12-10).** Five routes (Town01, Town10HD, highway, wet curve, Town03 junction merge) x three intent sources x seeds 100000-100009, NMPC + safety layer, frozen commit (tag `sr1-heldout-freeze`), each run once; a second try only after a CARLA server crash. Pass = route complete, driving score 100, no infraction. Numbers are k/n with a Wilson 95 % interval.

| Route | Trained policy | Rule-based expert | Constant reference |
|---|---|---|---|
| Town01 | 5/7 | 5/6 | 5/6 |
| Town10HD | 10/10 | 10/10 | 9/10 |
| Highway | 8/10 | 8/10 | 8/10 |
| Wet curve | 10/10 | 10/10 | 10/10 |
| Junction merge | 7/10 | 5/10 | 9/10 |
| **All** | **40/47** [0.72, 0.93] | **38/46** [0.69, 0.91] | **41/46** [0.77, 0.95] |

- No pair differs significantly on any route or pooled (paired McNemar, Holm-corrected p = 1.0).
- 11 Town01 runs have no result: the CARLA 0.9.16 server segfaults at the same point of those episodes on every try (seeds 100003-100005, 100008). They count as neither pass nor fail.
- Highway seeds 100000 and 100006 fail for all three sources the same way: the route CARLA builds turns into the roadside barrier a few metres after the start, and the car waits without crashing.
- Every scored run has a video (chase and top-down with the planned path); they are kept outside the repo because of their size. Full table, paired tests and the failure list: [`results/carla/heldout/README.md`](results/carla/heldout/README.md).

### 3.2 Weight-space editing (the experiment)

**What we did.** The base policy (behaviour cloning + DAgger from the MPC expert) fails a wet curve: it enters too fast and exceeds the grip limit. We exported the failure, then let a scripted editor, a random-sparse control and an LLM editor propose small weight changes, each judged by the acceptance gate above.

**What we achieved.** The scripted edit recruits one hidden unit that fires when road roughness is high and speed is above about 6.5 m/s, and wires it to the brake output: 5 weights set (93 entries, 1.6 % of the network). On 100 held-out seeds it passes 90 wet-curve runs where every other method passes none.

| Method (LiteSim, held-out seeds 100000-100099) | Nominal passed (of 100) | Wet curve passed (of 100) | Status |
|---|---|---|---|
| **Edited policy + MPC (5-weight edit)** | **98** | **90** | **PASSED** |
| Base policy + MPC | 98 | 0 | reference |
| Scripted expert + MPC | 99 | 0 | reference |
| MPC alone (constant reference) | 74 (10 collisions) | 0 | reference |
| Random sparse edits (10 draws, dev seeds) | - | 0 of 10 accepted | control |
| LLM editor (3 runs, dev seeds) | - | not accepted: edited the speed output, never the brake | **FAILED** |
| Merge deadlock, scripted and LLM editors | - | best success 0.55 (bar 0.80) | **FAILED** |
| PPO fine-tuning at the same budget (4 variants) | retention 0.37-0.95 | no wet-curve fix | **FAILED** (negative baseline) |

**In CARLA (2026-12-10).** The LiteSim wet-curve failure does not reproduce in CARLA with NMPC + safety layer: base and edited policies both pass all six wet-curve variants tried (entry 12.7-21.5 m/s, grip 0.20-0.35); the edit brakes earlier and stays closer to the lane centre (0.08-0.23 m vs 0.27 m). With the simpler LTV-MPC + safety layer most runs time out for both policies: over 20 seeds and two grip levels, base 10/40 and edited 9/40 pass, with no paired difference (McNemar p = 1.0). So the edit's benefit is shown in LiteSim only; it does not transfer to CARLA in either controller setting. The policy's lateral-offset output is near zero everywhere because the expert it imitates always outputs zero, not because of a bug ([E4 note](results/carla/transfer/e4_lateral_and_obs.md)).

**Faster CARLA wet curve, pre-registered (2026-12-11).** The route above was too slow for the base policy to fail (30 km/h limit), so the test was redone at a 50 km/h limit with the criterion fixed before running: peak sideslip in the wet zone ≤ 10°, no collision, route complete; exact McNemar on 30 fresh seeds. Confirmation 1 (seeds 9960-9989): edited 1/30, base 12/30, random edit 13/30. Its traces showed a stack bug, not a policy effect: the brake request was turned into light throttle by the longitudinal map. After a closed-loop acceleration correction, confirmation 2 (seeds 9990-10019): edited **0/30**, base 7/30, random edit 13/30. **FAILED** both times. Seen after scoring, so not a result: in confirmation 2 the edited policy slows to 7.1 m/s before the zone (others 12.4) and is the only one with no off-road run or collision, but its sideslip is 17-35° on every seed. [Design, rule and all 180 runs](results/carla/transfer/a4_confirm_design.md).

The frozen final benchmark (seeds 100000-100049, run once) agrees: edited wet-curve failure rate 0.20 against 1.00 for the base policy, nominal unchanged. Evidence: [held-out summary](results/litesim/heldout/README.md), [final benchmark](results/litesim/heldout/report.md), [edit details](results/litesim/phase4/README.md), [PPO diagnosis](results/litesim/m6/d1_diagnosis.md).

### 3.3 Safety layer and scenarios (LiteSim)

**What we did.** Built AEB, a fallback chain (MPC → LQR lane keeping), a watchdog, an operational-domain monitor and a supervisor that issues takeover requests and minimal-risk stops, then ran scenario families on 50 dev seeds each. Bar: pass rate and **0 at-fault collisions**.

| Test | Result | Status |
|---|---|---|
| AEB on the route path, 16 unavoidable cases | 0 missed, 0 false triggers | **PASSED** |
| Every specified sensor or solver fault → supervisor state | all reach their specified state; ODD detection delay ≤ 0.2 s | **PASSED** |
| Pull-over (6 speed × grip cases), stopping distance | all reach the shoulder; 0.96-0.99 × the jerk-aware ideal | **PASSED** |
| cut_in, stopped_vehicle, highway_merge, construction_bypass | 12/12 each (bypass after an obstacle-row fix) | **PASSED** |
| lead_hard_brake, nominal | 50/50 each, 0 at-fault | **PASSED** |
| friction_drop (after a wet-cue speed cap) | 48/50, 0 at-fault | **PASSED** |
| unprotected_left | 33/50, 0 at-fault | **PASSED** (0 at-fault bar) |
| merge_deadlock with junction gap acceptance (2026-12-10) | 31/50, 0 at-fault; the other runs stall | **FAILED** (pass-rate bar) |
| occluded_pedestrian | 44/50, 1 at-fault | **FAILED** (at-fault clause) |

Evidence: [`results/x7/e4_baseline.md`](results/x7/e4_baseline.md), [`results/control/README.md`](results/control/README.md).

### 3.4 Planning

**What we did.** Implemented a Frenet lattice planner and compared it with Hybrid A*, RRT*, Informed RRT* and potential fields on four scenes, 20 jittered trials each. Success means reaching the goal within 1 m without the 4.7 × 1.9 m footprint touching an obstacle; a path is feasible if its curvature stays within the bicycle limit. This is a comparison, with no pass bar.

| Planner | blocked lane | parking | slalom | U-trap | Time p50, blocked lane |
|---|---|---|---|---|---|
| **Hybrid A\*** | 20/20 | 20/20 | 20/20 | 20/20 | 59 ms |
| Frenet lattice | 20/20 | not run | 11/20 | not run | 102 ms (sum of 1 Hz re-plans) |
| RRT* | 20/20 | 14/20 | 20/20 | 20/20 | 1,115 ms |
| Informed RRT* | 20/20 | 14/20 | 20/20 | 20/20 | 1,099 ms |
| Potential field, improved | 20/20 (none feasible) | 0/20 | 0/20 | 0/20 | 3 ms |
| Potential field, classic | 0/20 | 0/20 | 20/20 (none feasible) | 0/20 (local minimum) | 2 ms |

Hybrid A* is the only planner that solves every trial of every scene with feasible curvature. Other planning results: the lattice plans 300 candidates in < 10 ms (p99 7.2 ms, **PASSED**) and matches the PythonRobotics reference exactly (**PASSED**); global routes equal the brute-force optimum on every pair and re-plan in 48 ms p99 (**PASSED**); A* was not adopted over Dijkstra because it was not 2× faster at p99. Evidence: [`results/planning/baselines/table.md`](results/planning/baselines/table.md).

### 3.5 Perception (CARLA data)

**What we did.** Generated labelled datasets in CARLA (train on Town01/03/04/05, validate on Town02, test on the unseen Town10HD): 6,400 / 800 / 1,000 LiDAR frames with 3-D boxes and 6,000 / 800 / 1,000 camera frames with semantic labels. Trained PointPillars and PIDNet-S from scratch.

| Model | Split | Result | Bar | Status |
|---|---|---|---|---|
| PointPillars | test, Town10HD | AP_R40 Car **0.907**, Cyclist **0.906** | phase bar | **PASSED** |
| PointPillars | test, Town10HD | AP_R40 Pedestrian 0.028 | phase bar | **FAILED** (too few labels) |
| PIDNet-S | val, Town02 | road IoU **99.6 %**, mIoU **91.3 %** | ≥ 95 %, ≥ 70 % | **PASSED** |
| PIDNet-S | test, Town10HD | road IoU 90.1 %, mIoU 53.4 % | ≥ 95 %, ≥ 70 % | **FAILED** (domain gap under elevated rails) |
| Sensor rig (6 cameras, LiDAR, 4 radars, IMU/GNSS) | CARLA probes | 7/7 cases; 5.3 ticks/s through ROS 2 (was 1.78) | each case | **PASSED** |

Pedestrian fix in progress (2026-12-10): the dataset was regenerated with 2.9× more pedestrian labels and the detector is retraining. Evidence: [`results/carla/README.md`](results/carla/README.md), [segmentation test video](results/carla/g3/segmentation/town10hd_test_segmentation.mp4), [detector training curve](results/carla/g3/training/pointpillars_loss.png).

| Typical Town10HD frame: camera, prediction, ground truth | Worst frame, under the elevated rail |
|---|---|
| ![median](results/carla/g3/segmentation/test_median.jpg) | ![worst](results/carla/g3/segmentation/test_worst.jpg) |

### 3.6 Localisation and SLAM

**What we did.** Benchmarked LiDAR odometry and SLAM on public data first (this tests the technique, not our rig), then on a CARLA loop. ATE is the absolute trajectory error, unaligned (in the start frame) and SE(3)-aligned.

**KITTI 07, first 280 frames (185 m), six systems in Docker on a Mac:**

| Method | Input | ATE unaligned / aligned (m) | CPU ms/scan | Status |
|---|---|---|---|---|
| KISS-ICP (reference) | LiDAR | 0.41 / 0.15 | 10-14 | reference |
| slam_toolbox | 2-D slice of the LiDAR + odometry | 0.43 / 0.14 | 80 | **PASSED** |
| RTAB-Map | LiDAR | 0.91 / 0.15 | 135 | **PASSED** |
| RTAB-Map | stereo camera | 0.94 / 0.17 | 62 | **PASSED** |
| FAST-LIO2 | LiDAR + IMU | 1.10 / 0.50 | 49 | **PASSED** (worse than KISS-ICP, cause not found) |
| LIO-SAM | LiDAR + IMU | 41.6 / 25.7 | 344 | **FAILED** (tracking stalls at about 6 s) |

**Full sequences:**

| Data | KISS-ICP ATE (m) | KISS-SLAM ATE (m) | Status |
|---|---|---|---|
| KITTI 00 | 13.07 | **10.84** (7 closures, 0 false) | **PASSED** |
| KITTI 05 | 5.09 | **3.36** (5 closures, 0 false) | **PASSED** |
| KITTI 07 | 0.80 (0.83 in a 2026-12-10 re-run) | 0.81, 1 closure (2026-12-10) | reported |
| Spires keble-college-03 (handheld) | 47.38 | 47.38, 0 closures | **FAILED** (odometry diverges) |
| Spires blenheim-palace-05 | 2.11 | 6.27, 0 closures | **FAILED** |

**CARLA Town10HD urban loop, 327 m (2026-12-10):** KISS-ICP ATE 0.96 m, drift 0.51 %/100 m, 15.7 ms/scan; KISS-SLAM 1.02 m. The bar is ATE < 0.15 m unaligned, so CARLA SLAM is **FAILED** for now.

Other localisation results (synthetic): GNSS dropout and re-entry error 0.32 m (**PASSED**); scan-to-map matching converges from a 2 m / 5° start (**PASSED**); IMU-only dead reckoning ends 5.84 m off after 1 km against 0.5 m (**FAILED**); the fixed-lag smoother diverges beyond 1.8 km (**FAILED**). Evidence: [`results/slam/public/README.md`](results/slam/public/README.md), [`results/slam/known_limits.md`](results/slam/known_limits.md).

### 3.7 Tracking, prediction and mapping (synthetic and LiteSim)

| Area | Passed | Failed or theoretical failure | Evidence |
|---|---|---|---|
| Tracking (IMM + radar) | Jacobians exact to 1e-8; IMM beats constant velocity in turns (speed RMSE 0.12 vs 0.64 m/s) and braking; NIS consistent on 94 % of seeds; ID switches 53 vs 727; radar halves far-range speed error; p99 2.9 ms for 50 tracks | "CV mode dominant on straights" and per-seed NEES: **THEORETICAL FAILURE** (the nested motion models cannot show it) | [`results/x3/tracking/`](results/x3/tracking/) |
| Prediction | lane-aligned FDE@3 1.48 m vs 5.96 m for physics; pedestrian crossing recall 0.97; collision false negatives 0.016 vs 0.198; p99 1.75 ms | braking FDE@1, cut-in false positives (19/100), 2-3 s coverage 0.77: **FAILED** (fed ground truth it passes, so tracker noise is the cause) | [`results/x3/prediction/`](results/x3/prediction/) |
| Mapping | voxel update p99 46 ms; no ghosts behind moving objects; ground F1 0.99 on 3-15° slopes; fleet map triggers AEB 13 m earlier; whole chain p99 44 ms (< 50 ms) | first runs failed on slopes, radar false-dynamic cells and fleet drift; all fixed and re-measured | [`results/x3/mapping/`](results/x3/mapping/) |
| 3-D reconstruction (TSDF) | camera-depth mesh error 6-9 mm | stereo mesh 0.88 m mean error; 1.8 fps numpy (7.5 fps Open3D) vs 5 fps: **FAILED** on the Mac | [`results/x4/`](results/x4/), [`results/slam/recon/`](results/slam/recon/) |

### 3.8 Control

| Test | Result | Bar | Status |
|---|---|---|---|
| NMPC (acados, RTI) vs IPOPT | cost gap 0.70 %, solve p99 0.87 ms | gap ≤ 5 % | **PASSED** |
| L2 fallback steering, 40 handover cases | LQR + 8 m/s cap: max cross-track 0.56 m, 0 departures (Stanley 1.90 m, pure pursuit 2.44 m) | < 1.0 m, 0 departures | **PASSED** |
| CARLA swerve bug (the MPC steered out of the lane instead of braking) | reproduced in LiteSim, fixed with yield rows and a steering lock; nominal driving unchanged | no swerve, RMSE within 10 % | **PASSED** |
| LTV-MPC heading error, LiteSim routes 0, 2, 4 | 2.3-2.8° | < 1.5° | **FAILED** (no weight setting reaches it) |
| LTV-MPC linearisation in C (ctypes, Python fallback) | step p50/p99 4.41/10.9 → 0.90/1.66 ms on the Mac; on a pod 20.4 → 3.1 ms p50 (p99 36 ms with two CARLA servers on the same CPU) | faster, same output | **PASSED** |
| How often MPC constraints bind | LiteSim nominal 0.7 %; CARLA nominal 14.6 % (steering bound on tight corners), lead_hard_brake 39.6 %, stopped_vehicle 10.2 %; where they bind hard, OSQP passes its first 25-iteration check on only 37-49 % of steps | report | reported |
| How often NMPC (acados) constraints bind, LiteSim, 7 scenarios x 20 seeds | nominal 30.8 % (12.9 % without the terminal speed cap before a stop line), cut_in 89.5 % (69.3 %), wet_curve friction 25.8 % vs LTV 19.4 %; median 9 solver iterations, fallback on 14 of 175,860 steps | report | reported |
| NMPC solve time under sensor load in CARLA (2026-12-11, one pod, CPU quota 7.65 cores) | p99 25.2 ms with no sensors, 47.4 cameras, 78.8 LiDAR + radar, 50.6 full rig; the container is CPU-throttled with LiDAR on | < 20 ms | **FAILED** on this pod (5.0-5.9 ms on earlier pods with no sensors) |
| Solver fallbacks with standstill waiting logged separately as `hold` (10 CARLA runs) | fallback 0.00-0.75 % of ticks; hold 77-85 % in the runs that wait behind a stopped car | report | reported |
| Steering-lag compensation (first-order actuator model in LiteSim) | [sweep](results/control/steer_lag_sweep.md); not yet measured on CARLA | report | reported |

Evidence: [`results/control/README.md`](results/control/README.md), [`results/litesim/x2/`](results/litesim/x2/), [QP timing](results/control/qp_assembly_timing.md), [active constraints LiteSim](results/control/active_constraints.md), [CARLA](results/control/active_constraints_carla.md) and [NMPC](results/control/active_constraints_nmpc.md).

## 4. Videos

Every run records a video, failures included. Click a preview for the MP4. More recent clips are in [Simulations](#simulations) above; this section keeps the earlier evidence packs and LiteSim videos.

**CARLA evidence pack** (Town10HD, expert + MPC + safety: route 99.7 %, 0 infractions, cross-track RMSE 0.10 m). Synchronised panes with live metrics:

| Drive overview | 3-D perception: camera boxes, LiDAR BEV, radar | Surround segmentation + BEV |
|---|---|---|
| [![L1](results/carla/x0/evidence/town10hd_L1.jpg)](results/carla/x0/evidence/town10hd_L1.mp4) | [![L2](results/carla/x0/evidence/town10hd_L2.jpg)](results/carla/x0/evidence/town10hd_L2.mp4) | [![L3](results/carla/x0/evidence/town10hd_L3.jpg)](results/carla/x0/evidence/town10hd_L3.mp4) |

**CARLA episodes** (chase camera with a bird's-eye inset; these early runs used a red-tinted default weather, since fixed):

| Nominal route (Town01) | Wet curve (Town03) |
|---|---|
| [![Nominal route](results/carla/g3/showcase/nominal_route0.gif)](results/carla/g3/showcase/nominal_route0.mp4) | [![Wet curve](results/carla/g3/showcase/wet_curve.gif)](results/carla/g3/showcase/wet_curve.mp4) |
| **Merge deadlock (Town03)** | **Town10HD (unseen town)** |
| [![Merge deadlock](results/carla/g3/showcase/merge_deadlock.gif)](results/carla/g3/showcase/merge_deadlock.mp4) | [![Town10HD](results/carla/g3/showcase/town10hd_route0.gif)](results/carla/g3/showcase/town10hd_route0.mp4) |

**LiteSim: the weight edit** (green: MPC predicted horizon):

| Nominal driving | Wet curve, before / after the 5-weight edit |
|---|---|
| ![nominal](media/mpc_nominal.gif) | ![wet curve](media/wet_curve_before_after.gif) |
| The base policy and the MPC complete the route. | Before: enters too fast, peak lateral-acceleration/grip ratio 1.50 (the car turns red). After: brakes on the rough-road cue, ratio 0.70. |

**A failure on video: merge deadlock.** The base policy waits for a gap that never comes (time-lapsed after 25 s).

![merge](media/merge_deadlock.gif)

More: [top-down CARLA replays](results/carla/g2/final/replays/) (including the [route 8 swerve](results/carla/g2/final/replays/expert_route8.gif)) and [all showcase runs with metrics](results/carla/g3/showcase/showcase_runs.csv). Tooling: `scripts/make_video.py --overlay path` draws the route lane and the driven path on CARLA videos; `scripts/render_slam_evidence.py` renders 3-D fly-throughs of SLAM point clouds.

## 5. What failed and limitations

**Open failures** (each measured against a bar set before the run):
- **Busy-junction merge**: with gap acceptance 14/19 dev seeds pass in CARLA and none collide, but the rest stall; 31/50 in LiteSim. Without it the car collided in CARLA.
- **The trained policy adds nothing over a constant reference in CARLA** (held-out 40/47 vs 41/46); the weight edit's wet-curve gain is shown in LiteSim only.
- **The weight edit failed two pre-registered CARLA confirmations** (stable runs 1/30 and 0/30 against 12/30 and 7/30 for the base policy).
- **Highway lane change**: 0/4, the car never starts the manoeuvre; the left-turn test's traffic crosses from the side, not head-on.
- **NMPC solve time with sensors on** misses the 20 ms bar on a CPU-limited pod (p99 47-79 ms); the `friction_drop` route cannot be run because CARLA's friction trigger does not act on the ego there (cause unknown).
- **CARLA localisation**: 0.96 m ATE on a 327 m loop against 0.15 m; LIO-SAM loses tracking on KITTI 07.
- **Pedestrian detection** (AP 0.028) from a label shortage; retraining on a set with 2.9× the labels.
- **Segmentation domain gap**: mIoU 53 % on the unseen town against 91 % on validation.
- **LLM weight editor and PPO fine-tuning** produced no accepted fix, and no editor fixed the merge deadlock.
- **Prediction** beyond 2 s and under tracker noise; **occluded pedestrian** keeps 1 at-fault seed; **long-range dead reckoning** drifts.

**Limitations of the evidence:**
- **The held-out CARLA matrix is 10 seeds per route**, so the intervals are wide (a 10/10 cell has a lower bound of 0.72). Other CARLA results use one to twenty dev seeds.
- **CARLA 0.9.16 server crashes** cost 11 held-out runs (deterministic segfault on some Town01 seeds), and a slow host (10-vCPU pod) made every run time out: the controller missed its 40 ms deadline (solve p50 39 ms vs about 5 ms on the other pods) and the safety layer held the car. Those runs are excluded.
- **LiteSim tests logic only**: no sensor model and simplified physics. A LiteSim pass says the decision logic works, not that the vehicle would.
- **Radar is CARLA's 4-value radar**, thermal is a proxy, and the KITTI 07 SLAM comparison used 280 frames because of download speed.
- **Nothing is certified.** The handover pattern borrows from UN R157; no safety standard is claimed. CARLA 0.9.16 is pinned, and results may not carry to newer versions.

## 6. How to reproduce

Requires Python 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
make native                                       # optional: C linearize_horizon (4-5x faster MPC step); without it the Python path runs
CI=1 uv run pytest -q -m "not slow and not gpu"   # fast suite, CPU only
```

Evaluate the trained policy in LiteSim and run the weight-edit loop:

```bash
uv run python scripts/eval_policy.py --bench configs/eval/phase3_litesim.yaml \
    --policy results/litesim/phase3/actor_final.pt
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

Planner comparison and SLAM benchmark (the SLAM run needs a ROS 2 bag and a TUM ground-truth file):

```bash
uv run python scripts/compare_planners.py --trials 20 --out results/planning/baselines
uv run python scripts/slam_benchmark.py --method kiss_icp --bag BAG --gt GT.tum --out runs/slam/kitti07
```

Run a CARLA episode with the trained policy, NMPC, the safety layer and junction gap acceptance (needs a CARLA 0.9.16 server, for example the pod image in [`infra/runpod/`](infra/runpod/)):

```bash
uv run python scripts/run_scenario.py --backend carla --mode A --family merge_deadlock --seed 9901 \
    --source policy:results/litesim/heldout/policies/base_policy.pt \
    --controller nmpc --safety --junction-gap \
    --vehicle configs/vehicle/carla_model3.yaml \
    --longitudinal-map configs/vehicle/carla_model3_longitudinal.yaml \
    --reference-config configs/reference/carla_reference.yaml --out runs/carla
```

| Make target | What it does |
|---|---|
| `make test` | Fast CPU test suite |
| `make lint` | `ruff check` and `ruff format --check` |
| `make ros-test` | ROS 2 node tests in a Humble container |
| `make litesim-bench` | The LiteSim final benchmark |
| `make report` | Rebuild the final report tables from episode files |
| `make repro-check` | Check pins and repository hygiene |
| `make carla-bench`, `make showcase` | CARLA runs; need a CARLA server (`CARLA_ROOT`) |

## 7. Repository layout

| Path | Contents |
|---|---|
| [`src/hybrid_av/`](src/hybrid_av/) | The library: `vehicle`, `mpc`, `policy`, `rl`, `weightspace`, `planning`, `perception`, `tracking`, `prediction`, `mapping`, `localization`, `safety`, `sim`, `eval` |
| [`scripts/`](scripts/) | Entry points: run a scenario, train, evaluate, edit, benchmark planners and SLAM, render videos |
| [`configs/`](configs/) | Scenarios, CARLA routes, vehicle calibration, MPC, PPO, planning and evaluation configs |
| [`ros2_ws/`](ros2_ws/) | ROS 2 Humble messages, nodes, launch files and the CARLA bridge |
| [`infra/`](infra/) | GPU pod image (CUDA, ROS 2, CARLA), SLAM Docker images, ROS dev container |
| [`tests/`](tests/) | Unit, integration and CARLA tests |
| [`results/`](results/) | Committed result files: [`carla/`](results/carla/), [`litesim/`](results/litesim/), [`planning/`](results/planning/), [`slam/`](results/slam/), [`x3/`](results/x3/) (tracking, prediction, mapping), [`control/`](results/control/), [`x7/`](results/x7/) (scenarios) |
| [`media/`](media/) | LiteSim GIFs |
| [`EQUATIONS.md`](EQUATIONS.md) | Vehicle model, MPC, EKF and PPO equations |

## License

No license file yet; all rights reserved by the author.
