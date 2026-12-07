# Hybrid Autonomy: MPC-Shielded Driving with Editable Neural Policies

[![ci](https://github.com/SAKET-23/carla-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/SAKET-23/carla-sim/actions/workflows/ci.yml)
A hybrid driving stack, in which a tiny neural policy decides intent and an MPC drives safely, plus a layered autonomy stack around it (planning, tracking, mapping, localisation, control, a safety supervisor), and an experiment: **can you fix a failing network by editing a handful of its weights by hand, with no retraining?**

The stack runs in two simulators:
- **LiteSim**, a small 2-D simulator written for this project that runs on a laptop CPU. It tests logic only, not sensing or physics detail;
- **CARLA 0.9.16**, on a rented GPU, through ROS 2 Humble.

Every number in the results block below is generated from the files under `results/` by `scripts/render_readme_results.py`. A row that says "not measured yet" has no final result file yet.

## Contents

1. [What this is](#hybrid-autonomy-mpc-shielded-driving-with-editable-neural-policies)
2. [Results by capability and final benchmark](#2-results-by-capability-and-final-benchmark)
3. [Learned policy, weight edits and CARLA development runs](#3-learned-policy-weight-edits-and-carla-development-runs)
4. [Videos](#4-videos)
5. [Limitations](#5-limitations)
6. [Architecture and the idea](#6-architecture-and-the-idea)
7. [How to reproduce](#7-how-to-reproduce)
8. [Repository layout](#8-repository-layout)

## 2. Results by capability and final benchmark

Generated block: do not edit by hand, run `make readme`.

<!-- results:begin -->
### Results by capability

**Planning**

| metric | target | measured | status | evidence |
| --- | --- | --- | --- | --- |
| a12_cut_in | - | see file | reported | [a12_cut_in.json](results/litesim/x2/a12_cut_in.json) |
| a12_lane_change_gap | - | see file | reported | [a12_lane_change_gap.json](results/litesim/x2/a12_lane_change_gap.json) |
| a12_stopped_vehicle_blocked | - | see file | reported | [a12_stopped_vehicle_blocked.json](results/litesim/x2/a12_stopped_vehicle_blocked.json) |
| a12_stopped_vehicle_free | - | see file | reported | [a12_stopped_vehicle_free.json](results/litesim/x2/a12_stopped_vehicle_free.json) |
| a12_unprotected_left | - | see file | reported | [a12_unprotected_left.json](results/litesim/x2/a12_unprotected_left.json) |
| c1_02 | - | see file | reported | [c1_02.json](results/litesim/x2/c1_02.json) |
| c1_03 | - | see file | reported | [c1_03.json](results/litesim/x2/c1_03.json) |
| c1_04 | - | see file | reported | [c1_04.json](results/litesim/x2/c1_04.json) |
| d10_terminal_stop | - | see file | reported | [d10_terminal_stop.json](results/litesim/x2/d10_terminal_stop.json) |
| nominal_default | - | see file | reported | [nominal_default.json](results/litesim/x2/nominal_default.json) |
| nominal_spec | - | see file | reported | [nominal_spec.json](results/litesim/x2/nominal_spec.json) |
| p1_e1 | - | see file | reported | [p1_e1.json](results/litesim/x2/p1_e1.json) |
| p1_e3 | - | see file | reported | [p1_e3.json](results/litesim/x2/p1_e3.json) |
| p1_e4 | - | see file | reported | [p1_e4.json](results/litesim/x2/p1_e4.json) |
| p1_e5 | - | see file | reported | [p1_e5.json](results/litesim/x2/p1_e5.json) |
| p3_e4 | - | see file | reported | [p3_e4.json](results/litesim/x2/p3_e4.json) |
| p3_e5 | - | see file | reported | [p3_e5.json](results/litesim/x2/p3_e5.json) |
| p3_e6 | - | see file | reported | [p3_e6.json](results/litesim/x2/p3_e6.json) |
| p3_e8 | - | see file | reported | [p3_e8.json](results/litesim/x2/p3_e8.json) |
| swerve_legacy | - | see file | reported | [swerve_legacy.json](results/litesim/x2/swerve_legacy.json) |
| swerve_spec | - | see file | reported | [swerve_spec.json](results/litesim/x2/swerve_spec.json) |
| tracking | - | see file | reported | [tracking.json](results/litesim/x2/tracking.json) |
| unprotected_left_p2e5 | - | see file | reported | [unprotected_left_p2e5.json](results/litesim/x2/unprotected_left_p2e5.json) |

**Tracking and prediction**

| metric | target | measured | status | evidence |
| --- | --- | --- | --- | --- |
| Jacobians and CTRV limit (TRK-01) | Jacobian error < 1e-6; CTRV limit continuous | all 5 checks | PASSED | [TRK-01.md](results/x3/tracking/TRK-01.md) |
| IMM vs CV on straight-turn-brake (TRK-02) | speed RMSE IMM < CV in turn and brake, within 5 % on straight; mu switches | mu(CV,CA,CTRV) = [0.031, 0.669, 0.301] (mean mu in 1-4 s: CV dominant) | theoretical | [TRK-02.md](results/x3/tracking/TRK-02.md) |
| Pi and process-noise grid (TRK-03) | lowest speed RMSE with NIS inside 95 % bounds; hold-out within 10 % | all 3 checks | PASSED | [TRK-03.md](results/x3/tracking/TRK-03.md) |
| NIS and NEES consistency (TRK-04) | NIS and NEES inside the 95 % interval for 90 % of seeds | 0.42 (pooled mean 4.09, dof 4) (NEES [x, y, v, psi]: seeds with mean inside 95 % bounds) | theoretical | [TRK-04.md](results/x3/tracking/TRK-04.md) |
| Association and life cycle (TRK-05) | fewer ID switches than today's tracker, MOTA not lower; lost list reduces switches | all 4 checks | PASSED | [TRK-05.md](results/x3/tracking/TRK-05.md) |
| Ego-compensated radar (TRK-06) | radar lowers speed RMSE beyond 30 m; static-target speed error < 0.2 m/s | 0.180 vs 0.180 (Sigma_ego removes bias from pose error (constant yaw-rate bias, seeded, std 0.005 rad/s): static speed RMSE with vs without) | MISSED | [TRK-06.md](results/x3/tracking/TRK-06.md) |
| LiteSim traffic and pedestrian (TRK-08) | speed RMSE < 0.5 m/s within 50 m; pedestrian confirmed within 0.3 s | all 2 checks | PASSED | [TRK-08.md](results/x3/tracking/TRK-08.md) |
| Runtime (TRK-10) | tracker p99 < 3 ms for 50 tracks | all 2 checks | PASSED | [TRK-10.md](results/x3/tracking/TRK-10.md) |
| Damped physics against bare rollout and the straight line (PRD-01) | damped FDE@1 below the straight-line baseline on turn and brake, no worse on straight | 2.794 vs 2.676 ([dev] damped FDE@1 below baseline, brake (m)) | MISSED | [PRD-01.md](results/x3/prediction/PRD-01.md) |
| Lane-aligned against physics on curves (PRD-02) | FDE@3 below physics on curved lanes; below 2.5 m for vehicles in lane | all 4 checks | PASSED | [PRD-02.md](results/x3/prediction/PRD-02.md) |
| Cut-in recognition and logistic fit (PRD-03) | prob > 0.5 at least 0.5 s before crossing in >= 80 % of test seeds; wobble never above 0.3 | 0.800 (19 of 100 wobble seeds exceed 0.3) (wobble (lane keeping, amplitude <= 0.3 m), highest lane-change probability over test seeds) | MISSED | [PRD-03.md](results/x3/prediction/PRD-03.md) |
| Blend ramp and radius growth (PRD-04) | radius covers the truth >= 90 % at each horizon with the smallest radius | 0.766 ellipse a0=1.2, a1=0.05 (circle 0.773, before 0.580); in-lane PRD-02 alone 0.929 (radius coverage at 2 s, pooled over the three dev data sets (shipped values, r_max <= 4 m)) | MISSED | [PRD-04.md](results/x3/prediction/PRD-04.md) |
| Pedestrian hypotheses (PRD-05) | cross present with prob > 0.2 for >= 90 % of crossings starting within 3 s; false cross on walkers moving away < 10 % | all 5 checks | PASSED | [PRD-05.md](results/x3/prediction/PRD-05.md) |
| Collision coverage and false alarms (PRD-06) | false-negative rate below the straight-line baseline; false-alarm rate reported; no slot starvation with 8 objects | all 4 checks | PASSED | [PRD-06.md](results/x3/prediction/PRD-06.md) |
| Public real-world sample (PRD-07) | reported, no pass bar (optional) | see evidence | skipped | [PRD-07.md](results/x3/prediction/PRD-07.md) |
| Runtime (PRD-09) | prediction < 2 ms per tick for 50 objects | all 2 checks | PASSED | [PRD-09.md](results/x3/prediction/PRD-09.md) |

**Mapping**

| metric | target | measured | status | evidence |
| --- | --- | --- | --- | --- |
| Voxel grid update time (M1-E1) | p99 update < 50 ms on the Mac with 0.2 m downsampling | all 3 checks | PASSED | [M1-E1.md](results/x3/mapping/M1-E1.md) |
| Ghosts behind moving objects, polar vs exact free space (M1-E2) | ghosts < 2 % of swept cells after 1 s; polar vs exact IoU >= 0.9 | all 6 checks | PASSED | [M1-E2.md](results/x3/mapping/M1-E2.md) |
| Ground segmentation (M1-E3) | ground F1 >= 0.9 on flat and on 3-15 deg slopes (F22) | all 11 checks | PASSED | [M1-E3.md](results/x3/mapping/M1-E3.md) |
| Radar dynamic layer (M1-E5) | >= 1 scan earlier than the tracker; false dynamic cells < 1 % nominal | all 2 checks | PASSED | [M1-E5.md](results/x3/mapping/M1-E5.md) |
| Fleet alignment under pose noise (M1-E7) | IoU drop < 5 points with ICP at 0.3 m | all 5 checks | PASSED | [M1-E7.md](results/x3/mapping/M1-E7.md) |
| Occluded pedestrian, fleet car (M1-E8) | ego reacts > 5 m earlier (starting guess); AEB trigger | all 3 checks | PASSED | [M1-E8.md](results/x3/mapping/M1-E8.md) |
| Fleet benefit versus delay and loss (M1-E9) | curve reported | see evidence | reported | [M1-E9.md](results/x3/mapping/M1-E9.md) |

**Control**

| metric | target | measured | status | evidence |
| --- | --- | --- | --- | --- |
| L2 steering, max cross-track (lqr_cap) | < 1.0 m, 0 lane departures | 0.56 m, 0 departures | PASSED | [f301_l2.json](results/control/f301_l2.json) |

**Localisation (public datasets, not our rig)**

| dataset | sequence | method | ATE unaligned (m) | RPE (% per 100 m) | outcome |
| --- | --- | --- | --- | --- | --- |
| KITTI | 00 | KISS-ICP | 13.07 | 0.90 | ok |
| KITTI | 00 | KISS-SLAM | 10.84 | 0.92 | PASSED: 7 closures, 0 false; loop-closed ATE < odometry ATE |
| KITTI | 05 | KISS-ICP | 5.09 | 0.68 | ok |
| KITTI | 05 | KISS-SLAM | 3.36 | 0.84 | PASSED: 5 closures, 0 false; loop-closed ATE < odometry ATE |
| KITTI | 07 | KISS-ICP | 0.80 | 0.62 | ok |
| Spires | keble-college-03 | KISS-ICP | 47.38 | 32.4 | FAILED: odometry diverges from scan ~1000 |
| Spires | keble-college-03 | KISS-SLAM | 47.38 | 32.4 | FAILED: 0 closures, same trajectory as KISS-ICP |
| Spires | blenheim-palace-05 | KISS-ICP | 2.11 | 2.02 | ok (poor) |
| Spires | blenheim-palace-05 | KISS-SLAM | 6.27 | 3.04 | FAILED: 0 closures, so no gain; worse than KISS-ICP |

### Final benchmark

**LiteSim held-out seeds (100000-100049), run once.** Collisions are all collisions, not at-fault.

| method | family | runs | driving score | completion | collisions (all) | off-road |
| --- | --- | --- | --- | --- | --- | --- |
| base_policy | merge_deadlock | 50 | 49.8 [44.1, 56.2] | 0.505 [0.446, 0.564] | 0 | 0 [0, 0] |
| base_policy | nominal | 50 | 100 [100, 100] | 1 [1, 1] | 0 | 0 [0, 0] |
| base_policy | wet_curve | 50 | 97.1 [96.4, 97.8] | 1 [1, 1] | 0 | 0.6 [0.46, 0.74] |
| edited_wet | merge_deadlock | 50 | 49.8 [44.1, 56.2] | 0.505 [0.446, 0.564] | 0 | 0 [0, 0] |
| edited_wet | nominal | 50 | 100 [100, 100] | 1 [1, 1] | 0 | 0 [0, 0] |
| edited_wet | wet_curve | 50 | 100 [100, 100] | 1 [1, 1] | 0 | 0 [0, 0] |
| expert | merge_deadlock | 50 | 46.3 [41.8, 51.3] | 0.465 [0.418, 0.513] | 0 | 0 [0, 0] |
| expert | nominal | 50 | 100 [100, 100] | 1 [1, 1] | 0 | 0 [0, 0] |
| expert | wet_curve | 50 | 96 [95, 97] | 1 [1, 1] | 0 | 0.6 [0.46, 0.74] |
| mpc_only | merge_deadlock | 50 | 70.3 [60, 80.6] | 0.777 [0.7, 0.855] | 20 | 0.16 [0.06, 0.26] |
| mpc_only | nominal | 50 | 90.4 [83.3, 96.3] | 0.937 [0.877, 0.986] | 4 | 0.14 [0.06, 0.24] |
| mpc_only | wet_curve | 50 | 96 [95, 97] | 1 [1, 1] | 0 | 0.6 [0.46, 0.74] |
| m6a_wet | merge_deadlock | 50 | 45.5 [38.2, 53.5] | 0.545 [0.486, 0.613] | 24 | 0.02 [0, 0.06] |
| m6a_wet | nominal | 50 | 94 [87.9, 98.6] | 0.954 [0.907, 0.99] | 4 | 0 [0, 0] |
| m6a_wet | wet_curve | 50 | 98.3 [97.7, 98.8] | 1 [1, 1] | 0 | 0.44 [0.3, 0.58] |
| m6b_wet | merge_deadlock | 50 | 37.1 [36.5, 37.8] | 0.384 [0.37, 0.41] | 0 | 0.02 [0, 0.06] |
| m6b_wet | nominal | 50 | 38.7 [31, 46.8] | 0.845 [0.773, 0.91] | 7 | 0.76 [0.64, 0.88] |
| m6b_wet | wet_curve | 50 | 28.9 [27.4, 30.5] | 1 [1, 1] | 0 | 1 [1, 1] |
| m6a_merge | merge_deadlock | 50 | 40 [38.4, 42.7] | 0.403 [0.39, 0.428] | 0 | 0 [0, 0] |
| m6a_merge | nominal | 50 | 77.6 [67.8, 87] | 0.823 [0.74, 0.901] | 12 | 0 [0, 0] |
| m6a_merge | wet_curve | 50 | 96.4 [95.1, 97.6] | 1 [1, 1] | 0 | 0.54 [0.4, 0.68] |
| m6b_merge | merge_deadlock | 50 | 28.5 [26.4, 30.6] | 0.743 [0.664, 0.82] | 20 | 1 [1, 1] |
| m6b_merge | nominal | 50 | 8.69 [7.44, 10.1] | 0.93 [0.882, 0.971] | 3 | 1 [1, 1] |
| m6b_merge | wet_curve | 50 | 14.7 [14.6, 14.9] | 1 [1, 1] | 0 | 1 [1, 1] |

**CARLA held-out seeds (reduced matrix).**

| run | status | evidence |
| --- | --- | --- |
| CARLA reduced matrix | not measured yet | - |

### Development-seed baseline (LiteSim, seeds 50000-50049, not held-out)

| family | shipped policy pass | shipped at-fault | neutral pass | neutral at-fault |
| --- | --- | --- | --- | --- |
| lead_hard_brake | 50/50 | 0/50 | 3/50 | 47/50 |
| unprotected_left | 33/50 | 0/50 | 39/50 | 11/50 |
| occluded_pedestrian | 35/50 | 2/50 | 24/50 | 1/50 |
| nominal (E-9 route) | 50/50 | 0/50 | 40/50 | 2/50 |
| friction_drop | 38/50 | 0/50 | 46/50 | 0/50 |
| cross_red (regression check, no pass rule) | - | 0/50 | - | - |
<!-- results:end -->

## 3. Learned policy, weight edits and CARLA development runs

The base policy is trained by behaviour cloning plus DAgger from the MPC expert. Development-seed numbers (50 seeds per scenario). Full numbers: [`results/litesim/phase3/report.md`](results/litesim/phase3/report.md) for the base policy, and [`results/litesim/phase4/README.md`](results/litesim/phase4/README.md) for the edits. The held-out (seeds 100000-100049) numbers are in the generated block above and are never merged with these.

### Base policy (development seeds)

| Scenario | Driving score | Failure rate | Collisions |
|---|---|---|---|
| Nominal | 100.0 | 0.00 | 0 |
| Wet curve (μ ≈ 0.35) | 100.0 | 1.00 (grip limit exceeded) | 0 |
| Merge deadlock | 49.8 | 0.84 (blocked) | 0 |

The wet curve keeps a driving score of 100 because the MPC shield prevents a crash. The run still counts as a failure, because the car exceeds the grip limit.

### 3.1 Weight-space edits

| Scenario | Editor | Result |
|---|---|---|
| Wet curve | Scripted | **Accepted.** 5 weights set to non-zero values (93 entries changed in all, 1.6 % of the network). OOD success 0.875, retention 1.000, no new collisions |
| Wet curve, 100 held-out seeds | Scripted | **Holds.** 90/100 passed (base policy, expert and MPC alone: 0/100); nominal 98/100, unchanged. [Details](results/litesim/heldout/README.md) |
| Wet curve | Random sparse (control, 10 draws) | 0 of 10 accepted |
| Wet curve | Claude (Sonnet) | Not accepted in 3 runs. It edited the speed output and never used the brake output |
| Merge deadlock | Scripted and Claude | Not accepted. Best OOD success 0.55 |

**What the accepted edit does.** It recruits one hidden unit that fires when road roughness is high and speed is above about 6.5 m/s, and wires that unit to the brake output.

The held-out run used tag `bench-litesim-20261205` (ledger: `results/heldout_ledger.jsonl`), 50 episodes per cell, with nothing tuned afterwards; the edited-wet policy keeps nominal driving at 1.000 of the base policy (`results/litesim/heldout/retention.json`). The M6 PPO fine-tunes (M6a/M6b) both FAILED and are kept as negative baselines (`results/litesim/m6/d1_diagnosis.md`). Full table: [`results/litesim/heldout/report.md`](results/litesim/heldout/report.md).

### 3.2 CARLA development runs

**Setup:**
- CARLA 0.9.16 in synchronous mode (0.05 s steps) on RunPod GPUs: RTX 4000 Ada (20 GB) and RTX A5000 (24 GB), with two pods in parallel in G3;
- the vehicle model calibrated to CARLA's Tesla Model 3;
- up to five CARLA servers in parallel on one pod.

> **Who is driving.** In these CARLA runs, the intent comes from a rule-based **expert** or a **constant** action, and the MPC drives. The trained neural policy has not been run in CARLA yet (planned for G4). That is why the CARLA wet curve scores 100 while the LiteSim policy fails it.

Full report, including calibration, performance, the bugs found and the session history: **[`results/carla/README.md`](results/carla/README.md)**.

**Driving results.** Steady-state yaw-rate gain matches CARLA within 3 % from 8 to 16 m/s after calibration.

| Test | Runs | Result | Pass bar |
|---|---|---|---|
| Constant action + MPC, nominal routes | 10 | **10/10** complete, no collisions | ≥ 9/10 |
| Expert + MPC, nominal routes | 10 | **9/10** complete with zero infractions (route 8: timeout, see 5.1) | ≥ 9/10 |
| MPC tracking (routes 0–4) | 5 | cross-track **0.001–0.052 m**, heading ≤ 1.42° on 4 of 5 (1.74° on route 3), 0 fallbacks | < 0.12 m, < 1.5° |
| Wet curve, merge deadlock, Town10HD (expert) | 3 | all complete, driving score 100 | complete |

![Driving score per route](results/carla/g2/final/task8_driving_score.png)

### 3.3 Perception (G3, in progress)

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

**Detection, PointPillars** (OpenPCDet): trained to epoch 80. Test split (Town10HD, 1,000 frames), AP_R40: **Car 0.907**, **Cyclist 0.906**, Pedestrian 0.028 (too few pedestrian labels: most walkers were occluded from the LiDAR; a line-of-sight spawn fix is in). Per-class score thresholds are chosen at max F1 on a separate Town02 validation set (Car 0.53, Cyclist 0.51, Pedestrian 0.35). **Localisation, KISS-ICP:** unaligned ATE 0.34 m over the first 100 m (target < 0.15 m); RPE 0.21 %.

| PointPillars training loss | PIDNet-S training loss |
|---|---|
| ![pointpillars](results/carla/g3/training/pointpillars_loss.png) | ![pidnet](results/carla/g3/training/pidnet_loss.png) |

All G3 results, dataset samples and step logs: [`results/carla/README.md`](results/carla/README.md#g3-perception-paused-for-gpu-budget).

### 3.4 Multi-pane evidence in CARLA (L3/L4 extension)

Every CARLA run now records an evidence pack: the full sensor rig (6 surround cameras with semantic ground truth, LiDAR, 4 radars, IMU/GNSS), the stack outputs and the ground truth, rendered into synchronized multi-pane videos with the live numbers on every pane. Detection (PointPillars, epoch 80) and segmentation (PIDNet-S) run offline on the recorded data.

| Pack (CARLA 0.9.16, RTX 4000 Ada) | Driving | Detection (Car) | Segmentation / BEV |
|---|---|---|---|
| Town10HD, full route, expert + MPC + safety | route 99.7 %, driving score 99.7, 0 infractions, cross-track RMSE 0.10 m | — | — |
| Town10HD, 30 s, parked cars in ground truth | 0 infractions | **AP 0.75**, precision 0.84, recall 0.77 | 6-camera mIoU 0.31; BEV Car IoU 0.45, road 0.30 |
| Town04 highway (first 120 s) | 0 infractions, cross-track RMSE 0.07 m | 218 false detections (no other traffic) | mIoU 0.63; BEV road IoU 0.83 |
| Wet curve | route 99 %, driving score 99.0, 0 infractions | — | — |

| Drive overview (L1) | 3-D perception (L2): camera boxes, LiDAR BEV, radar Doppler, TP/FP/FN | Surround segmentation + BEV (L3) |
|---|---|---|
| [![L1](results/carla/x0/evidence/town10hd_L1.jpg)](results/carla/x0/evidence/town10hd_L1.mp4) | [![L2](results/carla/x0/evidence/town10hd_L2.jpg)](results/carla/x0/evidence/town10hd_L2.mp4) | [![L3](results/carla/x0/evidence/town10hd_L3.jpg)](results/carla/x0/evidence/town10hd_L3.mp4) |

Sensor rig checks: 7/7 probe cases pass (radar Doppler sign, LiDAR height, IMU rate, GNSS, semantic camera); the v1 rig runs at 5.3 ticks/s through the ROS 2 bridge (was 1.78). Chart: [`rig_check.png`](results/carla/x0/evidence/rig_check.png).

Fixed on the way: the red scene (default weather), segmentation run at the wrong input size, parked map cars missing from the ground truth (they counted as false positives), uncalibrated detection thresholds, the ego body counted in segmentation and BEV, and object BEV from flat-ground projection (now from 3-D boxes).

Open: ground-truth cars hidden inside buildings still count as misses (visibility filter in progress); segmentation reads Town10HD road as sidewalk or obstacle (domain gap, needs retraining on surround-camera data); MPC solves at 36 ms p50 in the Python stack on the pod (4.5 ms on a Mac; the timing study is queued).

## 4. Videos

Per-phase result READMEs hold the full set: [`results/carla/README.md`](results/carla/README.md), [`results/litesim/phase4/README.md`](results/litesim/phase4/README.md).

### 4.1 LiteSim

LiteSim runs on a laptop CPU. Each scenario is evaluated on 50 development seeds. Full numbers: [`results/litesim/phase3/report.md`](results/litesim/phase3/report.md) for the base policy, and [`results/litesim/phase4/README.md`](results/litesim/phase4/README.md) for the edits.

| Nominal driving (green: MPC predicted horizon) | Wet curve: before / after a 5-weight edit |
|---|---|
| ![nominal](media/mpc_nominal.gif) | ![wet curve](media/wet_curve_before_after.gif) |
| The base policy and the MPC complete the route. | **Before:** enters the low-grip curve too fast; peak lateral-acceleration/grip ratio 1.50 (the car turns red). **After:** brakes on the rough-road cue; ratio 0.70. |

**Merge deadlock.** The base policy waits at the junction for a gap that never comes, and the run is flagged as blocked. Playback is time-lapsed after 25 s.

![merge](media/merge_deadlock.gif)

### 4.2 CARLA

These are rendered CARLA episodes with the calibrated Model 3, the expert setting intent and the MPC driving. Each shows a chase camera with an inset bird's-eye view. The HUD shows speed, steering, throttle and brake, MPC solve time and route progress. These earlier runs used a default weather with the sun on the horizon, which tints the scene red (fixed: the default is now ClearNoon). Click a preview for the MP4.

| Nominal route (Town01) | Wet curve (friction drop, Town03) |
|---|---|
| [![Nominal route](results/carla/g3/showcase/nominal_route0.gif)](results/carla/g3/showcase/nominal_route0.mp4) | [![Wet curve](results/carla/g3/showcase/wet_curve.gif)](results/carla/g3/showcase/wet_curve.mp4) |
| **Merge deadlock** (Town03) | **Town10HD** (unseen town) |
| [![Merge deadlock](results/carla/g3/showcase/merge_deadlock.gif)](results/carla/g3/showcase/merge_deadlock.mp4) | [![Town10HD](results/carla/g3/showcase/town10hd_route0.gif)](results/carla/g3/showcase/town10hd_route0.mp4) |
| **Nominal route 2** (Town01) | **All runs and metrics** |
| [![Nominal route 2](results/carla/g3/showcase/nominal_route2.gif)](results/carla/g3/showcase/nominal_route2.mp4) | Each run's metrics, config and full trace: [`results/carla/g3/showcase/runs/`](results/carla/g3/showcase/runs/). Summary: [`showcase_runs.csv`](results/carla/g3/showcase/showcase_runs.csv) |

### 4.3 Top-down replays

These are top-down replays of the CARLA episodes, drawn from the recorded traces at 4× real time:
- blue: the ego car;
- orange: the nearest other vehicle;
- grey: the driven path.

All six replays are in [`results/carla/g2/final/replays/`](results/carla/g2/final/replays/).

| Expert, route 0 (clean run) | Expert, route 8 (open issue: swerve, then timeout) |
|---|---|
| ![Expert route 0](results/carla/g2/final/replays/expert_route0.gif) | ![Expert route 8](results/carla/g2/final/replays/expert_route8.gif) |

## 5. Limitations

What the numbers above do not show:

- **LiteSim is logic only.** It has no sensor model and simplified physics; a LiteSim result says the decision logic works, not that the vehicle would. Its in-sample (development) results are never read as the CARLA results.
- **Thermal is a proxy**, not a measured camera or hardware temperature.
- **Radar is CARLA's 4-value radar** (range, azimuth, elevation, range rate), not a full point-cloud radar.
- **The held-out set is small.** One town family, and the CARLA matrix is reduced (20 seeds per cell where it is run).
- **Nothing is certified.** The R157-style lane-keeping handover pattern is borrowed; no safety standard is claimed.
- **CARLA 0.9.16 is the pinned line,** now obsolete; results do not carry to newer CARLA versions without a re-run.
- **The trained neural policy has not been run in CARLA yet** in the development runs above (the expert or a constant action sets intent). That is why the CARLA wet curve scores 100 while the LiteSim policy fails it.
- **Target misses are listed by the generated block above** (rows marked MISSED), not described here.

### 5.1 Open issues from the CARLA development runs

1. **The MPC can swerve instead of braking.** On expert route 8, a crossing car passed about 4 m ahead. The obstacle constraint went into slack, and the MPC steered out of the lane by 2.7 m instead of braking. This happened in 1 of 20 runs. It must be fixed before G4.
2. **MPC solve time** is 15.1 ms at the median on the pod CPU, against a 10 ms target.
3. **The ROS bridge is slow with the full sensor rig.** It runs at about 2 ticks/s through ROS, against 7.95 ticks/s for the same rig without ROS. The bridge's handling of camera messages is the bottleneck, not the GPU. A fix is committed and still to measure.
4. **Segmentation domain gap** on the unseen Town10HD: mIoU 53 % against 91 % on val.
5. **KISS-ICP anchor offset:** 0.34 m unaligned error against the 0.15 m target.
6. **Pedestrians are rare in the LiDAR dataset:** 12 boxes in train, against 9,533 cars. Car AP is the pass bar; pedestrian AP will not be meaningful.

## 6. Architecture and the idea

- **The stack.** A small neural policy (24 → 64 → 64 → 3) reads a 24-number summary of the scene and sets high-level intent: a speed scale, a lane offset and a brake request. A linear time-varying MPC turns that intent into steering and acceleration. It also acts as a safety shield, enforcing friction and obstacle constraints, whatever the policy asks for.
- **The experiment.** The policy fails in situations it never saw in training, such as a wet curve or a dense merge. Instead of retraining, we read the network and change a few weights directly (a *zero-gradient edit*). An edit is accepted only if it fixes the new situation (OOD success ≥ 0.80) without breaking normal driving (retention ≥ 0.95). The edits come from a scripted editor, a random control, or an LLM.

### 6.1 Architecture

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

### 6.2 Project status

| Phase | What | Results in the repository |
|---|---|---|
| 0-7, G1-G2 | Scaffold, vehicle model and MPC, LiteSim, policy and PPO, weight edits, ROS 2, CARLA backend, pod bring-up and calibration | Yes: [`results/litesim/`](results/litesim/), [`results/carla/`](results/carla/) |
| G3 | Perception: datasets, segmenter, 3-D detector, LiDAR odometry | Partial (paused for GPU budget): [`results/carla/README.md`](results/carla/README.md#g3-perception-paused-for-gpu-budget) |
| X0 | Foundations | Yes: [`results/x0/`](results/x0/) |
| X1 | Close the loop, LiteSim held-out run | Yes: [`results/litesim/heldout/`](results/litesim/heldout/) |
| X2 | Planning | No results yet |
| X3 | Tracking, prediction and mapping | Yes: [`results/x3/`](results/x3/) |
| X4 | SLAM and offline maps | Yes: [`results/slam/`](results/slam/) |
| X5 | Multimodal sensing | Yes: [`results/x5/`](results/x5/) |
| X6 | Control | Yes: [`results/control/`](results/control/) |
| X7 | Scenarios and the supervisor | Yes: [`results/x7/`](results/x7/) |
| X8 | Benchmark and packaging | In progress: the CARLA held-out run is "not measured yet" |

## 7. How to reproduce

### 7.1 Quick start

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

### 7.2 Make targets

| Target | What it does |
|---|---|
| `make test` | Fast CPU test suite |
| `make lint` | `ruff check` and `ruff format --check` |
| `make ros-test` | ROS 2 node tests in a Humble container |
| `make litesim-bench` | The LiteSim final benchmark |
| `make report` | Rebuild the final report tables from episode files |
| `make readme` | Regenerate the results block in this README |
| `make repro-check` | Check pins, repository hygiene and table regeneration |
| `make carla-bench`, `make showcase` | CARLA runs; need a CARLA server on the pod (`CARLA_ROOT`) |

## 8. Repository layout

| Path | Contents |
|---|---|
| [`src/hybrid_av/`](src/hybrid_av/) | The library (see [Architecture](#61-architecture)) |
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
