# CARLA development runs, 2026-12-09 and 2026-12-10

[Back to the CARLA results](../README.md) | [main README](../../../README.md) | [timing table](../timing.md)

Per-run results of the trained base policy (and a hand-edited copy of it) driving CARLA 0.9.16 during G4 development, with a rule-based expert as reference in 4 runs. Every number on this page is generated from the `metrics.json` files in [`per_run/`](per_run/) by [`scripts/summarize_carla_runs.py`](../../../scripts/summarize_carla_runs.py) into [`runs.csv`](runs.csv): 191 run folders, 172 with a result, 19 without a `metrics.json`. Seeds 9900-9903 are development seeds: this is not a held-out evaluation.

**PASSED / FAILED rule** (the project rule, applied to every row): PASSED means the route is complete (completion at least 0.999), driving score 100 and no infraction counted (collision, red light, stop sign, off-road, timeout, blocked). Anything else with a result is FAILED. A run with no `metrics.json` has no result and is neither.

**Reproduce the CSV:** `uv run python scripts/summarize_carla_runs.py results/carla/dev_2026-12-10/per_run --out results/carla/dev_2026-12-10/runs.csv`. The `meta.json` beside each `metrics.json` holds what the metrics file does not: controller, safety layer, `--junction-gap`, pod, sensors, planner and start time. Fields written "not recorded" were not in any run file; the `junction_gap` field comes from the folder the run was saved in (`merge_gap`, `gap_regress`, `merge_deadlock_gap`).

Not committed (too large): frames, videos and `trace.npz` (about 100 KB each; the per-run p50/p99 here were checked against the trace `solve_ms` column for all 172 results). The runs of 2026-12-09 (X1, N1, N3: seeds 9900 and 9901) were not in `results/carla/` before; they are included here, with their per-run notes quoted in [`timing.md`](../timing.md).

**Totals:** 143 PASSED, 29 FAILED, 19 without a result.

## 1. Route matrix, seeds 9900-9903

Trained base policy, route-following planner. Seed 9900 is the X1 run (LTV-MPC, safety off) plus one NMPC + safety run (N1); seeds 9901-9903 use NMPC. Seed 9901 ran without rendering or sensors, seeds 9902 and 9903 with two recording cameras. Seed 9903 has no nominal (Town01) result: that run left no `metrics.json`. The 4 expert reference runs (seed 9900) all PASSED ([`runs.csv`](runs.csv), rows with source `expert`).

| Seed | Route | Controller | Status | Completion | Score | Infractions | MPC p50 / p99 (ms) |
|---|---|---|---|---|---|---|---|
| 9900 | nominal (Town01) | LTV (safety off) | **PASSED** | 1.0 | 100.0 | none | 29.8 / 72.4 |
| 9900 | Town10HD | LTV (safety off) | **PASSED** | 1.0 | 100.0 | none | 31.8 / 81.2 |
| 9900 | Town10HD | NMPC + safety | **PASSED** | 1.0 | 100.0 | none | 11.2 / 38.1 |
| 9900 | wet curve | LTV (safety off) | **PASSED** | 1.0 | 100.0 | none | 22.7 / 56.6 |
| 9901 | nominal (Town01) | NMPC + safety | **PASSED** | 1.0 | 100.0 | none | 2.5 / 5.2 |
| 9901 | Town10HD | NMPC + safety | **PASSED** | 1.0 | 100.0 | none | 2.8 / 5.0 |
| 9901 | wet curve | NMPC + safety | **PASSED** | 1.0 | 100.0 | none | 2.4 / 5.9 |
| 9901 | highway | NMPC + safety | **PASSED** | 1.0 | 100.0 | none | 2.5 / 5.1 |
| 9901 | merge_deadlock | NMPC + safety | **FAILED** | 0.746 | 43.9 | collision_vehicle=1 | 5.2 / 16.8 |
| 9902 | nominal (Town01) | NMPC + safety | **PASSED** | 1.0 | 100.0 | none | 7.0 / 28.4 |
| 9902 | Town10HD | NMPC + safety | **PASSED** | 1.0 | 100.0 | none | 12.9 / 35.1 |
| 9902 | wet curve | NMPC + safety | **PASSED** | 1.0 | 100.0 | none | 5.9 / 12.0 |
| 9902 | highway | NMPC + safety | **PASSED** | 1.0 | 100.0 | none | 6.5 / 30.6 |
| 9902 | merge_deadlock | NMPC + safety | **FAILED** | 0.741 | 43.6 | collision_vehicle=1 | 9.5 / 35.2 |
| 9903 | Town10HD | NMPC | **PASSED** | 1.0 | 100.0 | none | 6.4 / 32.4 |
| 9903 | wet curve | NMPC | **PASSED** | 1.0 | 100.0 | none | 5.4 / 10.4 |
| 9903 | highway | NMPC | **PASSED** | 1.0 | 100.0 | none | 5.4 / 13.5 |
| 9903 | merge_deadlock | NMPC | **PASSED** | 1.0 | 100.0 | none | 8.7 / 33.8 |

Passed per seed: 9900: 4/4, 9901: 4/5, 9902: 4/5, 9903: 4/4. Every non-junction route passed on every seed; merge_deadlock without `--junction-gap` failed on seeds 9901 and 9902 (vehicle collision) and passed on 9903.

## 2. merge_deadlock with and without `--junction-gap`

| Seed | Without `--junction-gap` | With `--junction-gap` |
|---|---|---|
| 9901 | **FAILED** (score 43.9, collision_vehicle=1) | **PASSED** (score 100.0, none) |
| 9902 | **FAILED** (score 43.6, collision_vehicle=1) | **FAILED** (score 47.2, timeout=1) |
| 9903 | **PASSED** (score 100.0, none) | **PASSED** (score 100.0, none) |
| 9904 | - | **PASSED** (score 100.0, none) |
| 9905 | - | **FAILED** (score 47.4, timeout=1) |
| 9906 | - | **PASSED** (score 100.0, none) |
| 9907 | - | **PASSED** (score 100.0, none) |
| 9908 | - | **PASSED** (score 100.0, none) |
| 9909 | - | **FAILED** (score 47.7, timeout=1) |
| 9910 | - | **PASSED** (score 100.0, none) |
| 9911 | - | **PASSED** (score 100.0, none) |
| 9912 | - | **PASSED** (score 100.0, none) |
| 9913 | - | **PASSED** (score 100.0, none) |
| 9914 | - | **FAILED** (score 47.5, timeout=1) |
| 9915 | - | **PASSED** (score 100.0, none) |
| 9916 | - | **FAILED** (score 47.3, timeout=1) |
| 9917 | - | **PASSED** (score 100.0, none) |
| 9918 | - | **PASSED** (score 100.0, none) |
| 9919 | - | **PASSED** (score 100.0, none) |

Without the flag: 1/3 passed (seeds 9901-9903 only; no other seeds were run without it). With the flag: 14/19 passed on seeds 9901-9919. All 5 failures with the flag are timeouts (completion 0.66-0.668, the car stopped short of the end), none is a collision; both failures without it on 9901 and 9902 are vehicle collisions. One more run with the flag, a Frenet-planner evidence drive on seed 9902 (`ev/merge_deadlock_gap`): **FAILED**, timeout, completion 0.665. Seed 9902 fails both ways.

## 3. Policy transfer: base vs hand-edited policy

The base policy and the 5-weight-edited policy (see the main README, section 3.2) on the same CARLA scenes. Policy identity is the `policy_hash` in each `metrics.json`. Controller, safety and pod were not recorded for these runs (A4500 pod per the project checklist).

| Experiment | Policy | Runs with a result | PASSED | Mean score | Seeds | Failed seeds |
|---|---|---|---|---|---|---|
| NE-1 wet_curve | base | 10 | 10/10 | 100.0 | 9904-9913 | - |
| NE-1 wet_curve | edited | 10 | 10/10 | 100.0 | 9904-9913 | - |
| NE-3 hard wet curve (`--route-set hard`) | base | 19 | 19/19 | 100.0 | 9904-9922 | - |
| NE-3 hard wet curve (`--route-set hard`) | edited | 20 | 20/20 | 100.0 | 9904-9923 | - |
| NE-4 Town10HD nominal | base | 18 | 17/18 | 97.3 | 9904-9928 | 9927 |
| NE-4 Town10HD nominal | edited | 15 | 14/15 | 96.8 | 9904-9927 | 9927 |

- **NE-1:** base and edited both pass 10/10: the plain wet curve is too mild to separate them in CARLA.
- **NE-3:** base 19/19 and edited 20/20 PASSED, so the hard variant did not fail the base policy in CARLA either. The 20 runs per policy are near-identical, not 20 independent samples: for the base policy cross-track RMSE is 0.153-0.154 m and the duration 16.6-16.85 s in every run, for the edited policy 0.028-0.045 m and 17.8-17.95 s; effectively one run per policy. Base seed 9923 left no `metrics.json`.
- **NE-4:** on the 15 seeds that have a result for both policies, base 14/15 and edited 14/15 PASSED, mean score 96.77 vs 96.76; both policies time out at 72 % of the route on seed 9927 (score 51.5 vs 51.4). The edit costs nothing on Town10HD in these runs. Seeds 9924-9928 go beyond the planned 9904-9923. No result for base 9905 (a rerun, `town10hd_base_9905r`, exists), edited 9910, 9918 and 9928.

## 4. Scenario probes

Single runs, seed 9903 unless the run name says otherwise, trained base policy. The `ev/` evidence drives carry the full sensor rig and mostly use the Frenet lattice planner (planner column); the others carry two cameras.

| Run | Planner | Controller | `--junction-gap` | Status | Completion | Score | Infractions |
|---|---|---|---|---|---|---|---|
| `ev/cross_red` | frenet | nmpc | no | **FAILED** | 0.088 | 6.3 | timeout=1 |
| `ev/frenet_highway` | not recorded | not recorded | no | no metrics.json | - | - | - |
| `ev/frenet_town10hd` | frenet | nmpc | no | **PASSED** | 1.0 | 100.0 | none |
| `ev/merge_deadlock_gap` | frenet | not recorded | yes | **FAILED** | 0.665 | 47.5 | timeout=1 |
| `ev/occluded_pedestrian` | frenet | not recorded | no | **FAILED** | 0.205 | 14.6 | timeout=1 |
| `ev/route_highway` | not recorded | not recorded | no | no metrics.json | - | - | - |
| `ev/route_town10hd` | route | nmpc | no | **PASSED** | 1.0 | 100.0 | none |
| `ev/stopped_vehicle` | frenet | not recorded | no | **FAILED** | 0.198 | 14.2 | timeout=1 |
| `ev/unprotected_left` | frenet | nmpc | no | **FAILED** | 0.942 | 67.3 | timeout=1 |
| `gap_regress/cross_red_9903` | not recorded | not recorded | yes | **FAILED** | 0.089 | 6.4 | timeout=1 |
| `gap_regress/cross_red_9904` | not recorded | not recorded | yes | **FAILED** | 0.088 | 6.3 | timeout=1 |
| `gap_regress/nominal_town10hd_9902` | not recorded | not recorded | yes | **PASSED** | 1.0 | 100.0 | none |
| `gap_regress/unprotected_left_9903` | not recorded | not recorded | yes | **PASSED** | 1.0 | 100.0 | none |
| `x6_cmp/nominal_town10hd_ltv` | route | ltv | no | **PASSED** | 1.0 | 100.0 | none |
| `x6_cmp/nominal_town10hd_nmpc` | route | nmpc | no | **PASSED** | 1.0 | 100.0 | none |
| `x6_cmp/wet_curve_ltv` | route | ltv | no | **PASSED** | 1.0 | 100.0 | none |
| `x6_cmp/wet_curve_nmpc` | route | nmpc | no | **PASSED** | 1.0 | 100.0 | none |
| `x7_probe/cross_red_9903` | route | nmpc | no | **FAILED** | 0.089 | 6.3 | timeout=1 |
| `x7_probe/cut_in_9903` | route | nmpc | no | **PASSED** | 1.0 | 100.0 | none |
| `x7_probe/friction_drop_9903` | route | nmpc | no | **PASSED** | 1.0 | 100.0 | none |
| `x7_probe/lead_hard_brake_9903` | route | nmpc | no | **PASSED** | 1.0 | 100.0 | none |
| `x7_probe/night_fog_9903` | not recorded | not recorded | no | no metrics.json | - | - | - |
| `x7_probe/occluded_pedestrian_9903` | not recorded | not recorded | no | no metrics.json | - | - | - |
| `x7_probe/stopped_vehicle_9903` | not recorded | not recorded | no | no metrics.json | - | - | - |
| `x7_probe/unprotected_left_9903` | route | nmpc | no | **PASSED** | 1.0 | 100.0 | none |
| `x7_probe2/construction_bypass_9903` | not recorded | not recorded | no | no metrics.json | - | - | - |
| `x7_probe2/highway_merge_9903` | not recorded | not recorded | no | no metrics.json | - | - | - |
| `x7_probe2/lane_change_gap_9903` | not recorded | not recorded | no | **PASSED** | 1.0 | 100.0 | none |
| `x7_probe3/gnss_denied_tunnel_9903` | not recorded | not recorded | no | **PASSED** | 1.0 | 100.0 | none |
| `x7_probe3/lane_change_gap_9903` | not recorded | not recorded | no | **PASSED** | 1.0 | 100.0 | none |
| `x7_probe3/occluded_pedestrian_9903` | not recorded | not recorded | no | **FAILED** | 0.975 | 69.6 | timeout=1 |
| `x7_probe3/sensor_failure_9903` | not recorded | not recorded | no | **FAILED** | 0.752 | 53.7 | timeout=1 |

Runs without a `metrics.json` (cause not recorded) are marked in the Status column. Every probe failure is a timeout, none is a collision: cross_red waits at the light (completion 0.09, with and without `--junction-gap`), the occluded_pedestrian and stopped_vehicle evidence drives stop at 0.20, sensor_failure stops at 0.75 and the occluded_pedestrian probe at 0.975. `unprotected_left` passes with the route planner (`x7_probe/unprotected_left_9903`) and with `--junction-gap` (`gap_regress/unprotected_left_9903`) but not with the Frenet planner.

Scenario family batch, seeds 9904-9908 (`fam5/`, controller and pod not recorded):

| Family | Runs | With a result | PASSED | Failed seeds (completion, score), all timeouts | No result |
|---|---|---|---|---|---|
| cut_in | 5 | 5 | 1/5 | 9905 (0.994, 71.0), 9906 (0.987, 70.5), 9907 (0.815, 58.2), 9908 (0.828, 59.1) | - |
| friction_drop | 5 | 3 | 3/3 | - | 9907, 9908 |
| lead_hard_brake | 5 | 4 | 0/4 | 9904 (0.137, 9.8), 9905 (0.993, 70.9), 9906 (0.486, 34.7), 9908 (0.829, 59.2) | 9907 |

## 5. Overtake attempts

`overtake_platoon`, seeds 50001, 50002, 50005, 50009 and 50018. None passed. Three attempts **crashed** and left no `metrics.json` (50002, 50005, 50018). The two that finished failed immediately: 50001 hit a vehicle after 1.2 % of the route (score 0.7), and 50009 timed out at 1.1 % of the route (score 0.8, deadlock flagged).

| Run | Status | Completion | Score | Infractions |
|---|---|---|---|---|
| `overtake/overtake_50001` | **FAILED** | 0.012 | 0.7 | collision_vehicle=1 |
| `overtake/overtake_50002` | no metrics.json | - | - | - |
| `overtake/overtake_50005` | no metrics.json | - | - | - |
| `overtake/overtake_50009` | **FAILED** | 0.011 | 0.8 | timeout=1 |
| `overtake/overtake_50018` | no metrics.json | - | - | - |

## 6. Folder layout

| Path | Contents |
|---|---|
| [`runs.csv`](runs.csv) | one row per run folder, generated |
| `per_run/<group>/<run>/metrics.json` | the run's metrics, copied unchanged |
| `per_run/<group>/<run>/meta.json` | facts the metrics file lacks (pod, controller, flags, sensors, source folder name) |
| [`timing/n1_isolated_solver_timing.csv`](timing/n1_isolated_solver_timing.csv) | isolated solver timing used by the [timing table](../timing.md) |

Groups: `matrix_9901`, `matrix_9902`, `matrix_9903`, `seed9900_x1`, `seed9900_n1` (section 1); `merge_gap` (section 2); `policy_e1pre`, `policy_e1hard`, `policy_e2` (section 3); `x6_cmp`, `x7_probe`, `x7_probe2`, `x7_probe3`, `ev`, `gap_regress`, `fam5` (section 4); `overtake` (section 5).
