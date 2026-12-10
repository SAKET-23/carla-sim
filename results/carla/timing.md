# MPC solve times in CARLA: one table

[Back to the CARLA results](README.md) | [main README](../../README.md)

Every solve-time figure quoted in the READMEs comes from this table. Solve time is the in-loop MPC solve per 0.05 s CARLA step (the `solve_ms` column of each run's trace; the per-run p50/p99 in `metrics.json` match it, checked on all 172 dev runs). `n steps` is the run length in steps (duration / 0.05 s); a range means several runs. Every CARLA run here is lock-step: CARLA in synchronous mode, driven in-process by `scripts/run_scenario.py`, with no ROS bridge. The CPU model was not recorded for any run; "not recorded" below means no file says.

| Run | Date (UTC) | Pod GPU / CPU | Controller | Sensors / rendering | p50 (ms) | p99 (ms) | n steps | Source |
|---|---|---|---|---|---|---|---|---|
| G2 benchmark, circle path (`scripts/bench_mpc.py`) | 2026-11-28 | RTX 4000 Ada, 16-18 vCPU (BLAS pinned to 1 thread) | LTV-MPC (OSQP) | none | 15.99 | 20.45 | not recorded | [`g2/session1/mpc/bench_circle.txt`](g2/session1/mpc/bench_circle.txt) |
| G2 final, 28 runs (expert, constant action) | 2026-11-28/29 | RTX 4000 Ada, 16-18 vCPU | LTV-MPC | no cameras (per the G3 note in the README) | 15.3-16.3 | 22.9-43.1 | 217-3121 | [`g2/final/final_runs.csv`](g2/final/final_runs.csv) |
| G3 showcase, 5 runs (expert) | not recorded | not recorded | LTV-MPC | cameras on | 25.9-33.2 | not in the file | 308-2394 | [`g3/showcase/showcase_runs.csv`](g3/showcase/showcase_runs.csv) |
| X1, seed 9900, 6 runs (policy and expert, 3 routes) | 2026-12-09 | RTX A5000 | LTV-MPC, safety off | chase camera + BEV inset, Low quality | 22.7-31.8 | 56.6-81.2 | 252-2197 | [`runs.csv`](dev_2026-12-10/runs.csv), rows `seed9900_x1/*` |
| **N1, seed 9900, Town10HD, policy** | 2026-12-09 | not recorded | NMPC + safety | recording cameras on, Low quality | 11.2 | **38.1** | 1441 | [`runs.csv`](dev_2026-12-10/runs.csv), row `seed9900_n1/policy_town10hd_nmpc_safety` |
| **N1, seed 9900, Town10HD, expert** | 2026-12-09 | not recorded | NMPC + safety | recording cameras on, Low quality | 9.5 | **34.1** | 1442 | row `seed9900_n1/expert_town10hd_nmpc_safety` |
| **N3, seed 9901, 4 routes (Town10HD, nominal, wet curve, highway)** | 2026-12-09 | L4 | NMPC + safety | **no rendering, no sensors (mode A)** | 2.4-2.8 | **5.0-5.9** | 280-8193 | [`runs.csv`](dev_2026-12-10/runs.csv), rows `matrix_9901/*` except merge |
| N3, seed 9901, merge_deadlock (failed run) | 2026-12-09 | L4 | NMPC + safety | no rendering, no sensors (mode A) | 5.2 | 16.8 | 332 | row `matrix_9901/merge_deadlock_9901` |
| Isolated acados solver, CARLA not running (4 thread/pin settings, 950 solves each) | 2026-12-09 | not recorded; host `nproc` 96 | NMPC (acados RTI) | none | 3.8-3.9 | 4.8-6.8 | 950 each | [`n1_isolated_solver_timing.csv`](dev_2026-12-10/timing/n1_isolated_solver_timing.csv) |
| Isolated acados solver, CARLA idle (same 4 settings) | 2026-12-09 | not recorded; host `nproc` 96 | NMPC (acados RTI) | none | 3.9-4.0 | 6.8-7.4 | 950 each | same file |
| Seed 9902, 5 routes | 2026-12-09 | not recorded | NMPC (safety on per README) | 2 cameras 1280x720 (chase, bev) | 5.9-12.9 | 12.0-35.2 | 261-7600 | rows `matrix_9902/*` |
| Seed 9902, Town10HD only | 2026-12-09 | not recorded | NMPC | 2 cameras | 12.9 | 35.1 | 1987 | row `matrix_9902/nominal_town10hd_9902` |
| Seed 9903, 4 routes | 2026-12-10 | RTX A4500 | NMPC | 2 cameras | 5.4-8.7 | 10.4-33.8 | 285-7668 | rows `matrix_9903/*` |
| Town10HD, NMPC, 7 runs with cameras (N1 x2, 9902, 9903, route and Frenet evidence drives, LTV-vs-NMPC run) | 2026-12-09/10 | RTX A4500 or not recorded | NMPC | cameras on (2 cameras, or the full rig v2) | 6.4-13.2 | 26.7-38.1 | 1229-2548 | rows with `Town10HD` in `runs.csv` and controller `nmpc` |
| LTV vs NMPC, same scenes, A4500 (wet curve, Town10HD) | 2026-12-10 | RTX A4500 | LTV-MPC (2 runs) / NMPC (2 runs) | 2 cameras | 18.1-19.2 / 5.2-12.8 | 37.7-41.0 / 12.0-36.4 | 275-1987 | rows `x6_cmp/*` |
| Whole dev set (all 172 runs with a result, 2026-12-09 and 12-10) | 2026-12-09/10 | mixed | mixed | mixed | 2.4-31.8 | 5.0-81.2 | 75-8193 | [`runs.csv`](dev_2026-12-10/runs.csv) |

## The two figures that disagreed

The main README gave NMPC p99 as **34-38 ms** (row 6, seed 9900) and **5-6 ms** (seed 9901). Both are correct measurements of different set-ups:

- **34.1 and 38.1 ms** are N1: seed 9900, Town10HD, NMPC with the safety layer, **recording cameras on**.
- **5.0-5.9 ms** are N3: seed 9901, four routes, NMPC with the safety layer, **mode A (no rendering, no sensors)**.

The same NMPC code and policy are in both. What differs, per the files: cameras and rendering (on in N1, off in N3), the pod (N3 on an L4; N1's GPU is not recorded) and the date and seed.

Is it the cameras? Cameras on is consistent with the slow tail: every NMPC run with cameras on Town10HD has p99 26.7-38.1 ms (7 runs from different sessions), against 5.0 ms for the same route without them. The earlier LTV runs show the same direction (G2 without cameras p50 15.3-16.3 ms; G3 and X1 with cameras 22.7-33.2 ms). The N3 run note attributes the N1 tail to camera rendering competing for the CPU. No run isolates that mechanism (same pod, cameras on and off), and the GPU differs between N1 and N3, so the hardware contribution is not separated: the cause is not recorded beyond that note. The isolated solver itself needs about 4 ms at p50 with or without CARLA idle (rows above), so the extra time in the closed loop is not the acados solve.

Bar: p99 < 40 ms (the safety deadline). All 27 runs recorded as NMPC are at or below 38.1 ms. Five runs whose controller was not recorded exceed 38 ms (merge-gap seed 9904: 49.1 ms; lane_change_gap probe: 55.2 ms; overtake 50001: 59.6 ms; occluded_pedestrian evidence drive: 41.9 ms; lead_hard_brake 9904: 39.8 ms).
