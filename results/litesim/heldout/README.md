# Held-out evaluation (LiteSim)

Run on 28 Nov 2026 from a clean clone at commit `abf8b75` on an Apple M4 Pro (CPU). Nothing in the code was changed.

Seeds 100000–100099 (100 per scenario family) were never used for training, for tuning the scripted edit, or for the acceptance gate. The 0.875 figure in the main README comes from the 40 development episodes the edit was tuned on; these are the held-out numbers.

| Method | Nominal: passed (of 100) | Collisions | Wet curve (μ 0.30–0.40): passed (of 100) |
|---|---|---|---|
| Constant reference + MPC (`mpc_only`) | 74 | 10 | 0 |
| Base policy + MPC | 98 | 0 | 0 |
| Scripted expert + MPC | 99 | 0 | 0 |
| Edited policy + MPC (scripted 5-weight edit) | 98 | 0 | 90 (failure rate 0.10, 95% CI 0.05–0.16) |

"Passed" = route completed without exceeding the road's grip limit and without collision. Full tables with confidence intervals: [`heldout_report.md`](heldout_report.md), [`heldout_expert_report.md`](heldout_expert_report.md), [`heldout_summary.json`](heldout_summary.json). Configs: [`heldout_bench.yaml`](heldout_bench.yaml), [`heldout_expert_bench.yaml`](heldout_expert_bench.yaml).

MPC timing on the same machine (`scripts/bench_mpc.py`, 2,000 steps; linearization + QP assembly + OSQP solve, no obstacles): circle of 40 m radius at 10 m/s, median 4.21 ms, p99 13.09 ms; straight, median 4.19 ms, p99 4.56 ms ([`bench_circle_m4pro.json`](bench_circle_m4pro.json), [`bench_straight_m4pro.json`](bench_straight_m4pro.json)).

The wet-curve cue is `context.surface_roughness`, a scenario-set surface-condition index (0 smooth and dry, 1 rough or standing water) that rises to 0.8 from 30 m before each low-grip zone and stays there through it (0–0.3 elsewhere); see `surface_roughness()` in `src/hybrid_av/sim/litesim/rules.py`.
