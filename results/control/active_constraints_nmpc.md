# How often are the NMPC (acados) constraints active?

Companion to `active_constraints.md` (LTV-MPC). Same question, same scenarios, seeds and policy, for the acados NMPC.

Short answer: much more often than the LTV-MPC. With every family counted, some NMPC constraint is at its bound on 31 % of
nominal steps (LTV 0.7 %) and 90 % of `cut_in` steps (LTV 1.2 %). Most of that is one row, the terminal-stop speed cap,
which the LTV count does not include (see 2). Without it, nominal is 12.9 %, almost all the acceleration bound somewhere
in the planned horizon, not in the applied command. Friction rows bind more than in the LTV (`wet_curve` 26 % vs 19 %,
`friction_drop` 15 % vs 9 %). The NMPC solves in 9 HPIPM iterations per tick at the median, and the solver fell back
on 14 of 176k steps.

## 1. Setup

- `scripts/active_constraints.py --controller nmpc --workers 8 --save-traces DIR`; route-mode `AutonomyStack(controller="nmpc", safety=True)`,
  `NMPCConfig()` defaults (SQP-RTI + HPIPM, N = 20). Base policy `results/litesim/heldout/policies/base_policy.pt`; dev seeds 50000-50019; 7 scenarios x 20 = 140 episodes.
- Run on a RunPod A5000 pod (acados v0.6.1 built by `infra/runpod/install_acados.sh`; acados does not build on the Mac, see `active_constraints.md` 2).
  The pod's container quota is 8.5 CPUs although `nproc` says 96: run with at most 8 workers and `OMP_NUM_THREADS=1`.
  A first run with 35 workers made ticks take ~200 ms, the 40 ms deadline guard stopped the car, and 139/140 episodes
  did not complete. That run is discarded; it was a host-load artefact, not an NMPC result.
- Instrumentation: `BicycleNMPC.diagnostics = True` (default off; on == off bit for bit, `tests/mpc/test_nmpc_acados.py`).
  Per tick, over nodes 1..N: primal active = within `ACTIVE_TOL` of the bound, dual active = |lam| > `ACTIVE_Y_TOL`
  (lower + upper multiplier per row). `iter` = HPIPM `qp_iter` of the tick (summed over the SQP steps of a cold start).
- Families: `steer` = delta state bound, `ax` = ax state bound, `rate` = d(delta)/dt input bound, `fric` = friction
  ellipse (h row), `obs` = object rows, `other` = jerk input bound + corridor rows + terminal-stop speed row. Not
  counted: slack bounds, node-0 x0 equalities, CBF rows (off by default).

## 2. What "other" is

On one `nominal` and one `cut_in` episode the `other` count splits into: corridor rows 0 ticks, jerk bound 0 / 12
ticks, terminal-stop row 496 / 962 ticks (of 1164 / 1024). The terminal row (`NMPCConfig.terminal_stop`, control-1 4.3)
exists only while a yield row is in the horizon, which was 100 % / 96 % of ticks: v_N <= v_cap, v_cap =
max(sqrt(2 a_comfort d), v_brk). When active, v_cap was the comfort cap, not full braking (full braking 0 / 13 ticks),
and v_N sat exactly on it (v_N - v_cap = 0.0 at p50 and p90, no slack). So it is a real binding constraint: the NMPC
plans to end its 1 s horizon at exactly the speed from which it can still stop comfortably before the next yield line.
The LTV study reports `other` = 0 for its default config, so the "any" columns are not like for like; the table below
gives both.

## 3. Results

% of MPC steps with at least one active row, by primal test:

| scenario | steps | episodes (completed) | any | steer | ax | rate | friction | obstacle | other |
|---|---|---|---|---|---|---|---|---|---|
| nominal | 25037 | 20 (20) | 30.8 | 3.5 | 12.9 | 1.4 | 0.8 | 0.1 | 29.9 |
| wet_curve | 9060 | 20 (20) | 29.1 | 2.9 | 3.7 | 8.3 | 25.8 | 0.0 | 13.9 |
| friction_drop | 9471 | 20 (20) | 18.4 | 0.9 | 3.6 | 3.8 | 15.0 | 0.0 | 7.1 |
| lead_hard_brake | 24020 | 20 (0) | 13.7 | 3.8 | 10.2 | 1.6 | 0.5 | 0.6 | 12.7 |
| cut_in | 16220 | 20 (18) | 89.5 | 13.5 | 68.9 | 6.0 | 1.4 | 3.6 | 88.2 |
| merge_deadlock | 68032 | 20 (3) | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 |
| stopped_vehicle | 24020 | 20 (0) | 5.0 | 0.0 | 0.1 | 0.0 | 0.0 | 3.4 | 5.0 |

The dual test (nonzero multiplier) gives the same picture, up to 2.3 points higher (largest gaps: `friction_drop` any 20.7, friction 17.3; `wet_curve` friction 27.0); full numbers in `active_constraints_nmpc.json`.

NMPC vs LTV (LTV numbers from `active_constraints.md`, same seeds; episode completion is the same for both except `merge_deadlock`, NMPC 3/20 vs LTV 2/20):

| scenario | NMPC any | NMPC any without `other` | LTV any | NMPC friction | LTV friction | NMPC obstacle | LTV obstacle | NMPC steer | LTV steer |
|---|---|---|---|---|---|---|---|---|---|
| nominal | 30.8 | 12.9 | 0.7 | 0.8 | 0.0 | 0.1 | 0.0 | 3.5 | 0.0 |
| wet_curve | 29.1 | 29.0 | 21.5 | 25.8 | 19.4 | 0.0 | 0.0 | 2.9 | 0.0 |
| friction_drop | 18.4 | 18.2 | 10.5 | 15.0 | 8.7 | 0.0 | 0.0 | 0.9 | 0.0 |
| lead_hard_brake | 13.7 | 10.4 | 15.2 | 0.5 | 0.0 | 0.6 | 0.3 | 3.8 | 13.2 |
| cut_in | 89.5 | 69.3 | 1.2 | 1.4 | 0.0 | 3.6 | 0.4 | 13.5 | 0.0 |
| merge_deadlock | 0.2 | 0.1 | 4.8 | 0.0 | 0.0 | 0.0 | 4.6 | 0.0 | 1.0 |
| stopped_vehicle | 5.0 | 3.5 | 1.6 | 0.0 | 0.0 | 3.4 | 1.5 | 0.0 | 0.0 |

The `ax` bound binds somewhere in the plan, not in the applied command: at the ticks where it is active the applied ax
has median +0.2 m/s^2 (p5 -4.0 / -4.5, p95 +1.0 / +0.5 in `cut_in` / `nominal`). The NMPC's ax is a state with a
jerk-limited input, so its plan reaches the bounds within the horizon, where the LTV's ax input rarely does.

Solver iterations, slack and fallbacks:

| scenario | QP iter median | p99 | max | % slack > 0 (friction / obstacle) | MPC fallback steps | fallback-chain level > 0 steps | AEB steps |
|---|---|---|---|---|---|---|---|
| nominal | 9 | 27 | 112 | 0.0 (0.0 / 0.0) | 0 | 0 | 0 |
| wet_curve | 9 | 49 | 58 | 6.4 (6.4 / 0.0) | 0 | 0 | 0 |
| friction_drop | 9 | 51 | 250 | 4.8 (4.8 / 0.0) | 0 | 73 | 0 |
| lead_hard_brake | 9 | 31 | 250 | 0.5 (0.0 / 0.5) | 13 | 49 | 0 |
| cut_in | 21 | 40 | 250 | 3.2 (0.1 / 3.2) | 1 | 10 | 0 |
| merge_deadlock | 9 | 9 | 50 | 0.0 (0.0 / 0.0) | 0 | 6 | 0 |
| stopped_vehicle | 9 | 19 | 51 | 0.0 (0.0 / 0.0) | 0 | 0 | 0 |

HPIPM interior-point iterations are not comparable with OSQP's ADMM iterations in the LTV table. RTI runs one QP per
tick; a cold start or re-initialisation runs `init_iters` = 5 SQP iterations and `iter` sums their QPs, so the max of
250 is such a tick. `% at cap` is not reported: the trace has the summed count only, not whether one QP hit HPIPM's
per-QP iteration limit.

## 4. Limits

- LiteSim only. The CARLA counterpart of the LTV table (`active_constraints_carla.md`) has no NMPC run yet.
- The per-family split of `other` comes from two episodes (section 2), not all 140.
- The videos (outside the repo) show the bird's-eye view and HUD; they do not draw the active families per tick.
