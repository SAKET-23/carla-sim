# How often are the MPC constraints active?

Question: "OSQP converging at its first check suggests the MPC constraints rarely bind. How often are they actually active?"

Short answer: in nominal driving a constraint is active on 0.7 % of MPC steps, so the premise holds there. They bind clearly in the scenarios built to stress them: friction rows in `wet_curve` (19 %) and `friction_drop` (9 %), obstacle rows in `merge_deadlock` (4.6 %) and `stopped_vehicle` (1.5 %), the steering cap in `lead_hard_brake` (13 %). "Converged at the first check" is a weaker statement than it sounds (see section 1).

## 1. What "first check" means here

- `src/hybrid_av/mpc/controller.py:206-210` (`_solve_qp`) calls `OSQP.setup(..., eps_abs, eps_rel, max_iter, time_limit, polishing=False, warm_starting=True)`. It does not set `check_termination`, so OSQP 1.1.3 uses its default **25** (verified: `osqp.OSQP().settings.check_termination == 25`; a trivial 1-variable QP reports `info.iter == 25`).
- OSQP tests termination only every 25 iterations, so 25 is the smallest iteration count it can report. "Converged at the first check" means "converged within 25 ADMM iterations", whatever the active set. It cannot distinguish 1 from 25 iterations.
- Warm start: primal only (`controller.py:213-216`, `dual_warm_start=False`, `controller.py:88`: duals gave more iterations in the A9 measurement). The previous plan, shifted one step, is the initial primal guess, which makes a 25-iteration solve plausible when the plan barely changes. It does not by itself imply inactive constraints.
- Other settings: `eps_abs = eps_rel = 1e-4`, `max_iter = 4000` (`controller.py:69-71`), `time_limit` off, `adaptive_rho` on (OSQP default, rho re-estimated every 50 iterations), `polishing` off.
- So the premise needs the direct count below. Iterations are a weak proxy: they are 25 in 91 to 99 % of steps in four scenarios, yet `wet_curve` has 19 % of steps with an active friction row, and those solves also stop at the first check.

## 2. Instrumentation

`BicycleMPC.diagnostics = True` (default False) fills `MPCResult.diag`; `run_episode` then adds trace columns `mpc_iter`, `mpc_hit_cap`, `mpc_act_{steer,ax,rate,fric,obs,other}`, `mpc_dual_{...}`, `fb_level`, `aeb`. With the flag off nothing is computed and the trace is unchanged (`test_route_mode_output_is_bit_identical_to_legacy` passes; `test_diagnostics_do_not_change_the_solution_and_count_active_rows` checks on == off bit for bit).

- Active by primal: `|A z - bound| <= 1e-3` (`ACTIVE_TOL`, 10x the OSQP eps) on rows with a finite bound. Active by dual: `|y| > 1e-4`. Counts are over the N = 20 horizon rows of the family; a step counts as "active" if its count is >= 1.
- Families (`QPBuilder.active_rows`, `qp.py`): `steer`, `ax` = input bounds (the `ax` row also carries the friction-derived accel cap and the lock-steer cap sits on the `steer` rows); `rate` = steering slew rows only (the accel rate is a cost term, `R_delta`, not a constraint); `fric` = linearised friction rows (2 per step, shared slack); `obs` = obstacle half-planes (4 slots per step); `other` = corridor, terminal-stop, CBF rows (all off in the default config, so always 0). There are no state bounds in the QP. Dynamics equalities and the `slack >= 0` rows are not counted.
- Slack > 0 means `slack_f` or `slack_o` > 1e-3 (the soft constraint is violated).
- NMPC (acados): not measured. The acados solver does not build on this Mac (the generated C fails to link against the macOS 27.2 SDK, `tapi error: malformed file` in `libSystem.B.tbd`) and there is no acados image locally. I did not commit untested code. The route would be HPIPM multipliers per node (`solver.get(n, "lam")`, bounds / g rows / h rows) and `get_stats("qp_iter")`; RTI does one QP per tick, so there is no iteration cap to hit. It needs a run where acados builds (pod or Linux container).

## 3. LiteSim measurement

Setup: `scripts/active_constraints.py`; base policy `results/litesim/heldout/policies/base_policy.pt`; default route-mode `AutonomyStack` with `MPCConfig()` defaults and `safety=True` (fallback chain and AEB on, so they can be counted); 20 dev seeds (50000-50019) per scenario; steps pooled over episodes. Caveat: the default stack has no junction-yield / occlusion options, so several stress scenarios end early in a collision or a deadlock (see "completed"); `lead_hard_brake` and `stopped_vehicle` complete 0/20. The step counts are therefore those up to the end of each episode, not full routes.

% of MPC steps with at least one active row, by primal test (`any` = any family):

| scenario | steps | episodes (completed) | any | steer | ax | rate | friction | obstacle | other |
|---|---|---|---|---|---|---|---|---|---|
| nominal | 24746 | 20 (20) | 0.7 | 0.0 | 0.7 | 0.1 | 0.0 | 0.0 | 0.0 |
| wet_curve | 8925 | 20 (20) | 21.5 | 0.0 | 1.9 | 0.4 | 19.4 | 0.0 | 0.0 |
| friction_drop | 9740 | 20 (20) | 10.5 | 0.0 | 1.6 | 0.3 | 8.7 | 0.0 | 0.0 |
| lead_hard_brake | 24020 | 20 (0) | 15.2 | 13.2 | 2.3 | 0.6 | 0.0 | 0.3 | 0.0 |
| cut_in | 16134 | 20 (18) | 1.2 | 0.0 | 0.8 | 0.0 | 0.0 | 0.4 | 0.0 |
| merge_deadlock | 73601 | 20 (2) | 4.8 | 1.0 | 2.2 | 1.9 | 0.0 | 4.6 | 0.0 |
| stopped_vehicle | 24020 | 20 (0) | 1.6 | 0.0 | 0.1 | 0.0 | 0.0 | 1.5 | 0.0 |

Same, by nonzero dual:

| scenario | steps | episodes (completed) | any | steer | ax | rate | friction | obstacle | other |
|---|---|---|---|---|---|---|---|---|---|
| nominal | 24746 | 20 (20) | 0.7 | 0.0 | 0.7 | 0.1 | 0.0 | 0.0 | 0.0 |
| wet_curve | 8925 | 20 (20) | 23.2 | 0.0 | 1.9 | 0.4 | 21.3 | 0.0 | 0.0 |
| friction_drop | 9740 | 20 (20) | 13.0 | 0.0 | 1.6 | 0.3 | 11.3 | 0.0 | 0.0 |
| lead_hard_brake | 24020 | 20 (0) | 15.2 | 13.2 | 2.3 | 0.6 | 0.0 | 0.3 | 0.0 |
| cut_in | 16134 | 20 (18) | 1.5 | 0.0 | 0.8 | 0.0 | 0.0 | 0.7 | 0.0 |
| merge_deadlock | 73601 | 20 (2) | 5.6 | 1.0 | 2.2 | 1.9 | 0.0 | 5.6 | 0.0 |
| stopped_vehicle | 24020 | 20 (0) | 1.6 | 0.0 | 0.1 | 0.0 | 0.0 | 1.5 | 0.0 |

Solver iterations, slack and fallbacks:

| scenario | median | p99 | max | % steps <= 25 (first check) | % at cap (4000) | % slack > 0 (friction / obstacle) | MPC fallback steps | fallback-chain level > 0 steps | AEB steps |
|---|---|---|---|---|---|---|---|---|---|
| nominal | 25 | 75 | 775 | 90.7 | 0.000 | 0.0 (0.0 / 0.0) | 0 | 201 | 0 |
| wet_curve | 25 | 50 | 775 | 96.3 | 0.000 | 3.7 (3.7 / 0.0) | 0 | 161 | 0 |
| friction_drop | 25 | 25 | 1475 | 99.3 | 0.000 | 0.4 (0.4 / 0.0) | 0 | 388 | 0 |
| lead_hard_brake | 25 | 75 | 4000 | 57.2 | 0.004 | 0.2 (0.0 / 0.2) | 0 | 636 | 671 |
| cut_in | 25 | 75 | 4000 | 82.3 | 0.012 | 0.2 (0.0 / 0.2) | 2 | 98 | 0 |
| merge_deadlock | 25 | 775 | 4000 | 89.4 | 0.058 | 2.5 (0.0 / 2.5) | 1 | 10804 | 0 |
| stopped_vehicle | 50 | 75 | 450 | 15.3 | 0.000 | 0.0 (0.0 / 0.0) | 0 | 1699 | 0 |

Plot: `active_constraints.png` (primal test). Raw numbers: `active_constraints.json`.

Reading:
- `nominal`: 99.3 % of steps have no active row. The 0.7 % is the accel bound (`ax`, hard braking for a stop or a curve) and occasionally a steering slew row. No friction row is ever active, and slack is never positive.
- Friction rows bind only when friction is low or drops: `wet_curve` 19.4 % of steps (primal; 21.3 % by dual), `friction_drop` 8.7 %. Slack > 0 on 3.7 % and 0.4 % of steps, so the soft friction constraint is violated occasionally, not routinely.
- Obstacle rows bind in `merge_deadlock` (4.6 %), `stopped_vehicle` (1.5 %), `cut_in` (0.4 %), `lead_hard_brake` (0.3 %). Obstacle slack > 0: 2.5 % of `merge_deadlock` steps.
- `lead_hard_brake`: 13.2 % of steps have an active steering bound. I did not separate the cause; the likely one is the lock-steer cap that the controller applies when a yield row cannot be avoided, not the physical 0.70 rad limit. Treat that number as unexplained until checked.
- Primal and dual tests agree within a few points; the dual count is a bit higher where rows are weakly active (degenerate or within tolerance of the bound).
- The iteration cap (4000) is hit on at most 0.06 % of steps (`merge_deadlock`); `stopped_vehicle` rarely stops at 25 (15 %), its median is 50.
- MPC fallbacks (`fallback_shift` / `fallback_brake`): 3 steps in total (2 `cut_in`, 1 `merge_deadlock`). `fallback-chain level > 0` is the safety selector's level over the whole stack output (not only MPC failures), highest in `merge_deadlock` (10804 steps in 73601, deadlocked episodes) and `stopped_vehicle`; AEB engaged only in `lead_hard_brake` (671 steps).

## 4. Saved CARLA traces (read-only)

`~/carla-evidence/2026-12-10/saved/**/trace.npz` and `a4500/**/trace.npz`: 330 traces, 305,039 MPC steps. They contain only `slack_f`, `slack_o`, `mpc_status`, `solve_ms`, so per-family active counts and iterations cannot be derived. Steps with slack > 0: any 0.076 % (friction 0.014 %, obstacle 0.076 %); `mpc_status` >= 2 (fallback) 30 steps; `solve_ms` p50 6.5 ms, p99 32.4 ms. By scenario family (name match; LTV unless the path says nmpc):

| group | episodes | steps | slack > 0 % | fallback steps | solve ms p50 / p99 |
|---|---|---|---|---|---|
| nominal (LTV) | 51 | 101408 | 0.03 | 0 | 7.4 / 36.4 |
| nominal (NMPC) | 4 | 7948 | 0.00 | 0 | 12.8 / 36.4 |
| wet_curve (LTV) | 87 | 26933 | 0.00 | 0 | 5.5 / 27.8 |
| wet_curve (NMPC) | 4 | 1132 | 0.00 | 0 | 5.2 / 13.1 |
| friction_drop | 10 | 11762 | 0.00 | 0 | 5.6 / 12.5 |
| lead_hard_brake | 12 | 14012 | 0.71 | 16 | 6.8 / 30.3 |
| cut_in | 14 | 16208 | 0.00 | 0 | 7.1 / 23.3 |
| merge_deadlock | 43 | 30872 | 0.05 | 10 | 8.9 / 29.8 |
| cross_red | 10 | 8000 | 0.00 | 0 | 6.0 / 20.8 |
| unprotected_left | 8 | 11426 | 0.00 | 0 | 5.4 / 16.6 |
| stopped_vehicle | 1 | 1200 | 0.00 | 0 | 25.9 / 31.5 |
| overtake | 3 | 3675 | 0.68 | 4 | 6.9 / 20.7 |
| town10hd / other (mixed names) | 83 | 70463 | 0.04 to 0.14 | 0 | 5.8 / 27.8 |

The slack was almost never positive in CARLA either, but slack > 0 only says a soft constraint was violated; it does not count rows that sat exactly on a bound. The wet_curve row shows this: LiteSim has 19 % active friction rows and 3.7 % slack, CARLA 0 % slack, with unknown active share. The per-family rate in CARLA needs a rerun with the new columns, on a pod (CARLA needs the GPU):

```
HYBRID_MPC_DIAG=1 python scripts/eval_policy.py --bench configs/eval/x1_h1_dev.yaml \
    --servers 2000,3000 --out runs/active_constraints_carla
```

`HYBRID_MPC_DIAG=1` is read in `benchmark._episode` and switches `stack.mpc.diagnostics` on; the traces of the first 5 seeds per cell go to `runs/active_constraints_carla/traces/*.npz` with `mpc_iter`, `mpc_act_*`, `mpc_dual_*`, `fb_level`, `aeb`. `x1_h1_dev.yaml` is `wet_curve` and `merge_deadlock` on dev seeds 50010-50029 with the pod's policy path (`/workspace/models/policy/m0_carla.pt`); it uses the default LTV stack without the safety chain, so `fb_level`/`aeb` are 0. Per CLAUDE.md the pod run also needs its evidence video before the pod is stopped. Summarise the traces with `summarise()` from `scripts/active_constraints.py`.

## 5. Conclusion

- The constraints are inactive most of the time in nominal driving (99.3 % of steps with no active row), and this is expected: a plan that tracks the route with a few m/s^2 of margin sits inside the 4.5 / 2.5 m/s^2 accel bounds, the 0.70 rad steering bound, and 85 % of the friction limit; the rows only bind during braking for a stop, on wet or dropping friction, or next to an obstacle.
- They do bind where the system is meant to be stressed: friction rows 9 to 19 % of steps in the friction scenarios, obstacle rows up to 4.6 % in merge, accel bound 1 to 2 % elsewhere.
- Converging at the first check is not evidence of this by itself, since 25 is the minimum OSQP can report, but it is consistent with it: 91 to 99 % of steps in nominal, wet_curve, friction_drop, merge_deadlock stop at the first check and the 4000-iteration cap is essentially never reached.
- Limits: LiteSim only, default route stack, episodes that crash end early; CARLA per-family counts and the NMPC (acados) path are not measured here.
