# Active MPC constraints in CARLA (SR-4, pod run)

Same instrumentation and counting as `active_constraints.md` (LTV-MPC with `HYBRID_MPC_DIAG=1`, active = |A z - bound| <= 1e-3),
now in CARLA 0.9.16: base policy, dev seeds 9950–9954, no safety layer, no rendering (`scripts/eval_policy.py`), 2026-12-10, local main 5a9aa34.

| family | episodes | MPC steps | any constraint active | steer | ax | rate | friction | obstacle | first-check solves | slack > 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal | 3 | 8445 | 14.6 % | 13.0 % | 4.5 % | 5.2 % | 0.0 % | 3.8 % | 92 % | 4.8 % |
| friction_drop | 5 | 7340 | 2.7 % | 2.4 % | 0.9 % | 0.0 % | 1.2 % | 0.0 % | 99 % | 0.7 % |
| lead_hard_brake | 5 | 4838 | 39.6 % | 25.3 % | 26.2 % | 3.2 % | 0.8 % | 37.5 % | 49 % | 31.1 % |
| merge_deadlock | 5 | 3267 | 0.2 % | 0.1 % | 0.1 % | 0.2 % | 0.0 % | 0.1 % | 99 % | 0.5 % |
| stopped_vehicle | 5 | 6000 | 10.2 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 10.2 % | 37 % | 15.6 % |
| wet_curve | 2 | 607 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 99 % | 0.0 % |

- In CARLA the constraints bind far more often in nominal driving than in LiteSim (14.6 % vs 0.7 %), mostly the steering bound on Town01's tight corners.
- Where they bind hard (lead_hard_brake, stopped_vehicle) OSQP needs more than the first 25-iteration check on half or more of the steps, so "converges at the first check" does not hold there.
- Limits: nominal and wet_curve lost episodes to CARLA server crashes (3 and 2 traces kept; wet_curve's 607 steps are too few to read anything from). NMPC (acados) multipliers are still not instrumented; these counts are for the LTV-MPC only.
