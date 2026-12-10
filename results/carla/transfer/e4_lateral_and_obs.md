# E4: why delta_y is 0 in CARLA, and CARLA vs LiteSim observations

Policy: `results/litesim/heldout/policies/base_policy.pt`. CARLA: 13 traces (`a4500/a_matrix_9903`, `a4500/x6_cmp`, `a_matrix/a_matrix/*_9902`, 2026-12-10). LiteSim: this policy, `run_scenario.py --backend litesim` and in-process episodes, nominal and wet_curve seeds 50000-50004. Scratch script: not committed.

## Cause: the network outputs ~0 lateral offset everywhere, in LiteSim too. Not a CARLA bug.

- Re-running the policy on the CARLA `z` rows reproduces the recorded `delta_y` exactly (max 2.2e-4 m recorded, 2.2e-4 recomputed).
- Pre-tanh lateral output `out_pre[1]`: CARLA mean -0.000, std 0.000, max |.| 1e-4; LiteSim mean -0.000, std 0.000, max |.| 2e-4. `delta_y = 3.5*tanh(out_pre[1])` is at most 4e-4 m (CARLA) and 7e-4 m (LiteSim nominal/wet_curve). The CARLA traces show 0.00 only because of rounding.
- Why: `CompactPolicy` starts with the lateral head at 0 (`fc3.weight *= 0.01`, `bias = atanh(0.0)`, `src/hybrid_av/policy/network.py:20-23`), the BC/DAgger teacher `ExpertPolicy` always emits `delta_y = 0.0` (`src/hybrid_av/rl/expert.py:47,83`), so the head is trained to stay at 0. No scenario rewards an offset, so the policy never learned one.
- Nothing downstream hides it: `scale_action` is affine (`network.py:41`, gain 3.5), `ReferenceGenerator` Rule 4 ramps to `action.delta_y` at 1 m/s (`planning/reference.py:80`), and the lattice planner uses it as `d_pref` (`stack.py:712`). A non-zero value would pass through; the network just never produces one.
- Consequence: lateral offset is not a usable output for this policy in either simulator. Any CARLA test that expects lateral avoidance needs a policy trained with a lateral teacher.

## Observation shift (24-dim z, normalised [-1,1])

All CARLA traces (n = 13 episodes) vs LiteSim nominal + wet_curve (10 episodes). Last column: fraction of CARLA steps outside the LiteSim [min, max] range (only features with a visible shift listed; the lead/ped/cross/traffic-light features match).

| feature | CARLA mean / std / min / max | LiteSim mean / std / min / max | CARLA outside LiteSim range |
|---|---|---|---|
| 0 vx | -0.55 / 0.15 / -1.00 / -0.18 | -0.37 / 0.20 / -0.98 / -0.05 | 0.05 |
| 5 target_curvature | 0.00 / 0.25 / -1.00 / 1.00 | 0.00 / 0.13 / -0.24 / 0.33 | 0.07 (saturates at +-1, tight Town10HD turns) |
| 6 friction_est | 0.69 / 0.07 / 0.67 / 1.00 | 0.56 / 0.26 / -0.57 / 0.67 | 0.48 (see below) |
| 7 surface_roughness | -0.46 / 0.17 / -0.78 / 0.60 | -0.53 / 0.37 / -0.98 / 0.60 | 0.00 (cue present, same 0.8 in the wet zone) |
| 8 grade | 0.00 / 0.12 / -0.46 / 0.65 | 0 / 0 / 0 / 0 | 0.17 (LiteSim is always flat; CARLA pitch up to 0.1 rad) |
| 21 speed_limit | -0.44 / 0 / -0.44 / -0.44 | -0.24 / 0.17 / -0.44 / -0.07 | 0 (CARLA fixed at the low end) |
| 22 lane_width | -0.16 / 0.11 / -0.20 / 0.20 | -0.20 / 0 / -0.20 / -0.20 | 0.09 |

Wet-zone steps only (mu_true < 0.6; CARLA wet_curve, 4 traces, 238 steps; LiteSim wet_curve, 5 seeds, 607 steps), physical units:

| feature | CARLA | LiteSim |
|---|---|---|
| vx (m/s) | mean 3.2, max 8.2 | mean 10.4, min 6.8, max 14.2 |
| target_curvature (1/m) | 0.00 (the curve is already behind the ego) | 0.03 |
| friction_est | 1.00-1.20 (never reacts) | 0.26-0.60 |
| surface_roughness | 0.80 | 0.80 |

Findings:

1. The roughness cue (feature 7) is present in CARLA and equal to LiteSim's (0.8 in the wet zone, same `surface_roughness()` in `sim/litesim/rules.py`, imported at `carla_backend/sim.py`). The edit's roughness input is fine.
2. friction_est (feature 6) never drops in CARLA: the CARLA ground-truth `Observation.wetness` is `None`, while LiteSim passes `wetness(sc, s)` (a mu prior of 0.45-0.5 within 30 m of and inside a wet zone). It is out of the training range exactly where the base policy would need it.
3. The speed gate of the edit (vx > ~6.5 m/s) is never met inside the CARLA wet zone (max 8.2, mean 3.2): see `e1_wet_curve_scenario.md`, the zone lies after the curve at the end of the route.
4. grade (0 in LiteSim) and curvature saturation are real but unrelated to wet_curve; they matter for the town routes.
5. The recorded `alpha_v` does not equal `0.6*(tanh(out_pre[0])+1)` row by row: the policy runs at its own step (`policy_step`), `z` is logged every tick.
