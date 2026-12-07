# L1-2 friction_drop: diagnosis and fix (LiteSim, shipped policy, route planner, supervisor + AEB)

Reproduced: `scripts/run_x7_matrix.py --config configs/eval/x7_scenarios.yaml --backend litesim --only friction_drop --policy results/litesim/phase3/actor_final.pt --trace-seeds 50000..50049` gives 38/50 (neutral 46/50), 0 at-fault. Pass rule: max |cross_track| < 1.0 m.

## Diagnosis (12 failures vs 38 passes, dev seeds)

| | fail (12) | pass (38) |
|---|---|---|
| mean true mu in zone | 0.34 | 0.39 |
| mean radius | 70 m | 67 m |
| entry speed at zone start | 12.8 m/s | 13.1 m/s |
| mu_est at zone entry and through the zone | 0.60 (min 0.55 mean) | 0.60 |
| mean max abs cross-track | 1.22 m | 0.73 m |
| peak lateral-acceleration use ay/(mu_true g) in zone | 0.85 (10 of 12), 1.08-1.18 (3 seeds) | mean 0.85, max 1.01 |

- Entry speed does not split the set (failures are not faster: 12.3-14.3 m/s, passes up to 14.5). mu and radius overlap too; the split is the margin to the tyre limit. corr(peak ay/(mu g), max |ct|) = 0.73, corr(mu, max |ct|) = -0.63.
- Where: the cross-track peaks 30-65 m past the zone start (zone starts 10-20 m before the arc), i.e. in the second half of the arc, where the car drifts wide at the tyre limit (understeer). 9 of 12 failures peak at 1.01-1.07 m, 1 m is the edge; 50024 and 50042 (mu 0.26-0.27, R 43-48 m) are real overspeed (2.06 and 2.21 m, speed drops to 6 m/s).
- mu_hat is wrong before and inside the zone. The wetness cue (LiteSim `rules.wetness`; CARLA: `perception/wetness.py`) is binary and turns on 30 m ahead of the zone; `FrictionEstimator.update` then sets mu_hat = 1 - (1 - MU_WET_PRIOR) * wetness = 0.60, constant. True mu is 0.26-0.50, so mu_hat over-estimates by 0.1-0.35. The saturation branch only lowers it after slip (min 0.27-0.30 on the two overspeed seeds).
- Who uses mu_hat: `ReferenceGenerator` (a_lat = min(4.5, 0.85 * mu_hat * g), the curve speed cap), the MPC friction constraint, AEB and the fallback. With mu_hat 0.6, a_lat = 4.5 and the cap sqrt(4.5 R) = 14-19 m/s exceeds the limit: the cap never bites. The policy's alpha_v ~1.05 at entry then sets the speed (13-14 m/s).

Hypothesis: the failures come from the speed cap running on mu_hat = 0.60 (cue prior) instead of the real, lower mu; the car enters and drives the arc at the tyre limit. Disproved if: lowering the design mu of the cap (not entry speed) did not raise the pass count on seeds not used to pick it, or if failures at equal ay/(mu g) split by entry speed. Both checked below; neither disproves it.

## Fix

`AutonomyStack(friction_cap_mu=...)` (default None = off; route mode): while the wet cue is on, the reference generator gets mu_ref = min(mu_est, friction_cap_mu) in place of mu_est, so the existing curvature cap v = sqrt(a_lat g mu/kappa) (with its backward-propagated look-ahead braking) acts before and in the zone. The MPC constraint, AEB and fallback keep mu_est. The planned formula with mu_hat itself would have been inert (mu_hat = 0.6 gives a_lat = 4.5, no cap), hence the design value. X7 runner: `friction_cap_mu: 0.2` in `configs/eval/x7_scenarios.yaml` (absent = off, as for `occlusion_cap`).

Parameter chosen on TRAINING seeds 0-49 (friction_drop, shipped policy): off 40/50, 0.4 42, 0.3 44, 0.25 44, 0.2 45, 0.15 45 (at-fault 0 throughout). 0.2 is the largest value on the plateau. No dev seed was used.

## Results (dev seeds 50000-50049, shipped policy)

| family | before | after | bar |
|---|---|---|---|
| friction_drop | 38/50, 0 at-fault | 48/50, 0 at-fault | pass count per phase file; neutral 46/50 |
| nominal | 50/50 | 50/50 | 50/50 |
| lead_hard_brake | 50/50 | 50/50 | 50/50 |
| unprotected_left | 33/50, 0 at-fault | 33/50, 0 at-fault | 33/50 |
| wet_curve | 50/50 | 50/50 | no worse |

Remaining failures: 50024 (max 1.22 m) and 50042 (1.55 m): mu 0.26-0.27 with R 43-48 m, mu_est dips to 0.30-0.43 in the zone, i.e. near the physical limit for the cap's design mu.
Media: `runs/videos/x7_l1_2/{worst_50042,typical_50035,fixed_50000}/` (side_by_side_before_after.mp4, bev_{before,after}.mp4, end_*.png, plots.png; untracked). Missing vs L1/L5 layout: chase camera, MPC horizon on the BEV, evidence manifest/raw/metrics.json/README card, per-tick tables (LiteSim has no chase camera; the evidence tooling is not merged).
