# X7 E-4 baseline (LiteSim, dev seeds 50000-50049, route planner, supervisor + AEB route path on)

Official baseline: **shipped** = learned base policy (`results/litesim/phase3/actor_final.pt`).
The earlier **neutral** rows (ConstantAction = mpc_only) are kept for comparison only; they are the weak configuration.
Both used the same stack: route planner, supervisor, AEB (D2 route path) in `eval/supervised.py`. Only the action source differs.
Rerun: `scripts/run_x7_matrix.py --backend litesim --only <family> --policy results/litesim/phase3/actor_final.pt --out runs/x7/e4_shipped_<family>` (omit `--policy` for neutral).

| family | neutral pass | neutral at-fault | shipped pass | shipped at-fault |
|---|---|---|---|---|
| lead_hard_brake | 3/50 | 47/50 | 50/50 | 0/50 |
| unprotected_left | 39/50 | 11/50 | 33/50 | 0/50 |
| occluded_pedestrian | 24/50 | 1/50 | 35/50 | 2/50 |
| nominal (E-9 route) | 40/50 | 2/50 | 50/50 | 0/50 |
| friction_drop | 46/50 | 0/50 | 38/50 | 0/50 |
| cross_red (regression check, no pass rule) | - | - | - | 0/50 |

R12 rescored everything: the at-fault oracle now brakes at `aeb_decel` (min of AEB a_max, 0.95 mu g and the plant's full-brake decel, 5 m/s2 for the default map) instead of 8 m/s2, and the X7 stack (`scripts/run_x7_matrix.py`) holds a junction stop line (`junction_yield=True`; default off, so `test_route_mode_output_is_bit_identical_to_legacy` is unchanged). Raw rows: `runs/x7/r12/{neutral,shipped}_<family>/`.

## Causes
- lead_hard_brake (neutral): the policy-free MPC closes to about 0.4 s time gap (about 1.6 m bumper gap) behind the lead; the lead brakes at 6-8 m/s2 and the plant tops out near 5 m/s2, so contact is unavoidable for the follower. The learned policy keeps IDM-like headway; AEB was already active in both runs.
- unprotected_left: the shipped policy stopped with the nose about 0.6 m inside the cross lane (50037, 50038) or launched and aborted into it (50045). Fixed by `AutonomyStack(junction_yield=True)`: when the cross gap is not clear or the policy asks for a near stop (alpha_v < 0.3) the route stack puts a stop line 2.0 m before the junction entry (cross car edge at 0.7 m before it); 33/50 pass now, 0 at-fault. The pass rule is unchanged.
- occluded_pedestrian: oracle corrected (see above); 2/50 shipped (50005, 50026) remain at-fault. There the plant braked at 4.5 m/s2 (MPC brake 0.86; AEB engages late or never because the pedestrian is outside the swept path until about 1 m before contact) against the oracle's 5 m/s2 and 0.2 s delay.
- friction_drop: pass rule is |cross_track| < 1.0 m. Both configurations sit at the edge in mu 0.25-0.5 curves; the policy raises alpha_v above 1 (mean 1.016 before the curve, entry speed 13.09 vs 12.88 m/s), median max |cross_track| 0.90 m vs 0.74 m, so 38 vs 46 pass. A legitimate policy trade-off (no bug; the mu cap and friction estimator act on both), 0 at-fault in both.

Media: `runs/videos/r11/<family>/` and `runs/videos/r11/r12/<family>/` (untracked).
