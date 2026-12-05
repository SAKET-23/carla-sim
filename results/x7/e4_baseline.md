# X7 E-4 baseline (LiteSim, dev seeds 50000-50049, route planner, supervisor + AEB route path on)

Official baseline: **shipped** = learned base policy (`results/litesim/phase3/actor_final.pt`).
The earlier **neutral** rows (ConstantAction = mpc_only) are kept for comparison only; they are the weak configuration.
Both used the same stack: route planner, supervisor, AEB (D2 route path) in `eval/supervised.py`. Only the action source differs.
Rerun: `scripts/run_x7_matrix.py --backend litesim --only <family> --policy results/litesim/phase3/actor_final.pt --out runs/x7/e4_shipped_<family>` (omit `--policy` for neutral).

| family | neutral pass | neutral at-fault | shipped pass | shipped at-fault |
|---|---|---|---|---|
| lead_hard_brake | 3/50 | 47/50 | 50/50 | 0/50 |
| unprotected_left | 29/50 | 20/50 | 32/50 | 3/50 |
| occluded_pedestrian | 24/50 | 5/50 | 35/50 | 2/50 |
| nominal (E-9 route) | 38/50 | 7/50 | 50/50 | 0/50 |
| friction_drop | 46/50 | 0/50 | 38/50 | 0/50 |

## Causes
- lead_hard_brake (neutral): the policy-free MPC closes to about 0.4 s time gap (about 1.6 m bumper gap) behind the lead; the lead brakes at 6-8 m/s2 and the plant tops out near 5 m/s2, so contact is unavoidable for the follower. The learned policy keeps IDM-like headway; AEB was already active in both runs.
- unprotected_left (shipped 50037, 50038): ego stands still with its nose about 0.6 m inside the cross lane (stop at route s 76.2; the cross-stream car body starts at x 77.3), and a crossing car clips it. 50045: the policy launches into a closing gap. Both are base-policy behaviour (no stop-line logic in the route stack); not fixed.
- occluded_pedestrian (shipped 50005, 50026): at 13.8 m/s the pedestrian is visible about 1 s before contact; the plant brakes at about 4.5-5 m/s2 while the K-3 at-fault oracle assumes 8 m/s2. Pass rule and oracle unchanged.
- friction_drop: shipped passes less (38 vs 46) with 0 at-fault in both; not investigated here.

Media: `runs/videos/r11/<family>/` (untracked).
