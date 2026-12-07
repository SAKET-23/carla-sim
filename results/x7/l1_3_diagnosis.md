# L1-3 merge_deadlock: diagnosis (cause note written before any code change)

Reproduced: shipped policy (`results/litesim/phase3/actor_final.pt`), route planner, junction_yield, dev seeds 50000-50049 (numbers in the Results section below). Pass rule: not blocked and route completed (`ood_failed`, family `merge_deadlock`).

## What the traces show (seeds 50000-50003, tick by tick)

- The ego reaches the junction at t ~ 10 s (s = 70 m, vx 3 m/s, alpha_v 0.01), stops with the bumper ~3 m short of the entry at t ~ 20 s (s = 73 m) and stays there with `brake_flag = 1` until the 240 s time limit (or the 180 s `blocked` monitor). It never creeps and never goes.
- The merging actor does not take part: `cross_stream` is an open-loop scripted stream (`sim/litesim/actors.py`); it never reacts to the ego. So the plan's hypothesis "both yield, symmetric wait" is wrong for this family. This is a one-sided gap-acceptance failure.
- The commit rule is `intersection_gap = cross_ttc - clear >= 1.0 s` (`features/extractor.py`), with `clear = (cross_dist_conflict + length + 2) / max(vx, 2)`. At standstill the bumper is ~7 m from the conflict point, so clear = (7 + 4.7 + 2) / 2 = 6.9 s: the ego needs the next cross car >= 7.9 s away. The car ahead of the ego is a merged two-lane stream (gap_min 2.5 s, gap_mean 4.15 s per lane); gaps that large recur every ~100 s by design (scenarios.md section 3).
- Offline on the four traces, while the ego stood still: next-car ttc >= 7 s in 1 of 4 traces, for 0.5 s; ttc >= 3.5 s (a window long enough for a launch from rest) occurs 10-28 times per 200 s.
- `clear` models the ego crossing at a constant 2 m/s from rest. A real launch from rest at a = 2 m/s^2 covers the 13.7 m in sqrt(2 * 13.7 / 2) = 3.7 s, not 6.9 s. The extractor feeds the policy (expert imitation) and `_junction_stop` in `stack.py` (`gap < 1.0` or `alpha_v < 0.3` -> hold the line), so the over-conservative clear time is what holds the car.

## Hypothesis

The failures come from the gap-acceptance clear-time model (constant 2 m/s from rest) being ~2x too long, so the accepted-gap window is ~100 s apart. A launch-kinematics clear time in the stack (not the policy) turns the ~10-28 usable windows per 200 s into go decisions.

Disproved if: (a) with the stack override the pass count on training seeds 0-49 does not rise, or (b) the launch is accepted but the ego does not clear the conflict point before the accepted car arrives (at-fault or any collision rises above 0), or (c) a dev-seed failure remains with a usable window (ttc >= need) logged while the ego was held.

## Fix (see the commit)

`AutonomyStack(gap_accept_a=...)`, default None = off, route mode with `junction_yield`: while the ego is before a junction it must yield at and the cross car is visible, the stack computes its own clear time from the current speed with a launch acceleration `gap_accept_a` over `cross_dist_conflict + length + 2`, and commits (latched until the ego is past the junction, then released) when `cross_ttc - t_clear >= gap_accept_margin`. While committed the stack replaces the policy's action by alpha_v = 1, brake = 0 and does not hold the line. No timeout tie-break: the other party never yields here, so a timeout would only add risk.

## What changed after the first implementation (two corrections found on the way)

1. First version tested only the soonest cross car. The turn crosses a second lane further along (conflict 6.65 m vs 3.15 m from the bumper), and the launch collided with a southbound car (training seed 3, a = 1.5). The test now covers every crossing car at its own conflict point (`FeatureExtractor.crossings`; `_crossing` is unchanged in behaviour).
2. The first version also fired on a moving ego far from the line (nominal dev seeds 50015 and 50021: 2 at-fault). The test now runs only while waiting at the line: speed < 1 m/s and the junction entry <= 10 m ahead (GAP_WAIT_V, GAP_WAIT_M).

The real launch is slower than the nominal a: the ego reaches the first conflict point about 4 s after the go (effective ~0.85 m/s^2 including the brake release and the MPC ramp), so the usable `gap_accept_a` is a "calibrated" 1.35 for the model sqrt(v^2 + 2 a d), not the car's peak acceleration.

## Parameter, chosen on TRAINING seeds 0-49 (merge_deadlock, shipped policy, 0 at-fault unless noted)

off: 3 (dev: 8/50); a = 0.9: 16, 1.0: 21, 1.1: 25, 1.25: 31, **1.35: 37 (chosen: the largest value with 0 at-fault)**, 1.4: 36 (1 at-fault), 1.5: 42 (1 at-fault), 2.0: 45 (2 at-fault). Nominal training seeds 0-49 with 1.35: 50/50. No dev seed was used to choose it.

## Results, dev seeds 50000-50049 (shipped policy, route planner, supervisor + AEB)

| family | before | after | note |
|---|---|---|---|
| merge_deadlock | 8/50, 0 at-fault | 36/50, 0 at-fault | the 14 remaining failures are all blocked at 192 s: no gap long enough under a = 1.35 in 180 s (min TTC 0.5-2.2 s, no collision) |
| nominal | 50/50 | 50/50 | |
| lead_hard_brake | 50/50 | 50/50 | |
| unprotected_left | 33/50 | 48/50 | not targeted; the same stack gap test applies to the oncoming stream |
| wet_curve | 50/50 | 50/50 | |
| friction_drop | 48/50 | 48/50 | |

0 at-fault everywhere; every seed that passed before still passes (merge_deadlock regressions: none).

Test that disproves the hypothesis (run, not disproved): on the training seeds the pass count rose from the off value to 37/50 at the same stack; at 0 at-fault. Not covered: the wider claim that a lower threshold alone would reach the plan's bar; a >= 0.8 pass rate needs a launch faster than the MPC ramp allows (not changed here, MPC and policy untouched).

Media (untracked): `runs/videos/x7_l1_3/{before,after}/{50001,50004,50000}/evidence/merge_deadlock_l4_<seed>/` with `video/L1.mp4, L5.mp4, L6.mp4`, `frames/`, `plots/`, `metrics.json`. Seeds: 50001 worst (fails before and after), 50004 typical (fixed), 50000 fixed.
