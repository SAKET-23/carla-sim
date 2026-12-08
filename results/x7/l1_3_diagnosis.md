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

## Fix (first commit; superseded in detail by the review round below)

`AutonomyStack(gap_accept_a=...)`, default None = off, route mode with `junction_yield`: the stack tests the launch against the crossing cars itself and, on a pass, latches a go that lifts the junction hold and overrides the policy's stop. No timeout tie-break: the other party never yields here, so a timeout would only add risk.

## Review round (second commit): what changed and the honest numbers

Safety review findings and the fixes in `stack.py::_gap_accept`:

1. Latch carry-over: the go now lapses when the nose passes `_go_until` = nose at the latch + furthest conflict distance + length + 2 m (also cleared on reset), not when `dist_to_junction` becomes inf. A second junction within 100 m is re-tested (test `test_latch_lapses_after_the_last_conflict_point...`).
2. Re-test and scope: the test runs every tick while the ego is waiting at the line (v < 1 m/s, entry <= 10 m ahead); a go that stops passing is withdrawn while the ego is still before the line (`test_go_is_withdrawn_when_a_car_appears...`); it is committed once the ego moves faster than 1 m/s or is past the entry. No go when a lead car is in the clearing zone (gap < distance to the entry + zone), so a car queued behind a lead no longer matches.
3. Margin: the launch model is now the fit of 7 launches from rest on training seeds 0-11 (go time to position over 6 s, 23 m, rms 0.29 m): delay 0.25 s, then a = 1.45 m/s^2 (per-launch fits 1.40-1.45, delay 0.15-0.25). The first commit's a = 1.35 with no delay was therefore close on the acceleration but missed the 0.25 s delay; and the car's centre, not its front, was used. Now the test is `ttc - (L/2)/v_car - delay - t_launch(d) >= 1.0 s`, i.e. a real 1.0 s margin to the cross car's FRONT. `gap_accept_a = 1.45` is the fit, not a tuned value; the margin stays 1.0 s.
4. No gap acceptance at a red/yellow light or an unserved stop sign (`stop_s` of the light/sign, or light state RED/YELLOW).
5. A pedestrian in or near the zone (existing `_pedestrian_distance`, entering or standing near the lane edge, within the entry + zone) keeps the policy's stop. `gap_accept_a` now requires `occlusion_cap` (ValueError in the constructor); the runner's `--no-occlusion-cap` also drops the flag.

Training seeds 0-49, merge_deadlock, shipped policy, 0 at-fault in all rows: off 3/50; a = 1.3: 18; a = 1.45 (fit): 22/50. Nominal training seeds: 50/50. The first commit's 37/50 came from a model whose margin was partly spent; 22/50 is the honest number with a real 1.0 s margin.

## Results, dev seeds 50000-50049, whole `configs/eval/x7_scenarios.yaml` plus merge_deadlock, nominal, wet_curve (flag off vs on, 1042 episodes each, shipped policy, LiteSim)

| family / mode | n | before pass (at-fault) | after pass (at-fault) |
|---|---|---|---|
| merge_deadlock l4 | 50 | 8 (0) | 28 (0) |
| unprotected_left l4 | 50 | 33 (0) | 43 (0) |
| nominal l4 | 50 | 50 (0) | 50 (0) |
| wet_curve l4 | 50 | 50 (0) | 50 (0) |
| friction_drop l4 | 50 | 48 (0) | 48 (0) |
| lead_hard_brake l4 | 50 | 50 (0) | 50 (0) |
| cut_in l4 | 50 | 50 (0) | 50 (0) |
| stopped_vehicle l4 | 50 | 50 (0) | 50 (0) |
| construction_bypass l4 | 50 | 36 (0) | 36 (0) |
| occluded_pedestrian l4 | 50 | 44 (1) | 44 (1) |
| night_fog l4 / l3 | 50 / 50 | 34 (1) / 34 (1) | 34 (1) / 34 (1) |
| sensor_failure l4 / l3 | 50 / 50 | 0 (0) / 0 (0) | 0 (0) / 0 (0) |
| gnss_denied_tunnel l4 / l3 | 50 / 50 | 0 (0) / 0 (0) | 0 (0) / 0 (0) |
| highway_merge l4 | 50 | 0 (0) | 0 (0) |
| fault matrix on nominal, l4 / l3 | 96 / 96 | 0 (0) / 0 (0) | 0 (0) / 0 (0) |

No job that passed with the flag off fails with it on (0 regressions across all 1042). Total at-fault: 3 before, 3 after, the same episodes (occluded_pedestrian 1, night_fog l4 1, night_fog l3 1): they exist with the flag off, so "0 at-fault everywhere" is not reachable by this change; none is new. Rows with 0 pass before and after (sensor_failure, gnss_denied_tunnel, highway_merge, the fault matrix) are families LiteSim cannot score (6 sensor_failure and 48 fault-matrix episodes raise `cam_conf_min is null (calibrate in B2)` on both sides; they ran in the driver as errors, counted as not passed); they are identical on both sides and they are CARLA pod rows.

Remaining merge_deadlock failures (22): all blocked, no collision; gaps that satisfy a real 1.0 s front margin are rarer than at the first commit's looser model.

Media (untracked): `runs/videos/x7_l1_3/{before,after}/{50001,50004,50007}/evidence/merge_deadlock_l4_<seed>/video/{L1,L5,L6}.mp4` plus `plots/`, `frames/`, `metrics.json`. 50001 worst (fails both), 50004 typical (fixed, 156 s), 50007 fixed (34 s).

## Round 3 (third commit)

Fixes: the front margin uses the crossing vehicle's own length (`crossings()` returns it); the go keeps being re-tested while the ego can still stop clear of the cross car's swept edge (0.3 s lag * v + v^2 / (2 * 1.45) + 0.7 m < distance to the entry); a vehicle standing in the zone blocks the go; the launch delay counts down from the go (no accept-withdraw stutter); flag-off `_crossing` keeps the first-found tie-break (`min(key=ttc)`). A first version of the re-test (stoppable by comfort decel only) withdrew the go at 1.5 m/s, 1.7 m from the entry; the ego stopped with its nose in the swept edge and was hit (unprotected_left 50039, 1 at-fault). The stop model above fixes it (that seed commits instead; 0 at-fault).

Dev seeds 50000-50049, flag off -> on: merge_deadlock 8 -> 31/50 (0 at-fault), unprotected_left 33 -> 47/50 (0), nominal 50 -> 50 (0), occluded_pedestrian 44 -> 44 (1 -> 1, the same pre-existing episode).

## Round 4

HIGH: a go withdrawn close to the entry could leave no stop line (`_junction_stop` holds only if v < 0.5 or v^2/6 < dist - 2), so a creeping policy rolled into the swept edge. A withdrawal now stores a hold line (the junction line JUNCTION_STOP_M before the entry when the ego can stop there, else 0.7 m before the entry), kept until the next go or the entry is passed. A first version always used 0.7 m: it stopped the ego ON the swept edge and a cross car hit it (unprotected_left 50004, a regression vs flag-off); the junction line fixes it. LOW: hysteresis (a committed go is withdrawn only below 0.8 s; acceptance stays 1.0 s; no withdrawal within 0.5 s of the go), oriented footprint for `_stopped_in_zone`, observed-motion delay (full 0.25 s while v < 0.3 m/s).

Dev seeds 50000-50049, flag on (flag off in brackets): merge_deadlock 31 (8), unprotected_left 47 (33), nominal 50 (50), occluded_pedestrian 44 (44, 1 at-fault both), lead_hard_brake 50 (50), cut_in 50 (50); 0 at-fault other than the pre-existing occluded_pedestrian 50000; no regression vs flag-off.

## Round 5 (simplified)

Removed the fallback hold line. A go can be withdrawn only while the normal 2 m junction line is reachable (0.3 s * v + v^2 / (2 * 1.45) < distance - 2 m); the stack then simply stops holding the ego the way it does before any go. Past that the go is committed, so the decision just before it needs the full 1.0 s margin (0.8 s hysteresis only with room left). A held ego is re-tested every tick and an empty junction (no crossing car in range) releases it. The 0.5 s no-withdraw window is gone; the launch delay counts down for 0.5 s after the go and an ego still not moving then gets it back in full. `_stopped_in_zone` samples the yawed rectangle every 0.5 m along its length (a crosswise 12 m bus blocks).

Dev seeds 50000-50049, flag on (flag off): merge_deadlock 31 (8), unprotected_left 47 (33), nominal 50 (50), occluded_pedestrian 44 (44; 1 at-fault both), lead_hard_brake 50 (50), cut_in 50 (50). No regression, 0 new at-fault.
