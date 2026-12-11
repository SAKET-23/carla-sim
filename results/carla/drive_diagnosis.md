# CARLA drive diagnosis (2026-12-11 traces, task F5)

Source: `~/carla-evidence/2026-12-11/{nmpc_carla, pod1_results/a1b, pod2_results/a1b, aeb_rerun}` (read only).
Every number below was read from `trace.npz` / `metrics.json` of the run named; **trace** = read directly, **inferred** = my reading.
Run ids are the directory names minus the `20261211T` prefix. a1b runs are `r<route>/<seed>`: r0..r9 are the ten town routes,
seeds 9900-9909; seeds 9901/9902/9906/9908 carry no traffic and always passed.
Counts: the a1b directories hold 99 runs, not 97; of those 8 are timeouts (not 7) and 2 are collisions. One timeout (r3/9904)
has route_completion 1.0 (s = 486 of 487 m at the limit).

## Cause groups (summary)

| group | runs | mechanism | fault |
|---|---|---|---|
| G1 time limit shorter than the cruise time | cut_in x5, lead_hard_brake 9950/9951, friction_drop x5 (with G3) = 12 | synthetic limit (60 s, or route-length based) on a 509-562 m town route at 8.33 m/s | (b) |
| G2 end state is a standing obstacle by design | lead_hard_brake 9952-9954, stopped_vehicle x5, merge_deadlock 9951 = 9 | ego waits behind a car that never moves / for a gap that recurs every ~105 s; family pass rule is not completion | (b) |
| G3 speed reset to 0 at friction-zone edges | friction_drop x5 (contributes 2-5 s each) | known CARLA `apply_physics_control` bug, fixed on another branch | harness, not ours here |
| G4 held at a junction by a dense cross stream | a1b timeouts x8 | policy brake flag + gap test against a stream with 3-8 s headways that the harness drives without yielding; stream conflict point 14-45 m beyond the stop line | (b) mostly, (a) for the hold position; some (c) |
| G5 braking inside the crossing lane / late braking | collisions x4 (nominal 9950, 9954, a1b r4/9907, r8/9900); all 4 `aeb_rerun` cases are the same runs again | MPC obstacle rows brake at the limit (-4.5 m/s2) only ~1 s before the crossing car, after the ego can no longer stop short; the ego stops with its nose in the lane and is hit | (a) |
| G5b crossing car not seen as crossing | a1b r4/9907 (adds to G5) | the harness cross-stream car's reported yaw flips 180 deg against its velocity; `FeatureExtractor.crossings` compares yaw with the route heading and drops it as "same direction" | (a) robustness, (b) harness |

## One row per failing run

| run | family / route | seed | failure | time (s) | cause | evidence (trace unless marked inferred) |
|---|---|---|---|---|---|---|
| 015531Z_nominal_9950 | nominal (nmpc) | 9950 | collision_vehicle | 85.65 | G5 | ego 7.0 m/s at 84.4 s, car 2026 9.1 m/s crossing from the left, 16 m lateral/9 m ahead; obstacle rows active from 84.4 (obs 23-30, slack_o 2.6-4.9), ax -4.5 from 84.85; ego v=0 at 85.65 with car 3.2 m away and 1.1 m ahead of the CG (nose in its lane); aeb=0 all along; light green until 84.2, yellow 84.7 |
| 015939Z_nominal_9954 | nominal (nmpc) | 9954 | collision_vehicle | 40.70 | G5 | car 2021 at 10.6 m/s from the right, 14 m lateral at 39.7 s (ttc 1.3); obstacle rows from 39.5, ax -4.5 from 40.45; ego 5.9 m/s at impact; ego light green for 6 s before (light=1 from 34.7 s), the car crosses through it; aeb=0 |
| 020249Z_cut_in_9950 | cut_in | 9950 | timeout (comp 0.47) | 60 | G1 + slow cutter + red | route 548 m, limit 8.33 m/s, min 65.8 s > 60 s; ego follows the cutter (lead 5.4 m, 3.6 m/s) at 5 s; red-light stop at s=239 50-58 s |
| 020316Z_cut_in_9951 | cut_in | 9951 | timeout (0.46) | 60 | G1 + red | min 67.5 s > 60 s; v<3 for 25.8 s, 13.2 s of red/yellow; red-light stop at s=240, 50.5-55.8 s (thr 0.13, v 0, light=3) |
| 020309Z_cut_in_9952 | cut_in | 9952 | timeout (0.67) | 60 | G1 + red | min 64.7 s; v<3 for 13.0 s, red 13.2 s; stop at s=321 47-52 s at a red |
| 020336Z_cut_in_9953 | cut_in | 9953 | timeout (0.93) | 60 | G1 | min 63.6 s; v<3 for 0.1 s; mean speed 8.16 m/s: pure cruise, ends 33 m short |
| 020329Z_cut_in_9954 | cut_in | 9954 | timeout (0.98) | 60 | G1 | min 61.1 s; v<3 for 0.1 s; mean 8.26 m/s; ends 10 m short |
| 020413Z_friction_drop_9950 | friction_drop | 9950 | timeout (0.74) | 77.6 | G3 + G1 | resets at 13.65 s (4.6 m/s to 0, s=107, mu 0.30) and 39.7 s (8.4 to 0, s=231, mu 1.0); first one followed by 11 s below 3 m/s (alpha_v 0.36, policy slowing for mu); ideal 65.8 s, limit slack 11.8 s, time lost vs cruise 31.6 s (red 10.1 s) |
| 020431Z_friction_drop_9951 | friction_drop | 9951 | timeout (0.69) | 75.0 | G3 + G1 + unexplained | resets at 13.6 s (s=107) and 37.85 s (s=212); a third fall 6.1 to 0 m/s in 0.4 s at 43.1-43.5 s (s=232-234, brake <=0.3) that no control explains; 44-56 s stopped at a red (s=239, light 3, stop 2.3-3.2 m); slack 7.5 s |
| 020436Z_friction_drop_9952 | friction_drop | 9952 | timeout (0.80) | 68.7 | G3 + G1 | resets 11.75 s (s=107, 8.3 to 0) and 21.85 s (s=169), each 2.0-2.1 s to regain 3 m/s; ideal 64.8 s, slack 3.9 s, red 4.4 s: two resets (~4.9 s by v/2a) alone exceed the slack |
| 020455Z_friction_drop_9953 | friction_drop | 9953 | timeout (0.90) | 73.9 | G3 + G1 | resets 11.45 s (s=107) and 26.1 s (s=205), 2.0-2.2 s each; slack 10.3 s, red 5.6 s, start from rest |
| 020504Z_friction_drop_9954 | friction_drop | 9954 | timeout (0.90) | 71.7 | G3 + G1 | resets 11.3 s (s=104) and 24.25 s (s=190), 2.1 s each; slack 10.5 s, red 4.8 s |
| 020525Z_lead_hard_brake_9950 | lead_hard_brake | 9950 | timeout (0.61) | 60 | G1 | lead leaves the lane (lead 80 m from 18 s); min 65.8 s > 60 s; red stops |
| 020531Z_lead_hard_brake_9951 | lead_hard_brake | 9951 | timeout (0.60) | 60 | G1 | same route, min 67.5 s > 60 s |
| 020555Z_lead_hard_brake_9952 | lead_hard_brake | 9952 | timeout (0.08), deadlock | 60 | G2 | lead stopped 5.5 m ahead (lead_dist 1.8 m bumper gap) from ~14 s to the end, v=0, alpha_v 0.05; fallback level 3 for part of the time (fb 307 ticks); CARLA lead has brake_to 0 and no `brake_hold`, so it never recovers |
| 020600Z_lead_hard_brake_9953 | lead_hard_brake | 9953 | timeout (0.07), deadlock | 60 | G2 | as 9952 |
| 020621Z_lead_hard_brake_9954 | lead_hard_brake | 9954 | timeout (0.10), deadlock | 60 | G2 | as 9952 |
| 020644Z_merge_deadlock_9951 | merge_deadlock | 9951 | timeout (0.66), deadlock | 56.1 | G2 | ego stops at s=71 from 13 s with brake_flag=1, alpha_v=0 for 43 s; cross stream at 0.3-11 m ahead of conflict, no gap; family says gaps over 5 s recur about every 105 s but the limit here is 56.1 s (route 109 m/(0.5 v) + slack, inferred from the config) |
| 020704Z..020811Z_stopped_vehicle_9950..9954 | stopped_vehicle | 9950-9954 | timeout (0.12-0.15), deadlock | 60 | G2 | parked car 2.1-2.7 m ahead of the nose from ~16 s, v=0, alpha_v 0.08-0.10, obstacle rows active; the route planner cannot pass it (family pass rule: no collision, gap >= 3 m, |y| < 0.2 m when blocked) |
| a1b r0 023501Z_nominal_9905 | nominal r0 | 9905 | timeout (0.75) | 148.7 | G4 | stopped 67.5 s of 148.7: 54.1 s with a crossing car in view (23.4 s of them with the ego light green), 6.2 s at red, 7.1 s other; longest hold 24.5-83.6 s at s=102-103: cross cars at 8.5 m/s every 3.6-8.0 s through x~101 (the ego waits at x=146, 5 m before the stop line; stream conflict ~44 m beyond), brake_flag toggling per tick (55 flips), alpha_v median 0.28; released at 85 s when no car was in the 10 s horizon, crossed x=101 at ~104 s between cars 2041 (101.6 s) and 2043 (106.6 s) |
| a1b r0 023501Z_nominal_9909 | nominal r0 | 9909 | timeout (0.52) | 148.7 | G4 | stopped 104 s: 80.7 s with a car in view (11.1 s on green), 20.1 s red; holds at s=197-200, 31+22+36 s, cars at 15-16 m ahead at 8-9.7 m/s, brake_flag 80-88 % |
| a1b r3 022629Z_nominal_9904 | nominal r3 | 9904 | timeout (comp 486/487 m) | 146.9 | G4 | stopped 55.8 s: 33.9 s with a car in view (14.2 s on green), 15.0 s red; holds at s=238-240 (13+5+6+17 s); passing seeds of r3 take 78-104 s |
| a1b r4 022831Z_nominal_9905 | nominal r4 | 9905 | timeout (0.32) | 106.3 | G4 | one hold 22.5-106.3 s (84 s) at s=102: brake_flag 100 % (1 flip in 1678 ticks), alpha_v 0.21, cars creeping at 0.4-3.1 m/s and others at 8.5 m/s at 44-48 m ahead within 6 m laterally; light green 34.6 s of the hold; never released |
| a1b r4 023408Z_nominal_9909 | nominal r4 | 9909 | timeout (0.53) | 106.3 | G4 | holds 7+26+38+11 s at s=168-170; cross cars at 8.2-26 m, 9.7 m/s; 72.4 s with a car in view (30.8 s on green) |
| a1b r5 022908Z_nominal_9905 | nominal r5 | 9905 | timeout (0.98) | 135.1 | G4 mixed | stopped 40.4 s: red 18.7 s, car in view 11.8 s, lead 12.1 s; passing seeds take 90 s; ends 7 m short |
| a1b r5 023158Z_nominal_9907 | nominal r5 | 9907 | timeout (0.94) | 135.1 | G4 | stopped 46.2 s: 28.8 s with a car in view (8.9 s on green; hold 70-101 s at s=279-280, cars at 2.6-12 m), red 13.3 s |
| a1b r6 022844Z_nominal_9904 | nominal r6 | 9904 | timeout (0.90) | 125.5 | G4 | stopped 62.2 s: 57.1 s with a car in view (23.9 s on green), holds 30+27 s at s=248 |
| a1b r4 023118Z_nominal_9907 | nominal r4 | 9907 | collision_vehicle (0.93) | 81.85 | G5 + G5b | see G5 section |
| a1b r8 020928Z_nominal_9900 | nominal r8 | 9900 | collision_vehicle (0.15) | 9.90 | G5 | see G5 section |
| aeb_rerun x4 (nominal 9900, 9907, 9950, 9954; branch aeb-crossing 180531e) | | | collision_vehicle | 10.0 / 92.15 / 92.75 / 61.8 | G5, AEB made it a stationary hit | AEB engaged at 8.35 / 80.05 / 84.25 / 39.65 s (ego 6.0 / 5.1 / 6.9 / 7.4 m/s), then held the brake; the ego was at v=0 and a later car hit it (4.2-4.5 m centre distance, 7.9-10.6 m/s): 1.6, 12.1, 8.5, 22.2 s after AEB started |

## G1, G2, G3: time limits and end states (route / scenario definition)

Trace: every synthetic family in the nmpc_carla set runs on the same CARLA route (start (228, 2)); the length depends on the seed:
509, 530, 539, 548, 562 m at a limit of 8.33 m/s, so the fastest conceivable drive takes 61.1, 63.6, 64.7, 65.8, 67.5 s.
`configs/scenarios/{cut_in,lead_hard_brake,stopped_vehicle}.yaml` give `time_limit: 60.0` for a 220-400 m synthetic route
(read from the config). All 5 cut_in seeds are impossible to complete in 60 s, even with no cutter and no signal; 9953 and 9954
ran at 8.16 and 8.26 m/s mean with 0.1 s below 3 m/s and ended at 0.93 and 0.98. This is (b): the limit was written for the
LiteSim route and not rescaled to the CARLA route. Proposed route fix (not applied; scenario configs for the seeds already
run stay as they are): derive the limit from the CARLA route, like `friction_drop` and `time_limit_speed` already do
(`route.length / (0.5 v) + slack`), for cut_in, lead_hard_brake, stopped_vehicle.

lead_hard_brake 9952-9954 and stopped_vehicle x5 end with the ego standing behind a car that does not move (ego v=0,
alpha_v 0.05-0.10, lead gap 1.8-2.7 m, obstacle rows active, mpc_status mostly 0, fallback level 3 only in 9952). The family
pass rules (`stopped_vehicle.pass_rule`: no collision, stop gap >= 3 m or clearance >= 1 m and return in 40 m) do not ask for
route completion, so a `timeout` infraction is the designed end state; counting it as a failure is a metric definition issue (b).
Note the stop gap in the traces is 1.8-2.7 m to the lead's centre/bumper features, close to the 3 m the blocked variant demands;
not checked against `outcome()` in detail. For the free-lane variant the route planner (`planner=route`) cannot overtake; that
needs the frenet planner (not diagnosed).

merge_deadlock 9951: held at the junction from 13 s with brake_flag 1 for 43 s; the stream is built so that a gap over 5 s
recurs every ~105 s (config comment), but the run ends at 56.1 s. (b).

G3 (known): in all 5 friction_drop traces the speed falls to exactly 0.0 in one tick at the zone entry (s=104-107; v 4.6-8.3 m/s
the tick before, brake 0, aeb 0, throttle unchanged) and again at the zone exit (s=169-231); regaining 3 m/s takes 2.0-2.2 s per
reset (11-13 s after the first reset in 9950/9951, where the policy also slows for mu, alpha_v 0.36-0.44). The same one-tick
fall appears in wet_curve_9950 (7.1 to 0 at s=107.6). So the reset explains part of every friction_drop timeout and, with
slack of only 3.9-11.8 s over a full-speed drive, all of 9952 (two resets about 4.9 s > 3.9 s slack); it does not alone explain
9950/9951 (policy slowing, red lights, a third unexplained fall in 9951). Not fixed here.

## G4: held at a junction by a dense cross stream (8 a1b timeouts)

Trace: the 8 timeouts are all seeds with traffic (9903-9905, 9907, 9909); the ten passing seeds of the same routes mostly have
no or few cross cars at the junction (r0: 9905 is the only seed with a cross stream at x~101; 30 car passages in 140 s). The
cross vehicles have ids >= 2000: the harness drives them by `set_target_velocity` every tick, without autopilot "so it never
yields" (`scenario_setup.py` line ~355, ECC-38) and places them on the straight line the LiteSim layout implies; they cross at
8.5-9.7 m/s with headways 3.6-8.0 s regardless of the ego's light (cross cars pass while the ego's light is green: 23.4 s of the
r0/9905 hold, 34.6 s in r4/9905). During the holds the policy output alternates (r0/9905: brake_flag toggles 55 times in 52 s,
alpha_v 0 / 1) or is constant (r4/9905: brake_flag 1 for 84 s). The ego stands 4-6 m before the stop line (`stop_dist` 2.3-5.4 m);
in r0/9905 and r4/9905 the cars cross about 44 m beyond it (positions from the trace), in the other runs 14-20 m.

What held it: the policy brake flag plus the stack's gap test: a launch needs the cross car's arrival time to exceed the time to
clear its conflict point (about 8 s for 44 m from rest at 1.45 m/s2) plus a margin; the stream offers gaps of at most 8.0 s, so the
test never passes until the stream thins (r0/9905: 85 s). What would release it: a gap of about 10 s, or moving up to the
junction line instead of waiting at the signal line (inferred: `_junction_stop` is active only inside `junction_range`, and the
brake flag at standstill makes `_finish` hold the brake). This is mostly (b) (a stream that never yields, tuned for a
conflict point 2 m after the entry, placed 14-45 m after a stop line) and for the hold position (a), but I did not change it:
the trace does not show what the policy would do from the junction line.

## G5: crossing collisions

Same pattern in all four (nominal 9950, 9954, a1b r4/9907, r8/9900), from the traces:
- The crossing car (ids 2026, 2021, 2029, 2002) is a harness cross-stream car: 9.1-10.6 m/s, perpendicular to the route,
  constant lateral velocity, ignoring the ego.
- `aeb` is 0 and fb_level 0 until the very last ticks in every run. The AEB looks only at objects in the swept path now.
- The brake comes from the MPC obstacle rows: `mpc_act_obs` 23-51, `slack_o` 2.3-6.0 (the rows are infeasible) and ax at the
  -4.5 m/s2 limit from 0.5-1.0 s before the car reaches the lane. The MPC horizon is 20 x 0.05 s = 1 s, so the rows appear only
  when the car is ~1.1-1.8 s away.
- By then the ego cannot stop short: at 84.4 s in 9950 v=7.0 m/s needs 5.4 m (+1.4 m of lag at 0.2 s) at 4.5 m/s2 while the
  lane edge is about 5.4 m ahead of the nose (inferred from obj_dx/dy). It brakes anyway, stops with the nose in the car's
  lane (9950: v=0 at 85.65 s, car 3.2 m away), or brakes from 5.6 to 3.6 m/s inside the lane (9907, 9900) and is hit
  on the flank/rear. Continuing would have been better in 9907 (ego rear needs about 0.95 s to clear, the car needs 1.1 s;
  inferred), and braking one second earlier would have stopped short in 9950 and 9954 (inferred from stopping distances).
- 9900: the car slows from 8.3 to 2 m/s over 6.2-9.2 s approaching the junction, then re-accelerates from 2 to 8 m/s in 0.6 s
  (9.15-9.5 s). The ego sees `cross_veh_dist` = 80 (no crossing car) from 6.2 s onward and accelerates to 6.3 m/s toward the lane.
  Who had right of way: the ego light was green (light=1) from 5.9 to 8.3 s; the trace has no light state for the other car.

Who is at fault: in 9954 the ego had a green for 6 s and a cross car passes through at 10.6 m/s; in 9900 the ego had green when it
started. The cross cars are scripted never to yield, so (c) applies, but in 9950 and 9954 braking early enough to stop short
was feasible (inferred), so a competent driver still avoids them. The ego's behaviour is (a). The AEB branch's mistake (the
`aeb-crossing` change holds the brake to standstill for any car whose lateral track touches the swept path, so with the ego
already in the lane the ego stops there; all 4 reruns collide while stationary) is the reason for the fix rule below.

## G5b: crossing car dropped by the feature extractor (a1b r4/9907)

Trace: car 2029 moves at -9.3 m/s along x (velocity direction 180 deg) the whole time. Until 76.15 s its reported yaw is 180 deg
(consistent). At 76.35-77.05 s it spins from 176 to -3 deg while its position barely changes and its velocity stays -9 m/s; from
77.05 s yaw is ~0-6 deg, anti-parallel to its motion. The feature `cross_veh_dist` was 56-61 m at 75.5-76 s and is 80 (no
crossing car) from 76.5 s, `intersection_gap` 10, the ego launches from rest at 76.9 s, 49 m from the car (5.3 s away) and is hit
at 81.85 s. 15-40 % of the moving-actor time in every traffic seed has yaw more than 120 deg off the velocity (all 99 traces
scanned; seeds with no traffic: 0 %), so this is common, not a one-off.
Mechanism (read from `FeatureExtractor.crossings`, matched by the trace): the extractor skips an object when
|yaw - route heading at its projection| <= 45 deg ("same direction"). The projection of a car 43 m to the side lands on the
route's final east-heading segment (heading 0 deg), and the flipped yaw reads 0 deg, so the car is classed as same-direction
traffic and dropped. With its yaw correct (180 deg) it was found. Fault: (a) for relying on yaw when velocity is available;
(b) for the harness car whose yaw spins (set_target_velocity on a physics body).

## Not explained

- friction_drop_9951, 43.1-43.5 s: speed 6.1 to 0 m/s in about 8 ticks at s=232-234 with brake <= 0.3 and no collision flag.
- Why the nominal junction conflict point is 44 m beyond the stop line in r0/9905 and r4/9905 (not read from the map).
- Whether the ego's green and the cross stream's own signal conflict in a1b; the trace carries only the ego's light.
- The exact time-limit rule of the CARLA runs for merge_deadlock (56.1 s), inferred.

## Fixes made (see commits)

1. Stop short or clear for crossing cars (G5): in `stack.py`.
2. Direction of a moving object from its velocity, not its yaw (G5b): in `features/extractor.py`.

Not fixed (no clear trace evidence for a safe change, or not in our code): G1/G2 (scenario definition, proposals above), G3 (other
branch), G4 (needs the CARLA run to judge a change of the hold position).
