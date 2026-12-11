# CARLA runs of 2026-12-11 (dev seeds)

One pod (RTX A5000, CPU quota 7.65 cores), CARLA 0.9.16, base policy + NMPC + safety layer unless stated. Every run is in [`runs.csv`](runs.csv) (120 rows, none removed). Videos are kept outside the repo; two are in the top-level README.

## 1. Planning manoeuvres (route set `maneuver`, seeds 9970-9974, `infra/runpod/x1/maneuvers.sh`)

Traffic comes in a stream with one guaranteed 9-12 s gap. Pass = route complete, no infraction.

| Manoeuvre | Passed | Min time-to-collision (s) | Min time headway (s) | Status |
|---|---|---|---|---|
| Merge into a traffic stream (Town03 junction, `--junction-gap`) | 5/5 | 1.20-2.69 | 1.85-5.98 | **PASSED** |
| Unprotected left turn (Town05, `--junction-gap`) | 5/5 | 1.81-9.50 | 16.0-17.9 (3 seeds; none ahead on 2) | **PASSED**, with two limits below |
| Highway lane change (Town04, traffic in all lanes at 25-29 m/s) | 0/4, seed 9973 no result | 10 (no car in the ego path) | 0.93-2.45 | **FAILED** |

- Left turn limits: the stream crosses the ego path from the side (135.4 deg, just outside the 135 deg crossing filter), so this is not yet an oncoming-traffic turn. The recorded run crashed the CARLA server twice, so there is no video.
- Lane change: the car never starts a lane change. It stays about 4.3 m (one lane) beside its route with zero lateral command, slows to a stop and times out at 18-54 % of the route. The run used the plain route follower (`--planner route`); no lane-change decision was active. No collision. Seed 9973 crashed twice at spawn and has no result.

## 2. A4 confirmation 2 (seeds 9990-10019): FAILED

Scored as pre-registered; design, rule and full table in [`../transfer/a4_confirm_design.md`](../transfer/a4_confirm_design.md) section 7. Edited 0/30, base 7/30, random edit 13/30 on the stability criterion.

## 3. Controller timing under four sensor loads (C4, `infra/runpod/x1/c4_sensors.sh`, run alone on the pod)

| Sensor load | Ticks | Solve p50 ms | Solve p99 ms | Tick wall p99 ms | Fallback | Throttled periods | Throttled ms |
|---|---|---|---|---|---|---|---|
| none | 4225 | 11.7 | 25.2 | 68.7 | 0.0 % | 5 | 1,970 |
| cameras | 4974 | 25.1 | 47.4 | 198.5 | 0.0 % | 13 | 9,221 |
| lidar + radar | 8126 | 25.6 | 78.8 | 214.8 | 0.0 % | 9,478 | 5,652,596 |
| full rig | 4978 | 25.3 | 50.6 | 251.3 | 0.0 % | 5,194 | 3,403,653 |

**FAILED** against the 20 ms solve bar on this pod, with every load including none (earlier pods: 5.0-5.9 ms with no sensors). With LiDAR the container hits its CPU quota (thousands of throttled periods), so the solver is starved rather than slow; the tick misses 50 ms with any sensor on.

## 4. Standstill hold and fallback accounting (C5; lead_hard_brake and stopped_vehicle, seeds 9950-9954)

All 10 runs time out with no collision: the scenario ends behind an obstacle that never moves (see [`../drive_diagnosis.md`](../drive_diagnosis.md)). Waiting at standstill is now logged as `hold` (77-85 % of ticks in 8 runs) and not as a solver fallback; real fallbacks are 0.00-0.75 % of ticks.

## 5. Crossing-collision reruns after the "stop short or clear" rule

| Route / seed | Before | After | Status |
|---|---|---|---|
| route 0 / 9950 | collision | complete, driving score 100 | **PASSED** |
| route 4 / 9907 | collision | no collision, timeout at 95.5 % | **FAILED** |
| route 4 / 9954 | collision | collision at 68 % | **FAILED** |
| route 8 / 9900 | timeout | timeout at 10 % | **FAILED** |

## 6. Wet-zone harness

- `static.trigger.friction` box in place of `apply_physics_control`: max speed drop at zone entry 0.04 m/s (was a reset to 0), measured grip 0.322 g (`scripts/wet_zone_check.py`): **PASSED**.
- `friction_drop` route: the trigger never changes the ego's grip although the ego is inside the box (read-back stays 3.5). Giving the ego its own tyre config did not fix it. **Blocked, cause unknown**; the wet curve is not affected.
