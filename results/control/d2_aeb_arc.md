# D2: AEB arc limit

Setup: 20 tight-curve cases (R 15/25/40 m x lateral accel 4/6/8 m/s2 x car at 0.4-1.3 of the full-brake distance, only
those whose near edge lies beyond 0.55 rad; left and right curves = 40 episodes) driven closed loop in LiteSim by the
route stack planning blind, AEB brake on ground truth. 16 of the 40 are unavoidable (the oracle, full brake from tick 0 on
perfect information, still hits). False triggers: nominal seeds 0-49 (as A10, sigma 0.3 m noise), all limits in one pass.

Criterion (fixed before running): 0 missed unavoidable AND 0 false triggers. Missed = never engaged, or impact more than
1 m/s above the oracle's. Disclosed: the first draft ("impact above half the no-brake speed") was replaced before any
choice, because it counted engagement on tick 1 as a miss; the first case grid had no unavoidable case (the oracle
steered straight off the arc) and was fixed to keep the steering. Several passing methods: the median.

| path | missed unavoidable (of 16) | hit although avoidable (of 24) | false-trigger seeds | pass |
|---|---|---|---|---|
| arc 0.3 rad | 10 | 20 | none | no |
| arc 0.5 rad (shipped) | 8 | 18 | none | no |
| arc 0.8 rad | 2 | 10 | none | no |
| arc 1.2 rad | 0 | 4 | 25 | no |
| arc none (quarter circle) | 2 | 4 | 25 | no |
| route centreline (`objects_from_route`) | 0 | 4 | none | yes |

No arc limit meets both: 1.2 rad catches every threat but trips seed 25 (the far crossing car on the extrapolated arc),
0.5 rad misses 8 of 16. So the arc approach is wrong; the path is now the route centreline at the ego's lateral offset
(range = arc length along the route, lateral = offset from the path, `aeb(..., delta=0)`). A first version of the adapter
false-triggered on seeds 4, 5, 17, 43, 45, 48: cars past the route end project onto its last point, and a route that
revisits a point projects the ego onto the wrong pass. Fixed with the stack's `route_s` as hint and an end-clamp
rejection, each with a test; the table row is the fixed version. Limit: the path is the route, not the planned
trajectory; upgrade when AEB runs behind the frenet planner's swerves.

Media (untracked): runs/videos/d2/{route_worst,route_typical,arc0.5_worst_miss}/ (video.mp4, start/critical/end.png, plots.png).
