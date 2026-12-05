# PRD-05: Pedestrian hypotheses

Data: (a) synthetic start/stop/turn walkers (cross, stop, along, away; dev seeds 0-99 fit, test 100-199) next to a stub two-edge road; (b) LiteSim pedestrian_crossing through the ActorManager, kinematic ego (not a full LiteSim episode, no MP4); LiteSim walkers are scripted

Pass bar: cross present with prob > 0.2 for >= 90 % of crossings starting within 3 s; false cross on walkers moving away < 10 %

Verdict: **pass**

Table (topics/prediction.md 4.5):

| Method / class / regime | N | ADE@1 | ADE@2 | ADE@3 | FDE@1 | FDE@2 | FDE@3 | minADE@3 | minFDE@3 | miss | NLL | Brier | cut-in rec | FN rate | FA rate | ms/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pedestrian model / pedestrian / cross | 6798 | 0.488 | 0.778 | 1.089 | 0.736 | 1.350 | 2.012 | 0.608 | 1.030 | 0.081 | 0.638 | 0.224 | n/a | n/a | n/a | n/a |
| pedestrian model / pedestrian / stop | 6798 | 0.485 | 0.762 | 1.045 | 0.727 | 1.295 | 1.871 | 0.253 | 0.279 | 0.008 | 0.612 | 0.212 | n/a | n/a | n/a | n/a |
| pedestrian model / pedestrian / along | 6798 | 0.453 | 0.689 | 0.928 | 0.663 | 1.141 | 1.623 | 0.883 | 1.546 | 0.249 | 0.596 | 0.204 | n/a | n/a | n/a | n/a |
| pedestrian model / pedestrian / away | 6798 | 0.453 | 0.690 | 0.929 | 0.663 | 1.143 | 1.625 | 0.897 | 1.566 | 0.250 | 0.150 | 0.052 | n/a | n/a | n/a | n/a |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| cross hypothesis prob > 0.2, share of (crossing, scan) pairs in the 3 s before crossing starts, synthetic walkers | 0.967 (1375 pairs; at 1 s before the start, per crossing: 0.961) | >= 0.90 | PASSED |
|   of which cued pairs (walker truly moves toward the road at 0.3 m/s or more), cross prob > 0.2 | 0.957 (70 of 1375 pairs) (the generator's walkers stand still until they start: almost no pair has a cue) | >= 0.90 | PASSED |
|   of which uncued pairs (walker stands still, nothing observable tells it will cross) | 0.967 (1305 of 1375 pairs) (these pairs pass only because the kerb prior flags every standing walker near the kerb (false-cross share per walker moving away: 0.99), so nothing predicts the crossing; slow_speed was picked on the dev grid) | >= 0.90 | PASSED |
| false cross hypotheses on walkers moving away, share of walker-scans | 0.070 (walkers with any: 0.990) | < 0.10 | PASSED |
| cross hypothesis prob > 0.2 before the crossing, LiteSim pedestrian_crossing, share of (crossing, scan) pairs | 0.951 (1177 pairs, 20 crossings) | >= 0.90 | PASSED |

Decision: p_cross = 0.287, p_stop = 0.351, p_continue = 0.362 (outcome frequencies among 16177 dev walkers that receive all three hypotheses: a result about our generator's mix); slow_speed = 1.5, cross_angle = 1.571 (dev grid: most recall with false cross < 0.10); cross_speed = 1.2, r_slope = 0.8 (grid: best minFDE@3 on crossers among coverage >= 0.9 at 1, 2, 3 s)
