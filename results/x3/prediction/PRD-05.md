# PRD-05: Pedestrian hypotheses

Data: (a) synthetic start/stop/turn walkers (cross, stop, along, away; dev seeds 0-99 fit, test 100-199) next to a stub two-edge road; (b) LiteSim pedestrian_crossing through the ActorManager, kinematic ego (not a full LiteSim episode, no MP4); LiteSim walkers are scripted

Pass bar: cross present with prob > 0.2 for >= 90 % of crossings starting within 3 s; false cross on walkers moving away < 10 %

Verdict: **fail**

Table (topics/prediction.md 4.5):

| Method / class / regime | N | ADE@1 | ADE@2 | ADE@3 | FDE@1 | FDE@2 | FDE@3 | minADE@3 | minFDE@3 | miss | NLL | Brier | cut-in rec | FN rate | FA rate | ms/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pedestrian model / pedestrian / cross | 6798 | 0.422 | 0.668 | 0.938 | 0.625 | 1.160 | 1.742 | 0.797 | 1.398 | 0.164 | 0.506 | 0.183 | n/a | n/a | n/a | n/a |
| pedestrian model / pedestrian / stop | 6798 | 0.376 | 0.553 | 0.740 | 0.527 | 0.902 | 1.286 | 0.668 | 1.139 | 0.304 | 0.376 | 0.114 | n/a | n/a | n/a | n/a |
| pedestrian model / pedestrian / along | 6798 | 0.699 | 1.199 | 1.702 | 1.144 | 2.153 | 3.165 | 0.912 | 1.594 | 0.249 | 0.760 | 0.307 | n/a | n/a | n/a | n/a |
| pedestrian model / pedestrian / away | 6798 | 0.452 | 0.687 | 0.926 | 0.661 | 1.138 | 1.619 | 0.922 | 1.612 | 0.250 | 0.023 | 0.008 | n/a | n/a | n/a | n/a |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| cross hypothesis prob > 0.2, share of (crossing, scan) pairs in the 3 s before crossing starts, synthetic walkers | 0.682 (1375 pairs; at 1 s before the start, per crossing: 0.686) | >= 0.90 | FAILED |
| false cross hypotheses on walkers moving away, share of walker-scans | 0.009 (walkers with any: 0.540) | < 0.10 | PASSED |
| cross hypothesis prob > 0.2 before the crossing, LiteSim pedestrian_crossing, share of (crossing, scan) pairs | 0.766 (1177 pairs, 20 crossings) | >= 0.90 | FAILED |

Decision: p_cross = 0.220, p_stop = 0.680, p_continue = 0.100 (outcome frequencies among 8061 dev walkers that receive all three hypotheses: a result about our generator's mix); slow_speed = 0.5, cross_angle = 1.571 (dev grid: most recall with false cross < 0.10); cross_speed = 1.0, r_slope = 0.8 (grid: best minFDE@3 on crossers among coverage >= 0.9 at 1, 2, 3 s)
