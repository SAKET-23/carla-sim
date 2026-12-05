# PRD-02: Lane-aligned against physics on curves

Data: (a) cars on curved lane polylines (R 40-150 m, 34-69 deg turn) with sinusoidal wobble (0.1-0.4 m amplitude), single-segment stub graph, boxes + IMM tracker; dev seeds 0-59, hold-out 100-159; not CARLA maps

Pass bar: FDE@3 below physics on curved lanes; below 2.5 m for vehicles in lane

Verdict: **pass**

Table (topics/prediction.md 4.5):

| Method / class / regime | N | ADE@1 | ADE@2 | ADE@3 | FDE@1 | FDE@2 | FDE@3 | minADE@3 | minFDE@3 | miss | NLL | Brier | cut-in rec | FN rate | FA rate | ms/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| physics [dev] / vehicle / in lane, curved | 3186 | 0.621 | 1.259 | 2.156 | 1.059 | 2.703 | 5.068 | 1.692 | 3.881 | 0.664 | 0.707 | 0.257 | n/a | n/a | n/a | 0.442 |
| lane-aligned + blend [dev] / vehicle / in lane, curved | 3186 | 0.488 | 0.641 | 0.843 | 0.619 | 0.972 | 1.481 | 0.843 | 1.481 | 0.215 | 0.000 | 0.000 | n/a | n/a | n/a | 0.859 |
| straight-line baseline [dev] / vehicle / in lane, curved | 3186 | 0.647 | 1.412 | 2.521 | 1.154 | 3.171 | 6.151 | 2.521 | 6.151 | 0.907 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| physics [hold-out] / vehicle / in lane, curved | 3131 | 0.654 | 1.323 | 2.254 | 1.116 | 2.828 | 5.273 | 1.757 | 4.025 | 0.663 | 0.697 | 0.252 | n/a | n/a | n/a | 0.467 |
| lane-aligned + blend [hold-out] / vehicle / in lane, curved | 3131 | 0.509 | 0.662 | 0.863 | 0.639 | 0.993 | 1.499 | 0.863 | 1.499 | 0.218 | 0.000 | 0.000 | n/a | n/a | n/a | 0.721 |
| straight-line baseline [hold-out] / vehicle / in lane, curved | 3131 | 0.682 | 1.486 | 2.638 | 1.220 | 3.319 | 6.414 | 2.638 | 6.414 | 0.898 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| [dev] lane-aligned FDE@3 below physics (m) | 1.481 vs 5.068 | < | PASSED |
| [dev] vehicles in lane: lane-aligned FDE@3 (m) | 1.481 | < 2.5 | PASSED |
| [hold-out] lane-aligned FDE@3 below physics (m) | 1.499 vs 5.273 | < | PASSED |
| [hold-out] vehicles in lane: lane-aligned FDE@3 (m) | 1.499 | < 2.5 | PASSED |

## D6 before and after

Physics-only row (most probable per-model hypothesis, no lane blend): dev FDE@3 5.957 -> 5.068 m, hold-out 6.226 -> 5.273 m (minFDE@3 3.802 dev). Lane-aligned + blend (lanes blend with the most probable model's physics): FDE@3 1.481 dev / 1.499 hold-out, unchanged. Rule fixed before the run: blend with the top model unless PRD-02 dev FDE@3 got worse; it did not.
