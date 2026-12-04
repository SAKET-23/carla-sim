# PRD-02: Lane-aligned against physics on curves

Data: (a) cars on curved lane polylines (R 40-150 m, 34-69 deg turn) with sinusoidal wobble (0.1-0.4 m amplitude), single-segment stub graph, boxes + IMM tracker; dev seeds 0-59, hold-out 100-159; not CARLA maps

Pass bar: FDE@3 below physics on curved lanes; below 2.5 m for vehicles in lane

Verdict: **pass**

Table (topics/prediction.md 4.5):

| Method / class / regime | N | ADE@1 | ADE@2 | ADE@3 | FDE@1 | FDE@2 | FDE@3 | minADE@3 | minFDE@3 | miss | NLL | Brier | cut-in rec | FN rate | FA rate | ms/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| physics [dev] / vehicle / in lane, curved | 3186 | 0.618 | 1.257 | 2.158 | 1.056 | 2.706 | 5.081 | 2.158 | 5.081 | 0.820 | 0.000 | 0.000 | n/a | n/a | n/a | 0.416 |
| lane-aligned + blend [dev] / vehicle / in lane, curved | 3186 | 0.526 | 0.675 | 0.865 | 0.738 | 0.972 | 1.481 | 0.865 | 1.481 | 0.215 | 0.000 | 0.000 | n/a | n/a | n/a | 0.678 |
| straight-line baseline [dev] / vehicle / in lane, curved | 3186 | 0.647 | 1.412 | 2.521 | 1.154 | 3.171 | 6.151 | 2.521 | 6.151 | 0.907 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| physics [hold-out] / vehicle / in lane, curved | 3131 | 0.651 | 1.322 | 2.257 | 1.115 | 2.831 | 5.292 | 2.257 | 5.292 | 0.834 | 0.000 | 0.000 | n/a | n/a | n/a | 0.405 |
| lane-aligned + blend [hold-out] / vehicle / in lane, curved | 3131 | 0.551 | 0.699 | 0.888 | 0.772 | 0.993 | 1.499 | 0.888 | 1.499 | 0.218 | 0.000 | 0.000 | n/a | n/a | n/a | 0.658 |
| straight-line baseline [hold-out] / vehicle / in lane, curved | 3131 | 0.682 | 1.486 | 2.638 | 1.220 | 3.319 | 6.414 | 2.638 | 6.414 | 0.898 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| [dev] lane-aligned FDE@3 below physics (m) | 1.481 vs 5.081 | < | PASSED |
| [dev] vehicles in lane: lane-aligned FDE@3 (m) | 1.481 | < 2.5 | PASSED |
| [hold-out] lane-aligned FDE@3 below physics (m) | 1.499 vs 5.292 | < | PASSED |
| [hold-out] vehicles in lane: lane-aligned FDE@3 (m) | 1.499 | < 2.5 | PASSED |
