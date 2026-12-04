# PRD-09: Runtime

Data: (a) 50 synthetic objects (40 cars, 10 pedestrians), prediction only (tracker excluded); repeated once on the pod in B1; Mac timing may be shared with other jobs

Pass bar: prediction < 2 ms per tick for 50 objects

Verdict: **fail**

Table (topics/prediction.md 4.5):

| Method / class / regime | N | ADE@1 | ADE@2 | ADE@3 | FDE@1 | FDE@2 | FDE@3 | minADE@3 | minFDE@3 | miss | NLL | Brier | cut-in rec | FN rate | FA rate | ms/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| with lane graph / 50 objects | 50 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 21.356 |
| no lane graph (physics only) / 50 objects | 50 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 14.324 |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| prediction p99 for 50 objects, with lane graph (ms per tick, Mac, one process) | 22.97 (p50 21.36) | < 2 | FAILED |
| prediction p99 for 50 objects, no lane graph (physics only) (ms per tick, Mac, one process) | 14.91 (p50 14.32) | < 2 | FAILED |
