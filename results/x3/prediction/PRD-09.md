# PRD-09: Runtime

Data: (a) 50 synthetic objects (40 cars, 10 pedestrians), prediction only (tracker excluded); repeated once on the pod in B1; Mac timing may be shared with other jobs

Pass bar: prediction < 2 ms per tick for 50 objects

Verdict: **fail**

Table (topics/prediction.md 4.5):

| Method / class / regime | N | ADE@1 | ADE@2 | ADE@3 | FDE@1 | FDE@2 | FDE@3 | minADE@3 | minFDE@3 | miss | NLL | Brier | cut-in rec | FN rate | FA rate | ms/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| with lane graph / 50 objects | 50 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 3.270 |
| no lane graph (physics only) / 50 objects | 50 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 1.727 |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| prediction p99 for 50 objects, with lane graph (ms per tick, Mac, one process) | 3.60 (p50 3.27) | < 2 | FAILED |
| prediction p99 for 50 objects, no lane graph (physics only) (ms per tick, Mac, one process) | 1.82 (p50 1.73) | < 2 | PASSED |

## D6 before and after

The bench scene now carries per-model states (mu 0.6/0.3/0.1 rolled over objects), so it times the three-hypothesis path (models below p_min dropped, lane objects roll out only the top model). Same Mac session, p99 (p50):

| | before | after |
|---|---|---|
| with lane graph, 50 objects (ms) | 2.87 (2.51) | 3.60 (3.27) |
| no lane graph, physics only (ms) | 1.04 (0.99) | 1.82 (1.73) |

The lane-graph case failed the 2 ms bar before and still does; the physics-only case still passes, with 0.18 ms headroom. Timing is noisy on this Mac (three runs after: 1.78-1.91 and 3.47-4.32).
