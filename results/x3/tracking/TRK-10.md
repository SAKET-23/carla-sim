# TRK-10: Runtime

Data: (a) 50 tracks, 60 boxes, 20 radar returns; repeated once on the pod in B1

Pass bar: tracker p99 < 3 ms for 50 tracks

Verdict: **fail**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| tracker p99, filter imm, 50 targets + 10 clutter boxes + 20 radar returns (ms, Mac, one process) | 84.79 (p50 79.55, 73 confirmed tracks: clutter ghosts) (legacy cv p99 4.02 ms) | < 3 | FAILED |
| tracker p99, filter imm, exactly 50 boxes on 50 targets + 20 radar returns (ms) | 64.13 (p50 59.06, 65 tracks) | < 3 | FAILED |

Decision: Plan action on a miss: numba on the IMM loop, then fewer models (not part of this task). Timings were taken on a Mac shared with other jobs; the legacy cv path also exceeds 3 ms in this scene.
