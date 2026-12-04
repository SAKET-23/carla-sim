# TRK-10: Runtime

Data: (a) 50 tracks, 60 boxes, 20 radar returns; repeated once on the pod in B1

Pass bar: tracker p99 < 3 ms for 50 tracks

Verdict: **fail**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| tracker p99, filter imm, 50 targets + 10 clutter boxes + 20 radar returns (ms, Mac, one process) | 3.41 (p50 3.17, 74 confirmed tracks: clutter ghosts) (legacy cv p99 3.96 ms) | < 3 | FAILED |
| tracker p99, filter imm, exactly 50 boxes on 50 targets + 20 radar returns (ms) | 2.55 (p50 2.27, 50 tracks) | < 3 | PASSED |

Decision: Speed work: batched IMM predict/update/combine, cached pi_at. The exact-50-box scene is inside the bar; with 10 clutter boxes per scan p99 stays above it (legacy cv also does) and the extra confirmed tracks are clutter ghosts. Timings were taken on a Mac that may be shared with other jobs.
