# TRK-10: Runtime

Data: (a) 50 tracks, 60 boxes, 20 radar returns; repeated once on the pod in B1

Pass bar: tracker p99 < 3 ms for 50 tracks

Verdict: **fail**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| tracker p99, filter imm, 50 targets + 10 clutter boxes + 20 radar returns (ms, Mac, one process) | 3.18 (p50 2.98, 65 confirmed tracks, 50 targets) (legacy cv p99 14.23 ms) | < 3 | FAILED |
| tracker p99, filter imm, exactly 50 boxes on 50 targets + 20 radar returns (ms) | 2.35 (p50 2.20, 50 tracks) | < 3 | PASSED |

Decision: Speed work: batched IMM predict/update/combine, cached pi_at. The exact-50-box scene is inside the bar; with 10 clutter boxes per scan p99 stays above it (legacy cv also does). Clutter boxes have score 0.9 (> min_score 0.4), so they birth tentative tracks by design; part of the excess confirmed tracks (about 15 above 50) are ghosts that absorb later clutter boxes, the rest is not explained (some are near-duplicates of real targets). Timings were taken on a Mac that may be shared with other jobs.
