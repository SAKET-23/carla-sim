# TRK-10: Runtime

Data: (a) 50 tracks, 60 boxes, 20 radar returns; repeated once on the pod in B1

Pass bar: tracker p99 < 3 ms for 50 tracks

Verdict: **pass**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| tracker p99, filter imm, 50 targets + 10 clutter boxes + 20 radar returns (ms, Mac, one process) | 2.91 (p50 2.75, 50 confirmed tracks, 50 targets) (legacy cv p99 3.91 ms) | < 3 | PASSED |
| tracker p99, filter imm, exactly 50 boxes on 50 targets + 20 radar returns (ms) | 2.41 (p50 2.21, 50 tracks) | < 3 | PASSED |

Decision: Speed work: batched IMM predict/update/combine, cached pi_at. F4 diagnosis: with 10 clutter boxes per scan 65-72 tracks were confirmed for 50 targets; 20 of 72 were born from clutter boxes (score 0.9 > min_score, so a clutter birth is by design) and the rest were twins: a tentative clutter-born track beside a real one took the real box in the single Hungarian pass and confirmed. Fix: confirmed tracks now match first, tentative tracks only take leftover boxes (50 confirmed tracks, 0 clutter-born). Timings were taken on a Mac that may be shared with other jobs; p99 margin to the 3 ms bar is thin.
