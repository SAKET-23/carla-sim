# TRK-05: Association and life cycle

Data: (a) 2-8 crossing targets (seed % 4), 10 % dropout, 1 s occlusion, clutter 0.5/scan

Pass bar: fewer ID switches than today's tracker, MOTA not lower; lost list reduces switches

Verdict: **fail**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| ID switches, default imm vs legacy (total over seeds) | 179 vs 727 | imm < legacy | PASSED |
| MOTA, default imm vs legacy (mean) | 0.9041 vs 0.9116 | imm >= legacy | FAILED |
| lost list reduces ID switches (default coast 1.0) | 179 on vs 267 off | on < off | PASSED |
| lost list reduces ID switches (coast 0.25, where tracks die in the 1 s occlusion) | 204 on vs 716 off | on < off | PASSED |

Decision: Association and life-cycle defaults stay as in A7. A MOTA below legacy is not isolated here; the TRK-10 dense scene shows the likely mechanism (a true box outside the 99 % gate births a duplicate while the old track coasts for coast_s).

Not run: greedy and BEV-IoU association variants are not implemented in the tracker (the plan ships them only if they win)
