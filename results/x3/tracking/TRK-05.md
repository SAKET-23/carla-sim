# TRK-05: Association and life cycle

Data: (a) 2-8 crossing targets (seed % 4), 10 % dropout, 1 s occlusion, clutter 0.5/scan

Pass bar: fewer ID switches than today's tracker, MOTA not lower; lost list reduces switches

Verdict: **pass**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| ID switches, default imm vs legacy (total over seeds) | 102 vs 727 | imm < legacy | PASSED |
| MOTA, default imm vs legacy (mean) | 0.9547 vs 0.9116 | imm >= legacy | PASSED |
| lost list reduces ID switches (default coast 1.0) | 102 on vs 153 off | on < off | PASSED |
| lost list reduces ID switches (coast 0.25, where tracks die in the 1 s occlusion) | 63 on vs 514 off | on < off | PASSED |

Decision: Association and life-cycle defaults stay as in A7. After the duplicate-birth fix (a true box outside its track's 99 % gate used to birth a second track) MOTA is above legacy.

Not run: greedy and BEV-IoU association variants are not implemented in the tracker (the plan ships them only if they win)
