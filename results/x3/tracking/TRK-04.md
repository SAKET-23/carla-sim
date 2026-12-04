# TRK-04: NIS and NEES consistency

Data: (a) TRK-02 data, tuned imm.yaml

Pass bar: NIS and NEES inside the 95 % interval for 90 % of seeds

Verdict: **fail**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| NIS: seeds with mean inside 95 % bounds | 0.91 (pooled mean 1.94, dof 2) | >= 0.90 | PASSED |
| NEES [x, y, v, psi]: seeds with mean inside 95 % bounds | 0.38 (pooled mean 4.50, dof 4) | >= 0.90 | FAILED |

Decision: covariance inflation factor suggested by pooled mean NEES / dof = 1.12 (not applied: the tracker has no inflation knob)
