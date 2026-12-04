# TRK-02: IMM vs CV on straight-turn-brake

Data: (a) synthetic straight_turn_brake

Pass bar: speed RMSE IMM < CV in turn and brake, within 5 % on straight; mu switches

Verdict: **fail**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| turn speed RMSE imm vs cv (m/s) | 0.159 vs 0.640 | imm < cv | PASSED |
| brake speed RMSE imm vs cv (m/s) | 0.804 vs 0.924 | imm < cv | PASSED |
| straight speed RMSE imm / cv | 0.324 / 0.557 = 0.581 | <= 1.05 | PASSED |
| mean mu in 1-4 s: CV dominant | mu(CV,CA,CTRV) = [0.032, 0.665, 0.303] | CV highest | FAILED |
| mean mu in 5-8 s: CTRV dominant | mu(CV,CA,CTRV) = [0.036, 0.2, 0.763] | CTRV highest | PASSED |
| mean mu in 9-12 s: CA dominant | mu(CV,CA,CTRV) = [0.047, 0.762, 0.192] | CA highest | PASSED |

Decision: A failed 'CV dominant on the straight' is the A4 effect: with noise only on the free derivative, CA and CTRV position covariance grows slower than CV's, so they score higher on a straight. Bar reported as measured, not changed; the speed-RMSE bars are the keep-IMM decision.
