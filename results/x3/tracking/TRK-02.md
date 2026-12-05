# TRK-02: IMM vs CV on straight-turn-brake

Data: (a) synthetic straight_turn_brake

Pass bar: speed RMSE IMM < CV in turn and brake, within 5 % on straight; mu switches

Verdict: **fail**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| turn speed RMSE imm vs cv (m/s) | 0.120 vs 0.640 | imm < cv | PASSED |
| brake speed RMSE imm vs cv (m/s) | 0.706 vs 0.924 | imm < cv | PASSED |
| straight speed RMSE imm / cv | 0.292 / 0.557 = 0.525 | <= 1.05 | PASSED |
| mean mu in 1-4 s: CV dominant | mu(CV,CA,CTRV) = [0.031, 0.669, 0.301] | CV highest | THEORETICAL FAILURE |
| mean mu in 5-8 s: CTRV dominant | mu(CV,CA,CTRV) = [0.035, 0.196, 0.769] | CTRV highest | PASSED |
| mean mu in 9-12 s: CA dominant | mu(CV,CA,CTRV) = [0.044, 0.777, 0.179] | CA highest | PASSED |

Decision: Measured on 1-4 s of the straight (200 seeds, tuned imm.yaml), box update, S over (x, y, yaw): det S CV/CA/CTRV = 1.01e-3 / 2.86e-4 / 3.22e-4; mean log-likelihood per scan -0.231 / +0.368 / +0.319; CA has the highest likelihood on 70 % of scans, CTRV on 30 %, CV on 0 %. CA's mean acceleration state is +0.05 m/s^2 (no bias), so CA is CV with a ~ 0 and wins by construction: CV is the only model with heading process noise (q_psi) and the synthetic straight has none, so its S is looser. Adding q_psi to CA was tried and made things worse (not kept). Not a code bug. A failed 'CV dominant on the straight' is the A4 effect: with noise only on the free derivative, CA and CTRV position covariance grows slower than CV's, so they score higher on a straight. Bar reported as measured, not changed; the speed-RMSE bars are the keep-IMM decision.
