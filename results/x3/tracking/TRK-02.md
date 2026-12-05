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

## D8: nested process noise, one bounded round (2026-12-05)

`ImmConfig.q_nest` (default 0, so nothing changes) gives CA and CTRV a share of the CV noise (q_v, q_psi). Objective fixed before the run, on the TRK-03 tune seeds 0-99: mean over the TRK-02 windows (CV 1-4 s, CTRV 5-8 s, CA 9-12 s) of the share of scans where the correct model is the most probable; constraints: per-segment speed RMSE <= 1.05 x the current defaults, NIS share >= 0.90. Grid (`scripts/tune_imm_identification.py`): q_nest {0, 0.5, 1, 2} x q_v {0.1, 0.3, 1} x q_psi {0.3, 0.9, 2.7} x q_jerk {0.3, 1, 3} x q_psidd {0.03, 0.09, 0.3} x pi_diag {0.9, 0.95} = 648 cells; 17 feasible.

Result: no feasible cell identifies CV on the straight (CV correct on 0 % of scans in all of them). The best feasible cell (q_psi 0.9 -> 0.3) scores identification 0.6655 against 0.6653 for the shipped defaults (hold-out 0.6657 against 0.6657): no gain, so imm.yaml and the IMM reference fixture are unchanged and TRK-02/03/04/05/08 and PRD-01/04/06 are unchanged. CV does win the straight (100 % correct) at q_nest 2, q_v 0.1, q_psi 0.3, q_jerk 0.3, but only by giving up the CTRV window (0 % correct) and the constraints: brake speed RMSE 1.17-1.35 against 0.70 (+66-92 %) and NIS share 0.53-0.82. The CV-dominant clause therefore stays a THEORETICAL FAILURE for this scenario and noise family: with the position noise zero in all three models and the straight having no heading noise, the extra freedom of CA and CTRV costs less than it buys unless the noise is inflated until the filter stops tracking the manoeuvres.
