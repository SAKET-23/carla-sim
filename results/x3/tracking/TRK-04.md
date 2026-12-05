# TRK-04: NIS and NEES consistency

Data: (a) TRK-02 data, tuned imm.yaml

Pass bar: NIS and NEES inside the 95 % interval for 90 % of seeds

Verdict: **fail**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| NIS: seeds with mean inside 95 % bounds | 0.94 (pooled mean 1.95, dof 2) | >= 0.90 | PASSED |
| NEES [x, y, v, psi]: seeds with mean inside 95 % bounds | 0.42 (pooled mean 4.09, dof 4) (a textbook KF with the exact model scores 0.52 on this rule) | >= 0.90 | THEORETICAL FAILURE |

Decision: pooled mean NEES / dof = 1.02, so the filter is consistent on average; no covariance bug (psi wrapped, spread term with wrapped psi, state and P taken after the update at the truth's tick). Per-seed NEES has lag-1 autocorrelation 0.95, so the per-seed bounds (independent-sample chi-square) are too tight: the exact-model KF scores 0.52. Corrected rule (N_eff = N(1-rho)/(1+rho), chi-square bounds with N_eff*dof) was evaluated on the exact-model KF reference first: it scores 0.88 (batch means, 20-sample blocks: 0.84), below the pre-stated 0.90 adoption criterion, so the corrected rule is NOT adopted, the IMM is not re-scored under it and the original verdict stands. No TRK-03 grid cell reaches NIS and NEES >= 0.90 together (best NEES share 0.74, 0 of 243 cells with both). Bar unchanged.
