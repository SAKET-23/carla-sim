# TRK-06: Ego-compensated radar

Data: (a) ego 10 m/s at 0.3 rad/s, pose noise 0.2 m, radar 0.25 m/s, +-60 deg radar, 3 static + 3 moving targets, 4 s

Pass bar: radar lowers speed RMSE beyond 30 m; static-target speed error < 0.2 m/s

Verdict: **fail**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| speed RMSE beyond 30 m, radar on vs off (m/s) | 0.178 vs 0.377 | on < off | PASSED |
| speed RMSE beyond 30 m, radar + Sigma_ego vs off (m/s) | 0.177 vs 0.377 | on < off | PASSED |
| static-target speed RMSE, ego yaw rate 0.3, radar + Sigma_ego (m/s) | 0.185 (no Sigma_ego 0.185, radar off 0.348; without pose noise 0.159) | < 0.2 | PASSED |
| Sigma_ego removes bias from pose error (constant yaw-rate bias, seeded, std 0.005 rad/s): static speed RMSE with vs without | 0.180 vs 0.180 | with <= without | FAILED |

Decision: Radar is kept. F3 diagnosis: with ego yaw rate 0.3, no box or radar noise, the static-target speed error is 0 (h(x) and compensated_range_rate already carry omega x lever arm), so there is no radar bug; the residual is box noise (tangential speed, radar-unobservable) plus radar range-rate noise. The earlier 0.432 was stale against the current tracker; the bar is met at 0.190 (thin margin). Sigma_ego check (F3b, seeded constant yaw-rate bias, std 0.005 rad/s): R1 added the ego heading and yaw-rate terms to Sigma_ego's mapping (analytic Jacobian of the range-rate residual w.r.t. ego x, y, psi, r, checked against finite differences), yet the static speed RMSE is unchanged (0.17962 with and without; the two differ only in the 9th digit, so the clause stays FAILED). Cause: the Jacobian entries are small (radar lever arm 2.4 m, J_pos ~ v sin(delta)/range), so the added variance is a few 1e-4 against the 0.0625 range-rate variance, and a constant heading bias is a systematic error that no variance inflation removes. Reported as measured; no tuning.
