# TRK-06: Ego-compensated radar

Data: (a) ego 10 m/s at 0.3 rad/s, pose noise 0.2 m, radar 0.25 m/s, +-60 deg radar, 3 static + 3 moving targets, 4 s

Pass bar: radar lowers speed RMSE beyond 30 m; static-target speed error < 0.2 m/s

Verdict: **fail**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| speed RMSE beyond 30 m, radar on vs off (m/s) | 0.420 vs 1.027 | on < off | PASSED |
| speed RMSE beyond 30 m, radar + Sigma_ego vs off (m/s) | 0.423 vs 1.027 | on < off | PASSED |
| static-target speed RMSE, ego yaw rate 0.3, radar + Sigma_ego (m/s) | 0.432 (no Sigma_ego 0.432, radar off 0.761; without pose noise 0.307) | < 0.2 | FAILED |
| Sigma_ego removes bias from pose error: static speed RMSE with vs without | 0.432 vs 0.432 (pose noise here is i.i.d., so there is no bias for Sigma_ego to remove) | with <= without | THEORETICAL FAILURE |

Decision: Radar is kept. The static-target bar is missed even without pose noise (see the check row): box noise of 0.3 m on a 4 s run limits the speed estimate, the radar update alone does not hold it below 0.2 m/s. Sigma_ego changes nothing measurable at 0.2 m pose noise.
