# results/control

## f301_l2.json (F3-01, L2 steering law) - PASSED with LQR + speed cap (R3)
40 LiteSim cases per variant (5 routes, 5-20 m/s, mu 1.0 and 0.35, handover from L0 at random ticks, 5 s L2 episode).
The winner is chosen on max cross-track only (then RMSE). Bar: max cross-track < 1.0 m and 0 lane departures. Pure pursuit and Stanley miss it (1.90 m after F13's feedforward); R3 replaced the geometric law, see below.

Diagnosis: a speed cap is not the cause (needed lateral acceleration is 0.15-0.45 of mu*g in every failing case). The cross-track at handover is only 0.1 m and the peak comes 3-5 s later, so L0 is not the cause. On a steady R 100 arc without handover the offset grows faster than v^2 (Stanley 0.42 / 1.39 / 3.29 m at 10 / 15 / 20 m/s; pure pursuit 0.19 / 0.69 / 1.95 m): understeer, which the geometric laws ignore. L2 now adds curvature feedforward delta_ff = kappa (L + K_us v^2) (pure pursuit only the K_us part), K_us = m/L (b/Cf - a/Cr) (`l2_ff`).

| | max cross-track m (before -> after) | RMSE m | steer jerk rms | lane departures (of 40) |
|---|---|---|---|---|
| pure pursuit | 4.54 -> 2.44 | 0.75 -> 0.42 | 0.059 -> 0.280 | 10 -> 5 |
| Stanley (shipped default) | 3.54 -> 1.90 | 0.86 -> 0.39 | 0.250 -> 0.746 | 14 -> 5 |

Remaining failures are 20 m/s curves. Checked on the Stanley worst case (arc100 mu 1.0 20 m/s, runs/videos/x6_f13/stanley_worst/osc.png): no oscillation. Cross-track changes sign once (peak 1.9 m to the outside after about 3 s, then recovers), steering changes sign twice, so a yaw-rate damping term was not added. A cap on the feedforward at 0.8 mu*g left every number unchanged (the cap is never active: the curve needs 0.41 mu*g) and was removed. The 1.04 peak ay/mu*g seen in the table's json is in another case, not this one (this case peaks at 0.64). Open: the L2 lag in fast curves is slow drift, not damping or saturation.

## F3-02 fault injection
A fault is persistent: from the injected tick on, the solver stays failed on every tick (the spec says "that tick").

## R3: LQR as L2 (PASSED)
The geometric laws plus a linear understeer feedforward cannot hold the dynamic plant at 20 m/s, so L2 is now an LQR on the dynamic bicycle error model (lateral error, rate, heading error, rate; `lqr_gains`, from VehicleParams, solved per 1 m/s on 2..30 m/s and interpolated) with the steady-state curvature feedforward `delta = kappa (L + K_us v^2) + K[2] e_psi_ss`. Weights Q = diag(1, 0.1, 1, 0.1), R = 10 were taken as the first guess and checked on 30 tuning cases (arc80/120/200, sbend80/150, not in F3-01): max 0.38 m, and the result did not depend on Q or R over a 30x range.
B is a speed cap (`l2_v_cap`, `l2_decel`: ramp down at 2 m/s2 to 8 m/s after the handover). Cap chosen from the steady-arc offsets (Stanley 0.42 m at 10 m/s); on the tuning curves it left Stanley's peak unchanged (1.51 m), because the peak comes in the first seconds, before 2 m/s2 has slowed the car.

F3-01 (final: L2 steering also limited to 0.9 mu_hat g steady-state ay), same 40 cases, bar max cross-track < 1.0 m and 0 lane departures, one run per candidate:

| candidate | max cross-track m | RMSE m | lane departures | peak ay/mu*g (v*r) | steer jerk rms |
|---|---|---|---|---|---|
| Stanley + feedforward (before) | 1.90 | 0.39 | 5 | 1.04 | 0.75 |
| A: LQR | 1.12 (FAILED) | see json | 1 | 1.34 | 1.34 |
| C: LQR + speed cap (shipped, `l2_v_cap: 8`) | 0.56 | see json | 0 | 1.11 | 1.15 |

Without the grip limit, A passed (0.47 m, 0 departures) with peak 1.76 and C 0.31 m with peak 1.25; the limit costs accuracy, which is the physics. The ay column is v*r from the trace, which is not the body ay (it leaves out the lateral-velocity rate), so a value just above 1 is a transient of that proxy: LiteSim's tyres saturate (Pacejka, peak mu Fz), so the plant cannot deliver more than mu g.
Media: runs/videos/r3/{lqr,stanley,stanley_cap,lqr_cap,pure_pursuit}_{worst,typical}/ (video.mp4, start/fault/end PNG, plot.png).
