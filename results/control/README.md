# results/control

## f301_l2.json (F3-01, pure pursuit vs Stanley as L2) - FAILED
40 LiteSim cases per variant (5 routes, 5-20 m/s, mu 1.0 and 0.35, handover from L0 at random ticks, 5 s L2 episode).
The winner is chosen on max cross-track only (then RMSE). Bar: max cross-track < 1.0 m and 0 lane departures. Both variants still miss it.

Diagnosis: a speed cap is not the cause (needed lateral acceleration is 0.15-0.45 of mu*g in every failing case). The cross-track at handover is only 0.1 m and the peak comes 3-5 s later, so L0 is not the cause. On a steady R 100 arc without handover the offset grows faster than v^2 (Stanley 0.42 / 1.39 / 3.29 m at 10 / 15 / 20 m/s; pure pursuit 0.19 / 0.69 / 1.95 m): understeer, which the geometric laws ignore. L2 now adds curvature feedforward delta_ff = kappa (L + K_us v^2) (pure pursuit only the K_us part), K_us = m/L (b/Cf - a/Cr) (`l2_ff`).

| | max cross-track m (before -> after) | RMSE m | steer jerk rms | lane departures (of 40) |
|---|---|---|---|---|
| pure pursuit | 4.54 -> 2.44 | 0.75 -> 0.42 | 0.059 -> 0.280 | 10 -> 5 |
| Stanley (shipped default) | 3.54 -> 1.90 | 0.86 -> 0.39 | 0.250 -> 0.746 | 14 -> 5 |

Remaining failures are 20 m/s curves. Checked on the Stanley worst case (arc100 mu 1.0 20 m/s, runs/videos/x6_f13/stanley_worst/osc.png): no oscillation. Cross-track changes sign once (peak 1.9 m to the outside after about 3 s, then recovers), steering changes sign twice, so a yaw-rate damping term was not added. A cap on the feedforward at 0.8 mu*g left every number unchanged (the cap is never active: the curve needs 0.41 mu*g) and was removed. The 1.04 peak ay/mu*g seen in the table's json is in another case, not this one (this case peaks at 0.64). Open: the L2 lag in fast curves is slow drift, not damping or saturation.

## F3-02 fault injection
A fault is persistent: from the injected tick on, the solver stays failed on every tick (the spec says "that tick").
