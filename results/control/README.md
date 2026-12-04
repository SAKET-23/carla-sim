# results/control

## f301_l2.json (F3-01, pure pursuit vs Stanley as L2)
40 LiteSim cases per variant (5 routes, 5-20 m/s, mu 1.0 and 0.35, handover from L0 at random ticks, 5 s L2 episode).
The winner is chosen on max cross-track only (then RMSE). Both variants miss the 1.0 m bar (failures are at 15-20 m/s in curves).

| | max cross-track m | RMSE m | steer jerk rms | lane departures (of 40) |
|---|---|---|---|---|
| pure pursuit | 4.54 | 0.75 | 0.059 | 10 |
| Stanley (shipped default) | 3.54 | 0.86 | 0.250 | 14 |

Stanley has about 4x the steering jerk and more lane departures; it wins only on the worst case.

## F3-02 fault injection
A fault is persistent: from the injected tick on, the solver stays failed on every tick (the spec says "that tick").
