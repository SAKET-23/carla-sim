# TRK-08: LiteSim traffic and pedestrian

Data: (b) LiteSim ActorManager (lead brake, 2 IDM cars, pedestrian_crossing), ground-truth boxes + 0.3 m noise, no real detector; not a full LiteSim episode (kinematic ego), so no MP4

Pass bar: speed RMSE < 0.5 m/s within 50 m; pedestrian confirmed within 0.3 s

Verdict: **pass**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| vehicle speed RMSE within 50 m (m/s; pooled over seeds: sqrt of mean per-seed MSE; worst seed in note) | 0.443 (worst seed 0.743) | < 0.5 | PASSED |
| pedestrian confirmed after first box (s; max over seeds) | 0.15 (mean 0.10, never confirmed: 0) | <= 0.3 | PASSED |

Decision: Per-vehicle breakdown is in the plot; the lead-brake and the IDM car in the right lane while the ego overtakes it carry most of the error.
