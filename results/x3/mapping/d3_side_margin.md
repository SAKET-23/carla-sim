# D3: side margin past obstacles

`r_inscribed` = ego half-width 0.95 + margin. Frenet stack, `mapping="local"`, LiteSim. Cone row = the A17 scenario
(5 cones of 0.5 m, 3 m apart, lateral drawn per seed in 0.7-1.1 m, seeds 0-9, costmap only, ConstantAction); construction_bypass
seeds 50000-50011; stopped_vehicle seeds 0-11 (X7 pass rule); frenet nominal seeds 0-19 (no collision, route completed).
Gap = smallest edge-to-edge distance from the ego box to any static obstacle over the episode.

Criterion (fixed before running): the largest margin with no pass-rate loss in any family against the 1.0 baseline, and
minimum gap >= margin - 0.05 m.

| margin (r_inscribed) | cone row | bypass | stopped | nominal | cone-row min gap | gap >= margin-0.05 | qualifies |
|---|---|---|---|---|---|---|---|
| 0.05 (1.00, baseline) | 10/10 | 10/12 | 12/12 | 10/20 | 0.147 | yes | yes |
| 0.10 (1.05) | 10/10 | 10/12 | 12/12 | 10/20 | 0.249 | yes | yes |
| 0.20 (1.15) | 10/10 | 10/12 | 12/12 | 10/20 | 0.264 | yes | yes |
| 0.30 (1.25) | 10/10 | 10/12 | 12/12 | 11/20 | 0.298 | yes | yes |

Choice: margin 0.3, `r_inscribed` 1.25 (config default and `configs/mapping.yaml`). Pass counts never drop; the only change
is nominal seed 19 passing at 0.3. Bypass and stopped_vehicle gaps (1.49 m, 1.12 m) do not depend on the margin: the lattice
already passes wide there, so only the cone row tests it. The cone-row gap here (baseline 0.147, not the 0.02-0.09 of A17)
is measured on this branch, which has the F21 perimeter check. Margin is bounded above by r_inflate 1.5 (band 0.25 m).

Caveats: nominal passes only 10/20 at every margin (the costmap-only stack without a tracker stalls on moving traffic: ghost
trails), so that family says little; 0.3 m was the top of the stated sweep, not a found optimum.

Media (untracked): runs/videos/d3/{worst,typical}/ (video.mp4, start/critical/end.png, plots.png); worst = cone-row seed with
the smallest gap at margin 0.3.
