# PRD-04: Blend ramp and radius growth

Data: (a) PRD-01 (seeds 0-29, stride 0.5 s), PRD-02 (60 seeds) and PRD-03 (60 cut-in + 60 wobble seeds) development data; coverage = truth inside the radius of a hypothesis with prob >= 0.15

Pass bar: radius covers the truth >= 90 % at each horizon with the smallest radius

Verdict: **fail**

Table (topics/prediction.md 4.5):

| Method / class / regime | N | ADE@1 | ADE@2 | ADE@3 | FDE@1 | FDE@2 | FDE@3 | minADE@3 | minFDE@3 | miss | NLL | Brier | cut-in rec | FN rate | FA rate | ms/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tuned radius, PRD-01 straight/turn/brake / vehicle | 960 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| tuned radius, PRD-02 curved lanes / vehicle | 663 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| tuned radius, PRD-03 cut-in / vehicle | 724 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| radius coverage at 1 s, pooled over the three dev data sets (shipped values, r_max <= 4 m) | 0.906 ellipse a0=1.2, a1=0.05 (circle 0.912, before 0.897); in-lane PRD-02 alone 0.931 | >= 0.90 | PASSED |
| radius coverage at 2 s, pooled over the three dev data sets (shipped values, r_max <= 4 m) | 0.757 ellipse a0=1.2, a1=0.05 (circle 0.766, before 0.602); in-lane PRD-02 alone 0.929 (measured miss from model error: no grid point (r_max up to 12 m, c up to 2 m/s) reaches 0.90 pooled; turn and brake onset errors of 5-16 m at 3 s exceed any radius) | >= 0.90 | FAILED |
| radius coverage at 3 s, pooled over the three dev data sets (shipped values, r_max <= 4 m) | 0.656 ellipse a0=1.2, a1=0.05 (circle 0.671, before 0.464); in-lane PRD-02 alone 0.925 (measured miss from model error: no grid point (r_max up to 12 m, c up to 2 m/s) reaches 0.90 pooled; turn and brake onset errors of 5-16 m at 3 s exceed any radius) | >= 0.90 | FAILED |
| [hold-out] pooled radius coverage at 1 s with the shipped values | 0.896; in-lane PRD-02 alone 0.911 | >= 0.90 | FAILED |
| [hold-out] pooled radius coverage at 2 s with the shipped values | 0.760; in-lane PRD-02 alone 0.920 | >= 0.90 | FAILED |
| [hold-out] pooled radius coverage at 3 s with the shipped values | 0.658; in-lane PRD-02 alone 0.915 | >= 0.90 | FAILED |

Decision: t_blend = 1.0, q_scale = 0.003, r_max = 3.0, r0 = 0.8, c = 1.6 (before: t_blend 1.5, q_scale 1.0, r_max 4.0, r0 0.3, c 0.4); in-lane feasible point within the guard: True; ellipse (across 1.2 + 0.05 t m) loses no coverage against the circle on PRD-02/03: True; pooled bar reachable anywhere on the grid: False; pooled 1 s coverage: ellipse 0.906 against circle 0.912 (the ellipse lies inside the circle of its along axis, so it can only lose coverage; the fit keeps the loss on the lane sets at zero)

D6 per-model hypotheses: union (spec metric) pooled dev cov@1/2/3 = [0.906, 0.757, 0.656], hold-out [0.896, 0.76, 0.658]; most probable hypothesis only: dev [0.887, 0.742, 0.641], hold-out [0.88, 0.747, 0.644]; before D6 (single combined physics hypothesis, same radii procedure): dev [0.903, 0.766, 0.654], hold-out [0.898, 0.768, 0.655]

Coverage (1 s, 2 s, 3 s) and mean radius:
- PRD-01 straight/turn/brake: before cov@1/2/3 = [0.967, 0.588, 0.274] (mean radius 3.74 m), after [0.908, 0.485, 0.212] (2.82 m); hold-out [0.901, 0.509, 0.231]
- PRD-02 curved lanes: before cov@1/2/3 = [0.893, 0.727, 0.674] (mean radius 1.40 m), after [0.931, 0.929, 0.925] (4.00 m); hold-out [0.911, 0.92, 0.915]
- PRD-03 cut-in: before cov@1/2/3 = [0.83, 0.492, 0.445] (mean radius 1.36 m), after [0.878, 0.856, 0.83] (4.00 m); hold-out [0.876, 0.849, 0.828]

By regime:
- PRD-01 straight: cov@1/2/3 before [1.0, 0.789, 0.467] (radius 3.49 m), after [0.997, 0.728, 0.422] (2.63 m)
- PRD-01 turn: cov@1/2/3 before [0.998, 0.583, 0.198] (radius 3.94 m), after [0.983, 0.442, 0.125] (2.96 m)
- PRD-01 brake: cov@1/2/3 before [0.742, 0.0, 0.0] (radius 3.67 m), after [0.342, 0.0, 0.0] (2.81 m)

## R7 before and after (union of per-model hypotheses)

Spec metric as written = truth inside the radius of ANY hypothesis with prob >= 0.15 = the union over the emitted hypotheses (circle in `before` columns above; 90 % ellipse for the shipped values). With per-model hypotheses (lane sets keep their lane hypotheses, blended with the top model), pooled dev cov@1/2/3 and hold-out:

| | 1 s | 2 s | 3 s |
|---|---|---|---|
| before D6, dev (single physics hypothesis) | 0.903 | 0.766 | 0.654 |
| after, union, dev | 0.906 | 0.757 | 0.656 |
| after, most probable hypothesis only, dev | 0.887 | 0.742 | 0.641 |
| before D6, hold-out | 0.898 | 0.768 | 0.655 |
| after, union, hold-out | 0.896 | 0.760 | 0.658 |
| after, most probable only, hold-out | 0.880 | 0.747 | 0.644 |

Radius parameters refit on dev only with the unchanged procedure: q_scale 0.3 -> 0.003, r_max 4.0 -> 3.0 (smallest mean radius that reaches 0.90 at 1 s on PRD-01), lane r0, c, t_blend and the across axis unchanged. The 2 s and 3 s bars still FAIL: the union adds almost nothing because CV is rarely probable enough (>= 0.15) to count, and the turn and brake onset errors (5-16 m at 3 s) lie outside every hypothesis. Outcome FAILED (2 s 0.757, 3 s 0.656 vs 0.90).
