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
| radius coverage at 1 s, pooled over the three dev data sets (shipped values, r_max <= 4 m) | 0.904 ellipse a0=1.2, a1=0.05 (circle 0.909, before 0.873); in-lane PRD-02 alone 0.931 | >= 0.90 | PASSED |
| radius coverage at 2 s, pooled over the three dev data sets (shipped values, r_max <= 4 m) | 0.768 ellipse a0=1.2, a1=0.05 (circle 0.772, before 0.580); in-lane PRD-02 alone 0.929 (measured miss from model error: no grid point (r_max up to 12 m, c up to 2 m/s) reaches 0.90 pooled; turn and brake onset errors of 5-16 m at 3 s exceed any radius) | >= 0.90 | FAILED |
| radius coverage at 3 s, pooled over the three dev data sets (shipped values, r_max <= 4 m) | 0.653 ellipse a0=1.2, a1=0.05 (circle 0.666, before 0.443); in-lane PRD-02 alone 0.925 (measured miss from model error: no grid point (r_max up to 12 m, c up to 2 m/s) reaches 0.90 pooled; turn and brake onset errors of 5-16 m at 3 s exceed any radius) | >= 0.90 | FAILED |
| [hold-out] pooled radius coverage at 1 s with the shipped values | 0.899; in-lane PRD-02 alone 0.911 | >= 0.90 | FAILED |
| [hold-out] pooled radius coverage at 2 s with the shipped values | 0.770; in-lane PRD-02 alone 0.920 | >= 0.90 | FAILED |
| [hold-out] pooled radius coverage at 3 s with the shipped values | 0.655; in-lane PRD-02 alone 0.915 | >= 0.90 | FAILED |

Decision: t_blend = 1.0, q_scale = 0.3, r_max = 4.0, r0 = 0.8, c = 1.6 (before: t_blend 1.5, q_scale 1.0, r_max 4.0, r0 0.3, c 0.4); in-lane feasible point within the guard: True; ellipse (across 1.2 + 0.05 t m) loses no coverage against the circle on PRD-02/03: True; pooled bar reachable anywhere on the grid: False; pooled 1 s coverage: ellipse 0.904 against circle 0.909 (the ellipse lies inside the circle of its along axis, so it can only lose coverage; the fit keeps the loss on the lane sets at zero)

Coverage (1 s, 2 s, 3 s) and mean radius:
- PRD-01 straight/turn/brake: before cov@1/2/3 = [0.901, 0.519, 0.207] (mean radius 3.76 m), after [0.9, 0.511, 0.207] (3.69 m); hold-out [0.909, 0.536, 0.221]
- PRD-02 curved lanes: before cov@1/2/3 = [0.888, 0.727, 0.674] (mean radius 1.37 m), after [0.931, 0.929, 0.925] (4.00 m); hold-out [0.911, 0.92, 0.915]
- PRD-03 cut-in: before cov@1/2/3 = [0.829, 0.494, 0.448] (mean radius 1.34 m), after [0.881, 0.863, 0.826] (4.00 m); hold-out [0.876, 0.853, 0.828]

By regime:
- PRD-01 straight: cov@1/2/3 before [0.958, 0.756, 0.428] (radius 3.53 m), after [0.958, 0.739, 0.428] (3.36 m)
- PRD-01 turn: cov@1/2/3 before [0.944, 0.471, 0.094] (radius 3.95 m), after [0.944, 0.471, 0.094] (3.93 m)
- PRD-01 brake: cov@1/2/3 before [0.558, 0.0, 0.0] (radius 3.67 m), after [0.55, 0.0, 0.0] (3.66 m)
