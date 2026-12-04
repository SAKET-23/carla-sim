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
| radius coverage at 1 s, pooled over the three dev data sets (shipped values, r_max <= 4 m) | 0.900 (before 0.871); in-lane PRD-02 alone 0.928 | >= 0.90 | PASSED |
| radius coverage at 2 s, pooled over the three dev data sets (shipped values, r_max <= 4 m) | 0.758 (before 0.580); in-lane PRD-02 alone 0.917 (no grid point (r_max up to 12 m, c up to 2 m/s) reaches 0.90 pooled: turn and brake onset errors of 5-16 m at 3 s exceed any radius; the radius cannot fix a model error) | >= 0.90 | THEORETICAL FAILURE |
| radius coverage at 3 s, pooled over the three dev data sets (shipped values, r_max <= 4 m) | 0.645 (before 0.443); in-lane PRD-02 alone 0.903 (no grid point (r_max up to 12 m, c up to 2 m/s) reaches 0.90 pooled: turn and brake onset errors of 5-16 m at 3 s exceed any radius; the radius cannot fix a model error) | >= 0.90 | THEORETICAL FAILURE |
| [hold-out] pooled radius coverage at 1 s with the shipped values | 0.897; in-lane PRD-02 alone 0.917 | >= 0.90 | FAILED |
| [hold-out] pooled radius coverage at 2 s with the shipped values | 0.766; in-lane PRD-02 alone 0.909 | >= 0.90 | FAILED |
| [hold-out] pooled radius coverage at 3 s with the shipped values | 0.653; in-lane PRD-02 alone 0.900 | >= 0.90 | FAILED |

Decision: t_blend = 1.0, q_scale = 0.3, r_max = 4.0, r0 = 0.8, c = 1.2 (before: t_blend 1.5, q_scale 1.0, r_max 4.0, r0 0.3, c 0.4); in-lane feasible point within the guard: True; pooled bar reachable anywhere on the grid: False

Coverage (1 s, 2 s, 3 s) and mean radius:
- PRD-01 straight/turn/brake: before cov@1/2/3 = [0.9, 0.518, 0.207] (mean radius 3.75 m), after [0.9, 0.512, 0.207] (3.68 m); hold-out [0.909, 0.538, 0.221]
- PRD-02 curved lanes: before cov@1/2/3 = [0.887, 0.727, 0.674] (mean radius 1.37 m), after [0.928, 0.917, 0.903] (3.20 m); hold-out [0.917, 0.909, 0.9]
- PRD-03 cut-in: before cov@1/2/3 = [0.827, 0.494, 0.448] (mean radius 1.34 m), after [0.873, 0.845, 0.825] (3.20 m); hold-out [0.864, 0.852, 0.84]

By regime:
- PRD-01 straight: cov@1/2/3 before [0.958, 0.753, 0.428] (radius 3.52 m), after [0.958, 0.739, 0.428] (3.36 m)
- PRD-01 turn: cov@1/2/3 before [0.944, 0.471, 0.094] (radius 3.95 m), after [0.944, 0.471, 0.094] (3.93 m)
- PRD-01 brake: cov@1/2/3 before [0.55, 0.0, 0.0] (radius 3.67 m), after [0.55, 0.0, 0.0] (3.65 m)
