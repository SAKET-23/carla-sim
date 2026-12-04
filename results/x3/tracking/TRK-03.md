# TRK-03: Pi and process-noise grid

Data: (a) synthetic, tune seeds 0-99, hold-out 100-199

Pass bar: lowest speed RMSE with NIS inside 95 % bounds; hold-out within 10 %

Verdict: **pass**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| tuned cell exists with NIS inside 95 % bounds (share of tune seeds) | 0.91, 37 of 243 cells feasible | >= 0.9 | PASSED |
| tuned objective vs default (tune seeds, m/s) | 0.413 vs 0.472 | lowest in grid | PASSED |
| hold-out objective within 10 % of tune (m/s) | 0.444 vs 0.413 (+7.6%) | <= +10 % | PASSED |
