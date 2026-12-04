# PRD-01: Damped physics against bare rollout and the straight line

Data: (a) straight / turn / brake synthetic target (make_scenario), IMM tracker output, 0.3 m box noise + radar; dev seeds 0-29 tune tau, 100-129 hold-out; regimes by scan time (the brake segment has only 1 s of 3 s future inside the 12 s scenario)

Pass bar: damped FDE@1 below the straight-line baseline on turn and brake, no worse on straight

Verdict: **fail**

Table (topics/prediction.md 4.5):

| Method / class / regime | N | ADE@1 | ADE@2 | ADE@3 | FDE@1 | FDE@2 | FDE@3 | minADE@3 | minFDE@3 | miss | NLL | Brier | cut-in rec | FN rate | FA rate | ms/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| straight-line baseline [dev] / vehicle / straight | 900 | 0.265 | 0.745 | 1.919 | 0.477 | 2.143 | 6.521 | 1.919 | 6.521 | 0.686 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [dev] / vehicle / turn | 1200 | 1.010 | 3.218 | 6.452 | 2.395 | 8.372 | 16.952 | 6.452 | 16.952 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [dev] / vehicle / brake | 300 | 1.327 | 3.377 | 6.428 | 2.676 | 8.128 | 16.580 | 6.428 | 16.580 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| bare rollout (tau inf) [dev] / vehicle / straight | 900 | 0.303 | 0.878 | 2.157 | 0.581 | 2.480 | 7.017 | 2.157 | 7.017 | 0.794 | 0.000 | 0.000 | n/a | n/a | n/a | 0.412 |
| bare rollout (tau inf) [dev] / vehicle / turn | 1200 | 0.571 | 1.610 | 3.290 | 1.199 | 4.123 | 9.027 | 3.290 | 9.027 | 0.922 | 0.000 | 0.000 | n/a | n/a | n/a | 0.509 |
| bare rollout (tau inf) [dev] / vehicle / brake | 300 | 1.345 | 3.437 | 6.492 | 2.731 | 8.253 | 16.562 | 6.492 | 16.562 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.430 |
| damped physics (tuned) [dev] / vehicle / straight | 900 | 0.300 | 0.858 | 2.103 | 0.571 | 2.411 | 6.856 | 2.103 | 6.856 | 0.761 | 0.000 | 0.000 | n/a | n/a | n/a | 0.409 |
| damped physics (tuned) [dev] / vehicle / turn | 1200 | 0.586 | 1.727 | 3.611 | 1.252 | 4.532 | 10.021 | 3.611 | 10.021 | 0.978 | 0.000 | 0.000 | n/a | n/a | n/a | 0.505 |
| damped physics (tuned) [dev] / vehicle / brake | 300 | 1.341 | 3.411 | 6.434 | 2.716 | 8.169 | 16.421 | 6.434 | 16.421 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.429 |
| straight-line baseline [hold-out] / vehicle / straight | 900 | 0.264 | 0.738 | 1.909 | 0.471 | 2.119 | 6.505 | 1.909 | 6.505 | 0.692 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [hold-out] / vehicle / turn | 1200 | 1.025 | 3.240 | 6.481 | 2.417 | 8.409 | 16.999 | 6.481 | 16.999 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [hold-out] / vehicle / brake | 300 | 1.325 | 3.370 | 6.416 | 2.670 | 8.112 | 16.555 | 6.416 | 16.555 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| bare rollout (tau inf) [hold-out] / vehicle / straight | 900 | 0.299 | 0.863 | 2.123 | 0.565 | 2.436 | 6.932 | 2.123 | 6.932 | 0.788 | 0.000 | 0.000 | n/a | n/a | n/a | 0.415 |
| bare rollout (tau inf) [hold-out] / vehicle / turn | 1200 | 0.587 | 1.633 | 3.309 | 1.228 | 4.146 | 9.037 | 3.309 | 9.037 | 0.907 | 0.000 | 0.000 | n/a | n/a | n/a | 0.505 |
| bare rollout (tau inf) [hold-out] / vehicle / brake | 300 | 1.333 | 3.386 | 6.386 | 2.694 | 8.113 | 16.281 | 6.386 | 16.281 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.425 |
| damped physics (tuned) [hold-out] / vehicle / straight | 900 | 0.296 | 0.844 | 2.075 | 0.555 | 2.370 | 6.800 | 2.075 | 6.800 | 0.759 | 0.000 | 0.000 | n/a | n/a | n/a | 0.412 |
| damped physics (tuned) [hold-out] / vehicle / turn | 1200 | 0.603 | 1.755 | 3.649 | 1.283 | 4.580 | 10.085 | 3.649 | 10.085 | 0.983 | 0.000 | 0.000 | n/a | n/a | n/a | 0.502 |
| damped physics (tuned) [hold-out] / vehicle / brake | 300 | 1.330 | 3.367 | 6.350 | 2.683 | 8.056 | 16.217 | 6.350 | 16.217 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.423 |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| [dev] damped FDE@1 below baseline, turn (m) | 1.252 vs 2.395 | < | PASSED |
| [dev] damped FDE@1 below baseline, brake (m) | 2.716 vs 2.676 | < | FAILED |
| [dev] damped FDE@1 no worse than baseline, straight (m) | 0.571 vs 0.477 | <= (1e-4 relative tolerance) | FAILED |
| [hold-out] damped FDE@1 below baseline, turn (m) | 1.283 vs 2.417 | < | PASSED |
| [hold-out] damped FDE@1 below baseline, brake (m) | 2.683 vs 2.670 | < | FAILED |
| [hold-out] damped FDE@1 no worse than baseline, straight (m) | 0.555 vs 0.471 | <= (1e-4 relative tolerance) | FAILED |

Decision: tau_a = 3.0, tau_psi = 3.0 (lowest mean FDE@1..3 on turn+brake on dev, subject to straight FDE@1 not above the baseline)
