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
| bare rollout (tau inf) [dev] / vehicle / straight | 900 | 0.266 | 0.752 | 1.932 | 0.482 | 2.162 | 6.544 | 1.932 | 6.544 | 0.689 | 0.000 | 0.000 | n/a | n/a | n/a | 0.456 |
| bare rollout (tau inf) [dev] / vehicle / turn | 1200 | 0.777 | 2.352 | 4.684 | 1.761 | 6.045 | 12.295 | 4.684 | 12.295 | 0.991 | 0.000 | 0.000 | n/a | n/a | n/a | 0.453 |
| bare rollout (tau inf) [dev] / vehicle / brake | 300 | 1.320 | 3.344 | 6.335 | 2.658 | 8.020 | 16.259 | 6.335 | 16.259 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.457 |
| damped physics (tuned) [dev] / vehicle / straight | 900 | 0.266 | 0.751 | 1.929 | 0.482 | 2.158 | 6.536 | 1.929 | 6.536 | 0.689 | 0.000 | 0.000 | n/a | n/a | n/a | 0.423 |
| damped physics (tuned) [dev] / vehicle / turn | 1200 | 0.790 | 2.457 | 4.995 | 1.810 | 6.416 | 13.358 | 4.995 | 13.358 | 0.998 | 0.000 | 0.000 | n/a | n/a | n/a | 0.419 |
| damped physics (tuned) [dev] / vehicle / brake | 300 | 1.320 | 3.345 | 6.343 | 2.658 | 8.026 | 16.307 | 6.343 | 16.307 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.420 |
| straight-line baseline [hold-out] / vehicle / straight | 900 | 0.264 | 0.738 | 1.909 | 0.471 | 2.119 | 6.505 | 1.909 | 6.505 | 0.692 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [hold-out] / vehicle / turn | 1200 | 1.025 | 3.240 | 6.481 | 2.417 | 8.409 | 16.999 | 6.481 | 16.999 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [hold-out] / vehicle / brake | 300 | 1.325 | 3.370 | 6.416 | 2.670 | 8.112 | 16.555 | 6.416 | 16.555 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| bare rollout (tau inf) [hold-out] / vehicle / straight | 900 | 0.265 | 0.743 | 1.918 | 0.475 | 2.134 | 6.523 | 1.918 | 6.523 | 0.696 | 0.000 | 0.000 | n/a | n/a | n/a | 0.420 |
| bare rollout (tau inf) [hold-out] / vehicle / turn | 1200 | 0.793 | 2.379 | 4.720 | 1.788 | 6.092 | 12.353 | 4.720 | 12.353 | 0.991 | 0.000 | 0.000 | n/a | n/a | n/a | 0.417 |
| bare rollout (tau inf) [hold-out] / vehicle / brake | 300 | 1.315 | 3.320 | 6.284 | 2.640 | 7.953 | 16.124 | 6.284 | 16.124 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.417 |
| damped physics (tuned) [hold-out] / vehicle / straight | 900 | 0.265 | 0.742 | 1.916 | 0.474 | 2.131 | 6.517 | 1.916 | 6.517 | 0.696 | 0.000 | 0.000 | n/a | n/a | n/a | 0.459 |
| damped physics (tuned) [hold-out] / vehicle / turn | 1200 | 0.806 | 2.485 | 5.030 | 1.836 | 6.463 | 13.414 | 5.030 | 13.414 | 0.999 | 0.000 | 0.000 | n/a | n/a | n/a | 0.436 |
| damped physics (tuned) [hold-out] / vehicle / brake | 300 | 1.315 | 3.323 | 6.302 | 2.641 | 7.969 | 16.203 | 6.302 | 16.203 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.450 |
| straight-line baseline [dev, oracle input] / vehicle / straight | 900 | 0.062 | 0.497 | 1.671 | 0.213 | 1.842 | 6.333 | 1.671 | 6.333 | 0.667 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [dev, oracle input] / vehicle / turn | 1200 | 0.829 | 2.929 | 6.061 | 2.123 | 7.881 | 16.277 | 6.061 | 16.277 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [dev, oracle input] / vehicle / brake | 300 | 0.578 | 2.152 | 4.728 | 1.500 | 6.000 | 13.500 | 4.728 | 13.500 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| bare rollout (tau inf) [dev, oracle input] / vehicle / straight | 900 | 0.062 | 0.497 | 1.671 | 0.213 | 1.842 | 6.333 | 1.671 | 6.333 | 0.667 | 0.000 | 0.000 | n/a | n/a | n/a | 0.425 |
| bare rollout (tau inf) [dev, oracle input] / vehicle / turn | 1200 | 0.393 | 1.419 | 3.007 | 1.011 | 3.874 | 8.276 | 3.007 | 8.276 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.422 |
| bare rollout (tau inf) [dev, oracle input] / vehicle / brake | 300 | 0.314 | 1.172 | 2.573 | 0.817 | 3.266 | 7.349 | 2.573 | 7.349 | 0.990 | 0.000 | 0.000 | n/a | n/a | n/a | 0.421 |
| damped physics (tuned) [dev, oracle input] / vehicle / straight | 900 | 0.062 | 0.497 | 1.671 | 0.213 | 1.842 | 6.333 | 1.671 | 6.333 | 0.667 | 0.000 | 0.000 | n/a | n/a | n/a | 0.425 |
| damped physics (tuned) [dev, oracle input] / vehicle / turn | 1200 | 0.421 | 1.609 | 3.550 | 1.105 | 4.528 | 10.102 | 3.550 | 10.102 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.420 |
| damped physics (tuned) [dev, oracle input] / vehicle / brake | 300 | 0.332 | 1.305 | 2.998 | 0.877 | 3.748 | 8.899 | 2.998 | 8.899 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.421 |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| [dev] damped FDE@1 below baseline, turn (m) | 1.810 vs 2.395 | < | PASSED |
| [dev] damped FDE@1 below baseline, brake (m) | 2.658 vs 2.676 | < | PASSED |
| [dev] damped FDE@1 no worse than baseline, straight (m) | 0.482 vs 0.477 | <= (1e-4 relative tolerance) | FAILED |
| [hold-out] damped FDE@1 below baseline, turn (m) | 1.836 vs 2.417 | < | PASSED |
| [hold-out] damped FDE@1 below baseline, brake (m) | 2.641 vs 2.670 | < | PASSED |
| [hold-out] damped FDE@1 no worse than baseline, straight (m) | 0.474 vs 0.471 | <= (1e-4 relative tolerance) | FAILED |

Decision: tau_a = 3.0, tau_psi = 3.0 (lowest mean FDE@1..3 on turn+brake on dev, subject to straight FDE@1 not above the baseline)
