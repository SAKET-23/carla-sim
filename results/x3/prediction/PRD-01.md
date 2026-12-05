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
| bare rollout (tau inf) [dev] / vehicle / straight | 900 | 0.318 | 0.922 | 2.241 | 0.617 | 2.581 | 7.249 | 1.786 | 5.925 | 0.642 | 0.738 | 0.272 | n/a | n/a | n/a | 0.456 |
| bare rollout (tau inf) [dev] / vehicle / turn | 1200 | 0.515 | 1.467 | 3.139 | 1.063 | 3.846 | 9.055 | 2.956 | 8.390 | 0.893 | 0.476 | 0.159 | n/a | n/a | n/a | 0.450 |
| bare rollout (tau inf) [dev] / vehicle / brake | 300 | 1.400 | 3.663 | 6.965 | 2.889 | 8.880 | 17.824 | 6.146 | 15.817 | 1.000 | 0.847 | 0.325 | n/a | n/a | n/a | 0.450 |
| damped physics (tuned) [dev] / vehicle / straight | 900 | 0.315 | 0.895 | 2.171 | 0.604 | 2.493 | 7.026 | 1.805 | 6.032 | 0.642 | 0.736 | 0.271 | n/a | n/a | n/a | 0.454 |
| damped physics (tuned) [dev] / vehicle / turn | 1200 | 0.522 | 1.505 | 3.198 | 1.087 | 3.957 | 9.076 | 3.085 | 8.733 | 0.943 | 0.416 | 0.133 | n/a | n/a | n/a | 0.446 |
| damped physics (tuned) [dev] / vehicle / brake | 300 | 1.390 | 3.593 | 6.786 | 2.854 | 8.648 | 17.285 | 6.171 | 15.932 | 1.000 | 0.843 | 0.323 | n/a | n/a | n/a | 0.448 |
| straight-line baseline [hold-out] / vehicle / straight | 900 | 0.264 | 0.738 | 1.909 | 0.471 | 2.119 | 6.505 | 1.909 | 6.505 | 0.692 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [hold-out] / vehicle / turn | 1200 | 1.025 | 3.240 | 6.481 | 2.417 | 8.409 | 16.999 | 6.481 | 16.999 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [hold-out] / vehicle / brake | 300 | 1.325 | 3.370 | 6.416 | 2.670 | 8.112 | 16.555 | 6.416 | 16.555 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| bare rollout (tau inf) [hold-out] / vehicle / straight | 900 | 0.313 | 0.900 | 2.187 | 0.595 | 2.521 | 7.072 | 1.765 | 5.839 | 0.638 | 0.727 | 0.266 | n/a | n/a | n/a | 0.452 |
| bare rollout (tau inf) [hold-out] / vehicle / turn | 1200 | 0.532 | 1.490 | 3.170 | 1.096 | 3.875 | 9.102 | 2.994 | 8.493 | 0.892 | 0.457 | 0.150 | n/a | n/a | n/a | 0.445 |
| bare rollout (tau inf) [hold-out] / vehicle / brake | 300 | 1.379 | 3.588 | 6.817 | 2.833 | 8.683 | 17.445 | 6.087 | 15.647 | 1.000 | 0.825 | 0.317 | n/a | n/a | n/a | 0.446 |
| damped physics (tuned) [hold-out] / vehicle / straight | 900 | 0.309 | 0.876 | 2.125 | 0.583 | 2.440 | 6.896 | 1.786 | 5.963 | 0.639 | 0.727 | 0.267 | n/a | n/a | n/a | 0.451 |
| damped physics (tuned) [hold-out] / vehicle / turn | 1200 | 0.538 | 1.527 | 3.224 | 1.117 | 3.983 | 9.120 | 3.112 | 8.796 | 0.940 | 0.395 | 0.124 | n/a | n/a | n/a | 0.447 |
| damped physics (tuned) [hold-out] / vehicle / brake | 300 | 1.371 | 3.529 | 6.668 | 2.803 | 8.488 | 17.005 | 6.126 | 15.809 | 1.000 | 0.825 | 0.317 | n/a | n/a | n/a | 0.447 |
| straight-line baseline [dev, oracle input] / vehicle / straight | 900 | 0.062 | 0.497 | 1.671 | 0.213 | 1.842 | 6.333 | 1.671 | 6.333 | 0.667 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [dev, oracle input] / vehicle / turn | 1200 | 0.829 | 2.929 | 6.061 | 2.123 | 7.881 | 16.277 | 6.061 | 16.277 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [dev, oracle input] / vehicle / brake | 300 | 0.578 | 2.152 | 4.728 | 1.500 | 6.000 | 13.500 | 4.728 | 13.500 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| bare rollout (tau inf) [dev, oracle input] / vehicle / straight | 900 | 0.062 | 0.497 | 1.671 | 0.213 | 1.842 | 6.333 | 1.671 | 6.333 | 0.667 | 0.000 | 0.000 | n/a | n/a | n/a | 0.433 |
| bare rollout (tau inf) [dev, oracle input] / vehicle / turn | 1200 | 0.054 | 0.423 | 1.380 | 0.187 | 1.548 | 5.116 | 1.380 | 5.116 | 0.525 | 0.000 | 0.000 | n/a | n/a | n/a | 0.430 |
| bare rollout (tau inf) [dev, oracle input] / vehicle / brake | 300 | 0.314 | 1.172 | 2.573 | 0.817 | 3.266 | 7.349 | 2.573 | 7.349 | 0.990 | 0.000 | 0.000 | n/a | n/a | n/a | 0.427 |
| damped physics (tuned) [dev, oracle input] / vehicle / straight | 900 | 0.062 | 0.497 | 1.671 | 0.213 | 1.842 | 6.333 | 1.671 | 6.333 | 0.667 | 0.000 | 0.000 | n/a | n/a | n/a | 0.431 |
| damped physics (tuned) [dev, oracle input] / vehicle / turn | 1200 | 0.096 | 0.642 | 1.827 | 0.318 | 2.197 | 6.149 | 1.827 | 6.149 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.428 |
| damped physics (tuned) [dev, oracle input] / vehicle / brake | 300 | 0.332 | 1.305 | 2.998 | 0.877 | 3.748 | 8.899 | 2.998 | 8.899 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.426 |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| [dev] damped FDE@1 below baseline, turn (m) | 1.087 vs 2.395 | < | PASSED |
| [dev] damped FDE@1 below baseline, brake (m) | 2.854 vs 2.676 | < | FAILED |
| [dev] damped FDE@1 no worse than baseline, straight (m) | 0.604 vs 0.477 | <= (1e-4 relative tolerance) | FAILED |
| [hold-out] damped FDE@1 below baseline, turn (m) | 1.117 vs 2.417 | < | PASSED |
| [hold-out] damped FDE@1 below baseline, brake (m) | 2.803 vs 2.670 | < | FAILED |
| [hold-out] damped FDE@1 no worse than baseline, straight (m) | 0.583 vs 0.471 | <= (1e-4 relative tolerance) | FAILED |

Decision: tau_a = 3.0, tau_psi = 3.0 (lowest mean FDE@1..3 on turn+brake on dev, subject to straight FDE@1 not above the baseline). Straight FAILS from tracker yaw-rate noise (the oracle-input rows pass). Shrinking the yaw rate by the CTRV probability and its SNR was tried and rejected: dev straight 0.482 vs 0.477 but turn FDE@1 1.810 vs 1.252 m (hold-out 1.836 vs 1.283) and PRD-04 pooled 2 s coverage 0.715 vs 0.766

## D6 before and after (per-model hypotheses, 2026-12-05)

Each IMM model is rolled out from its own state and covariance (CV: no yaw rate, no acceleration; CA: no yaw rate; CTRV: no acceleration) and becomes a hypothesis with prob = mu (models below 0.15 dropped, rest renormalised). FDE uses the most probable hypothesis, as topics/prediction.md 4.5 defines ADE/FDE.

| FDE@1 (m) | dev before | dev after | hold-out before | hold-out after | baseline dev |
|---|---|---|---|---|---|
| straight | 0.553 | 0.604 | 0.540 | 0.583 | 0.477 |
| turn | 1.251 | 1.087 | 1.282 | 1.117 | 2.395 |
| brake | 2.794 | 2.854 | 2.766 | 2.803 | 2.676 |

Still FAILED on brake and straight. Cause (dev diagnostics, FDE@1 per model hypothesis, straight/turn/brake): CV 0.482/2.397/2.717, CA 0.490/2.438/2.507, CTRV 0.638/1.070/3.133; the IMM almost never makes CV the most probable model (argmax counts on straight: CA 440, CTRV 460, CV 0), so the most probable hypothesis on straight is CTRV or CA, which is worse than the CV one. The mu-weighted mean gives 0.557/1.247/2.763, no better than the combined state. Turn improves because the CTRV hypothesis is now the top one without CV/CA leakage. Not tuned further: the bar stays.
