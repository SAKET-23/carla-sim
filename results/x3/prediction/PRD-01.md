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
| bare rollout (tau inf) [dev] / vehicle / straight | 900 | 0.296 | 0.852 | 2.107 | 0.562 | 2.409 | 6.906 | 2.107 | 6.906 | 0.759 | 0.000 | 0.000 | n/a | n/a | n/a | 0.417 |
| bare rollout (tau inf) [dev] / vehicle / turn | 1200 | 0.571 | 1.609 | 3.290 | 1.198 | 4.122 | 9.029 | 3.290 | 9.029 | 0.922 | 0.000 | 0.000 | n/a | n/a | n/a | 0.418 |
| bare rollout (tau inf) [dev] / vehicle / brake | 300 | 1.378 | 3.560 | 6.763 | 2.816 | 8.597 | 17.337 | 6.763 | 17.337 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.420 |
| damped physics (tuned) [dev] / vehicle / straight | 900 | 0.293 | 0.835 | 2.065 | 0.553 | 2.355 | 6.780 | 2.065 | 6.780 | 0.734 | 0.000 | 0.000 | n/a | n/a | n/a | 0.412 |
| damped physics (tuned) [dev] / vehicle / turn | 1200 | 0.585 | 1.726 | 3.611 | 1.251 | 4.532 | 10.026 | 3.611 | 10.026 | 0.977 | 0.000 | 0.000 | n/a | n/a | n/a | 0.412 |
| damped physics (tuned) [dev] / vehicle / brake | 300 | 1.372 | 3.517 | 6.651 | 2.794 | 8.452 | 17.001 | 6.651 | 17.001 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.411 |
| straight-line baseline [hold-out] / vehicle / straight | 900 | 0.264 | 0.738 | 1.909 | 0.471 | 2.119 | 6.505 | 1.909 | 6.505 | 0.692 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [hold-out] / vehicle / turn | 1200 | 1.025 | 3.240 | 6.481 | 2.417 | 8.409 | 16.999 | 6.481 | 16.999 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [hold-out] / vehicle / brake | 300 | 1.325 | 3.370 | 6.416 | 2.670 | 8.112 | 16.555 | 6.416 | 16.555 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| bare rollout (tau inf) [hold-out] / vehicle / straight | 900 | 0.293 | 0.840 | 2.079 | 0.548 | 2.373 | 6.832 | 2.079 | 6.832 | 0.762 | 0.000 | 0.000 | n/a | n/a | n/a | 0.414 |
| bare rollout (tau inf) [hold-out] / vehicle / turn | 1200 | 0.587 | 1.631 | 3.307 | 1.227 | 4.143 | 9.034 | 3.307 | 9.034 | 0.907 | 0.000 | 0.000 | n/a | n/a | n/a | 0.416 |
| bare rollout (tau inf) [hold-out] / vehicle / brake | 300 | 1.368 | 3.518 | 6.676 | 2.785 | 8.481 | 17.110 | 6.676 | 17.110 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.414 |
| damped physics (tuned) [hold-out] / vehicle / straight | 900 | 0.290 | 0.824 | 2.041 | 0.540 | 2.321 | 6.731 | 2.041 | 6.731 | 0.741 | 0.000 | 0.000 | n/a | n/a | n/a | 0.417 |
| damped physics (tuned) [hold-out] / vehicle / turn | 1200 | 0.602 | 1.755 | 3.648 | 1.282 | 4.579 | 10.086 | 3.648 | 10.086 | 0.983 | 0.000 | 0.000 | n/a | n/a | n/a | 0.417 |
| damped physics (tuned) [hold-out] / vehicle / brake | 300 | 1.362 | 3.481 | 6.583 | 2.766 | 8.359 | 16.837 | 6.583 | 16.837 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.417 |
| straight-line baseline [dev, oracle input] / vehicle / straight | 900 | 0.062 | 0.497 | 1.671 | 0.213 | 1.842 | 6.333 | 1.671 | 6.333 | 0.667 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [dev, oracle input] / vehicle / turn | 1200 | 0.829 | 2.929 | 6.061 | 2.123 | 7.881 | 16.277 | 6.061 | 16.277 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| straight-line baseline [dev, oracle input] / vehicle / brake | 300 | 0.578 | 2.152 | 4.728 | 1.500 | 6.000 | 13.500 | 4.728 | 13.500 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | n/a |
| bare rollout (tau inf) [dev, oracle input] / vehicle / straight | 900 | 0.062 | 0.497 | 1.671 | 0.213 | 1.842 | 6.333 | 1.671 | 6.333 | 0.667 | 0.000 | 0.000 | n/a | n/a | n/a | 0.415 |
| bare rollout (tau inf) [dev, oracle input] / vehicle / turn | 1200 | 0.054 | 0.423 | 1.380 | 0.187 | 1.548 | 5.116 | 1.380 | 5.116 | 0.525 | 0.000 | 0.000 | n/a | n/a | n/a | 0.412 |
| bare rollout (tau inf) [dev, oracle input] / vehicle / brake | 300 | 0.314 | 1.172 | 2.573 | 0.817 | 3.266 | 7.349 | 2.573 | 7.349 | 0.990 | 0.000 | 0.000 | n/a | n/a | n/a | 0.412 |
| damped physics (tuned) [dev, oracle input] / vehicle / straight | 900 | 0.062 | 0.497 | 1.671 | 0.213 | 1.842 | 6.333 | 1.671 | 6.333 | 0.667 | 0.000 | 0.000 | n/a | n/a | n/a | 0.419 |
| damped physics (tuned) [dev, oracle input] / vehicle / turn | 1200 | 0.096 | 0.642 | 1.827 | 0.318 | 2.197 | 6.149 | 1.827 | 6.149 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.415 |
| damped physics (tuned) [dev, oracle input] / vehicle / brake | 300 | 0.332 | 1.305 | 2.998 | 0.877 | 3.748 | 8.899 | 2.998 | 8.899 | 1.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0.415 |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| [dev] damped FDE@1 below baseline, turn (m) | 1.251 vs 2.395 | < | PASSED |
| [dev] damped FDE@1 below baseline, brake (m) | 2.794 vs 2.676 | < | FAILED |
| [dev] damped FDE@1 no worse than baseline, straight (m) | 0.553 vs 0.477 | <= (1e-4 relative tolerance) | FAILED |
| [hold-out] damped FDE@1 below baseline, turn (m) | 1.282 vs 2.417 | < | PASSED |
| [hold-out] damped FDE@1 below baseline, brake (m) | 2.766 vs 2.670 | < | FAILED |
| [hold-out] damped FDE@1 no worse than baseline, straight (m) | 0.540 vs 0.471 | <= (1e-4 relative tolerance) | FAILED |

Decision: tau_a = 3.0, tau_psi = 3.0 (lowest mean FDE@1..3 on turn+brake on dev, subject to straight FDE@1 not above the baseline). Straight FAILS from tracker yaw-rate noise (the oracle-input rows pass). Shrinking the yaw rate by the CTRV probability and its SNR was tried and rejected: dev straight 0.482 vs 0.477 but turn FDE@1 1.810 vs 1.252 m (hold-out 1.836 vs 1.283) and PRD-04 pooled 2 s coverage 0.715 vs 0.766

## D6 tried and reverted (2026-12-05)

Rolling each IMM model out from its own state (commits 72b854d, 14470e6, reverted in 1b32b4f, fda4671) gave dev FDE@1 straight/turn/brake 0.553/1.251/2.794 -> 0.604/1.087/2.854 (hold-out 0.540/1.282/2.766 -> 0.583/1.117/2.803), PRD-04 pooled union coverage at 1/2/3 s 0.903/0.766/0.654 -> 0.906/0.757/0.656, PRD-06 FN 0.0163 -> 0.0143 and FA 0.0301 -> 0.0320, and PRD-09 p99 2.87 -> 3.60 ms with lanes and 1.04 -> 1.82 ms without. Cause: the IMM never makes CV the most probable model (straight: CA 440, CTRV 460, CV 0 argmax scans), so the most probable per-model hypothesis on a straight is worse than the combined one (CV alone 0.482), and the union adds no coverage because turn and brake onset errors lie outside every hypothesis. The D8 retune of the IMM noise (TRK-02 note) could not change the model identification within the speed and NIS constraints. Pass/fail is unchanged by D6 (turn passes, brake and straight fail), PRD-04 did not improve and PRD-09 cost 0.7-0.8 ms: reverted to the single combined hypothesis.
