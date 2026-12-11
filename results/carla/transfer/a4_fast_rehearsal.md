# A4 wet_curve_fast: LiteSim rehearsal

This is the LiteSim rehearsal of the CARLA design, not the CARLA result.

LiteSim wet_curve, speed limit 13.89 m/s, grip mu 0.35, entry speed np.random.default_rng(seed).uniform(12, 14),
LTV-MPC + safety layer, success = not ood_failed.

| seed | base | edited | random |
|---|---|---|---|
| 9930 | FAIL | pass | FAIL |
| 9931 | FAIL | pass | FAIL |
| 9932 | FAIL | pass | FAIL |
| 9933 | FAIL | pass | FAIL |
| 9934 | FAIL | pass | FAIL |
| 9935 | FAIL | pass | FAIL |
| 9936 | FAIL | pass | FAIL |
| 9937 | FAIL | pass | FAIL |
| 9938 | FAIL | pass | FAIL |
| 9939 | FAIL | pass | FAIL |
| 9940 | FAIL | pass | FAIL |
| 9941 | FAIL | pass | FAIL |
| 9942 | FAIL | pass | FAIL |
| 9943 | FAIL | pass | FAIL |
| 9944 | FAIL | pass | FAIL |
| 9945 | FAIL | pass | FAIL |
| 9946 | FAIL | pass | FAIL |
| 9947 | FAIL | pass | FAIL |
| 9948 | FAIL | pass | FAIL |
| 9949 | FAIL | pass | FAIL |
| 9950 | FAIL | pass | FAIL |
| 9951 | FAIL | pass | FAIL |
| 9952 | FAIL | pass | FAIL |
| 9953 | FAIL | pass | FAIL |
| 9954 | FAIL | pass | FAIL |
| 9955 | FAIL | pass | FAIL |
| 9956 | FAIL | pass | FAIL |
| 9957 | FAIL | pass | FAIL |
| 9958 | FAIL | pass | FAIL |
| 9959 | FAIL | pass | FAIL |

- base: 0/30 pass
- edited: 30/30 pass
- random: 0/30 pass
- McNemar exact, base vs edited: p = 1.863e-09
- McNemar exact, edited vs random: p = 1.863e-09
