# PRD-03: Cut-in recognition and logistic fit

Data: (a) 200 cut-in seeds (A1 generator) + one wobble partner each for the fit, 100 test seeds; target in the left lane, graph two lanes y = 0 and 3.5; boxes + IMM tracker. A result about our generator; turn indicators are not in the perception output. (b) LiteSim has no cut-in actor, so no LiteSim cut-in data exist here

Pass bar: prob > 0.5 at least 0.5 s before crossing in >= 80 % of test seeds; wobble never above 0.3

Verdict: **fail**

Table (topics/prediction.md 4.5):

| Method / class / regime | N | ADE@1 | ADE@2 | ADE@3 | FDE@1 | FDE@2 | FDE@3 | minADE@3 | minFDE@3 | miss | NLL | Brier | cut-in rec | FN rate | FA rate | ms/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lane-change hypothesis, test seeds / vehicle / cut-in | 1236 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 3.819 | 0.160 | 0.850 | n/a | n/a | n/a |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| prob > 0.5 at least 0.5 s before crossing, share of test cut-ins | 0.850 (recognisable at all: 0.850 of seeds had a confirmed track by t_cross - 0.5 s) (the bar stays; seeds that cross before the tracker confirms cannot be recognised by any method) | >= 0.80 | PASSED |
| wobble (lane keeping, amplitude <= 0.3 m), highest lane-change probability over test seeds | 0.800 (19 of 100 wobble seeds exceed 0.3) | <= 0.3 | FAILED |
| junction branches: fitted held-out NLL below uniform | 0.697 vs 1.099 (accuracy 0.60 vs 0.33) (our generator's cues, not real drivers) | reported, no pass bar | PASSED |

Decision: negative-sample weight 1.0 (train recognition / wobble max per weight: 1.0: 0.81/0.76, 3.0: 0.81/0.62, 10.0: 0.76/0.43, 30.0: 0.64/0.28, 100.0: 0.46/0.15, 300.0: 0.23/0.00); w = (-2.8613, 0.0, 8.2992, 1.1414); yaw_gain = 16.488, decel_gain = 0.563, yaw_clip unchanged at 0.5. yaw_gain check: not bang-bang (typical |yaw rate| 0.15 rad/s gives 2.5 logits, the 0.5 clip gives 8); gains 2 and 5 with decel refitted give held-out NLL 0.896 and 0.800 against 0.697, so 16.5 is kept

Junction: {"nll_uniform_test": 1.0986122886681096, "nll_fitted_test": 0.696821253826955, "acc_uniform_test": 0.3333333333333333, "acc_fitted_test": 0.604, "n_train": 1000, "n_test": 500}

Sweep: {"1.0": {"w": [-2.861312728133725, 0.0, 8.29924389903395, 1.1414148319927737], "train_recognition": 0.81, "train_wobble_max": 0.7584965019889424}, "3.0": {"w": [-3.8829220606412362, 0.0, 7.79887851708174, 1.5084272365933122], "train_recognition": 0.81, "train_wobble_max": 0.6199796727148564}, "10.0": {"w": [-4.880263332926765, 0.0, 6.782917138846868, 1.8748305161668035], "train_recognition": 0.76, "train_wobble_max": 0.42750735184328803}, "30.0": {"w": [-5.706222382856047, 0.0, 5.287970423799395, 2.317419775868637], "train_recognition": 0.635, "train_wobble_max": 0.28189060273930827}, "100.0": {"w": [-6.617541897776948, 0.233538010948478, 3.329855999198014, 2.533103515707995], "train_recognition": 0.46, "train_wobble_max": 0.15311593622831202}, "300.0": {"w": [-7.443288047373674, 0.5790902405576862, 1.8582459348117812, 2.0873179753519286], "train_recognition": 0.235, "train_wobble_max": 0.0}}

## D7: two attempts at the wobble clause, both rejected (code unchanged, wobble stays FAILED)

Rule fixed before running: refit weights (>= 0) on the dev seeds 0-199 only with the script's existing negative-weight sweep,
score once on the test seeds 200-299, no iteration on test numbers; keep a variant only if it does not lower early detection
below 0.80 and improves the wobble clause.

| variant | early detection (bar >= 0.80) | wobble max (bar <= 0.3) | wobble seeds over 0.3 |
|---|---|---|---|
| shipped (1 sigma offset discount) | 0.850 | 0.800 | 19 of 100 |
| age gate, lane-change evidence ignored while track age < 0.5 s | 0.580 | 0.800 | 16 of 100 |
| noise-normalised z_v = v_lat / sd_v, z_d = offset toward marking / sd_d, weights refitted on dev | 0.850 | 1.000 | 20 of 100 |

Neither variant improves on the shipped one, so the shipped code stays. Root cause: the tracker's lateral velocity and offset
noise is not small against a 0.3 m wobble at any track age (exceedances occur at ages 0.5-2.6 s), and the normalisation removes
the noise sigma from the feature but the logistic still maps a 1-2 sigma excursion to a probability above 0.3. The wobble clause
stays FAILED. Tracker-side fix (proposed, not done): smooth the lateral state in the lane frame (a lane-frame Kalman filter with a
small lateral process noise) so the lateral speed noise falls below about 0.1 m/s. PRD-04 and PRD-06 are unaffected, as no code changed.
