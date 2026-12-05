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

## D7: track age gate (lane-change evidence ignored while TrackDetail.age_s < 0.5 s)

| | early detection (bar >= 0.80) | wobble max (bar <= 0.3) | wobble seeds over 0.3 |
|---|---|---|---|
| before | 0.850 PASSED | 0.800 FAILED | 19 of 100 |
| after (same weights, not refitted) | 0.580 FAILED | 0.800 FAILED | 16 of 100 |

Verdict stays **fail**, now on both clauses. The gate does not remove the wobble: the remaining exceedances occur at track
ages 0.5 to 2.6 s (seeds 214, 222, 242, 244 ...), so they come from the tracker's lateral-speed noise and lag on a real 0.3 m
wobble, not only the birth transient. It also costs early detection: cut-ins crossing soon after birth were recognised from
the young track's offset. No bar was changed and the weights were not refitted. PRD-04 (pooled 1/2/3 s coverage 0.902/0.764/0.656
against 0.903/0.766/0.654 before, same verdicts) and PRD-06 (false-negative rate 0.0153 against 0.0163, false-alarm 0.0283
against 0.0301, same verdicts) are unchanged within noise.
