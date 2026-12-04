# PRD-03: Cut-in recognition and logistic fit

Data: (a) 200 cut-in seeds (A1 generator) + one wobble partner each for the fit, 100 test seeds; target in the left lane, graph two lanes y = 0 and 3.5; boxes + IMM tracker. A result about our generator; turn indicators are not in the perception output. (b) LiteSim has no cut-in actor, so no LiteSim cut-in data exist here

Pass bar: prob > 0.5 at least 0.5 s before crossing in >= 80 % of test seeds; wobble never above 0.3

Verdict: **fail**

Table (topics/prediction.md 4.5):

| Method / class / regime | N | ADE@1 | ADE@2 | ADE@3 | FDE@1 | FDE@2 | FDE@3 | minADE@3 | minFDE@3 | miss | NLL | Brier | cut-in rec | FN rate | FA rate | ms/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lane-change hypothesis, test seeds / vehicle / cut-in | 1236 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 3.729 | 0.159 | 0.850 | n/a | n/a | n/a |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| prob > 0.5 at least 0.5 s before crossing, share of test cut-ins | 0.850 (recognisable at all: 0.850 of seeds had a confirmed track by t_cross - 0.5 s) (the bar stays; seeds that cross before the tracker confirms cannot be recognised by any method) | >= 0.80 | PASSED |
| wobble (lane keeping, amplitude <= 0.3 m), highest lane-change probability over test seeds | 1.000 (21 of 100 wobble seeds exceed 0.3) | <= 0.3 | FAILED |
| junction branches: fitted held-out NLL below uniform | 0.697 vs 1.099 (accuracy 0.60 vs 0.33) (our generator's cues, not real drivers) | reported, no pass bar | PASSED |

Decision: negative-sample weight 1.0 (train recognition / wobble max per weight: 1.0: 0.81/1.00, 3.0: 0.81/1.00, 10.0: 0.73/1.00, 30.0: 0.60/1.00, 100.0: 0.46/0.89, 300.0: 0.32/0.49); w = (-5.3147, -0.0553, 11.0482, 1.0709); yaw_gain = 16.488, decel_gain = 0.563, yaw_clip unchanged at 0.5. yaw_gain check: not bang-bang (typical |yaw rate| 0.15 rad/s gives 2.5 logits, the 0.5 clip gives 8); gains 2 and 5 with decel refitted give held-out NLL 0.896 and 0.800 against 0.697, so 16.5 is kept

Junction: {"nll_uniform_test": 1.0986122886681096, "nll_fitted_test": 0.696821253826955, "acc_uniform_test": 0.3333333333333333, "acc_fitted_test": 0.604, "n_train": 1000, "n_test": 500}

Sweep: {"1.0": {"w": [-5.314742865096608, -0.055265936815552766, 11.048183302503224, 1.070894520216731], "train_recognition": 0.81, "train_wobble_max": 1.0}, "3.0": {"w": [-5.768558401959109, -0.22786543218278418, 9.722730915489123, 1.149968155961529], "train_recognition": 0.81, "train_wobble_max": 1.0}, "10.0": {"w": [-6.171330544547244, -0.45035872214298484, 8.001592166375174, 1.3711051101996945], "train_recognition": 0.73, "train_wobble_max": 1.0}, "30.0": {"w": [-6.532817546122138, -0.42802097299383757, 5.979784746030019, 1.641822703093245], "train_recognition": 0.605, "train_wobble_max": 1.0}, "100.0": {"w": [-7.114755467864685, -0.015393042515448388, 3.326847155628885, 1.8288973367982577], "train_recognition": 0.455, "train_wobble_max": 0.8894827827119485}, "300.0": {"w": [-7.859449603885275, 0.29886852181187007, 1.5814638786579032, 1.6928757134940222], "train_recognition": 0.315, "train_wobble_max": 0.4878225115176346}}
