# PRD-06: Collision coverage and false alarms

Data: (b) LiteSim ActorManager scenes with a fixed straight ego trajectory at 10 m/s (lead braking, pedestrian crossing, cross_stream at a junction (the 'oncoming junction' stand-in), a dense 8-object scene) plus the synthetic cut-in generator (LiteSim has no cut-in actor); boxes + IMM tracker; dev seeds 0-39, test 100-139; conflict = within 2 m (+ radius for hypotheses) of the ego at the same step; kinematic ego, not a full LiteSim episode (no MP4)

Pass bar: false-negative rate below the straight-line baseline; false-alarm rate reported; no slot starvation with 8 objects

Verdict: **pass**

Table (topics/prediction.md 4.5):

| Method / class / regime | N | ADE@1 | ADE@2 | ADE@3 | FDE@1 | FDE@2 | FDE@3 | minADE@3 | minFDE@3 | miss | NLL | Brier | cut-in rec | FN rate | FA rate | ms/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| straight-line baseline [test] / vehicle+pedestrian / all four scenarios | 42330 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.198 | 0.004 | n/a |
| predictor [test] / vehicle+pedestrian / all four scenarios | 42330 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.014 | 0.032 | n/a |
| straight-line baseline [test] / vehicle+pedestrian / lead_braking | 3920 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.114 | 0.007 | n/a |
| predictor [test] / vehicle+pedestrian / lead_braking | 3920 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.032 | 0.065 | n/a |
| straight-line baseline [test] / vehicle+pedestrian / crossing | 3797 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.339 | 0.014 | n/a |
| predictor [test] / vehicle+pedestrian / crossing | 3797 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.000 | 0.106 | n/a |
| straight-line baseline [test] / vehicle+pedestrian / junction | 34105 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.111 | 0.003 | n/a |
| predictor [test] / vehicle+pedestrian / junction | 34105 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.000 | 0.019 | n/a |
| straight-line baseline [test] / vehicle+pedestrian / cutin | 508 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.036 | 0.029 | n/a |
| predictor [test] / vehicle+pedestrian / cutin | 508 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.000 | 0.346 | n/a |

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| false-negative rate below the straight-line baseline (test seeds, all four scenarios) | 0.0143 vs 0.1980 (3075 true conflicts of 42330 object-scans) | < | PASSED |
| false-alarm rate (reported) | 0.0320 vs baseline 0.0041 | reported, no pass bar | PASSED |
| no slot starvation, dense scene (about 8 objects, 4 slots, ticks with a starved true conflict) | 0 of 61 ticks with a flagged conflict (mean tracked objects per scan 8.0) | 0 | PASSED |
| no slot starvation with keep specs competing (dense scene: yields for flagged objects, keeps for unflagged objects within 6 m longitudinally and 4 m laterally) | 0 of 65 ticks with a starved true conflict, 0 with a starved alongside object (more than 4 alongside objects cannot all be served) | 0 and 0 | PASSED |

Decision: r_max = 2.0, spec_prob_min = 0.15: among the dev grid r_max in [2.0, 3.0, 4.0] x p_min in (0.15, 0.2) with FN below the baseline and no starvation, the lowest false-alarm rate (ties: smaller r_max); the starvation pass depends on this choice: at r_max 4.0, p_min 0.15 (the design guard and the shipped threshold) the test dense scene has 0 of 61 ticks starved (yields only); MPCConfig.spec_prob_min is not edited by this task (not in its file list), the orchestrator applies it

## D6 before and after

| | before | after |
|---|---|---|
| false-negative rate (test, all four scenarios) | 0.0163 | 0.0143 |
| false-alarm rate | 0.0301 | 0.0320 |
| starvation, dense scene (4 slots, yields) | 0 of 61 ticks | 0 of 61 ticks |
| starvation with keep specs | 0 of 65 ticks, 0 alongside | 0 of 65 ticks, 0 alongside |

The slot count stays 4: models below p_min = 0.15 get no hypothesis, so an object rarely emits more than two, and every check still passes.
