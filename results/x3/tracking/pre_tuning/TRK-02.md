# TRK-02: IMM vs CV on straight-turn-brake

Data: (a) synthetic straight_turn_brake

Pass bar: speed RMSE IMM < CV in turn and brake, within 5 % on straight; mu switches

Verdict: **fail**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| turn speed RMSE imm vs cv (m/s) | 0.199 vs 0.640 | imm < cv | PASSED |
| brake speed RMSE imm vs cv (m/s) | 0.958 vs 0.924 | imm < cv | FAILED |
| straight speed RMSE imm / cv | 0.294 / 0.557 = 0.527 | <= 1.05 | PASSED |
| mean mu in 1-4 s: CV dominant | mu(CV,CA,CTRV) = [0.113, 0.551, 0.335] | CV highest | FAILED |
| mean mu in 5-8 s: CTRV dominant | mu(CV,CA,CTRV) = [0.135, 0.342, 0.522] | CTRV highest | PASSED |
| mean mu in 9-12 s: CA dominant | mu(CV,CA,CTRV) = [0.129, 0.609, 0.262] | CA highest | PASSED |
