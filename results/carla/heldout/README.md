# SR-1 held-out CARLA matrix

150 runs: 5 routes x 3 sources x seeds 100000–100009, run once (a second try only after a CARLA server crash). NMPC + safety layer. PASSED = route complete, DS 100, no infraction.

## Pass rate (k/n, Wilson 95 % CI, mean driving score)

| route | policy | expert | constant |
|---|---|---|---|
| town01 | 5/7 [0.36, 0.92] DS 77.3 | 5/6 [0.44, 0.97] DS 88.2 | 5/6 [0.44, 0.97] DS 87.6 |
| town10hd | 10/10 [0.72, 1.00] DS 100.0 | 10/10 [0.72, 1.00] DS 100.0 | 9/10 [0.60, 0.98] DS 92.4 |
| highway | 8/10 [0.49, 0.94] DS 80.0 | 8/10 [0.49, 0.94] DS 80.0 | 8/10 [0.49, 0.94] DS 80.0 |
| wet | 10/10 [0.72, 1.00] DS 100.0 | 10/10 [0.72, 1.00] DS 100.0 | 10/10 [0.72, 1.00] DS 100.0 |
| merge | 7/10 [0.40, 0.89] DS 79.7 | 5/10 [0.24, 0.76] DS 70.5 | 9/10 [0.60, 0.98] DS 95.9 |
| **all** | 40/47 [0.72, 0.93] DS 88.0 | 38/46 [0.69, 0.91] DS 87.7 | 41/46 [0.77, 0.95] DS 91.5 |

## Paired comparison (McNemar exact, Holm-corrected over all rows)

| pair | scope | n pairs | only first passes | only second passes | p | Holm p |
|---|---|---|---|---|---|---|
| policy vs expert | town01 | 6 | 0 | 0 | 1.000 | 1.000 |
| policy vs expert | town10hd | 10 | 0 | 0 | 1.000 | 1.000 |
| policy vs expert | highway | 10 | 0 | 0 | 1.000 | 1.000 |
| policy vs expert | wet | 10 | 0 | 0 | 1.000 | 1.000 |
| policy vs expert | merge | 10 | 2 | 0 | 0.500 | 1.000 |
| policy vs expert | all | 46 | 2 | 0 | 0.500 | 1.000 |
| policy vs constant | town01 | 6 | 1 | 1 | 1.000 | 1.000 |
| policy vs constant | town10hd | 10 | 1 | 0 | 1.000 | 1.000 |
| policy vs constant | highway | 10 | 0 | 0 | 1.000 | 1.000 |
| policy vs constant | wet | 10 | 0 | 0 | 1.000 | 1.000 |
| policy vs constant | merge | 10 | 1 | 3 | 0.625 | 1.000 |
| policy vs constant | all | 46 | 3 | 4 | 1.000 | 1.000 |
| expert vs constant | town01 | 6 | 1 | 1 | 1.000 | 1.000 |
| expert vs constant | town10hd | 10 | 1 | 0 | 1.000 | 1.000 |
| expert vs constant | highway | 10 | 0 | 0 | 1.000 | 1.000 |
| expert vs constant | wet | 10 | 0 | 0 | 1.000 | 1.000 |
| expert vs constant | merge | 10 | 1 | 5 | 0.219 | 1.000 |
| expert vs constant | all | 46 | 3 | 6 | 0.508 | 1.000 |

## Runs that did not pass

| run | status | completion | DS | infractions | tries | video |
|---|---|---|---|---|---|---|
| highway_constant_100000 | FAILED | 0.0 | 0.0 | blocked=1 | 1 | yes |
| highway_constant_100006 | FAILED | 0.0 | 0.0 | blocked=1 | 2 | yes |
| highway_expert_100000 | FAILED | 0.0 | 0.0 | blocked=1 | 1 | yes |
| highway_expert_100006 | FAILED | 0.0 | 0.0 | blocked=1 | 1 | yes |
| highway_policy_100000 | FAILED | 0.0 | 0.0 | blocked=1 | 1 | yes |
| highway_policy_100006 | FAILED | 0.0 | 0.0 | blocked=1 | 1 | yes |
| merge_constant_100006 | FAILED | 0.83 | 59.3 | timeout=1 | 1 | yes |
| merge_expert_100000 | FAILED | 0.638 | 45.6 | timeout=1 | 1 | yes |
| merge_expert_100003 | FAILED | 0.633 | 45.2 | timeout=1 | 1 | yes |
| merge_expert_100005 | FAILED | 0.64 | 45.7 | timeout=1 | 1 | yes |
| merge_expert_100008 | FAILED | 0.626 | 44.7 | timeout=1 | 1 | yes |
| merge_expert_100009 | FAILED | 0.339 | 24.2 | timeout=1 | 1 | yes |
| merge_policy_100003 | FAILED | 0.681 | 48.7 | timeout=1 | 1 | yes |
| merge_policy_100005 | FAILED | 0.395 | 28.2 | timeout=1 | 1 | yes |
| merge_policy_100009 | FAILED | 0.281 | 20.0 | timeout=1 | 1 | yes |
| town01_constant_100001 | FAILED | 0.435 | 25.6 | collision_vehicle=1 | 1 | yes |
| town01_constant_100003 | NO RESULT | None | None |  | 2 | no |
| town01_constant_100004 | NO RESULT | None | None |  | 2 | no |
| town01_constant_100005 | NO RESULT | None | None |  | 2 | no |
| town01_constant_100008 | NO RESULT | None | None |  | 2 | no |
| town01_expert_100003 | NO RESULT | None | None |  | 2 | no |
| town01_expert_100004 | NO RESULT | None | None |  | 2 | no |
| town01_expert_100005 | NO RESULT | None | None |  | 2 | no |
| town01_expert_100007 | FAILED | 0.408 | 29.1 | timeout=1 | 1 | yes |
| town01_expert_100008 | NO RESULT | None | None |  | 2 | no |
| town01_policy_100003 | FAILED | 0.193 | 11.4 | collision_vehicle=1 | 1 | yes |
| town01_policy_100004 | NO RESULT | None | None |  | 2 | no |
| town01_policy_100005 | NO RESULT | None | None |  | 2 | no |
| town01_policy_100007 | FAILED | 0.412 | 29.4 | timeout=1 | 1 | yes |
| town01_policy_100008 | NO RESULT | None | None |  | 2 | no |
| town10hd_constant_100002 | FAILED | 0.406 | 23.9 | collision_vehicle=1 | 2 | yes |

## Notes

- Commit c3d08ae (tag `sr1-heldout-freeze`), pods carla A5000 x3, 2026-12-10. Ledger purpose `sr1_carla_heldout`.
- NO RESULT (11 runs, Town01 seeds 100003/100004/100005/100008): the CARLA 0.9.16 server segfaults (signal 11) at the same point of these episodes on every try (~10 s in, ego driving normally); not counted as pass or fail.
- Highway seeds 100000 and 100006 fail for all three sources the same way: the CARLA route built for the seed turns into the roadside barrier a few metres after spawn; the car holds still (no collision) until the 180 s block limit.
- Videos (one per run, chase + BEV with the planned path) are kept outside the repo: `~/carla-evidence/2026-12-10/sr1_heldout/`.
