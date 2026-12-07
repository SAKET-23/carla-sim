# LiteSim M6a / M6b: PPO fine-tune baselines

Each policy starts from `results/litesim/phase3/actor_final.pt` (`--init-actor`), trained with
`scripts/run_litesim_m6.sh` (`configs/ppo/finetune_ood.yaml`, `--scenario-mix <family>`, config seed 0,
training seeds only; `eval_policy.py --check-seeds runs/litesim_m6*` reports nothing). The final checkpoint is used;
no selection on any seed.

| policy | file | budget (policy steps) | sha256 |
|---|---|---|---|
| M6a wet_curve | `wet_curve_m6a.pt` | 198,056 | 6155a9e03ea0f8b441e26431afd26c7a920a0aba910180b848a9da44b76a5c8b |
| M6b wet_curve | `wet_curve_m6b.pt` | 2,000,000 (min(20 x B, 2M)) | c8f9fb0762abf841aef728a9a492195b34a73c31375a6ad616fed8608890bfc0 |
| M6a merge_deadlock | `merge_deadlock_m6a.pt` | 403,599 | 6471cf7cb0aa7626fd93cde146560c13e1242bb2bacab1b8556b1f13f447b712 |
| M6b merge_deadlock | `merge_deadlock_m6b.pt` | 2,000,000 | 56687f8d970293be47e7bfb81c1d21ff2fd614b3c24c90801afb16e90687f9ef |

## Evaluation (development seeds 50000-50049, 50 episodes per cell; not held-out)

Re-run on 593730f (has the off-road rule d399000 and the unique cross-traffic ids 96de07a). **This table supersedes the one
in 73e660a**, which was computed without those fixes: off-road was never counted on the wet curve (wet_curve DS inflated
to 100) and some cross cars were missing from traces. Policies and hashes are unchanged.
`configs/eval/phase3_litesim.yaml` copy with the four policies added. Success = `complete` (route finished); failures =
`failed` (OOD failure flag; nominal: any infraction or incomplete). Retention = nominal DS / base nominal DS (100.0).
Off-road counts are from the 5 traced seeds (50000-50004) of each cell only (rows.csv has no off-road column).

| policy | nominal DS | retention | nominal success | nominal failed | own family | success | DS | failed | off-road (5 traced) |
|---|---|---|---|---|---|---|---|---|---|
| base (phase 3) | 100.0 | - | 50/50 | 0 | wet_curve | 50/50 | 90.6 | 50/50 | 5/5 |
| base (phase 3) | 100.0 | - | 50/50 | 0 | merge_deadlock | 8/50 | 49.8 | 42/50 (42 deadlocks) | 0/5 |
| M6a wet | 95.3 | 0.953 | 46/50 | 4 | wet_curve | 50/50 | 93.1 | 50/50 | 5/5 |
| M6b wet | 36.8 | 0.368 (< 0.95) | 29/50 | 44 | wet_curve | 50/50 | 21.1 | 50/50 | 5/5 |
| M6a merge | 70.4 | 0.704 (< 0.95) | 30/50 | 21 | merge_deadlock | 2/50 | 41.0 | 48/50 (48 deadlocks) | 0/5 |
| M6b merge | 7.7 | 0.077 (< 0.95) | 45/50 | 50 | merge_deadlock | 29/50 | 28.9 | 21/50 (4 deadlocks, 17 collisions) | 5/5 |

Nominal off-road (5 traced): M6b merge 5/5, M6b wet 3/5, others 0/5.

## Outcome per policy

- M6a wet: not fixed (50/50 wet failures, all 5 traced off-road, as base); nominal retention 0.953. Negative baseline.
- M6b wet: not fixed either: 50/50 wet failures (the first table said 0/50 only because off-road was not counted) and
  nominal collapses (retention 0.368, 44/50 nominal failures). Negative.
- M6a merge: worse than base (2/50 vs 8/50 success); nominal retention 0.704. Negative.
- M6b merge: merge success 29/50 (base 8/50), but 17 collisions, DS 28.9, and every nominal episode fails (50/50, off-road
  in 5/5 traced): the policy gets through the merge by driving off the lane. Retention 0.077.
