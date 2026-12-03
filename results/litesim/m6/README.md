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

`configs/eval/phase3_litesim.yaml` copy with the four policies added. Success = `complete`; failures = `failed`
(for wet_curve the OOD failure flag, for merge_deadlock deadlock or collision). Retention = nominal DS / base nominal DS (100.0).

| policy | nominal DS | retention | nominal success | own family | success | DS | failed |
|---|---|---|---|---|---|---|---|
| base (phase 3) | 100.0 | - | 50/50 | wet_curve | 50/50 | 100.0 | 50/50 |
| base (phase 3) | 100.0 | - | 50/50 | merge_deadlock | 8/50 | 49.8 | 42/50 (42 deadlocks) |
| M6a wet | 95.3 | 0.953 | 46/50 | wet_curve | 50/50 | 100.0 | 50/50 |
| M6b wet | 72.6 | 0.726 (< 0.95) | 29/50 | wet_curve | 50/50 | 100.0 | 0/50 |
| M6a merge | 70.7 | 0.707 (< 0.95) | 30/50 | merge_deadlock | 2/50 | 41.0 | 48/50 (48 deadlocks) |
| M6b merge | 93.3 | 0.933 (< 0.95) | 45/50 | merge_deadlock | 29/50 | 70.1 | 21/50 (4 deadlocks, 17 collisions) |

Nominal failures: M6a wet 4, M6b wet 21, M6a merge 20 (15 collisions), M6b merge 8.
Route completion is 1.0 in every wet_curve cell, so "success" there says nothing; the failure count is the result.

## Outcome per policy

- M6a wet: not fixed (50/50 wet failures, same as base); nominal retention 0.953. Negative baseline.
- M6b wet: the only policy that fixes its family (0/50 wet failures), at a large nominal cost (retention 0.726, 21/50 nominal failures).
- M6a merge: worse than base (2/50 vs 8/50); nominal collapses (0.707). Negative baseline.
- M6b merge: improves merge success 8/50 -> 29/50 with 17 collisions; nominal retention 0.933 (< 0.95).
