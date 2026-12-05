# D1: why the M6 fine-tune baselines failed, and one capped re-run

## Cause (2 lines)
M6a/M6b trained on 30249ee, before d399000 ("off-road = whole car outside its lane"): the old rule fired only beyond 1.5 lane widths (about 5.25 m), so on the wet curve leaving the lane cost nothing, while the MPC friction-slack term (w_slack -2, about -31 per episode for the base policy) dominated the return; PPO learned to cut the curve wide to shed slack (entropy 1.26 -> -0.46, lr 3e-4, no anchor to the base policy), which the later evaluation counts as off-road.
In the current env the same checkpoints leave the road in 30/30 training episodes (`d1_reward_terms_wet.json`), after about 100 steps (M6b final: 47 steps).

## Step 1: evidence (no new training)
- Per-term reward breakdown, current env, 30 wet_curve training episodes, deterministic actions (`scripts/d1_reward_terms.py`, `d1_reward_terms_wet.json`). Per-episode sums:

| policy | ends | slack | lateral | overspeed | offroad | complete | action diff to base |
|---|---|---|---|---|---|---|---|
| base | 14 complete, 16 off-road | -31.3 | -7.2 | -0.25 | -16.0 | +9.3 | 0 |
| M6b 500k | 30 off-road | -6.0 | -0.1 | -11.8 | -30.0 | 0 | 0.10 |
| M6b 1M | 30 off-road | 0.0 | -0.9 | -1.9 | -30.0 | 0 | 0.37 |
| M6b 2M | 30 off-road | 0.0 | -0.5 | -0.1 | -30.0 | 0 | 0.21 |

  Slack falls from -31 to 0 as the policy leaves the road: the slack term is the only term that moved in its favour. (The original training logs only keep the episode return, so the old env's terms are reproduced by rolling the checkpoints in the current env.)
- Training logs (`runs/litesim_m6b_*/train_log.csv`): no collapse and no value blow-up. value_loss 0.005-0.1 after reward normalisation, approx_kl 0.005-0.01 per update (target_kl 0.02, never the stopper), clip_frac 0.05-0.13. The drift is steady and unanchored: entropy 1.26 -> -0.46 (wet), 1.26 -> 0.08 (merge); mean |action difference| to the base policy 0.37 at 1M steps. Nothing in the loss ties the actor to the base policy.
- Settings used: `configs/ppo/finetune_ood.yaml` (lr 3e-4 linear, 4 envs x 512 steps, clip 0.2, 10 epochs, ent_coef 0, log_std_init -1, fresh critic with 20 warm-up iterations), reward `configs/reward/default.yaml`. BC settings: none (`--init-actor` skips BC/DAgger; `--launch-weight` default 1 is unused). The merge family shows the same pattern (M6b merge success 29/50 bought by driving off the lane, row 58).

## Step 2: baselines on the current stack (R10, 65369f7 in HEAD), dev seeds 50000-50049

Decision rule, fixed before step 3: the re-run is adopted only if wet_curve DS >= base + 2.0 and off-road episodes <= base and collisions <= base (nominal retention is reported, not a gate).

| policy | wet DS | wet off-road /50 | wet collisions | wet completion | nominal DS | nominal off-road | nominal collisions |
|---|---|---|---|---|---|---|---|
| base (phase 3) | 97.8 | 25 | 0 | 1.000 | 100.0 | 0 | 0 |
| M6b_wet (2M) | 26.9 | 50 | 0 | 1.000 | 36.8 | 40 | 8 |
| D1 re-run (200k) | 97.7 | 25 | 0 | 1.000 | 100.0 | 0 | 0 |

(Off-road per episode is a new `off_road` column in `rows.csv`; the earlier tables counted only 5 traced seeds. The `failed` flag is 1.0 for every wet_curve episode of every policy, so it does not discriminate.)

## Step 3: one re-run
`configs/ppo/finetune_d1.yaml`: 200,000 policy steps, wet_curve mix (50 % nominal), training seeds, lr 1e-4 (3x lower), `kl_coef: 1.0` (new PPO option: penalty on the squared pre-tanh distance of the actor mean to the init actor at std exp(log_std_init), i.e. a KL anchor), reward `configs/reward/finetune_wet.yaml` (w_slack -2 -> -0.5, the dominating term; r_offroad unchanged), current env with the corrected off-road rule and R10. 10 envs, 374 s.
Policy `wet_curve_d1_rerun.pt`.

## Verdict
Not adopted. Wet DS 97.7 vs 97.8 (needs >= 99.8), off-road 25/50 as base, 0 collisions. M6 is logged FAILED with the cause above: the baselines were trained against a stale off-road rule, so they were rewarded for the failure they were meant to fix. The anchored re-run is safe (nominal retention 1.00) but did not learn the curve in 200k steps; it is a theoretical-failure-style null (anchor + 3x lower lr keeps it at the base policy), not evidence that PPO cannot fix the wet curve with a longer budget. Not run: a longer anchored run (over the 200k cap).

Media: `runs/videos/d1/{worst_m6b_wet,typical_d1_rerun,typical_base}/` (episode.mp4, start/mid/end.png, signals.png) and `runs/videos/d1/training_curves.png` (untracked).
