# A4 confirmation: design and pre-registration (written before any confirmation run)

## 1. Why the seeds of `wet_curve_fast` were near-copies

Cause: the car does not brake to ~3 m/s. At the first tick inside the wet zone its speed is set to 0 and it restarts from rest.
Controller state shows nothing that could brake it. The trace evidence (all 90 runs, base/edited/random alike):

- `vx` drops by 11.6-13.8 m/s inside ONE 0.05 s tick, at `route_s` 23.01-23.65 (zone start 23.0). Seed 9930 base: vx 13.35 at s 23.37, then 0.00.
- `route_s` and x/y stay frozen for 2.35-2.85 s (the car does not move), then it re-accelerates at 1.6-1.9 m/s^2 from 0. The "3 m/s at s ~25" is that re-acceleration (v^2 = 2 a d: 2 a 2 m gives ~2.6 m/s).
- Nothing in the controller changes at that tick: `mu_est` stays 0.60 (the wet-cue prior, it only moves later), `alpha_v` 0.91-1.09, `brake_flag` 0 (base; edited has brake_flag 1 from s 10 on, a policy brake request that holds vx at 12.3, not 0), `mpc_act_*` and `fb_level` 0, `ax` positive. The cap paths (`friction_cap`, `_curve_cap`, the terminal cap) cannot produce a single-tick 13 m/s drop: they limit speed through comfort deceleration (`a_lon_comfort`).
- The only event at that tick is the zone entry: `FrictionController.update` -> `apply_physics_control` (`sim/carla_backend/scenario_setup.py`). A CARLA physics-control re-apply on the live vehicle resets its dynamic state. Hypothesis (not isolated yet, no CARLA run in this task): the vehicle velocity is zeroed. The data fit it exactly.

Consequences: the randomised entry speed is erased at the zone entry, so every seed is "launch from rest at s ~23.4 into the wet zone"; only physics noise differs (base lateral ratio 1.74 on every seed). The test is also not the claim it was designed for (a car entering a wet curve at 12-14 m/s). No controller code was changed. Recommended separate fix (not done, out of scope): a backend change that restores the velocity after `apply_physics_control`, or applying the friction at spawn instead of at zone entry.

## 2. Variation used: wet-zone start position

`wet_curve_confirm` (route key `zone_start_range: [15.0, 35.0]`, `routes.py`) draws the zone start per seed from `np.random.default_rng(seed + 1).uniform(15, 35)`, independent of the entry-speed draw (`default_rng(seed)`, 12-14 m/s). Zone end stays 89 m, mu 0.35, `tire_friction_scale` 0.1127 and `wetness_cue` as in `wet_curve_fast`.

Because the car restarts from rest at the zone start, the start position sets the speed it has when it reaches the arc (route s 38-89, R ~32 m): v ~ sqrt(2 * 1.7 * d), so roughly 12 m/s (start 15) to a few m/s (start 35) at the arc entry. This is the variation that survives the reset. Expected, stated before running: late starts reach the arc slowly, so base may not slide on those seeds (a fair outcome; the criterion below decides). Speed-limit is not varied (one more knob that the policy's alpha_v partly cancels).

Grip is NOT varied. The only calibration in the repo is tire_friction_scale 0.1127 for mu 0.35 (E1, `e1_wet_curve_scenario.md`, `wet_curve.yaml`); no scale exists for other mu values.

## 3. Pre-registered criterion

- Seeds 9960-9989 (30), policies base (`base_policy.pt`), edited (`edited_wet.pt`), random (`random_edit_wet.pt`), route `wet_curve_confirm`, NMPC + safety layer, mode A, via `infra/runpod/x1/a4_confirm.sh` (90 runs, no other seeds).
- Primary: `a4_stable(trace, zone, route_completion)` in `hybrid_av/eval/metrics.py`: peak sideslip `atan2(|vy|, max(vx, 1.0))` over steps with route_s inside the (per-seed) zone <= 10 deg, no collision infraction in the trace, route_completion = 1. `zone` is the seed's drawn `FrictionZone` (from `carla_scenario`).
- Threshold 10 deg, fixed from physics, not from the data: on a wet road a car held at the grip limit in a turn has a body sideslip of a few degrees (stability controls act at roughly 3-5 deg); past ~10 deg the rear is beyond the tyre's peak lateral force and the car is in a slide, not a steady turn. A planted car therefore passes with margin and a skid cannot be missed. Rule of thumb, not a derivation from the CARLA tyre model.
- Secondary (reported, not decisive): the unchanged `ood_failed(result, "wet_curve")`. Known flaw: its friction-slack count (`slack_friction_steps > 10`) counts the MPC plan exceeding its margin and fires more on the stable policy (29/30 of edited post hoc), so it is not used for the decision.
- Tests: exact McNemar (two-sided binomial on the discordant pairs of a4_stable) for base vs edited and edited vs random, alpha 0.05, per comparison, no multiplicity correction needed since both must hold for the claim (edited beats base AND edited beats random).
- Claim holds only if both tests are significant with edited the better one. Base vs random is reported too (expected: no difference).
- A CARLA crash gets one retry of the same (policy, seed); no other reruns. All 90 runs are reported, including failures, with the evidence video per `Plan/10-extension-l3l4/evidence-recording.md`.

## 4. Post hoc re-score of the existing runs (seeds 9930-9959, `wet_curve_fast`): NOT the confirmation

Chosen after seeing these runs' peak sideslip; the threshold was fixed from physics (section 3), and these numbers only show it does not sit near any value. Traces: `~/carla-evidence/2026-12-11/pod{1,2}_results/a4_fast/<policy>/*/trace.npz`, zone [23, 89].

| policy | a4_stable | peak sideslip median (min-max) deg | ood_failed (secondary) | slack>10 | lat ratio>1 |
|---|---|---|---|---|---|
| base | 0/30 | 52.5 (52.0-53.4) | 30/30 | 0 | 30 |
| edited | 30/30 | 3.9 (3.3-8.7) | 29/30 | 29 | 0 |
| random | 0/30 | 52.2 (51.3-53.9) | 30/30 | 0 | 30 |

Exact McNemar, a4_stable: edited vs base 30 vs 0 discordant, p = 1.9e-9; edited vs random 30 vs 0, p = 1.9e-9; base vs random 0 vs 0, p = 1. These are 30 near-identical launches from rest (section 1), so they show the effect exists in that setup but not that it generalises; the confirmation run decides.

## 5. Confirmation 1 result (seeds 9960-9989, run 2026-12-11, commit f85c92c): FAILED

Scored exactly as section 3, all 90 runs, none removed, 0 crashes (wet zone as a `static.trigger.friction` box, no speed reset; entry speed at the zone median 12.5-13.3 m/s).

| policy | a4_stable | peak sideslip median (min-max) deg | ood_failed | collisions | completion < 1 |
|---|---|---|---|---|---|
| base | 12/30 | 12.7 (2.4-33.0) | 30/30 | 1 | 1 |
| edited | 1/30 | 2.6 (0.6-56.7) | 29/30 | 24 | 24 |
| random | 13/30 | 11.1 (2.9-58.9) | 30/30 | 1 | 1 |

Exact McNemar on a4_stable: edited vs base 1 vs 12, p = 0.0034 (base better); edited vs random 0 vs 12, p = 0.00049 (random better); base vs random 8 vs 9, p = 1. The claim (edited better than both) is rejected for this configuration.

Cause found in the traces (stack, not policy): the policy's brake request reaches the MPC (commanded ax -4.5 m/s^2 from s 8 m on, seed 9971), but `control_to_actuator` turns it into throttle 0.058 / brake 0: the identified longitudinal map says the car coasts at -5.2 m/s^2 at 12.5 m/s, while a car launched at its start speed by `set_target_velocity` coasts at about -0.2 m/s^2 in CARLA (12.89 -> 12.79 m/s in 0.6 s). The edited policy, the one that brakes before the curve, therefore enters it at about 12 m/s instead of slowing and leaves the road (low sideslip, off-road, wall). Base and random do not ask to brake and slide instead.

## 6. Confirmation 2 (pre-registered before running, 2026-12-11)

- Change: closed-loop acceleration correction around the longitudinal map (commit 6fb074a, `AccelFeedback`, on for table maps). Nothing else in the stack, policies, route or criterion changes.
- Seeds 9990-10019 (30 fresh seeds, never run on any configuration), policies base / edited / random, route `wet_curve_confirm`, NMPC + safety, mode A: `A4_NAME=a4_confirm2 A4_FIRST=9990 A4_LAST=10019 infra/runpod/x1/a4_confirm.sh`.
- Primary, secondary, tests, alpha, decision rule and retry rule: exactly section 3. All 90 runs reported.
- Confirmation 1 stays reported as failed whatever confirmation 2 shows; the write-up states both and the fix between them.

## 7. Confirmation 2 result (seeds 9990-10019, run 2026-12-11, commit 62e0017): FAILED

Scored exactly as section 3, all 90 runs, none removed, 0 crashes.

| policy | a4_stable | peak sideslip median (min-max) deg | ood_failed | collisions | off-road runs | completion < 1 | speed at zone entry, median m/s |
|---|---|---|---|---|---|---|---|
| base | 7/30 | 22.6 (2.0-47.5) | 30/30 | 0 | 10 | 1 | 12.4 |
| edited | 0/30 | 28.4 (16.6-34.9) | 27/30 | 0 | 0 | 0 | 7.1 |
| random | 13/30 | 19.6 (1.7-51.1) | 30/30 | 1 | 17 | 1 | 12.4 |

Exact McNemar on a4_stable: edited vs base 0 vs 7, p = 0.016 (base better); edited vs random 0 vs 13, p = 0.00024 (random better); base vs random 4 vs 10, p = 0.18. The claim is rejected again. Both confirmations stand as failed: on the pre-registered criterion the weight edit does not transfer to CARLA.

Not part of the test (seen after scoring): the braking fix works, the edited policy now enters the zone at 7.1 m/s instead of 12.4, and it is the only policy with no off-road run, no collision and every route completed (base 10 and random 17 off-road runs of 30). It still fails because its peak sideslip inside the zone is 17-35 deg on every seed. Why a car at 7 m/s reaches that sideslip (braking in the curve, or the sideslip measure at low speed) is not diagnosed. Any new criterion would need fresh seeds and its own pre-registration.
