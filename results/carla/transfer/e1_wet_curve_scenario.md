# E1: why CARLA's wet_curve is mild, and the `hard` variant

## Why the CARLA wet curve does not reproduce the LiteSim failure

Measured from `a4500/a_matrix_9903/wet_curve_9903/trace.npz` (`route_xy`, `route_s`, `mu_true`, `z`):

1. The CARLA route (Town03_Opt, `configs/scenarios/carla_routes.yaml` `wet_curve`) is 111 m long: 38 m straight, a 90 degree arc of R ~32 m over s 38-89, 22 m straight. LiteSim's wet_curve is 120 m straight + R 30 arc + 100 m straight (zone s ~100-167).
2. `carla_scenario()` (`sim/carla_backend/routes.py`) keeps the LiteSim friction zone in LiteSim route-s. On the 111 m CARLA route that zone covers only s 100-111: the whole curve is dry and the low-mu zone is the last ~10 m (238 wet steps at vx <= 8.2, mean 3.2).
3. `scripts/run_scenario.py` does not pass `tire_friction_scale`, so the zone scales the tyres by `zone.mu` (0.35) instead of the calibrated k* = 0.1127 (a_lat 3.34 m/s^2, `wet_curve.yaml`); the CARLA tyres are not as slippery as mu 0.35.
4. The CARLA ground-truth observation has no wetness cue (`wetness=None`), so friction_est stays at 1.0 where LiteSim's reads 0.26-0.60.
5. The roughness cue is present (0.8 in the zone), but only in the last 10 m, after the speed has dropped below the edit's 6.5 m/s gate.

## The variant: `--route-set hard`

New key `wet_curve_hard` in `configs/scenarios/carla_routes.yaml` (same town/start/goal as `wet_curve`; the existing `wet_curve` entry and `configs/scenarios/wet_curve.yaml` are unchanged):

- `friction_zone: [23.0, 89.0, 0.35]`: from 15 m before the arc entry to the arc end, in CARLA-route s (new optional route key, applied in `carla_scenario()`)
- `start_speed: 13.0` (inside the LiteSim 12-14 range)
- `tire_friction_scale: 0.1127` (calibrated k* for mu 0.35; read by `CarlaSim` from the route when the config has none)
- `wetness_cue: true`: `CarlaSim` fills `Observation.wetness` with LiteSim's `wetness(sc, s)`, so friction_est matches LiteSim

All four keys are opt-in; nothing changes without them.

## LiteSim prediction (dev seeds 50000-50019, scripted fail criterion `ood_failed`: collision, off-road, lat_accel_ratio > 1, friction slack > 10 steps, or incomplete)

| LiteSim configuration | base policy passes | edited policy passes |
|---|---|---|
| default wet_curve (mu 0.30-0.40, R 30, 120 m run-up) | 0 / 20 | 19 / 20 |
| CARLA geometry (straight 38, R 32, out 22), default mu / speed draws | 0 / 20 | 19 / 20 |
| CARLA geometry, speed 12-14 raised to 13.5-14 | 0 / 20 | 20 / 20 |
| CARLA geometry, mu 0.35, speed 13, lead 15 (the `hard` parameters) | 0 / 20 (lat_accel_ratio 1.38, off-road 16.6 m) | 20 / 20 (ratio 0.70) |

With mu, speed and lead pinned, all 20 seeds give the same result in LiteSim; CARLA seeds differ only through physics noise. The prediction transfers to CARLA only if the CARLA tyres at k* give the same a_lat limit (calibrated 3.34 vs LiteSim 0.35*9.81 = 3.43) and the CARLA entry speed stays above ~10 m/s; the CARLA run decides.

## CARLA commands

```
uv run python scripts/run_scenario.py --backend carla --family wet_curve --route-set hard --seed 50000 --source policy:results/litesim/heldout/policies/base_policy.pt --out runs/e1_base
uv run python scripts/run_scenario.py --backend carla --family wet_curve --route-set hard --seed 50000 --source policy:results/litesim/heldout/policies/edited_wet.pt --out runs/e1_edited
```

Add `--evidence DIR` (see CLAUDE.md video standard) for the recorded run. Pass: base fails (lat_accel_ratio > 1 or off-road), edited passes.
