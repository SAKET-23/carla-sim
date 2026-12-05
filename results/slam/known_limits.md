# FusionGraph known limits

## No absolute fix beyond about 1.8 km (not solved)

With only odometry and IMU (no GNSS, no map), the incremental solver (iSAM2, and the fixed-lag smoother on top of
it) diverges after roughly 1.5 to 3 km: yaw jumps, the scale variable collapses, the estimate is tens of km off.
3 km, 20 Hz, 4 seeds: NEES 3e6 / 7e3 / 1e4 / 4e4 against [0.545, 4.38] (`test_no_absolute_fix_3km_nees_in_bounds`,
strict xfail).

Evidence: a batch Levenberg-Marquardt solve over the whole 3 km graph, no marginalisation, is sane (end errors
84, 314, 206 m with a lateral sigma of a few hundred metres). Undamped extra iterations, finer relinearisation,
dogleg, IMU-prediction initial values, a divergence-triggered LM repair, and LM every key on a 1 s window did not
cure it. LM on a 5 s window costs 0.37 s median (50 ms budget).

Root-cause hypothesis (unproven): the marginal priors left by marginalisation are linearised at an old yaw, and
absolute yaw/position are an unobservable gauge (information about 1e-5 against stiff IMU and bias factors of
about 1e11), so the stale priors drive the solution away.

Future work: first-estimate Jacobians for the marginal priors, or a relative (window-local) parametrisation.

## What is guaranteed instead

`FusionGraph.status` is `DEAD_RECKONING_LIMIT` once `max_dr_m` (default 1000 m) has been driven since the last
accepted GNSS or map factor, and past it `estimate()` floors the horizontal sigma at the odometry growth
(`sigma_floor`). The ODD localisation dimension (`loc_sigma < 0.5 m`) exits after about 36 m without a fix
(`test_odd_exit_before_dead_reckoning_limit`, synthetic), long before the limit.
