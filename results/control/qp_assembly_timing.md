# LTV-MPC step timing: Python vs compiled linearisation

Premise check: the hot part of the "QP assembly" was not the sparse-matrix building. `QPBuilder.build` + `friction_rows` +
`obstacle_halfplanes` take 0.16-0.30 ms p50; `linearize_horizon` (20 x jacobians + scipy `expm` + `rk4_step`) took 3.4 ms p50,
about 77 % of the 4.4 ms step. That part is what was compiled. P/q/A/l/u assembly stays in numpy (sparsity pattern untouched,
so OSQP's `update` path is unchanged).

## What is compiled

`src/hybrid_av/mpc/native/linearize.c` (portable C99, `-O2 -ffp-contract=off`, no fast-math): blended-bicycle Jacobians, RK4,
8x8 `expm` (scaling and squaring around a degree-18 Taylor series), returning A, B, c for the horizon. Called through ctypes
(`mpc/native/__init__.py`). `MPCConfig.compiled_assembly` (default True) uses it when the library builds and loads; otherwise a
warning is logged and the Python path runs. Equivalence: `tests/mpc/test_native_linearize.py` (A, B, c, then P, q, A, l, u and
their sparsity pattern to 1e-9 on 120 recorded ticks of nominal, wet_curve, cross_red, stopped_vehicle; closed-loop commands
of 300 ticks each within 1e-9 of the Python path), plus the existing `test_route_mode_output_is_bit_identical_to_legacy`.

## Method

`scripts/time_mpc_step.py --ticks 600 --backend both`: LiteSim, ExpertPolicy, `AutonomyStack` with default `MPCConfig`,
dev seeds 50000 (nominal) and 50001 (wet_curve), every tick timed with `perf_counter`. Parts: linearize (`linearize_horizon`,
C or Python), assemble (friction_rows + obstacle_halfplanes + `QPBuilder.build`), osqp (OSQP's own update_time + solve_time),
other (rest of `BicycleMPC.solve`), total step = `BicycleMPC.solve` wall time. Single process, Python 3.10, no pinning.

## Hardware

Apple M4 Pro, 12 cores, 24 GiB (`sysctl machdep.cpu.brand_string hw.ncpu hw.memsize`), macOS 27.2.1 arm64.

## Result (Mac, ms)

| backend | episode | part | p50 ms | p99 ms |
|---|---|---|---|---|
| python | nominal 50000 | linearize | 3.491 | 3.894 |
| python | nominal 50000 | assemble | 0.293 | 0.423 |
| python | nominal 50000 | osqp | 0.234 | 1.075 |
| python | nominal 50000 | other | 0.352 | 0.439 |
| python | nominal 50000 | total step | 4.387 | 5.651 |
| python | wet_curve 50001 | linearize | 3.498 | 3.858 |
| python | wet_curve 50001 | assemble | 0.163 | 0.255 |
| python | wet_curve 50001 | osqp | 0.229 | 0.263 |
| python | wet_curve 50001 | other | 0.350 | 0.427 |
| python | wet_curve 50001 | total step | 4.236 | 4.757 |
| compiled | nominal 50000 | linearize | 0.038 | 0.079 |
| compiled | nominal 50000 | assemble | 0.291 | 0.323 |
| compiled | nominal 50000 | osqp | 0.245 | 1.020 |
| compiled | nominal 50000 | other | 0.355 | 0.386 |
| compiled | nominal 50000 | total step | 0.968 | 1.695 |
| compiled | wet_curve 50001 | linearize | 0.038 | 0.081 |
| compiled | wet_curve 50001 | assemble | 0.162 | 0.199 |
| compiled | wet_curve 50001 | osqp | 0.233 | 0.261 |
| compiled | wet_curve 50001 | other | 0.356 | 0.411 |
| compiled | wet_curve 50001 | total step | 0.778 | 0.909 |

Pod column (CPU of the GPU pod, empty until run): copy the table printed by the command below.

| backend | episode | total step p50 | total step p99 |
|---|---|---|---|
| python | nominal 50000 | | |
| compiled | nominal 50000 | | |
| python | wet_curve 50001 | | |
| compiled | wet_curve 50001 | | |

## Pod command

```bash
cd /workspace/carla-sim && uv sync --extra dev && make native && uv run python scripts/time_mpc_step.py --backend both --ticks 600
```

Needs gcc (the pod image has build-essential). Build it with `make native` before running; the controller never compiles on its own (a compile inside the control loop made the first ROS ticks late), so without the library it uses the Python path.
On this Mac the default `cc` could not link (SDK 27.2 `libSystem.tbd` rejected by the linker); the library was built with
`SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk make native`. Without a working compiler the Python path is used.

## Pod re-time (2026-12-10)

`scripts/time_mpc_step.py --backend both --ticks 600` on a RunPod A5000 host (Linux x86_64, Python 3.10.22), commit 5a9aa34, with two CARLA servers running on the same CPU.

| backend | episode | linearize p50 / p99 ms | total step p50 / p99 ms |
|---|---|---|---|
| python | nominal 50000 | 14.98 / 83.10 | 20.37 / 88.07 |
| python | wet_curve 50001 | 15.41 / 80.89 | 19.39 / 86.76 |
| compiled | nominal 50000 | 0.19 / 0.38 | 3.07 / 36.33 |
| compiled | wet_curve 50001 | 0.19 / 0.37 | 2.42 / 33.67 |

The compiled linearisation is about 80x faster on the pod. The remaining p99 tail sits in the "other" part of the step (CPU shared with the CARLA servers), not in the linearisation.
