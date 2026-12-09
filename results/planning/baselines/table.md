# Planning baselines: 20 seeded trials per scene (start pose jittered, trial 0 nominal)

Success = path ends within 1 m of the goal and the footprint (4.7 x 1.9 m) never touches an obstacle.
Length, clearance, kappa: median over successful trials. kappa = max curvature, feasible if <= 1.15 x tan(0.7)/2.8
(bicycle limit 0.30 1/m). Time: p50 / p99 over all trials; the lattice time is the sum of its 1 Hz re-plans.

## blocked_lane

| planner | success | length m | min clearance m | max kappa 1/m | feasible | time p50 / p99 ms | failures |
|---|---|---|---|---|---|---|---|
| frenet_lattice | 20/20 | 53.39 | 0.50 | 0.07 | 20/20 | 102 / 112 | - |
| hybrid_astar | 20/20 | 53.66 | 0.50 | 0.16 | 20/20 | 59 / 72 | - |
| rrt_star | 20/20 | 53.45 | 0.50 | 0.25 | 20/20 | 1115 / 3458 | first solution p50 8 ms (20/20) |
| informed_rrt_star | 20/20 | 53.42 | 0.50 | 0.27 | 20/20 | 1099 / 1597 | first solution p50 8 ms (20/20) |
| apf_classic | 0/20 | - | - | - | - | 2 / 2 | stuck x20 |
| apf_improved | 20/20 | 53.41 | 0.25 | 0.60 | 0/20 | 3 / 3 | - |

## parking

| planner | success | length m | min clearance m | max kappa 1/m | feasible | time p50 / p99 ms | failures |
|---|---|---|---|---|---|---|---|
| hybrid_astar | 20/20 | 27.37 | 0.50 | 0.30 | 20/20 | 91 / 149 | - |
| rrt_star | 14/20 | 31.13 | 0.50 | 0.30 | 14/14 | 1409 / 2182 | no path x6, first solution p50 338 ms (14/20) |
| informed_rrt_star | 14/20 | 28.37 | 0.50 | 0.30 | 14/14 | 1378 / 3057 | no path x6, first solution p50 342 ms (14/20) |
| apf_classic | 0/20 | - | - | - | - | 2 / 2 | stuck x20 |
| apf_improved | 0/20 | - | - | - | - | 8 / 25 | no path x15, collision x5 |

## slalom

| planner | success | length m | min clearance m | max kappa 1/m | feasible | time p50 / p99 ms | failures |
|---|---|---|---|---|---|---|---|
| frenet_lattice | 11/20 | 53.31 | 0.50 | 0.10 | 11/11 | 107 / 116 | no path x9 |
| hybrid_astar | 20/20 | 53.65 | 0.50 | 0.30 | 20/20 | 67 / 91 | - |
| rrt_star | 20/20 | 53.51 | 0.50 | 0.30 | 20/20 | 709 / 987 | first solution p50 11 ms (20/20) |
| informed_rrt_star | 20/20 | 53.49 | 0.50 | 0.30 | 20/20 | 715 / 3158 | first solution p50 11 ms (20/20) |
| apf_classic | 20/20 | 54.05 | 0.35 | 0.63 | 0/20 | 3 / 3 | - |
| apf_improved | 0/20 | - | - | - | - | 5 / 5 | collision x20 |

## u_trap

| planner | success | length m | min clearance m | max kappa 1/m | feasible | time p50 / p99 ms | failures |
|---|---|---|---|---|---|---|---|
| hybrid_astar | 20/20 | 49.64 | 0.35 | 0.30 | 20/20 | 410 / 441 | - |
| rrt_star | 20/20 | 54.10 | 1.02 | 0.30 | 20/20 | 8473 / 9230 | first solution p50 22 ms (20/20) |
| informed_rrt_star | 20/20 | 52.83 | 0.71 | 0.30 | 20/20 | 8829 / 9738 | first solution p50 22 ms (20/20) |
| apf_classic | 0/20 | - | - | - | - | 1 / 2 | stuck x20 THEORETICAL FAILURE (local minimum in the U) |
| apf_improved | 0/20 | - | - | - | - | 9 / 17 | collision x20 |


## NB-1: A* vs Dijkstra (`scripts/bench_graph_search.py --pairs 200`, `nb1_graph_search.json`)

Synthetic grid lane graphs only: no real CARLA lane-graph JSON is in the repo (only a lane-change-gap result). 200 random start/goal pairs per size.
Path cost equal to 1e-9 on 100 % of pairs at every size.

| lane segments | Dijkstra p50 / p99 ms | A* p50 / p99 ms |
|---|---|---|
| 1000 | 0.38 / 0.72 | 0.32 / 0.99 |
| 5000 | 2.08 / 8.77 | 1.19 / 6.23 |
| 20000 | 14.1 / 38.7 | 6.5 / 33.0 |
