#!/usr/bin/env bash
# shellcheck disable=SC2086,SC2046,SC1091  # arguments are fixed words from this file; the env files exist only on the pod
# The three CARLA maneuvers (configs/scenarios/carla_routes.yaml *_maneuver sets): merge into a stream (merge_deadlock),
# highway lane change in traffic (lane_change_gap, frenet planner), unprotected left (unprotected_left). Seeds 9970-9974 each
# with policy + NMPC + safety + junction gap acceptance, mode A, plus one recorded run (chase + bev video) per maneuver at 9970.
# Shared queue (flock). Usage: maneuvers.sh init | maneuvers.sh lane PORT | DRY=1 maneuvers.sh (prints all 18 commands, runs nothing).
# Out /workspace/runs/maneuvers/<family>/, videos /workspace/runs/maneuvers/video/<family>/ (copy them to the Mac before stopping the pod).
# One lane per CARLA server, e.g. tmux new -d -s l2000 'bash maneuvers.sh lane 2000 > /workspace/logs/maneuvers_2000.log 2>&1'
set -euo pipefail
Q=/workspace/runs/maneuvers_queue; OUT=/workspace/runs/maneuvers; POL=results/litesim/heldout/policies/base_policy.pt
FAMILIES="merge_deadlock lane_change_gap unprotected_left"
planner() { case $1 in lane_change_gap) echo frenet;; *) echo route;; esac; }  # only the lattice changes lanes
run() { # family seed rec|plain
  echo python scripts/run_scenario.py --backend carla --mode A --family $1 --route-set maneuver --seed $2 \
    --source policy:$POL --planner $(planner $1) --controller nmpc --safety --junction-gap \
    --vehicle configs/vehicle/carla_model3.yaml --longitudinal-map configs/vehicle/carla_model3_longitudinal.yaml \
    --reference-config configs/reference/carla_reference.yaml --out $OUT/$1 \
    $([ "$3" = rec ] && echo --record $OUT/video/$1 --record-views chase,bev)
}
items() { for f in $FAMILIES; do for s in $(seq 9970 9974); do echo "$f $s plain"; done; echo "$f 9970 rec"; done; }
if [ -n "${DRY:-}" ]; then
  items | while read -r f s r; do echo "HYBRID_MPC_DIAG=1 OMP_NUM_THREADS=1 CARLA_PORT=2000 CARLA_TM_PORT=8000 $(run $f $s $r)"; done; exit 0
fi
if [ "${1:-}" = init ]; then
  mkdir -p $OUT; items > $Q; wc -l $Q; exit 0
fi
P=${2:?port}
set +u; source /etc/profile.d/carla-sim.sh; source /workspace/acados/env.sh; set -u  # the env files read unset variables
cd /workspace/carla-sim; export HYBRID_MPC_DIAG=1 OMP_NUM_THREADS=1
bash infra/runpod/start_carla.sh --port $P  # the lane starts its own server
while true; do
  item=$(flock $Q.lock -c "head -1 $Q; sed -i 1d $Q"); [ -z "$item" ] && break
  set -- $item; f=$1; s=$2; r=$3
  echo "=== $(date -u +%T) $f $s $r"
  for try in 1 2; do
    CARLA_PORT=$P CARLA_TM_PORT=$((P + 6000)) eval "$(run "$f" "$s" "$r")" && break
    echo "CRASH $f $s $r try $try"; bash infra/runpod/stop_carla.sh --port $P; bash infra/runpod/start_carla.sh --port $P
  done
done
echo "LANE_DONE $P"
