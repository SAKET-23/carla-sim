#!/usr/bin/env bash
# shellcheck disable=SC2086,SC2046,SC1091  # arguments are fixed words from this file; the env files exist only on the pod
# A4 in CARLA: wet_curve_confirm, seeds 9960-9989 x {base, edited, random}, policy + NMPC + safety, mode A.
# Shared queue (flock). Usage: a4_confirm.sh init | a4_confirm.sh lane PORT | DRY=1 a4_confirm.sh (prints all 90 commands, runs nothing).
# Out /workspace/runs/a4_confirm/<policy>/. One lane per CARLA server, e.g. tmux new -d -s l2000 'bash a4_confirm.sh lane 2000 > /workspace/logs/a4_confirm_2000.log 2>&1'
set -euo pipefail
NAME=${A4_NAME:-a4_confirm}; FIRST=${A4_FIRST:-9960}; LAST=${A4_LAST:-9989}  # confirmation 2: A4_NAME=a4_confirm2 A4_FIRST=9990 A4_LAST=10019
Q=/workspace/runs/${NAME}_queue; OUT=/workspace/runs/$NAME; POL=results/litesim/heldout/policies
file() { case $1 in base) echo base_policy.pt;; edited) echo edited_wet.pt;; random) echo random_edit_wet.pt;; esac; }
run() { # policy seed port
  echo python scripts/run_scenario.py --backend carla --mode A --family wet_curve --route-set confirm --seed $2 \
    --source policy:$POL/$(file $1) --controller nmpc --safety --junction-gap --vehicle configs/vehicle/carla_model3.yaml \
    --longitudinal-map configs/vehicle/carla_model3_longitudinal.yaml --reference-config configs/reference/carla_reference.yaml \
    --out $OUT/$1
}
if [ -n "${DRY:-}" ]; then
  for s in $(seq "$FIRST" "$LAST"); do for p in base edited random; do echo "HYBRID_MPC_DIAG=1 OMP_NUM_THREADS=1 CARLA_PORT=2000 CARLA_TM_PORT=8000 $(run $p $s)"; done; done; exit 0
fi
if [ "${1:-}" = init ]; then
  mkdir -p $OUT; : > $Q
  for s in $(seq "$FIRST" "$LAST"); do for p in base edited random; do echo "$p $s" >> $Q; done; done; wc -l $Q; exit 0
fi
P=${2:?port}
set +u; source /etc/profile.d/carla-sim.sh; source /workspace/acados/env.sh; set -u  # the env files read unset variables
cd /workspace/carla-sim; export HYBRID_MPC_DIAG=1 OMP_NUM_THREADS=1
bash infra/runpod/start_carla.sh --port $P  # the lane starts its own server (a4_fast.sh assumed one was running)
while true; do
  item=$(flock $Q.lock -c "head -1 $Q; sed -i 1d $Q"); [ -z "$item" ] && break
  set -- $item; p=$1; s=$2
  echo "=== $(date -u +%T) $p $s"
  for try in 1 2; do
    CARLA_PORT=$P CARLA_TM_PORT=$((P + 6000)) eval "$(run "$p" "$s")" && break
    echo "CRASH $p $s try $try"; bash infra/runpod/stop_carla.sh --port $P; bash infra/runpod/start_carla.sh --port $P
  done
done
echo "LANE_DONE $P"
