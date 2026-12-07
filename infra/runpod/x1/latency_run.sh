#!/usr/bin/env bash
# X1 B3/B8: one ROS graph run against CARLA with the policy in the loop, a rosbag, and one recorded episode (media rule).
# Usage: latency_run.sh MODE SEED     (MODE ground_truth | perception; SEED is required, the launch default is held-out 100000)
# Env: POLICY (/workspace/models/policy/m0_carla.pt or `expert`), OUT (/workspace/runs/x1_latency_$MODE), CARLA_PORT (2000),
# REPO, LOGS, X1_DRY=1 (print the plan only), X1_MEDIA=0 (skip the recorded episode). Needs ROS sourced.
set -euo pipefail
MODE=${1:?usage: latency_run.sh MODE SEED}; SEED=${2:?usage: latency_run.sh MODE SEED}
case "$MODE" in ground_truth | perception) ;; *) echo "latency_run: MODE must be ground_truth or perception" >&2; exit 1 ;; esac
case "$SEED" in '' | *[!0-9]*) echo "latency_run: SEED must be an integer" >&2; exit 1 ;; esac
[ "$SEED" -lt 100000 ] || { echo "latency_run: seed $SEED is held-out (>= 100000)" >&2; exit 1; }
REPO=${REPO:-/workspace/carla-sim}; LOGS=${LOGS:-/workspace/logs}
POLICY=${POLICY:-/workspace/models/policy/m0_carla.pt}
OUT=${OUT:-/workspace/runs/x1_latency_$MODE}; PORT=${CARLA_PORT:-2000}
NAME=$(basename "$POLICY" .pt)_$SEED
EXTRA=(); [ "$MODE" = perception ] && EXTRA=(seg_backend:=trt det_backend:=trt)
LAUNCH=(ros2 launch hybrid_av_bringup stack.launch.py sim:=carla "mode:=$MODE" "policy:=$POLICY" scenario:=nominal "seed:=$SEED"
  max_ticks:=2000 foxglove:=false "result_path:=$OUT/$NAME.json" ${EXTRA[@]+"${EXTRA[@]}"})
BAG=(ros2 bag record -o "$OUT/bag_$NAME" /safety/health /carla/ego/command /clock)
REC=(python scripts/run_scenario.py --backend carla --family nominal --seed "$SEED" --source "policy:$POLICY"
  --record "/workspace/runs/videos/x1_latency/${MODE}_$NAME" --record-views "chase,bev")
if [ "${X1_DRY:-0}" = 1 ]; then
  echo "dry: ${BAG[*]}"; echo "dry: ${LAUNCH[*]}"
  [ "${X1_MEDIA:-1}" != 1 ] || echo "dry: CARLA_PORT=$PORT ${REC[*]}"
  exit 0
fi
mkdir -p "$LOGS" "$OUT"; touch /tmp/autostop.hold
cd "$REPO"
export CARLA_PORT=$PORT CARLA_TM_PORT=$((PORT + 6000))
"${BAG[@]}" > "$LOGS/x1_bag_$NAME.log" 2>&1 &
BAGPID=$!
trap 'kill -INT $BAGPID 2>/dev/null || true; wait $BAGPID 2>/dev/null || true' EXIT
"${LAUNCH[@]}" 2>&1 | tee "$LOGS/x1_latency_${MODE}_$NAME.log"
kill -INT $BAGPID 2>/dev/null || true; wait $BAGPID 2>/dev/null || true
[ "${X1_MEDIA:-1}" != 1 ] || "${REC[@]}"
echo "latency run done: $OUT/$NAME.json"
