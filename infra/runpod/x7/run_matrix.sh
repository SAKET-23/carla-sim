#!/usr/bin/env bash
# X7 B3: full matrix in tmux. Usage: run_matrix.sh NAME [run_x7_matrix.py args, e.g. --only cut_in]. Logs in /workspace/logs.
set -euo pipefail
NAME=${1:?name}; shift
REPO=${REPO:-/workspace/carla-sim}; LOGS=${LOGS:-/workspace/logs}; OUT=${OUT:-/workspace/results/x7/$NAME}
mkdir -p "$LOGS"
bash "$REPO/infra/runpod/start_carla.sh"
touch /tmp/autostop.hold
tmux new -d -s "x7_$NAME" "python $REPO/scripts/run_x7_matrix.py --config $REPO/configs/eval/x7_scenarios.yaml --backend carla --out $OUT $* 2>&1 | tee $LOGS/x7_$NAME.log"
