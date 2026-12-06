#!/usr/bin/env bash
# X1 A9: restart one CARLA server (a cell with > 5 % crashed episodes is re-run after this). Usage: restart_carla.sh PORT
# Env: X1_DRY=1 prints the plan only.
set -euo pipefail
PORT=${1:?usage: restart_carla.sh PORT}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [ "${X1_DRY:-0}" = 1 ]; then
  echo "dry: stop_carla.sh --port $PORT"; echo "dry: start_carla.sh --port $PORT"; exit 0
fi
bash "$HERE/../stop_carla.sh" --port "$PORT"
bash "$HERE/../start_carla.sh" --port "$PORT"
