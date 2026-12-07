#!/usr/bin/env bash
# X7 B1: one episode per family, seed 50000, L4. Usage: smoke.sh [OUT]. Needs a running CARLA (start_carla.sh).
set -euo pipefail
REPO=${REPO:-/workspace/carla-sim}; LOGS=${LOGS:-/workspace/logs}; OUT=${1:-/workspace/results/x7_smoke}
mkdir -p "$LOGS"
bash "$REPO/infra/runpod/start_carla.sh"
touch /tmp/autostop.hold
python "$REPO/scripts/run_x7_matrix.py" --config "$REPO/configs/eval/x7_scenarios.yaml" --backend carla \
  --seeds 50000 1 --out "$OUT" 2>&1 | tee "$LOGS/x7_smoke.log"
