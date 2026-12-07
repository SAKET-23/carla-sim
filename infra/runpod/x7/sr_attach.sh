#!/usr/bin/env bash
# X7 B5: ScenarioRunner v0.9.16 attach test (capped at 2 h). SCENARIO_RUNNER_ROOT = its own clone (no code enters the repo).
set -euo pipefail
REPO=${REPO:-/workspace/carla-sim}; LOGS=${LOGS:-/workspace/logs}
: "${SCENARIO_RUNNER_ROOT:?clone ScenarioRunner v0.9.16 and export SCENARIO_RUNNER_ROOT}"
mkdir -p "$LOGS"
touch /tmp/autostop.hold
python "$REPO/scripts/scenario_runner_attach.py" --scenarios-dir "${1:-$REPO/configs/openscenario}" \
  --out "${2:-/workspace/results/x7/sr_attach}" --timeout 7200 2>&1 | tee "$LOGS/x7_sr_attach.log"
