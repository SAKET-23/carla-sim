#!/usr/bin/env bash
# X1 B1: base policy zero-shot in CARLA (x1_nominal_zeroshot, then the A1b check), then one recorded episode (media rule).
# Usage: b1_zero_shot.sh PORTS     (PORTS = servers.sh output, e.g. 2000,3000). Logs in /workspace/logs.
# Env: REPO, LOGS, RUNS (/workspace/runs), X1_DRY=1 (print the plan only), X1_MEDIA=0 (skip the recorded episode).
set -euo pipefail
PORTS=${1:?usage: b1_zero_shot.sh PORTS}
REPO=${REPO:-/workspace/carla-sim}; LOGS=${LOGS:-/workspace/logs}; RUNS=${RUNS:-/workspace/runs}
FIRST=${PORTS%%,*}
run() { if [ "${X1_DRY:-0}" = 1 ]; then echo "dry: $*"; else "$@"; fi; }
[ "${X1_DRY:-0}" = 1 ] || { mkdir -p "$LOGS"; touch /tmp/autostop.hold; }
[ "${X1_DRY:-0}" = 1 ] || cd "$REPO"
run python scripts/eval_policy.py --bench configs/eval/x1_nominal_zeroshot.yaml --servers "$PORTS" --out "$RUNS/x1_zeroshot"
run python scripts/eval_policy.py --bench configs/eval/x1_a1b.yaml --servers "$PORTS" --out "$RUNS/x1_a1b"
if [ "${X1_MEDIA:-1}" = 1 ]; then # training-range seed 9900, never a validation seed; MP4 and plots are made on the Mac
  CARLA_PORT=$FIRST CARLA_TM_PORT=$((FIRST + 6000)) run python scripts/run_scenario.py --backend carla --family nominal --seed 9900 \
    --source policy:/workspace/models/policy/m0_carla.pt --record "$RUNS/videos/x1_b1/nominal_9900" --record-views chase,bev
fi
echo "b1 done; autostop hold left in place (rm /tmp/autostop.hold, then stop the pod)"
