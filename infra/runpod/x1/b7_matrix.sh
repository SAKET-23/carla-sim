#!/usr/bin/env bash
# X1 B7: validation matrix (seeds 60,000-60,049, run once) in tmux, then the report and one recorded episode (media rule).
# Usage: b7_matrix.sh PORTS. Logs in /workspace/logs. Env: REPO, LOGS, RUNS, X1_DRY=1, X1_MEDIA=0.
# The matrix is launched detached; the recorded episode uses a training-range seed (9950), never a validation seed.
set -euo pipefail
PORTS=${1:?usage: b7_matrix.sh PORTS}
REPO=${REPO:-/workspace/carla-sim}; LOGS=${LOGS:-/workspace/logs}; RUNS=${RUNS:-/workspace/runs}
FIRST=${PORTS%%,*}
JOB="python scripts/eval_policy.py --check-seeds $RUNS/x1_edit $RUNS/x1_bundles $RUNS/x1_dagger"
JOB="$JOB && python scripts/eval_policy.py --bench configs/eval/x1_validation.yaml --servers $PORTS --out $RUNS/x1_validation"
JOB="$JOB && python scripts/make_report.py --bench $RUNS/x1_validation --litesim results/litesim/heldout --out $RUNS/x1_report"
if [ "${X1_MEDIA:-1}" = 1 ]; then
  JOB="$JOB && CARLA_PORT=$FIRST CARLA_TM_PORT=$((FIRST + 6000)) python scripts/run_scenario.py --backend carla --family wet_curve --seed 9950"
  JOB="$JOB --source policy:/workspace/models/policy/m0_carla.pt --record $RUNS/videos/x1_b7/wet_curve_9950 --record-views chase,bev"
fi
if [ "${X1_DRY:-0}" = 1 ]; then echo "dry: cd $REPO && ($JOB) 2>&1 | tee $LOGS/x1_b7.log"; exit 0; fi
mkdir -p "$LOGS"; touch /tmp/autostop.hold
tmux new -d -s x1_b7 "cd $REPO && ($JOB) 2>&1 | tee $LOGS/x1_b7.log"
echo "started tmux x1_b7; log $LOGS/x1_b7.log"
