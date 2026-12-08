#!/usr/bin/env bash
# Learned base policy vs the rule-based expert in CARLA: nominal, wet_curve and nominal on Town10HD, one recorded run each.
# Usage: policy_vs_expert.sh [--dry-run] PORT   (PORT = one CARLA RPC port, e.g. 2000; TM port = PORT+6000). Logs in $RUNS/policy_vs_expert.
# Env: REPO, RUNS (/workspace/runs), SEED (9900, a training-range seed), POLICY (default: the base policy of the X1 A7 held-out run).
set -euo pipefail
DRY=${X1_DRY:-0}; [ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
PORT=${1:?usage: policy_vs_expert.sh [--dry-run] PORT}
REPO=${REPO:-/workspace/carla-sim}; RUNS=${RUNS:-/workspace/runs}; SEED=${SEED:-9900}
POLICY=${POLICY:-results/litesim/heldout/policies/base_policy.pt}
[ "$DRY" = 1 ] || cd "$REPO"
for src in "policy:$POLICY" expert; do
  for sc in "nominal:" "wet_curve:" "nominal:--route-set town10hd"; do
    fam=${sc%%:*}; extra=${sc#*:}; tag=${extra:+_${extra##* }}
    cmd="CARLA_PORT=$PORT CARLA_TM_PORT=$((PORT + 6000)) python scripts/run_scenario.py --backend carla --family $fam $extra --seed $SEED"
    cmd="$cmd --source $src --out $RUNS/policy_vs_expert/${src%%:*}_$fam$tag --record $RUNS/videos/policy_vs_expert/${src%%:*}_$fam$tag --record-views chase,bev"
    if [ "$DRY" = 1 ]; then echo "dry: $cmd"; else eval "$cmd"; fi
  done
done
