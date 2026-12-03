#!/usr/bin/env bash
# LiteSim M6a (PPO fine-tune, B_edit policy steps) and M6b (min(20 x B_edit, 2M)) per family, sequential.
# --budgets prints the budgets as JSON and exits. ENVS (default 4) = worker processes per run.
set -euo pipefail
cd "$(dirname "$0")/.."
budgets() {
  uv run python - <<'PY'
import json
from hybrid_av.weightspace.loop import b_edit
out = {}
for f in ("wet_curve", "merge_deadlock"):
    a = b_edit(json.load(open(f"results/litesim/phase4/{f}_claude/summary.json")))
    out[f] = {"m6a": a, "m6b": min(20 * a, 2_000_000)}
print(json.dumps(out))
PY
}
if [ "${1:-}" = "--budgets" ]; then budgets; exit 0; fi
B=$(budgets)
for f in wet_curve merge_deadlock; do
  for m in m6a m6b; do
    ls "runs/litesim_${m}_$f"/*/actor_final.pt >/dev/null 2>&1 && continue  # finished: skip on rerun
    n=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['$f']['$m'])" "$B")
    uv run python scripts/train_ppo.py --config configs/ppo/finetune_ood.yaml --backend litesim \
      --init-actor results/litesim/phase3/actor_final.pt --scenario-mix "$f" --total-steps "$n" \
      --envs "${ENVS:-4}" --out "runs/litesim_${m}_$f"
  done
done
