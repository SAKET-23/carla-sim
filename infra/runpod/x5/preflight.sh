#!/usr/bin/env bash
# X5 B1 pre-flight: start CARLA, list the maps (are Town06 and Town07 there?), check the X0-final checkpoint and the
# free disk, run the instance-id check, stop CARLA. Output goes to $LOGS/x5_preflight.log; copy the answers into results/x5/.
# Env: DATA (/workspace/datasets), MODELS (/workspace/models), LOGS (/workspace/logs), REPO (/workspace/carla-sim), X5_DRY=1 (print the plan, run nothing).
set -euo pipefail
# shellcheck disable=SC1090,SC1091
. "$(dirname "$0")/common.sh"

CKPT=${CKPT:-$MODELS/checkpoints/pointpillars.pth}
mkdir -p "$LOGS"
[ -f "$CKPT" ] || die "X0-final checkpoint missing: $CKPT (scp it from the Mac and compare sha256sum)"
sha256sum "$CKPT" | tee -a "$LOGS/x5_preflight.log"
free_gb=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 60 ] || die "only ${free_gb} GB free on /workspace, need 60"
trap '"$REPO/infra/runpod/stop_carla.sh" --all > /dev/null 2>&1 || true' EXIT
run "$REPO/infra/runpod/start_carla.sh" --quality "${CARLA_QUALITY:-Low}"
run python - <<'PY' | tee -a "$LOGS/x5_preflight.log"
import carla
maps = sorted(m.split("/")[-1] for m in carla.Client("localhost", 2000).get_available_maps())
print("maps:", maps)
for town in ("Town06", "Town07"):
    print(town, "present" if any(m.startswith(town) for m in maps) else "MISSING")
PY
run python "$REPO/scripts/check_instance_ids.py" | tee -a "$LOGS/x5_preflight.log"
