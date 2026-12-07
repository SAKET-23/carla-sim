#!/usr/bin/env bash
# X5 B5: widen the X0-final checkpoint, smoke-test the painted config, run the two 20-epoch fine-tunes.
# Usage: finetune_pp.sh widen|smoke|unpainted|painted. Refuses while CARLA runs.
# Env: DATA (/workspace/datasets), MODELS (/workspace/models), LOGS (/workspace/logs), REPO (/workspace/carla-sim), X5_DRY=1 (print the plan, run nothing).
set -euo pipefail
# shellcheck disable=SC1090,SC1091
. "$(dirname "$0")/common.sh"

refuse_with_carla
pgrep -f CarlaUE4 && exit 1
CK=$MODELS/checkpoints
PCDET=${PCDET_ROOT:-/workspace/venvs/src/OpenPCDet}
train() { # CFG EXTRA_TAG PRETRAINED [more train_pcdet args]
  local cfg=$1 tag=$2 pre=$3
  shift 3
  run python "$REPO/scripts/train_pcdet.py" --pcdet-root "$PCDET" "$@" train -- --cfg_file "$cfg" --batch_size 8 \
    --extra_tag "$tag" --pretrained_model "$pre" --ckpt_save_interval 1
}
mkdir -p "$LOGS"
case "${1:-}" in
  widen) run python "$REPO/scripts/widen_checkpoint.py" --src "$CK/pointpillars.pth" --dst "$CK/pointpillars_w9.pth" --extra 9 ;;
  smoke) train configs/perception/openpcdet/pointpillar_painted.yaml x5_smoke "$CK/pointpillars_w9.pth" --paint-dropout --epochs 1 ;;
  unpainted)
    touch /tmp/autostop.hold
    train configs/perception/openpcdet/pointpillar_carla.yaml x5_unpainted "$CK/pointpillars.pth" --epochs 20 2>&1 | tee "$LOGS/x5_unpainted.log"
    ;;
  painted)
    touch /tmp/autostop.hold
    train configs/perception/openpcdet/pointpillar_painted.yaml x5_painted "$CK/pointpillars_w9.pth" --paint-dropout --epochs 20 2>&1 | tee "$LOGS/x5_painted.log"
    ;;
  *) die "usage: finetune_pp.sh widen|smoke|unpainted|painted" ;;
esac
