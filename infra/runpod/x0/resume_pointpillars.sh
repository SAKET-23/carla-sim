#!/usr/bin/env bash
# X0 A18 / B5: resume PointPillars training from the epoch-67 checkpoint (G3 paused at epoch 67 of 80).
# Usage: resume_pointpillars.sh CKPT
# Refuses while CARLA runs (G3 constraint: it starves the trainer) and unless the train split has exactly 6400 ids: adam_onecycle
# positions the learning rate by the global iteration over 800 iterations per epoch x 80, and --ckpt restores epoch 67 / iteration
# 53,600, so any other count shifts the remaining annealing. Then checks the first `Train:` log line: epoch 68/80, [0/800], LR near
# 5.110e-04, Acc_iter 53601.
# Env: RESUME_DATA (/workspace/datasets/det), RESUME_LOG (/workspace/logs/x0_resume_pointpillars.log), RESUME_REPO
# (/workspace/carla-sim), RESUME_CHECK_LOG=FILE (check that log's first Train: line and exit; start nothing).
set -euo pipefail

CKPT=${1:?usage: resume_pointpillars.sh CKPT}
DATA=${RESUME_DATA:-/workspace/datasets/det}
LOG=${RESUME_LOG:-/workspace/logs/x0_resume_pointpillars.log}
REPO=${RESUME_REPO:-/workspace/carla-sim}
die() { echo "resume_pointpillars: $*" >&2; exit 1; }

check_first_line() { # LOGFILE
  local line
  line=$(grep -m1 'INFO  Train:' "$1" || true)
  [ -n "$line" ] || die "no Train: line in $1"
  echo "$line" | grep -Eq 'Train: +68/80 .*\[ *0/800 .*LR: 5\.1[0-9]{2}e-04 .*Acc_iter 53601( |$)' \
    || die "first Train: line is not epoch 68/80 [0/800] LR ~5.110e-04 Acc_iter 53601: $line"
}

if pgrep -f CarlaUE4 > /dev/null; then die "CarlaUE4 is running; stop it first (stop_carla.sh --all)"; fi
[ -f "$CKPT" ] || die "checkpoint not found: $CKPT"
n=$(grep -c . "$DATA/ImageSets/train.txt") || n=0
[ "$n" -eq 6400 ] || die "$DATA/ImageSets/train.txt has $n ids, need exactly 6400 (800 iterations per epoch at batch 8)"

if [ -n "${RESUME_CHECK_LOG:-}" ]; then check_first_line "$RESUME_CHECK_LOG"; exit 0; fi

mkdir -p "$(dirname "$LOG")"
: > "$LOG"
python "$REPO/scripts/train_pcdet.py" --pcdet-root /workspace/venvs/src/OpenPCDet train -- \
  --cfg_file configs/perception/openpcdet/pointpillar_carla.yaml --batch_size 8 --epochs 80 --extra_tag g3 \
  --ckpt "$CKPT" --ckpt_save_interval 1 > "$LOG" 2>&1 &
train=$!
for _ in $(seq 300); do # up to 10 min for the first Train: line
  grep -q 'INFO  Train:' "$LOG" && break
  kill -0 "$train" 2> /dev/null || break
  sleep 2
done
if ! check_first_line "$LOG"; then kill "$train" 2> /dev/null || true; exit 1; fi
echo "resume ok, training continues (log $LOG)"
wait "$train"
