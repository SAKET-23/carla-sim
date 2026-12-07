# shellcheck shell=bash
# Sourced by the X5 pod scripts: paths from the environment and a dry-run switch.
set -euo pipefail
# shellcheck disable=SC2034  # the sourcing scripts use these
DATA=${DATA:-/workspace/datasets}
MODELS=${MODELS:-/workspace/models}
LOGS=${LOGS:-/workspace/logs}
REPO=${REPO:-/workspace/carla-sim}
DRY=${X5_DRY:-0}
die() { echo "$(basename "$0"): $*" >&2; exit 1; }
run() { # CMD...: run it (logged to stdout), or print it under X5_DRY=1
  if [ "$DRY" = 1 ]; then echo "dry: $*"; else "$@"; fi
}
refuse_with_carla() { # call before any python: CARLA starves the trainer and the painter
  if pgrep -f CarlaUE4 > /dev/null; then echo "$(basename "$0"): CarlaUE4 is running; stop it first (stop_carla.sh --all)" >&2; fi
}
