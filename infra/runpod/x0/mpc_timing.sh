#!/usr/bin/env bash
# X0 B1: why the MPC solves in 15 ms on the pod. One CSV row per case: bare OSQP solve vs bare acados NMPC vs the mpc_node path, 1 vs 4 threads,
# pinned (taskset -c 0) vs unpinned, with and without an idle CARLA server; cgroup throttling counters around each case.
# A failing case writes `error=<reason>` in the error column and the run continues (exit 1 at the end).
# Usage: mpc_timing.sh [--dry-run]. Env: OUT_DIR (/workspace/x0/mpc), REPO (/workspace/carla-sim), STEPS (2000),
# MPC_TIMING_PY (python; e.g. "uv run --extra dev python" on the Mac), MPC_TIMING_CARLA=0 (skip the CARLA cases).
# Without taskset (macOS) pinned is "n/a"; on Linux a missing taskset is fatal.
set -euo pipefail

OUT_DIR=${OUT_DIR:-/workspace/x0/mpc}
REPO=${REPO:-/workspace/carla-sim}
STEPS=${STEPS:-2000}
# shellcheck disable=SC1091
[ -f /workspace/acados/env.sh ] && . /workspace/acados/env.sh # pod: acados env from install_acados.sh
read -ra PY <<< "${MPC_TIMING_PY:-python}"
HEADER="case,threads,pinned,carla,n,p50_ms,p99_ms,max_ms,throttled_before,throttled_after,error"
die() { echo "mpc_timing: $*" >&2; exit 1; }
log() { echo "mpc_timing: $*" >&2; }

DRY=0
case "${1:-}" in
  "") ;;
  --dry-run) DRY=1 ;;
  *) die "unknown argument: $1" ;;
esac

if command -v taskset > /dev/null; then PINS="no yes"; elif [ "$(uname)" = Linux ]; then die "taskset not found"; else PINS="n/a"; fi
CARLAS="no yes"
[ "${MPC_TIMING_CARLA:-1}" = 0 ] && CARLAS="no"

[ -f "$REPO/scripts/mpc_timing_case.py" ] || die "missing $REPO/scripts/mpc_timing_case.py"
if [[ " $CARLAS " == *" yes "* ]]; then
  for f in start_carla.sh stop_carla.sh; do [ -x "$REPO/infra/runpod/$f" ] || die "missing or not executable $REPO/infra/runpod/$f"; done
fi

cases() { # prints "mode threads pinned carla"; the no-CARLA cases come first, CARLA is started once for the rest
  local c m t p
  for c in $CARLAS; do for m in bare nmpc node; do for t in 1 4; do for p in $PINS; do echo "$m $t $p $c"; done; done; done; done
}

if [ "$DRY" = 1 ]; then
  echo "header: $HEADER"
  while read -r m t p c; do echo "case: ${m}_t${t}_pin-${p//\//}_carla-$c threads=$t pinned=$p carla=$c"; done < <(cases)
  "${PY[@]}" -c "import numpy, osqp" || die "python cannot import numpy and osqp (set MPC_TIMING_PY)"
  # acados is pod-only (install_acados.sh); a real run's nmpc rows fail loudly without it
  "${PY[@]}" -c "import acados_template" 2>/dev/null || echo "warning: acados_template missing: nmpc rows need infra/runpod/install_acados.sh"
  echo "prereqs ok"
  exit 0
fi

throttle() { # nr_throttled:throttled_usec from the cgroup cpu.stat, or n/a
  local f=/sys/fs/cgroup/cpu.stat
  [ -r "$f" ] && awk '$1=="nr_throttled"{n=$2} $1=="throttled_usec"{u=$2} END{if (n=="") print "n/a"; else print n ":" u}' "$f" || echo "n/a"
}

fails=0
run_case() { # MODE THREADS PINNED CARLA
  local m=$1 t=$2 p=$3 c=$4 pre=() before after out err=""
  [ "$p" = yes ] && pre=(taskset -c 0)
  before=$(throttle)
  if out=$(env OMP_NUM_THREADS="$t" MKL_NUM_THREADS="$t" OPENBLAS_NUM_THREADS="$t" ${pre[@]+"${pre[@]}"} "${PY[@]}" \
    "$REPO/scripts/mpc_timing_case.py" "$m" --steps "$STEPS" 2> /dev/null); then
    out=$(tail -n 1 <<< "$out")
  else
    out=",,,"
    err="error=case failed"
    fails=1
  fi
  after=$(throttle)
  echo "${m}_t${t}_pin-${p//\//}_carla-$c,$t,$p,$c,$out,$before,$after,$err" >> "$OUT_DIR/mpc_timing.csv"
  log "$m threads=$t pinned=$p carla=$c -> ${out:-} ${err}"
}

mkdir -p "$OUT_DIR"
echo "$HEADER" > "$OUT_DIR/mpc_timing.csv"
{ echo "nproc $(nproc 2> /dev/null || sysctl -n hw.ncpu)"; cat /sys/fs/cgroup/cpu.max 2> /dev/null || echo "cpu.max n/a"; } > "$OUT_DIR/env.txt"
started=0
while read -r m t p c; do
  if [ "$c" = yes ] && [ "$started" = 0 ]; then
    "$REPO/infra/runpod/start_carla.sh" || die "start_carla.sh failed"
    started=1
    sleep 15 # let the server settle to idle
  fi
  run_case "$m" "$t" "$p" "$c"
done < <(cases)
[ "$started" = 1 ] && "$REPO/infra/runpod/stop_carla.sh"
log "wrote $OUT_DIR/mpc_timing.csv"
exit "$fails"
