#!/usr/bin/env bash
# Pod: acados v0.6.1 (+ t_renderer) built into /workspace/acados (persistent), acados_template into /opt/venv (not persistent:
# re-run after a pod restart; the build is skipped, so it takes seconds). Idempotent; ends by generating and compiling the
# NMPC solver C code, so a missing compiler/t_renderer fails here and not in a run.
# Usage: install_acados.sh [--dry-run]. Env: ACADOS_DIR (/workspace/acados), VENV (/opt/venv), REPO (/workspace/carla-sim).
# Afterwards, in every shell that runs the NMPC: source $ACADOS_DIR/env.sh
set -euo pipefail

ACADOS_DIR=${ACADOS_DIR:-/workspace/acados}
VENV=${VENV:-/opt/venv}
REPO=${REPO:-/workspace/carla-sim}
die() { echo "install_acados: $*" >&2; exit 1; }
run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }

DRY=0
case "${1:-}" in
  "") ;;
  --dry-run) DRY=1 ;;
  *) die "unknown argument: $1" ;;
esac

case "$(uname -m)" in x86_64) PLAT=linux-amd64 ;; aarch64|arm64) PLAT=linux-arm64 ;; *) die "unsupported arch $(uname -m)" ;; esac
PY=$VENV/bin/python
if [ "$DRY" = 0 ]; then
  [ -x "$PY" ] || die "no python at $PY"
  for t in git cmake make cc curl; do command -v "$t" > /dev/null || die "missing $t (apt-get install -y git cmake build-essential curl)"; done
fi
pipi() { if command -v uv > /dev/null; then uv pip install --python "$PY" "$@"; else "$PY" -m pip install "$@"; fi; }

if [ -f "$ACADOS_DIR/lib/libacados.so" ]; then echo "acados already built in $ACADOS_DIR"; else
  [ -d "$ACADOS_DIR/.git" ] || run git clone https://github.com/acados/acados.git --branch v0.6.1 --recursive "$ACADOS_DIR"
  run cmake -S "$ACADOS_DIR" -B "$ACADOS_DIR/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ACADOS_DIR"
  run cmake --build "$ACADOS_DIR/build" --target install -j"$(nproc)"
fi

if [ -x "$ACADOS_DIR/bin/t_renderer" ]; then echo "t_renderer present"; else
  if [ "$DRY" = 1 ]; then TERA=x.y.z; else
    TERA=$(grep -Eo "TERA_DEFAULT_VERSION = .[0-9.]+" "$ACADOS_DIR/interfaces/acados_template/acados_template/utils.py" | grep -Eo "[0-9.]+$") || die "t_renderer version not found"
  fi
  run mkdir -p "$ACADOS_DIR/bin"
  run curl -fsSL -o "$ACADOS_DIR/bin/t_renderer" "https://github.com/acados/tera_renderer/releases/download/v$TERA/t_renderer-v$TERA-$PLAT"
  run chmod +x "$ACADOS_DIR/bin/t_renderer"
fi

# --no-deps: its metadata caps casadi<=3.8.1, the repo pins 3.8.2 (same as infra/runpod/x6/build_acados.sh)
if [ "$DRY" = 1 ]; then echo "+ pip install --no-deps -e $ACADOS_DIR/interfaces/acados_template; pip install casadi==3.8.2 cython deprecated wrapt into $VENV"; else
  pipi --no-deps -e "$ACADOS_DIR/interfaces/acados_template"
  pipi "casadi==3.8.2" cython deprecated wrapt
fi

if [ "$DRY" = 1 ]; then echo "+ write $ACADOS_DIR/env.sh, then generate and compile the NMPC solver with $PY"; exit 0; fi
cat > "$ACADOS_DIR/env.sh" <<EOF
export ACADOS_SOURCE_DIR=$ACADOS_DIR
export LD_LIBRARY_PATH=$ACADOS_DIR/lib:\${LD_LIBRARY_PATH:-}
EOF
# shellcheck disable=SC1091
source "$ACADOS_DIR/env.sh"
[ -f "$REPO/scripts/mpc_timing_case.py" ] || die "missing $REPO/scripts/mpc_timing_case.py (set REPO) to build the solver"
(cd "$(mktemp -d)" && "$PY" "$REPO/scripts/mpc_timing_case.py" nmpc --steps 60) || die "NMPC solver C code could not be generated or compiled"
echo "acados ok; in each shell: source $ACADOS_DIR/env.sh"
