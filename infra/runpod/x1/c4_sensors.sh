#!/usr/bin/env bash
# shellcheck disable=SC2086,SC2046,SC1091  # arguments are fixed words from this file; the env files exist only on the pod
# C4 (fix plan F3): solve time under sensor load. nominal Town10HD x seeds 9900-9902 x loads {none, cameras, lidar_radar, full},
# NMPC ctrlfix, one run at a time on one CARLA server. cgroup cpu.stat is copied before and after each run.
# Usage: c4_sensors.sh [PORT] | DRY=1 c4_sensors.sh (prints the commands, runs nothing). Out /workspace/runs/c4_sensors/<load>/s<seed>/.
# CARLA_CORES / CTRL_CORES: taskset core lists (default: first half / second half of nproc; no pinning with < 4 cores).
# Report: python scripts/c4_report.py /workspace/runs/c4_sensors
set -euo pipefail
OUT=/workspace/runs/c4_sensors; P=${1:-2000}
flags() { # load -> run_scenario flags
  case $1 in
    none) echo --mode A;;
    cameras) echo --mode C --sensors configs/sensors/c4_cameras.yaml;;
    lidar_radar) echo --mode C --sensors configs/sensors/c4_lidar_radar.yaml;;
    full) echo --mode C;;
  esac
}
N=$(nproc); H=$((N / 2))
if [ "$N" -ge 4 ]; then
  CARLA_CORES=${CARLA_CORES:-0-$((H - 1))}; CTRL_CORES=${CTRL_CORES:-$H-$((N - 1))}
  PIN_CARLA="taskset -c $CARLA_CORES"; PIN_CTRL="taskset -c $CTRL_CORES"
else PIN_CARLA=""; PIN_CTRL=""; fi
run() { # load seed
  echo $PIN_CTRL python scripts/run_scenario.py --backend carla $(flags $1) --family nominal --route-set town10hd --seed $2 \
    --controller nmpc --nmpc-config configs/mpc/nmpc_ctrlfix.yaml --safety --junction-gap --vehicle configs/vehicle/carla_model3.yaml \
    --longitudinal-map configs/vehicle/carla_model3_longitudinal.yaml --reference-config configs/reference/carla_reference.yaml \
    --out $OUT/$1/s$2
}
cpu_stat() { # dest
  for f in /sys/fs/cgroup/cpu.stat /sys/fs/cgroup/cpu/cpu.stat; do [ -r $f ] && { cp $f "$1"; return; }; done
  echo "no cgroup cpu.stat" > "$1"
}
if [ -n "${DRY:-}" ]; then
  echo "$PIN_CARLA bash infra/runpod/start_carla.sh --port $P"
  for l in none cameras lidar_radar full; do for s in 9900 9901 9902; do
    echo "HYBRID_MPC_DIAG=1 OMP_NUM_THREADS=1 CARLA_PORT=$P CARLA_TM_PORT=$((P + 6000)) $(run $l $s)"
  done; done; exit 0
fi
set +u; source /etc/profile.d/carla-sim.sh; source /workspace/acados/env.sh; set -u  # the env files read unset variables
cd /workspace/carla-sim; export HYBRID_MPC_DIAG=1 OMP_NUM_THREADS=1
$PIN_CARLA bash infra/runpod/start_carla.sh --port $P  # the lane starts its own server; children inherit the core set
for l in none cameras lidar_radar full; do for s in 9900 9901 9902; do
  d=$OUT/$l/s$s; mkdir -p $d
  echo "=== $(date -u +%T) $l $s"
  cpu_stat $d/cpu_stat_before.txt
  CARLA_PORT=$P CARLA_TM_PORT=$((P + 6000)) eval "$(run $l $s)" || echo "FAILED $l $s"
  cpu_stat $d/cpu_stat_after.txt
done; done
echo "LANE_DONE $P"
