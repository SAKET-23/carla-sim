#!/usr/bin/env bash
# Record a ROS 2 stack run on LiteSim inside carla-sim-ros-dev and turn it into an evidence pack (evidence-recording.md 9b).
#   infra/dev/record_ros_evidence.sh <scenario> <seed> <ticks> [layouts, default L1,L5,L6,L7]
# 1. docker run --rm: build ros2_ws, `ros2 bag record -s mcap --max-bag-duration` + stack.launch.py sim:=litesim supervisor:=l4
#    -> runs/evidence/ros_<scenario>_<seed>/bag (the worktree is mounted at /ws)
# 2. on the host: bag_to_evidence.py -> pack in the same directory, render_evidence.py for each layout.
# The container runs ROS_LOCALHOST_ONLY with a random domain id: other stacks on the shared docker network would otherwise
# publish into the same topics (two odometry sources in one bag). bag_to_evidence.py reports duplicate stamps.
# Needs docker with the prebuilt image carla-sim-ros-dev (infra/dev/Dockerfile.ros-dev) and `uv` on the host.
set -euo pipefail
SCENARIO=${1:?scenario}; SEED=${2:?seed}; TICKS=${3:?ticks}; LAYOUTS=${4:-L1,L5,L6,L7}
cd "$(dirname "$0")/../.."
NAME=ros_${SCENARIO}_${SEED}
OUT=runs/evidence/$NAME
[ ! -e "$OUT" ] || { echo "record_ros_evidence: $OUT exists" >&2; exit 1; }
mkdir -p "$OUT"
# the bag is cut every BAG_SECONDS of wall time; topics are literal names (the regex anchors them)
BAG_SECONDS=${BAG_SECONDS:-30}
TOPICS='/clock|/carla/ego/ground_truth/odom|/carla/ground_truth/objects|/carla/ego/route|/carla/ego/command|/autonomy/mpc_diagnostics|/autonomy/reference|/planning/local_trajectory|/safety/supervisor|/safety/aeb|/safety/health'
AVAIL_GB=$(df -g . | awk 'NR==2{print $4}')
[ "$AVAIL_GB" -ge 30 ] || { echo "record_ros_evidence: only ${AVAIL_GB} GB free (need 30)" >&2; exit 1; }

docker run --rm -v "$PWD":/ws -w /ws -e SCENARIO="$SCENARIO" -e SEED="$SEED" -e TICKS="$TICKS" \
  -e OUT="$OUT" -e TOPICS="$TOPICS" -e BAG_SECONDS="$BAG_SECONDS" \
  -e ROS_LOCALHOST_ONLY=1 -e ROS_DOMAIN_ID=$((100 + RANDOM % 100)) carla-sim-ros-dev bash -c '
set -eo pipefail  # no -u: ROS setup.bash reads unset variables
source /opt/ros/humble/setup.bash
uv pip install -e . --no-deps -q
(cd ros2_ws && python -m colcon build --symlink-install >/dev/null)
source ros2_ws/install/setup.bash
ros2 bag record -s mcap --max-bag-duration "$BAG_SECONDS" -o "$OUT/bag" -e "^($TOPICS)\$" > "$OUT/record.log" 2>&1 &
REC=$!
sleep 4
ros2 launch hybrid_av_bringup stack.launch.py sim:=litesim mode:=ground_truth scenario:="$SCENARIO" seed:="$SEED" \
  supervisor:=l4 foxglove:=false max_ticks:="$TICKS" result_path:="$OUT/result.json" > "$OUT/launch.log" 2>&1 || true
sleep 2
kill -INT "$REC"; wait "$REC" || true
'
uv run python scripts/bag_to_evidence.py "$OUT/bag" --out "$OUT" --scenario "$SCENARIO" --seed "$SEED" \
  --host docker-carla-sim-ros-dev ${OUT:+--result "$OUT/result.json"}
for L in ${LAYOUTS//,/ }; do
  uv run python scripts/render_evidence.py --pack "$OUT" --layout "$L" --out "$OUT/video/$L.mp4"
done
echo "evidence pack: $OUT"
