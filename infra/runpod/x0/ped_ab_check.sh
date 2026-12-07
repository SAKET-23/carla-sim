#!/usr/bin/env bash
# X0: pedestrian-label A/B for the detection generator: one town, N frames, no_rendering on (default) and then off.
# Prints, per run, the pedestrian label count (boxes) and the LiDAR points inside those boxes. CARLA must already be running.
# Env: TOWN (Town10HD_Opt), FRAMES (200), OUT (/workspace/x0/ped_ab), REPO (/workspace/carla-sim), PORT (2000), DRY=1 (print only).
set -euo pipefail

TOWN=${TOWN:-Town10HD_Opt}
FRAMES=${FRAMES:-200}
OUT=${OUT:-/workspace/x0/ped_ab}
REPO=${REPO:-/workspace/carla-sim}
PORT=${PORT:-2000}
DRY=${DRY:-0}

gen_cmd() { # FLAG -> CMD, with its own out dir
  CMD=(python "$REPO/scripts/gen_detection_dataset.py" --towns "$TOWN" --frames-per-town "$FRAMES" --split train
    --out "$OUT/$1" --port "$PORT" --seed 0 --stride 10 --warmup 50 "--$1")
}

count_peds() { # DIR -> "pedestrian labels N, lidar points on pedestrians M"
  python - "$1" "$REPO" << 'PY'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[2] + "/scripts")
import numpy as np
from gen_detection_dataset import points_in_box
from hybrid_av.perception.datasets.carla_kitti_writer import read_labels
from hybrid_av.types import ObjectClass

root, n, pts = Path(sys.argv[1]), 0, 0
for f in sorted((root / "labels").glob("*.txt")):
    p = np.load(root / "points" / (f.stem + ".npy"))
    for b in read_labels(f):
        if b.cls == ObjectClass.PEDESTRIAN:
            n, pts = n + 1, pts + points_in_box(p, b)
print(f"pedestrian labels {n}, lidar points on pedestrians {pts}")
PY
}

for flag in no-rendering no-no-rendering; do
  gen_cmd "$flag"
  if [ "$DRY" = 1 ]; then echo "dry: ${CMD[*]}"; continue; fi
  rm -rf "${OUT:?}/$flag"
  "${CMD[@]}"
  echo "$TOWN $flag: $(count_peds "$OUT/$flag")"
done
