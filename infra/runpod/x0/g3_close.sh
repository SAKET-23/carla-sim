#!/usr/bin/env bash
# X0 A18 / B7: collect the G3 close-out files into one folder: detection_ap.json, trt_latency.json, the engines' sizes and the
# step logs. A missing result file is reported and the rest is still collected (exit 1 at the end).
# Env: G3_CLOSE_OUT (/workspace/runs/x0_g3), G3_RUNS (/workspace/runs/g3), G3_ENGINES (/workspace/models/engines),
# G3_LOGS (/workspace/logs; copies x0_*.log).
set -euo pipefail

OUT=${G3_CLOSE_OUT:-/workspace/runs/x0_g3}
RUNS=${G3_RUNS:-/workspace/runs/g3}
ENGINES=${G3_ENGINES:-/workspace/models/engines}
LOGS=${G3_LOGS:-/workspace/logs}
mkdir -p "$OUT/logs"

missing=0
for f in detection_ap.json trt_latency.json; do
  if [ -f "$RUNS/$f" ]; then cp "$RUNS/$f" "$OUT/$f"; else echo "g3_close: missing $RUNS/$f" >&2; missing=1; fi
done
find "$ENGINES" -name '*.plan' -exec ls -l {} + > "$OUT/engine_sizes.txt" 2> /dev/null || true
[ -s "$OUT/engine_sizes.txt" ] || { echo "g3_close: no engines under $ENGINES" >&2; missing=1; }
for f in "$LOGS"/x0_*.log; do [ -f "$f" ] && cp "$f" "$OUT/logs/"; done
echo "g3_close: collected into $OUT"
exit "$missing"
