#!/usr/bin/env bash
# Run the load test at several concurrency levels and write loadtest/results/summary.md.
# Usage: loadtest/run.sh [host] [seconds] [users...]
set -euo pipefail
HOST=${1:-http://localhost:8000}
DURATION=${2:-60}
shift 2 2>/dev/null || true
LEVELS=${*:-10 50 100}
OUT=loadtest/results
mkdir -p "$OUT"

# Warm up the models and connection pools.
for _ in $(seq 20); do
  curl -fsS -o /dev/null -X POST "$HOST/search" -H 'content-type: application/json' \
    -d '{"query":"warm up"}'
done

for USERS in $LEVELS; do
  echo "== $USERS concurrent users for ${DURATION}s"
  locust -f loadtest/locustfile.py --host "$HOST" --headless \
    -u "$USERS" -r "$USERS" -t "${DURATION}s" --only-summary \
    --csv "$OUT/u$USERS" >/dev/null 2>&1 || true
done

python loadtest/summarize.py "$OUT" $LEVELS | tee "$OUT/summary.md"
