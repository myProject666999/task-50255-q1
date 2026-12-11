#!/usr/bin/env bash
# Wait until the machine load drops (or timeout), then collect clean CPU-time
# and wall SLO numbers into docs/bench-results.raw.log.  Useful on shared
# benchmark VMs where sibling tasks saturate all cores.
#
# Usage: tools/quiet_bench.sh [max_wait_seconds] [load_threshold]
set -u
cd "$(dirname "$0")/.."
MAX_WAIT="${1:-3600}"
THRESH="${2:-5}"
OUT=docs/bench-results.raw.log
mkdir -p docs
: > "$OUT"
start=$(date +%s)
while :; do
  l=$(awk '{print $1}' /proc/loadavg)
  echo "$(date +%T) load=$l (threshold $THRESH)" >> "$OUT"
  if awk "BEGIN{exit !($l < $THRESH)}"; then break; fi
  now=$(date +%s); [ $((now - start)) -ge "$MAX_WAIT" ] && break
  sleep 30
done
{
  echo "### quiet CPU bench $(date +%F\ %T)"
  taskset -c 0 ./build/bench_histo --cpu
  echo
  echo "### full wall bench $(date +%F\ %T)"
  ./build/bench_histo
  echo "DONE $(date +%F\ %T)"
} >> "$OUT" 2>&1
echo "results -> $OUT"
