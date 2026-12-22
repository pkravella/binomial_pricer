#!/usr/bin/env bash
# Compare GpuContext settings with the plain calls, all in one batch.
# Usage: tools/bench_v5.sh [output folder]
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-results/v5}
mkdir -p "$out"

for work in "price v3" "iv v4"; do
  read -r mode version <<< "$work"
  for n in 100000 1000000; do
    run() { build/bench --mode "$mode" --version "$version" --n "$n" --json "$out/$mode-$n-$1.json" "${@:2}" > /dev/null; }
    run plain
    for chunk in ${CHUNKS:-25000 100000}; do
      for streams in 1 2 3; do
        run "c$chunk-s$streams" --context --chunk "$chunk" --streams "$streams"
      done
    done
    run plain-again  # shows how far times drifted
  done
done
