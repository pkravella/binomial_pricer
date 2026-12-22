#!/usr/bin/env bash
# Trace GpuContext runs of 1,000,000 items and save how far copies overlap kernels.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PATH:/usr/local/cuda/bin"
raw=build/profiles/v5
out=${RESULTS_DIR:-results}/v5
mkdir -p "$raw" "$out"

for work in "price v3" "iv v4"; do
  read -r mode version <<< "$work"
  for chunk in ${CHUNKS:-25000 100000}; do
    for streams in 1 2 3; do
      trace=$raw/$mode-c$chunk-s$streams
      nsys profile --trace=cuda,nvtx --force-overwrite=true -o "$trace" \
        build/bench --mode "$mode" --version "$version" --n 1000000 \
        --context --chunk "$chunk" --streams "$streams" > /dev/null
      nsys export --type sqlite --force-overwrite=true -o "$trace.sqlite" "$trace.nsys-rep" \
        > /dev/null 2>&1
      echo "== $mode $version, 1,000,000 items, chunks of $chunk, $streams stream(s)"
      python3 tools/overlap.py "$trace.sqlite"
    done
  done
done | tee "$out/nsys.txt"
