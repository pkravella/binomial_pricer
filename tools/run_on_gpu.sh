#!/usr/bin/env bash
# Build for the GPU in this machine, tune the settings that depend on it, then run every
# test and benchmark. Made for rented GPUs such as an H100.
# Usage: tools/run_on_gpu.sh
# Writes results/<gpu>/summary.json and tuning.txt. The T4 results aren't touched.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PATH:/usr/local/cuda/bin"

# Check everything first, since a rented GPU costs money while it sits there.
for tool in nvidia-smi nvcc cmake ctest git python3; do
  command -v "$tool" > /dev/null || { echo "$tool isn't installed" >&2; exit 1; }
done
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0 | tr -d '. ')
cuda=$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')
if [ "$arch" -ge 90 ] && [ "$(printf '%s\n' 11.8 "$cuda" | sort -V | head -n 1)" != 11.8 ]; then
  echo "$gpu needs CUDA 11.8 or later, but nvcc is $cuda" >&2
  exit 1
fi
name=$(echo "$gpu" | sed 's/^NVIDIA //' | tr 'A-Z ' 'a-z-')
echo "$gpu, architecture $arch, CUDA $cuda"

export N=${N:-1000000}  # 100,000 options may be too few to fill a big GPU
tune=build/tune
rm -rf "$tune"
mkdir -p "$tune/levels" "$tune/chunks" "results/$name"

build() {  # build <folder> <levels> [cmake build options]
  cmake -B "$1" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch" \
    -DCMAKE_CUDA_FLAGS="-DV3_LEVELS=$2" > "$tune/build.log" 2>&1 &&
    cmake --build "$1" -j 8 "${@:3}" >> "$tune/build.log" 2>&1 ||
    { tail -n 30 "$tune/build.log" >&2; exit 1; }
}

echo "tuning V3's levels per pass"
for levels in 16 24 32 40 48; do
  build "$tune/build-$levels" "$levels" --target bench
  bench() { "$tune/build-$levels/bench" --json "$tune/levels/$levels@$1.json" --n "$N" "${@:2}" > /dev/null; }
  for steps in 100 500 1000; do bench "price-$steps" --mode price --version v3 --steps $steps; done
  bench iv-100 --mode iv --version v4
done
levels=$(python3 tools/pick_fastest.py "$tune/levels" compute_ms 2> "$tune/levels.txt")
build build "$levels"

echo "tuning V5's chunks and streams"
export CHUNKS="25000 100000 250000 500000"
for chunk in $CHUNKS; do
  for streams in 1 2 3; do
    build/bench --json "$tune/chunks/$chunk-$streams@price-100.json" --n "$N" --mode price \
      --version v3 --context --chunk "$chunk" --streams "$streams" > /dev/null
  done
done
best=$(python3 tools/pick_fastest.py "$tune/chunks" end_to_end_ms 2> "$tune/chunks.txt")
export CHUNK=${best%-*} STREAMS=${best#*-}
{ echo "V3 levels per pass, kernel time"; cat "$tune/levels.txt"
  echo; echo "V5 chunk size and streams, end-to-end time"; cat "$tune/chunks.txt"
} | tee "results/$name/tuning.txt"
echo "using $levels levels, chunks of $CHUNK and $STREAMS stream(s)"

# Rented containers often block hardware counters or leave out the profilers.
export PROFILE=1
if ! ncu --metrics smsp__inst_executed.sum -c 1 build/bench --runs 1 > "$tune/ncu.log" 2>&1 ||
   ! grep -Eq 'smsp__inst_executed.sum +inst +[0-9]' "$tune/ncu.log" ||
   ! nsys --version > /dev/null 2>&1; then
  echo "profiling isn't available here, so the summary won't include it (see $tune/ncu.log)"
  PROFILE=0
fi

SUMMARY=results/$name/summary.json tools/final_run.sh
echo "done: copy results/$name off this machine before you shut it down"
