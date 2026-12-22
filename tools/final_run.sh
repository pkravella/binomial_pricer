#!/usr/bin/env bash
# Run every test, benchmark and profile in one go and write results/summary.json.
# Takes several minutes on a T4. Raw output goes to build/final.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PATH:/usr/local/cuda/bin"
out=build/final
rm -rf "$out"
mkdir -p "$out/bench"
git rev-parse --short HEAD > "$out/commit.txt"

echo "tests"
ctest --test-dir build --verbose > "$out/tests.txt" || { tail -40 "$out/tests.txt"; exit 1; }
build/race_check > "$out/race.txt"

bench() { build/bench --json "$out/bench/$1.json" "${@:2}"; }
echo "pricing"
for steps in 100 500 1000; do
  for version in v0 v1 v2 v3; do
    bench "price-$version-$steps" --mode price --version $version --steps $steps
  done
  bench "price-v5-$steps" --mode price --version v3 --steps $steps \
    --context --chunk 25000 --streams 2
done
bench price-original-100 --mode price --version original
bench price-v0-100-again --mode price --version v0  # shows how far times drifted
echo "implied vol"
for version in bisectv0 bisectbest v4; do
  bench "iv-$version-100" --mode iv --version $version
done
bench iv-v5-100 --mode iv --version v4 --context --chunk 25000 --streams 2
echo "cpu"
for threads in 1 2; do
  bench "cpu-$threads-threads-100" --mode cpu --version fast --threads $threads
done
echo "chunks and streams"
tools/bench_v5.sh "$out/bench"

echo "profiles"
for version in v0 v1 v2 v3; do RESULTS_DIR=$out/profiles tools/profile.sh price $version; done
for version in bisectbest v4; do RESULTS_DIR=$out/profiles tools/profile.sh iv $version; done
# The detailed counter set replays this one-second kernel too many times.
mkdir -p "$out/profiles/bisectv0"
ncu --set basic --metrics smsp__inst_executed.sum,smsp__thread_inst_executed_per_inst_executed.ratio \
  --nvtx --nvtx-include "measured/" -c 1 --print-details header \
  build/bench --mode iv --version bisectv0 --runs 1 | tr -s ' -' > "$out/profiles/bisectv0/ncu.txt"
RESULTS_DIR=$out/profiles tools/profile_v5.sh > /dev/null
cp "$out/profiles/v5/nsys.txt" "$out/overlap.txt"

python3 tools/make_summary.py "$out" > results/summary.json
sha256sum results/summary.json
