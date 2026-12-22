#!/usr/bin/env bash
# Profile one version and save text summaries in results/<version>/
# (or $RESULTS_DIR/<version>/).
# Usage: tools/profile.sh <price|iv> <version>
set -euo pipefail

if [ $# -ne 2 ]; then
  echo "usage: $0 <price|iv> <version>" >&2
  exit 2
fi
mode=$1 version=$2
cd "$(dirname "$0")/.."
export PATH="$PATH:/usr/local/cuda/bin"
bench=(build/bench --mode "$mode" --version "$version")
out=${RESULTS_DIR:-results}/$version
raw=build/profiles/$version
mkdir -p "$out" "$raw"

# Timeline: kernels, copies and the benchmark's named phases.
nsys profile --trace=cuda,nvtx --force-overwrite=true -o "$raw/trace" "${bench[@]}" > /dev/null
nsys stats --force-export=true --report nvtx_sum --report cuda_gpu_kern_sum \
  --report cuda_gpu_mem_time_sum --report cuda_api_sum "$raw/trace.nsys-rep" 2> /dev/null |
  tr -s ' -' | grep -v '^[- ]*$' > "$out/nsys.txt"

# Hardware counters for the first kernel launch in the measured phase, cut down to
# the numbers that say what limits the kernel.
ncu --set detailed --section WarpStateStats \
  --metrics smsp__inst_executed.sum,smsp__thread_inst_executed_per_inst_executed.ratio \
  --nvtx --nvtx-include "measured/" -c 1 --force-overwrite \
  -o "$raw/kernel" "${bench[@]}" --runs 1 > /dev/null
ncu --import "$raw/kernel.ncu-rep" --print-details header | tr -s ' -' | grep -E \
  'kernel<|SM Frequency|Duration|Elapsed Cycles cycle|Throughput %|SM Busy|Pipes Busy|Max Bandwidth|Hit Rate|Spilling Requests|Memory Throughput Mbyte|Registers Per|Achieved Occ|Branch Eff|Cycles Per Issued|Active Threads|inst_executed|^ (OPT|WRN)' \
  > "$out/ncu.txt"

echo "saved $out/nsys.txt and $out/ncu.txt"
