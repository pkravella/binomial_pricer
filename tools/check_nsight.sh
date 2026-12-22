#!/usr/bin/env bash
# Report the GPU environment and which Nsight profiling modes work here.
# Usage: tools/check_nsight.sh <cuda-binary>
# A blocked profiler is a result, not a script failure, so we keep going.
set -u

if [ $# -ne 1 ] || [ ! -x "$1" ]; then
  echo "usage: $0 <cuda-binary>" >&2
  exit 2
fi
app=$(realpath "$1")
out=$(mktemp -d)

find_tool() {
  command -v "$1" 2>/dev/null && return
  find /usr/local /opt/nvidia /usr/lib -name "$1" \( -type f -o -type l \) \
    -perm -u+x 2>/dev/null | sort -V | tail -n 1
}

run() {
  local name=$1 code
  shift
  echo
  echo "=== $name"
  echo "\$ $*"
  timeout 300 "$@" > "$out/log" 2>&1
  code=$?
  tail -n 40 "$out/log"
  echo "RESULT $name exit=$code"
}

run gpu nvidia-smi
run nvcc nvcc --version
run cpu lscpu
run cores nproc

nsys=$(find_tool nsys)
ncu=$(find_tool ncu)
echo
echo "nsys: ${nsys:-not found}"
echo "ncu:  ${ncu:-not found}"

if [ -n "$nsys" ]; then
  run nsys-version "$nsys" --version
  run nsys-status "$nsys" status --environment
  run nsys-trace "$nsys" profile --trace=cuda --force-overwrite=true -o "$out/trace" "$app"
  [ -f "$out/trace.nsys-rep" ] &&
    run nsys-kernels "$nsys" stats --report cuda_gpu_kern_sum "$out/trace.nsys-rep"
  run nsys-metrics "$nsys" profile --trace=cuda --gpu-metrics-device=all \
    --force-overwrite=true -o "$out/metrics" "$app"
fi

if [ -n "$ncu" ]; then
  run ncu-version "$ncu" --version
  run ncu-basic "$ncu" --set basic -c 1 "$app"
fi

echo
echo "Reports: $out"
