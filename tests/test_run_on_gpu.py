"""Runs tools/run_on_gpu.sh on a made-up GPU, in a copy of the repo's scripts."""
import json
import os
import pathlib
import shutil
import subprocess
import tempfile

repo = pathlib.Path(__file__).resolve().parent.parent

# Stands in for the benchmark. V3 is fastest with 40 levels, and GpuContext with
# chunks of 250,000 on 3 streams.
BENCH = r'''#!/usr/bin/env python3
import json, pathlib, re, sys
args = dict(zip(sys.argv[1::1], sys.argv[2::1]))
cache = pathlib.Path(__file__).with_name("CMakeCache.txt").read_text()
levels = int(re.search(r"V3_LEVELS=(\d+)", cache)[1])
with open("bench.log", "a") as log:
    log.write(" ".join(sys.argv[1:]) + "\n")
ms = 1 + abs(levels - 40) / 10
if "--context" in args:
    ms += abs(int(args["--chunk"]) - 250000) / 1e5 + abs(int(args["--streams"]) - 3)
timing = {"median": ms, "min": ms, "max": ms}
if "--json" in args:
    pathlib.Path(args["--json"]).write_text(json.dumps({
        "gpu": "NVIDIA H100 PCIe", "driver": "1", "cuda": "12.4", "cpu": "Xeon",
        "n": int(args.get("--n", 100000)), "compute_ms": timing, "end_to_end_ms": timing}))
'''
RACE = r'''#!/bin/sh
echo "threads run error off changed"
echo "32 1 0.004 0 0"
echo "32 2 0.004 0 0"
'''
CMAKE = f'''#!/usr/bin/env python3
import os, pathlib, sys
args = sys.argv[1:]
if args[0] == "-B":
    folder = pathlib.Path(args[1])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "CMakeCache.txt").write_text("\\n".join(args))
else:
    for name, text in (("bench", {BENCH!r}), ("race_check", {RACE!r})):
        path = pathlib.Path(args[1]) / name
        path.write_text(text)
        path.chmod(0o755)
'''
FAKES = {
    "nvidia-smi": '#!/bin/sh\ncase "$*" in\n*compute_cap*) echo 9.0 ;;\n*name*) echo "NVIDIA H100 PCIe" ;;\nesac\n',
    "nvcc": "#!/bin/sh\necho 'Cuda compilation tools, release 12.4, V12.4.131'\n",
    # Exits cleanly without any counters, which must not count as working.
    "ncu": "#!/bin/sh\necho 'counters are blocked' >&2\n",
    "nsys": "#!/bin/sh\n",
    "ctest": "#!/bin/sh\necho '100% tests passed, 0 tests failed out of 7'\n",
    "git": "#!/bin/sh\necho abc1234\n",
    "cmake": CMAKE,
}


def run_on_gpu(root, **changes):
    fakes = root / "fakes"
    fakes.mkdir()
    for name, text in {**FAKES, **changes}.items():
        if text is None:
            continue
        (fakes / name).write_text(text)
        (fakes / name).chmod(0o755)
    shutil.copytree(repo / "tools", root / "tools")
    (root / "results").mkdir()
    (root / "results/summary.json").write_text("T4 numbers\n")
    # The real script runs this test too, so drop the settings it exports.
    settings = {"N", "CHUNK", "STREAMS", "CHUNKS", "PROFILE", "SUMMARY"}
    env = {key: value for key, value in os.environ.items() if key not in settings}
    env = {**env, "PATH": f"{fakes}:{os.environ['PATH']}"}
    return subprocess.run([str(root / "tools/run_on_gpu.sh")], env=env, capture_output=True,
                          text=True)


with tempfile.TemporaryDirectory() as name:
    root = pathlib.Path(name)
    result = run_on_gpu(root)
    assert result.returncode == 0, result.stdout + result.stderr

    # The final build targets the H100 and uses the fastest level count.
    cache = (root / "build/CMakeCache.txt").read_text()
    assert "-DCMAKE_CUDA_ARCHITECTURES=90" in cache, cache
    assert "V3_LEVELS=40" in cache, cache

    # Results go in this card's own folder and leave the T4's alone.
    assert (root / "results/summary.json").read_text() == "T4 numbers\n"
    summary = json.loads((root / "results/h100-pcie/summary.json").read_text())
    assert summary["settings"] == {"n": 1000000, "v3_levels": 40, "chunk": 250000, "streams": 3}
    assert summary["environment"]["gpu"] == "NVIDIA H100 PCIe"
    assert summary["benchmarks"]["price-v3-100"]["n"] == 1000000
    assert "price-1000000-c250000-s3" in summary["benchmarks"]
    assert summary["profiles"] == {} and summary["overlap"] == {}
    assert "profiling isn't available" in result.stdout
    assert "40" in (root / "results/h100-pcie/tuning.txt").read_text()
    # The tuned settings are the ones the V5 benchmark used.
    log = (root / "bench.log").read_text().splitlines()
    assert any("price-v5-100.json" in line and "--chunk 250000 --streams 3" in line
               and "--n 1000000" in line for line in log)

# An old compiler can't build for this card, so it should stop before doing any work.
with tempfile.TemporaryDirectory() as name:
    root = pathlib.Path(name)
    result = run_on_gpu(root, nvcc="#!/bin/sh\necho 'Cuda compilation tools, release 11.5, V11.5.1'\n")
    assert result.returncode != 0
    assert "11.8" in result.stderr, result.stderr
    assert not (root / "build").exists()

# If the tests fail, no summary is written.
with tempfile.TemporaryDirectory() as name:
    root = pathlib.Path(name)
    result = run_on_gpu(root, ctest="#!/bin/sh\necho '80% tests passed'\nexit 8\n")
    assert result.returncode != 0
    assert not (root / "results/h100-pcie/summary.json").exists()

print("GPU run OK")
