"""Checks tools/make_summary.py on a small made-up final run."""
import json
import pathlib
import subprocess
import sys
import tempfile

tool = pathlib.Path(__file__).resolve().parent.parent / "tools" / "make_summary.py"

BENCH = {"gpu": "Tesla T4", "driver": "1", "cuda": "13.0", "cpu": "Xeon", "cpu_threads": 2,
         "mode": "price", "version": "v0", "steps": 100, "n": 1000, "runs": 10, "context": None,
         "compute_ms": {"median": 2.5, "min": 2.0, "max": 3.0},
         "end_to_end_ms": {"median": 3.5, "min": 3.0, "max": 4.0}}
TESTS = """3: V0 vs reference, 100 steps: max error $0.004100
3: V0 vs reference, 1000 steps: max error $0.047900
3: V4, 100 steps, 100000 queries: 0 unsolved, max repricing error $0.002200, tree evals: mean 6.59, max 10
3: V4, 100 steps, 1 queries: 0 unsolved, max repricing error $0.000100, tree evals: mean 5.00, max 5
3: V4 wide, 100 steps, 371 queries: 0 unsolved, max repricing error $0.004700, tree evals: mean 6.53, max 18
100% tests passed, 0 tests failed out of 5
"""
RACE = """ threads  run  max error $   off > 1c  changed since run 1
      32    1     0.004300          0                  0
      32    2     0.004100          0                  0
     128    1     0.090000          5                  0
     128    2     0.350000         15               2947
     128    3     0.100000          9               3171
"""
NCU = """ void price_v0_kernel<100>(const Option *, float *) (100000, 1, 1)x(128, 1, 1), Device 0
 smsp__inst_executed.sum inst 4,460,500,000
 smsp__thread_inst_executed_per_inst_executed.ratio 31.50
 Elapsed Cycles cycle 35,677,301
 DRAM Throughput % 0.03
 Total SM Elapsed Cycles cycle 1,427,092,040
 Compute (SM) Throughput % 78.22
 L1/TEX Hit Rate % 90.10
 Registers Per Thread register/thread 39
 Achieved Occupancy % 99.71
"""
OVERLAP = """== price v3, 1,000,000 items, chunks of 25000, 2 stream(s)
measured phase: 116.295 ms
kernels: 114.503 ms (98.5% of it)
copies: 25.415 ms
copies during a kernel: 24.682 ms (97.1%)
"""


def summarize(tests=TESTS, profiled=True, settings=None):
    with tempfile.TemporaryDirectory() as name:
        folder = pathlib.Path(name)
        for sub in ("bench", "profiles/v0"):
            (folder / sub).mkdir(parents=True)
        (folder / "bench/price-v0-100.json").write_text(json.dumps(BENCH))
        (folder / "tests.txt").write_text(tests)
        (folder / "race.txt").write_text(RACE)
        if profiled:
            (folder / "profiles/v0/ncu.txt").write_text(NCU)
            (folder / "overlap.txt").write_text(OVERLAP)
        if settings:
            (folder / "settings.json").write_text(json.dumps(settings))
        (folder / "commit.txt").write_text("abc1234\n")
        return subprocess.run([sys.executable, str(tool), name], capture_output=True, text=True)


result = summarize()
assert result.returncode == 0, result.stderr
got = json.loads(result.stdout)
assert got["commit"] == "abc1234"
assert got["environment"] == {"gpu": "Tesla T4", "driver": "1", "cuda": "13.0", "cpu": "Xeon"}
assert got["tests"] == "100% tests passed, 0 tests failed out of 5"
assert got["benchmarks"] == {"price-v0-100": {
    "n": 1000, "compute_ms": [2.5, 2.0, 3.0], "end_to_end_ms": [3.5, 3.0, 4.0]}}
assert got["max_price_error"] == {"V0": {"100": 0.0041, "1000": 0.0479}}
assert got["iv_checks"] == {
    "V4, 100 steps, 100000 queries": [0, 0.0022, 6.59, 10],
    "V4 wide, 100 steps, 371 queries": [0, 0.0047, 6.53, 18]}
# Smallest and largest across runs. Run 1 can't have changed since itself, so it's left out.
assert got["race"] == {
    "32": {"max_error": [0.0041, 0.0043], "off_by_1c": [0, 0], "changed": [0, 0]},
    "128": {"max_error": [0.09, 0.35], "off_by_1c": [5, 15], "changed": [2947, 3171]}}
assert got["profiles"] == {"v0": {
    "instructions": 4460500000, "cycles": 35677301, "compute_pct": 78.22, "dram_pct": 0.03, "l1_hit_pct": 90.1,
    "active_threads": 31.5, "registers": 39, "occupancy_pct": 99.71}}
assert got["overlap"] == {"price v3, chunks of 25000, 2 stream(s)": {
    "kernels_ms": 114.503, "kernels_pct": 98.5, "copies_ms": 25.415, "copies_overlapped_pct": 97.1}}

assert "settings" not in got

# Rented GPUs often block profiling. The rest of the summary should still work.
result = summarize(profiled=False, settings={"n": 1000000, "v3_levels": 40})
assert result.returncode == 0, result.stderr
got = json.loads(result.stdout)
assert got["profiles"] == {} and got["overlap"] == {}
assert got["settings"] == {"n": 1000000, "v3_levels": 40}

# Numbers from a failed test run must not reach the write-up.
result = summarize(TESTS.replace("100% tests passed, 0 tests failed", "80% tests passed, 1 tests failed"))
assert result.returncode != 0

print("summary output OK")
