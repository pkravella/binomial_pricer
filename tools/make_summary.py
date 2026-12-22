#!/usr/bin/env python3
"""Turn the output of tools/final_run.sh into one JSON summary.

Usage: make_summary.py FOLDER > results/summary.json
Timing lists are [median, min, max]. IV checks are [unsolved, worst repricing error,
average trees, most trees]. Race entries are [smallest, largest] over the runs.
"""
import json
import pathlib
import re
import sys

folder = pathlib.Path(sys.argv[1])


def number(text):
    value = float(text.replace(",", ""))
    return int(value) if value.is_integer() else value


def read_benchmarks():
    environment, benchmarks = None, {}
    for path in sorted((folder / "bench").glob("*.json")):
        r = json.loads(path.read_text())
        machine = {key: r[key] for key in ("gpu", "driver", "cuda", "cpu")}
        if environment not in (None, machine):
            sys.exit(f"{path.name} ran on a different machine")
        environment = machine
        benchmarks[path.stem] = {"n": r["n"]} | {
            key: [r[key][part] for part in ("median", "min", "max")]
            for key in ("compute_ms", "end_to_end_ms")}
    return environment, benchmarks


def read_tests():
    text = (folder / "tests.txt").read_text()
    passed = re.search(r"100% tests passed.*", text)
    if not passed:
        sys.exit("the tests did not all pass")
    errors = {}
    for version, steps, error in re.findall(
            r"(\w+) vs reference, (\d+) steps: max error \$([\d.]+)", text):
        errors.setdefault(version, {})[steps] = float(error)
    checks = {}
    for name, count, *values in re.findall(
            r"((?:V4|Bisect\w+)[^,\n]*, \d+ steps, (\d+) queries): (\d+) unsolved, "
            r"max repricing error \$([\d.]+), tree evals: mean ([\d.]+), max (\d+)", text):
        if int(count) >= 300:  # smaller ones only check batch sizes
            checks[name] = [number(v) for v in values]
    return passed[0], errors, checks


def read_race():
    runs = {}
    for line in (folder / "race.txt").read_text().splitlines()[1:]:
        threads, _, *values = line.split()
        runs.setdefault(threads, []).append([number(v) for v in values])
    spread = lambda values: [min(values), max(values)]
    return {threads: {"max_error": spread([r[0] for r in rows]),
                      "off_by_1c": spread([r[1] for r in rows]),
                      "changed": spread([r[2] for r in rows[1:]])}
            for threads, rows in runs.items()}


METRICS = {
    "instructions": "smsp__inst_executed.sum inst",
    "cycles": "\n Elapsed Cycles cycle",  # the newline skips the total over all units
    "compute_pct": "Compute (SM) Throughput %",
    "dram_pct": "DRAM Throughput %",
    "l1_hit_pct": "L1/TEX Hit Rate %",
    "active_threads": "smsp__thread_inst_executed_per_inst_executed.ratio",
    "registers": "Registers Per Thread register/thread",
    "occupancy_pct": "Achieved Occupancy %",
}


def read_profiles():
    profiles = {}
    for path in sorted((folder / "profiles").glob("*/ncu.txt")):
        text = path.read_text()
        found = {key: re.search(re.escape(label) + r" ([\d.,]+)", text)
                 for key, label in METRICS.items()}
        profiles[path.parent.name] = {k: number(m[1]) for k, m in found.items() if m}
    return profiles


def read_overlap():
    path, result = folder / "overlap.txt", {}
    if not path.exists():  # profiling was skipped
        return result
    for block in path.read_text().split("== ")[1:]:
        name = block.splitlines()[0].replace("1,000,000 items, ", "")
        kernels = re.search(r"kernels: ([\d.]+) ms \(([\d.]+)%", block)
        copies = re.search(r"copies: ([\d.]+) ms", block)
        both = re.search(r"copies during a kernel: [\d.]+ ms \(([\d.]+)%", block)
        result[name] = {"kernels_ms": number(kernels[1]), "kernels_pct": number(kernels[2]),
                        "copies_ms": number(copies[1]), "copies_overlapped_pct": number(both[1])}
    return result


environment, benchmarks = read_benchmarks()
tests, errors, checks = read_tests()
summary = {
    "commit": (folder / "commit.txt").read_text().strip(),
    "environment": environment,
    "tests": tests,
    "benchmarks": benchmarks,
    "max_price_error": errors,
    "iv_checks": checks,
    "race": read_race(),
    "profiles": read_profiles(),
    "overlap": read_overlap(),
}

settings = folder / "settings.json"
if settings.exists():
    summary["settings"] = json.loads(settings.read_text())


# One entry per line keeps the file readable and easy to compare.
def section(value):
    if not isinstance(value, dict):
        return json.dumps(value)
    rows = [f"    {json.dumps(k)}: {json.dumps(v)}" for k, v in value.items()]
    return "{\n" + ",\n".join(rows) + "\n  }"


print("{\n" + ",\n".join(f"  {json.dumps(k)}: {section(v)}" for k, v in summary.items()) + "\n}")
