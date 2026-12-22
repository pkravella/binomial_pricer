"""Runs the bench program and checks its JSON output and error handling."""
import json
import pathlib
import subprocess
import sys
import tempfile

bench = sys.argv[1]


def run(*args):
    return subprocess.run([bench, *args], capture_output=True, text=True)


def check_report(mode, version, *extra, context=None):
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "out.json"
        result = run("--mode", mode, "--version", version, "--steps", "100", "--n", "1000",
                     "--runs", "3", "--json", str(path), *extra)
        assert result.returncode == 0, result.stdout + result.stderr
        report = json.loads(path.read_text())
    for field in ("gpu", "driver", "cuda", "cpu"):
        assert isinstance(report[field], str) and report[field], field
    assert report["cpu_threads"] >= 1
    expected = {"mode": mode, "version": version, "steps": 100, "n": 1000, "runs": 3,
                "context": context}
    for field, value in expected.items():
        assert report[field] == value, field
    for field in ("compute_ms", "end_to_end_ms"):
        timing = report[field]
        assert 0 < timing["min"] <= timing["median"] <= timing["max"], field
    # Overlapping streams can add up to more kernel time than wall time.
    if not context or context["streams"] == 1:
        assert report["end_to_end_ms"]["median"] >= report["compute_ms"]["median"]


check_report("price", "v0")
check_report("iv", "bisectv0")
check_report("iv", "v4")
check_report("cpu", "fast", "--threads", "1")
check_report("price", "v3", "--context", "--chunk", "300", "--streams", "2",
             context={"chunk": 300, "streams": 2})
check_report("iv", "v4", "--chunk", "300", "--streams", "1", "--context",
             context={"chunk": 300, "streams": 1})

for bad in (["--bogus", "1"], ["--mode", "price", "--version", "nope"], ["--n", "abc"],
            ["--runs", "0"], ["--steps"], ["--mode", "price", "--version", "v0", "--steps", "7"],
            ["--context", "--chunk", "0"], ["--context", "--streams", "0"],
            ["--chunk", "300"], ["--streams", "2"],
            ["--mode", "cpu", "--version", "fast", "--context"]):
    result = run(*bad)
    assert result.returncode == 2, (bad, result.returncode)
    assert "usage" in result.stderr.lower(), bad

print("bench output OK")
