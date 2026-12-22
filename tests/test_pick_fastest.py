"""Checks tools/pick_fastest.py on made-up timings."""
import json
import pathlib
import subprocess
import sys
import tempfile

tool = pathlib.Path(__file__).resolve().parent.parent / "tools" / "pick_fastest.py"


def pick(timings, metric="compute_ms"):
    with tempfile.TemporaryDirectory() as name:
        for file, ms in timings.items():
            other = {"median": 1}
            report = {"compute_ms": other, "end_to_end_ms": other, metric: {"median": ms}}
            (pathlib.Path(name) / f"{file}.json").write_text(json.dumps(report))
        return subprocess.run([sys.executable, str(tool), name, metric], capture_output=True,
                              text=True)


# 32 loses by a little on the short case and wins by a lot on the long one. Each case
# counts equally, however long it takes.
result = pick({"16@short": 1.0, "32@short": 1.1, "16@long": 200, "32@long": 100})
assert result.returncode == 0, result.stderr
assert result.stdout == "32\n"
assert "16" in result.stderr and "200" in result.stderr  # the table shows everything
result = pick({"16@short": 1.0, "32@short": 2.0, "16@long": 110, "32@long": 100})
assert result.stdout == "16\n"

result = pick({"100-2@a": 5, "100-3@a": 4}, metric="end_to_end_ms")
assert result.stdout == "100-3\n"

# A setting missing a case can't be compared fairly.
assert pick({"16@short": 1, "32@short": 2, "16@long": 1}).returncode != 0
assert pick({}).returncode != 0

print("pick_fastest OK")
