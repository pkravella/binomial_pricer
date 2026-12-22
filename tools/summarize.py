#!/usr/bin/env python3
"""Print every benchmark result under results/ as one table."""
import json
import pathlib

root = pathlib.Path(__file__).resolve().parent.parent / "results"
print(f"{'file':34}{'compute ms: median':>19}{'min':>10}{'max':>10}"
      f"{'total ms: median':>18}{'min':>10}{'max':>10}{'per sec':>12}")
for path in sorted(root.glob("*/*.json")):
    r = json.loads(path.read_text())
    c, t = r["compute_ms"], r["end_to_end_ms"]
    rate = r["n"] / c["median"] * 1000
    print(f"{path.relative_to(root)!s:34}{c['median']:19.4f}{c['min']:10.4f}{c['max']:10.4f}"
          f"{t['median']:18.4f}{t['min']:10.4f}{t['max']:10.4f}{rate:12,.0f}")
