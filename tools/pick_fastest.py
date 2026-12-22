#!/usr/bin/env python3
"""Print the fastest setting from a folder of benchmark results.

Usage: pick_fastest.py FOLDER compute_ms|end_to_end_ms
Files are named <setting>@<case>.json. Each case counts equally: a setting's score is
its median time over the best one for that case, averaged. The table goes to stderr.
"""
import json
import pathlib
import sys

folder, metric = pathlib.Path(sys.argv[1]), sys.argv[2]
times = {}
for path in sorted(folder.glob("*@*.json")):
    setting, case = path.stem.split("@")
    times.setdefault(setting, {})[case] = json.loads(path.read_text())[metric]["median"]
if not times:
    sys.exit(f"no results in {folder}")

cases = sorted({case for row in times.values() for case in row})
for setting, row in times.items():
    if len(row) != len(cases):
        sys.exit(f"setting {setting} is missing a case")
best = {case: min(row[case] for row in times.values()) for case in cases}
scores = {setting: sum(row[case] / best[case] for case in cases) / len(cases)
          for setting, row in times.items()}

print("setting", *(f"{case} ms" for case in cases), "score", sep="\t", file=sys.stderr)
for setting in sorted(times, key=scores.get):
    print(setting, *(f"{times[setting][case]:.3f}" for case in cases), f"{scores[setting]:.3f}",
          sep="\t", file=sys.stderr)
print(min(scores, key=scores.get))
