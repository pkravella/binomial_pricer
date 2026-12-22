"""Checks tools/overlap.py on a small made-up trace."""
import pathlib
import sqlite3
import subprocess
import sys
import tempfile

tool = pathlib.Path(__file__).resolve().parent.parent / "tools" / "overlap.py"
MS = 1_000_000


def report(kernels, copies):
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "trace.sqlite"
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE NVTX_EVENTS (start INT, end INT, text TEXT)")
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT)")
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, copyKind INT)")
        db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, 'measured')", (100 * MS, 200 * MS))
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?)",
                       [(a * MS, b * MS) for a, b in kernels])
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?)",
                       [(a * MS, b * MS, kind) for a, b, kind in copies])
        db.commit()
        db.close()
        result = subprocess.run([sys.executable, str(tool), str(path)], capture_output=True,
                                text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


# Kernel 110-120 and 130-140. The copy in at 115-125 overlaps for 5 ms, the copy out
# at 138-141 for 2 ms. The copy at 50-60 and kernel at 55-65 are in the warm-up.
text = report([(55, 65), (110, 120), (130, 140)], [(50, 60, 1), (115, 125, 1), (138, 141, 2)])
assert "kernels: 20.000 ms" in text, text
assert "copies: 13.000 ms" in text, text
assert "copies during a kernel: 7.000 ms (53.8%)" in text, text

# Two copies at once over the same kernel count once.
text = report([(110, 120)], [(112, 116, 1), (114, 118, 2)])
assert "copies: 6.000 ms" in text, text
assert "copies during a kernel: 6.000 ms (100.0%)" in text, text

text = report([(110, 120)], [(120, 125, 1)])
assert "copies during a kernel: 0.000 ms (0.0%)" in text, text

print("overlap output OK")
