#!/usr/bin/env python3
"""Report how much copying happened while a kernel was running.

Usage: overlap.py trace.sqlite    (from: nsys export --type sqlite trace.nsys-rep)
Covers only the benchmark's "measured" phase.
"""
import sqlite3
import sys


def merge(intervals):
    """Join intervals that touch, so time covered twice counts once."""
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def length(intervals):
    return sum(end - start for start, end in intervals)


def overlap(a, b):
    total = i = j = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


db = sqlite3.connect(sys.argv[1])
phase = db.execute("SELECT start, end FROM NVTX_EVENTS WHERE text = 'measured'").fetchone()
if phase is None:
    sys.exit("no 'measured' range in this trace")


def active(table):
    return merge(db.execute(f"SELECT start, end FROM {table} WHERE start >= ? AND end <= ?",
                            phase))


kernels = active("CUPTI_ACTIVITY_KIND_KERNEL")
copies = active("CUPTI_ACTIVITY_KIND_MEMCPY")
if not kernels or not copies:
    sys.exit("no kernels or no copies in the measured phase")
both = overlap(kernels, copies)
wall = phase[1] - phase[0]
print(f"measured phase: {wall / 1e6:.3f} ms")
print(f"kernels: {length(kernels) / 1e6:.3f} ms ({100 * length(kernels) / wall:.1f}% of it)")
print(f"copies: {length(copies) / 1e6:.3f} ms")
print(f"copies during a kernel: {both / 1e6:.3f} ms ({100 * both / length(copies):.1f}%)")
