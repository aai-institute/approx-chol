#!/usr/bin/env python3
# ruff: noqa
"""summary.py RESULTS.jsonl...: per case, threads and build, the median and spread (min–max) of reduce and factor time, peaks in bytes per vertex, rounds, PCG iterations, outcome, checksums; a Markdown table on stdout."""

import json, statistics, sys
from collections import defaultdict
from pathlib import Path

rows = [json.loads(l) for p in sys.argv[1:] for l in open(p) if l.strip()]
groups = defaultdict(list)
for r in rows:
    groups[(r["case"], r["threads"], r["build"])].append(r)
name = lambda c: Path(c.split(":", 1)[1]).parent.name if c.startswith("dump:") else c
print(
    "| case | threads | build | runs | reduce s (median, min–max) | factor s | reduce / factor | rounds | pcg | clamps c/r/u | violation | reduce peak B/vertex | factor peak B/vertex | checksums |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for (case, t, b), rs in sorted(
    groups.items(), key=lambda kv: (name(kv[0][0]), kv[0][1], kv[0][2])
):
    med = lambda k: statistics.median(x[k] for x in rs)
    span = lambda k: f"{min(x[k] for x in rs):.3f}–{max(x[k] for x in rs):.3f}"
    n = rs[0]["n"]
    sums = sorted({x["checksum"] for x in rs})
    rounds = sorted({x["rounds"] for x in rs})
    pcg = sorted({x["pcg"] for x in rs})
    print(
        f"| {name(case)} | {t} | {b} | {len(rs)} | {med('reduce_s'):.3f} ({span('reduce_s')}) | {med('factor_s'):.3f} ({span('factor_s')}) "
        f"| {med('reduce_s') / med('factor_s'):.2f} | {','.join(map(str, rounds))} | {','.join(map(str, pcg))} | {rs[0]['certified']}/{rs[0]['refuted']}/{rs[0]['unsettled']} "
        f"| {rs[0]['violation']:.1e} | {med('reduce_peak') / n:.0f} | {med('factor_peak') / n:.0f} | {' '.join(s[:8] for s in sums)} |"
    )
