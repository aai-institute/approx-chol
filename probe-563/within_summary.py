#!/usr/bin/env python3
# ruff: noqa
"""within_summary.py RESULTS.jsonl...: per panel and build, median and spread of solve time, iterations, certification, end peak, result hashes."""

import json, statistics, sys
from collections import defaultdict

rows = [json.loads(x) for p in sys.argv[1:] for x in open(p) if x.strip()]
groups = defaultdict(list)
for r in rows:
    groups[(r["panel"], r["build"])].append(r)
print(
    "| panel | build | runs | solve s (median, min–max) | iterations | certified | end peak MB | x hashes |"
)
print("|---|---|---|---|---|---|---|---|")
for (panel, b), rs in sorted(groups.items()):
    solve = [x["solve"] for x in rs]
    its = sorted({x["iterations"][0] for x in rs})
    cert = all(all(x.get("certified") or [False]) for x in rs)
    peak = statistics.median(x["rss_end_mb"] for x in rs)
    print(
        f"| {panel} | {b} | {len(rs)} | {statistics.median(solve):.3f} ({min(solve):.3f}–{max(solve):.3f}) | "
        f"{','.join(map(str, its))} | {cert} | {peak:.0f} | {' '.join(sorted({x['x_sha'][:8] for x in rs}))} |"
    )
