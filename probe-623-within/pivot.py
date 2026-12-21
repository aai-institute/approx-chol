#!/usr/bin/env python3
# ruff: noqa
"""pivot.py blocks|within RESULTS.jsonl: one Markdown table, a row per block or panel and metric, a column per arm
(median, min–max for times; the set of values for counts), settle the base; the ratio to settle in brackets."""

import json, statistics, sys
from collections import defaultdict
from pathlib import Path

ARMS = ["settle", "s3e-5", "s3e-6", "s3e-7", "rule3", "rule3-2nd"]
side, path = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(path) if l.strip()]
groups = defaultdict(list)
if side == "blocks":
    key = lambda r: Path(r["case"].split(":", 1)[1]).parent.name
    metrics = [
        ("rounds", "rounds", "set"),
        ("reduce s", "reduce_s", "time"),
        ("factor s", "factor_s", "time"),
        ("reduce / factor", None, "ratio"),
        ("peak MB (max of phases)", "peak", "mb"),
        ("PCG", "pcg", "set"),
        ("clamp (max) c/r/u", "clamp", "clamp"),
    ]
    for r in rows:
        r["peak"] = max(r["reduce_peak"], r["factor_peak"])
else:
    key = lambda r: r["panel"]
    metrics = [
        ("iterations", "it", "set"),
        ("solve s", "solve", "time"),
        ("certified", "cert", "set"),
        ("end peak MB", "rss_end_mb", "plain"),
    ]
    for r in rows:
        r["it"] = r["iterations"][0]
        r["cert"] = all(r.get("certified") or [False])
for r in rows:
    groups[(key(r), r["build"])].append(r)
cases = sorted({k for k, _ in groups})
print("| " + ("block" if side == "blocks" else "panel") + " | metric | " + " | ".join(ARMS) + " |")
print("|---|---|" + "---|" * len(ARMS))
for c in cases:
    for label, k, kind in metrics:
        cells = []
        base = groups.get((c, "settle"))
        for a in ARMS:
            rs = groups.get((c, a))
            if not rs:
                cells.append("–")
                continue
            if kind == "set":
                cells.append(",".join(map(str, sorted({x[k] for x in rs}))))
            elif kind == "time":
                v = [x[k] for x in rs]
                m = statistics.median(v)
                rel = f" [{m / statistics.median(x[k] for x in base):.2f}×]" if base and a != "settle" else ""
                cells.append(f"{m:.3f} ({min(v):.3f}–{max(v):.3f}){rel}")
            elif kind == "ratio":
                cells.append(f"{statistics.median(x['reduce_s'] for x in rs) / statistics.median(x['factor_s'] for x in rs):.2f}")
            elif kind == "mb":
                cells.append(f"{statistics.median(x[k] for x in rs) / 2**20:.0f}")
            elif kind == "plain":
                cells.append(f"{statistics.median(x[k] for x in rs):.0f}")
            elif kind == "clamp":
                x = rs[0]
                cells.append(f"{x['violation']:.1e} {x['certified']}/{x['refuted']}/{x['unsettled']}")
        print(f"| {c} | {label} | " + " | ".join(cells) + " |")
