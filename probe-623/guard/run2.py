#!/usr/bin/env python3
# ruff: noqa
"""#623 timed guard: interleaved, rotated arms per case, each run through numfaber's bench.py; one record per run."""

import json, os, re, subprocess, sys, time
from pathlib import Path

BENCH = Path.home() / "Projects/numfaber/scripts/bench.py"
HERE = Path(__file__).parent / "r2"
ARMS = [
    ("main", "/tmp/arms/main", [], {}),
    (
        "rule3-2nd",
        "/tmp/arms/shifted2",
        ["3e-5"],
        {"PROBE_SIZE_RULE": "3", "PROBE_SECOND": "1"},
    ),
]
OLD = [
    ("s3e-5", "/tmp/arms/shifted", ["3e-5"], {}),
    ("s3e-6", "/tmp/arms/shifted", ["3e-6"], {}),
    ("s3e-7", "/tmp/arms/shifted", ["3e-7"], {}),
    ("rule3", "/tmp/arms/shifted", ["3e-5"], {"PROBE_SIZE_RULE": "3"}),
]
CASES = [
    (g, k, gr) for g in ("grid", "ring") for k in (500, 1000) for gr in ("1e-3", "0")
]
REPS, LOAD_MAX = (
    int(sys.argv[1]) if len(sys.argv) > 1 else 5,
    float(os.environ.get("LOAD_MAX", "8")),
)
log, began, done = HERE / "runs.log", time.time(), 0
total = REPS * len(CASES) * len(ARMS)
for r in range(REPS):
    for g, k, gr in CASES:
        order = ARMS[r % len(ARMS) :] + ARMS[: r % len(ARMS)]
        for arm, binary, extra, env in order:
            while os.getloadavg()[0] >= LOAD_MAX:
                time.sleep(15)
            load = os.getloadavg()[0]
            cmd = [
                sys.executable,
                str(BENCH),
                "--log",
                str(log),
                "--",
                binary,
                str(k),
                gr,
                "2048",
                "4",
                *extra,
            ]
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env={**os.environ, "PROBE_GRAPH": g, **env},
            )
            if res.returncode:
                sys.exit(res.stderr[-2000:])
            d = json.loads(res.stdout.strip().splitlines()[-1])
            last = log.read_text().strip().splitlines()[-1]
            ins = (
                int(re.search(r"instructions=(\d+)", last).group(1))
                if "instructions=" in last
                else None
            )
            peak = (
                int(re.search(r"peak=(\d+)", last).group(1))
                if "peak=" in last
                else None
            )
            rec = {
                "case": f"{g}{k}-g{gr}",
                "threads": 4,
                "arm": arm,
                "round": r,
                "load": load,
                "checksum": d["checksum"],
                "phases": {
                    "reduce": {"wall_s": d["reduce_s"]},
                    "factor": {"wall_s": d["factor_s"]},
                    "pcg": {"wall_s": d["pcg_s"]},
                    "process": {"wall_s": 0.0, "instructions": ins, "peak_bytes": peak},
                },
                **{
                    key: d[key]
                    for key in (
                        "iterations",
                        "pcg",
                        "clamp",
                        "floats",
                        "unproven",
                        "vector",
                    )
                },
            }
            with open(HERE / f"{arm}.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            done += 1
            left = (time.time() - began) / done * (total - done)
            print(
                f"[{done}/{total}] {arm} {rec['case']} r{r + 1}/{REPS} load {load:.1f} reduce {d['reduce_s']:.3f}s it {d['iterations']} pcg {d['pcg']} ~{left / 60:.0f} min left",
                flush=True,
            )
