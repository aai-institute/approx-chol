#!/usr/bin/env python3
# ruff: noqa
"""#561's interleaved runs (#623: threads default to 4, the shared machine's cap): run.py OUT.jsonl REPS_SMALL REPS_LARGE "label=binary[|ENV=V ...];..." CASE... [-- THREADS...]

Each round runs every case once per build, builds rotated within the round, each run under numfaber's
bench lock (scripts/bench.py, log beside OUT as runs.log). Large cases (400k ring, 4M block) get
REPS_LARGE rounds. One JSON line per run, with build, round and env; progress on stderr.
"""

import json, os, subprocess, sys, time
from pathlib import Path

BENCH = (
    Path(os.environ.get("NUMFABER", Path.home() / "Projects/numfaber"))
    / "scripts/bench.py"
)

out, small, large, builds, *rest = sys.argv[1:]
cases, threads = (
    (rest[: rest.index("--")], rest[rest.index("--") + 1 :])
    if "--" in rest
    else (rest, ["4"])
)
builds = [b.split("=", 1) for b in builds.split(";")]
builds = [(label, *(spec.split("|", 1) + [""])[:2]) for label, spec in builds]
is_large = lambda c: "400k" in c or "4000k" in c
reps = {c: int(large) if is_large(c) else int(small) for c in cases}
log = Path(out).with_name("runs.log")
jobs = [
    (r, c, t)
    for r in range(max(reps.values()))
    for c in cases
    for t in threads
    if r < reps[c]
]
total, done, began = len(jobs) * len(builds), 0, time.time()
for r, case, t in jobs:
    order = builds[r % len(builds) :] + builds[: r % len(builds)]
    for label, binary, env in order:
        # Each run waits for the 1-minute load to fall under LOAD_MAX (6): builds take no bench lock.
        while os.getloadavg()[0] >= float(os.environ.get("LOAD_MAX", "6")):
            time.sleep(15)
        extra = dict(kv.split("=", 1) for kv in env.split())
        res = subprocess.run(
            [sys.executable, str(BENCH), "--log", str(log), "--", binary, case, t],
            capture_output=True,
            text=True,
            env={**os.environ, **extra},
        )
        if res.returncode != 0:
            sys.stderr.write(res.stderr[-2000:])
            raise SystemExit(f"{label} {case} {t} failed")
        row = json.loads(res.stdout.strip().splitlines()[-1])
        row.update(build=label, round=r, env=env)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        done += 1
        left = (time.time() - began) / done * (total - done)
        print(
            f"[{done}/{total}] {label} {Path(case).parent.name or case} t={t} r{r + 1}/{reps[case]} "
            f"reduce={row['reduce_s']:.3f}s factor={row['factor_s']:.3f}s rounds={row['rounds']} "
            f"~{left / 60:.1f} min left",
            file=sys.stderr,
            flush=True,
        )
