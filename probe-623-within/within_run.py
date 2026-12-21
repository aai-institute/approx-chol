#!/usr/bin/env python3
# ruff: noqa
"""within_run.py OUT.jsonl REPS_SMALL REPS_LARGE "label=python[|ENV=V ...];..." PANEL.npz...

Within's solve (`run_one.py <panel> OL`, `PROBE_BASIS=extra PROBE_COARSE=climb PROBE_THREADS=4`) per build, interleaved and rotated as
run.py does, under numfaber's bench lock; panels of 4M rows and more get REPS_LARGE rounds.
"""

import json, os, subprocess, sys, time
from pathlib import Path

BENCH = (
    Path(os.environ.get("NUMFABER", Path.home() / "Projects/numfaber"))
    / "scripts/bench.py"
)
RUN_ONE = Path(os.environ["SCRATCH"]) / "within-614/probe-614/run_one.py"
# #623: PROBE_THREADS=4 (run_one.py defaults to 8), the shared machine's cap.
BASE_ENV = {"PROBE_BASIS": "extra", "PROBE_COARSE": "climb", "PROBE_THREADS": "4"}

out, small, large, builds, *panels = sys.argv[1:]
builds = [b.split("=", 1) for b in builds.split(";")]
builds = [(label, *(spec.split("|", 1) + [""])[:2]) for label, spec in builds]


def is_large(p):
    return any(s in p for s in ("4000k", "10000k", "20000k"))


reps = {p: int(large) if is_large(p) else int(small) for p in panels}
log = Path(out).with_name("runs.log")
jobs = [(r, p) for r in range(max(reps.values())) for p in panels if r < reps[p]]
total, done, began = len(jobs) * len(builds), 0, time.time()
for r, panel in jobs:
    order = builds[r % len(builds) :] + builds[: r % len(builds)]
    for label, python, env in order:
        # Each run waits for the 1-minute load to fall under LOAD_MAX (6): builds take no bench lock.
        while os.getloadavg()[0] >= float(os.environ.get("LOAD_MAX", "6")):
            time.sleep(15)
        extra = {**BASE_ENV, **dict(kv.split("=", 1) for kv in env.split())}
        res = subprocess.run(
            [
                sys.executable,
                str(BENCH),
                "--log",
                str(log),
                "--",
                python,
                "-u",
                str(RUN_ONE),
                panel,
                "OL",
            ],
            capture_output=True,
            text=True,
            env={**os.environ, **extra},
        )
        lines = [l for l in res.stdout.splitlines() if l.startswith("{")]
        if res.returncode != 0 or not lines:
            sys.stderr.write(res.stderr[-2000:])
            raise SystemExit(f"{label} {panel} failed")
        row = json.loads(lines[-1])
        row.pop("probe", None)
        row.update(build=label, round=r, env=env)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        done += 1
        left = (time.time() - began) / done * (total - done)
        print(
            f"[{done}/{total}] {label} {Path(panel).stem} r{r + 1}/{reps[panel]} solve={row['solve']:.3f}s "
            f"it={row['iterations']} certified={row.get('certified')} ~{left / 60:.1f} min left",
            file=sys.stderr,
            flush=True,
        )
