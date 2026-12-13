# ruff: noqa
"""#581 within campaign: within's own solve (OL config, 4 threads) per arm, interleaved, rotated; one JSON line per run."""

import json, os, subprocess, sys, time

R, W = sys.argv[1], sys.argv[2]
out, log, prog = f"{R}/within.jsonl", f"{R}/runs-within.log", f"{R}/progress-within.log"
py = f"{W}/.venv/bin/python"
bench = "/Users/kristof/Projects/numfaber/scripts/bench.py"
cases = [(s, int(n)) for s, n in (c.split(":") for c in sys.argv[3].split(","))]
arms = sys.argv[4].split(",")
jobs = []
for run in range(max(n for _, n in cases)):
    for size, runs in cases:
        if run < runs:
            rot = arms[run % len(arms) :] + arms[: run % len(arms)]
            jobs += [(run, size, arm) for arm in rot]
t0 = time.time()
for i, (run, size, arm) in enumerate(jobs):
    panel = f"{R}/panels/akm_sorting1e4_near_shared_year_{size}.npz"
    env = dict(os.environ, PROBE_SUBST=arm.split("+")[0], PROBE_THREADS="4")
    if arm.endswith("+all"):
        env["PROBE_LOCAL_ALL"] = "1"
    load = os.getloadavg()[0]
    res = subprocess.run(
        [
            sys.executable,
            bench,
            "--log",
            log,
            "--",
            py,
            "-I",
            f"{R}/bin/run_one.py",
            panel,
            "OL",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    d = json.loads(res.stdout.strip().splitlines()[-1])
    d.update(load=load, run=run, size=size, arm=arm)
    with open(out, "a") as f:
        f.write(json.dumps(d) + "\n")
    el = time.time() - t0
    with open(prog, "a") as f:
        f.write(
            f"{i + 1}/{len(jobs)} run {run} {size} {arm} solve {d['solve']:.2f}s it {d['iterations']} load {load:.1f} elapsed {el:.0f}s left ~{el / (i + 1) * (len(jobs) - i - 1):.0f}s\n"
        )
