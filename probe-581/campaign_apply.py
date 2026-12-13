# ruff: noqa
"""#581 apply campaign: interleaved, rotated arms; one JSON line per run with the load, progress to progress.log."""

import json, os, subprocess, sys, time

R = sys.argv[1]
out, log, prog = f"{R}/apply.jsonl", f"{R}/runs.log", f"{R}/progress.log"
binary = f"{R}/bin/subst_probe_65c04ac6"
bench = "/Users/kristof/Projects/numfaber/scripts/bench.py"
cases = [("1000k", 5), ("4000k", 3), ("16000k", 3)]
arms = ["serial", "dep", "level"]
jobs = []
for run in range(5):
    for size, runs in cases:
        if run >= runs:
            continue
        for threads in (1, 4):
            rot = arms[run % 3 :] + arms[: run % 3]
            for arm in rot:
                jobs.append((run, size, threads, arm))
t0 = time.time()
for i, (run, size, threads, arm) in enumerate(jobs):
    dump = f"{R}/dumps/akm_sorting1e4_near_shared_year_{size}/t0c1_t1c1_k1.bin"
    env = dict(os.environ, PROBE_SUBST=arm, PROBE_FORCE="1")
    load = os.getloadavg()[0]
    res = subprocess.run(
        [sys.executable, bench, "--log", log, "--", binary, dump, str(threads)],
        env=env,
        capture_output=True,
        text=True,
    )
    line = res.stdout.strip().splitlines()[-1]
    d = json.loads(line)
    d["load"] = load
    d["run"] = run
    d["size"] = size
    with open(out, "a") as f:
        f.write(json.dumps(d) + "\n")
    el = time.time() - t0
    with open(prog, "a") as f:
        f.write(
            f"{i + 1}/{len(jobs)} run {run} {size} t{threads} {arm} apply {d['apply_ms']:.2f} ms load {load:.1f} elapsed {el:.0f}s left ~{el / (i + 1) * (len(jobs) - i - 1):.0f}s\n"
        )
