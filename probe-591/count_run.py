"""#591 land: main against main with the landed inflight fix, under Count(4), interleaved."""

import json
import os
import subprocess

BENCH = "/Users/kristof/Projects/numfaber/scripts/bench.py"
OUT = "/tmp/p591camp/land-count"
PANELS = ["difficult", "uniform", "slope", "akm", "akm_wide", "hubs"]
CELLS = [(c, 4_000_000, 2) for c in PANELS] + [("difficult", 40_000_000, 8)]

os.makedirs(OUT, exist_ok=True)
for k in range(5):
    for case, size, copies in CELLS:
        for arm, where in (("base", "/tmp/p591base"), ("cand", "/tmp/p591cnt")):
            env = dict(
                os.environ, COPIES=str(copies), SEED=str(k), ARM=arm, BUDGET="count"
            )
            cmd = ["python3", BENCH, "--log", f"{OUT}/runs.log", "--"]
            cmd += [f"{where}/form_probe", case, str(size), "4"]
            run = subprocess.run(cmd, env=env, capture_output=True, text=True)
            record = json.loads(
                next(x for x in run.stdout.splitlines() if x.startswith("{"))
            )
            record["case"] = f"{case}/{size}/c{copies}"
            with open(f"{OUT}/{arm}.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
print("finished")
