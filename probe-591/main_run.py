"""#591: main after the land stack against main before it, on the headline cells."""

import json
import os
import subprocess

BENCH = "/Users/kristof/Projects/numfaber/scripts/bench.py"
OUT = "/tmp/p591camp/main"
CELLS = [
    ("difficult", 40_000_000, 8, "all"),
    ("difficult", 40_000_000, 8, "count"),
    ("difficult", 40_000_000, 2, "all"),
    ("difficult", 4_000_000, 8, "all"),
    ("slope", 4_000_000, 8, "all"),
]
os.makedirs(OUT, exist_ok=True)
for k in range(5):
    for case, size, copies, budget in CELLS:
        for arm, where in (("base", "/tmp/p591base"), ("cand", "/tmp/p591main")):
            env = dict(
                os.environ, COPIES=str(copies), SEED=str(k), ARM=arm, BUDGET=budget
            )
            cmd = [
                "python3",
                BENCH,
                "--log",
                f"{OUT}/runs.log",
                "--",
                f"{where}/form_probe",
                case,
                str(size),
                "4",
            ]
            run = subprocess.run(cmd, env=env, capture_output=True, text=True)
            rec = json.loads(
                next(x for x in run.stdout.splitlines() if x.startswith("{"))
            )
            rec["case"] = f"{case}/{size}/c{copies}/{budget}"
            with open(f"{OUT}/{arm}.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
