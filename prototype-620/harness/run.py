# ruff: noqa: E401, E402, E702
"""One case, one Python arm, one process: python -I run.py CASE ARM OUT.jsonl  (ARM: base | noop | none)."""

import sys, time

H = "/tmp/p620"
sys.path.insert(0, "/Users/kristof/Projects/numfaber/scripts")
sys.path.insert(0, H + "/harness")
case, arm, out = sys.argv[1:4]
sys.path.insert(
    0,
    H
    + (
        "/arm-base"
        if arm.startswith("base")
        else "/arm-land"
        if arm.startswith("land")
        else "/arm-pr1"
        if arm.startswith("pr1")
        else "/arm-head"
    ),
)
import numpy as np
import approx_chol
from measure import Run
from cases import CASES

THREADS = 4
make, calls = CASES[case]
run = Run(case=case, threads=THREADS, arm=arm)
with run.phase("setup"):
    A = make()
    b = np.random.default_rng(1).standard_normal(A.shape[0])
heard = []
kw = (
    {}
    if arm == "base"
    else {
        "progress": None
        if arm == "none"
        else (lambda d, t: heard.append((d, t, time.perf_counter())))
    }
)
with run.phase("factorize"):
    for _ in range(calls):
        f = approx_chol.factorize(A, threads=THREADS, **kw)
with run.phase("apply"):
    x = f.apply(b)
if heard:
    d = [h[0] for h in heard]
    assert all(a <= c for a, c in zip(d, d[1:])), "done went backwards"
    assert len({h[1] for h in heard}) == 1, "total moved"
    assert heard[-1][:2] == (2 * A.shape[0], 2 * A.shape[0]), (
        "did not end at total",
        heard[-1],
    )
with open(out, "a") as fh:
    run.emit([x], fh)
gaps = [round(1e3 * (q[2] - p[2])) for p, q in zip(heard, heard[1:])]
print(
    case,
    arm,
    "calls",
    len(heard) // calls,
    "max_gap_ms",
    max(gaps, default=None) if calls == 1 else "-",
    file=sys.stderr,
)
