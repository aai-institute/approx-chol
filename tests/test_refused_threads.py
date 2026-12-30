"""Where the OS refuses the pool's threads, as at a container's thread limit, a call runs on one thread and warns (#716)."""

import os
import subprocess
import sys

import pytest

SCRIPT = """
import pickle, warnings
import numpy as np
import approx_chol
from tests._laplacians import grid_laplacian

def warned(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [(w.category, w.filename, "one thread" in str(w.message)) for w in caught]

once = [(RuntimeWarning, "<string>", True)]
# The second is past the 32768 entries above which a build has a thread of its own.
for side in 20, 100:
    matrix = grid_laplacian(side, side)
    b = np.arange(float(side * side))
    factor, silent = warned(lambda: approx_chol.factorize(matrix, threads=1))
    want, silent_too = warned(lambda: factor.apply(b))
    assert silent == silent_too == [], (silent, silent_too)
    for threads in None, 2:
        factor, seen = warned(lambda: approx_chol.factorize(matrix, threads=threads))
        assert seen == once, seen
        assert factor.threads == threads
        for at_budget in factor, pickle.loads(pickle.dumps(factor)):
            x, seen = warned(lambda: at_budget.apply(b))
            assert seen == once, seen
            assert x.tobytes() == want.tobytes()
"""


@pytest.mark.skipif(sys.maxsize < 1 << 50, reason="the stack size must fit a pointer")
def test_a_call_without_a_pool_warns_and_gives_one_threads_bits():
    # Stacks of 1 PiB, more than any address space holds: no thread starts.
    run = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        env={**os.environ, "RUST_MIN_STACK": str(1 << 50)},
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
