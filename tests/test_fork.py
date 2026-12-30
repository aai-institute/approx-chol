"""A child forked after its parent built or applied, or had a matrix rejected, gives the parent's bits: it neither hangs nor crashes."""

import os
import signal
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="no os.fork")

# Run in a fresh interpreter, so the fork copies no pytest thread and the pool has two threads.
SCRIPT = """
import os, signal, sys, time
import numpy as np
import scipy.sparse as sp
import approx_chol
from tests._laplacians import grid_laplacian

def grids(count, side):
    return sp.csr_matrix(sp.block_diag([grid_laplacian(side, side)] * count))

def built(matrix, threads):
    factor = approx_chol.factorize(matrix, threads=threads)
    return factor.with_threads(1).apply(np.arange(factor.n)).tobytes()

threads = None if sys.argv[2] == "all" else int(sys.argv[2])
if sys.argv[1] == "apply":
    factor = approx_chol.factorize(grids(200, 20), threads=1)
    call = lambda: factor.with_threads(threads).apply(np.arange(factor.n)).tobytes()
    want = call()
elif sys.argv[1] == "rejected":
    # The pool starts before the build reads the matrix, so the parent leaves one it never used.
    matrix = grids(2, 20)
    bad = matrix.copy()
    bad.indices[0] = bad.shape[1]
    try:
        approx_chol.factorize(bad, threads=threads)
        sys.exit("the matrix was not rejected")
    except approx_chol.InputError:
        pass
    call = lambda: built(matrix, threads)
    want = built(matrix, 1)
else:
    # One grid of 150 x 150 is past the 32768 entries above which a build has a thread of its own.
    matrix = grids(*{"split": (2, 20), "detached": (1, 150)}[sys.argv[1]])
    call = lambda: built(matrix, threads)
    want = call()

pid = os.fork()
if pid == 0:
    code = 1
    try:
        code = 0 if call() == want else 2
    finally:
        os._exit(code)
deadline = time.monotonic() + 10
while time.monotonic() < deadline:
    done, status = os.waitpid(pid, os.WNOHANG)
    if done:
        sys.exit(f"the child's wait status is {status}" if status else 0)
    time.sleep(0.01)
os.kill(pid, signal.SIGKILL)
os.waitpid(pid, 0)
sys.exit("the child hung")
"""


@pytest.mark.parametrize("threads", ["1", "2", "all"])
@pytest.mark.parametrize("call", ["split", "detached", "apply", "rejected"])
def test_a_forked_child_gives_its_parents_bits(call, threads):
    # Its own session, so a timeout here takes the forked child down too.
    parent = subprocess.Popen(
        [sys.executable, "-W", "ignore", "-c", SCRIPT, call, threads],
        env={**os.environ, "RAYON_NUM_THREADS": "2"},
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _, err = parent.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(parent.pid, signal.SIGKILL)
        parent.communicate()
        raise
    assert parent.returncode == 0, err
