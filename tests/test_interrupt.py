import _thread
import signal
import threading
import time

import numpy as np
import pytest
import scipy.sparse as sp

import approx_chol
from tests._laplacians import grid_laplacian


def _grid(k: int) -> sp.csr_matrix:
    """A ``k x k`` grid Laplacian grounded at vertex 0, built by Kronecker sums."""
    path = sp.diags(
        [-np.ones(k - 1), np.r_[1.0, 2.0 * np.ones(k - 2), 1.0], -np.ones(k - 1)],
        [-1, 0, 1],
    )
    eye = sp.identity(k)
    grid = (sp.kron(eye, path) + sp.kron(path, eye)).tocsr()
    grid[0, 0] += 1.0
    return grid


def test_a_spent_timeout_raises_timeout_error_above_and_below_the_gil_threshold():
    large, small = grid_laplacian(100, 100), grid_laplacian(4, 4)
    assert large.nnz > 1 << 15 > small.nnz
    for matrix in (large, small):
        with pytest.raises(TimeoutError):
            approx_chol.factorize(matrix, timeout=0.0)


def test_a_timeout_not_reached_builds_the_same_factor():
    lap = grid_laplacian(30, 30)
    b = np.zeros(lap.shape[0])
    b[0], b[-1] = 1.0, -1.0
    plain = approx_chol.factorize(lap).apply(b)
    timed = approx_chol.factorize(lap, timeout=3600.0).apply(b)
    assert np.array_equal(plain.view(np.uint64), timed.view(np.uint64))


@pytest.mark.parametrize("timeout", [-1.0, float("nan"), float("inf")])
def test_a_timeout_must_be_finite_and_nonnegative(timeout):
    with pytest.raises(ValueError, match="timeout"):
        approx_chol.factorize(grid_laplacian(4, 4), timeout=timeout)


def test_ctrl_c_stops_a_large_build_soon_after_the_signal():
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("Python delivers signals on the main thread only")
    lap = _grid(1000)
    start = time.perf_counter()
    approx_chol.factorize(lap, threads=1)
    alone = time.perf_counter() - start
    raised = []

    def handler(signum, frame):
        raised.append(time.perf_counter())
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGINT, handler)
    timer = threading.Timer(alone / 10, _thread.interrupt_main)
    try:
        timer.start()
        start = time.perf_counter()
        with pytest.raises(KeyboardInterrupt):
            approx_chol.factorize(lap, threads=1)
        ended = time.perf_counter()
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous)
    assert raised, "the handler ran"
    # The build stopped at a safe point, well before it would have finished.
    assert ended - start < alone / 2, (ended - start, alone)
