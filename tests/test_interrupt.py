import _thread
import signal
import threading
import time

import numpy as np
import pytest
import scipy.sparse as sp

import approx_chol
from tests._laplacians import bits, grid_laplacian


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


@pytest.mark.parametrize(
    "kw", [{"timeout": 3600.0}, {"progress": lambda done, total: None}]
)
@pytest.mark.parametrize("size", [30, 100])
def test_a_timeout_not_reached_or_a_progress_callback_builds_the_same_factor(kw, size):
    lap = grid_laplacian(size, size)
    b = np.zeros(lap.shape[0])
    b[0], b[-1] = 1.0, -1.0
    plain = approx_chol.factorize(lap).apply(b)
    heard = approx_chol.factorize(lap, **kw).apply(b)
    np.testing.assert_array_equal(bits(plain), bits(heard))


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


def _heard(matrix, **kw) -> list[tuple[int, int]]:
    calls: list[tuple[int, int]] = []
    approx_chol.factorize(matrix, progress=lambda d, t: calls.append((d, t)), **kw)
    return calls


def test_progress_counts_both_stages_to_a_total_fixed_from_the_first_call():
    large, small = _grid(1000), grid_laplacian(4, 4)
    assert large.nnz > 1 << 15 > small.nnz
    # Below the threshold, the one call at the end; above it, the factor's one block moves it as it goes.
    for matrix, threads, calls_at_least in ((large, 1, 3), (small, None, 1)):
        calls = _heard(matrix, threads=threads)
        total = 2 * matrix.shape[0]
        assert {t for _, t in calls} == {total}
        done = [d for d, _ in calls]
        assert done == sorted(set(done)), "done only grows, and no call repeats it"
        assert done[-1] == total
        assert len(calls) >= calls_at_least
    assert len(_heard(small)) == 1


class _Stop(Exception):
    pass


@pytest.mark.parametrize("large", [True, False])
def test_an_exception_from_progress_stops_the_build_and_is_raised_as_is(large):
    matrix = _grid(1000) if large else grid_laplacian(4, 4)
    calls = []

    def stop(done, total):
        calls.append(done)
        raise _Stop

    with pytest.raises(_Stop):
        approx_chol.factorize(matrix, threads=1, progress=stop)
    # Above the threshold, the first call mid-build stops it; below, the one call comes at the end.
    total = 2 * matrix.shape[0]
    assert len(calls) == 1
    assert (calls[0] < total) if large else (calls[0] == total)


def _deadline_run(matrix, timeout):
    """One build on one thread under ``timeout``, its first progress call sleeping past it: whether the build
    timed out, and when each progress call came."""
    start, calls = time.monotonic(), []

    def progress(done, total):
        calls.append(time.monotonic() - start)
        if timeout is not None and len(calls) == 1:
            time.sleep(max(0.0, timeout - (time.monotonic() - start)) + 0.05)

    try:
        approx_chol.factorize(matrix, threads=1, timeout=timeout, progress=progress)
    except TimeoutError:
        return True, calls, time.monotonic() - start
    return False, calls, time.monotonic() - start


def test_a_failed_build_hands_progress_nothing_more():
    # Many small blocks on one thread. The deadline has to fall after the first progress call and before the build
    # ends, a window that moves with the machine: a build that ends first lowers the deadline, a deadline that comes
    # before the first call raises it, and only a build that timed out after its first call is read.
    path = sp.diags([-np.ones(7), 3 * np.ones(8), -np.ones(7)], [-1, 0, 1])
    matrix = sp.kron(sp.identity(200_000), path, format="csr")
    _, heard, ended = _deadline_run(matrix, None)
    low, high, tried = heard[0], ended, []
    for _ in range(8):
        timeout = (low + high) / 2
        timed_out, calls, _ = _deadline_run(matrix, timeout)
        tried.append((round(timeout, 3), timed_out, len(calls)))
        if not timed_out:
            high = timeout
        elif not calls:
            low = timeout
        else:
            assert len(calls) == 1, tried
            return
    pytest.fail(
        f"no deadline fell between the first progress call and the build's end: {tried}"
    )
