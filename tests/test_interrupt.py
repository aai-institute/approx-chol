import _thread
import logging
import signal
import threading
import time
import warnings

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


@pytest.mark.parametrize("size", [30, 100])
def test_a_timeout_not_reached_or_a_log_builds_the_same_factor(size, caplog):
    lap = grid_laplacian(size, size)
    b = np.zeros(lap.shape[0])
    b[0], b[-1] = 1.0, -1.0
    plain = approx_chol.factorize(lap).apply(b)
    timed = approx_chol.factorize(lap, timeout=3600.0).apply(b)
    with caplog.at_level(logging.DEBUG, logger="approx_chol"):
        logged = approx_chol.factorize(lap).apply(b)
    assert caplog.records
    for heard in (timed, logged):
        np.testing.assert_array_equal(bits(plain), bits(heard))


def test_a_timeout_counts_reading_the_matrix():
    lap = grid_laplacian(4, 4)

    class Slow:
        indptr, indices, data = lap.indptr, lap.indices, lap.data

        @property
        def shape(self):
            time.sleep(0.3)
            return lap.shape

    with pytest.raises(TimeoutError):
        approx_chol.factorize(Slow(), timeout=0.2)


@pytest.mark.parametrize("timeout", [-1.0, float("nan"), float("inf")])
def test_a_timeout_must_be_finite_and_nonnegative(timeout):
    with pytest.raises(ValueError, match="timeout"):
        approx_chol.factorize(grid_laplacian(4, 4), timeout=timeout)


def _interrupted(matrix, after: float, **settings) -> float:
    """Seconds until a build stops that Ctrl-C interrupts ``after`` seconds in."""
    raised = []

    def handler(signum, frame):
        raised.append(signum)
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGINT, handler)
    timer = threading.Timer(after, _thread.interrupt_main)
    try:
        timer.start()
        start = time.perf_counter()
        with pytest.raises(KeyboardInterrupt):
            approx_chol.factorize(matrix, threads=1, **settings)
        took = time.perf_counter() - start
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous)
    assert raised, "the handler ran"
    return took


@pytest.mark.parametrize(
    ("size", "exact_max_dim"),
    [(1000, None), (45, 45 * 45)],
    ids=["large", "small and exact"],
)
def test_ctrl_c_stops_a_long_build_soon_after_the_signal(size, exact_max_dim):
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("Python delivers signals on the main thread only")
    lap = _grid(size)
    config = approx_chol.Config(exact_max_dim=exact_max_dim)
    start = time.perf_counter()
    approx_chol.factorize(lap, threads=1, config=config)
    alone = time.perf_counter() - start
    # A busy machine sends the signal late and wakes the main thread late, up to half a build together, but only ever adds time: one prompt stop shows the build hears it, and a deaf one is late each time.
    took = []
    while not took or (took[-1] >= alone / 2 and len(took) < 3):
        took.append(_interrupted(lap, alone / 10, config=config))
    assert took[-1] < alone / 2, (took, alone)


def _logged(caplog, matrix, level) -> list[tuple[int, str]]:
    caplog.clear()
    with caplog.at_level(level, logger="approx_chol"):
        approx_chol.factorize(matrix)
    return [
        # Without the seconds since the log began.
        (r.levelno, r.getMessage().split("] ", 1)[1])
        for r in caplog.records
        if r.name == "approx_chol"
    ]


@pytest.mark.parametrize("large", [True, False])
def test_a_build_logs_its_stages_and_what_they_read_and_made(large, caplog):
    matrix = _grid(1000) if large else grid_laplacian(4, 4)
    assert (matrix.nnz > 1 << 15) == large
    n = matrix.shape[0]
    info = _logged(caplog, matrix, logging.INFO)
    assert {level for level, _ in info} == {logging.INFO}
    expected = [
        "factorize",
        "  reduce",
        f"    input: CSR, n = {n}, {matrix.nnz} entries",
        "    coupled components: 1; scaled to dominance",
        "  reduce done in ",
        "  factor",
        f"    factor: n = {n}, ",
        "  factor done in ",
        "factorize done in ",
    ]
    texts = [text for _, text in info]
    assert len(texts) == len(expected), texts
    for text, start in zip(texts, expected):
        assert text.startswith(start), texts
    assert not _logged(caplog, matrix, logging.WARNING)


class _Stop(Exception):
    pass


@pytest.mark.parametrize("large", [True, False])
def test_an_exception_from_a_handler_stops_the_build_and_is_raised_as_is(large):
    matrix = _grid(1000) if large else grid_laplacian(4, 4)
    start = time.monotonic()
    approx_chol.factorize(matrix, threads=1)
    alone = time.monotonic() - start

    class Raising(logging.Handler):
        def emit(self, record):
            raise _Stop

    logger, handler = logging.getLogger("approx_chol"), Raising()
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        start = time.monotonic()
        with pytest.raises(_Stop):
            approx_chol.factorize(matrix, threads=1)
        took = time.monotonic() - start
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    # Above the threshold the first line goes out mid-build; below, once the build has ended.
    assert not large or took < alone / 2, (took, alone)


@pytest.mark.parametrize("n", [4, 20_000])
def test_a_refused_matrix_logs_a_failed_build(n, caplog):
    """On either side of the size that releases the GIL."""
    matrix = sp.diags([2.0, -1.0], [0, 1], shape=(n, n), format="csr")
    with pytest.raises(approx_chol.InputError):
        _logged(caplog, matrix, logging.INFO)
    ends = [r.getMessage() for r in caplog.records if "factorize " in r.getMessage()]
    assert len(ends) == 1 and "factorize failed" in ends[0], ends


@pytest.mark.parametrize("off_diagonal, refuted", [(-1.0 - 1e-5, 0), (-1.5, 2)])
def test_a_clamp_past_the_tolerance_warns_once_and_is_logged_at_info(
    off_diagonal, refuted, caplog
):
    """Two such blocks, told of together: the ``RuntimeWarning`` is the one warning."""
    block = sp.csr_matrix([[1.0, off_diagonal], [off_diagonal, 1.0]])
    matrix = sp.block_diag([block, block], format="csr")
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        assert not _logged(caplog, matrix, logging.WARNING)
    assert [w.category for w in warned] == [RuntimeWarning] * bool(refuted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        texts = [text for _, text in _logged(caplog, matrix, logging.INFO)]
    clamped = f"clamped: {2 - refuted} certified, {refuted} refuted, 0 unsettled, violation up to "
    assert sum(clamped in text for text in texts) == 1, texts


def test_the_finest_level_is_named_trace(caplog):
    assert logging.getLevelName(5) == "TRACE"
    with caplog.at_level("TRACE", logger="approx_chol"):
        approx_chol.factorize(grid_laplacian(4, 4))
    # The level takes its name; a build this small says nothing below DEBUG.
    assert {record.levelname for record in caplog.records} == {"INFO", "DEBUG"}
