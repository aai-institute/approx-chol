import pickle
import sys
import threading
import time
from collections.abc import Callable

import numpy as np
import pytest
import scipy.sparse as sp

import approx_chol
from tests._laplacians import dld_path, grid_laplacian

pytestmark = pytest.mark.skipif(
    not getattr(sys, "_is_gil_enabled", lambda: True)(), reason="no GIL to release"
)


def _calls(lap: sp.csr_matrix) -> dict[str, Callable[[], object]]:
    factor = approx_chol.factorize(lap)
    b = np.zeros(factor.n)
    b[0], b[-1] = 1.0, -1.0
    out = np.empty_like(b)
    form = pickle.dumps(factor)
    loaded = pickle.loads(form)
    return {
        "factorize": lambda: approx_chol.factorize(lap),
        "apply": lambda: factor.apply(b),
        "apply into out": lambda: factor.apply(b, out=out),
        "loaded apply": lambda: loaded.apply(b),
        "dumps": lambda: pickle.dumps(factor),
        "loads": lambda: pickle.loads(form),
    }


def _steps(
    calls: dict[str, Callable[[], object]], *, expect_progress: bool
) -> dict[str, int]:
    """A spinning thread's steps while each call repeats: none while the GIL is held, how many else is the OS's."""
    count = [0]
    stop = threading.Event()

    def spin() -> None:
        while not stop.is_set():
            count[0] += 1

    def alone(call: Callable[[], object]) -> float:
        t0 = time.perf_counter()
        call()
        return time.perf_counter() - t0

    # Past the interval a call that held the GIL hands it over as it returns, which would count as released.
    switch = max(0.2, 5 * max(map(alone, calls.values())))
    # A busy runner may take time to wake the spinner. Stay well short of a forced switch.
    window = switch / 2 if expect_progress else switch / 10

    def steps(call: Callable[[], object]) -> int:
        time.sleep(0.001)
        start, t0 = count[0], time.perf_counter()
        while time.perf_counter() - t0 < window:
            call()
            if expect_progress and count[0] != start:
                break
        return count[0] - start

    interval = sys.getswitchinterval()
    sys.setswitchinterval(switch)
    thread = threading.Thread(target=spin)
    thread.start()
    try:
        return {name: steps(call) for name, call in calls.items()}
    finally:
        stop.set()
        thread.join()
        sys.setswitchinterval(interval)


def test_a_matrix_above_32768_entries_lets_other_threads_progress():
    lap = grid_laplacian(100, 100)
    assert lap.nnz > 1 << 15
    steps = _steps(_calls(lap), expect_progress=True)
    assert all(steps.values()), steps


def test_a_matrix_and_factor_of_at_most_32768_entries_keep_the_gil():
    # Its factor has 6% more entries.
    lap = grid_laplacian(77, 77)
    assert lap.nnz <= 1 << 15
    steps = _steps(_calls(lap), expect_progress=False)
    assert not any(steps.values()), steps


def test_a_long_call_on_a_small_matrix_lets_other_threads_progress():
    """A few thousand entries, and a setting, a block of columns or empty rows that make the call long (#460)."""
    lap = grid_laplacian(25, 25)
    path = dld_path(300)
    empty = sp.csr_matrix((1 << 16, 1 << 16))
    zero, zeros = approx_chol.factorize(empty), np.zeros(1 << 16)
    config, policy = approx_chol.Config, approx_chol.ScalingPolicy
    wide = np.zeros((625, 64))
    factor = approx_chol.factorize(lap)
    exact = config(exact_max_dim=625)
    dense = approx_chol.factorize(lap, config=exact)
    steps = _steps(
        {
            "exact": lambda: approx_chol.factorize(lap, config=exact),
            "split": lambda: approx_chol.factorize(lap, config=config(split=100)),
            "scaling": lambda: approx_chol.factorize(
                path, scaling=policy(1e-13, 100_000)
            ),
            "wide apply": lambda: factor.apply(wide),
            "exact apply": lambda: dense.apply(wide[:, 0]),
            "empty rows": lambda: approx_chol.factorize(empty),
            "empty rows apply": lambda: zero.apply(zeros),
        },
        expect_progress=True,
    )
    assert all(steps.values()), steps


def test_a_setting_that_cannot_lengthen_a_call_keeps_the_gil():
    lap = grid_laplacian(4, 4)
    exact = approx_chol.Config(exact_max_dim=1 << 40)
    split = approx_chol.Config(split=100_000)
    steps = _steps(
        {
            "exact": lambda: approx_chol.factorize(lap, config=exact),
            "split": lambda: approx_chol.factorize(lap, config=split),
        },
        expect_progress=False,
    )
    assert not any(steps.values()), steps
