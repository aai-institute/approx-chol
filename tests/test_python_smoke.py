import subprocess
import sys
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import approx_chol
from tests._laplacians import MatrixLike, grid_laplacian


def _grid_residual(config: approx_chol.Config) -> float:
    lap = grid_laplacian(4, 4)
    b = np.zeros(lap.shape[0])
    b[0], b[-1] = 1.0, -1.0
    x = approx_chol.factorize(lap, config=config).apply(b)
    return float(np.linalg.norm(lap @ x - b) / np.linalg.norm(b))


def _grid_solution(config: approx_chol.Config) -> np.ndarray:
    lap = grid_laplacian(8, 8)
    b = np.zeros(lap.shape[0])
    b[0], b[-1] = 1.0, -1.0
    return approx_chol.factorize(lap, config=config).apply(b)


def test_package_surface_and_a_duck_csr_roundtrip():
    assert approx_chol.__all__ == [
        "ApproxInverse",
        "BuildError",
        "Clamp",
        "Component",
        "Config",
        "InputError",
        "ScalingPolicy",
        "factorize",
    ]

    indptr = np.array([0, 2, 4], dtype=np.uint32)
    indices = np.array([0, 1, 0, 1], dtype=np.uint32)
    data = np.array([2.0, -1.0, -1.0, 2.0], dtype=np.float64)

    factor = approx_chol.factorize(MatrixLike(indptr, indices, data, (2, 2)))
    x = factor.apply(np.array([1.0, -1.0], dtype=np.float64))

    assert x.shape == (factor.shape[0],)
    assert np.isfinite(x).all()


def test_config_defaults_and_getters():
    default = approx_chol.Config()
    assert (default.seed, default.split, default.exact_max_dim) == (0, 1, 24)
    assert default.frustrated == "cover"

    config = approx_chol.Config(seed=7, split=3, exact_max_dim=0)
    assert (config.seed, config.split, config.exact_max_dim) == (7, 3, 0)


def test_scaling_policy_defaults_getters_and_range():
    default = approx_chol.ScalingPolicy()
    assert (default.tolerance, default.max_iterations) == (3e-5, 256)
    policy = approx_chol.ScalingPolicy(tolerance=0.25, max_iterations=7)
    assert (policy.tolerance, policy.max_iterations) == (0.25, 7)
    assert policy == approx_chol.ScalingPolicy(0.25, 7) != default
    with pytest.raises(ValueError, match=r"tolerance must be in \[0, 1\)"):
        approx_chol.ScalingPolicy(tolerance=1.0)


def _dld_path(n: int) -> sp.csr_matrix:
    # D L D of a path, D within 1/2 of I: short of dominance until scaled.
    d = 1.0 + ((7919 * np.arange(n)) % 1000) / 1000.0 - 0.5
    lap = sp.diags(
        [-np.ones(n - 1), np.r_[1.0, 2.0 * np.ones(n - 2), 1.0], -np.ones(n - 1)],
        [-1, 0, 1],
    )
    return sp.csr_matrix(sp.diags(d) @ lap @ sp.diags(d))


def test_factorize_scales_under_the_given_policy():
    path = _dld_path(10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        approx_chol.factorize(path)
    no_budget = approx_chol.ScalingPolicy(max_iterations=0)
    with pytest.warns(RuntimeWarning, match="1 block\\(s\\) stopped scaling"):
        approx_chol.factorize(path, scaling=no_budget)
    with pytest.warns(RuntimeWarning, match="1 block\\(s\\) stopped scaling"):
        duck = MatrixLike(path.indptr, path.indices, path.data, path.shape)
        approx_chol.factorize(duck, scaling=no_budget)


def test_no_config_and_a_default_config_factor_alike():
    lap = grid_laplacian(8, 8)
    b = np.zeros(lap.shape[0])
    b[0], b[-1] = 1.0, -1.0
    np.testing.assert_array_equal(
        approx_chol.factorize(lap).apply(b),
        approx_chol.factorize(lap, config=approx_chol.Config()).apply(b),
    )


def test_exact_max_dim_reaches_the_factorization():
    assert _grid_residual(approx_chol.Config(exact_max_dim=16)) < 1e-12
    assert _grid_residual(approx_chol.Config(exact_max_dim=15)) > 1e-3


def test_seed_and_split_reach_the_factorization():
    def solution(**config):
        return _grid_solution(approx_chol.Config(exact_max_dim=0, **config))

    base = solution(seed=0)
    np.testing.assert_array_equal(base, solution(seed=0))
    assert not np.array_equal(base, solution(seed=1))
    assert not np.array_equal(base, solution(seed=0, split=2))


def _pair(off_diagonal: float) -> np.ndarray:
    return np.array([[1.0, off_diagonal], [off_diagonal, 1.0]])


def _warning(matrix, **options) -> str:
    with pytest.warns(RuntimeWarning) as record:
        approx_chol.factorize(sp.csr_matrix(matrix), **options)
    (warning,) = record
    return str(warning.message)


def test_only_a_deficit_past_the_tolerance_warns():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        factor = approx_chol.factorize(sp.csr_matrix(_pair(-(1.0 + 1e-5))))
    (component,) = factor.components
    assert component.clamp.scaling == "certified"
    assert component.clamp.violation == pytest.approx(1e-5)
    message = _warning(_pair(-(1.0 + 1e-4)))
    assert message.startswith("1 block(s) fell short of diagonal dominance by up to")
    assert message.endswith("the deficit was clamped")


def test_a_warning_names_the_line_that_called_factorize():
    # In a fresh interpreter: Python shows a warning once per text and line, and pytest resets that memory.
    script = """import approx_chol, scipy.sparse as sp
pair = sp.csr_matrix([[1.0, -2.0], [-2.0, 1.0]])
approx_chol.factorize(pair)
approx_chol.factorize(pair)
"""
    run = subprocess.run(
        [sys.executable, "-W", "default", "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    shown = [line for line in run.stderr.splitlines() if "RuntimeWarning" in line]
    assert [line.split(": ")[0] for line in shown] == ["<string>:3", "<string>:4"]


def test_each_cause_counts_its_own_blocks():
    # No positive scaling repairs |a_01| = 2; the path's scaling may not iterate.
    matrix = sp.block_diag([_pair(-2.0), _dld_path(10)], format="csr")
    message = _warning(matrix, scaling=approx_chol.ScalingPolicy(max_iterations=0))
    assert message.startswith(
        "1 block(s) fell short of diagonal dominance by up to 1.000e0"
    )
    assert "; 1 block(s) stopped scaling short of diagonal dominance" in message


def test_a_dominant_matrix_does_not_warn():
    lap = grid_laplacian(4, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        approx_chol.factorize(lap)
