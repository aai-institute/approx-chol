import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.linalg import block_diag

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
    assert (default.tolerance, default.max_iterations) == (1e-9, 2048)
    policy = approx_chol.ScalingPolicy(tolerance=0.25, max_iterations=7)
    assert (policy.tolerance, policy.max_iterations) == (0.25, 7)
    assert policy == approx_chol.ScalingPolicy(0.25, 7) != default
    with pytest.raises(ValueError, match=r"tolerance must be in \[0, 1\)"):
        approx_chol.ScalingPolicy(tolerance=1.0)
    settling = approx_chol.ScalingPolicy(shift=0.0)
    assert (default.shift, settling.shift) == (0.0, 0.0)
    with pytest.raises(ValueError, match=r"shift must be in \[0, 1\)"):
        approx_chol.ScalingPolicy(shift=1.0)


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
    no_budget = approx_chol.ScalingPolicy(max_iterations=0, shift=0.0)
    with pytest.warns(RuntimeWarning, match="1 block\\(s\\) did not settle"):
        approx_chol.factorize(path, scaling=no_budget)
    with pytest.warns(RuntimeWarning, match="1 block\\(s\\) did not settle"):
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


def _warning(matrix, scaling=None) -> str:
    with pytest.warns(RuntimeWarning) as record:
        # Settled unless asked: the default's shift reports its raise, which is no deficit.
        scaling = scaling or approx_chol.ScalingPolicy(shift=0.0)
        approx_chol.factorize(sp.csr_matrix(matrix), scaling=scaling)
    (warning,) = record
    return str(warning.message)


def test_a_slight_deficit_warns_only_that_it_was_clamped():
    message = _warning(_pair(-(1.0 + 1e-10)))
    assert message.startswith("1 block(s) fell short of diagonal dominance by up to")
    assert message.endswith("the deficit was clamped")


def test_a_deficit_within_the_tolerance_warns_under_a_shift():
    # Dominant to the tolerance, so never scaled nor shifted: its clamp is a deficit.
    message = _warning(_pair(-(1.0 + 1e-10)), approx_chol.ScalingPolicy(shift=3e-6))
    assert message.startswith("1 block(s) fell short of diagonal dominance by up to")


def test_a_shifted_block_does_not_warn():
    # Short of dominance by 1e-3, scaled under a shift: its clamp is the raise.
    a = 1.0 + 1e-3
    matrix = np.array(
        [[2.0, -a, 0.0], [-a, 2.0, -a], [0.0, -a, 2.0 * a * a / 2.0 + 1e-9]]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        factor = approx_chol.factorize(
            sp.csr_matrix(matrix), scaling=approx_chol.ScalingPolicy(shift=3e-6)
        )
    (component,) = factor.components
    assert component.clamp.scaling == "shifted"


def test_each_cause_counts_its_own_blocks():
    # The first pair's scaling settles; no positive scaling repairs |a_01| = 2 in the second.
    message = _warning(block_diag(_pair(-(1.0 + 1e-10)), _pair(-2.0)))
    assert message.startswith(
        "2 block(s) fell short of diagonal dominance by up to 1.000e0"
    )
    assert message.endswith(
        "; 1 block(s) did not settle, so a singular one may have been grounded"
    )


def test_a_dominant_matrix_does_not_warn():
    lap = grid_laplacian(4, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        approx_chol.factorize(lap)
