"""``factorize``'s ``null_vector``: a singular matrix that is no plain Laplacian (#645)."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import cg

import approx_chol
from tests._laplacians import grid_laplacian


def _normalized(dtype=np.float64):
    """A weighted grid's normalized Laplacian and its null vector ``√degree``, both scipy's."""
    grid = sp.triu(grid_laplacian(30, 30), k=1).tocoo()
    weights = np.random.default_rng(0).uniform(0.5, 1.5, grid.nnz)
    graph = sp.csr_array((weights, (grid.row, grid.col)), shape=grid.shape)
    matrix, z = laplacian(
        (graph + graph.T).astype(dtype), normed=True, return_diag=True
    )
    return sp.csr_array(matrix), z


def _steps(matrix, z, factor, share=1e-9):
    """CG steps on a right-hand side in range plus ``share`` along ``z``, ``None`` past 100."""
    z = z / np.linalg.norm(z)
    b = np.random.default_rng(1).normal(size=len(z))
    for _ in range(2):
        b -= z * (z @ b)
    steps = []
    _, info = cg(
        matrix,
        b / np.linalg.norm(b) + share * z,
        rtol=1e-8,
        maxiter=100,
        M=factor,
        callback=lambda _: steps.append(1),
    )
    return len(steps) if info == 0 else None


def test_scipys_normalized_laplacian_takes_its_diagonal():
    matrix, z = _normalized()
    assert _steps(matrix, z, approx_chol.factorize(matrix)) is None
    assert _steps(matrix, z, approx_chol.factorize(matrix, null_vector=z)) <= 35


def test_float32_values_are_held_to_their_own_rounding():
    matrix, z = _normalized(np.float32)
    assert matrix.dtype == z.dtype == np.float32
    factor = approx_chol.factorize(matrix, null_vector=z)
    exact, exact_z = _normalized()
    assert _steps(exact, exact_z, factor) <= 35
    widened = matrix.astype(np.float64)
    with pytest.raises(approx_chol.BuildError, match="null vector"):
        approx_chol.factorize((widened + widened.T) / 2, null_vector=z)


def test_one_solve_finds_it_where_it_is_not_known():
    # The README's recipe.
    matrix, exact = _normalized()
    x = np.random.default_rng(0).uniform(0.5, 1.5, matrix.shape[0])
    y, info = cg(matrix, matrix @ x, rtol=1e-10, M=approx_chol.factorize(matrix))
    assert info == 0
    factor = approx_chol.factorize(matrix, null_vector=x - y)
    assert _steps(matrix, exact, factor) <= 35


def test_any_real_dtype_and_layout_states_the_same():
    matrix, z = _normalized()
    b = np.arange(len(z)) % 5 - 2.0
    x = approx_chol.factorize(matrix, null_vector=z).apply(b)
    strided = np.repeat(z, 2)[::2]
    for same in (strided, list(z), -2.0 * z):
        again = approx_chol.factorize(matrix, null_vector=same).apply(b)
        np.testing.assert_array_equal(again, x)
    ones = np.ones(9, dtype=np.int32)
    approx_chol.factorize(grid_laplacian(3, 3), null_vector=ones)


@pytest.mark.parametrize(
    ("null_vector", "message"),
    [
        (np.ones((900, 1)), "null_vector must be a 1-D array"),
        (np.ones(900, dtype=complex), "null_vector must have an integer or floating"),
    ],
)
def test_an_array_it_cannot_read_is_named(null_vector, message):
    with pytest.raises(ValueError, match=message):
        approx_chol.factorize(_normalized()[0], null_vector=null_vector)


@pytest.mark.parametrize(
    ("null_vector", "expected"),
    [
        (np.ones(899), ("length_mismatch", "null_vector", None)),
        (np.r_[np.ones(899), np.inf], ("out_of_range", "null_vector", 899)),
    ],
)
def test_a_wrong_length_or_value_is_an_input_error(null_vector, expected):
    with pytest.raises(approx_chol.InputError) as raised:
        approx_chol.factorize(_normalized()[0], null_vector=null_vector)
    error = raised.value
    assert (error.kind, error.parameter, error.position) == expected
