import numpy as np
import pytest
import scipy.sparse as sp

import approx_chol
from tests._laplacians import MatrixLike, bits, grid_laplacian

FORMATS = ["csr", "csc", "coo", "dok", "lil", "bsr", "dia"]


def _within_ulps_of_symmetric():
    """A grounded grid whose upper triangle is moved by up to 7 ulps: Rust accepts it, and its transpose is another matrix."""
    lap = (grid_laplacian(12, 12) + 0.1 * sp.identity(144)).tocsr()
    upper = sp.triu(lap, 1).tocoo()
    steps = np.random.default_rng(0).integers(1, 8, upper.nnz)
    moved = upper.data.copy()
    for step in range(7):
        moved = np.where(steps > step, np.nextafter(moved, 0.0), moved)
    moved_upper = sp.coo_array((moved, (upper.row, upper.col)), shape=lap.shape)
    return sp.csr_array(sp.diags(lap.diagonal()) + moved_upper + upper.T)


MATRIX = _within_ulps_of_symmetric()
B = np.sin(np.arange(MATRIX.shape[0], dtype=np.float64))


def _solve(matrix):
    return approx_chol.factorize(
        matrix, config=approx_chol.Config(exact_max_dim=0)
    ).apply(B)


def test_a_csc_factors_its_own_matrix_where_its_arrays_as_a_csr_are_its_transpose():
    """A CSC has ``indptr``, ``indices`` and ``data`` too: scipy's ``tocsr()`` reads it before them."""
    assert (MATRIX != MATRIX.T).nnz > 0
    csc = sp.csc_array(MATRIX)
    duck = MatrixLike(csc.indptr, csc.indices, csc.data, csc.shape)
    transpose = bits(_solve(sp.csr_array(MATRIX.T)))
    np.testing.assert_array_equal(bits(_solve(csc)), bits(_solve(MATRIX)))
    np.testing.assert_array_equal(bits(_solve(duck)), transpose)
    assert not np.array_equal(bits(_solve(MATRIX)), transpose)


@pytest.mark.parametrize("kind", [sp.csr_array, sp.csr_matrix])
@pytest.mark.parametrize("fmt", FORMATS)
def test_every_scipy_format_factors_as_its_csr(fmt, kind):
    matrix = kind(MATRIX).asformat(fmt)
    np.testing.assert_array_equal(bits(_solve(matrix)), bits(_solve(MATRIX)))


@pytest.mark.parametrize("kind", [sp.bsr_array, sp.bsr_matrix])
def test_a_bsr_of_padded_blocks_factors_as_its_csr(kind):
    """3 x 3 blocks over a grid store zeros beside its entries, which ``tocsr()`` keeps."""
    bsr = kind(MATRIX, blocksize=(3, 3))
    assert bsr.tocsr().nnz > MATRIX.nnz
    np.testing.assert_array_equal(bits(_solve(bsr)), bits(_solve(MATRIX)))


class _NoData:
    indptr = np.array([0, 1])
    indices = np.array([0])
    shape = (1, 1)


@pytest.mark.parametrize(
    "matrix",
    [np.eye(2), [[1.0]], None, _NoData()],
    ids=["dense", "list", "none", "no_data"],
)
def test_anything_neither_scipy_sparse_nor_a_csr_raises_type_error(matrix):
    with pytest.raises(
        TypeError,
        match="^matrix must be a scipy sparse matrix or have indptr, indices, data and shape, not ",
    ):
        approx_chol.factorize(matrix)


def test_a_converted_matrix_reports_positions_in_the_csr_read():
    coo = sp.coo_array(([np.nan, 2.0, 2.0], ([1, 0, 1], [1, 0, 1])), shape=(2, 2))
    with pytest.raises(approx_chol.InputError) as caught:
        approx_chol.factorize(coo)
    csr = coo.tocsr()
    assert np.isnan(csr.data[caught.value.position])
    assert (caught.value.kind, caught.value.parameter) == ("out_of_range", "data")


@pytest.mark.parametrize("index", [np.int32, np.int64])
def test_unsorted_rows_factor_as_sorted_and_stay_as_passed(index):
    """Each row of ``MATRIX`` from its last entry to its first."""
    back = np.lexsort((-MATRIX.indices, MATRIX.tocoo().row))
    arrays = (MATRIX.indptr, MATRIX.indices[back], MATRIX.data[back])
    passed = [a.astype(t) for a, t in zip(arrays, (index, index, np.float64))]
    solved = _solve(MatrixLike(*passed, MATRIX.shape))
    np.testing.assert_array_equal(bits(solved), bits(_solve(MATRIX)))
    for array, before in zip(passed, arrays):
        np.testing.assert_array_equal(array, before)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mirrors_are_judged_by_the_datas_own_epsilon(dtype):
    """``D @ L @ D`` rounds them apart within 8 of it; past that ``(A + A.T) / 2`` answers."""
    grid = 0.7 * (grid_laplacian(12, 12) + sp.identity(144)).astype(dtype)
    scale = np.random.default_rng(1).random(144, dtype=dtype) + dtype(0.5)
    scaled = (sp.diags(scale) @ grid @ sp.diags(scale)).tocsr()
    assert scaled.dtype == dtype and (scaled != scaled.T).nnz > 0
    assert approx_chol.factorize(scaled).n == 144
    lower = -1 - 10 * np.finfo(dtype).eps
    apart = sp.csr_matrix(np.array([[2, -1], [lower, 2]], dtype=dtype))
    with pytest.raises(approx_chol.InputError, match=r"\(A \+ A\.T\) / 2"):
        approx_chol.factorize(apart)
    assert approx_chol.factorize((apart + apart.T) / 2).n == 2
