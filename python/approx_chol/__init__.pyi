"""Type stubs for approx_chol."""

from typing import Any, Literal, TypeAlias, final

import numpy as np
import numpy.typing as npt
from scipy.sparse.linalg import LinearOperator
from typing_extensions import Never

__all__ = [
    "ApproxInverse",
    "BuildError",
    "Clamp",
    "Component",
    "Config",
    "InputError",
    "ScalingPolicy",
    "factorize",
]

_BuildErrorKind: TypeAlias = Literal["not_null", "out_of_range", "too_large"]

_Frustrated: TypeAlias = Literal[
    "cover", "cover_ground_vertex", "cover_surplus_edges", "signed"
]

class _RustError(ValueError):
    @property
    def kind(self) -> str: ...

class InputError(_RustError):
    """Why an input was rejected: Rust's ``InputError``, its variant in snake case as ``kind``.

    ``parameter`` is the array the variant names: ``indptr``, ``indices`` or
    ``data`` of the CSR :func:`factorize` reads, or its ``null_vector``. ``position`` is the
    entry, row, edge or column the variant names. Each is ``None`` where the
    variant names none. The message is Rust's ``Display``, which carries every
    field of the variant and names an array as ``parameter`` does; ``kind``,
    ``parameter`` and ``position`` are for matching.
    """

    def __init__(
        self, message: str, kind: str, parameter: str | None, position: int | None, /
    ) -> None: ...
    @property
    def parameter(self) -> str | None: ...
    @property
    def position(self) -> int | None: ...

class BuildError(_RustError):
    """Why a valid input did not build: Rust's ``BuildError``, its variant in snake case as ``kind``.

    ``"out_of_range"``: a value computed at ``vertex``, the offending row, left
    the representable range. ``"too_large"``: the block whose lowest vertex is
    ``vertex`` passes ``1/ε`` vertices. ``"not_null"``: the ``null_vector``
    given is not one on the component of ``vertex``, its row furthest off.
    ``vertex`` is in the matrix's numbering.
    The message is Rust's ``Display``.
    """

    def __init__(self, message: str, kind: _BuildErrorKind, vertex: int, /) -> None: ...
    @property
    def kind(self) -> _BuildErrorKind: ...
    @property
    def vertex(self) -> int: ...

@final
class Config:
    """Configuration for approximate Cholesky factorization.

    ``seed`` keys every sampler stream. ``split`` is the number of clique-tree
    copies each edge is sampled as, at least ``1``, costing ``O(split)`` sampler
    draws per edge: ``1`` is standard AC, more is AC2. ``exact_max_dim`` is the
    largest block dimension factored by exact dense Cholesky, a bipartite
    block's by its kept side; ``0`` factors every block approximately.
    ``frustrated`` is how a frustrated block, one no diagonal ``±1`` scaling
    makes an SDDM, is factored approximately: through its Gremban cover on two
    sheets, whose surplus goes to a ground vertex (``"cover_ground_vertex"``),
    onto an edge between each vertex's two copies (``"cover_surplus_edges"``),
    or onto those edges only inside the twist band of
    ``CoverSurplus::Auto`` (``"cover"``); or as it is on one sheet
    (``"signed"``), its fill signed by its ends and what opposite entries
    cancel grounded, so it never floats; a bipartite block's complement is
    formed signed and eliminated so. Any frustration grounds, however small:
    a cancellation adds ``2 min(|a|, |b|)`` to both ends without
    subtracting, so every pivot stays positive; below ``ε_mach·κ`` a solve is
    limited by conditioning, as under every route.
    An argument left out or ``None`` keeps the default, which the getters report.

    Raises:
        ValueError: If ``split`` is outside ``[1, 2**32 - 1]`` or ``frustrated``
            names no route.
        TypeError: If ``split`` is not an integer, or is a bool.
    """

    def __new__(
        cls,
        seed: int | None = ...,
        split: int | None = ...,
        exact_max_dim: int | None = ...,
        *,
        frustrated: _Frustrated | None = ...,
    ) -> Config: ...
    @property
    def seed(self) -> int: ...
    @property
    def split(self) -> int: ...
    @property
    def frustrated(self) -> _Frustrated: ...
    @property
    def exact_max_dim(self) -> int: ...
    def __reduce__(self) -> tuple[object, ...]:
        """Pickles and copies as its constructor's arguments, every field stated."""

@final
class ScalingPolicy:
    """How a block short of diagonal dominance is scaled before it is factored.

    ``tolerance`` is the relative dominance violation, in ``[0, 1)``, the scaling
    may leave a row; rounding is always tolerated. ``max_iterations`` is the
    scaling budget a block may spend; past it the block is factored on the best
    scales found and reported unsettled. The defaults suit a preconditioner; a
    direct solver needs a tight ``tolerance``, such as ``1e-13``, as one solve
    with a near singular block can otherwise miss much of its right-hand side.
    A scaled singular block is grounded, unless its scaled rows balance
    exactly, and then does not project a right-hand side outside its range:
    :func:`factorize` with its ``null_vector`` does, and scales by that. An
    argument left out or ``None`` keeps the default, which the getters report.

    Raises:
        ValueError: If ``tolerance`` is outside ``[0, 1)``.
    """

    def __new__(
        cls,
        tolerance: float | None = ...,
        max_iterations: int | None = ...,
    ) -> ScalingPolicy: ...
    @property
    def tolerance(self) -> float: ...
    @property
    def max_iterations(self) -> int: ...
    def __reduce__(self) -> tuple[object, ...]:
        """Pickles and copies as its constructor's arguments, every field stated."""

@final
class Clamp:
    """How the reduction clamped a component's rows past rounding to make it dominant.

    ``violation`` is the largest relative dominance violation clamped away,
    finite and positive; ``scaling`` is what the scaling proved about it:
    dominant within the policy's tolerance (``"certified"``), not dominant
    past it (``"refuted"``), or neither, the iteration stopped first
    (``"unsettled"``). Read-only, from :attr:`Component.clamp`.
    """

    def __new__(cls, never: Never, /) -> Never: ...
    @property
    def violation(self) -> float: ...
    @property
    def scaling(self) -> Literal["certified", "refuted", "unsettled"]: ...

@final
class Component:
    """One irreducible block of an :class:`ApproxInverse`, from :attr:`ApproxInverse.components`.

    ``vertices`` are its vertices in the factored matrix's numbering, in the
    order its factor numbers them, a read-only array; ``clamp`` is how the
    reduction clamped its rows, or ``None``.
    """

    def __new__(cls, never: Never, /) -> Never: ...
    @property
    def vertices(self) -> npt.NDArray[np.intp]: ...
    @property
    def clamp(self) -> Clamp | None: ...

@final
class ApproxInverse(LinearOperator):
    """An approximate inverse ``B`` of the factored matrix, from :func:`factorize`.

    A ``scipy.sparse.linalg.LinearOperator`` of shape ``(n, n)`` and dtype
    ``float64``, its own adjoint and transpose: ``matvec`` and ``rmatvec`` take
    a vector or a stack of them, ``(..., n)``, ``matmat`` and ``rmatmat``
    ``(..., n, k)``, so scipy's ``cg`` and ``minres`` take it as ``M``. ``lsmr``
    takes no preconditioner; right-precondition there: ``y`` from
    ``lsmr(aslinearoperator(A) @ B, b)``, then ``x = B @ y``.

    It holds a thread budget, :attr:`threads`, at which every apply runs.
    """

    # No Python constructor: the uninhabited argument makes every call a type error.
    def __init__(self, factor: Never, /) -> None: ...
    def __reduce__(self) -> tuple[object, ...]:
        """Pickles as the factor's saved form alone, its header first, encoded with postcard.

        A loaded or copied operator's budget is every core, ``threads=None``.

        Raises:
            ValueError: On unpickling, if the header's format version or scalar
                type is not this build's, naming each that differs, found and
                expected, or if the saved form is otherwise invalid.
        """

    @property
    def n(self) -> int:
        """Matrix dimension."""

    @property
    def n_steps(self) -> int:
        """Number of elimination steps."""

    @property
    def components(self) -> tuple[Component, ...]:
        """One :class:`Component` per irreducible block, by its lowest vertex, then the isolated vertices."""

    @property
    def threads(self) -> int | None:
        """The budget every apply runs at: the build's unless :meth:`with_threads` named another, ``None`` every core."""

    def with_threads(self, threads: int | None) -> ApproxInverse:
        """This operator at another budget, sharing the factor, copying nothing.

        Every budget applies to the same bits.

        Raises:
            ValueError: If ``threads`` is outside ``[1, 2**64 - 1]``.
            TypeError: If ``threads`` is not an integer, or is a bool.
        """

    def apply(
        self, b: npt.ArrayLike, *, out: npt.NDArray[np.float64] | None = None
    ) -> npt.NDArray[np.float64]:
        """Solve ``A x = b`` approximately, ``x = B b``, at :attr:`threads`.

        ``b`` is a real array ``np.asarray`` reads, a vector of length ``n`` or
        an ``n`` × ``k`` array, converted to ``float64`` if it is not; each
        column solves bit for bit as it would alone, a NaN's sign and payload
        aside. The solution has ``b``'s
        shape, written to ``out`` when given and returned, else to a new
        array. ``out`` is a writable, aligned ``float64`` array of that shape
        in any order whose entries neither overlap nor interleave, each stride
        a whole number of entries, ``b`` itself or one overlapping it allowed:
        the solve runs on a copy. Releases the GIL as :func:`factorize` does.

        Raises:
            TypeError: If ``b`` has a dtype other than integer or floating-point,
                or ``out`` is not a ``float64`` array.
            ValueError: If ``b`` or ``out`` has a wrong shape, ``out``'s
                entries overlap or interleave, ``out`` is unaligned or a
                stride splits an entry, or ``out`` is not writeable.
            BufferError: If ``out`` is already borrowed.
        """

def factorize(
    matrix: Any,
    *,
    null_vector: npt.ArrayLike | None = None,
    config: Config | None = None,
    scaling: ScalingPolicy | None = None,
    threads: int | None = None,
    timeout: float | None = None,
) -> ApproxInverse:
    """Factorize an SDDM matrix from a scipy sparse matrix or a CSR's arrays.

    A scipy sparse matrix, any format, is read as its ``tocsr()``, so a CSC
    factors its own matrix; any other object is read as the CSR its
    ``indptr``, ``indices``, ``data`` and ``shape`` state. An error's
    ``position`` is in the CSR read.

    The matrix is symmetric if each entry and its mirror agree within 8 machine
    epsilons of the larger, ``float32``'s for a ``float32`` ``data`` and
    ``float64``'s for any other dtype. The entries above the diagonal are then
    the ones factored, in ``float64``: where rows sum to zero but for
    rounding, a gap can ground a block, or scale and clamp it, for ``A`` and
    not for ``A.T``. ``(A + A.T) / 2`` factors the same either way. It also
    makes symmetric a matrix refused only for rounding, as an entry summed with
    cancellation can be, in a weighted Gram ``Z.T @ W @ Z``.

    Copies the arrays, then releases the GIL to check and factor the copy
    above 32768 stored entries, where Ctrl-C interrupts it too. Both stages run
    at ``threads``, which the operator then holds; every budget builds to the
    same bits.

    The build logs to the ``approx_chol`` logger at its level: at ``INFO``
    each stage as it opens and closes and what it read and made, a reduction's
    passes at ``DEBUG``. Above 32768 stored entries the log goes out as the
    build runs, and at ``INFO`` on a console, with tqdm installed, a stage open
    for half a second gets a row; below, it goes out once the build ends. An
    exception from a handler propagates to the caller, and stops a build still
    running.

    Args:
        matrix: A 2-D scipy sparse array or matrix, or a CSR's ``indptr``,
            ``indices`` and ``data``, any integer index dtype, and its
            2-D ``shape``.
        null_vector: For a singular matrix that is not a plain Laplacian, a
            ``z`` with ``matrix @ z = 0``, one entry a vertex. The factor then
            projects ``z`` out of what it solves; without it CG can stall on a
            right-hand side with as little as ``1e-12`` of its norm along
            ``z``, and the build takes longer. For ``D @ L @ D``, ``L`` a
            Laplacian and ``D`` diagonal, ``z`` is ``1 / D``: ``matrix, z =
            scipy.sparse.csgraph.laplacian(graph, normed=True,
            return_diag=True)`` returns it. ``0`` on a connected component
            states nothing of it. Its entries' signs are not read; the
            build checks their magnitudes, to about ``1.5e-8`` of each row's
            diagonal, ``3.5e-4`` for a ``float32`` ``data``. A real ground
            smaller than that passes the check, and its part of a right-hand
            side is then lost.
        config: Optional factorization configuration.
        scaling: Optional scaling policy for blocks short of diagonal dominance.
        threads: The thread budget, ``None`` every core. A fork does not copy
            the threads of a pool its parent used, so in a child forked between
            calls the work then runs on one thread, to the same result.
        timeout: Seconds the call may take, ``None`` without a limit,
            counted from the call, so reading and copying the matrix count
            too; the build stops at its next safe point past them.

    Raises:
        InputError: If the matrix is not square or symmetric, has a value
            out of range, exceeds index limits, has invalid CSR structure, or
            has a nonpositive diagonal on a nonzero row, an all-zero row
            solving to 0.
        BuildError: If a value computed from the matrix leaves the
            representable range, or ``null_vector`` is not one.
        TimeoutError: If the build ran past ``timeout``.
        KeyboardInterrupt: If a signal, such as Ctrl-C, interrupted a build
            above 32768 stored entries.
        ValueError: If the matrix is not 2-D, an array has a dtype it cannot
            carry or is not 1-D, ``threads`` is outside ``[1, 2**64 - 1]``, or
            ``timeout`` is negative, not finite, or too large to hold as a
            duration (from about 1.8e19 seconds).
        TypeError: If ``matrix`` is neither scipy sparse nor has a CSR's
            arrays and ``shape``, or ``threads`` is not an integer, or is a
            bool.

    Warns:
        RuntimeWarning: If a block falls short of diagonal dominance by more
            than ``scaling.tolerance``, so its deficit was clamped: no scaling
            makes it dominant, or it stopped first, as at ``scaling.max_iterations``.
            One that stopped first need not precondition worse: a grid whose
            weights spread over many decades often stops first and takes about
            as many CG iterations. Where CG takes many, as on a long thin graph
            with such weights, try a larger ``scaling.max_iterations``.
    """
