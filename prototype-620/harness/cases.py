# ruff: noqa: E401, E402, E702
"""The #606/#618 workload's matrices, by name: CASES[name] = (make, calls per run)."""

import numpy as np, scipy.sparse as sp


def banded(n, half, blocks=1):
    offs = [k for k in range(-half, half + 1) if k]
    A = sp.diags([-np.ones(n - abs(k)) for k in offs], offs, format="csr")
    if blocks > 1:
        A = sp.block_diag([A] * blocks, format="csr")
    d = -np.asarray(A.sum(axis=1)).ravel() + 1e-3
    return (A + sp.diags(d)).tocsr()


def signed(n, half):
    offs = [k for k in range(-half, half + 1) if k]
    A = sp.diags(
        [np.where(np.arange(n - abs(k)) % 7 == 0, 1.0, -1.0) for k in offs],
        offs,
        format="csr",
    )
    d = np.asarray(abs(A).sum(axis=1)).ravel() + 1e-3
    return (A + sp.diags(d)).tocsr()


def ba(n, m, seed=0):
    rng = np.random.default_rng(seed)
    rows, cols, targets, repeated = [], [], list(range(m)), []
    for v in range(m, n):
        picks = set()
        while len(picks) < m:
            picks.add(
                repeated[rng.integers(len(repeated))]
                if repeated
                else targets[rng.integers(len(targets))]
            )
        for u in picks:
            rows.append(v)
            cols.append(u)
        repeated.extend(picks)
        repeated.extend([v] * m)
    W = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    W = (W + W.T).tocsr()
    W.data[:] = 1.0
    d = np.asarray(W.sum(axis=1)).ravel() + 1e-3
    return (sp.diags(d) - W).tocsr()


CASES = {
    "small-2k": (lambda: banded(2_000, 6), 200),  # below the 32768-entry threshold
    "banded-160k": (lambda: banded(160_000, 6), 1),
    "banded-2M": (lambda: banded(2_000_000, 6), 1),
    "blocks-64k-of-8": (lambda: banded(8, 3, 65_536), 1),
    "blocks-256k-of-4": (lambda: banded(4, 3, 262_144), 1),
    "ba-100k": (lambda: ba(100_000, 5), 1),  # hard case: power-law graph
    "signed-1M": (lambda: signed(1_000_000, 6), 1),
}
