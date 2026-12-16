# ruff: noqa: E401, E402, E702
"""Writes each case's CSR for the Rust harness: u64 n, nnz, calls; u32 indptr, u32 indices; f64 data; f64 b."""

import sys, numpy as np

sys.path.insert(0, sys.argv[1])
from cases import CASES

for name, (make, calls) in CASES.items():
    A = make()
    A.sort_indices()
    b = np.random.default_rng(1).standard_normal(A.shape[0])
    with open(f"{sys.argv[2]}/{name}.bin", "wb") as fh:
        np.array([A.shape[0], A.nnz, calls], dtype="<u8").tofile(fh)
        A.indptr.astype("<u4").tofile(fh)
        A.indices.astype("<u4").tofile(fh)
        A.data.astype("<f8").tofile(fh)
        b.astype("<f8").tofile(fh)
    print(name, A.shape[0], A.nnz, file=sys.stderr)
