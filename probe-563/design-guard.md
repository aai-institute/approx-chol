sha: 8b4e8c2d

Design guard on `git diff 359dcee7..8b4e8c2d -- crates/`, run once on the whole prototype. Paths relative to crates/approx-chol/.

Duplicated logic, a second home for a fact
1. own — `PROBE_EPS` and `ScalingPolicy::tolerance` both hold the caller's accuracy; the shifted path takes ε from the environment but refutation, patience and `dominates` from the tolerance.
2. own — ε in two places: the diagonal raised by `1 + ε` (reduction.rs), then `d·ε/(1+ε)` rebuilt for Gram residues; `Surplus::raised()` exists only to undo where the raise was put.
3. own — `InverseIteration::shifted` copies `run`'s first solve with another α and goal, and its peak normalisation; `PROBE_ROUNDS` incremented in two places.
4. own — `OwnedCsr::times` duplicates `OwnedCsr::matvec`.
5. own — the probe copies `scaled_ring` from benches/reduce.rs and adds a fourth PCG beside tests/integration/common/pcg.rs and two examples'; its stop test reads only the recurrence residual.

Parameters ignored, fields that carry nothing
6. own — `PROBE_OUTER` never incremented; the "outer" column is always 0; its doc line sits on `probe_scaling`.
7. own — `ScaleVector::Shifted::violation` is always 0.
8. own — refutation in `shifted` uses `1 + max(tolerance, band)` while the goal is `1 + ε/2`: for ε/2 > tolerance, blocks with ρ in (1 + tol, 1 + ε/2) are refuted and handed back though `(1+ε)I − N` would be dominant.

Budgets and invariants
9. own — the fallback to `run()` inherits `shifted`'s iterations, best, raised floor and patience: not main's iteration.
10. own — shifted grounds from uncompensated `d − Σ|m_ij|`, bypassing `RowSurplus::grounds`' compensated fallback (#269; wiki floating-point/compensated-summation); safe only while ε/2 ≫ k_i ε_mach, unchecked.
11. own — a frustrated block with a `Shifted` vector goes through `Folded::frustrated`, which keeps only rows past `row_band`; the ε raise is dropped there for small `m_ii`.
12. own — `Shifted` reuses `PerronVector`'s row band, documented for a settled vector; the shifted `y` is never settled.

Settled design and the glossary
13. own — the ε raise perturbs `A` by `ε·diag(A)` yet reports Certified with violation 0; `clamps()` cannot show it (glossary: the clamp is the least diagonal, the reduction exact).
14. own — `ScalingOutcome::Certified` gains a fourth proof, dominance of `(1+ε)I − N`, which is not dominance of `A`.
15. own — exactly singular blocks grounded at ε, not floated: `B` is `(A + ε diag A)⁻¹` with no gauge, outside the design notes.
16. own — `PROBE_TRACE` read once per relaxed block, including 8.8k–33k tiny components (overlay benchmarks/scaling-rounds-unobservable).
17. own — `probe_rounds` / `probe_outer` added `pub` (`#[doc(hidden)]`), a public-surface change the Shortcuts do not cover.
18. existing — design/cg-loops-without-a-preconditioner-seam: `shifted` adds a third goal to `solve` with no seam; the probe's PCG is one more loop against a closure.

Names
19. own — "Shifted" names `normalized::Shifted`, `Normalized::shifted`, `InverseIteration::shifted` and `ScaleVector::Shifted`; `Bracket::shift` is a Noda shift.
20. own — `unit` holds `√d` under `start`; `run` keeps a real ones vector as its first right-hand side even when `best` started from `√d`.
21. own — "raised" means a diagonal times `1+ε`, a test helper's off-diagonals times `1+η`, and a raised floor.

Constants without a measurement
22. own — `top = 1 + ε/2`, the half taken from main's `1 + tol/2` though the goal here is the top itself.
23. own — `PROBE_EPS` default 1e-9 is the tolerance's; the trace threshold `n > 10_000` is unexplained.

Trades
24. own — exactness of the reduction given up for rounds (sorted 368 → 222 at 1e-7, 83 at 1e-5); #562 names a design that may keep both, a path of shifts each preconditioning the next (AJSS Alg. 1–2): the prototype takes one shift.
25. own — `start` adds a product with `N` and a vector to every relaxed block, the tiny components included.
26. own — `shifted` clones `best`'s vector though the iteration is dropped right after.
