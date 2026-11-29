sha: 6c931dca

Design guard on `git diff 359dcee7..6c931dca -- crates/`, run once on the whole prototype.

Duplicated logic or a second home for a fact
1. own — `preconditioned` (perron.rs:352-449) is a third inline CG loop beside `solve` and `Cg::step`; its preconditioner is a local closure neither can take (design/linear-operator).
2. own — a second probe-stride rule (perron.rs:431) beside `solve`'s documented `k/8` stride, unexplained.
3. own — `clamped_complement` and `clamped_factor` duplicate scales, the `|a| s_i s_j` walk, row sums and the reduce-factor-trace tail; only the output format differs.
4. own — a second place choosing whole vs kept system (perron.rs:359-370, normalized.rs `whole()`) beside `Normalized::shifted`; `PROBE_SCALING=whole` makes them disagree.
5. own — `√d = 1/inv_sqrt` twice, peak normalisation twice more beside its existing copies.
6. own — f64 detected by comparing epsilons; `seal::Real::SCALAR` already records it.
7. own — `a.to_f64()?` where `widen` exists; adds an impossible `None` path.
8. own — `threads` stored on `InverseIteration` and in `Normalized`: two homes for one budget.
9. own — `start`'s identity scales reported as `ScaleVector::PerronVector`, not `Identity`, so `R = I` is banded two ways; the row test before `relax` already decides the identity's dominance.

A parameter ignored; a bound for a type
10. own — nested reduces use `ScalingPolicy::default()`, dropping the caller's tolerance and budget.
11. own — a surplus (width-1) column padded to width 2 with a `0.0` partner on vertex 0; whether stored zeros join components in the nested reduce is unchecked.
12. own — `as u32` indices and `u32` ptrs for any `I: Index`.

Budgets and invariants
13. own — a PCG step counts as one iteration like a matvec; factors and nested reduces are uncharged, so `max_iterations` no longer bounds the work (up to ~64 factors a block).
14. own — the crate's public reduce called inside `relax` can re-enter `relax`; recursion is off only because K's rounding sits under the default tolerance; nested rounds add into the probe counters.
15. own — `max_iterations` doubles as the plain cap and is restored after; every phase relies on the restore.
16. own — triplets (24 B/entry), CSR copy, nested blocks and K's factor live during reduce with the block's own `Normalized`: reduce peak reaches the factor's.
17. own — `start` adds one uncounted `Bracket::of` per relaxed block whichever start wins.

Names that mean two things
18. own — `unit` holds `√d` under `start`; the doc "From `y = 1`" is then false.
19. own — the comment "in place of the first solve and the approach" contradicts the gated control flow.
20. own — "rounds" mixes plain matvecs and PCG steps (each with a factor apply).
21. own — `whole` is an undocumented third `PROBE_SCALING` word.

Constants without a measurement
22. own — `INNER = 32`, never varied.
23. own — `PROBE_PLAIN` default 16 without the measurement (loop16/loop32 came later).
24. own — flush below `MIN_POSITIVE/ε`, no reason given.
25. own — probe stride `k < 8 || k % 4 == 3`, no reason given.

Departures from the wiki and settled design
26. own — the loop's factor is built inside scaling, dropped, and the block refactored; design/setup-once-solve-many: build inside the first solve that needs it, then keep. K (`Y(αI−N)Y` at `α = 1 + tol/2`, clamped under the last scales) differs from the reduced M; keeping it needs that difference recorded.
27. own — `std::env::var_os` and `Instant::now()` on every relaxed block, outer step and nested factor take the process-wide env lock across parallel blocks: the probe serialises part of what it measures, most on many-block inputs (the Grams).
28. own — thread invariance of the new path rests on `apply` and the nested reduces' guarantees; no test pins it.
29. existing — reduction/gram.rs:37-41 calls `relax` inside parallel `extract_then`, beside `nulls` kept serial against re-entry; the loop's nested Gram reduce now runs inside a block task.

Trades
30. own — memory for speed: K and its factor held during reduce (see 16), unstated.
31. own — full public `Complement::reduce_onto` each outer step instead of factoring K directly, unstated.
32. own — f64-only loop: two scaling paths with different budgets and cost models (see 13).
