sha: 5987424d

Design guard's second read, `git diff 359dcee7..5987424d -- crates/` plus `within-near-null.patch`; paths relative to crates/approx-chol/. Earlier read: design-guard.md (8b4e8c2d).

Duplicated logic, a second home for a fact
1. own — `F1` kept three times: the congruence, `Clamp::near_null_vector` (whole block, for the factor's life), `Clamped::scales`; the probe and within read different copies.
2. own — the correction `x += c (F1)(F1)ᵀ r` written twice, in the probe and in within's patch; `ApproxInverse::apply` does not apply it.
3. own — the shifted `settle` branch ignores `band()`'s compensated `(ones, trace)` and forms `1ᵀM1 = shifted − raise` from two uncompensated sums; on exactly singular blocks (rings) rounding decides `c`, filtered only by `> 0` and finiteness (wiki floating-point/compensated-summation).
4. own — `c` uses residues before `max(0)` clips them: its `1ᵀM̃1` differs from the grounding handed to the factor where a row is clipped.
5. own — `path` repeats `shifted`'s first solve; `PROBE_ROUNDS` added in three places (earlier #3, grown).
6. own — `preconditioned` adds a CG loop with its own guards and stride, and a second whole-or-kept choice; within's correction is one more preconditioner against a closure.
7. own — `clamped_factor` / `clamped_complement` rebuild the block through the public entry and reduce it again (#561's copies).
8. own — `OwnedCsr::times` duplicates `matvec` (earlier #4).
9. own — the probe's `scaled_ring` copy and recurrence-only PCG stop (earlier #5).

Parameters ignored, fields that carry nothing
10. own — `ScaleVector::Shifted::violation` always 0, overwritten by ε (earlier #7).
11. own — the path's nested reduces under `ScalingPolicy::default()` and `Config::default()`.
12. own — `preconditioned`'s doc says `√d / max √d`, the code solves against ones; `sqrt_d`, `_whole_b` dropped; the only α named `first`; `if !false`.
13. own — `PROBE_OUTER` counts under `path` only; its doc line still sits on `probe_scaling` (earlier #6, in part).

Budgets and invariants
14. own — with `PROBE_NEAR_NULL`, the operator the solves measure is `B + c(F1)(F1)ᵀ`, held together across repositories by within slicing the tail of `F1`; the glossary's `B` targets `A_r⁻¹`.
15. own — under `path`, rounds no longer measure Q1 / Q4: each outer step's nested reduce and factor are uncounted, and nested rounds add into the global counter.
16. own — the nested reduce re-reads `PROBE_SCALING` and could enter `shift`/`path`; only `K` built dominant prevents it; nested work inside a block task (tension systems/relax-inside-parallel-extraction).
17. own — frustrated shifted blocks go through `Folded::frustrated` and never reach `block.shifted`: no clamp, no `c` (earlier #11, extended).
18. own — uncompensated grounds, refutation at `1 + max(tol, band)` against `1 + ε/2` (and `1 + ε₀/2`), fallback inheriting state, `PerronVector`'s band reused (earlier #8, #9, #10, #12).
19. own — public surface: `Clamped` loses `Copy`, gains an `Rc` (`!Send`/`!Sync`); `Clamp` gains two pub fields (in `PartialEq`); `Clamped::near_null` new; `public-api.txt` still lists `Copy`, so `pixi run public-api --check` fails (earlier #17, extended).
20. own — `near_null`, `near_null_vector` `skip_serializing`: a serde round trip drops the correction.
21. own — env reads on every relaxed block in `new`, `shifted`, `path`, `preconditioned`, `clamped_*` (earlier #16).

Settled design and the glossary
22. own — the raise now shows as a clamp of ε (earlier #13 in part), but `Clamp::violation` is documented as a violation clamped away, and `Certified` still carries dominance of `(1+ε)I − N` (earlier #14).
23. own — exactly singular blocks grounded at ε with no gauge (earlier #15); the correction stands in for floating there and depends on 3.

Names
24. own — "shifted" names five things, "raised" three (earlier #19, #21, grown).
25. own — `near_null` is the scalar `c`, `near_null_vector` is `F1`, not a null vector (glossary: `z = DS1` of a floating block).
26. own — `unit` holds `√d` under `start`; `preconditioned`'s doc and code disagree (earlier #20).

Constants without a measurement
27. own — `PROBE_EPS0` defaults to 1e-5 but the campaign ran at 1e-4; b's 3e-5 has no stated measurement.
28. own — `INNER = 32`, the stride, the flush floor, the trace thresholds; `START_MAX = 1e-2` rests on one block showing a looser clamp is slower, not where the threshold sits (earlier #22, #23).

Existing code the change runs into
29. existing — design/cg-loops-without-a-preconditioner-seam: the path needed PCG and reused neither `solve` nor `Cg`.
30. existing — design/scaling-cannot-reach-the-factor: the path builds a factor each outer step, drops it, and the block is factored again (wiki design/setup-once-solve-many).

Trades
31. own — a: fewer rounds and faster reduce on within's blocks for reduce peak 1,192–2,139 B/vertex (against 160–579), slower rings (400k 3.10 → 3.93 s at 1 thread), within end peak +6–9%; tension 30's design would keep both.
32. own — b / b4: a larger shift for solver iterations; approx-chol's PCG breaks "no more than main's" (weighted 23 → 25 / 33, ring 400k 24 → 26); a keeps the iterations at 31's cost.
33. own — the correction lives with the callers: within stores vertex lists and an `F1` copy and allocates on every `solve_local`; reading `c`, `F1` from the factor at apply would keep both.
34. own — `F1` stored in `Clamp` for the factor's life, a lookup the congruence already answers.
35. own — `start`'s identity bracket on every relaxed block, tiny ones included; `shifted` and `path` clone `best` before dropping the iteration (earlier #25, #26).

Earlier findings at this head: resolved in part #6, #13, #24; open and grown #3, #5, #16, #17, #18, #19, #21, #23; open #1, #2, #4, #7–#12, #14, #15, #20, #22, #25, #26.
