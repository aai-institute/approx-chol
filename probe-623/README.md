# probe-623

Harness for #623, on the shifted-scaling port (`prototype/623-shifted`).

- `crates/approx-chol/examples/polish_probe.rs`: a scaled grid or ring (`PROBE_GRAPH=ring`) reduced, factored and solved by PCG; one JSON line. Env hooks in the library: `PROBE_TRACE` (steps per phase), `PROBE_RITZ` (Lanczos Ritz values of a solve), `PROBE_SIZE_RULE=C` (shift capped at `C/n`), `PROBE_SECOND=1` (one more shifted solve), `PROBE_SETTLED_Y=1` (the settled `y` under a shift).
- `crates/approx-chol/examples/form_probe.rs`: #591's hard-case panels on today's API, `PROBE_SHIFT`.
- `guard/`: interleaved, rotated runs through numfaber's `bench.py`, arms main / s3e-5 / s3e-6 / s3e-7 / rule3, default budget 2048, 4 threads, median of 5. Main is a scratch copy of ed8a2fda with the same probe.
- `guard-r2/`: main against `rule3-2nd` (`PROBE_SHIFT`-free: shift 3e-5, `PROBE_SIZE_RULE=3`, `PROBE_SECOND=1`); `compare.md` from `compare.py`.
