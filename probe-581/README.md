# probe-581

Harness for #581: one within pair block replayed as within factors it, then applied, by `crates/approx-chol/examples/subst_probe.rs`; within's own solve per arm.

- Blocks: within main a0cbb577 with a `PROBE_DUMP_DIR` hook in `precond/schwarz/pairs.rs` (each pair block as #561's `ACDUMP01`), built against this branch by path (`clamps()` read as `components().filter_map(clamp)`), run once with `run_one.py <panel> OL`. Panels: within's `benchmarks.suites.akm_slopes` `sorting=1e4`, `near_shared_year`, 1M / 4M / 16M rows (`make_scaled.py` from within's probe-614). The measured block is the largest, `t0c1_t1c1_k1` (worker slope × firm slope complemented onto firms, a Gremban cover): 2.6M / 13.9M / 69.0M entries of `L`.
- Arms by `PROBE_SUBST` in one binary: `serial` (main's substitute), `dep` (dependency-counted), `level` (level-scheduled). `PROBE_FORCE=1` lets an arm run on one task; `PROBE_CHUNK` (default 8), `PROBE_WIDE` (64), `PROBE_PAR_MIN` (65,536 entries), `PROBE_SIM`, `PROBE_LEVELS`, `PROBE_FWD_SERIAL`, `PROBE_FWD_LANES` are diagnostics.
- `campaign_apply.py`: interleaved, rotated; 5 runs at 1M, 3 at 4M / 16M; each run's `apply_ms` the median of 21 applies after a first (which builds the transposed copy). `apply.jsonl`, `runs.log` (bench.py: load, instructions, peak per run).
- `campaign_within.py`: within's solve (`OL`, 4 threads) per arm; `within.jsonl`, `runs-within.log`.
