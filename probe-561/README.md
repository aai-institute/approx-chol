# probe-561

Harness for #561: each case reduced (the scaling) then factored, timed and peaked per phase, by `crates/approx-chol/examples/scaling_probe.rs`.

- Within's blocks: `within-dump.patch` on within f4e6d713 (`PROBE_DUMP_DIR`) writes each `PROBE_BASIS=extra` raw block; panels from within's `probe-614/make_scaled.py` / `make_cells.py`, run once with `PROBE_BASIS=extra PROBE_COARSE=climb PROBE_DUMP_DIR=… run_one.py <panel> OL`. Every panel gives one complement block (`t0c1_t1c1_k1.bin`).
- `run.py`: interleaved, rotated runs of every build under numfaber's bench lock; `summary.py`: the table.
- Rounds come from `approx_chol::probe_rounds()`; the clamp counts are the clamps by outcome (an unclamped block is dominant, so certified).
