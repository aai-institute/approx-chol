# probe-561

Harness for #563: each case reduced (the scaling) then factored, timed and peaked per phase, by `crates/approx-chol/examples/scaling_probe.rs`.

- Within's blocks: `within-dump.patch` on within f4e6d713 (`PROBE_DUMP_DIR`) writes each `PROBE_BASIS=extra` raw block; panels from within's `probe-614/make_scaled.py` / `make_cells.py`, run once with `PROBE_BASIS=extra PROBE_COARSE=climb PROBE_DUMP_DIR=… run_one.py <panel> OL`. Every panel gives one complement block (`t0c1_t1c1_k1.bin`).
- `run.py`: interleaved, rotated runs of every build under numfaber's bench lock; `summary.py`: the table.
- Rounds come from `approx_chol::probe_rounds()`; the clamp counts are the clamps by outcome (an unclamped block is dominant, so certified).
- `scaling_probe` also solves each block by PCG with its factor (`b = A r`, to `1e-8` relative): approx-chol's own downstream measure.
- Within's solves: `build_within.sh <label> <approx-chol commit>` builds within f4e6d713 (#614's branch) against that commit by a path patch into `venv-<label>` under `$SCRATCH`; `within_run.py` runs `run_one.py <panel> OL` with `PROBE_BASIS=extra PROBE_COARSE=climb`, interleaved under the bench lock; `within_summary.py` the table. Panels from within's `make_scaled.py` / `make_cells.py`, list them with `/bin/ls -1` (the shell's `ls` is aliased).
