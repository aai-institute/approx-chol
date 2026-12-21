# probe-623-within

Harness for #623: within's panels and raw blocks under #568's shifted scaling (PR #568 head 21c27489, base 359dcee7) at several shifts. #563's harness (`probe-563/` on `prototype/563-shifted-scaling`) reused, changed only where this code or the shared machine needs it.

- `relax` (`src/sgdd/scaling.rs`): `PROBE_SHIFT=<f64>` replaces the policy's shift (within passes the default, shift 0); `PROBE_SIZE_RULE=C` caps it at `C / n`, `n` the block's vertex count (as `prototype/623-shifted` 1ed94b3d). The shift is then floored at `2·band` as before.
- Rounds: `approx_chol::probe_rounds()`, the inverse iteration's CG steps, counted once per block (a shifted solve that reaches its goal counts there; one that falls back counts in `run`).
- `scaling_probe`: #563's example without its own near-null correction, since #568's factor applies it; prints `shift` from `PROBE_SHIFT`.
- Arms, one approx-chol build, set by env: `settle` (`PROBE_SHIFT=0`), `s3e-5`, `s3e-6`, `s3e-7` (`PROBE_SHIFT=…`), `rule3` (`PROBE_SHIFT=3e-5 PROBE_SIZE_RULE=3`).
- 4 threads everywhere (shared 12-core Mac): `run.py` defaults to `4`, `within_run.py` sets `PROBE_THREADS=4` (run_one.py's default is 8). Every run waits for load < `LOAD_MAX` (6).
- `build_within.sh <label> <commit>`: within f4e6d713 against that commit by a path patch, with `within-dump.patch` built in (it writes only under `PROBE_DUMP_DIR`).
- Blocks: `PROBE_BASIS=extra PROBE_COARSE=climb PROBE_DUMP_DIR=… run_one.py <panel> OL`, once per panel.
- `summary.py` / `within_summary.py`: per-build tables; `pivot.py`: one table per side, arms as columns, settle the base.
