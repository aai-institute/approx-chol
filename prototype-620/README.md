# Prototype #620: a Rust caller's progress closure

Base: main 9f390de9. Head: f926c26b (approx-chol) on inflight 0ed1ef3 (`prototype/620-tally`). 4 threads, release (fat LTO), Apple M-series, macOS, 5 interleaved runs per arm and case.

- `harness/cases.py`: the #606/#618 workload. `write_data.py` writes each case's CSR for the Rust harness.
- `harness/rs-src/main.rs`: one case and one Rust arm per process. Arms: `base` (main, `Control::default`), `none` (head, `Control::default`), `noop` (head, `factorize_progress(n).on_progress(|_, _| {})`), `count` (head, asserts that `done` grows and ends at `(2n, 2n)`). Built twice, from `Cargo.rs-base.toml` and `Cargo.rs-head.toml`.
- `harness/run.py`: one case and one Python arm per process. Arms: `basenoop` (main wheel, no-op `progress=`), `noop` (head wheel).
- `harness/campaign.sh`: interleaves every arm per case and run through `scripts/bench.py`.
- Tables: `results/*-vs-*.md` from `scripts/compare.py`. Python calls and longest gap per run are in `results/stderr.log`; the count arm's calls are in `results/rs-count.jsonl` and the README's numbers.

- `results-land/`: main against the land head (approx-chol land/620-2-progress at 9b03c4f6 on inflight db09c83), arms `basenoop`/`landnoop` (Python) and `base`/`none`/`noop` (Rust).
- `results-pr1/`: main against main built on the inflight PR alone (land/620-1-tally), Python no-op callback.
- `results-main/`: main before the stack (9f390de9, inflight 0.7.2) against main after #621 (3a336b8f, inflight 0.7.3 from crates.io).
