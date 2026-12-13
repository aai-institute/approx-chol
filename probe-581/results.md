# #581 results

approx-chol `prototype/581-parallel-substitution` (65c04ac6 timed; the next commit adds the reach trace), within main a0cbb577 + `within-probe.patch`, release, M2 Max, 4-thread pools, interleaved and rotated. Load 6–17 from other sessions (`runs.log`, `runs-within.log`). Every checksum identical across arms and thread counts.

## One apply of the largest block (`t0c1_t1c1_k1`, a Gremban cover), `subst_probe`, median of 21 applies per run

| rows | entries | threads | serial ms | dep ms | level ms | dep copy (first apply) |
|---|---|---|---|---|---|---|
| 1M | 2.6M | 1 | 4.06 [3.72–4.16] | 4.61 [4.50–5.01] | 11.53 [8.54–12.58] | 34 MB, +18 ms |
| 1M | 2.6M | 4 | 4.00 [3.97–4.16] | 6.24 [4.21–8.23] | 10.11 [7.71–13.95] | |
| 4M | 13.9M | 1 | 26.87 [24.18–27.85] | 27.53 [26.33–27.54] | 66.56 [54.52–68.13] | 174 MB, +112 ms |
| 4M | 13.9M | 4 | 25.24 [24.75–25.93] | 27.26 [23.26–33.46] | 32.34 [30.27–50.22] | |
| 16M | 69.0M | 1 | 133.90 [133.40–141.62] | 144.22 [132.21–156.17] | 301.00 [286.93–350.99] | 862 MB, +672 ms |
| 16M | 69.0M | 4 | 134.05 [132.60–135.25] | 106.56 [101.89–111.57] | 176.04 [161.68–202.75] | |

5 runs at 1M, 3 at 4M / 16M. One-thread rows ran the arm on one task (`PROBE_FORCE`).

## within's solve (`OL`, 4 threads), `campaign_within.py`

With within's own local budget every factor reaches the substitution on one task (`[reach581] tasks=1`), so `serial` and `dep` time the same code (`within-onebudget.jsonl`). `+all` hands every local solve every thread (`PROBE_LOCAL_ALL`), which the large factors then reach (`tasks=4`).

| rows | iterations | serial s | serial+all s | dep+all s |
|---|---|---|---|---|
| 1M | 387 | 3.82 [3.70–3.99] | 3.84 [3.70–3.98] | 4.66 [4.49–4.86] |
| 4M | 331 | 17.54 [17.09–18.96] | 17.64 [17.57–17.81] | 18.77 [18.43–19.12] |
| 16M | 349 | 111.87 [103.68–113.00] | 110.72 [103.82–115.90] | 113.50 [108.17–115.29] |

5 runs at 1M, 3 at 4M / 16M. End RSS at 16M 11.6 / 11.2 / 11.2 GB.

## Diagnostics (4M block, single runs)

- One task, dep: per-entry Acquire flag checks 43 ms / 452M instructions; no checks 24.9 ms / 202M (serial 24.3 ms / 273M); forward in 4 lanes, no checks, 22.5 ms / 178M (other bits). Per-step chunk watermark: 25.5 ms / 205M.
- Claim size at 4 threads: 1 step 68–73 ms, 2: 43–48, 4: 29–35, 8: 23–45, 32: 22–25, 128: 27, 512: 32.
- Schedule simulation (`PROBE_SIM`, a step costing entries + 2): forward work/critical path 6.0 (1M) / 7.3 (4M), backward 33.4 / 49.8; the watermark's speedup at 4 tasks 2.64 / 2.86 at chunk 1, 2.10 / 2.29 at 8, 1.45 / 1.58 at 32.
- Level arm: 242 / 315 shared levels at width 64 (forward / backward), 11 / 28 at 4096; 36–55 ms at every width and chunk; one task 60 ms (level-ordered steps lose the factor's streaming order).
