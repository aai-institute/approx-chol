# Prototype #723: a lower build peak for large approximate factors

Main is e16ebbd2, the candidate this branch. M2 Max, release, `f64`; other work ran beside it (load 6–20 on 12 cores), so every time is a ratio of runs made in turn, in alternating order. Ratios below 1 are faster than main.

**Memory held** is the process's peak footprint with `MallocLargeCache=0`, which makes macOS hand freed pages back at once, as Linux does for large buffers. Without it the footprint keeps counting freed buffers; the counted heap, on the other hand, includes reserved pages nothing ever touched.

## Graphs

`cargo run --release -p approx-chol --example factor_probe <case>`, MB held (input included), build in ms. Medians of 8 rounds with seeds 0–7, quartiles of the ratio in brackets.

| graph | copies | threads | held | | build | ratio | instructions | PCG iterations |
|---|---|---|---|---|---|---|---|---|
| 2D grid, 100² | 1 | 1 | 3.85 → 3.7 | -4% | 2.17 → 2.13 | 0.98 (0.97–1.00) | 1.00 | 30 → 30 |
| 2D grid, 250² | 1 | 1 | 14.9 → 13.3 | -11% | 15 → 15.2 | 1.01 (1.00–1.01) | 1.01 | 35 → 35 |
| 2D grid, 700² | 1 | 1 | 131 → 106 | -19% | 157 → 155 | 1.00 (0.97–1.02) | 1.03 | 40.5 → 40.5 |
| 3D grid, 20³ | 1 | 1 | 4.08 → 4.28 | +5% | 3.21 → 3.21 | 0.99 (0.99–1.02) | 0.97 | 24 → 24 |
| 3D grid, 45³ | 1 | 1 | 30.4 → 23.8 | -22% | 52.7 → 50.6 | 0.95 (0.94–1.05) | 0.99 | 27 → 27 |
| power law (Barabási–Albert), 100k | 1 | 1 | 48.6 → 37 | -24% | 145 → 131 | 0.90 (0.87–0.93) | 1.00 | 15 → 15 |
| random, degree 10, 100k | 1 | 1 | 58.1 → 54.3 | -7% | 260 → 242 | 0.93 (0.90–0.99) | 0.98 | 17 → 17 |
| random, degree 100, 20k | 1 | 1 | 122 → 86.1 | -29% | 327 → 302 | 0.89 (0.84–0.93) | 0.97 | 11 → 11 |
| worker–firm, uniform | 1 | 1 | 105 → 89.5 | -15% | 289 → 251 | 0.87 (0.87–0.89) | 0.97 | 13 → 13 |
| worker–firm, round robin | 1 | 1 | 59.9 → 59.9 | +0% | 29.4 → 29 | 0.98 (0.95–1.02) | 1.00 | 1 → 1 |
| worker–firm, signed slope | 1 | 1 | 160 → 115 | -28% | 429 → 377 | 0.85 (0.81–0.85) | 0.99 | 8 → 8 |
| worker–firm, Zipf firm sizes | 1 | 1 | 30.2 → 30 | -1% | 8.77 → 8.12 | 0.97 (0.96–0.97) | 0.99 | 22 → 22 |
| worker–firm, mobility | 1 | 1 | 30.6 → 30.6 | +0% | 11.5 → 11.1 | 0.97 (0.96–0.97) | 1.00 | 18 → 18 |
| worker–firm, mobility over 20 years | 1 | 1 | 33.4 → 33.4 | -0% | 25.4 → 22 | 0.87 (0.86–0.88) | 0.99 | 11 → 11 |
| two worker–firm blocks, weakly joined | 1 | 1 | 113 → 83.1 | -27% | 306 → 304 | 1.00 (0.98–1.01) | 0.99 | 12 → 12 |
| worker–firm ring (difficult) | 1 | 1 | 55.9 → 55.9 | +0% | 39.2 → 20.8 | 0.53 (0.51–0.54) | 1.03 | 19.5 → 20.5 |
| 2D grid, 100² | 2 | 1 | 4.37 → 4.01 | -8% | 4.18 → 3.79 | 0.95 (0.90–0.95) | 0.94 | 22 → 21 |
| 2D grid, 250² | 2 | 1 | 19.4 → 15.5 | -20% | 27.3 → 27.2 | 0.98 (0.96–1.03) | 0.94 | 23 → 23.5 |
| 2D grid, 700² | 2 | 1 | 158 → 132 | -17% | 319 → 305 | 0.96 (0.94–0.97) | 0.95 | 25 → 25 |
| 3D grid, 45³ | 2 | 1 | 37.5 → 32.4 | -14% | 114 → 99.9 | 0.88 (0.82–0.92) | 0.89 | 19 → 19 |
| power law (Barabási–Albert), 100k | 2 | 1 | 74.3 → 52.3 | -30% | 269 → 248 | 0.92 (0.84–1.00) | 0.90 | 12 → 12 |
| random, degree 10, 100k | 2 | 1 | 111 → 96.4 | -13% | 557 → 486 | 0.88 (0.87–0.90) | 0.88 | 14 → 14 |
| random, degree 100, 20k | 2 | 1 | 216 → 150 | -31% | 739 → 615 | 0.85 (0.84–0.86) | 0.89 | 10 → 10 |
| worker–firm, uniform | 2 | 1 | 254 → 153 | -40% | 966 → 839 | 0.88 (0.87–0.89) | 0.90 | 11 → 11 |
| worker–firm, signed slope | 2 | 1 | 369 → 241 | -35% | 1068 → 1037 | 0.97 (0.90–1.01) | 0.95 | 7 → 7 |
| worker–firm, Zipf firm sizes | 2 | 1 | 30.2 → 30 | -1% | 8 → 7.74 | 0.98 (0.97–0.99) | 0.99 | 18 → 17 |
| worker–firm, mobility | 2 | 1 | 30.6 → 30.6 | +0% | 12.5 → 12.3 | 0.98 (0.97–0.99) | 0.98 | 15 → 15 |
| worker–firm, mobility over 20 years | 2 | 1 | 36.8 → 35.8 | -3% | 35.4 → 33.8 | 0.95 (0.95–0.96) | 0.95 | 9 → 9 |
| two worker–firm blocks, weakly joined | 2 | 1 | 206 → 140 | -32% | 652 → 577 | 0.88 (0.88–0.90) | 0.90 | 10 → 10 |
| worker–firm ring (difficult) | 2 | 1 | 69.2 → 69.2 | +0% | 31.6 → 31.3 | 0.99 (0.99–1.00) | 1.02 | 16 → 16 |
| two worker–firm blocks, weakly joined | 2 | 3 | 206 → 140 | -32% | 740 → 687 | 0.93 (0.90–0.95) | 0.90 | 10 → 10 |
| worker–firm ring (difficult) | 2 | 3 | 69.6 → 69.7 | +0% | 26.9 → 24.7 | 0.96 (0.92–1.07) | 1.02 | 16 → 16 |
| worker–firm, mobility over 20 years | 2 | 4 | 37.1 → 36.1 | -3% | 24.5 → 23.3 | 0.96 (0.95–0.96) | 0.95 | 9 → 9 |
| two worker–firm blocks, weakly joined | 2 | 4 | 206 → 140 | -32% | 650 → 583 | 0.90 (0.89–0.90) | 0.90 | 10 → 10 |
| worker–firm ring (difficult) | 2 | 4 | 72.2 → 69.7 | -3% | 13.9 → 13.7 | 0.97 (0.97–0.99) | 1.02 | 16 → 16 |
| 2D grid, 250² | 8 | 1 | 30.3 → 23.2 | -24% | 57.6 → 57.3 | 0.99 (0.99–0.99) | 0.93 | 13 → 13 |
| power law (Barabási–Albert), 100k | 8 | 1 | 219 → 135 | -38% | 697 → 689 | 0.99 (0.97–0.99) | 0.92 | 9 → 8.5 |
| worker–firm, Zipf firm sizes | 8 | 1 | 30 → 30 | +0% | 8.6 → 8.55 | 0.99 (0.99–1.00) | 0.99 | 11 → 11 |
| worker–firm, mobility | 8 | 1 | 30.6 → 30.6 | +0% | 17 → 16.6 | 0.97 (0.97–0.98) | 0.97 | 10 → 10 |
| worker–firm ring (difficult) | 8 | 1 | 85.5 → 85.5 | -0% | 82.2 → 81.7 | 1.00 (0.99–1.01) | 1.01 | 11 → 11 |

More seeds, mean difference in PCG iterations, candidate − main: none on any seed at one copy (10 seeds on eight graphs; on the ring +0.00 over 60). At 2 and 8 copies between −0.3 and +0.3 per graph, without a trend.

## Panels, through within

within 0.6.0 with its Schwarz preconditioner forced (two copies per edge), 4 threads, bytes per row, medians over 5 seeds, smallest and largest ratio in brackets. Where within's own choice is the diagonal alone, no factor is built and nothing here applies.

| panel | held | | counted peak | kept | setup s | ratio | instructions | solve s | LSMR iterations |
|---|---|---|---|---|---|---|---|---|---|
| 3 random effects, 1M rows | 497 → 333 | -33% | 628 → 490 | 257 → 257 | 0.81 → 0.73 | 0.90 (0.87–0.92) | 1.01 | 0.12 → 0.12 | 10 → 10 |
| 5 random effects, 1M rows | 529 → 351 | -34% | 576 → 416 | 236 → 236 | 0.90 → 0.69 | 0.85 (0.61–0.92) | 1.01 | 0.09 → 0.09 | 7 → 7 |
| 2 effects with slopes, 1.6M rows | 470 → 351 | -25% | 501 → 398 | 177 → 177 | 2.22 → 2.11 | 0.94 (0.76–1.41) | 1.00 | 23.72 → 25.04 | 930 → 927 |
| 2 effects with slopes, 1.1M rows | 506 → 390 | -23% | 574 → 484 | 202 → 202 | 1.61 → 1.34 | 0.88 (0.75–0.91) | 1.00 | 20.01 → 19.20 | 1026 → 1033 |
| 3 effects, two with slopes (a), 1M rows | 316 → 253 | -20% | 356 → 264 | 144 → 144 | 0.76 → 0.76 | 0.96 (0.95–1.00) | 1.00 | 0.45 → 0.46 | 62 → 63 |
| 3 effects, two with slopes (b), 1M rows | 222 → 189 | -15% | 226 → 192 | 67 → 67 | 0.38 → 0.36 | 0.96 (0.91–0.98) | 0.97 | 0.17 → 0.18 | 30 → 31 |
| 2 effects with slopes, 1.0M rows | 271 → 204 | -25% | 277 → 206 | 131 → 131 | 0.62 → 0.59 | 0.97 (0.94–0.98) | 1.00 | 0.20 → 0.20 | 41 → 41 |
| 2 effects with slopes, weighted, 1.1M rows | 228 → 168 | -26% | 217 → 154 | 77 → 77 | 0.44 → 0.43 | 0.98 (0.98–0.99) | 0.99 | 0.04 → 0.04 | 8 → 8 |
| 3 effects, grid-like, 1M rows | 85 → 89 | +5% | 83 → 76 | 31 → 31 | 0.13 → 0.13 | 0.97 (0.89–1.06) | 1.01 | 0.06 → 0.06 | 16 → 16 |
| 3 effects, line-like, 1M rows | 67 → 69 | +3% | 54 → 54 | 13 → 13 | 0.04 → 0.05 | 1.04 (0.96–1.11) | 1.02 | 0.06 → 0.05 | 25 → 23 |

LSMR iterations over 60 more seeds: 29.52 → 29.75 (3 effects, slopes b; +0.23 ± 0.16), 62.08 → 62.17 (slopes a; +0.08 ± 0.35), 23.57 → 23.80 (line-like; +0.23 ± 0.31).

The grid-like panel's peak is not in the factor; on one thread it holds 69.5 → 66.7.

Setup of the two flat panels over 24 more rounds: line-like 1.02 (115 → 118 ms on one thread, 2% more instructions, a real if small cost), grid-like 0.94 on one thread and 0.93 on four.

## Directions 1 and 2, and both

One thread, one copy, 6 rounds; build ratio to main, and MB held.

| graph | 1: edges stored once | 2: tighter growth | both | this branch |
|---|---|---|---|---|
| 2D grid, 250² | 1.14, 14.9 → 15.2 | 0.98, 14.2 | 1.21, 15.0 | 0.95, 13.3 |
| 3D grid, 45³ | 1.13, 30.4 → 25.4 | 1.02, 28.5 | 1.19, 26.9 | 0.94, 23.8 |
| random, degree 10 | 1.01, 58.1 → 54.0 | 1.05, 54.0 | 1.08, 60.7 | 0.84, 54.3 |
| worker–firm, uniform | 0.96, 104.9 → 80.3 | 1.02, 94.6 | 0.95, 79.4 | 0.84, 89.5 |

## Direction 3: merging parallel edges late

A pass over every list at some of the cuts, MB held without → with it, one run each (first pass at a quarter of the edge ends, then each time the factor grew by half).

| graph | 1 copy | 2 copies | instructions |
|---|---|---|---|
| 2D grid, 250² | 11.2 → 13.8 | 16.0 → 15.1 | +8% |
| power law | 37.3 → 36.6 | 52.9 → 51.7 | +4–6% |
| random, degree 10 | 54.4 → 54.4 | 96.5 → 93.7 | +6–7% |
| worker–firm, uniform | 89.5 → 87.6 | 150.5 → 162.5 | +6% |
| worker–firm, signed slope | 114.8 → 114.8 | 237.3 → 209.7 | +2–3% |

## Also tried

- No mirrors, a list's dead edges dropped when it is next cleaned (24 bytes an edge instead of 32): 30–50% slower builds on most graphs, 2–10% less counted peak than chunks with mirrors.
