# within side: within f4e6d713 + approx-chol 030747f3, run_one.py OL, PROBE_BASIS=extra PROBE_COARSE=climb PROBE_THREADS=4, interleaved and rotated, median of 5 (3 at 4M), no load gate (load 7.2–13.7)

| panel | metric | settle | s3e-5 | s3e-6 | s3e-7 | rule3 | rule3-2nd |
|---|---|---|---|---|---|---|---|
| akm_mobility0.05_near_shared_year_1000k_full | iterations | 52 | 52 | 53 | 53 | 53 | 53 |
| akm_mobility0.05_near_shared_year_1000k_full | solve s | 0.678 (0.670–0.713) | 0.572 (0.562–0.722) [0.84×] | 0.595 (0.590–0.817) [0.88×] | 0.629 (0.615–0.813) [0.93×] | 0.585 (0.554–0.699) [0.86×] | 0.638 (0.623–0.734) [0.94×] |
| akm_mobility0.05_near_shared_year_1000k_full | certified | True | True | True | True | True | True |
| akm_mobility0.05_near_shared_year_1000k_full | end peak MB | 298 | 320 | 308 | 296 | 315 | 313 |
| akm_mobility0.05_near_shared_year_4000k_full | iterations | 60 | 60 | 60 | 59 | 60 | 60 |
| akm_mobility0.05_near_shared_year_4000k_full | solve s | 2.952 (2.798–3.036) | 2.424 (2.291–2.485) [0.82×] | 2.583 (2.529–2.587) [0.88×] | 2.595 (2.580–2.620) [0.88×] | 2.477 (2.387–2.536) [0.84×] | 2.799 (2.648–2.819) [0.95×] |
| akm_mobility0.05_near_shared_year_4000k_full | certified | True | True | True | True | True | True |
| akm_mobility0.05_near_shared_year_4000k_full | end peak MB | 1082 | 1046 | 1065 | 1067 | 1047 | 1073 |
| akm_sorting1e4_independent_1000k | iterations | 40 | 40 | 40 | 40 | 40 | 40 |
| akm_sorting1e4_independent_1000k | solve s | 1.083 (1.051–1.096) | 1.029 (0.977–1.178) [0.95×] | 1.062 (0.976–1.196) [0.98×] | 1.023 (0.978–1.144) [0.94×] | 1.129 (1.024–1.220) [1.04×] | 1.075 (0.992–1.155) [0.99×] |
| akm_sorting1e4_independent_1000k | certified | True | True | True | True | True | True |
| akm_sorting1e4_independent_1000k | end peak MB | 692 | 687 | 680 | 700 | 693 | 691 |
| akm_sorting1e4_intercepts_1000k | iterations | 29 | 29 | 29 | 29 | 29 | 29 |
| akm_sorting1e4_intercepts_1000k | solve s | 0.318 (0.315–0.328) | 0.322 (0.320–0.391) [1.01×] | 0.329 (0.316–0.438) [1.03×] | 0.324 (0.318–0.361) [1.02×] | 0.322 (0.312–0.329) [1.01×] | 0.323 (0.315–0.329) [1.01×] |
| akm_sorting1e4_intercepts_1000k | certified | True | True | True | True | True | True |
| akm_sorting1e4_intercepts_1000k | end peak MB | 231 | 230 | 231 | 229 | 231 | 232 |
| akm_sorting1e4_near_shared_year_1000k | iterations | 104 | 113 | 108 | 106 | 110 | 109 |
| akm_sorting1e4_near_shared_year_1000k | solve s | 2.155 (2.104–2.383) | 2.077 (1.850–2.173) [0.96×] | 1.995 (1.866–2.107) [0.93×] | 1.984 (1.886–1.998) [0.92×] | 1.991 (1.823–2.050) [0.92×] | 2.046 (1.930–2.174) [0.95×] |
| akm_sorting1e4_near_shared_year_1000k | certified | True | True | True | True | True | True |
| akm_sorting1e4_near_shared_year_1000k | end peak MB | 751 | 795 | 758 | 746 | 787 | 766 |
| akm_sorting1e4_near_shared_year_1000k_weighted | iterations | 96 | 105 | 97 | 97 | 102 | 102 |
| akm_sorting1e4_near_shared_year_1000k_weighted | solve s | 2.385 (2.343–2.428) | 1.890 (1.791–1.939) [0.79×] | 1.844 (1.749–1.937) [0.77×] | 1.949 (1.898–2.150) [0.82×] | 1.847 (1.779–1.951) [0.77×] | 1.898 (1.785–2.000) [0.80×] |
| akm_sorting1e4_near_shared_year_1000k_weighted | certified | True | True | True | True | True | True |
| akm_sorting1e4_near_shared_year_1000k_weighted | end peak MB | 761 | 784 | 762 | 765 | 794 | 798 |
| akm_sorting1e4_shared_year_1000k_full | iterations | 72 | 72 | 72 | 72 | 72 | 72 |
| akm_sorting1e4_shared_year_1000k_full | solve s | 1.640 (1.489–1.660) | 1.555 (1.525–1.670) [0.95×] | 1.663 (1.459–1.747) [1.01×] | 1.652 (1.641–1.711) [1.01×] | 1.644 (1.566–1.682) [1.00×] | 1.748 (1.659–1.832) [1.07×] |
| akm_sorting1e4_shared_year_1000k_full | certified | True | True | True | True | True | True |
| akm_sorting1e4_shared_year_1000k_full | end peak MB | 797 | 760 | 783 | 800 | 788 | 784 |

## Per build (within_summary.py)

| panel | build | runs | solve s (median, min–max) | iterations | certified | end peak MB | x hashes |
|---|---|---|---|---|---|---|---|
| akm_mobility0.05_near_shared_year_1000k_full | rule3 | 5 | 0.585 (0.554–0.699) | 53 | True | 315 | c29b6481 |
| akm_mobility0.05_near_shared_year_1000k_full | rule3-2nd | 5 | 0.638 (0.623–0.734) | 53 | True | 313 | eff77896 |
| akm_mobility0.05_near_shared_year_1000k_full | s3e-5 | 5 | 0.572 (0.562–0.722) | 52 | True | 320 | ee6c0f28 |
| akm_mobility0.05_near_shared_year_1000k_full | s3e-6 | 5 | 0.595 (0.590–0.817) | 53 | True | 308 | ae9fb509 |
| akm_mobility0.05_near_shared_year_1000k_full | s3e-7 | 5 | 0.629 (0.615–0.813) | 53 | True | 296 | eba1affa |
| akm_mobility0.05_near_shared_year_1000k_full | settle | 5 | 0.678 (0.670–0.713) | 52 | True | 298 | 8e45e13b |
| akm_mobility0.05_near_shared_year_4000k_full | rule3 | 3 | 2.477 (2.387–2.536) | 60 | True | 1047 | 18f0da5e |
| akm_mobility0.05_near_shared_year_4000k_full | rule3-2nd | 3 | 2.799 (2.648–2.819) | 60 | True | 1073 | 34528fe2 |
| akm_mobility0.05_near_shared_year_4000k_full | s3e-5 | 3 | 2.424 (2.291–2.485) | 60 | True | 1046 | a7294afa |
| akm_mobility0.05_near_shared_year_4000k_full | s3e-6 | 3 | 2.583 (2.529–2.587) | 60 | True | 1065 | c2b8b409 |
| akm_mobility0.05_near_shared_year_4000k_full | s3e-7 | 3 | 2.595 (2.580–2.620) | 59 | True | 1067 | b2852f6f |
| akm_mobility0.05_near_shared_year_4000k_full | settle | 3 | 2.952 (2.798–3.036) | 60 | True | 1082 | 9f7036fb |
| akm_sorting1e4_independent_1000k | rule3 | 5 | 1.129 (1.024–1.220) | 40 | True | 693 | 5b9580d4 |
| akm_sorting1e4_independent_1000k | rule3-2nd | 5 | 1.075 (0.992–1.155) | 40 | True | 691 | 95e792f1 |
| akm_sorting1e4_independent_1000k | s3e-5 | 5 | 1.029 (0.977–1.178) | 40 | True | 687 | 790e84ce |
| akm_sorting1e4_independent_1000k | s3e-6 | 5 | 1.062 (0.976–1.196) | 40 | True | 680 | 730a9a96 |
| akm_sorting1e4_independent_1000k | s3e-7 | 5 | 1.023 (0.978–1.144) | 40 | True | 700 | e6ab28c8 |
| akm_sorting1e4_independent_1000k | settle | 5 | 1.083 (1.051–1.096) | 40 | True | 692 | 4c406dfa |
| akm_sorting1e4_intercepts_1000k | rule3 | 5 | 0.322 (0.312–0.329) | 29 | True | 231 | caa94ac5 |
| akm_sorting1e4_intercepts_1000k | rule3-2nd | 5 | 0.323 (0.315–0.329) | 29 | True | 232 | caa94ac5 |
| akm_sorting1e4_intercepts_1000k | s3e-5 | 5 | 0.322 (0.320–0.391) | 29 | True | 230 | caa94ac5 |
| akm_sorting1e4_intercepts_1000k | s3e-6 | 5 | 0.329 (0.316–0.438) | 29 | True | 231 | caa94ac5 |
| akm_sorting1e4_intercepts_1000k | s3e-7 | 5 | 0.324 (0.318–0.361) | 29 | True | 229 | caa94ac5 |
| akm_sorting1e4_intercepts_1000k | settle | 5 | 0.318 (0.315–0.328) | 29 | True | 231 | caa94ac5 |
| akm_sorting1e4_near_shared_year_1000k | rule3 | 5 | 1.991 (1.823–2.050) | 110 | True | 787 | 54a95f1d |
| akm_sorting1e4_near_shared_year_1000k | rule3-2nd | 5 | 2.046 (1.930–2.174) | 109 | True | 766 | 3102110a |
| akm_sorting1e4_near_shared_year_1000k | s3e-5 | 5 | 2.077 (1.850–2.173) | 113 | True | 795 | 3dd555f8 |
| akm_sorting1e4_near_shared_year_1000k | s3e-6 | 5 | 1.995 (1.866–2.107) | 108 | True | 758 | 826a0cb8 |
| akm_sorting1e4_near_shared_year_1000k | s3e-7 | 5 | 1.984 (1.886–1.998) | 106 | True | 746 | 60d55bd6 |
| akm_sorting1e4_near_shared_year_1000k | settle | 5 | 2.155 (2.104–2.383) | 104 | True | 751 | 09645393 |
| akm_sorting1e4_near_shared_year_1000k_weighted | rule3 | 5 | 1.847 (1.779–1.951) | 102 | True | 794 | 5b65ff82 |
| akm_sorting1e4_near_shared_year_1000k_weighted | rule3-2nd | 5 | 1.898 (1.785–2.000) | 102 | True | 798 | ea58997f |
| akm_sorting1e4_near_shared_year_1000k_weighted | s3e-5 | 5 | 1.890 (1.791–1.939) | 105 | True | 784 | 448b3e41 |
| akm_sorting1e4_near_shared_year_1000k_weighted | s3e-6 | 5 | 1.844 (1.749–1.937) | 97 | True | 762 | 9a645eac |
| akm_sorting1e4_near_shared_year_1000k_weighted | s3e-7 | 5 | 1.949 (1.898–2.150) | 97 | True | 765 | 5d7a626c |
| akm_sorting1e4_near_shared_year_1000k_weighted | settle | 5 | 2.385 (2.343–2.428) | 96 | True | 761 | c411766a |
| akm_sorting1e4_shared_year_1000k_full | rule3 | 5 | 1.644 (1.566–1.682) | 72 | True | 788 | 25e3db57 |
| akm_sorting1e4_shared_year_1000k_full | rule3-2nd | 5 | 1.748 (1.659–1.832) | 72 | True | 784 | ef45600c |
| akm_sorting1e4_shared_year_1000k_full | s3e-5 | 5 | 1.555 (1.525–1.670) | 72 | True | 760 | 8ef69043 |
| akm_sorting1e4_shared_year_1000k_full | s3e-6 | 5 | 1.663 (1.459–1.747) | 72 | True | 783 | 54590c56 |
| akm_sorting1e4_shared_year_1000k_full | s3e-7 | 5 | 1.652 (1.641–1.711) | 72 | True | 800 | 7b58d58f |
| akm_sorting1e4_shared_year_1000k_full | settle | 5 | 1.640 (1.489–1.660) | 72 | True | 797 | e9e41537 |
