# approx-chol side: within's raw blocks (dumped by within-dump.patch), scaling_probe, 4 threads, interleaved and rotated, median of 5 (3 at 4M), no load gate (load 6.7–7.9)

Branch prototype/623-within-shift 030747f3 (21c27489 + probes). Arms by env; settle = PROBE_SHIFT=0. [x×] = median against settle's. Peak is the larger of reduce and factor peak. Clamp: largest violation, then certified/refuted/unsettled clamp counts.

| block | metric | settle | s3e-5 | s3e-6 | s3e-7 | rule3 | rule3-2nd |
|---|---|---|---|---|---|---|---|
| akm_mobility0.05_near_shared_year_1000k_full | rounds | 3882 | 3338 | 3739 | 3837 | 3345 | 6690 |
| akm_mobility0.05_near_shared_year_1000k_full | reduce s | 0.190 (0.187–0.196) | 0.086 (0.084–0.087) [0.45×] | 0.106 (0.104–0.112) [0.56×] | 0.138 (0.135–0.139) [0.73×] | 0.090 (0.089–0.091) [0.47×] | 0.146 (0.143–0.151) [0.77×] |
| akm_mobility0.05_near_shared_year_1000k_full | factor s | 0.010 (0.010–0.010) | 0.011 (0.010–0.011) [1.04×] | 0.011 (0.010–0.011) [1.03×] | 0.010 (0.010–0.010) [1.00×] | 0.011 (0.010–0.011) [1.03×] | 0.010 (0.010–0.010) [1.00×] |
| akm_mobility0.05_near_shared_year_1000k_full | reduce / factor | 18.54 | 8.07 | 10.03 | 13.41 | 8.55 | 14.35 |
| akm_mobility0.05_near_shared_year_1000k_full | peak MB (max of phases) | 16 | 16 | 16 | 16 | 16 | 16 |
| akm_mobility0.05_near_shared_year_1000k_full | PCG | 22 | 23 | 22 | 22 | 23 | 23 |
| akm_mobility0.05_near_shared_year_1000k_full | clamp (max) c/r/u | 0.0e+00 0/0/0 | 3.0e-05 8807/0/0 | 3.0e-06 8807/0/0 | 3.0e-07 8807/0/0 | 3.0e-05 8807/0/0 | 3.0e-05 8807/0/0 |
| akm_mobility0.05_near_shared_year_4000k_full | rounds | 13214 | 11772 | 13076 | 13248 | 11805 | 23610 |
| akm_mobility0.05_near_shared_year_4000k_full | reduce s | 0.924 (0.922–0.934) | 0.372 (0.370–0.388) [0.40×] | 0.507 (0.506–0.520) [0.55×] | 0.658 (0.657–0.673) [0.71×] | 0.469 (0.468–0.469) [0.51×] | 0.804 (0.798–0.829) [0.87×] |
| akm_mobility0.05_near_shared_year_4000k_full | factor s | 0.044 (0.043–0.048) | 0.045 (0.042–0.046) [1.03×] | 0.041 (0.039–0.048) [0.93×] | 0.036 (0.036–0.044) [0.83×] | 0.040 (0.039–0.047) [0.92×] | 0.039 (0.039–0.042) [0.90×] |
| akm_mobility0.05_near_shared_year_4000k_full | reduce / factor | 21.08 | 8.22 | 12.47 | 18.15 | 11.63 | 20.48 |
| akm_mobility0.05_near_shared_year_4000k_full | peak MB (max of phases) | 62 | 62 | 62 | 62 | 62 | 62 |
| akm_mobility0.05_near_shared_year_4000k_full | PCG | 22 | 22 | 22 | 22 | 23 | 22 |
| akm_mobility0.05_near_shared_year_4000k_full | clamp (max) c/r/u | 0.0e+00 0/0/0 | 3.0e-05 33370/0/0 | 3.0e-06 33370/0/0 | 3.0e-07 33370/0/0 | 3.0e-05 33370/0/0 | 3.0e-05 33370/0/0 |
| akm_sorting1e4_independent_1000k | rounds | 7 | 7 | 7 | 7 | 7 | 14 |
| akm_sorting1e4_independent_1000k | reduce s | 0.048 (0.048–0.052) | 0.051 (0.050–0.057) [1.06×] | 0.051 (0.049–0.054) [1.05×] | 0.051 (0.050–0.054) [1.06×] | 0.051 (0.048–0.053) [1.06×] | 0.066 (0.063–0.073) [1.36×] |
| akm_sorting1e4_independent_1000k | factor s | 0.161 (0.147–0.181) | 0.161 (0.156–0.173) [1.00×] | 0.164 (0.154–0.171) [1.02×] | 0.162 (0.150–0.169) [1.01×] | 0.156 (0.153–0.163) [0.97×] | 0.158 (0.139–0.175) [0.98×] |
| akm_sorting1e4_independent_1000k | reduce / factor | 0.30 | 0.32 | 0.31 | 0.32 | 0.33 | 0.42 |
| akm_sorting1e4_independent_1000k | peak MB (max of phases) | 49 | 49 | 49 | 49 | 49 | 49 |
| akm_sorting1e4_independent_1000k | PCG | 12 | 12 | 12 | 12 | 11 | 11 |
| akm_sorting1e4_independent_1000k | clamp (max) c/r/u | 0.0e+00 0/0/0 | 3.0e-05 5/0/0 | 3.0e-06 5/0/0 | 3.0e-07 5/0/0 | 3.0e-05 5/0/0 | 3.0e-05 5/0/0 |
| akm_sorting1e4_near_shared_year_1000k | rounds | 368 | 37 | 173 | 201 | 49 | 98 |
| akm_sorting1e4_near_shared_year_1000k | reduce s | 0.763 (0.699–0.780) | 0.108 (0.104–0.110) [0.14×] | 0.397 (0.381–0.426) [0.52×] | 0.452 (0.441–0.491) [0.59×] | 0.135 (0.132–0.140) [0.18×] | 0.230 (0.221–0.240) [0.30×] |
| akm_sorting1e4_near_shared_year_1000k | factor s | 0.123 (0.114–0.138) | 0.123 (0.120–0.126) [0.99×] | 0.122 (0.119–0.132) [0.99×] | 0.122 (0.117–0.131) [0.99×] | 0.124 (0.118–0.131) [1.01×] | 0.127 (0.123–0.137) [1.03×] |
| akm_sorting1e4_near_shared_year_1000k | reduce / factor | 6.18 | 0.88 | 3.26 | 3.69 | 1.08 | 1.81 |
| akm_sorting1e4_near_shared_year_1000k | peak MB (max of phases) | 34 | 34 | 34 | 34 | 34 | 34 |
| akm_sorting1e4_near_shared_year_1000k | PCG | 23 | 23 | 23 | 23 | 23 | 23 |
| akm_sorting1e4_near_shared_year_1000k | clamp (max) c/r/u | 0.0e+00 0/0/0 | 3.0e-05 5/0/0 | 3.0e-06 5/0/0 | 3.0e-07 5/0/0 | 3.0e-05 5/0/0 | 3.0e-05 5/0/0 |
| akm_sorting1e4_near_shared_year_1000k_weighted | rounds | 544 | 43 | 171 | 276 | 47 | 94 |
| akm_sorting1e4_near_shared_year_1000k_weighted | reduce s | 1.058 (1.039–1.095) | 0.116 (0.115–0.126) [0.11×] | 0.380 (0.367–0.390) [0.36×] | 0.549 (0.533–0.569) [0.52×] | 0.135 (0.124–0.137) [0.13×] | 0.214 (0.209–0.219) [0.20×] |
| akm_sorting1e4_near_shared_year_1000k_weighted | factor s | 0.121 (0.113–0.126) | 0.121 (0.121–0.128) [1.01×] | 0.126 (0.115–0.144) [1.04×] | 0.120 (0.119–0.126) [1.00×] | 0.125 (0.118–0.134) [1.04×] | 0.124 (0.120–0.126) [1.03×] |
| akm_sorting1e4_near_shared_year_1000k_weighted | reduce / factor | 8.78 | 0.96 | 3.02 | 4.57 | 1.08 | 1.73 |
| akm_sorting1e4_near_shared_year_1000k_weighted | peak MB (max of phases) | 34 | 34 | 34 | 34 | 34 | 34 |
| akm_sorting1e4_near_shared_year_1000k_weighted | PCG | 23 | 25 | 23 | 23 | 23 | 23 |
| akm_sorting1e4_near_shared_year_1000k_weighted | clamp (max) c/r/u | 0.0e+00 0/0/0 | 3.0e-05 5/0/0 | 3.0e-06 5/0/0 | 3.0e-07 5/0/0 | 3.0e-05 5/0/0 | 3.0e-05 5/0/0 |
| akm_sorting1e4_shared_year_1000k_full | rounds | 0 | 0 | 0 | 0 | 0 | 0 |
| akm_sorting1e4_shared_year_1000k_full | reduce s | 0.032 (0.031–0.033) | 0.032 (0.031–0.033) [1.01×] | 0.032 (0.031–0.033) [0.99×] | 0.032 (0.031–0.034) [1.01×] | 0.033 (0.032–0.035) [1.04×] | 0.033 (0.032–0.035) [1.04×] |
| akm_sorting1e4_shared_year_1000k_full | factor s | 0.116 (0.106–0.127) | 0.116 (0.112–0.123) [0.99×] | 0.115 (0.111–0.119) [0.98×] | 0.115 (0.113–0.129) [0.99×] | 0.121 (0.116–0.128) [1.04×] | 0.121 (0.108–0.128) [1.04×] |
| akm_sorting1e4_shared_year_1000k_full | reduce / factor | 0.27 | 0.28 | 0.28 | 0.28 | 0.28 | 0.27 |
| akm_sorting1e4_shared_year_1000k_full | peak MB (max of phases) | 32 | 32 | 32 | 32 | 32 | 32 |
| akm_sorting1e4_shared_year_1000k_full | PCG | 21 | 21 | 21 | 21 | 21 | 21 |
| akm_sorting1e4_shared_year_1000k_full | clamp (max) c/r/u | 0.0e+00 0/0/0 | 0.0e+00 0/0/0 | 0.0e+00 0/0/0 | 0.0e+00 0/0/0 | 0.0e+00 0/0/0 | 0.0e+00 0/0/0 |

## Per build (summary.py)

| case | threads | build | runs | reduce s (median, min–max) | factor s | reduce / factor | rounds | pcg | clamps c/r/u | violation | reduce peak B/vertex | factor peak B/vertex | checksums |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| akm_mobility0.05_near_shared_year_1000k_full | 4 | rule3 | 5 | 0.090 (0.089–0.091) | 0.011 (0.010–0.011) | 8.55 | 3345 | 23 | 8807/0/0 | 3.0e-05 | 559 | 49 | 8581f2ab |
| akm_mobility0.05_near_shared_year_1000k_full | 4 | rule3-2nd | 5 | 0.146 (0.143–0.151) | 0.010 (0.010–0.010) | 14.35 | 6690 | 23 | 8807/0/0 | 3.0e-05 | 559 | 50 | 5403a0a6 |
| akm_mobility0.05_near_shared_year_1000k_full | 4 | s3e-5 | 5 | 0.086 (0.084–0.087) | 0.011 (0.010–0.011) | 8.07 | 3338 | 23 | 8807/0/0 | 3.0e-05 | 559 | 49 | 7f7502d8 |
| akm_mobility0.05_near_shared_year_1000k_full | 4 | s3e-6 | 5 | 0.106 (0.104–0.112) | 0.011 (0.010–0.011) | 10.03 | 3739 | 22 | 8807/0/0 | 3.0e-06 | 559 | 49 | baadaf2b |
| akm_mobility0.05_near_shared_year_1000k_full | 4 | s3e-7 | 5 | 0.138 (0.135–0.139) | 0.010 (0.010–0.010) | 13.41 | 3837 | 22 | 8807/0/0 | 3.0e-07 | 559 | 50 | f5be746d |
| akm_mobility0.05_near_shared_year_1000k_full | 4 | settle | 5 | 0.190 (0.187–0.196) | 0.010 (0.010–0.010) | 18.54 | 3882 | 22 | 0/0/0 | 0.0e+00 | 559 | 50 | 1f788ba5 |
| akm_mobility0.05_near_shared_year_4000k_full | 4 | rule3 | 3 | 0.469 (0.468–0.469) | 0.040 (0.039–0.047) | 11.63 | 11805 | 23 | 33370/0/0 | 3.0e-05 | 605 | 53 | 83706ef2 |
| akm_mobility0.05_near_shared_year_4000k_full | 4 | rule3-2nd | 3 | 0.804 (0.798–0.829) | 0.039 (0.039–0.042) | 20.48 | 23610 | 22 | 33370/0/0 | 3.0e-05 | 605 | 53 | d863449d |
| akm_mobility0.05_near_shared_year_4000k_full | 4 | s3e-5 | 3 | 0.372 (0.370–0.388) | 0.045 (0.042–0.046) | 8.22 | 11772 | 22 | 33370/0/0 | 3.0e-05 | 605 | 53 | 8f4b0b90 |
| akm_mobility0.05_near_shared_year_4000k_full | 4 | s3e-6 | 3 | 0.507 (0.506–0.520) | 0.041 (0.039–0.048) | 12.47 | 13076 | 22 | 33370/0/0 | 3.0e-06 | 605 | 53 | 53823558 |
| akm_mobility0.05_near_shared_year_4000k_full | 4 | s3e-7 | 3 | 0.658 (0.657–0.673) | 0.036 (0.036–0.044) | 18.15 | 13248 | 22 | 33370/0/0 | 3.0e-07 | 605 | 53 | 1f31eb78 |
| akm_mobility0.05_near_shared_year_4000k_full | 4 | settle | 3 | 0.924 (0.922–0.934) | 0.044 (0.043–0.048) | 21.08 | 13214 | 22 | 0/0/0 | 0.0e+00 | 605 | 53 | 640ec0cc |
| akm_sorting1e4_independent_1000k | 4 | rule3 | 5 | 0.051 (0.048–0.053) | 0.156 (0.153–0.163) | 0.33 | 7 | 11 | 5/0/0 | 3.0e-05 | 578 | 1084 | b15ffce5 |
| akm_sorting1e4_independent_1000k | 4 | rule3-2nd | 5 | 0.066 (0.063–0.073) | 0.158 (0.139–0.175) | 0.42 | 14 | 11 | 5/0/0 | 3.0e-05 | 578 | 1084 | b15ffce5 |
| akm_sorting1e4_independent_1000k | 4 | s3e-5 | 5 | 0.051 (0.050–0.057) | 0.161 (0.156–0.173) | 0.32 | 7 | 12 | 5/0/0 | 3.0e-05 | 578 | 1080 | be29a9e5 |
| akm_sorting1e4_independent_1000k | 4 | s3e-6 | 5 | 0.051 (0.049–0.054) | 0.164 (0.154–0.171) | 0.31 | 7 | 12 | 5/0/0 | 3.0e-06 | 578 | 1080 | 52fd208c |
| akm_sorting1e4_independent_1000k | 4 | s3e-7 | 5 | 0.051 (0.050–0.054) | 0.162 (0.150–0.169) | 0.32 | 7 | 12 | 5/0/0 | 3.0e-07 | 578 | 1080 | 0710c93b |
| akm_sorting1e4_independent_1000k | 4 | settle | 5 | 0.048 (0.048–0.052) | 0.161 (0.147–0.181) | 0.30 | 7 | 12 | 0/0/0 | 0.0e+00 | 578 | 1080 | b90ae9a8 |
| akm_sorting1e4_near_shared_year_1000k | 4 | rule3 | 5 | 0.135 (0.132–0.140) | 0.124 (0.118–0.131) | 1.08 | 49 | 23 | 5/0/0 | 3.0e-05 | 578 | 752 | c139734b |
| akm_sorting1e4_near_shared_year_1000k | 4 | rule3-2nd | 5 | 0.230 (0.221–0.240) | 0.127 (0.123–0.137) | 1.81 | 98 | 23 | 5/0/0 | 3.0e-05 | 578 | 752 | d8a9b728 |
| akm_sorting1e4_near_shared_year_1000k | 4 | s3e-5 | 5 | 0.108 (0.104–0.110) | 0.123 (0.120–0.126) | 0.88 | 37 | 23 | 5/0/0 | 3.0e-05 | 578 | 752 | 9c8e4123 |
| akm_sorting1e4_near_shared_year_1000k | 4 | s3e-6 | 5 | 0.397 (0.381–0.426) | 0.122 (0.119–0.132) | 3.26 | 173 | 23 | 5/0/0 | 3.0e-06 | 578 | 752 | bce11999 |
| akm_sorting1e4_near_shared_year_1000k | 4 | s3e-7 | 5 | 0.452 (0.441–0.491) | 0.122 (0.117–0.131) | 3.69 | 201 | 23 | 5/0/0 | 3.0e-07 | 578 | 752 | 65beb52b |
| akm_sorting1e4_near_shared_year_1000k | 4 | settle | 5 | 0.763 (0.699–0.780) | 0.123 (0.114–0.138) | 6.18 | 368 | 23 | 0/0/0 | 0.0e+00 | 578 | 752 | 4f2a6b76 |
| akm_sorting1e4_near_shared_year_1000k_weighted | 4 | rule3 | 5 | 0.135 (0.124–0.137) | 0.125 (0.118–0.134) | 1.08 | 47 | 23 | 5/0/0 | 3.0e-05 | 578 | 755 | 925d2404 |
| akm_sorting1e4_near_shared_year_1000k_weighted | 4 | rule3-2nd | 5 | 0.214 (0.209–0.219) | 0.124 (0.120–0.126) | 1.73 | 94 | 23 | 5/0/0 | 3.0e-05 | 578 | 755 | 05791cf1 |
| akm_sorting1e4_near_shared_year_1000k_weighted | 4 | s3e-5 | 5 | 0.116 (0.115–0.126) | 0.121 (0.121–0.128) | 0.96 | 43 | 25 | 5/0/0 | 3.0e-05 | 578 | 755 | 892e41d5 |
| akm_sorting1e4_near_shared_year_1000k_weighted | 4 | s3e-6 | 5 | 0.380 (0.367–0.390) | 0.126 (0.115–0.144) | 3.02 | 171 | 23 | 5/0/0 | 3.0e-06 | 578 | 755 | dfd3e249 |
| akm_sorting1e4_near_shared_year_1000k_weighted | 4 | s3e-7 | 5 | 0.549 (0.533–0.569) | 0.120 (0.119–0.126) | 4.57 | 276 | 23 | 5/0/0 | 3.0e-07 | 578 | 755 | 6b2837d2 |
| akm_sorting1e4_near_shared_year_1000k_weighted | 4 | settle | 5 | 1.058 (1.039–1.095) | 0.121 (0.113–0.126) | 8.78 | 544 | 23 | 0/0/0 | 0.0e+00 | 578 | 755 | 4392686b |
| akm_sorting1e4_shared_year_1000k_full | 4 | rule3 | 5 | 0.033 (0.032–0.035) | 0.121 (0.116–0.128) | 0.28 | 0 | 21 | 0/0/0 | 0.0e+00 | 578 | 706 | f467b6ff |
| akm_sorting1e4_shared_year_1000k_full | 4 | rule3-2nd | 5 | 0.033 (0.032–0.035) | 0.121 (0.108–0.128) | 0.27 | 0 | 21 | 0/0/0 | 0.0e+00 | 578 | 706 | f467b6ff |
| akm_sorting1e4_shared_year_1000k_full | 4 | s3e-5 | 5 | 0.032 (0.031–0.033) | 0.116 (0.112–0.123) | 0.28 | 0 | 21 | 0/0/0 | 0.0e+00 | 578 | 706 | f467b6ff |
| akm_sorting1e4_shared_year_1000k_full | 4 | s3e-6 | 5 | 0.032 (0.031–0.033) | 0.115 (0.111–0.119) | 0.28 | 0 | 21 | 0/0/0 | 0.0e+00 | 578 | 706 | f467b6ff |
| akm_sorting1e4_shared_year_1000k_full | 4 | s3e-7 | 5 | 0.032 (0.031–0.034) | 0.115 (0.113–0.129) | 0.28 | 0 | 21 | 0/0/0 | 0.0e+00 | 578 | 706 | f467b6ff |
| akm_sorting1e4_shared_year_1000k_full | 4 | settle | 5 | 0.032 (0.031–0.033) | 0.116 (0.106–0.127) | 0.27 | 0 | 21 | 0/0/0 | 0.0e+00 | 578 | 706 | f467b6ff |
