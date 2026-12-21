## grid1000-g0, threads 4: checksum differs, re-time: load 7.474609375–69.8798828125
- reduce: wall 9.204 [8.57–13.35] → 2.04 [1.835–2.251] s 0.222×, faster beyond spread
- factor: wall 0.304 [0.2992–0.3295] → 0.4577 [0.4322–0.5578] s 1.506×, slower beyond spread
- pcg: wall 0.7809 [0.7563–0.8435] → 0.8578 [0.8297–0.9463] s 1.098×, within spread
- process: ins 260G → 67.1G (0.258×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 444MB → 479MB (1.079×)
- total: wall 10.32 [9.651–14.44] → 3.459 [3.113–3.565] s 0.335×, faster beyond spread; peak 444MB → 479MB (1.079×)

## grid1000-g1e-3, threads 4: checksum differs, re-time: load 7.8447265625–93.41943359375
- reduce: wall 9.56 [9.152–14.4] → 2.138 [1.824–2.687] s 0.224×, faster beyond spread
- factor: wall 0.2971 [0.2821–0.3744] → 0.4508 [0.4127–0.4964] s 1.518×, slower beyond spread
- pcg: wall 1.304 [1.169–1.839] → 1.186 [1.144–1.412] s 0.910×, within spread
- process: ins 284G → 72G (0.253×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 480MB → 526MB (1.095×)
- total: wall 11.12 [10.65–16.26] → 3.809 [3.382–4.595] s 0.343×, faster beyond spread; peak 480MB → 526MB (1.095×)

## grid500-g0, threads 4: checksum differs, re-time: load 7.4833984375–100.59423828125
- reduce: wall 2.124 [2.013–3.449] → 0.4445 [0.4168–0.4678] s 0.209×, faster beyond spread
- factor: wall 0.06315 [0.0555–0.0709] → 0.0869 [0.0786–0.105] s 1.376×, slower beyond spread
- pcg: wall 0.1738 [0.1703–0.1807] → 0.17 [0.1585–0.1777] s 0.978×, within spread
- process: ins 57.1G → 15G (0.262×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 142MB → 151MB (1.059×)
- total: wall 2.355 [2.249–3.701] → 0.6956 [0.6697–0.7505] s 0.295×, faster beyond spread; peak 142MB → 151MB (1.059×)

## grid500-g1e-3, threads 4: checksum differs, re-time: load 7.52587890625–111.595703125
- reduce: wall 2.544 [2.338–3.854] → 0.4469 [0.4388–0.5681] s 0.176×, faster beyond spread
- factor: wall 0.0855 [0.077–0.0905] → 0.08945 [0.0801–0.094] s 1.046×, within spread
- pcg: wall 0.2273 [0.2186–0.2354] → 0.2528 [0.2364–0.2723] s 1.112×, slower beyond spread
- process: ins 68.2G → 16.7G (0.245×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 157MB → 156MB (0.992×)
- total: wall 2.854 [2.637–4.179] → 0.8 [0.7827–0.8846] s 0.280×, faster beyond spread; peak 157MB → 156MB (0.992×)

## ring1000-g0, threads 4: checksum differs, re-time: load 10.01220703125–36.21142578125
- reduce: wall 5.857 [5.642–7.229] → 2.064 [2.013–2.123] s 0.352×, faster beyond spread
- factor: wall 4.077 [3.886–4.68] → 4.177 [4.07–4.543] s 1.025×, within spread
- pcg: wall 2.565 [2.487–2.765] → 2.628 [2.532–2.806] s 1.025×, within spread
- process: ins 172G → 92.9G (0.539×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 1.03GB → 1.1GB (1.071×)
- total: wall 12.43 [12.1–14.67] → 8.791 [8.673–9.473] s 0.707×, faster beyond spread; peak 1.03GB → 1.1GB (1.071×)

## ring1000-g1e-3, threads 4: checksum differs, re-time: load 7.939453125–64.3330078125
- reduce: wall 4.934 [4.302–6.766] → 2.115 [2.066–2.375] s 0.429×, faster beyond spread
- factor: wall 4.344 [4.091–4.718] → 4.199 [4.079–4.774] s 0.967×, within spread
- pcg: wall 3.324 [3.039–3.792] → 4.146 [4.086–4.709] s 1.247×, slower beyond spread
- process: ins 150G → 107G (0.713×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 1.16GB → 1.16GB (1.000×)
- total: wall 12.8 [11.43–14.44] → 10.42 [10.29–11.86] s 0.813×, within spread; peak 1.16GB → 1.16GB (1.000×)

## ring500-g0, threads 4: checksum differs, re-time: load 7.7470703125–63.92724609375
- reduce: wall 1.239 [1.119–2.97] → 0.585 [0.4294–1.102] s 0.472×, faster beyond spread
- factor: wall 0.7488 [0.6862–1.073] → 0.7878 [0.7218–0.9221] s 1.052×, within spread
- pcg: wall 0.4776 [0.4593–0.5702] → 0.4602 [0.4451–0.5024] s 0.964×, within spread
- process: ins 36.1G → 20.2G (0.560×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 263MB → 276MB (1.048×)
- total: wall 2.462 [2.281–4.614] → 1.892 [1.607–2.518] s 0.768×, within spread; peak 263MB → 276MB (1.048×)

## ring500-g1e-3, threads 4: checksum differs, re-time: load 7.86474609375–60.81982421875
- reduce: wall 1.027 [0.8861–2.043] → 0.5235 [0.4286–1.055] s 0.510×, within spread
- factor: wall 0.7497 [0.7244–1.149] → 0.7674 [0.7093–0.9095] s 1.024×, within spread
- pcg: wall 0.6099 [0.5651–0.8762] → 0.7471 [0.7104–0.7925] s 1.225×, within spread
- process: ins 31.9G → 23.3G (0.729×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 280MB → 286MB (1.022×)
- total: wall 2.378 [2.176–4.069] → 2.146 [1.852–2.565] s 0.902×, within spread; peak 280MB → 286MB (1.022×)

