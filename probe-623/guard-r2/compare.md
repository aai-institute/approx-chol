## grid1000-g0, threads 4: checksum differs
- reduce: wall 8.96 [8.584–10.43] → 3.676 [3.55–4.349] s 0.410×, faster beyond spread
- factor: wall 0.2808 [0.2776–0.3699] → 0.4094 [0.4034–0.4777] s 1.458×, slower beyond spread
- pcg: wall 0.7213 [0.7054–1.078] → 0.7848 [0.7631–0.8423] s 1.088×, within spread
- process: ins 260G → 117G (0.451×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 444MB → 480MB (1.080×)
- total: wall 9.959 [9.863–11.87] → 4.851 [4.723–5.663] s 0.487×, faster beyond spread; peak 444MB → 480MB (1.080×)

## grid1000-g1e-3, threads 4: checksum differs, re-time: load 7.8134765625–12.95947265625
- reduce: wall 9.474 [9.118–11.36] → 3.659 [3.568–4.718] s 0.386×, faster beyond spread
- factor: wall 0.2942 [0.2695–0.3222] → 0.4592 [0.408–0.5075] s 1.561×, slower beyond spread
- pcg: wall 1.317 [1.155–1.365] → 1.259 [1.145–1.301] s 0.956×, within spread
- process: ins 284G → 123G (0.432×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 479MB → 526MB (1.097×)
- total: wall 11.13 [10.54–13] → 5.434 [5.121–6.527] s 0.488×, faster beyond spread; peak 479MB → 526MB (1.097×)

## grid500-g0, threads 4: checksum differs, re-time: load 7.62353515625–12.95947265625
- reduce: wall 2.13 [2.014–2.383] → 0.577 [0.5057–0.6372] s 0.271×, faster beyond spread
- factor: wall 0.0635 [0.0535–0.0675] → 0.0917 [0.0774–0.0928] s 1.444×, slower beyond spread
- pcg: wall 0.1729 [0.1674–0.1779] → 0.1692 [0.1569–0.1708] s 0.979×, within spread
- process: ins 57.1G → 17.3G (0.302×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 141MB → 151MB (1.066×)
- total: wall 2.363 [2.254–2.624] → 0.8256 [0.7677–0.8988] s 0.349×, faster beyond spread; peak 141MB → 151MB (1.066×)

## grid500-g1e-3, threads 4: checksum differs, re-time: load 7.62353515625–13.25341796875
- reduce: wall 2.561 [2.454–2.908] → 0.5846 [0.5412–0.6477] s 0.228×, faster beyond spread
- factor: wall 0.0887 [0.0736–0.0927] → 0.0885 [0.078–0.0958] s 0.998×, within spread
- pcg: wall 0.2274 [0.2136–0.2343] → 0.2421 [0.2265–0.2466] s 1.065×, within spread
- process: ins 68.3G → 18.3G (0.268×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 157MB → 157MB (0.996×)
- total: wall 2.883 [2.764–3.234] → 0.9197 [0.8799–0.9522] s 0.319×, faster beyond spread; peak 157MB → 157MB (0.996×)

## ring1000-g0, threads 4: checksum differs, re-time: load 8.41162109375–13.8603515625
- reduce: wall 5.657 [5.41–6.025] → 3.781 [3.689–4.027] s 0.668×, faster beyond spread
- factor: wall 3.956 [3.799–4.285] → 4.172 [3.874–4.454] s 1.055×, within spread
- pcg: wall 2.636 [2.514–2.759] → 2.448 [2.395–2.678] s 0.929×, within spread
- process: ins 172G → 131G (0.761×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 1.03GB → 1.09GB (1.067×)
- total: wall 12.27 [11.72–12.94] → 10.36 [9.959–11.09] s 0.844×, faster beyond spread; peak 1.03GB → 1.09GB (1.067×)

## ring1000-g1e-3, threads 4: checksum differs, re-time: load 7.474609375–14.65869140625
- reduce: wall 4.56 [4.297–5.025] → 3.826 [3.571–3.989] s 0.839×, faster beyond spread
- factor: wall 3.925 [3.881–4.354] → 3.98 [3.857–4.215] s 1.014×, within spread
- pcg: wall 2.959 [2.912–3.382] → 3.171 [3.114–3.3] s 1.071×, within spread
- process: ins 150G → 138G (0.920×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 1.16GB → 1.15GB (0.993×)
- total: wall 11.61 [11.27–12.29] → 11 [10.54–11.46] s 0.947×, within spread; peak 1.16GB → 1.15GB (0.993×)

## ring500-g0, threads 4: checksum differs, re-time: load 7.8642578125–14.65869140625
- reduce: wall 1.174 [1.154–1.236] → 0.7146 [0.7075–0.7558] s 0.608×, faster beyond spread
- factor: wall 0.7081 [0.6933–0.7288] → 0.7655 [0.7528–0.8423] s 1.081×, slower beyond spread
- pcg: wall 0.4718 [0.4568–0.4755] → 0.4559 [0.4512–0.4717] s 0.966×, within spread
- process: ins 36.1G → 26.3G (0.729×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 261MB → 277MB (1.062×)
- total: wall 2.361 [2.325–2.415] → 1.946 [1.92–2.07] s 0.824×, faster beyond spread; peak 261MB → 277MB (1.062×)

## ring500-g1e-3, threads 4: checksum differs, re-time: load 8.02685546875–13.671875
- reduce: wall 0.9086 [0.8987–1.135] → 0.7205 [0.7092–0.9977] s 0.793×, within spread
- factor: wall 0.7751 [0.6107–0.8308] → 0.739 [0.7262–0.8607] s 0.953×, within spread
- pcg: wall 0.5894 [0.5435–0.6136] → 0.5756 [0.5477–0.6292] s 0.977×, within spread
- process: ins 31.8G → 27.9G (0.877×); wall 0 [0–0] → 0 [0–0] s, within spread; peak 282MB → 291MB (1.033×)
- total: wall 2.265 [2.053–2.56] → 2.049 [1.994–2.488] s 0.905×, within spread; peak 282MB → 291MB (1.033×)

