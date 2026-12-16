## ba-100k, threads 4: checksum same
- setup: ins 9.68G → 9.68G (1.000×); wall 0.6405 [0.628–0.6589] → 0.6419 [0.6095–0.6882] s 1.002×, within spread; peak 89.5MB → 90.4MB (1.011×)
- factorize: ins 1.53G → 1.53G (0.999×); wall 0.1474 [0.1427–0.1611] → 0.1542 [0.1453–0.1556] s 1.046×, within spread; peak 140MB → 147MB (1.050×)
- apply: ins 46.6M → 46.8M (1.004×); wall 0.003644 [0.003595–0.003889] → 0.003701 [0.003643–0.003722] s 1.015×, within spread; peak 140MB → 147MB (1.050×)
- total: ins 11.3G → 11.3G (1.000×); wall 0.7897 [0.7791–0.8232] → 0.7909 [0.7651–0.847] s 1.002×, within spread; peak 140MB → 147MB (1.050×)

## banded-160k, threads 4: checksum same
- setup: ins 188M → 191M (1.013×); wall 0.01494 [0.01427–0.01566] → 0.01463 [0.01437–0.01514] s 0.979×, within spread; peak 108MB → 110MB (1.010×)
- factorize: ins 958M → 959M (1.001×); wall 0.06619 [0.0651–0.06796] → 0.06681 [0.06644–0.06877] s 1.009×, within spread; peak 177MB → 171MB (0.967×)
- apply: ins 27.9M → 31.2M (1.118×); wall 0.002284 [0.002194–0.002734] → 0.002598 [0.002585–0.003179] s 1.137×, within spread; peak 177MB → 171MB (0.967×)
- total: ins 1.18G → 1.18G (1.002×); wall 0.0834 [0.08192–0.08635] → 0.08415 [0.08369–0.08633] s 1.009×, within spread; peak 177MB → 171MB (0.967×)

## banded-2M, threads 4: checksum same
- setup: ins 2.31G → 2.31G (0.999×); wall 0.1697 [0.1675–0.1742] → 0.1711 [0.1654–0.1743] s 1.008×, within spread; peak 720MB → 720MB (1.000×)
- factorize: ins 11.9G → 11.9G (1.000×); wall 0.8423 [0.8279–0.853] → 0.8415 [0.8261–0.8594] s 0.999×, within spread; peak 949MB → 949MB (1.000×)
- apply: ins 348M → 348M (0.998×); wall 0.02919 [0.02669–0.03103] → 0.02868 [0.02804–0.03018] s 0.982×, within spread; peak 949MB → 949MB (1.000×)
- total: ins 14.5G → 14.5G (1.000×); wall 1.043 [1.024–1.048] → 1.036 [1.026–1.062] s 0.994×, within spread; peak 949MB → 949MB (1.000×)

## blocks-256k-of-4, threads 4: checksum same
- setup: ins 57.3G → 57.3G (1.000×); wall 3.953 [3.912–4.03] → 3.947 [3.868–3.993] s 0.999×, within spread; peak 212MB → 204MB (0.964×)
- factorize: ins 3.77G → 3.79G (1.006×); wall 0.1006 [0.09813–0.1269] → 0.1067 [0.09508–0.1159] s 1.060×, within spread; peak 313MB → 313MB (0.998×)
- apply: ins 97.4M → 101M (1.035×); wall 0.002761 [0.002526–0.003061] → 0.003257 [0.002554–0.004328] s 1.179×, within spread; peak 313MB → 313MB (0.998×)
- total: ins 61.2G → 61.3G (1.002×); wall 4.054 [4.041–4.142] → 4.057 [3.978–4.107] s 1.001×, within spread; peak 313MB → 313MB (0.998×)

## blocks-64k-of-8, threads 4: checksum same
- setup: ins 14.5G → 14.6G (1.000×); wall 1.014 [1.003–1.048] → 1.021 [0.9966–1.034] s 1.006×, within spread; peak 156MB → 157MB (1.009×)
- factorize: ins 1.52G → 1.51G (0.989×); wall 0.04468 [0.04219–0.04821] → 0.04361 [0.04027–0.04853] s 0.976×, within spread; peak 198MB → 195MB (0.988×)
- apply: ins 62.6M → 61.9M (0.988×); wall 0.001709 [0.001606–0.001975] → 0.001812 [0.001529–0.001982] s 1.060×, within spread; peak 198MB → 195MB (0.988×)
- total: ins 16.1G → 16.1G (1.000×); wall 1.064 [1.047–1.094] → 1.063 [1.043–1.078] s 0.999×, within spread; peak 198MB → 195MB (0.988×)

## signed-1M, threads 4: checksum same
- setup: ins 1.75G → 1.74G (0.999×); wall 0.1316 [0.127–0.1378] → 0.1355 [0.1294–0.1367] s 1.029×, within spread; peak 339MB → 339MB (1.000×)
- factorize: ins 16.2G → 16.2G (1.000×); wall 1.581 [1.573–1.596] → 1.592 [1.456–1.612] s 1.007×, within spread; peak 1.59GB → 1.59GB (1.001×)
- apply: ins 491M → 491M (1.000×); wall 0.04709 [0.03973–0.04743] → 0.04334 [0.03845–0.04797] s 0.921×, within spread; peak 1.59GB → 1.59GB (1.001×)
- total: ins 18.4G → 18.4G (0.999×); wall 1.757 [1.751–1.774] → 1.767 [1.631–1.792] s 1.005×, within spread; peak 1.59GB → 1.59GB (1.001×)

## small-2k, threads 4: checksum same
- setup: ins 5.26M → 5.41M (1.029×); wall 0.0008503 [0.0008208–0.003863] → 0.0008976 [0.000819–0.002345] s 1.056×, within spread; peak 39.2MB → 39.9MB (1.016×)
- factorize: ins 2.3G → 2.3G (1.000×); wall 0.1444 [0.1417–0.1595] → 0.1447 [0.1419–0.1583] s 1.002×, within spread; peak 49.8MB → 49.4MB (0.992×)
- apply: ins 411k → 417k (1.013×); wall 5.475e-05 [5.417e-05–0.0004216] → 5.775e-05 [5.196e-05–0.0001159] s 1.055×, within spread; peak 49.8MB → 49.4MB (0.992×)
- total: ins 2.31G → 2.31G (1.000×); wall 0.1453 [0.1426–0.1638] → 0.1456 [0.1429–0.1608] s 1.002×, within spread; peak 49.8MB → 49.4MB (0.992×)

