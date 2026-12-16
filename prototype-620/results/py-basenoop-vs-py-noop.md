## ba-100k, threads 4: checksum same
- setup: ins 9.69G → 9.68G (1.000×); wall 0.6352 [0.5963–0.6565] → 0.6511 [0.6231–0.6675] s 1.025×, within spread; peak 91.1MB → 92.4MB (1.013×)
- factorize: ins 1.53G → 1.53G (1.000×); wall 0.1528 [0.1439–0.1563] → 0.152 [0.1456–0.1607] s 0.994×, within spread; peak 149MB → 129MB (0.863×)
- apply: ins 46.6M → 46.5M (0.998×); wall 0.003692 [0.003538–0.003895] → 0.003655 [0.003622–0.003847] s 0.990×, within spread; peak 149MB → 129MB (0.863×)
- total: ins 11.3G → 11.3G (0.999×); wall 0.7874 [0.7562–0.8129] → 0.8085 [0.7875–0.8231] s 1.027×, within spread; peak 149MB → 129MB (0.863×)

## banded-160k, threads 4: checksum same
- setup: ins 186M → 186M (1.000×); wall 0.01458 [0.01404–0.01514] → 0.01442 [0.01416–0.01472] s 0.990×, within spread; peak 109MB → 109MB (0.999×)
- factorize: ins 957M → 959M (1.001×); wall 0.0668 [0.06518–0.06758] → 0.06617 [0.06569–0.06716] s 0.991×, within spread; peak 172MB → 177MB (1.025×)
- apply: ins 30.9M → 30.9M (1.000×); wall 0.002578 [0.002511–0.00283] → 0.002639 [0.002347–0.003028] s 1.023×, within spread; peak 172MB → 177MB (1.025×)
- total: ins 1.18G → 1.18G (1.001×); wall 0.08405 [0.08174–0.08512] → 0.0832 [0.08246–0.0849] s 0.990×, within spread; peak 172MB → 177MB (1.025×)

## banded-2M, threads 4: checksum same
- setup: ins 2.31G → 2.31G (1.001×); wall 0.1684 [0.1667–0.1712] → 0.1686 [0.1668–0.1821] s 1.001×, within spread; peak 721MB → 721MB (1.000×)
- factorize: ins 11.9G → 11.9G (1.001×); wall 0.8365 [0.8178–0.8417] → 0.8443 [0.8239–0.8457] s 1.009×, within spread; peak 952MB → 950MB (0.998×)
- apply: ins 344M → 346M (1.005×); wall 0.02747 [0.02688–0.03067] → 0.02865 [0.02776–0.02877] s 1.043×, within spread; peak 952MB → 950MB (0.998×)
- total: ins 14.5G → 14.5G (1.001×); wall 1.031 [1.017–1.038] → 1.04 [1.019–1.056] s 1.009×, within spread; peak 952MB → 950MB (0.998×)

## blocks-256k-of-4, threads 4: checksum same
- setup: ins 57.3G → 57.7G (1.007×); wall 3.946 [3.889–4.044] → 3.909 [3.796–3.941] s 0.990×, within spread; peak 200MB → 211MB (1.051×)
- factorize: ins 3.84G → 3.78G (0.983×); wall 0.1094 [0.1029–0.1312] → 0.1022 [0.1008–0.107] s 0.934×, within spread; peak 313MB → 319MB (1.018×)
- apply: ins 99.1M → 99M (0.999×); wall 0.002793 [0.002646–0.003116] → 0.002664 [0.002483–0.003857] s 0.954×, within spread; peak 313MB → 319MB (1.018×)
- total: ins 61.3G → 61.6G (1.004×); wall 4.076 [4.001–4.15] → 4.015 [3.899–4.046] s 0.985×, within spread; peak 313MB → 319MB (1.018×)

## blocks-64k-of-8, threads 4: checksum same
- setup: ins 14.5G → 14.5G (1.000×); wall 1.004 [0.9992–1.018] → 1.005 [0.9948–1.026] s 1.001×, within spread; peak 155MB → 157MB (1.015×)
- factorize: ins 1.49G → 1.49G (1.001×); wall 0.04445 [0.04223–0.04888] → 0.04416 [0.0432–0.04712] s 0.993×, within spread; peak 198MB → 195MB (0.988×)
- apply: ins 62.3M → 61.9M (0.994×); wall 0.001809 [0.001688–0.002021] → 0.001736 [0.001693–0.001921] s 0.960×, within spread; peak 198MB → 195MB (0.988×)
- total: ins 16.1G → 16.1G (1.000×); wall 1.05 [1.048–1.064] → 1.05 [1.042–1.073] s 0.999×, within spread; peak 198MB → 195MB (0.988×)

## signed-1M, threads 4: checksum same
- setup: ins 1.75G → 1.75G (1.002×); wall 0.1338 [0.133–0.1398] → 0.1356 [0.1327–0.1403] s 1.014×, within spread; peak 364MB → 365MB (1.003×)
- factorize: ins 16.2G → 16.2G (1.000×); wall 1.596 [1.581–1.602] → 1.583 [1.57–1.607] s 0.992×, within spread; peak 1.59GB → 1.61GB (1.012×)
- apply: ins 487M → 495M (1.016×); wall 0.04245 [0.03866–0.04633] → 0.04724 [0.0411–0.048] s 1.113×, within spread; peak 1.59GB → 1.61GB (1.012×)
- total: ins 18.4G → 18.4G (1.000×); wall 1.77 [1.757–1.782] → 1.766 [1.751–1.79] s 0.998×, within spread; peak 1.59GB → 1.61GB (1.012×)

## small-2k, threads 4: checksum same
- setup: ins 5.27M → 5.35M (1.015×); wall 0.0008382 [0.0008004–0.0008837] → 0.0008553 [0.0008223–0.0009655] s 1.020×, within spread; peak 40.4MB → 41MB (1.016×)
- factorize: ins 2.3G → 2.3G (1.000×); wall 0.1443 [0.1396–0.1447] → 0.1464 [0.1382–0.1569] s 1.014×, within spread; peak 48.4MB → 52.9MB (1.092×)
- apply: ins 412k → 411k (0.998×); wall 5.796e-05 [5.387e-05–5.933e-05] → 5.171e-05 [4.758e-05–5.671e-05] s 0.892×, within spread; peak 48.4MB → 52.9MB (1.092×)
- total: ins 2.31G → 2.31G (1.000×); wall 0.1452 [0.1405–0.1456] → 0.1473 [0.1391–0.1577] s 1.015×, within spread; peak 48.4MB → 52.9MB (1.092×)

