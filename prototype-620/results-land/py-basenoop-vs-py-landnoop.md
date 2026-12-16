## ba-100k, threads 4: checksum same, re-time: load 7.6–12.4
- setup: ins 9.68G → 9.68G (1.001×); wall 0.6499 [0.6186–0.7034] → 0.6462 [0.6224–0.7901] s 0.994×, within spread; peak 93.9MB → 94.4MB (1.005×)
- factorize: ins 1.53G → 1.53G (0.999×); wall 0.1683 [0.1505–0.1797] → 0.1476 [0.1469–0.1517] s 0.877×, within spread; peak 148MB → 138MB (0.935×)
- apply: ins 46.7M → 46.8M (1.003×); wall 0.003617 [0.003588–0.007404] → 0.003738 [0.003583–0.004004] s 1.034×, within spread; peak 148MB → 138MB (0.935×)
- total: ins 11.3G → 11.3G (1.000×); wall 0.8045 [0.7933–0.8678] → 0.7987 [0.7736–0.9412] s 0.993×, within spread; peak 148MB → 138MB (0.935×)

## banded-160k, threads 4: checksum same
- setup: ins 186M → 191M (1.030×); wall 0.01466 [0.01392–0.01532] → 0.01507 [0.01428–0.01557] s 1.028×, within spread; peak 108MB → 111MB (1.026×)
- factorize: ins 959M → 961M (1.002×); wall 0.06721 [0.06573–0.07062] → 0.06709 [0.06609–0.06926] s 0.998×, within spread; peak 177MB → 178MB (1.007×)
- apply: ins 31.2M → 30.9M (0.992×); wall 0.002619 [0.00255–0.00276] → 0.00257 [0.002219–0.005294] s 0.981×, within spread; peak 177MB → 178MB (1.007×)
- total: ins 1.18G → 1.18G (1.004×); wall 0.08375 [0.08235–0.0887] → 0.08452 [0.08294–0.08794] s 1.009×, within spread; peak 177MB → 178MB (1.007×)

## banded-2M, threads 4: checksum same, re-time: load 7.2–14.1
- setup: ins 2.31G → 2.31G (0.999×); wall 0.1771 [0.1692–0.1999] → 0.1762 [0.1699–0.1971] s 0.995×, within spread; peak 721MB → 721MB (1.000×)
- factorize: ins 11.9G → 11.9G (1.000×); wall 0.848 [0.8371–0.9138] → 0.8486 [0.8351–0.8997] s 1.001×, within spread; peak 951MB → 950MB (1.000×)
- apply: ins 344M → 344M (1.000×); wall 0.02801 [0.02789–0.03316] → 0.02814 [0.02786–0.03335] s 1.004×, within spread; peak 951MB → 950MB (1.000×)
- total: ins 14.5G → 14.5G (0.999×); wall 1.053 [1.034–1.147] → 1.053 [1.037–1.13] s 1.000×, within spread; peak 951MB → 950MB (1.000×)

## blocks-256k-of-4, threads 4: checksum same, re-time: load 7.3–13.3
- setup: ins 57.3G → 57.3G (1.000×); wall 3.936 [3.915–4.612] → 3.925 [3.892–5.225] s 0.997×, within spread; peak 214MB → 200MB (0.932×)
- factorize: ins 3.78G → 3.81G (1.009×); wall 0.1138 [0.1027–0.1382] → 0.1164 [0.09905–0.1904] s 1.024×, within spread; peak 317MB → 308MB (0.971×)
- apply: ins 97.6M → 99.4M (1.018×); wall 0.002847 [0.002528–0.003846] → 0.002936 [0.00255–0.006126] s 1.031×, within spread; peak 317MB → 308MB (0.971×)
- total: ins 61.2G → 61.2G (1.000×); wall 4.057 [4.021–4.754] → 4.063 [4.004–5.421] s 1.001×, within spread; peak 317MB → 308MB (0.971×)

## blocks-64k-of-8, threads 4: checksum same, re-time: load 7.3–13.3
- setup: ins 14.5G → 14.6G (1.001×); wall 1.017 [1.004–1.095] → 1.036 [0.9971–1.11] s 1.019×, within spread; peak 158MB → 158MB (1.003×)
- factorize: ins 1.52G → 1.53G (1.008×); wall 0.05685 [0.04646–0.06056] → 0.04595 [0.04198–0.06676] s 0.808×, within spread; peak 203MB → 208MB (1.025×)
- apply: ins 62.1M → 62M (0.998×); wall 0.00215 [0.001654–0.002978] → 0.00186 [0.00169–0.002881] s 0.865×, within spread; peak 203MB → 208MB (1.025×)
- total: ins 16.1G → 16.1G (1.001×); wall 1.081 [1.053–1.157] → 1.084 [1.042–1.167] s 1.003×, within spread; peak 203MB → 208MB (1.025×)

## signed-1M, threads 4: checksum same, re-time: load 7.3–12.4
- setup: ins 1.76G → 1.76G (0.998×); wall 0.137 [0.1315–0.1442] → 0.1366 [0.1341–0.1595] s 0.997×, within spread; peak 376MB → 370MB (0.984×)
- factorize: ins 16.2G → 16.2G (1.001×); wall 1.593 [1.581–1.679] → 1.595 [1.577–1.659] s 1.001×, within spread; peak 1.61GB → 1.6GB (0.993×)
- apply: ins 473M → 471M (0.996×); wall 0.03934 [0.03838–0.05257] → 0.04049 [0.03838–0.05776] s 1.029×, within spread; peak 1.61GB → 1.6GB (0.993×)
- total: ins 18.4G → 18.4G (1.002×); wall 1.768 [1.752–1.869] → 1.773 [1.751–1.876] s 1.003×, within spread; peak 1.61GB → 1.6GB (0.993×)

## small-2k, threads 4: checksum same
- setup: ins 5.43M → 5.26M (0.968×); wall 0.000857 [0.0008197–0.002243] → 0.0008376 [0.0008045–0.0008971] s 0.977×, within spread; peak 43.1MB → 42.4MB (0.985×)
- factorize: ins 2.3G → 2.3G (0.999×); wall 0.1469 [0.1442–0.1499] → 0.1443 [0.1429–0.1475] s 0.982×, within spread; peak 49.7MB → 51.6MB (1.039×)
- apply: ins 411k → 412k (1.001×); wall 5.575e-05 [5.146e-05–0.0003921] → 5.5e-05 [5.188e-05–0.0001231] s 0.987×, within spread; peak 49.7MB → 51.6MB (1.039×)
- total: ins 2.31G → 2.3G (0.999×); wall 0.1485 [0.1451–0.1509] → 0.1452 [0.1439–0.1484] s 0.978×, within spread; peak 49.7MB → 51.6MB (1.039×)

