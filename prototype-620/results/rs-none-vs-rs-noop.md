## ba-100k, threads 4: checksum same
- setup: ins 17.3M → 17.4M (1.004×); wall 0.002943 [0.002799–0.003096] → 0.00304 [0.002723–0.003364] s 1.033×, within spread; peak 30.3MB → 30.3MB (1.000×)
- factorize: ins 1.4G → 1.4G (1.000×); wall 0.1309 [0.1244–0.1362] → 0.1374 [0.1298–0.1377] s 1.049×, within spread; peak 83MB → 84.9MB (1.023×)
- apply: ins 46.1M → 46.1M (1.000×); wall 0.003445 [0.003365–0.003473] → 0.003479 [0.003425–0.003635] s 1.010×, within spread; peak 83MB → 84.9MB (1.023×)
- total: ins 1.47G → 1.47G (1.000×); wall 0.1373 [0.1308–0.1427] → 0.1438 [0.1362–0.1441] s 1.048×, within spread; peak 83MB → 84.9MB (1.023×)

## banded-160k, threads 4: checksum same
- setup: ins 32M → 32.1M (1.003×); wall 0.005315 [0.004862–0.005497] → 0.005198 [0.004989–0.005535] s 0.978×, within spread; peak 55.3MB → 55.3MB (1.000×)
- factorize: ins 770M → 771M (1.002×); wall 0.0546 [0.05288–0.05551] → 0.05296 [0.05279–0.0553] s 0.970×, within spread; peak 121MB → 123MB (1.014×)
- apply: ins 27.1M → 27.1M (1.000×); wall 0.002118 [0.002053–0.002213] → 0.002077 [0.002058–0.002177] s 0.981×, within spread; peak 121MB → 123MB (1.014×)
- total: ins 829M → 831M (1.002×); wall 0.06186 [0.06025–0.06303] → 0.06055 [0.06015–0.06262] s 0.979×, within spread; peak 121MB → 123MB (1.014×)

## banded-2M, threads 4: checksum same
- setup: ins 395M → 396M (1.001×); wall 0.06413 [0.0612–0.06523] → 0.06488 [0.06173–0.06564] s 1.012×, within spread; peak 674MB → 674MB (1.000×)
- factorize: ins 9.63G → 9.63G (1.000×); wall 0.6937 [0.6806–0.6983] → 0.6919 [0.676–0.6949] s 0.997×, within spread; peak 1.51GB → 1.5GB (1.000×)
- apply: ins 338M → 338M (1.000×); wall 0.0269 [0.02598–0.02758] → 0.02668 [0.02582–0.02684] s 0.992×, within spread; peak 1.51GB → 1.5GB (1.000×)
- total: ins 10.4G → 10.4G (1.000×); wall 0.7847 [0.7678–0.7906] → 0.7834 [0.7636–0.7873] s 0.998×, within spread; peak 1.51GB → 1.5GB (1.000×)

## blocks-256k-of-4, threads 4: checksum same
- setup: ins 74.3M → 74.5M (1.003×); wall 0.01181 [0.01168–0.01207] → 0.01209 [0.01159–0.01226] s 1.024×, within spread; peak 127MB → 127MB (1.000×)
- factorize: ins 2.33G → 2.32G (0.997×); wall 0.0662 [0.05888–0.07016] → 0.06464 [0.05981–0.06582] s 0.976×, within spread; peak 254MB → 256MB (1.008×)
- apply: ins 93.9M → 93.9M (1.000×); wall 0.001551 [0.001467–0.001641] → 0.001647 [0.00153–0.001907] s 1.062×, within spread; peak 254MB → 256MB (1.008×)
- total: ins 2.5G → 2.49G (0.997×); wall 0.07982 [0.07215–0.08348] → 0.07877 [0.07293–0.07946] s 0.987×, within spread; peak 254MB → 256MB (1.008×)

## blocks-64k-of-8, threads 4: checksum same
- setup: ins 48.8M → 48.4M (0.993×); wall 0.007983 [0.007887–0.008152] → 0.007847 [0.007653–0.007886] s 0.983×, faster beyond spread; peak 83.4MB → 83.4MB (1.000×)
- factorize: ins 1.01G → 1.01G (1.002×); wall 0.03027 [0.02973–0.03038] → 0.03071 [0.02981–0.03149] s 1.015×, within spread; peak 161MB → 161MB (0.998×)
- apply: ins 59M → 59.1M (1.002×); wall 0.001486 [0.001322–0.001539] → 0.001417 [0.00132–0.001555] s 0.954×, within spread; peak 161MB → 161MB (0.998×)
- total: ins 1.11G → 1.12G (1.001×); wall 0.03969 [0.03919–0.03991] → 0.03991 [0.0389–0.04069] s 1.006×, within spread; peak 161MB → 161MB (0.998×)

## signed-1M, threads 4: checksum same
- setup: ins 198M → 198M (1.001×); wall 0.03165 [0.03073–0.03352] → 0.03203 [0.03131–0.03253] s 1.012×, within spread; peak 338MB → 338MB (1.000×)
- factorize: ins 14.5G → 14.5G (1.000×); wall 1.424 [1.397–1.447] → 1.398 [1.391–1.43] s 0.982×, within spread; peak 1.4GB → 1.4GB (1.000×)
- apply: ins 463M → 463M (1.000×); wall 0.03518 [0.03496–0.03612] → 0.03516 [0.03493–0.03784] s 0.999×, within spread; peak 1.4GB → 1.4GB (1.000×)
- total: ins 15.1G → 15.1G (1.000×); wall 1.492 [1.464–1.513] → 1.465 [1.458–1.501] s 0.982×, within spread; peak 1.4GB → 1.4GB (1.000×)

## small-2k, threads 4: checksum same
- setup: ins 909k → 766k (0.843×); wall 0.0001075 [9.367e-05–0.0001213] → 0.0001252 [9.575e-05–0.0001416] s 1.165×, within spread; peak 2.15MB → 2.15MB (1.000×)
- factorize: ins 1.87G → 1.87G (1.001×); wall 0.1233 [0.1211–0.1417] → 0.1238 [0.1223–0.1257] s 1.005×, within spread; peak 6.52MB → 5.19MB (0.796×)
- apply: ins 381k → 381k (1.000×); wall 3.908e-05 [3.579e-05–4.312e-05] → 4.15e-05 [3.917e-05–4.475e-05] s 1.062×, within spread; peak 6.52MB → 5.19MB (0.796×)
- total: ins 1.87G → 1.87G (1.001×); wall 0.1234 [0.1212–0.1419] → 0.124 [0.1224–0.1259] s 1.005×, within spread; peak 6.52MB → 5.19MB (0.796×)

