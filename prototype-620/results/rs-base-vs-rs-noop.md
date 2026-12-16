## ba-100k, threads 4: checksum same
- setup: ins 17.5M → 17.4M (0.993×); wall 0.002929 [0.002798–0.003095] → 0.00304 [0.002723–0.003364] s 1.038×, within spread; peak 30.3MB → 30.3MB (1.000×)
- factorize: ins 1.4G → 1.4G (0.999×); wall 0.1358 [0.1297–0.1605] → 0.1374 [0.1298–0.1377] s 1.012×, within spread; peak 81.4MB → 84.9MB (1.043×)
- apply: ins 46.1M → 46.1M (1.000×); wall 0.003502 [0.003369–0.003567] → 0.003479 [0.003425–0.003635] s 0.993×, within spread; peak 81.4MB → 84.9MB (1.043×)
- total: ins 1.47G → 1.47G (0.999×); wall 0.1419 [0.1362–0.1672] → 0.1438 [0.1362–0.1441] s 1.013×, within spread; peak 81.4MB → 84.9MB (1.043×)

## banded-160k, threads 4: checksum same
- setup: ins 32.2M → 32.1M (0.995×); wall 0.00544 [0.005105–0.005555] → 0.005198 [0.004989–0.005535] s 0.955×, within spread; peak 55.3MB → 55.3MB (1.000×)
- factorize: ins 772M → 771M (0.999×); wall 0.05432 [0.05192–0.05636] → 0.05296 [0.05279–0.0553] s 0.975×, within spread; peak 122MB → 123MB (1.003×)
- apply: ins 27.1M → 27.1M (1.000×); wall 0.002159 [0.002059–0.002205] → 0.002077 [0.002058–0.002177] s 0.962×, within spread; peak 122MB → 123MB (1.003×)
- total: ins 831M → 831M (0.999×); wall 0.06184 [0.05953–0.06366] → 0.06055 [0.06015–0.06262] s 0.979×, within spread; peak 122MB → 123MB (1.003×)

## banded-2M, threads 4: checksum same
- setup: ins 396M → 396M (1.000×); wall 0.06451 [0.06325–0.06727] → 0.06488 [0.06173–0.06564] s 1.006×, within spread; peak 674MB → 674MB (1.000×)
- factorize: ins 9.65G → 9.63G (0.998×); wall 0.6896 [0.6745–0.6942] → 0.6919 [0.676–0.6949] s 1.003×, within spread; peak 1.5GB → 1.5GB (1.000×)
- apply: ins 338M → 338M (1.000×); wall 0.02662 [0.02574–0.02706] → 0.02668 [0.02582–0.02684] s 1.002×, within spread; peak 1.5GB → 1.5GB (1.000×)
- total: ins 10.4G → 10.4G (0.998×); wall 0.7801 [0.7635–0.7886] → 0.7834 [0.7636–0.7873] s 1.004×, within spread; peak 1.5GB → 1.5GB (1.000×)

## blocks-256k-of-4, threads 4: checksum same
- setup: ins 74.4M → 74.5M (1.001×); wall 0.0118 [0.0115–0.01209] → 0.01209 [0.01159–0.01226] s 1.024×, within spread; peak 127MB → 127MB (1.000×)
- factorize: ins 2.34G → 2.32G (0.993×); wall 0.0727 [0.06341–0.07361] → 0.06464 [0.05981–0.06582] s 0.889×, within spread; peak 256MB → 256MB (0.999×)
- apply: ins 93.9M → 93.9M (1.000×); wall 0.001931 [0.001494–0.002296] → 0.001647 [0.00153–0.001907] s 0.853×, within spread; peak 256MB → 256MB (0.999×)
- total: ins 2.51G → 2.49G (0.994×); wall 0.08633 [0.07743–0.0874] → 0.07877 [0.07293–0.07946] s 0.912×, within spread; peak 256MB → 256MB (0.999×)

## blocks-64k-of-8, threads 4: checksum same
- setup: ins 48.5M → 48.4M (0.997×); wall 0.007961 [0.00783–0.008723] → 0.007847 [0.007653–0.007886] s 0.986×, within spread; peak 83.4MB → 83.4MB (1.000×)
- factorize: ins 1.01G → 1.01G (1.000×); wall 0.03037 [0.02986–0.03134] → 0.03071 [0.02981–0.03149] s 1.011×, within spread; peak 161MB → 161MB (0.996×)
- apply: ins 59.1M → 59.1M (1.000×); wall 0.001487 [0.00136–0.001604] → 0.001417 [0.00132–0.001555] s 0.953×, within spread; peak 161MB → 161MB (0.996×)
- total: ins 1.12G → 1.12G (1.000×); wall 0.03993 [0.03921–0.04159] → 0.03991 [0.0389–0.04069] s 0.999×, within spread; peak 161MB → 161MB (0.996×)

## signed-1M, threads 4: checksum same
- setup: ins 198M → 198M (1.000×); wall 0.03127 [0.03057–0.05119] → 0.03203 [0.03131–0.03253] s 1.024×, within spread; peak 338MB → 338MB (1.000×)
- factorize: ins 14.5G → 14.5G (0.999×); wall 1.401 [1.39–1.415] → 1.398 [1.391–1.43] s 0.998×, within spread; peak 1.4GB → 1.4GB (1.000×)
- apply: ins 463M → 463M (1.000×); wall 0.03542 [0.03529–0.03734] → 0.03516 [0.03493–0.03784] s 0.992×, within spread; peak 1.4GB → 1.4GB (1.000×)
- total: ins 15.1G → 15.1G (0.999×); wall 1.469 [1.456–1.494] → 1.465 [1.458–1.501] s 0.997×, within spread; peak 1.4GB → 1.4GB (1.000×)

## small-2k, threads 4: checksum same
- setup: ins 841k → 766k (0.911×); wall 0.0001323 [0.0001188–0.0002983] → 0.0001252 [9.575e-05–0.0001416] s 0.946×, within spread; peak 2.16MB → 2.15MB (0.992×)
- factorize: ins 1.88G → 1.87G (0.999×); wall 0.1233 [0.1183–0.1243] → 0.1238 [0.1223–0.1257] s 1.004×, within spread; peak 5.19MB → 5.19MB (1.000×)
- apply: ins 376k → 381k (1.013×); wall 4.021e-05 [3.375e-05–4.167e-05] → 4.15e-05 [3.917e-05–4.475e-05] s 1.032×, within spread; peak 5.19MB → 5.19MB (1.000×)
- total: ins 1.88G → 1.87G (0.999×); wall 0.1235 [0.1184–0.1247] → 0.124 [0.1224–0.1259] s 1.004×, within spread; peak 5.19MB → 5.19MB (1.000×)

