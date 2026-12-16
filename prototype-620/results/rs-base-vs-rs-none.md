## ba-100k, threads 4: checksum same
- setup: ins 17.5M → 17.3M (0.988×); wall 0.002929 [0.002798–0.003095] → 0.002943 [0.002799–0.003096] s 1.005×, within spread; peak 30.3MB → 30.3MB (1.000×)
- factorize: ins 1.4G → 1.4G (0.999×); wall 0.1358 [0.1297–0.1605] → 0.1309 [0.1244–0.1362] s 0.964×, within spread; peak 81.4MB → 83MB (1.020×)
- apply: ins 46.1M → 46.1M (1.000×); wall 0.003502 [0.003369–0.003567] → 0.003445 [0.003365–0.003473] s 0.984×, within spread; peak 81.4MB → 83MB (1.020×)
- total: ins 1.47G → 1.47G (0.999×); wall 0.1419 [0.1362–0.1672] → 0.1373 [0.1308–0.1427] s 0.967×, within spread; peak 81.4MB → 83MB (1.020×)

## banded-160k, threads 4: checksum same
- setup: ins 32.2M → 32M (0.992×); wall 0.00544 [0.005105–0.005555] → 0.005315 [0.004862–0.005497] s 0.977×, within spread; peak 55.3MB → 55.3MB (0.999×)
- factorize: ins 772M → 770M (0.998×); wall 0.05432 [0.05192–0.05636] → 0.0546 [0.05288–0.05551] s 1.005×, within spread; peak 122MB → 121MB (0.989×)
- apply: ins 27.1M → 27.1M (1.000×); wall 0.002159 [0.002059–0.002205] → 0.002118 [0.002053–0.002213] s 0.981×, within spread; peak 122MB → 121MB (0.989×)
- total: ins 831M → 829M (0.997×); wall 0.06184 [0.05953–0.06366] → 0.06186 [0.06025–0.06303] s 1.000×, within spread; peak 122MB → 121MB (0.989×)

## banded-2M, threads 4: checksum same
- setup: ins 396M → 395M (0.999×); wall 0.06451 [0.06325–0.06727] → 0.06413 [0.0612–0.06523] s 0.994×, within spread; peak 674MB → 674MB (1.000×)
- factorize: ins 9.65G → 9.63G (0.998×); wall 0.6896 [0.6745–0.6942] → 0.6937 [0.6806–0.6983] s 1.006×, within spread; peak 1.5GB → 1.51GB (1.000×)
- apply: ins 338M → 338M (1.000×); wall 0.02662 [0.02574–0.02706] → 0.0269 [0.02598–0.02758] s 1.010×, within spread; peak 1.5GB → 1.51GB (1.000×)
- total: ins 10.4G → 10.4G (0.998×); wall 0.7801 [0.7635–0.7886] → 0.7847 [0.7678–0.7906] s 1.006×, within spread; peak 1.5GB → 1.51GB (1.000×)

## blocks-256k-of-4, threads 4: checksum same
- setup: ins 74.4M → 74.3M (0.998×); wall 0.0118 [0.0115–0.01209] → 0.01181 [0.01168–0.01207] s 1.000×, within spread; peak 127MB → 127MB (1.000×)
- factorize: ins 2.34G → 2.33G (0.996×); wall 0.0727 [0.06341–0.07361] → 0.0662 [0.05888–0.07016] s 0.911×, within spread; peak 256MB → 254MB (0.991×)
- apply: ins 93.9M → 93.9M (1.000×); wall 0.001931 [0.001494–0.002296] → 0.001551 [0.001467–0.001641] s 0.803×, within spread; peak 256MB → 254MB (0.991×)
- total: ins 2.51G → 2.5G (0.996×); wall 0.08633 [0.07743–0.0874] → 0.07982 [0.07215–0.08348] s 0.925×, within spread; peak 256MB → 254MB (0.991×)

## blocks-64k-of-8, threads 4: checksum same
- setup: ins 48.5M → 48.8M (1.005×); wall 0.007961 [0.00783–0.008723] → 0.007983 [0.007887–0.008152] s 1.003×, within spread; peak 83.4MB → 83.4MB (1.000×)
- factorize: ins 1.01G → 1.01G (0.998×); wall 0.03037 [0.02986–0.03134] → 0.03027 [0.02973–0.03038] s 0.997×, within spread; peak 161MB → 161MB (0.997×)
- apply: ins 59.1M → 59M (0.998×); wall 0.001487 [0.00136–0.001604] → 0.001486 [0.001322–0.001539] s 0.999×, within spread; peak 161MB → 161MB (0.997×)
- total: ins 1.12G → 1.11G (0.998×); wall 0.03993 [0.03921–0.04159] → 0.03969 [0.03919–0.03991] s 0.994×, within spread; peak 161MB → 161MB (0.997×)

## signed-1M, threads 4: checksum same
- setup: ins 198M → 198M (0.999×); wall 0.03127 [0.03057–0.05119] → 0.03165 [0.03073–0.03352] s 1.012×, within spread; peak 338MB → 338MB (1.000×)
- factorize: ins 14.5G → 14.5G (0.999×); wall 1.401 [1.39–1.415] → 1.424 [1.397–1.447] s 1.016×, within spread; peak 1.4GB → 1.4GB (1.000×)
- apply: ins 463M → 463M (1.000×); wall 0.03542 [0.03529–0.03734] → 0.03518 [0.03496–0.03612] s 0.993×, within spread; peak 1.4GB → 1.4GB (1.000×)
- total: ins 15.1G → 15.1G (0.999×); wall 1.469 [1.456–1.494] → 1.492 [1.464–1.513] s 1.016×, within spread; peak 1.4GB → 1.4GB (1.000×)

## small-2k, threads 4: checksum same
- setup: ins 841k → 909k (1.081×); wall 0.0001323 [0.0001188–0.0002983] → 0.0001075 [9.367e-05–0.0001213] s 0.813×, within spread; peak 2.16MB → 2.15MB (0.992×)
- factorize: ins 1.88G → 1.87G (0.998×); wall 0.1233 [0.1183–0.1243] → 0.1233 [0.1211–0.1417] s 0.999×, within spread; peak 5.19MB → 6.52MB (1.256×)
- apply: ins 376k → 381k (1.013×); wall 4.021e-05 [3.375e-05–4.167e-05] → 3.908e-05 [3.579e-05–4.312e-05] s 0.972×, within spread; peak 5.19MB → 6.52MB (1.256×)
- total: ins 1.88G → 1.87G (0.998×); wall 0.1235 [0.1184–0.1247] → 0.1234 [0.1212–0.1419] s 0.999×, within spread; peak 5.19MB → 6.52MB (1.256×)

