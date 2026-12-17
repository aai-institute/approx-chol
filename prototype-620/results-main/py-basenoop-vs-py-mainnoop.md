## ba-100k, threads 4: checksum same
- setup: ins 9.69G → 9.66G (0.997×); wall 0.6515 [0.6235–0.6592] → 0.6256 [0.6135–0.6629] s 0.960×, within spread; peak 91.5MB → 88.5MB (0.967×)
- factorize: ins 1.53G → 1.53G (1.001×); wall 0.1488 [0.1412–0.1531] → 0.1441 [0.142–0.1493] s 0.969×, within spread; peak 128MB → 137MB (1.076×)
- apply: ins 46.7M → 46.5M (0.998×); wall 0.003709 [0.003607–0.003746] → 0.003769 [0.003493–0.003895] s 1.016×, within spread; peak 128MB → 137MB (1.076×)
- total: ins 11.3G → 11.2G (0.998×); wall 0.8043 [0.7683–0.8161] → 0.7784 [0.7593–0.8096] s 0.968×, within spread; peak 128MB → 137MB (1.076×)

## banded-160k, threads 4: checksum same
- setup: ins 186M → 189M (1.018×); wall 0.01424 [0.01333–0.01491] → 0.01407 [0.01366–0.01453] s 0.988×, within spread; peak 109MB → 110MB (1.015×)
- factorize: ins 961M → 960M (0.999×); wall 0.06508 [0.06362–0.08771] → 0.06482 [0.06368–0.06813] s 0.996×, within spread; peak 178MB → 177MB (0.992×)
- apply: ins 30.9M → 27.9M (0.901×); wall 0.002512 [0.002263–0.002575] → 0.002349 [0.002123–0.002633] s 0.935×, within spread; peak 178MB → 177MB (0.992×)
- total: ins 1.18G → 1.18G (1.001×); wall 0.0816 [0.07938–0.1047] → 0.08108 [0.07946–0.08493] s 0.994×, within spread; peak 178MB → 177MB (0.992×)

## banded-2M, threads 4: checksum same
- setup: ins 2.31G → 2.31G (1.000×); wall 0.1726 [0.168–0.1767] → 0.1712 [0.1671–0.1723] s 0.992×, within spread; peak 719MB → 718MB (0.999×)
- factorize: ins 11.9G → 11.9G (0.999×); wall 0.8297 [0.8218–0.8503] → 0.8362 [0.8298–0.8733] s 1.008×, within spread; peak 949MB → 948MB (1.000×)
- apply: ins 358M → 358M (0.999×); wall 0.03134 [0.02841–0.03341] → 0.03205 [0.02894–0.03424] s 1.022×, within spread; peak 949MB → 948MB (1.000×)
- total: ins 14.6G → 14.6G (1.000×); wall 1.034 [1.025–1.05] → 1.037 [1.032–1.08] s 1.003×, within spread; peak 949MB → 948MB (1.000×)

## blocks-256k-of-4, threads 4: checksum same
- setup: ins 57.3G → 57.3G (0.999×); wall 3.912 [3.839–3.972] → 3.867 [3.838–3.893] s 0.988×, within spread; peak 212MB → 204MB (0.960×)
- factorize: ins 3.73G → 3.7G (0.992×); wall 0.1036 [0.09165–0.1089] → 0.09883 [0.09487–0.127] s 0.954×, within spread; peak 316MB → 309MB (0.977×)
- apply: ins 98.8M → 97.6M (0.988×); wall 0.002714 [0.002512–0.003375] → 0.002695 [0.002579–0.003298] s 0.993×, within spread; peak 316MB → 309MB (0.977×)
- total: ins 61.1G → 61.1G (0.999×); wall 4.01 [3.946–4.084] → 3.982 [3.936–3.997] s 0.993×, within spread; peak 316MB → 309MB (0.977×)

## blocks-64k-of-8, threads 4: checksum same
- setup: ins 14.6G → 14.5G (0.998×); wall 0.9876 [0.9713–1.011] → 0.9977 [0.9897–1.01] s 1.010×, within spread; peak 144MB → 154MB (1.063×)
- factorize: ins 1.51G → 1.51G (0.999×); wall 0.04521 [0.04144–0.05005] → 0.04537 [0.04223–0.04962] s 1.004×, within spread; peak 197MB → 200MB (1.015×)
- apply: ins 62M → 61.6M (0.993×); wall 0.001801 [0.001446–0.001879] → 0.00165 [0.001609–0.002037] s 0.916×, within spread; peak 197MB → 200MB (1.015×)
- total: ins 16.1G → 16.1G (0.999×); wall 1.035 [1.017–1.057] → 1.043 [1.034–1.061] s 1.008×, within spread; peak 197MB → 200MB (1.015×)

## signed-1M, threads 4: checksum same
- setup: ins 1.75G → 1.74G (0.995×); wall 0.1363 [0.1324–0.1486] → 0.133 [0.1309–0.1356] s 0.975×, within spread; peak 361MB → 354MB (0.979×)
- factorize: ins 16.3G → 16.3G (1.001×); wall 1.595 [1.497–1.614] → 1.588 [1.574–1.626] s 0.995×, within spread; peak 1.6GB → 1.59GB (0.995×)
- apply: ins 507M → 511M (1.008×); wall 0.04985 [0.04969–0.0512] → 0.05003 [0.04511–0.05093] s 1.004×, within spread; peak 1.6GB → 1.59GB (0.995×)
- total: ins 18.5G → 18.5G (1.001×); wall 1.781 [1.683–1.798] → 1.774 [1.752–1.808] s 0.996×, within spread; peak 1.6GB → 1.59GB (0.995×)

## small-2k, threads 4: checksum same
- setup: ins 5.29M → 5.25M (0.992×); wall 0.0008193 [0.0007561–0.003966] → 0.000836 [0.0007572–0.002552] s 1.020×, within spread; peak 39.3MB → 38.7MB (0.985×)
- factorize: ins 2.3G → 2.3G (1.000×); wall 0.1431 [0.1394–0.1566] → 0.143 [0.1397–0.1686] s 0.999×, within spread; peak 46.7MB → 53.6MB (1.148×)
- apply: ins 412k → 411k (0.998×); wall 5.579e-05 [4.854e-05–0.0001104] → 5.942e-05 [5.321e-05–0.0001231] s 1.065×, within spread; peak 46.7MB → 53.6MB (1.148×)
- total: ins 2.31G → 2.31G (1.000×); wall 0.144 [0.1402–0.1607] → 0.1439 [0.1406–0.1698] s 0.999×, within spread; peak 46.7MB → 53.6MB (1.148×)

