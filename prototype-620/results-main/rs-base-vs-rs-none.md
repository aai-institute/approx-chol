## ba-100k, threads 4: checksum same
- setup: ins 17.4M → 17.3M (0.995×); wall 0.002929 [0.002864–0.005753] → 0.003043 [0.002873–0.00315] s 1.039×, within spread; peak 30.4MB → 30.3MB (0.999×)
- factorize: ins 1.4G → 1.4G (1.000×); wall 0.1315 [0.1234–0.138] → 0.1347 [0.1315–0.1401] s 1.024×, within spread; peak 84.9MB → 84.3MB (0.993×)
- apply: ins 46.1M → 46.1M (1.000×); wall 0.00347 [0.003339–0.003611] → 0.003397 [0.003336–0.003548] s 0.979×, within spread; peak 84.9MB → 84.3MB (0.993×)
- total: ins 1.47G → 1.47G (1.000×); wall 0.138 [0.1296–0.1443] → 0.1411 [0.1378–0.1466] s 1.023×, within spread; peak 84.9MB → 84.3MB (0.993×)

## banded-160k, threads 4: checksum same
- setup: ins 32.2M → 32M (0.991×); wall 0.005219 [0.004969–0.008904] → 0.005047 [0.004931–0.005218] s 0.967×, within spread; peak 55.3MB → 55.3MB (0.999×)
- factorize: ins 772M → 770M (0.997×); wall 0.05333 [0.05244–0.05367] → 0.05255 [0.0521–0.05369] s 0.985×, within spread; peak 118MB → 122MB (1.037×)
- apply: ins 27.1M → 27.1M (1.000×); wall 0.002087 [0.002047–0.002196] → 0.002108 [0.00208–0.002124] s 1.010×, within spread; peak 118MB → 122MB (1.037×)
- total: ins 831M → 829M (0.997×); wall 0.06082 [0.05945–0.06443] → 0.05989 [0.05923–0.0608] s 0.985×, within spread; peak 118MB → 122MB (1.037×)

## banded-2M, threads 4: checksum same
- setup: ins 395M → 395M (1.002×); wall 0.06212 [0.05856–0.08114] → 0.06182 [0.06027–0.0634] s 0.995×, within spread; peak 674MB → 674MB (1.000×)
- factorize: ins 9.67G → 9.64G (0.997×); wall 0.689 [0.6822–0.7162] → 0.6849 [0.6827–0.709] s 0.994×, within spread; peak 1.5GB → 1.5GB (1.000×)
- apply: ins 342M → 341M (0.998×); wall 0.02764 [0.02569–0.02882] → 0.0271 [0.02655–0.02861] s 0.981×, within spread; peak 1.5GB → 1.5GB (1.000×)
- total: ins 10.4G → 10.4G (0.998×); wall 0.7775 [0.7704–0.8262] → 0.7719 [0.771–0.801] s 0.993×, within spread; peak 1.5GB → 1.5GB (1.000×)

## blocks-256k-of-4, threads 4: checksum same
- setup: ins 74.5M → 74.3M (0.997×); wall 0.01196 [0.01163–0.02059] → 0.01181 [0.01168–0.01205] s 0.987×, within spread; peak 127MB → 127MB (1.000×)
- factorize: ins 2.33G → 2.33G (0.999×); wall 0.06868 [0.06088–0.07546] → 0.0686 [0.05689–0.07057] s 0.999×, within spread; peak 256MB → 251MB (0.981×)
- apply: ins 94M → 93.9M (0.999×); wall 0.001541 [0.001425–0.001828] → 0.001535 [0.001448–0.00167] s 0.997×, within spread; peak 256MB → 251MB (0.981×)
- total: ins 2.51G → 2.5G (0.995×); wall 0.0833 [0.08039–0.08898] → 0.08194 [0.0701–0.08407] s 0.984×, within spread; peak 256MB → 251MB (0.981×)

## blocks-64k-of-8, threads 4: checksum same
- setup: ins 48.7M → 48.5M (0.996×); wall 0.007961 [0.007731–0.01374] → 0.007919 [0.007392–0.008287] s 0.995×, within spread; peak 83.4MB → 83.4MB (1.000×)
- factorize: ins 1.01G → 1.01G (1.000×); wall 0.03041 [0.02988–0.03054] → 0.02966 [0.02893–0.03083] s 0.975×, within spread; peak 163MB → 163MB (0.997×)
- apply: ins 59M → 59.1M (1.002×); wall 0.001468 [0.001355–0.001547] → 0.001369 [0.00129–0.001465] s 0.933×, within spread; peak 163MB → 163MB (0.997×)
- total: ins 1.12G → 1.11G (0.996×); wall 0.03992 [0.03916–0.04533] → 0.03883 [0.03779–0.04049] s 0.973×, within spread; peak 163MB → 163MB (0.997×)

## signed-1M, threads 4: checksum same
- setup: ins 199M → 198M (0.994×); wall 0.03138 [0.03121–0.04466] → 0.03183 [0.03078–0.03191] s 1.014×, within spread; peak 338MB → 338MB (1.000×)
- factorize: ins 14.5G → 14.5G (0.998×); wall 1.401 [1.397–1.423] → 1.419 [1.393–1.42] s 1.013×, within spread; peak 1.4GB → 1.4GB (1.000×)
- apply: ins 472M → 476M (1.008×); wall 0.0384 [0.03556–0.04184] → 0.03879 [0.03511–0.04474] s 1.010×, within spread; peak 1.4GB → 1.4GB (1.000×)
- total: ins 15.2G → 15.1G (0.999×); wall 1.469 [1.463–1.509] → 1.487 [1.464–1.495] s 1.012×, within spread; peak 1.4GB → 1.4GB (1.000×)

## small-2k, threads 4: checksum same
- setup: ins 917k → 746k (0.814×); wall 0.000122 [0.0001079–0.002295] → 0.0001177 [9.979e-05–0.0003513] s 0.964×, within spread; peak 2.15MB → 2.16MB (1.008×)
- factorize: ins 1.88G → 1.87G (0.997×); wall 0.1223 [0.1183–0.1361] → 0.1203 [0.118–0.1385] s 0.984×, within spread; peak 6.47MB → 6.47MB (1.000×)
- apply: ins 376k → 381k (1.015×); wall 3.7e-05 [3.508e-05–0.0001075] → 3.95e-05 [3.667e-05–0.0001025] s 1.068×, within spread; peak 6.47MB → 6.49MB (1.003×)
- total: ins 1.88G → 1.87G (0.997×); wall 0.1224 [0.1185–0.1363] → 0.1204 [0.1181–0.139] s 0.984×, within spread; peak 6.47MB → 6.49MB (1.003×)

