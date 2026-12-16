## ba-100k, threads 4: checksum same, re-time: load 7.3–12.4
- setup: ins 17.7M → 17.6M (0.993×); wall 0.002894 [0.002881–0.005732] → 0.002903 [0.002777–0.003125] s 1.003×, within spread; peak 30.4MB → 30.4MB (1.000×)
- factorize: ins 1.4G → 1.4G (1.000×); wall 0.1374 [0.1317–0.1569] → 0.1338 [0.133–0.138] s 0.974×, within spread; peak 85.2MB → 85.3MB (1.001×)
- apply: ins 46.1M → 46.1M (1.000×); wall 0.003465 [0.003296–0.003759] → 0.00349 [0.003379–0.003557] s 1.007×, within spread; peak 85.2MB → 85.3MB (1.001×)
- total: ins 1.47G → 1.47G (0.999×); wall 0.1437 [0.1383–0.1633] → 0.1402 [0.1393–0.1444] s 0.976×, within spread; peak 85.2MB → 85.3MB (1.001×)

## banded-160k, threads 4: checksum same
- setup: ins 32.5M → 32M (0.986×); wall 0.00535 [0.0052–0.009217] → 0.005269 [0.005204–0.006734] s 0.985×, within spread; peak 55.3MB → 55.3MB (1.000×)
- factorize: ins 772M → 771M (0.999×); wall 0.05473 [0.05331–0.06372] → 0.05558 [0.05418–0.06079] s 1.016×, within spread; peak 122MB → 121MB (0.995×)
- apply: ins 27.1M → 27.1M (1.000×); wall 0.0022 [0.002127–0.002242] → 0.002163 [0.002144–0.002227] s 0.983×, within spread; peak 122MB → 121MB (0.995×)
- total: ins 831M → 830M (0.999×); wall 0.06465 [0.06173–0.07146] → 0.06295 [0.06181–0.06816] s 0.974×, within spread; peak 122MB → 121MB (0.995×)

## banded-2M, threads 4: checksum same, re-time: load 7.2–14.1
- setup: ins 399M → 396M (0.992×); wall 0.06355 [0.06324–0.07912] → 0.0649 [0.06332–0.07461] s 1.021×, within spread; peak 674MB → 674MB (1.000×)
- factorize: ins 9.65G → 9.63G (0.998×); wall 0.7328 [0.6924–0.7443] → 0.7235 [0.6928–0.7317] s 0.987×, within spread; peak 1.51GB → 1.51GB (1.000×)
- apply: ins 338M → 338M (1.000×); wall 0.02683 [0.02624–0.02837] → 0.02752 [0.0267–0.02928] s 1.025×, within spread; peak 1.51GB → 1.51GB (1.000×)
- total: ins 10.5G → 10.4G (0.991×); wall 0.8234 [0.782–0.8481] → 0.8157 [0.7828–0.8356] s 0.991×, within spread; peak 1.51GB → 1.51GB (1.000×)

## blocks-256k-of-4, threads 4: checksum same, re-time: load 7.6–12.4
- setup: ins 75.5M → 75M (0.993×); wall 0.01252 [0.01174–0.01679] → 0.0121 [0.01145–0.0123] s 0.967×, within spread; peak 127MB → 127MB (1.000×)
- factorize: ins 2.35G → 2.32G (0.986×); wall 0.07562 [0.07178–0.08278] → 0.07229 [0.06134–0.09782] s 0.956×, within spread; peak 250MB → 259MB (1.034×)
- apply: ins 94.2M → 93.9M (0.997×); wall 0.001867 [0.001472–0.002127] → 0.002349 [0.001872–0.003212] s 1.258×, within spread; peak 250MB → 259MB (1.034×)
- total: ins 2.52G → 2.49G (0.986×); wall 0.08967 [0.08565–0.09942] → 0.08776 [0.07551–0.1119] s 0.979×, within spread; peak 250MB → 259MB (1.034×)

## blocks-64k-of-8, threads 4: checksum same, re-time: load 7.3–13.3
- setup: ins 49M → 48.8M (0.995×); wall 0.008118 [0.007775–0.01214] → 0.007917 [0.007704–0.009106] s 0.975×, within spread; peak 83.4MB → 83.4MB (1.000×)
- factorize: ins 1G → 1G (1.002×); wall 0.03139 [0.02985–0.07097] → 0.03051 [0.02981–0.0433] s 0.972×, within spread; peak 159MB → 161MB (1.015×)
- apply: ins 59.3M → 59M (0.995×); wall 0.002594 [0.001422–0.005149] → 0.001452 [0.001329–0.003014] s 0.560×, within spread; peak 159MB → 161MB (1.015×)
- total: ins 1.11G → 1.11G (1.000×); wall 0.04346 [0.04042–0.08397] → 0.04061 [0.03921–0.05401] s 0.934×, within spread; peak 159MB → 161MB (1.015×)

## signed-1M, threads 4: checksum same, re-time: load 7.1–11.9
- setup: ins 199M → 198M (0.993×); wall 0.03199 [0.03166–0.04142] → 0.03177 [0.03116–0.03942] s 0.993×, within spread; peak 338MB → 338MB (1.000×)
- factorize: ins 14.5G → 14.5G (0.999×); wall 1.449 [1.393–1.486] → 1.426 [1.41–1.494] s 0.985×, within spread; peak 1.4GB → 1.4GB (1.000×)
- apply: ins 463M → 463M (1.000×); wall 0.03804 [0.03596–0.04266] → 0.03649 [0.03544–0.04605] s 0.959×, within spread; peak 1.4GB → 1.4GB (1.000×)
- total: ins 15.2G → 15.1G (0.996×); wall 1.52 [1.471–1.568] → 1.494 [1.478–1.58] s 0.983×, within spread; peak 1.4GB → 1.4GB (1.000×)

## small-2k, threads 4: checksum same
- setup: ins 1.22M → 844k (0.691×); wall 0.0001201 [0.0001138–0.002375] → 0.0001185 [0.0001122–0.0002485] s 0.987×, within spread; peak 2.16MB → 2.18MB (1.008×)
- factorize: ins 1.88G → 1.87G (0.998×); wall 0.1233 [0.1218–0.1324] → 0.1242 [0.1214–0.128] s 1.008×, within spread; peak 6.34MB → 6.52MB (1.028×)
- apply: ins 376k → 376k (1.000×); wall 3.988e-05 [3.888e-05–0.0001112] → 3.979e-05 [3.8e-05–9.221e-05] s 0.998×, within spread; peak 6.34MB → 6.52MB (1.028×)
- total: ins 1.88G → 1.87G (0.998×); wall 0.1249 [0.122–0.1325] → 0.1246 [0.1215–0.1281] s 0.998×, within spread; peak 6.34MB → 6.52MB (1.028×)

