## ba-100k, threads 4: checksum same, re-time: load 7.3–12.4
- setup: ins 17.6M → 17.3M (0.984×); wall 0.002903 [0.002777–0.003125] → 0.002945 [0.002855–0.00302] s 1.014×, within spread; peak 30.4MB → 30.4MB (1.000×)
- factorize: ins 1.4G → 1.4G (0.999×); wall 0.1338 [0.133–0.138] → 0.1354 [0.1298–0.1382] s 1.012×, within spread; peak 85.3MB → 84.3MB (0.989×)
- apply: ins 46.1M → 46.1M (1.000×); wall 0.00349 [0.003379–0.003557] → 0.003496 [0.003371–0.003625] s 1.002×, within spread; peak 85.3MB → 84.3MB (0.989×)
- total: ins 1.47G → 1.47G (0.999×); wall 0.1402 [0.1393–0.1444] → 0.1419 [0.1361–0.1447] s 1.011×, within spread; peak 85.3MB → 84.3MB (0.989×)

## banded-160k, threads 4: checksum same
- setup: ins 32M → 32M (1.000×); wall 0.005269 [0.005204–0.006734] → 0.005446 [0.005219–0.005548] s 1.033×, within spread; peak 55.3MB → 55.3MB (1.000×)
- factorize: ins 771M → 770M (0.999×); wall 0.05558 [0.05418–0.06079] → 0.05431 [0.05393–0.06279] s 0.977×, within spread; peak 121MB → 121MB (0.996×)
- apply: ins 27.1M → 27.1M (1.000×); wall 0.002163 [0.002144–0.002227] → 0.002182 [0.00208–0.002925] s 1.009×, within spread; peak 121MB → 121MB (0.996×)
- total: ins 830M → 829M (0.999×); wall 0.06295 [0.06181–0.06816] → 0.06182 [0.0613–0.07054] s 0.982×, within spread; peak 121MB → 121MB (0.996×)

## banded-2M, threads 4: checksum same, re-time: load 7.2–14.1
- setup: ins 396M → 396M (0.999×); wall 0.0649 [0.06332–0.07461] → 0.06434 [0.06328–0.07794] s 0.991×, within spread; peak 674MB → 674MB (1.000×)
- factorize: ins 9.63G → 9.63G (1.000×); wall 0.7235 [0.6928–0.7317] → 0.7264 [0.6917–0.7498] s 1.004×, within spread; peak 1.51GB → 1.51GB (1.000×)
- apply: ins 338M → 338M (1.000×); wall 0.02752 [0.0267–0.02928] → 0.02768 [0.02645–0.02951] s 1.006×, within spread; peak 1.51GB → 1.51GB (1.000×)
- total: ins 10.4G → 10.4G (1.000×); wall 0.8157 [0.7828–0.8356] → 0.8184 [0.7822–0.8573] s 1.003×, within spread; peak 1.51GB → 1.51GB (1.000×)

## blocks-256k-of-4, threads 4: checksum same, re-time: load 7.6–12.4
- setup: ins 75M → 74.5M (0.993×); wall 0.0121 [0.01145–0.0123] → 0.01183 [0.01177–0.01243] s 0.978×, within spread; peak 127MB → 127MB (1.000×)
- factorize: ins 2.32G → 2.31G (0.998×); wall 0.07229 [0.06134–0.09782] → 0.06821 [0.06351–0.0755] s 0.944×, within spread; peak 259MB → 259MB (1.001×)
- apply: ins 93.9M → 94.2M (1.003×); wall 0.002349 [0.001872–0.003212] → 0.002311 [0.001685–0.01342] s 0.984×, within spread; peak 259MB → 259MB (1.001×)
- total: ins 2.49G → 2.48G (0.998×); wall 0.08776 [0.07551–0.1119] → 0.08235 [0.07696–0.1013] s 0.938×, within spread; peak 259MB → 259MB (1.001×)

## blocks-64k-of-8, threads 4: checksum same, re-time: load 7.3–13.3
- setup: ins 48.8M → 48.7M (0.998×); wall 0.007917 [0.007704–0.009106] → 0.007876 [0.007785–0.008231] s 0.995×, within spread; peak 83.4MB → 83.4MB (1.000×)
- factorize: ins 1G → 1G (0.999×); wall 0.03051 [0.02981–0.0433] → 0.03061 [0.02922–0.04048] s 1.003×, within spread; peak 161MB → 160MB (0.993×)
- apply: ins 59M → 59.1M (1.000×); wall 0.001452 [0.001329–0.003014] → 0.001533 [0.001323–0.004365] s 1.055×, within spread; peak 161MB → 160MB (0.993×)
- total: ins 1.11G → 1.11G (0.999×); wall 0.04061 [0.03921–0.05401] → 0.04037 [0.03842–0.04989] s 0.994×, within spread; peak 161MB → 160MB (0.993×)

## signed-1M, threads 4: checksum same, re-time: load 7.1–11.9
- setup: ins 198M → 198M (1.002×); wall 0.03177 [0.03116–0.03942] → 0.03156 [0.03122–0.03789] s 0.993×, within spread; peak 338MB → 338MB (1.000×)
- factorize: ins 14.5G → 14.5G (1.000×); wall 1.426 [1.41–1.494] → 1.47 [1.398–1.564] s 1.030×, within spread; peak 1.4GB → 1.4GB (1.000×)
- apply: ins 463M → 463M (1.000×); wall 0.03649 [0.03544–0.04605] → 0.03806 [0.03505–0.04553] s 1.043×, within spread; peak 1.4GB → 1.4GB (1.000×)
- total: ins 15.1G → 15.1G (1.001×); wall 1.494 [1.478–1.58] → 1.539 [1.464–1.648] s 1.030×, within spread; peak 1.4GB → 1.4GB (1.000×)

## small-2k, threads 4: checksum same
- setup: ins 844k → 898k (1.064×); wall 0.0001185 [0.0001122–0.0002485] → 0.0001134 [0.0001064–0.0001213] s 0.957×, within spread; peak 2.18MB → 2.18MB (1.000×)
- factorize: ins 1.87G → 1.87G (1.001×); wall 0.1242 [0.1214–0.128] → 0.1242 [0.1213–0.1325] s 1.000×, within spread; peak 6.52MB → 6.54MB (1.003×)
- apply: ins 376k → 375k (0.998×); wall 3.979e-05 [3.8e-05–9.221e-05] → 3.879e-05 [3.842e-05–4.154e-05] s 0.975×, within spread; peak 6.52MB → 6.54MB (1.003×)
- total: ins 1.87G → 1.87G (1.001×); wall 0.1246 [0.1215–0.1281] → 0.1244 [0.1214–0.1326] s 0.999×, within spread; peak 6.52MB → 6.54MB (1.003×)

