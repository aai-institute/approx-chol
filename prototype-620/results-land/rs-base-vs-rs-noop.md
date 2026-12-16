## ba-100k, threads 4: checksum same, re-time: load 7.3–12.4
- setup: ins 17.7M → 17.3M (0.977×); wall 0.002894 [0.002881–0.005732] → 0.002945 [0.002855–0.00302] s 1.017×, within spread; peak 30.4MB → 30.4MB (1.000×)
- factorize: ins 1.4G → 1.4G (0.999×); wall 0.1374 [0.1317–0.1569] → 0.1354 [0.1298–0.1382] s 0.986×, within spread; peak 85.2MB → 84.3MB (0.989×)
- apply: ins 46.1M → 46.1M (1.000×); wall 0.003465 [0.003296–0.003759] → 0.003496 [0.003371–0.003625] s 1.009×, within spread; peak 85.2MB → 84.3MB (0.989×)
- total: ins 1.47G → 1.47G (0.998×); wall 0.1437 [0.1383–0.1633] → 0.1419 [0.1361–0.1447] s 0.987×, within spread; peak 85.2MB → 84.3MB (0.989×)

## banded-160k, threads 4: checksum same
- setup: ins 32.5M → 32M (0.986×); wall 0.00535 [0.0052–0.009217] → 0.005446 [0.005219–0.005548] s 1.018×, within spread; peak 55.3MB → 55.3MB (1.000×)
- factorize: ins 772M → 770M (0.998×); wall 0.05473 [0.05331–0.06372] → 0.05431 [0.05393–0.06279] s 0.992×, within spread; peak 122MB → 121MB (0.990×)
- apply: ins 27.1M → 27.1M (1.000×); wall 0.0022 [0.002127–0.002242] → 0.002182 [0.00208–0.002925] s 0.991×, within spread; peak 122MB → 121MB (0.990×)
- total: ins 831M → 829M (0.998×); wall 0.06465 [0.06173–0.07146] → 0.06182 [0.0613–0.07054] s 0.956×, within spread; peak 122MB → 121MB (0.990×)

## banded-2M, threads 4: checksum same, re-time: load 7.2–14.1
- setup: ins 399M → 396M (0.992×); wall 0.06355 [0.06324–0.07912] → 0.06434 [0.06328–0.07794] s 1.012×, within spread; peak 674MB → 674MB (1.000×)
- factorize: ins 9.65G → 9.63G (0.998×); wall 0.7328 [0.6924–0.7443] → 0.7264 [0.6917–0.7498] s 0.991×, within spread; peak 1.51GB → 1.51GB (1.000×)
- apply: ins 338M → 338M (1.000×); wall 0.02683 [0.02624–0.02837] → 0.02768 [0.02645–0.02951] s 1.032×, within spread; peak 1.51GB → 1.51GB (1.000×)
- total: ins 10.5G → 10.4G (0.991×); wall 0.8234 [0.782–0.8481] → 0.8184 [0.7822–0.8573] s 0.994×, within spread; peak 1.51GB → 1.51GB (1.000×)

## blocks-256k-of-4, threads 4: checksum same, re-time: load 7.6–12.4
- setup: ins 75.5M → 74.5M (0.986×); wall 0.01252 [0.01174–0.01679] → 0.01183 [0.01177–0.01243] s 0.945×, within spread; peak 127MB → 127MB (1.000×)
- factorize: ins 2.35G → 2.31G (0.984×); wall 0.07562 [0.07178–0.08278] → 0.06821 [0.06351–0.0755] s 0.902×, within spread; peak 250MB → 259MB (1.035×)
- apply: ins 94.2M → 94.2M (1.000×); wall 0.001867 [0.001472–0.002127] → 0.002311 [0.001685–0.01342] s 1.238×, within spread; peak 250MB → 259MB (1.035×)
- total: ins 2.52G → 2.48G (0.984×); wall 0.08967 [0.08565–0.09942] → 0.08235 [0.07696–0.1013] s 0.918×, within spread; peak 250MB → 259MB (1.035×)

## blocks-64k-of-8, threads 4: checksum same, re-time: load 7.3–13.3
- setup: ins 49M → 48.7M (0.993×); wall 0.008118 [0.007775–0.01214] → 0.007876 [0.007785–0.008231] s 0.970×, within spread; peak 83.4MB → 83.4MB (1.000×)
- factorize: ins 1G → 1G (1.001×); wall 0.03139 [0.02985–0.07097] → 0.03061 [0.02922–0.04048] s 0.975×, within spread; peak 159MB → 160MB (1.007×)
- apply: ins 59.3M → 59.1M (0.996×); wall 0.002594 [0.001422–0.005149] → 0.001533 [0.001323–0.004365] s 0.591×, within spread; peak 159MB → 160MB (1.007×)
- total: ins 1.11G → 1.11G (0.999×); wall 0.04346 [0.04042–0.08397] → 0.04037 [0.03842–0.04989] s 0.929×, within spread; peak 159MB → 160MB (1.007×)

## signed-1M, threads 4: checksum same, re-time: load 7.1–11.9
- setup: ins 199M → 198M (0.995×); wall 0.03199 [0.03166–0.04142] → 0.03156 [0.03122–0.03789] s 0.986×, within spread; peak 338MB → 338MB (1.000×)
- factorize: ins 14.5G → 14.5G (0.999×); wall 1.449 [1.393–1.486] → 1.47 [1.398–1.564] s 1.015×, within spread; peak 1.4GB → 1.4GB (1.000×)
- apply: ins 463M → 463M (1.000×); wall 0.03804 [0.03596–0.04266] → 0.03806 [0.03505–0.04553] s 1.000×, within spread; peak 1.4GB → 1.4GB (1.000×)
- total: ins 15.2G → 15.1G (0.996×); wall 1.52 [1.471–1.568] → 1.539 [1.464–1.648] s 1.012×, within spread; peak 1.4GB → 1.4GB (1.000×)

## small-2k, threads 4: checksum same
- setup: ins 1.22M → 898k (0.735×); wall 0.0001201 [0.0001138–0.002375] → 0.0001134 [0.0001064–0.0001213] s 0.944×, within spread; peak 2.16MB → 2.18MB (1.008×)
- factorize: ins 1.88G → 1.87G (0.999×); wall 0.1233 [0.1218–0.1324] → 0.1242 [0.1213–0.1325] s 1.008×, within spread; peak 6.34MB → 6.54MB (1.031×)
- apply: ins 376k → 375k (0.998×); wall 3.988e-05 [3.888e-05–0.0001112] → 3.879e-05 [3.842e-05–4.154e-05] s 0.973×, within spread; peak 6.34MB → 6.54MB (1.031×)
- total: ins 1.88G → 1.87G (0.999×); wall 0.1249 [0.122–0.1325] → 0.1244 [0.1214–0.1326] s 0.996×, within spread; peak 6.34MB → 6.54MB (1.031×)

