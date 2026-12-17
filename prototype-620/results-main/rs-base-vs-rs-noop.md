## ba-100k, threads 4: checksum same
- setup: ins 17.4M → 17.4M (0.996×); wall 0.002929 [0.002864–0.005753] → 0.002965 [0.002712–0.003026] s 1.012×, within spread; peak 30.4MB → 30.3MB (0.999×)
- factorize: ins 1.4G → 1.4G (1.000×); wall 0.1315 [0.1234–0.138] → 0.1334 [0.1276–0.1458] s 1.015×, within spread; peak 84.9MB → 81.8MB (0.963×)
- apply: ins 46.1M → 46.1M (1.000×); wall 0.00347 [0.003339–0.003611] → 0.003354 [0.003287–0.003536] s 0.967×, within spread; peak 84.9MB → 81.8MB (0.963×)
- total: ins 1.47G → 1.47G (0.999×); wall 0.138 [0.1296–0.1443] → 0.14 [0.1339–0.1523] s 1.015×, within spread; peak 84.9MB → 81.8MB (0.963×)

## banded-160k, threads 4: checksum same
- setup: ins 32.2M → 31.9M (0.989×); wall 0.005219 [0.004969–0.008904] → 0.004993 [0.004872–0.005131] s 0.957×, within spread; peak 55.3MB → 55.3MB (1.000×)
- factorize: ins 772M → 770M (0.998×); wall 0.05333 [0.05244–0.05367] → 0.05341 [0.05209–0.05395] s 1.002×, within spread; peak 118MB → 121MB (1.027×)
- apply: ins 27.1M → 27.1M (1.000×); wall 0.002087 [0.002047–0.002196] → 0.00214 [0.002057–0.002245] s 1.025×, within spread; peak 118MB → 121MB (1.027×)
- total: ins 831M → 829M (0.998×); wall 0.06082 [0.05945–0.06443] → 0.06043 [0.05937–0.06108] s 0.993×, within spread; peak 118MB → 121MB (1.027×)

## banded-2M, threads 4: checksum same
- setup: ins 395M → 395M (1.002×); wall 0.06212 [0.05856–0.08114] → 0.0613 [0.05938–0.06376] s 0.987×, within spread; peak 674MB → 674MB (1.000×)
- factorize: ins 9.67G → 9.64G (0.997×); wall 0.689 [0.6822–0.7162] → 0.6888 [0.6804–0.7059] s 1.000×, within spread; peak 1.5GB → 1.5GB (1.000×)
- apply: ins 342M → 342M (1.000×); wall 0.02764 [0.02569–0.02882] → 0.02773 [0.02693–0.02848] s 1.003×, within spread; peak 1.5GB → 1.5GB (1.000×)
- total: ins 10.4G → 10.4G (0.998×); wall 0.7775 [0.7704–0.8262] → 0.7773 [0.7679–0.7976] s 1.000×, within spread; peak 1.5GB → 1.5GB (1.000×)

## blocks-256k-of-4, threads 4: checksum same
- setup: ins 74.5M → 74.2M (0.997×); wall 0.01196 [0.01163–0.02059] → 0.01199 [0.01177–0.012] s 1.003×, within spread; peak 127MB → 127MB (1.000×)
- factorize: ins 2.33G → 2.31G (0.991×); wall 0.06868 [0.06088–0.07546] → 0.06432 [0.06272–0.0678] s 0.936×, within spread; peak 256MB → 255MB (0.997×)
- apply: ins 94M → 94M (1.000×); wall 0.001541 [0.001425–0.001828] → 0.001513 [0.001482–0.001696] s 0.982×, within spread; peak 256MB → 255MB (0.997×)
- total: ins 2.51G → 2.48G (0.988×); wall 0.0833 [0.08039–0.08898] → 0.07801 [0.07623–0.08128] s 0.937×, within spread; peak 256MB → 255MB (0.997×)

## blocks-64k-of-8, threads 4: checksum same
- setup: ins 48.7M → 48.4M (0.993×); wall 0.007961 [0.007731–0.01374] → 0.007802 [0.007685–0.007873] s 0.980×, within spread; peak 83.4MB → 83.4MB (1.000×)
- factorize: ins 1.01G → 1.01G (1.004×); wall 0.03041 [0.02988–0.03054] → 0.03053 [0.02993–0.031] s 1.004×, within spread; peak 163MB → 161MB (0.986×)
- apply: ins 59M → 59.2M (1.003×); wall 0.001468 [0.001355–0.001547] → 0.001456 [0.001426–0.0017] s 0.992×, within spread; peak 163MB → 161MB (0.986×)
- total: ins 1.12G → 1.12G (0.999×); wall 0.03992 [0.03916–0.04533] → 0.03988 [0.03907–0.04033] s 0.999×, within spread; peak 163MB → 161MB (0.986×)

## signed-1M, threads 4: checksum same
- setup: ins 199M → 198M (0.994×); wall 0.03138 [0.03121–0.04466] → 0.03198 [0.03104–0.04662] s 1.019×, within spread; peak 338MB → 338MB (1.000×)
- factorize: ins 14.5G → 14.5G (0.999×); wall 1.401 [1.397–1.423] → 1.418 [1.396–1.424] s 1.012×, within spread; peak 1.4GB → 1.4GB (1.000×)
- apply: ins 472M → 475M (1.006×); wall 0.0384 [0.03556–0.04184] → 0.03894 [0.03531–0.04262] s 1.014×, within spread; peak 1.4GB → 1.4GB (1.000×)
- total: ins 15.2G → 15.1G (0.999×); wall 1.469 [1.463–1.509] → 1.492 [1.463–1.507] s 1.016×, within spread; peak 1.4GB → 1.4GB (1.000×)

## small-2k, threads 4: checksum same
- setup: ins 917k → 819k (0.893×); wall 0.000122 [0.0001079–0.002295] → 0.0001163 [0.0001087–0.0002007] s 0.954×, within spread; peak 2.15MB → 2.15MB (1.000×)
- factorize: ins 1.88G → 1.87G (0.999×); wall 0.1223 [0.1183–0.1361] → 0.1204 [0.1186–0.124] s 0.985×, within spread; peak 6.47MB → 5.19MB (0.803×)
- apply: ins 376k → 381k (1.015×); wall 3.7e-05 [3.508e-05–0.0001075] → 3.717e-05 [3.625e-05–4.388e-05] s 1.005×, within spread; peak 6.47MB → 5.21MB (0.805×)
- total: ins 1.88G → 1.87G (0.999×); wall 0.1224 [0.1185–0.1363] → 0.1206 [0.1188–0.1241] s 0.985×, within spread; peak 6.47MB → 5.21MB (0.805×)

