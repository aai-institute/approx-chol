## akm/4000000/c2, threads 4: checksum differs, checksum varies between runs of one arm, re-time: load 3.98–7.39
- reduce: ins 272M → 273M (1.000×); wall 0.01622 [0.01585–0.01682] → 0.01607 [0.01594–0.0165] s 0.991×, within spread; peak 52.4MB → 52.4MB (1.000×)
- form: ins 214M → 214M (0.998×); wall 0.00714 [0.00705–0.00736] → 0.00723 [0.00711–0.01368] s 1.013×, within spread; peak 4.49MB → 4.54MB (1.012×)
- factor: ins 218M → 228M (1.047×); wall 0.01992 [0.01955–0.02034] → 0.0232 [0.02228–0.02476] s 1.165×, slower beyond spread; peak 14.9MB → 14.9MB (1.000×)
- total: ins 704M → 714M (1.014×); wall 0.04382 [0.04245–0.04404] → 0.04682 [0.04555–0.05451] s 1.068×, slower beyond spread; peak 52.4MB → 52.4MB (1.000×)

## akm/4000000/c8, threads 4: checksum differs, checksum varies between runs of one arm, re-time: load 3.9–7.39
- reduce: ins 272M → 272M (1.000×); wall 0.01632 [0.01584–0.01769] → 0.01605 [0.01597–0.01692] s 0.983×, within spread; peak 52.4MB → 52.4MB (1.000×)
- form: ins 308M → 280M (0.907×); wall 0.00962 [0.00893–0.00969] → 0.00795 [0.00791–0.00858] s 0.826×, faster beyond spread; peak 5.06MB → 5.06MB (1.001×)
- factor: ins 526M → 523M (0.993×); wall 0.05381 [0.05134–0.05721] → 0.04902 [0.04808–0.05053] s 0.911×, faster beyond spread; peak 26.1MB → 26.1MB (1.000×)
- total: ins 1.11G → 1.08G (0.971×); wall 0.08006 [0.07611–0.08452] → 0.07302 [0.07196–0.07589] s 0.912×, faster beyond spread; peak 52.4MB → 52.4MB (1.000×)

## akm_wide/4000000/c2, threads 4: checksum differs, checksum varies between runs of one arm, re-time: load 3.9–7.39
- reduce: ins 243M → 243M (1.000×); wall 0.01322 [0.01307–0.01421] → 0.01386 [0.01311–0.01414] s 1.048×, within spread; peak 50.2MB → 50.2MB (1.000×)
- form: ins 585M → 604M (1.033×); wall 0.01784 [0.01741–0.01823] → 0.02166 [0.02082–0.02226] s 1.214×, slower beyond spread; peak 28.8MB → 28.8MB (1.000×)
- factor: ins 1.06G → 1.1G (1.042×); wall 0.1018 [0.09909–0.1167] → 0.1161 [0.1118–0.1292] s 1.140×, within spread; peak 63.5MB → 77.3MB (1.218×)
- total: ins 1.89G → 1.95G (1.033×); wall 0.1329 [0.1296–0.1483] → 0.15 [0.1467–0.1654] s 1.129×, within spread; peak 63.5MB → 77.3MB (1.218×)

## akm_wide/4000000/c8, threads 4: checksum differs, checksum varies between runs of one arm, re-time: load 3.9–7.03
- reduce: ins 243M → 243M (1.000×); wall 0.01399 [0.01319–0.01578] → 0.01485 [0.01413–0.01595] s 1.061×, within spread; peak 50.2MB → 50.2MB (1.000×)
- form: ins 1.28G → 1.18G (0.916×); wall 0.0422 [0.0414–0.04258] → 0.03213 [0.03144–0.03362] s 0.761×, faster beyond spread; peak 69.6MB → 69.6MB (1.000×)
- factor: ins 5.19G → 5.14G (0.991×); wall 0.6236 [0.5873–0.6346] → 0.5833 [0.5764–0.6241] s 0.935×, within spread; peak 343MB → 343MB (0.998×)
- total: ins 6.71G → 6.56G (0.977×); wall 0.6786 [0.6423–0.693] → 0.6302 [0.6219–0.6737] s 0.929×, within spread; peak 343MB → 343MB (0.998×)

## difficult/4000000/c2, threads 4: checksum differs, checksum varies between runs of one arm, re-time: load 3.02–6.63
- reduce: ins 417M → 418M (1.001×); wall 0.0095 [0.00884–0.01579] → 0.00956 [0.00884–0.01062] s 1.006×, within spread; peak 56.2MB → 56.2MB (1.000×)
- form: ins 1.68G → 1.76G (1.046×); wall 0.03128 [0.03049–0.04035] → 0.04736 [0.0461–0.05115] s 1.514×, slower beyond spread; peak 97.4MB → 97.5MB (1.002×)
- factor: ins 156M → 164M (1.047×); wall 0.01302 [0.01277–0.01313] → 0.01595 [0.0149–0.01696] s 1.225×, slower beyond spread; peak 11.6MB → 11.6MB (1.000×)
- total: ins 2.26G → 2.34G (1.039×); wall 0.05414 [0.05222–0.06916] → 0.07159 [0.0711–0.07873] s 1.322×, slower beyond spread; peak 97.4MB → 97.5MB (1.002×)

## difficult/4000000/c8, threads 1: checksum differs, checksum varies between runs of one arm
- reduce: ins 416M → 416M (1.000×); wall 0.02038 [0.01982–0.02108] → 0.02055 [0.01975–0.02075] s 1.008×, within spread; peak 56.2MB → 56.2MB (1.000×)
- form: ins 4.15G → 3.77G (0.907×); wall 0.3995 [0.397–0.406] → 0.2641 [0.2555–0.274] s 0.661×, faster beyond spread; peak 217MB → 217MB (1.000×)
- factor: ins 324M → 323M (0.997×); wall 0.03299 [0.03133–0.03314] → 0.02889 [0.0267–0.0303] s 0.876×, faster beyond spread; peak 12.8MB → 12.8MB (1.000×)
- total: ins 4.9G → 4.52G (0.922×); wall 0.453 [0.4501–0.4601] → 0.3117 [0.3056–0.3234] s 0.688×, faster beyond spread; peak 217MB → 217MB (1.000×)

## difficult/4000000/c8, threads 4: checksum differs, checksum varies between runs of one arm, re-time: load 3.02–6.63
- reduce: ins 417M → 417M (1.000×); wall 0.00915 [0.00878–0.01017] → 0.00998 [0.00879–0.011] s 1.091×, within spread; peak 56.2MB → 56.2MB (1.000×)
- form: ins 4.2G → 3.81G (0.908×); wall 0.1146 [0.1114–0.1172] → 0.08043 [0.07649–0.08219] s 0.702×, faster beyond spread; peak 218MB → 218MB (0.999×)
- factor: ins 324M → 323M (0.997×); wall 0.03272 [0.03157–0.03363] → 0.02839 [0.02652–0.03083] s 0.868×, faster beyond spread; peak 12.4MB → 12.4MB (1.000×)
- total: ins 4.94G → 4.55G (0.921×); wall 0.1558 [0.1525–0.1606] → 0.1174 [0.1147–0.1213] s 0.753×, faster beyond spread; peak 218MB → 218MB (0.999×)

## hubs/4000000/c2, threads 4: checksum differs, checksum varies between runs of one arm, re-time: load 3.9–7.03
- reduce: ins 249M → 249M (1.000×); wall 0.01257 [0.01228–0.01286] → 0.01249 [0.01232–0.01275] s 0.994×, within spread; peak 51.5MB → 51.5MB (1.000×)
- form: ins 154M → 154M (1.002×); wall 0.00401 [0.00398–0.00431] → 0.00436 [0.00399–0.00454] s 1.087×, within spread; peak 3.21MB → 3.21MB (1.000×)
- factor: ins 30.4M → 31.4M (1.032×); wall 0.00271 [0.00269–0.00312] → 0.00301 [0.00296–0.00306] s 1.111×, within spread; peak 1.88MB → 1.88MB (1.000×)
- total: ins 434M → 435M (1.001×); wall 0.01947 [0.01921–0.01985] → 0.01991 [0.01927–0.02023] s 1.023×, within spread; peak 51.5MB → 51.5MB (1.000×)

## hubs/4000000/c8, threads 4: checksum differs, checksum varies between runs of one arm, re-time: load 3.99–7.03
- reduce: ins 249M → 249M (1.000×); wall 0.01258 [0.01243–0.01323] → 0.01269 [0.01241–0.013] s 1.009×, within spread; peak 51.5MB → 51.5MB (1.000×)
- form: ins 205M → 191M (0.928×); wall 0.0052 [0.00504–0.00552] → 0.00462 [0.00448–0.00476] s 0.888×, faster beyond spread; peak 3.21MB → 3.21MB (1.000×)
- factor: ins 71.9M → 69.7M (0.970×); wall 0.00713 [0.00698–0.00755] → 0.00615 [0.00602–0.00621] s 0.863×, faster beyond spread; peak 4.7MB → 4.7MB (0.999×)
- total: ins 527M → 510M (0.967×); wall 0.02517 [0.02461–0.02607] → 0.02339 [0.02304–0.02382] s 0.929×, faster beyond spread; peak 51.5MB → 51.5MB (1.000×)

## slope/4000000/c2, threads 4: checksum differs, checksum varies between runs of one arm, re-time: load 3.53–6.8
- reduce: ins 1.91G → 1.91G (1.000×); wall 0.123 [0.1203–0.1242] → 0.1234 [0.121–0.1317] s 1.003×, within spread; peak 130MB → 130MB (1.000×)
- form: ins 4.63G → 4.71G (1.018×); wall 0.1332 [0.1289–0.144] → 0.1582 [0.1458–0.1853] s 1.188×, slower beyond spread; peak 179MB → 179MB (1.000×)
- factor: ins 30.6G → 31.1G (1.018×); wall 3.967 [3.851–4.156] → 4.137 [3.993–4.472] s 1.043×, within spread; peak 1.64GB → 1.64GB (1.000×)
- total: ins 37.1G → 37.7G (1.016×); wall 4.235 [4.106–4.405] → 4.405 [4.275–4.789] s 1.040×, within spread; peak 1.64GB → 1.64GB (1.000×)

## slope/4000000/c8, threads 4: checksum differs, checksum varies between runs of one arm, re-time: load 3.98–7.39
- reduce: ins 1.9G → 1.9G (1.000×); wall 0.1267 [0.1244–0.1274] → 0.1223 [0.1207–0.1292] s 0.965×, within spread; peak 130MB → 130MB (1.000×)
- form: ins 9.45G → 8.58G (0.907×); wall 0.3142 [0.3006–0.3164] → 0.2043 [0.201–0.2318] s 0.650×, faster beyond spread; peak 327MB → 327MB (1.000×)
- factor: ins 252G → 252G (0.999×); wall 32.58 [29.76–33.54] → 30.03 [29.44–32.53] s 0.922×, within spread; peak 8.87GB → 8.87GB (1.000×)
- total: ins 264G → 263G (0.995×); wall 33.03 [30.18–33.98] → 30.39 [29.77–32.88] s 0.920×, within spread; peak 8.87GB → 8.87GB (1.000×)

## uniform/4000000/c2, threads 4: checksum differs, checksum varies between runs of one arm, re-time: load 2.79–6.58
- reduce: ins 547M → 547M (1.000×); wall 0.02302 [0.02172–0.02334] → 0.02591 [0.02391–0.02731] s 1.126×, slower beyond spread; peak 65MB → 65MB (1.000×)
- form: ins 1.95G → 1.97G (1.011×); wall 0.0498 [0.04757–0.05404] → 0.05766 [0.05752–0.06268] s 1.158×, slower beyond spread; peak 76.1MB → 76.1MB (1.001×)
- factor: ins 44.1G → 44.4G (1.006×); wall 4.561 [4.537–4.773] → 4.637 [4.6–4.676] s 1.017×, within spread; peak 1.72GB → 1.72GB (1.000×)
- total: ins 46.6G → 46.9G (1.006×); wall 4.638 [4.607–4.847] → 4.723 [4.685–4.762] s 1.018×, within spread; peak 1.72GB → 1.72GB (1.000×)

## uniform/4000000/c8, threads 4: checksum differs, checksum varies between runs of one arm
- reduce: ins 547M → 549M (1.003×); wall 0.0234 [0.02184–0.02436] → 0.02625 [0.02152–0.03392] s 1.122×, within spread; peak 65MB → 65MB (1.000×)
- form: ins 3.91G → 3.55G (0.909×); wall 0.1231 [0.1092–0.1279] → 0.08592 [0.077–0.09588] s 0.698×, faster beyond spread; peak 147MB → 147MB (1.000×)
- factor: ins 254G → 251G (0.987×); wall 26.94 [26.35–27.42] → 26.67 [26.34–27.2] s 0.990×, within spread; peak 9.43GB → 9.43GB (1.000×)
- total: ins 259G → 255G (0.986×); wall 27.07 [26.5–27.56] → 26.78 [26.44–27.33] s 0.989×, within spread; peak 9.43GB → 9.43GB (1.000×)

