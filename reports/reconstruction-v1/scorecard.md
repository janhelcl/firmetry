# F04 reconstruction on the Slovak draw

Three-seed means on the 2024 test split. Selection uses 2023 validation loss only. All methods returned every prediction. See coverage.csv and attrition.csv for eligibility and metrics.csv for validation scores.

| Target | Inputs | Method | Firms | Pinball | MAE EUR | Median ratio error | Coverage | Width |
|---|---|---|---:|---:|---:|---:|---:|---:|
| equity | minimal | global | 327 | 997.49756 | 117,763 | 0.3732 | 83.8% | 1.4039 |
| equity | minimal | ridge | 327 | 998.89329 | 5,288,090 | 5.1836 | 80.1% | 21.2896 |
| equity | minimal | catboost | 327 | 995.76076 | 111,467 | 0.3091 | 77.6% | 8.2540 |
| equity | minimal | mlp | 327 | 997.46597 | 114,131 | 0.3721 | 79.1% | 1.6729 |
| equity | snapshot | global | 327 | 997.49756 | 117,763 | 0.3732 | 83.8% | 1.4039 |
| equity | snapshot | ridge | 327 | 998.86970 | 5,730,149 | 5.2413 | 83.2% | 21.1397 |
| equity | snapshot | catboost | 327 | 996.11409 | 106,065 | 0.2101 | 75.8% | 7.2165 |
| equity | snapshot | mlp | 327 | 997.31088 | 103,282 | 0.2215 | 78.5% | 2.1401 |
| equity | history | global | 327 | 997.49756 | 117,763 | 0.3732 | 83.8% | 1.4039 |
| equity | history | ridge | 327 | 998.98341 | 4,633,557 | 5.1647 | 82.9% | 21.3080 |
| equity | history | catboost | 327 | 996.32080 | 109,357 | 0.2385 | 73.3% | 7.1488 |
| equity | history | mlp | 327 | 997.28220 | 104,260 | 0.2414 | 71.9% | 2.4389 |
| net_result_pl | minimal | global | 327 | 2.59763 | 28,511 | 0.0901 | 78.9% | 0.5287 |
| net_result_pl | minimal | ridge | 327 | 2.67942 | 419,763 | 0.4722 | 81.0% | 1.7466 |
| net_result_pl | minimal | catboost | 327 | 2.56183 | 27,137 | 0.0844 | 78.7% | 1.1493 |
| net_result_pl | minimal | mlp | 327 | 2.59185 | 30,786 | 0.0903 | 79.7% | 0.5518 |
| net_result_pl | snapshot | global | 327 | 2.59763 | 28,511 | 0.0901 | 78.9% | 0.5287 |
| net_result_pl | snapshot | ridge | 327 | 2.73799 | 214,693 | 0.3807 | 80.7% | 1.7558 |
| net_result_pl | snapshot | catboost | 327 | 2.54500 | 23,757 | 0.0771 | 79.8% | 1.0363 |
| net_result_pl | snapshot | mlp | 327 | 2.53773 | 27,602 | 0.0799 | 80.1% | 1.4963 |
| net_result_pl | history | global | 327 | 2.59763 | 28,511 | 0.0901 | 78.9% | 0.5287 |
| net_result_pl | history | ridge | 327 | 2.91171 | 266,824 | 0.6335 | 80.1% | 3.0161 |
| net_result_pl | history | catboost | 327 | 2.55102 | 18,415 | 0.0547 | 76.2% | 0.7928 |
| net_result_pl | history | mlp | 327 | 2.63907 | 29,711 | 0.1011 | 64.8% | 1.0154 |
| inventories | minimal | global | 143 | 0.05588 | 94,610 | 0.1316 | 80.4% | 0.6648 |
| inventories | minimal | ridge | 143 | 0.05641 | 95,078 | 0.1251 | 81.8% | 0.6750 |
| inventories | minimal | catboost | 143 | 0.05602 | 82,692 | 0.1247 | 81.6% | 0.6509 |
| inventories | minimal | mlp | 143 | 0.05792 | 101,061 | 0.0975 | 75.3% | 0.6573 |
| inventories | snapshot | global | 143 | 0.05588 | 94,610 | 0.1316 | 80.4% | 0.6648 |
| inventories | snapshot | ridge | 143 | 0.05664 | 89,592 | 0.1154 | 81.8% | 0.6575 |
| inventories | snapshot | catboost | 143 | 0.05453 | 91,920 | 0.1249 | 80.7% | 0.6177 |
| inventories | snapshot | mlp | 143 | 0.05500 | 89,205 | 0.1164 | 80.7% | 0.6606 |
| inventories | history | global | 143 | 0.05588 | 94,610 | 0.1316 | 80.4% | 0.6648 |
| inventories | history | ridge | 143 | 0.05629 | 93,708 | 0.1168 | 83.2% | 0.6537 |
| inventories | history | catboost | 143 | 0.05571 | 97,517 | 0.1258 | 71.8% | 0.5342 |
| inventories | history | mlp | 143 | 0.06647 | 110,138 | 0.1564 | 64.1% | 0.6032 |
| short_term_receivables | minimal | global | 274 | 0.06513 | 85,373 | 0.1430 | 78.1% | 0.6548 |
| short_term_receivables | minimal | ridge | 274 | 0.06589 | 90,112 | 0.1385 | 75.9% | 0.6538 |
| short_term_receivables | minimal | catboost | 274 | 0.06611 | 91,053 | 0.1332 | 79.4% | 0.6367 |
| short_term_receivables | minimal | mlp | 274 | 0.06764 | 91,295 | 0.1215 | 69.5% | 0.6225 |
| short_term_receivables | snapshot | global | 274 | 0.06513 | 85,373 | 0.1430 | 78.1% | 0.6548 |
| short_term_receivables | snapshot | ridge | 274 | 0.06641 | 86,019 | 0.1380 | 76.6% | 0.6453 |
| short_term_receivables | snapshot | catboost | 274 | 0.06592 | 85,815 | 0.1315 | 76.2% | 0.6064 |
| short_term_receivables | snapshot | mlp | 274 | 0.06727 | 90,119 | 0.1344 | 76.9% | 0.6329 |
| short_term_receivables | history | global | 274 | 0.06513 | 85,373 | 0.1430 | 78.1% | 0.6548 |
| short_term_receivables | history | ridge | 274 | 0.06705 | 83,956 | 0.1418 | 73.7% | 0.6412 |
| short_term_receivables | history | catboost | 274 | 0.06713 | 75,262 | 0.1260 | 71.5% | 0.5818 |
| short_term_receivables | history | mlp | 274 | 0.07642 | 93,818 | 0.1690 | 63.1% | 0.6315 |

## Effect of history

Test loss change for the validation-selected snapshot method. Negative values favor history. Intervals use 2,000 paired firm bootstraps.

| Target | Method | Change | 95% interval |
|---|---|---:|---|
| equity | catboost | +0.20671 | [-0.11233, +0.63627] |
| net_result_pl | mlp | +0.10134 | [-0.01092, +0.27557] |
| inventories | catboost | +0.00118 | [-0.00125, +0.00386] |
| short_term_receivables | global | +0.00000 | [+0.00000, +0.00000] |
