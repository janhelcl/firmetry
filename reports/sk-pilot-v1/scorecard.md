# Strict sales R, retrospective Slovak pilot

Exclusions by firm-year from exclusions.json
{'outside split years': 11712, 'ambiguous_index': 45, 'incomplete': 4119, 'no_filing': 3067, 'reconciliation': 57, 'scope': 15, 'no anchor': 70, 'unresolved_versions': 37, 'invalid_period': 615, 'invalid_id': 8, 'attachment_only': 1, 'no_index_entry': 13}

| Method | Seed | Split | Firms | Missing | Pinball | MAE EUR | Median ratio error | Coverage | Width |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| sector | 17 | validation | 72 | 0 | 0.395989 | 1318798.11 | 0.8854 | 0.819 | 4.1697 |
| sector | 17 | test | 76 | 0 | 0.707631 | 679058.19 | 1.0151 | 0.816 | 4.1697 |
| catboost | 17 | validation | 72 | 0 | 0.408838 | 1178371.17 | 0.7054 | 0.722 | 3.0425 |
| catboost | 17 | test | 76 | 0 | 0.725424 | 584131.02 | 0.8634 | 0.618 | 2.7957 |
| sector | 42 | validation | 72 | 0 | 0.395989 | 1318798.11 | 0.8854 | 0.819 | 4.1697 |
| sector | 42 | test | 76 | 0 | 0.707631 | 679058.19 | 1.0151 | 0.816 | 4.1697 |
| catboost | 42 | validation | 72 | 0 | 0.420730 | 1230270.56 | 0.7767 | 0.736 | 3.0658 |
| catboost | 42 | test | 76 | 0 | 0.728045 | 671453.38 | 0.8736 | 0.605 | 2.7756 |
| sector | 73 | validation | 72 | 0 | 0.395989 | 1318798.11 | 0.8854 | 0.819 | 4.1697 |
| sector | 73 | test | 76 | 0 | 0.707631 | 679058.19 | 1.0151 | 0.816 | 4.1697 |
| catboost | 73 | validation | 72 | 0 | 0.418981 | 1272962.40 | 0.7038 | 0.778 | 2.9634 |
| catboost | 73 | test | 76 | 0 | 0.741255 | 657016.72 | 0.9523 | 0.592 | 2.7233 |

CatBoost minus global pinball loss averaged over seeds is 0.02394. The paired 95% interval across 2,000 firm bootstraps is [-0.02223, 0.08309].
