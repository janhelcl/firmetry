# Slovak discovery

Unweighted firm-years from firm_years.parquet and cells.parquet. See comparison.csv and label_candidates.parquet.

| Strategy | Draw | Valid | Amount | With anchor | Added | Lost | Negative | Zero |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| strict | 21000 | 13220 | 2966 | 2956 | 0 | 0 | 0 | 25 |
| reconciled | 21000 | 13220 | 3003 | 2993 | 37 | 0 | 0 | 25 |
| sensitivity | 21000 | 13220 | 13220 | 13014 | 10254 | 0 | 3 | 1870 |
| turnover | 21000 | 13220 | 3209 | 3202 | 2785 | 2542 | 3 | 29 |

See task_coverage.csv for splits and strata. Only strict R is considered for scoring.

| Task | Split | Firms | Examples |
|---|---|---:|---:|
| F | test | 0 | 0 |
| F | train | 0 | 0 |
| F | validation | 0 | 0 |
| R | test | 76 | 76 |
| R | train | 456 | 1093 |
| R | validation | 72 | 72 |
| masked_equity | test | 327 | 327 |
| masked_equity | train | 1401 | 4764 |
| masked_equity | validation | 269 | 269 |
| next_assets | test | 0 | 0 |
| next_assets | train | 0 | 0 |
| next_assets | validation | 0 | 0 |
| peer_pool | test | 327 | 327 |
| peer_pool | train | 1401 | 4764 |
| peer_pool | validation | 269 | 269 |
| profitability | test | 327 | 327 |
| profitability | train | 1395 | 4656 |
| profitability | validation | 269 | 269 |
| representation | test | 327 | 327 |
| representation | train | 1401 | 4764 |
| representation | validation | 269 | 269 |

Strict R meets pilot counts: True. Review queue entries: 100 pending. No extensions accepted.
F and next assets lack historical snapshots. Peer counts are a pool without judgments. See docs/sk-pilot.md for decisions.
