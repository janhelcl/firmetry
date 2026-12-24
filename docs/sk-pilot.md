# Slovak pilot protocol v1

## Decision before scoring

Use the [reviewed mappings](data.md#reviewed-slovak-forms) and [sales protocol](benchmark.md). The question for this pilot is whether coarse accounts help reconstruct strictly observed sales on the frozen Slovak draw. The source is a retrospective December 2026 snapshot. The rules-only frame omits ceased firms, uses a legal form proxy for independence and oversamples manufacturing and trade. Employee counts and reliable group keys are unavailable. All results are unweighted sample estimates.

For an exploratory tabular baseline require 300 independent company keys in training and 50 each in validation and test. This gives roughly 30 training firms in a marginal decile and five per evaluation tail. At 50 firms the binomial standard error near 80% coverage is about six percentage points. These are feasibility thresholds. Small subgroups cannot support deployment or transfer decisions. Apply the same floor to other proposed supervised comparisons, subject to their own evidence requirements.

| Task | Decision and evidence required |
|---|---|
| R coarse | Proceed if counts pass. Use only observed current sales components on a selected report with positive assets. Retain zero, exclude negatives and nonzero identity residuals. An unavailable identity leaves the reviewed strict definition intact. |
| F and next assets | Collect more. No defensible as-of pairs because all years were first witnessed together. Require a pre-result snapshot before comparing last value and CatBoost by pinball loss on next sales or assets scaled by current assets. |
| Masked reconstruction | Defer. Count observed equity with only positive total assets visible. No funding components are visible for arithmetic recovery. Compare median and CatBoost by absolute equity ratio error after a mask audit. |
| Representation | Defer until baseline review. Count histories ending in such an equity target, including one-year histories. Reuse must improve held-out R against fixed controls. |
| Profitability | Defer. Count current income net result over positive assets. Require a separate mask audit of both result lines and derived aliases before comparing median and CatBoost by ratio MAE. |
| Peer retrieval | Collect independent relevance judgments. Count positive-asset queries only, with zero judged examples. Compare coarse ratio neighbors with industry peers by precision at five. |

Company assignments use firmetry-v1 before examples. Training ends in 2022, validation is 2023 and test is 2024. The only visible amounts are current-column assets and equity in five calendar slots ending at the target, scaled by target assets. Gaps retain their offsets and missing indicators. No comparative columns or later fiscal years enter. Industry is from the later frame and is used only for auditing. The sector predictor therefore uses global training quantiles. Compare with the existing CPU CatBoost baseline, 200 iterations per quantile, seeds 17, 42 and 73. Sort and floor predictions at zero as in F04. No tuning or recalibration. Report equal-firm mean pinball loss, EUR MAE, median ratio error, coverage and width, with seed averages and a Wilson interval for coverage per seed.

D03 uses the same firm-year denominator for every strategy. Freeze five cases per populated form and disagreement class, or all available, by SHA-256 rank with seed 17, preferring new industries and years. Match controls by form, then industry and nearest year. No blank is promoted to reported zero. Recovered totals and turnover remain separate from strict labels. The review queue cannot authorize an extension.

## D03 and D04 results on 24 December 2026

The D02 manifest reconciles 21,000 firm-years from 3,000 firms. Of these, 13,220 had selected reports. D01 completed collection with 18 ambiguous matches and four missing index entries. See the [D02 handoff](../README.md#d02-offline-statement-discovery) for attrition. The following counts come from `artifacts/sk-pilot-v1/comparison.csv` and `label_candidates.parquet`.

| Definition | Amounts | % of draw | % of usable | With positive assets | Zero | Negative |
|---|---:|---:|---:|---:|---:|---:|
| Strict | 2,966 | 14.1 | 22.4 | 2,956 | 25 | 0 |
| Reconciled | 3,003 | 14.3 | 22.7 | 2,993 | 25 | 0 |
| Blank sensitivity | 13,220 | 63.0 | 100 | 13,014 | 1,870 | 3 |
| POD turnover | 3,209 | 15.3 | 24.3 | 3,202 | 29 | 3 |

All 170 complete cases with observed identity operands agreed. The check was unavailable for 2,796 other strict totals. Exact subtraction adds 30 POD and seven MUJ totals. All 37 agree with blank sensitivity, but the same equation cannot independently validate them. The other 10,217 incomplete reports remain unresolved. Sensitivity alone counts 1,830 all-blank reports as zero. Turnover differs in 206 of 424 overlaps, by up to €7,765,217.

Strict coverage among usable reports was 508/3,643 in services, 1,075/4,208 in manufacturing and 1,383/5,369 in trade. Median assets among firm-years with observed assets were €107,381 for strict inclusion and €42,373 for exclusion. The draw has no employee-band variation. Missing components and form mix can therefore change the measured task substantially.

The frozen `reviews.csv` contains 50 cases across ten populated form and disagreement groups plus 50 distinct controls, with no quota shortfalls. A bounded check of 100 original PDF attachments verified registry digests and current income rows 01–07 on MUJ page 4 or 01–09 on POD page 10. All matched, including blanks. The local automated log `artifacts/source-checks.csv` records 50 complete controls, 10 exact totals, five turnover differences and 35 unresolved omissions. Manual source and year-specific instruction review remains open. No extension is approved.

Counts below come from `task_coverage.csv`. Each entry gives firms / examples. The peer pool lacks relevance labels. Forecast counts require historical availability.

| Task | Train | Validation | Test |
|---|---:|---:|---:|
| Strict R | 456 / 1,093 | 72 / 72 | 76 / 76 |
| Equity masking, representation or peer pool | 1,401 / 4,764 | 269 / 269 | 327 / 327 |
| Profitability | 1,395 / 4,656 | 269 / 269 | 327 / 327 |
| F or next assets | 0 / 0 | 0 / 0 | 0 / 0 |

## F04 strict R results

Seed means from `artifacts/sk-strict-R-v1/scorecard.md` and `slices.csv`. Each method predicted every evaluation example. Width and median absolute error are in sales / assets units.

| Method | Validation loss | Test loss | EUR MAE | Median ratio error | 80% coverage | Width |
|---|---:|---:|---:|---:|---:|---:|
| Global quantiles | 0.3960 | 0.7076 | 679,058 | 1.015 | 81.6% | 4.170 |
| CatBoost | 0.4162 | 0.7316 | 637,534 | 0.896 | 60.5% | 2.765 |

Keep the global predictor as the reference. CatBoost reduced point error but narrowed intervals too far. The seed-averaged loss difference was +0.02394 with a paired 95% firm-bootstrap interval of [−0.02223, +0.08309] across 2,000 draws. Global coverage had a 95% Wilson interval of 71.4–88.7%. CatBoost coverage ranged from 59.2% to 61.8% with per-seed intervals in the local slices.

The 11 service firms accounted for about 57% of global test loss. CatBoost covered only 50.5% of the 33 trade firms on average. Nine POD firms had global MAE of €3.89 million compared with €248 thousand for 67 MUJ firms. No test firm reported zero sales, so zero-sales performance is unknown. These small slices are descriptive. No tuning followed scoring. This pilot establishes neither performance on non-disclosers nor Czech transfer.
