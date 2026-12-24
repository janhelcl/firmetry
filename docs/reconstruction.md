# F04 experiment 2 · Slovak statement reconstruction v1

## Decision before scoring

Use the same frozen D02 draw and December 2026 retrospective snapshot as the [sales pilot](sk-pilot.md). No new collection enters this comparison. The primary questions are whether the asset side predicts financing structure and whether balance sheets predict profitability. Secondary checks cover inventory and short-term receivables. Each task proceeds only with 300 train, 50 validation and 50 test firms, the exploratory floor in the pilot. The D02 coverage audit found at least 708 training and 117 validation and 143 test firms per target before conflict checks.

Use the [reviewed source mappings](data.md#reviewed-slovak-forms) and only the selected current net column in whole EUR. Require observed targets and positive current total assets. Keep zeros, losses and negative equity. Exclude profitability when an observed balance-sheet duplicate disagrees, even within rounding tolerance. Missing duplicates cannot create targets. No blank filling or exact recovery. These are separate observed-label cohorts. Compare information sets on identical examples within each target.

| Target divided by total assets | POD / MUJ row | Snapshot inputs beyond assets |
|---|---|---|
| Equity | Funding 80 / 25 | Noncurrent assets, current assets, inventories, short-term receivables |
| Net result after tax | Income 61 / 38 | Same four asset lines plus total equity |
| Inventories | Assets 34 / 15 | Total equity |
| Short-term receivables | Assets 53 / 17 | Total equity |

The minimal model sees log total assets only. Snapshot adds the listed amounts scaled by current total assets. History uses the same allowlist over five calendar slots ending at the target, including earlier assets scaled by current assets. Use asinh ratios and explicit availability indicators. Missing years retain their slots. Hide all income, comparative, gross, correction and unmapped cells. Equity sees no funding. Profitability hides both result lines, equity components and all other funding lines. Total equity embeds period profit, so changes in equity can be informative, but contributions, distributions and other movements are hidden. This is contemporaneous reconstruction, never a forecast. Composition hides all asset details in every period. No identity has enough visible operands to solve a target directly.

Use firmetry-v1 company hashing, training through 2022, validation in 2023 and test in 2024. No industry, size, source IDs or form as predictors. Fit global empirical quantiles, ridge with training residual quantiles, CatBoost quantiles and a small signed MLP on CPU. Keep fixed settings and seeds 17, 42, 73. Score q10/50/90 by equal-firm mean pinball loss and report MAE in EUR, median absolute ratio error, 80% interval coverage and width. No clipping or trimming of signed labels or predictions. Select the lowest validation loss per target and information set, averaged over seeds. For the primary history comparison hold the snapshot-selected method fixed. Bootstrap paired test firms 2,000 times with seed 17 after averaging seeds. Negative history minus snapshot loss favors history. Intervals are descriptive, without multiple comparison correction. No test tuning, transfer or pretraining.

## Results · 24 December 2026

**History did not reliably lower pinball loss.** Snapshot information helped typical equity estimates. The test averages for equity and profitability are extremely sensitive to a single firm with very small reported assets.

The [coverage table](../reports/reconstruction-v1/coverage.csv) and [exclusions](../reports/reconstruction-v1/attrition.csv) reconcile to the 21,000 D02 firm-years per task. Hashes of the input files matched the sales pilot. Of 17 disagreements between the two result lines in the positive-asset panel, ten fall in the training window. The other seven fall outside assigned years. There are 4,764 equity and 4,646 profitability training examples. Both have 269 validation firms and 327 test firms. For inventory only 143 of the 327 test firms disclose the target. For receivables 274 do. Treat those results as conditional on disclosure.

The [scorecard](../reports/reconstruction-v1/scorecard.md) and [paired results](../reports/reconstruction-v1/paired.csv) use the snapshot method selected by validation pinball loss. The error columns below are median absolute errors on the target / assets ratio, averaged across seeds. The global control estimates unconditional training quantiles.

| Target | Selected method | Global error | Snapshot error | History error | Snapshot → history coverage |
|---|---|---:|---:|---:|---:|
| Equity | CatBoost | 0.3732 | 0.2101 | 0.2385 | 75.8% → 73.3% |
| Profitability | MLP | 0.0901 | 0.0799 | 0.1011 | 80.1% → 64.8% |
| Inventories | CatBoost | 0.1316 | 0.1249 | 0.1258 | 80.7% → 71.8% |
| Short-term receivables | Global | 0.1430 | 0.1430 | 0.1430 | 78.1% → 78.1% |

- **Equity.** The snapshot reduced median error by 44% against the global control and 32% against asset size alone with CatBoost. Global and snapshot pinball losses were 997.50 and 996.11. The paired change against global was −1.38 with a 95% interval of [−3.04, −0.20]. Against size alone the interval includes zero. The much wider snapshot interval (7.22 versus 1.40 globally) still missed the 80% coverage target.
- **Profitability.** Snapshot MLP loss was 2.538 versus 2.598 globally. The paired difference interval [−0.171, +0.003] includes zero. The [full metrics](../reports/reconstruction-v1/metrics.csv) show a different pattern for CatBoost. Adding history cut EUR MAE from €23,757 to €18,415 and median ratio error from 0.0771 to 0.0547, while coverage fell from 79.8% to 76.2%. This secondary result merits replication on new firms. It did not change model selection.
- **Asset composition.** Inventory gains are uncertain. The selected receivables method ignores features, so the exact tie says nothing about the value of history by itself. None of the conditional models beat global validation loss for receivables.

### Error audit and next experiment

The [group diagnostics](../reports/reconstruction-v1/slices.csv) show that the same firm contributed 99.8% of selected snapshot equity loss and 95.2% of profitability loss. The cached raw report matched its SHA-256 digest. Total assets matched funding, equity plus liabilities matched total funding, and both net result disclosures agreed. This establishes internal consistency only. The firm remains in every primary comparison. Median firm pinball loss was 0.0748 for equity and 0.0274 for profitability. These are exploratory diagnostics added after seeing loss concentration.

Some history inputs in 2024 have five observed slots, while training through 2022 can supply at most four years from this draw. History also changes the number of model inputs. The results describe these masks, sample and estimators. They cannot establish that historical accounts are generally uninformative. All data are retrospective, with the same rules-only eligibility and unknown employee bands as the first pilot.

For the next independent draw, predeclare a sensitivity analysis using a signed asinh transformation of target ratios and compare equal-length histories. Retain the original raw ratio scores, EUR errors and calibration alongside transformed scores. Freeze this before evaluating new firms. Leave the existing test scores unchanged. No shared representation, forecasting or Czech transfer was evaluated here.
