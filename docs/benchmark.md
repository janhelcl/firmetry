# Sales benchmark v1

**Primary question.** At the same Czech training budget, does Slovak pretraining improve the accuracy and calibration of sales estimates for unseen Czech SMEs? The second task tests whether the representation also transfers to forecasting.

## Entry criteria

Apply this protocol to the downstream sales experiment after the [discovery report](discovery.md#d04--decide-which-tasks-to-run) supports the relevant task. Report strict sales as the reference cohort. Evaluate any reviewed, versioned extension using exact aggregate recovery separately, showing both common-cohort scores and the change in coverage. Exclude sensitivity imputations. Reported turnover has a different target definition and requires its own protocol.

For other supported tasks freeze the target, mask, eligibility, cutoff, baseline, metric and comparison before scoring. Reuse the company and time isolation rules below. A missing sales label excludes only examples that require it.

## Population and coverage

Sample Czech private, nonfinancial, standalone companies across manufacturing, trade and services. Stratify by industry and employee band. Use 0–249 employees as a sampling proxy, keep unknown size separate and report micro, small and medium bands. This proxy cannot establish formal SME status or group independence. Preserve firms with gaps, exits and missing filings in the sampling audit. A business form alone does not establish size.

Use the same criteria where possible in Slovakia. Start with the 2,000–5,000 firm discovery draw for 2019–2025. Consider 30–50k Slovak companies only after coverage and real-data baselines justify scaling. Draw from a frozen eligible list using seeded sampling. Report attrition at each stage, including template exclusions and whether companies with missing labels differ in size, sector, age or assets. These numbers are planning targets.

## Two tasks with one target definition

Use up to five consecutive calendar-year slots ending at t, keeping gaps explicit. Require a reported positive total asset value A at t. Sales S means goods plus own products and services, per the [crosswalk](data.md#czech-import). Require complete verified labels. Retain observed zero sales. Report negative or disputed sales separately and exclude them from v1. Keep all values within a case in one base currency.

| Task | Visible through t | Hidden target |
| --- | --- | --- |
| R, primary | Coarse balance sheets for every period, plus permitted context | Sales at t |
| F, secondary | Available historical accounts including sales at t | Sales at t+1 |

For R use only total net assets and equity in the common coarse profile. Add inventory and short-term receivables in a separate richer profile with validated definitions. Both are experimental approximations. Add form-faithful masks based on audited Czech examples and publish the exact concept lists with results. Permit vintage-safe industry, company age and employee band, with unknown indicators. Run an accounts-only ablation. Never expose company names, identifiers, URLs or document layout as features.

For R remove **all years** of P&L, repeated prior columns, cash-flow information, sales components, turnover and indirect copies in notes, ratios and derived fields. Build features from a fresh allowlist after masking. For F use the snapshot immediately after the first eligible t filing and before any t+1 results. Freeze forecast horizon and report filing lag. Separate historical snapshots from retrospective fiscal-year experiments if publication timestamps are unavailable.

## Splits and leakage tests

1. Hash the UTF-8 string `firmetry-v1|CC:ICO` with SHA-256, interpret the first eight bytes as unsigned big-endian and take modulo 100. Assign 0–69 train, 70–84 validation, 85–99 test. Group linked entities first when reliable group IDs exist, using one stable key per group. Version and freeze assignments.
2. Default target years are through 2022 for training, 2023 for validation and 2024 for testing. F uses the year of t+1. Select different contiguous years only from a prior coverage audit, before measuring performance. Enforce an explicit training information cutoff before evaluation for as-of experiments. Truncate pretraining histories too. Keep all records including unlabeled versions of validation and test firms out of training.
3. Fit normalizers, feature bins and sector priors on training data only. Freeze hyperparameters, recalibration and early stopping on validation. Save the example manifest with task, firm, mask, cutoff, source fact IDs, target IDs and split. Hash the manifests and record exclusions.
4. Test that changing hidden sales and all aliases leaves serialized model inputs byte-identical. Inject a future restatement and a duplicate comparative. Neither may enter prior snapshots. Assert disjoint firm sets, zero hidden dependencies, and identical scored example IDs across methods. Report model failures explicitly.

## Comparisons

Use equal visible information and the same validation budget. Compare empirical quantiles conditional on industry and size with a global fallback for cells below 30 training firms, CatBoost quantile regression, a small MLP and the transformer. For F add last observed sales. Compare against a separately trained transformer of identical architecture. Document any intervals calibrated from residuals.

| Run | Training | Czech supervision |
| --- | --- | --- |
| SK sanity check | Slovak firms | None, evaluated in SK only |
| Zero-shot | Slovak firms | None, including no CZ calibration or tuning |
| Local | Czech only, random initialization | 500, 5,000 or full training pool |
| Transfer | Slovak checkpoint then Czech adaptation | Same nested subsets as local |
| Joint | Mixed country training with recorded mixture | Same nested subsets as local |

Use nested hash-ordered unique companies, identical Czech validation data for adapted runs and the same untouched Czech test set. Report validation firms separately from the training budget. Skip infeasible budgets explicitly. Include a pooled SK+CZ CatBoost control to isolate gains from extra data. Use seeds 17, 42 and 73 for the main comparisons.

## Scoring and decision

For each example estimate q10, q50 and q90 of S/A. Primary metric is mean pinball loss across these three quantiles, averaged within firm, then equally across firms. For residual u = actual − estimate, pinball loss is max(q·u, (q−1)·u). Report median-prediction MAE in local currency, median absolute ratio error, empirical 80% interval coverage and mean width. Slice by industry, size, year, disclosure and history length. Include counts, missing predictions and zero-sales performance.

Predeclare the primary comparison at 500 Czech training firms on R coarse. Select the strongest local baseline by validation loss. Average paired loss differences over seeds, then bootstrap firms with replacement 2,000 times for a 95% interval. Also compare to the identical unpretrained architecture. The proposed engineering gate is at least 5% relative loss reduction over the strongest local baseline, a paired interval favoring transfer over both controls, and 75–85% empirical coverage. Report coverage uncertainty and interval width. Treat small or unstable cohorts as inconclusive. Report F separately before claiming reuse.

**Selection bias limits the claim.** Hiding income statements from voluntary Czech disclosers tests reconstruction on disclosers. A separate authorized sample of complete accounts from actual non-disclosers is needed to measure performance there. Never count an imputation as a label. If transfer fails, keep the strongest baseline and investigate taxonomy, missingness and distribution shift before scaling.
