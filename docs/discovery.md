# Slovak data discovery pilot

**Decision to make.** Which financial quantities can Firmetry learn reliably from Slovak annual accounts, for which companies, and over what history? The deliverable is an empirical report with a decision for each task. Czech SMEs remain the target population. Sales reconstruction is one downstream test of a reusable representation.

The [initial cache audit](../README.md#f02-and-f04-verification) found zero complete sales labels in two small, unreviewed caches. Registry ordering, report rejection and blank sales lines can all affect this result. Test whether requiring every component selects firms with several revenue streams and disproportionately excludes pure service or trading businesses. Treat the meaning of blanks as an open question.

## D01 — Draw and collect the sample

1. Build a dated frame of private, standalone, nonfinancial Slovak companies independently of statement availability. Document the source, permitted use, industry crosswalk, ownership and scope evidence, employee vintage, exclusions and unknowns. Keep the existing `ico,industry,employees` CSV and a separate local evidence table. Record the frame reference date and any bias from excluding ceased firms. Preserve leading zeros.
2. Target **2,000–5,000 distinct firms** across manufacturing, trade and services. Reuse `firmetry sk sample` with seed 17 and a starting quota of 250 per industry × employee band (0–9, 10–49, 50–249, unknown). These defaults select up to 3,000 firms. Freeze quotas, frame and draw hashes before checking filings. Report shortfalls, gaps, entries and exits. Never replace a firm because its accounts are sparse.
3. Collect fiscal years **2019–2025 inclusive** for the frozen draw. Resolve each IČO to registry entity IDs using a documented lookup or versioned index. Verify the returned IČO and retain unmatched and ambiguous cases. A change-feed start date cannot select a fiscal year. Reuse the [RÚZ client and cache](data.md#slovak-acquisition) for linked filings, reports and templates. Bound requests, count retries, persist progress per firm and resume without double counting. Keep a capped retrieval distinct from a completed search with no filing.
4. Start with a bounded subset of the draw to measure requests per firm and estimate the collection budget. Continue the same draw in batches. Record dates, source versions, failed requests and completeness. Treat a partial run as provisional.

**Target CLI** for implementation. The existing sampler takes a reviewed frame. Add targeted acquisition and offline discovery, with a local, versioned IČO-to-entity index and a configurable request cap. The example cap covers an initial batch.

```sh
firmetry sk sample --frame data/sk/frame.csv --seed 17 --per-stratum 250 --out artifacts/draw
firmetry sk collect --sample artifacts/draw --index data/sk/entities.csv --from-year 2019 --to-year 2025 --max-requests 500 --out artifacts/collection
firmetry sk discover --sample artifacts/draw --input artifacts/collection --out artifacts/discovery
```

Deliver a reproducible index builder or import procedure with the collection command. Document the source and verify that it covers the frame date. Define the index columns as `ico,entity_id`, one row per distinct pair. Record index source, vintage and digest in the collection manifest. Refuse resume against changed inputs or years. Test duplicate IDs, ambiguous matches, tombstones, budget exhaustion, restart and digest mismatches with mocked transport. A resumed run must reproduce the logical output of an uninterrupted run.

## D02 — Profile every statement line

Extend the offline reader for **Úč POD 699 and Úč MUJ 687**. Preserve every data cell in assets, funding and income tables, including unmapped rows, gross amounts, corrections, current and comparative columns. Key each cell by source version, table, row and data column. Include template fingerprint, label, period role, unit, raw text, parsed decimal, status and optional mapped concept. Reuse the [data contract](data.md#logical-outputs). Keep unsupported layouts and malformed reports in the disposition counts. Distinguish a missing table from a blank cell. Profile cells only where the layout and column roles are verified, retaining the report's validation status.

- Start with one row per sampled firm × requested year, including absent firms. Distinguish incomplete retrieval, no match, no filing, unsupported form, scope or period exclusions, failed checks, unresolved versions and usable reports. Preserve all reasons at report level. Reconcile mutually exclusive primary outcomes to seven times the draw size.
- Profile each line by form, year, industry and size. Count blanks, explicit zeros, positive and negative values and parse failures. Report quantiles, joint missingness of sales components, year-to-year transitions, filing lags, observed history lengths and consecutive pairs. Keep comparative values separate from independent firm-years.
- Use one eligible current report per firm-year under the [version rules](data.md#logical-outputs). Keep unresolved conflicts out of label counts. Classify availability of a positive asset anchor separately so assets and sales do not filter the entire discovery panel.

Test both template layouts, unmapped lines, partial histories, explicit zero versus blank, repeated comparatives and conflicting amendments. Verify per-line totals against the expected cells and strict cohort counts against `sk coverage` under identical version and eligibility rules.

## D03 — Compare label definitions

Apply all four strategies to the same frozen firm-years. Preserve the raw cells and the strict parser. Store one candidate outcome per firm-year and strategy, with strategy, version, amount or exclusion reason, evidence cell IDs, formula, reconciliation residuals and review status.

| Strategy | Computation | Permitted use |
| --- | --- | --- |
| Strict sales | Sum observed POD rows 03–05 or MUJ rows 02–03, including explicit zeros. Require every component. | Reference sales cohort |
| Reconciled sales | Retain strict sales. For incomplete cases derive the sales total only when the accounting identities determine it uniquely. | Candidate extension subject to review |
| Blank-as-zero sensitivity | Replace blank sales components with zero in a temporary copy. Flag all-blank cases separately. Exclude absent tables, parse errors and undisclosed cells. | Measure sensitivity and contradictions only |
| Reported net turnover | Use the observed POD row 01. Record unavailable for MUJ. | Separate target with its own cohort and metrics |

Each official income statement gives an identity for checking the sales sum. Use the same period, units, version and signed amounts throughout.

- [POD, page 10](https://pfseform.financnasprava.sk/Formulare/VzoryTlaciv/UZPODv14.pdf) gives sales as row 02 less the sum of rows 06–09.
- [MUJ, page 4](https://pfseform.financnasprava.sk/Formulare/VzoryTlaciv/UZMUJv14.pdf) gives sales as row 01 less the sum of rows 04–07.

Require observed operands for subtraction. If another operand is missing, leave the result unresolved unless an independent, documented identity determines it exactly. A unique total can coexist with several unknown components. Preserve those blanks. Test the formula on complete cases first. Withhold conflicting or rounded cases from exact recovery. A check using the same equation that constructed the value supplies no independent validation. For example, MUJ operating revenue of €860,000 and observed rows 04–07 summing to €10,000 imply €850,000 in sales. If both sales lines are blank their individual amounts remain unknown. If row 07 is also blank, this equation alone cannot determine sales.

Report coverage over all sampled firm-years and conditional on a valid report, plus the subset with positive assets. Show absolute counts, overlap, incremental recoveries, losses, zero and negative sales, disagreement magnitudes and failed or unavailable checks by stratum. Compare the industry, size and asset distributions of included and excluded firms. Label unweighted results as sample estimates. Use frame counts for any stratified population estimate and disclose coverage gaps.

### Manual review

Freeze a seeded review sample across forms, industries, years and disagreement types. Start with five cases per populated form × disagreement type, or all if fewer, plus matched agreement controls. Freeze the review seed and sampling order before inspecting the source documents. Include service-only, goods-only, all-blank and underdetermined cases where available. Record shortfalls and expand when a pattern remains unclear.

Check original statements, hashes, row alignment and applicable filing instructions by form and year. Record reviewer, date, evidence locator, verdict and rationale. Distinguish extraction errors, supported zeros, exact totals, conflicting evidence and unresolved omissions. Report reviewed counts and exceptions. A blank PDF cell alone cannot establish zero. Document any accepted extension in a versioned target contract and repeat the strict comparison. Keep sensitivity values out of training and scoring.

Regression fixtures must cover complete sales, one missing component, several missing components with a recoverable sum, another missing revenue line, a signed inventory change, contradictory totals, turnover differing from sales and explicit zero sales.

## D04 — Decide which tasks to run

Publish an aggregate `report.md` backed by local `manifest.json`, `firm_years.parquet`, `cells.parquet`, `line_profiles.parquet`, `label_candidates.parquet`, `reviews.csv` and `task_coverage.csv`. Link each report table to its inputs. Keep all generated outputs under ignored paths and publish only a reviewed aggregate summary. Record code revision, hashes, versions, exclusions, collection completeness and reproducible commands. Keep identifiers, source records and case reviews local. Test offline regeneration on synthetic data and verify stable logical hashes.

| Candidate task | Count eligible examples and check |
| --- | --- |
| Masked statement reconstruction | Visible context and verified held-out cells. Separate answers recoverable by arithmetic. |
| Company representation learning | Partial histories with eligible pretraining targets. Evaluate reuse on a held-out downstream task. |
| Next-year balance sheet | Consecutive years with a verified next-year concept and a defensible input cutoff. |
| Profitability | Observed net result and positive current assets for net result / assets. Mask equivalent balance-sheet result lines. |
| Sales reconstruction and forecasting | Count [R and F](benchmark.md#two-tasks-with-one-target-definition) separately for each eligible label version. |
| Peer retrieval | Eligible companies and independent relevance judgments. Record missing judgments as an evaluation gap. |

For each task show unique firms and examples by split, year, industry, size and form. Specify visible information, target provenance, leakage checks, missingness bias, baseline and evaluation metric. Freeze these choices before scoring and keep test outcomes out of rule and model selection. Use [company and time splits](benchmark.md#splits-and-leakage-tests) even for unsupervised training. A firm missing sales may support other tasks.

Assign **proceed**, **collect more** or **defer** per task. Justify minimum firm counts per split for each task before scoring. Proceed to a real Slovak baseline only with reviewed target semantics, documented coverage, viable disjoint cohorts and passing leakage tests. Record missing evidence explicitly. Compare CatBoost with simple statistical predictors for eligible tabular tasks on identical examples. Require a reproducible baseline scorecard and error analysis before resuming transformer development. Czech transfer additionally requires reviewed Czech labels and a frozen crosswalk.
