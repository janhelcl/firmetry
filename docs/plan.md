# Delivery plan

## Current priority

Start with the [Slovak data discovery pilot](discovery.md). Offline replay, two Slovak mappings, stratified sampling, cache diagnostics and synthetic CPU experiments are available. The next deliverable is a report on real filings. Use these work orders to complete the data work in F02 and select the first real baselines in F04.

| Order | Work | Acceptance evidence |
| --- | --- | --- |
| [D01](discovery.md#d01--draw-and-collect-the-sample) | Freeze an eligible draw and collect its 2019–2025 filings | Reproducible selection, bounded resume and completeness by firm |
| [D02](discovery.md#d02--profile-every-statement-line) | Profile every cell on 699 and 687 | Firm-year totals, missingness and history counts reconcile |
| [D03](discovery.md#d03--compare-label-definitions) | Compare four strategies and review disagreements | Evidence for recovered totals, bias estimates and unresolved cases |
| [D04](discovery.md#d04--decide-which-tasks-to-run) | Publish the aggregate report | Per-task cohort counts, limitations and a justified decision |

Develop D02–D03 against synthetic fixtures while acquiring the sample. F03 Czech source review can proceed in parallel. Preserve existing replay and smoke tests throughout.

## F01 — Offline statement replay

Build a minimal installable package, CLI, ignore rules and CPU CI. Read [the data contract](data.md), [the mapping](../specs/sk-699.json) and [the sparse synthetic case](../specs/replay-case.json). Implement a fixture builder that expands the case into RÚZ-shaped entity, filing, report and template JSON. Exercise the production parser on that bundle. The builder may use the supplied table dimensions and placeholders for unmapped labels. Keep expected outputs independent of parser logic.

Target commands from a fresh checkout after implementation

```sh
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv run firmetry replay --input tests/fixtures/sk699 --out artifacts/demo
```

- Generate and commit the synthetic input directory under tests/fixtures/sk699. Use one JSON file per object named entity.json, filing.json, report.json and template.json.
- Write facts.parquet, checks.parquet, quarantine.jsonl and manifest.json. Print input, emitted, skipped and failed counts. Return 0 on a clean run, 2 for data validation failures and 1 for runtime errors.
- Test exact current and comparative values, zero versus blank, units, row offsets, derived sales and all checks in the case. Verify that replaying twice yields identical sorted logical records and no duplicates. Compare logical hashes excluding run timestamps.
- Mutate a number, a period, a table length and a template ID separately. Assert the documented failures. No network, CUDA or external credentials required.

## F02 — Slovak registry adapter

Depends on F01. Implement [bounded acquisition](data.md#slovak-acquisition) with a raw cache and restartable manifest. Support both replay bundles and fetched objects through one parser.

```sh
uv run firmetry sk fetch --since 2024-01-01 --max-entities 25 --max-requests 150 --out artifacts/sk
uv run firmetry normalize --input artifacts/sk --out artifacts/panel
```

Test pagination, missing optional keys, interrupted traversal, changed records, tombstones, backoff and an exhausted request budget with a fake transport. Confirm one real public 699 example against the source before scaling. Inventory template frequencies and add microenterprise forms with independent checks and fixtures. Report unsupported share, filing lag, histories per firm and paired statement coverage. An ID-ordered pilot estimates feasibility only.

## F03 — Czech sample and harmonization

Can start after F01. Implement the [reviewed Czech import](data.md#czech-import). Create a synthetic Czech full filing and two abbreviated variants. Verify equivalent EUR and CZK examples produce the same scale-free ratios and that missing rows survive as missing. Build a coverage table by year, size band, industry and disclosure type, including sampled firms with no usable filing. Validate the first reviewed cases against source pages. Freeze a mapping and population report before benchmarking.

## F04 — Frozen benchmark and baselines

For real Slovak runs, use tasks supported by D04 and freeze their protocols first. Begin with simple statistical predictors and CatBoost for eligible tabular targets. Czech experiments also require F03. Use [the sales protocol](benchmark.md) for reconstruction and forecasting. Export immutable split, mask and example manifests. Run the SK benchmark first if Czech labels are still being collected. Add leakage tests and a tiny synthetic end-to-end benchmark to CI. Save per-example predictions and a Markdown scorecard for every baseline, including failed predictions and exclusions.

## F05 — Pretraining and reuse

Resume development after D04 and a reproducible F04 real-data baseline with error analysis for the selected task. Follow [the model design](model.md), overfit a tiny clean batch, run a full CPU smoke test, then profile a single GPU. Compare supported tasks with their fixed baselines. Only expand the training set after an audit of coverage, leakage, throughput and memory.

## F06 — Czech transfer decision

Depends on F03–F05. Run the matched-budget comparisons, report paired uncertainty and inspect failures by industry and disclosure pattern. Publish an aggregate research summary with the decision in [the protocol](benchmark.md). Record insufficient evidence if the sample cannot support a comparison.

## Later questions

Prioritize based on observed failure modes. Candidate extensions include extracting Czech PDF tables with provenance, more reporting templates, peer retrieval with independent relevance judgments, and joint cash-flow scenarios with exact accounting constraints. Defer infrastructure services, presentation layers and automated valuations until there is evidence of utility.
