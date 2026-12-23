# Working on Firmetry

Read [README.md](README.md) and [the plan](docs/plan.md). For general implementation work, start with the first unfinished work order in the [Slovak discovery pilot](docs/discovery.md), beginning with D01. Reuse the existing sampler, registry cache and coverage code. Keep the strict sales parser as the reference. Store experimental labels separately. Resume new model development after the discovery report and a real-data baseline for the chosen task. For a named task, read its linked contracts and check the prerequisites. Keep each change reviewable and document what actually runs.

## Engineering defaults

- Use Python 3.12, uv with a committed lockfile, a src/firmetry package, pytest and Ruff. Prefer typed, small modules and a CLI. Keep PyTorch and CatBoost optional for ingestion.
- Start locally with JSON, Parquet and DuckDB. Separate source adapters, normalization, dataset construction and modeling. Keep network calls out of parsers and training.
- Test on CPU with synthetic fixtures and mocked HTTP by default. Keep live registry checks opt-in, bounded and cached. Document any untested external dependency.
- Keep raw data, private records, identifiers from real cases, credentials, generated panels, weights and run logs out of Git. Add ignore rules before generating them. Only synthetic case data belongs in tests.
- Keep accounting values exact through normalization. Preserve source evidence, units and period roles. Keep reported facts, arithmetic derivations, estimates and reviewer corrections distinct.
- Split by company before creating examples. Apply the disclosure mask before computing any features, scales or embeddings. A hidden value must have no effect on model inputs.
- Update the README as commands become available. For behavioral changes add a regression test. Version changes to mappings, cohorts, splits, masks and targets. Never tune against Czech test scores.

## Handoff after each change

Record the task ID, changed behavior, exact commands run, checks passed or skipped, and next unblocked task. For experiments include the manifest location, baseline comparison and limitations. A failed transfer experiment is a valid result.
