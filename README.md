# Firmetry

Can a model trained on financial statements recover useful information about a Czech SME when only an abbreviated balance sheet is public?

Firmetry is a research project to learn a reusable, probabilistic model of private companies from annual accounts. **Czech SMEs are the target population.** Slovak structured filings give us a way to prototype quickly and measure cross-country transfer. The first release is a research benchmark. The offline replay runs on synthetic test vectors.

## First experiment

Give the model up to five years of coarse balance sheets. Hide all income statements. Ask for the distribution of sales in the last observed year. Compare a masked transformer with sector statistics, CatBoost and an MLP on the same firms. Then use the same checkpoint to forecast next-year sales with a richer history.

The practical question is how much Slovak pretraining improves Czech estimates at a fixed Czech data budget. A plausible estimate still needs a prediction interval and a clear distinction from reported accounts.

## F01 offline replay

Use Python 3.12 and uv. The checked-in bundle is synthetic. Regenerate it with `uv run python tools/build_fixture.py`.

```sh
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv run firmetry replay --input tests/fixtures/sk699 --out artifacts/demo
```

The example writes 40 facts and eight passing reconciliations to Parquet, an empty quarantine.jsonl and a manifest.json with logical hashes. A structural failure produces no facts. A failed reconciliation retains evidence for review. Exit codes are 0 for success, 2 for invalid data and 1 for runtime errors. The synthetic 699 layout accepts EUR with multiplier one and up to two fractional digits. First observation supplies the fallback availability date.

## Implementation handoff

Start with [the first work order](docs/plan.md#f01--offline-statement-replay) and [agent instructions](AGENTS.md). The commands in the specifications describe the target interface.

| Document | What it defines |
| --- | --- |
| [Delivery plan](docs/plan.md) | Ordered work, dependencies and acceptance tests |
| [Data contract](docs/data.md) | RÚZ acquisition, Czech import, filing versions and reconciliation |
| [Experimental protocol](docs/benchmark.md) | Cohorts, disclosure masks, holdouts, metrics and transfer tests |
| [Model design](docs/model.md) | Pretraining, inference, uncertainty and compute budget |
| [Template 699 mapping](specs/sk-699.json) and [test vector](specs/replay-case.json) | Machine-readable starting point for the parser |

Later applications include peer search, review of unusual accounts and conditional financial scenarios for valuation. Each needs its own validation. A reconstructed number must never appear as an observed fact.

[MIT license](LICENSE) for this repository. Source datasets have their own terms.

## F02 offline source audit

Run the following from the repository root with a fresh `artifacts/sk-fixture` directory path. The builder uses the checked-in synthetic bundle and a simulated registry transport.

```sh
uv run --locked python tools/build_sk_cache.py
uv run --locked firmetry sk audit --input artifacts/sk-fixture --out artifacts/sk-audit
uv run --locked firmetry normalize --input artifacts/sk-fixture --out artifacts/sk-panel
```

The audit reads the local cache without fetching missing objects. Inspect `artifacts/sk-audit/audit.json` before using the panel. A zero exit code means the audit ran successfully. Check traversal completeness, missing references and report dispositions separately. A company with two submissions for the same year contributes at most one paired year. Only current periods with both observed assets and sales in the same accepted report count.

Mapping `sk-699-v2` pins the entire synthetic template. Changes to JSON key order or whitespace leave the template fingerprint unchanged. A change to row metadata requires review even when the dimensions still match. Replay and normalization now derive matching fact IDs from identical raw bundle bytes. Rebuild previous panels before comparing IDs across versions.

### F02 verification and handoff

The offline commands above produced one paired firm-year, 40 facts and eight passing checks. The local outputs are `artifacts/sk-audit/audit.json` and `artifacts/sk-panel/manifest.json`. Both consumers verify the current object IDs and raw SHA-256 digests against one manifest snapshot. A corrupt object stops the run. The audit counts distinct missing child IDs by kind, including references to deleted objects.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --isolated pytest -q
uv run --locked --extra research pytest -q
uv build --wheel --out-dir artifacts/sk-wheel
```

Ruff and the wheel build passed. The isolated suite passed 169 tests and skipped three optional research modules. With research dependencies, all 207 tests passed. The next F02 step is an opt-in comparison of one public 699 report with its source, including the header roles, units and comparative period. No live registry or reviewed Czech source was used for this audit.

## F02 registry pilot

The fetch command contacts RÚZ. Use a separate output directory for each pilot. Repeat a capped invocation to resume its queue. Every HTTP attempt consumes budget. A completed traversal advances its feed watermark. The Python `fetch` API also supports `feed="filing"` and `feed="report"`.

```sh
uv run firmetry sk fetch --since 2024-01-01 --max-entities 25 --max-requests 150 --out artifacts/sk
uv run firmetry sk audit --input artifacts/sk --out artifacts/pilot-audit
uv run firmetry normalize --input artifacts/sk --out artifacts/panel
```

Only mocked HTTP and the synthetic template layout have been verified. Inspect completeness and quarantine before use. The normalizer excludes failed reconciliations. A reviewed API header and unit mapping, live template hash pin, microenterprise forms, and nonfinancial population audit remain prerequisites for a real cohort.

## F03 synthetic Czech profiles

```sh
uv run firmetry cz import --input tests/fixtures/cz/cells.csv --sample tests/fixtures/cz/sample.csv --out artifacts/cz
```

The [CSV contract](docs/data.md#czech-import) uses synthetic forms `full`, `small_abbreviated`, and `micro_abbreviated`. For `balance_sheet`, A, E and L represent assets, equity and liabilities. For full `income_statement` rows, G and P sum to sales. T is separate turnover. Use current or prior with current_net or prior_net respectively. Use CZK or EUR with multiplier 1 or 1000. The sample columns are ico, year, industry and size_band. The coverage table keeps sampled firms with no filing. Review source pages, document corrections and freeze real form crosswalks before using any reviewed company data in experiments.

## F04–F06 CPU experiments

The research extra installs CPU PyTorch, NumPy and CatBoost. The following commands build artificial panels with 35 firms per country and run the complete smoke test. Use fresh output directories for new runs. The split and mask manifests are frozen on creation.

```sh
export OMP_NUM_THREADS=1
uv run --locked --extra research pytest -q
uv run python tools/build_smoke.py
uv run --extra research firmetry benchmark --input artifacts/synthetic/SK.parquet --task R --out artifacts/demo-R --tiny
uv run --extra research firmetry benchmark --input artifacts/synthetic/SK.parquet --task F --out artifacts/demo-F --tiny
uv run --extra research firmetry transfer --sk artifacts/synthetic/SK.parquet --cz artifacts/synthetic/CZ.parquet --out artifacts/transfer-smoke --tiny
```

- **F04** reads normalized Parquet. R exposes assets and equity. F adds historical sales information. The example builder uses five annual slots, company splits and the specified target years. It requires a later label vintage for F. A retrospective collection with all years first seen together may yield no forecast examples. The CLI currently uses accounts only. Industry and size are unknown, so sector predictions use the global fallback when subgroup data is absent.
- **F05** writes the transformer checkpoint, configuration and learning curves under `model/`. Use `firmetry.inference.predict_sales(examples, checkpoint, manifest_hash, out)` to export estimates in base units to a separate predictions.parquet. The input token values are ratios to visible assets. The transformer applies asinh internally.
- **F06** evaluates R coarse with a Slovak checkpoint, Czech adaptation, local and pooled controls, zero-shot and joint training. The tiny run uses seed 17 and budgets of eight and all available training firms. Its decision is always inconclusive. The full configuration uses seeds 17, 42 and 73 and skips infeasible budgets. Each budget has a scorecard and each seed has a results file. See [the experimental protocol](docs/benchmark.md) for the required audits before interpreting any comparisons.

### Local verification

The commands above and the F01 checks ran on Python 3.12. In the synthetic run, `artifacts/demo-R/manifest.json` covers 61 examples and `artifacts/demo-F/manifest.json` covers 35. The R test set has only four firms. CatBoost achieved mean pinball loss 0.0146 and the tiny transformer 0.0349. These values describe an artificial relationship built into the fixture. The matched-budget smoke result in `artifacts/transfer-smoke/manifest.json` provides no evidence for a real deployment decision.

The next work is the F02 and F03 source audit. Live API verification, reviewed Czech filings, legal disclosure crosswalks, linked-company grouping, coverage-based cohort selection, GPU profiling and matched real-data training remain open. No live registry data, checkpoints or run outputs are committed.
