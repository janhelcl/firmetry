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
