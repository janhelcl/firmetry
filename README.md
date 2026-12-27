# Firmetry

Can a model trained on financial statements recover useful information about a Czech SME when only an abbreviated balance sheet is public?

Firmetry is a research project to learn a reusable, probabilistic model of private companies from annual accounts. **Czech SMEs are the target population.** Slovak structured filings give us a way to prototype quickly and measure cross-country transfer. The first release is a research benchmark. The offline replay runs on synthetic test vectors.

## Current milestone

[Experiment 2](docs/reconstruction.md) compares asset size, a balance-sheet snapshot and up to five years of history for equity, profitability, inventory and receivables. Snapshot CatBoost reduced typical equity error. History showed no reliable reduction in pinball loss. One very small asset denominator dominated the two primary test averages. See the [scorecard](reports/reconstruction-v1/scorecard.md).

The [first Slovak pilot](docs/sk-pilot.md) compared four label definitions on 3,000 firms and ran strict sales reconstruction on 76 held-out firms. Global quantiles had lower pinball loss and better interval coverage than CatBoost. The loss difference remains uncertain. Manual review of candidate extensions is open.

## Downstream sales experiment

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

See the [pilot decisions](docs/sk-pilot.md), [discovery work orders](docs/discovery.md) and [agent instructions](AGENTS.md). The commands in the specifications describe the target interface.

| Document | What it defines |
| --- | --- |
| [Discovery pilot](docs/discovery.md) | Sampling, full-line extraction, label review and task selection |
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

Mapping `sk-699-v3` pins the entire synthetic template. Changes to JSON key order or whitespace leave the template fingerprint unchanged. A change to row metadata requires review even when the dimensions still match. Replay and normalization now derive matching fact IDs from identical raw bundle bytes. Rebuild previous panels before comparing IDs across versions.

### F02 verification and handoff

The offline commands above produced one paired firm-year, 40 facts and eight passing checks. The local outputs are `artifacts/sk-audit/audit.json` and `artifacts/sk-panel/manifest.json`. Both consumers verify the current object IDs and raw SHA-256 digests against one manifest snapshot. A corrupt object stops the run. The audit counts distinct missing child IDs by kind, including references to deleted objects.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --isolated pytest -q
uv run --locked --extra research pytest -q
uv build --wheel --out-dir artifacts/sk-wheel
```

Ruff and the wheel build passed. The isolated suite passed 169 tests and skipped three optional research modules. With research dependencies, all 207 tests passed. Those counts cover the earlier offline audit. The live pilot is documented below.

## F02 registry pilot

The fetch command contacts RÚZ. Use a separate output directory for each pilot. Repeat a capped invocation to resume its queue. Every HTTP attempt consumes budget. A completed traversal advances its feed watermark. The Python `fetch` API also supports `feed="filing"` and `feed="report"`.

```sh
uv run firmetry sk fetch --since 2024-01-01 --max-entities 25 --max-requests 150 --out artifacts/sk
uv run firmetry sk audit --input artifacts/sk --out artifacts/pilot-audit
uv run firmetry normalize --input artifacts/sk --out artifacts/panel
```

### F02 public source checks

The [reviewed forms](docs/data.md#reviewed-slovak-forms) support Úč POD 699 and Úč MUJ 687. Audit and panel manifests now list both mapping versions under `mapping_versions` in schema 2. Rebuild previous panels before comparing fact IDs. The audit includes reconciliation counts and missing current sales components. A completed traversal may still contain quarantined reports. Normalization exits 2 when it writes quarantine records.

The December 2026 pilot used separate caches with a 25-entity limit and a 150-request budget per feed start date. Both original statement PDFs matched their registry digests. All 38 mapped POD cells matched the PDF, including blanks. The MUJ example confirmed the two net columns, whole euros and reported zeros amid blank rows.

| Changed since | Requests | Traversal | Reports | Accepted | Checks | Paired reports |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| 2024-01-01 | 150 | Capped | 81 | 13 POD | 104 pass | 0 |
| 2026-12-22 | 139 | Complete | 70 | 2 MUJ | 5 pass, 11 unavailable | 0 |

All 13 POD reports came from one company. All 15 accepted reports lacked current goods sales. These ID-ordered pilots cannot estimate population coverage. Inspect the missingness pattern in a stratified nonfinancial sample before training. Keep blank sales distinct from zero.

## F02 and F04 Slovak sampling and coverage

Start with a reviewed list of eligible private, standalone, nonfinancial firms. The sampler trusts that review. Use one CSV row per firm with columns `ico,industry,employees`. Keep all eight identifier digits. Use `manufacturing`, `trade` or `services` and an employee count of 0–249 or an empty field for unknown. The sampling bands are micro (0–9), small (10–49), medium (50–249) and unknown. Employee counts are a size proxy. Keep real frames under ignored `data/` and outputs under `artifacts/`.

The synthetic example uses the offline cache from F02. Choose fresh output directories. The sampler selects up to the quota in each industry and size band using a seeded hash ranking. Keep the resulting sample.csv and manifest.json together. Coverage checks the sample digest before joining firms to the local cache.

```sh
.venv/bin/firmetry sk sample --frame tests/fixtures/sk-frame.csv --seed 17 --per-stratum 2 --out artifacts/pilot-sample
.venv/bin/firmetry sk coverage --input artifacts/sk-fixture --sample artifacts/pilot-sample --year 2023 --year 2024 --out artifacts/pilot-coverage
```

In `coverage.json`, each firm contributes one outcome per requested year. A firm missing from the cache stays in the denominator. A cached firm may have no matching report, only rejected reports or multiple valid reports. The pilot excludes unresolved versions under the D02 rules. For a single valid report, check positive current assets before classifying current sales. Add zero and positive sales counts for the usable label count. Dispositions and missing component counts describe reports, so their totals can differ from firm counts.

Use `--all-cached` in place of `--sample DIR` to diagnose an unreviewed cache. This includes distinct eight-digit identifiers only. Cache completeness describes the registry traversal. Neither a completed traversal nor an absent report establishes that a sampled firm never filed. Sampling does not fetch additional records.

### F02 and F04 verification

```sh
for n in 1 2; do
.venv/bin/firmetry sk coverage --input artifacts/sk-live$n --all-cached --year 2021 --year 2022 --year 2023 --year 2024 --year 2025 --out artifacts/pilot-live$n
done
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --isolated pytest -q
OMP_NUM_THREADS=1 uv run --locked --extra research pytest -q
uv build --wheel --out-dir artifacts/pilot-wheel
```

Ruff and the wheel build passed. The isolated suite passed 247 tests with three optional skips. The research suite passed all 285 tests.

The synthetic sample yielded one usable sales label in 2023 and none in 2024 across three firms. The two unreviewed caches contained three and 18 distinct usable identifiers respectively. Neither cache yielded a complete label in 2021–2025. In 2025, the second cache had one firm without a matching report, 15 with no valid report and two with incomplete sales. Both lacked goods sales and one also lacked combined product and service sales. The first cache was capped. These results cannot estimate population coverage.

[D01](docs/discovery.md#d01--draw-and-collect-the-sample) specifies how to move from this cache diagnostic to a frozen draw and targeted collection.

## D01 frame and targeted collection

### D01 public source screening

The [Slovak RPO](https://rpo.minv.sk/new/) publishes [initial export files](https://frkqbrydxwdp.compat.objectstorage.eu-frankfurt-1.oraclecloud.com/susr-rpo/?prefix=batch-init/). The [API schema copy](https://github.com/bratislava/susr-rpo-openapi-schema/blob/master/susrRpoOpenAPISpec.json) describes the bulk format and earlier licensing terms. Check current permitted use and attribution before approving a frame. Keep the original compressed files under ignored `data/sk/rpo/`.

```sh
uv run --locked python tools/prepare_sk_review.py --input data/sk/rpo --out artifacts/rpo-screen-v3-2026-12-05
```

This offline screen writes `queue.csv` with source line numbers and an export digest in `manifest.json`. It selects records without a termination date, with domestic private nonfinancial sector code 11002, an entry date by the export date and one active eight-digit identifier. Its provisional CL010579 division mapping covers manufacturing 10–33, trade 46–47 and selected services 49–53, 55–56, 58–63, 69, 71–75 and 77–82. It excludes other sectors and unknown codes. Duplicate IČOs across the 23 shards collapse when their records agree and are dropped when they conflict.

The approved review gate is rules-only, with no per-record audit. Under it the screen derives `standalone` from the legal form valid at the export date: the branch and unit forms (002, 005, 332, 501, 514, 521 in CL000056) mark a record not standalone, any other current form marks it standalone, and a record without a current form stays unknown. `evidence` is always yes because every row carries a shard and line locator back into the export. No employee counts exist in RPO and none are inferred. The 2026-12-05 export queued 220,211 unique IČOs, all standalone-yes: branch-form records exist in the export but none carry sector code 11002, so the sector filter already removed them. The rules-only gate is a documented deviation from the per-record review `docs/discovery.md` describes; the queue still cannot skip the frame step below. Keep RPO record IDs separate from RÚZ entity IDs.

### Prepare the draw offline

Use reviewed company evidence independent of account availability. Keep it under ignored `data/sk/` and retain the supporting records keyed by IČO. The review CSV header is

```csv
ico,industry,employees,private,standalone,nonfinancial,entry_date,exit_date,evidence
```

Use unique eight-digit identifiers. The four flags take `yes`, `no` or `unknown`. Only four affirmative answers qualify. The evidence flag confirms that a reviewer checked the supporting records. A blank employee count goes into the unknown band. Counts above 249 are excluded. Use ISO dates. An empty exit means no recorded exit. Use `unknown` when exit status is uncertain. Entry must be known and on or before the frame date. Exiting on or before that date excludes the firm, which introduces survivorship bias.

Supply metadata JSON with `source`, `permitted_use`, `frame_date`, `employee_vintage` and `industry_crosswalk`. Use dates in YYYY-MM-DD format and an employee vintage no later than the frame date. Map every input industry label to `manufacturing`, `trade` or `services` in the crosswalk object. The source and eligibility assertions require human review.

Under the rules-only gate, `tools/build_sk_reviewed.py` maps the screened queue onto this table: `private` and `nonfinancial` come from sector code 11002 (Národné súkromné nefinančné korporácie), `standalone` and `evidence` pass through from the screen, `employees` stays blank and every queued row keeps a known entry date with no recorded exit.

```sh
uv run --locked python tools/build_sk_reviewed.py --queue artifacts/rpo-screen-v3-2026-12-05/queue.csv --out data/sk/reviewed.csv
uv run --locked python -m firmetry.sk_frame --evidence data/sk/reviewed.csv --metadata data/sk/frame_metadata.json --out artifacts/frame
uv run --locked firmetry sk sample --frame artifacts/frame/frame.csv --seed 17 --per-stratum 250 --out artifacts/draw
```

The 2026-12-23 run used `artifacts/rpo-screen-v3-2026-12-05`, `data/sk/frame_metadata.json` (frame date 2026-12-23, employee vintage 2026-12-05), `artifacts/frame-v1` and `artifacts/draw-v1`: all 220,211 reviewed firms joined the frame with zero exclusions. Because RPO carries no employee counts, every firm lands in the unknown size band, so the draw is stratified by industry only: seed 17 with 1,000 per industry yielded 3,000 firms (manufacturing 35,382 eligible, trade 40,629, services 144,200, zero shortfall). The size-class split from the 12-stratum plan is recovered after the draw, when RÚZ resolution returns each firm's `velkostOrganizacie`.

Inspect `artifacts/frame/frame.json` for hashes, entries, exits, exclusions and unknowns. Keep it alongside the CSV. Sampling checks its digest of the CSV and freezes the report hash, date and all 12 quota shortfalls in `artifacts/draw/manifest.json`. Legacy reviewed CSVs without an adjacent JSON remain supported. Check the target of 2,000–5,000 distinct firms before proceeding. Never refill a stratum based on filing availability.

### Import the registry index

Use a dated, reviewed RÚZ entity snapshot covering the frame date. Confirm its coverage with the provider and preserve its release identifier and scope locally. For a snapshot with string columns `ico` and `id`, run this DuckDB query in the repository root to produce the local index.

```sql
COPY (
  SELECT DISTINCT ico, id AS entity_id
  FROM read_csv('data/sk/registry.csv', header=true, all_varchar=true)
  ORDER BY ico, entity_id
) TO 'data/sk/entities.csv' (HEADER, DELIMITER ',');
```

Alternatively, obtain IDs for each frozen IČO with the [RÚZ Open API](https://registeruz.sk/cruz-public/home/api). Use `uctovne-jednotky?ico=<eight digits>&zmenene-od=2000-01-01&max-zaznamov=100`, recording the change cutoff as a potential coverage gap. Follow `pokracovat-za-id` with the last ID while `existujeDalsieId` is true. Preserve every distinct pair. Keep failed or unfinished lookups out of the finished index until resolved. Respect the same caching and request limits as collection.

`firmetry sk resolve` automates that API path for a frozen draw: one IČO-scoped search per sampled firm through the persistent registry cache, never descending into filings, then the index CSV and its sidecar written together with the digest, resolution date and completion counts. The resolver re-reads its own output through the collector's index reader before returning.

```sh
uv run --locked firmetry sk resolve --sample artifacts/draw-v1 --cache artifacts/resolve-v1 --index data/sk/entities.csv --max-requests 500
```

Repeat with the same draw, cache, index and `--since` to resume a capped run; a changed `--since` or draw raises instead of resuming. An index written by a capped run is marked `"complete": false` in its sidecar.

The 2026-12-23 run resolved the full draw-v1 in two capped batches totalling 6,041 requests (2.01 per IČO: one page search plus one entity-object fetch per returned ID). All 3,000 IČOs answered; 2,996 returned at least one entity ID, 18 returned two IDs each and stay ambiguous for collection, and 4 returned none. 27 transient timeouts recovered through the built-in retries. The finished index is `data/sk/entities.csv` with `"complete": true`.

Record the source and dates in `data/sk/entities.csv.json`. Replace the example values and paste the digest from `sha256sum data/sk/entities.csv`.

```json
{
  "source": "Reviewed RÚZ snapshot, release identifier",
  "vintage": "2026-12-20",
  "frame_date": "2026-11-30",
  "sha256": "<64 lowercase hexadecimal digits>"
}
```

The collector verifies the digest and requires vintage on or after the declared frame date. It checks the date against the draw when available. Dates alone cannot prove full coverage. Duplicate pairs and conflicting owners of one ID fail validation. Multiple IDs for one IČO remain ambiguous.

### Run a bounded live batch

```sh
uv run --locked firmetry sk collect --sample artifacts/draw --index data/sk/entities.csv --from-year 2019 --to-year 2025 --max-requests 500 --out artifacts/collection
```

The collector verifies entity identity and follows filing links, selecting reports by fiscal period end. The cache works with `sk audit`, `sk coverage` and `normalize`. Out-of-range reports are intentionally absent. Use the per-firm outcomes in `collection.json` to assess retrieval. The manifest's `complete` flag only means the queue drained. Check `incomplete` for missing or inconsistent links, `fetch_error` for failed requests and `provisional` for pending work. Review `no_index_entry`, `ambiguous_index`, `identity_mismatch`, `tombstone` and `not_found` separately. Only a verified search without in-range filings yields `no_filings`. A `collected` firm still needs statement validation.

Each invocation has its own cap. Repeat the command with the same draw, index, metadata, years and output path to resume. Each attempt counts, with up to three retries per transient failure across batches. Use cumulative attempts divided by finished unique matches for an initial requests-per-firm estimate. Report partial-firm overhead and failures separately. Keep feed traversal in a different directory. `--rps` sets the request rate; it is not part of the resume config, so a run can restart at a different rate without losing cache.

A cache frozen on one draw refuses a different draw unless it is a verified superset. Pass `--previous-sample` and `--previous-index` pointing at the frozen draw and entity index the cache was built from. The collector verifies the previous sample and index against the cached config, requires every previous IČO and index row to carry over unchanged, keeps the year range, then seeds only the new IČOs; already-collected firms are never re-fetched and each extension is recorded in the manifest's `extensions` audit list.

The 2026-12-23/24 collection drained the full collectible draw in six resumable batches totalling 45,544 requests (~15.3 per collected firm; ~52% of filing fetches fell outside 2019–2025 because period ends live inside filing objects and the RÚZ list endpoints return identifier lists only, so the overhead is structural). Outcomes: 2,637 collected, 341 with no in-window filings, 18 ambiguous index entries, 4 not found and zero incomplete firms. 196 transient timeouts were all recovered by the built-in retries. The finished cache is `artifacts/collection-v1` with `"complete": true`.

The 2026-12-24 draw-v2 expansion froze the same frame at seed 17 with 3,000 firms per industry (9,000 total, `artifacts/draw-v2`) and verified it a strict superset of draw-v1: 6,000 new IČOs. `sk resolve` re-resolved the full draw in 18,102 requests (2.01 per IČO, matching draw-v1; 60 transient timeouts recovered), writing `data/sk/entities-v2.csv`: 8,942 single-entity firms, 50 ambiguous with two IDs and 8 not found, with every draw-v1 index row carried over unchanged. The collection cache adopted the superset through the `--previous-sample` path: 5,964 entity tasks seeded (the 6,000 new IČOs minus 32 new ambiguous and 4 new not-found), then drained by one 500-request smoke batch and ten capped batches totalling 92,293 requests (~15.4 per new IČO, matching draw-v1's structural overhead). Final outcomes over the 9,000-firm draw: 7,882 collected, 1,060 with no in-window filings, 50 ambiguous index entries, 8 not found and zero incomplete firms; `artifacts/collection-v1` is complete again as of 2026-12-27. One filing exhausted its four retries during a 2026-12-26 network-degradation window; it was requeued at a batch boundary and fetched cleanly.

### D01 verification and handoff

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --isolated pytest -q
OMP_NUM_THREADS=1 uv run --locked --extra research pytest -q
uv build --wheel --out-dir artifacts/d01-wheel
```

Ruff and the wheel build passed. The isolated suite passed 358 tests with three optional skips. The research suite passed 396 tests. The rules-only queue of 220,211 unique IČOs mapped onto the reviewed table; frame v1 holds all of them with zero exclusions and the frozen draw v1 is 3,000 firms (seed 17, 1,000 per industry). The live RÚZ resolution completed on 2026-12-23 (`data/sk/entities.csv`, complete) and the 2019–2025 statement collection completed on 2026-12-24 (`artifacts/collection-v1`, complete, zero incomplete firms). The next step is the D02 discovery run over the finished cache.

## D02 offline statement discovery

For a frozen draw, use the same sample and targeted collection directories from D01. Discovery checks the draw and cache manifests, rechecks collection outcomes and uses the collected year range. Use a fresh output directory for each snapshot.

```sh
uv run --locked firmetry sk discover --sample artifacts/draw --input artifacts/collection --out artifacts/discovery
```

- `firm_years.parquet` includes every sampled firm and requested year. Check retrieval alongside the primary outcome. Only complete searches can establish no filing. Usable years retain assets, strict sales, missing sales components, days from period end to filing, prior-year status and consecutive pairs. Empty component lists mean complete disclosure. Null lists mean no selected report.
- `reports.parquet` records candidate dispositions. Within the observed snapshot, discovery and coverage select the latest eligible filing by submission date within a single form. Tied latest submissions and competing forms remain unresolved. Retrieval order never breaks ties. The submission date does not establish historical public availability.
- `cells.parquet` keeps raw evidence from verified layouts. Filter on `selected` for eligible versions. Group prior columns by the filing year and period role. They add no independent firm-years. The previous status compares the same line and column across consecutive usable filings of the same form.
- `line_profiles.parquet` groups selected cells by form, statement, row, column, filing year, industry and employee band. `excluded_profiles.parquet` summarizes verified cells outside that cohort separately. Quantiles use nearest ranks on observed amounts.
- `manifest.json` records hashes, mapping versions, denominators, histories and the strict cohort with positive assets and nonnegative complete sales. Check retrieval outcomes even when the queue is complete.

The 2026-12-24 discovery run over the finished draw-v1 cache wrote `artifacts/discovery-v1`: 21,000 firm-years (3,000 firms × 2019–2025) with 13,220 usable (63.0%), 5,962 no-filing, 1,377 invalid-period and 441 further excluded by ambiguity, reconciliation, unresolved versions, scope or invalid identifiers; the strict cohort is 2,956 firm-years across 890 firms. It holds 18,326 candidate reports, 3,950,332 cells including 3,755,486 selected cells and 15,414 line profiles, with 10,547 consecutive usable pairs. Mapping versions are `sk-699-v3` and `sk-687-v1`.

The 2026-12-27 discovery run over the expanded cache wrote `artifacts/discovery-v2`: 63,000 firm-years (9,000 firms × 2019–2025) with 40,143 usable (63.7%), 17,759 no-filing, 3,903 invalid-period and 1,195 further excluded by ambiguity, reconciliation, unresolved versions, scope, missing index entries, invalid identifiers or attachment-only reports; the strict cohort is 8,776 firm-years across 2,646 firms. It holds 55,493 candidate reports and 12,085,968 cells including 11,451,960 selected cells, with 32,127 consecutive usable pairs. The 15,414 line profiles carry exactly the same keys as discovery-v1, so the 6,000 new firms added no new row shapes; only the aggregates differ. 3,822 firms hold the full seven-year history and 1,662 hold none. Mapping versions are unchanged. The usable share and the strict-cohort firm share both match draw-v1 within a percentage point, so the expansion is distributionally stable.

For a diagnostic on existing feed caches, use `--all-cached`. This examines 2019–2025 for unreviewed cached identifiers. A missing cached report cannot establish that the firm never filed. Keep all outputs local.

### D01 and D02 verification and handoff

The 2026-12-05 RPO initial export, part 001 of 023, supplied 100,000 records. The screen above retained 55,528 distinct candidates for review, including 10,661 records with source inconsistencies. The local manifest is `artifacts/rpo-review/manifest.json`. This was a source feasibility check. No candidate was certified or drawn.

```sh
for n in 1 2; do
  uv run --locked firmetry sk coverage --all-cached --input artifacts/sk-live$n --year 2019 --year 2020 --year 2021 --year 2022 --year 2023 --year 2024 --year 2025 --out artifacts/d02-coverage$n
  uv run --locked firmetry sk discover --all-cached --input artifacts/sk-live$n --out artifacts/d02-live$n
done
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --isolated pytest -q
OMP_NUM_THREADS=1 uv run --locked --extra research pytest -q
uv build --wheel --out-dir artifacts/d02-wheel
```

| Local manifest | Firm-years | Usable | Selected cells | Blanks | Explicit zeros | Consecutive pairs | Strict cohort |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `artifacts/d02-live1/manifest.json` | 21 | 7 | 3,976 | 2,395 | 170 | 6 | 0 |
| `artifacts/d02-live2/manifest.json` | 126 | 2 | 332 | 298 | 2 | 0 | 0 |

All selected raw cell counts reconciled to the cached arrays. Strict counts matched coverage in each year. Each usable firm-year lacked current goods sales. One firm supplied all seven usable years in the capped first cache. These diagnostics cannot estimate population coverage. No new RÚZ requests or model runs were made.

Ruff and the wheel build passed. The isolated suite passed 339 tests with three optional skips. The research suite passed 377 tests. These early diagnostics preceded the completed D01 draw and collection above.

## F03 synthetic Czech profiles

```sh
uv run firmetry cz import --input tests/fixtures/cz/cells.csv --sample tests/fixtures/cz/sample.csv --out artifacts/cz
```

The [CSV contract](docs/data.md#czech-import) uses synthetic forms `full`, `small_abbreviated`, and `micro_abbreviated`. For `balance_sheet`, A, E and L represent assets, equity and liabilities. For full `income_statement` rows, G and P sum to sales. T is separate turnover. Use current or prior with current_net or prior_net respectively. Use CZK or EUR with multiplier 1 or 1000. The sample columns are ico, year, industry and size_band. The coverage table keeps sampled firms with no filing. Review source pages, document corrections and freeze real form crosswalks before using any reviewed company data in experiments.

### F03 source review

Before importing authorized Czech records, place each source PDF in `data/cz/sources/<document_sha256>.pdf`. Keep one copy of the complete reviewed cell row per review event in `reviews.csv`. Add `reviewer`, `reviewed_at`, `extraction_method` and `extracted_at`. Use timestamps with UTC offsets and one of `manual`, `typed`, `text_layer`, `table_export`, `ocr` or `rekeyed`.

```sh
uv run --locked python -m firmetry.cz_review --input data/cz/cells.csv --sources data/cz/sources --review data/cz/reviews.csv --out artifacts/cz-review
```

Check `review_report.json` for rejected records by reason and CSV row. This separate command checks PDF hashes, page bounds and matching review history. A reviewer still needs to verify the source values, form definitions and disclosure rules. The importer does not invoke this command automatically. Only synthetic tests have run for F03.

### F02 and F03 verification

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --isolated pytest -q
OMP_NUM_THREADS=1 uv run --locked --extra research pytest -q
uv build --wheel --out-dir artifacts/verified-wheel
```

Ruff and the wheel build passed. The isolated suite passed 231 tests with three optional modules skipped. The research suite passed 269 tests. Both mappings ship in the wheel. The following commands record the two local pilot runs. Use fresh directories for independent samples. Repeating a fetch against a partial cache resumes it.

```sh
uv run --locked firmetry sk fetch --since 2024-01-01 --max-entities 25 --max-requests 150 --out artifacts/sk-live1
uv run --locked firmetry sk fetch --since 2026-12-22 --max-entities 25 --max-requests 150 --out artifacts/sk-live2
.venv/bin/firmetry sk audit --input artifacts/sk-live1 --out artifacts/live-audit
.venv/bin/firmetry normalize --input artifacts/sk-live1 --out artifacts/live-panel
.venv/bin/firmetry sk audit --input artifacts/sk-live2 --out artifacts/live-audit2
.venv/bin/firmetry normalize --input artifacts/sk-live2 --out artifacts/live-panel2
```

Both audits succeeded. Normalization returned 2 for each cache. The first run quarantined 10 unsupported reports and one with insufficient scope evidence. The second quarantined 22 unsupported reports and eight with incompatible periods. Median filing lags among accepted reports were 176 and 326 days respectively. Keep the resulting panels outside benchmark training.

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

Use the [discovery report](docs/discovery.md#d04--decide-which-tasks-to-run) to select tasks before extending these experiments. Czech source review can proceed in parallel. Czech legal disclosure crosswalks, linked-company grouping, cohort selection, GPU profiling and matched real-data training remain open. Only reviewed aggregate reports are published. Registry records, company-level outputs and checkpoints stay local.

## D03, D04 and F04 real Slovak pilot

The [discovery report](reports/sk-pilot-v1/report.md) and [baseline scorecard](reports/sk-pilot-v1/scorecard.md) are in Git alongside the [frozen protocol](reports/sk-pilot-v1/protocol.json), [label counts](reports/sk-pilot-v1/comparison.csv), [task coverage](reports/sk-pilot-v1/task_coverage.csv) and [performance by subgroup](reports/sk-pilot-v1/slices.csv). The public comparison omits monetary columns that could expose individual values. The subgroup table excludes single-firm results. Raw data and full run directories remain under ignored paths.

Use the completed 2019–2025 D02 snapshot and fresh output directories. Both commands run offline. Inspect the discovery report, frozen protocol and [eligibility decisions](docs/sk-pilot.md) before scoring. The scorer uses only the strict reference label. The sector predictor falls back to global quantiles because historical industry and employee data are unavailable.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --isolated pytest -q
export OMP_NUM_THREADS=1
uv run --locked --extra research pytest -q
uv run --locked --extra research python -m firmetry.sk_experiment --input artifacts/discovery-v1 --out artifacts/sk-pilot-v1
uv run --locked --extra research python -m firmetry.sk_baseline --input artifacts/sk-pilot-v1 --out artifacts/sk-strict-R-v1
```

On 2026-12-24 Ruff passed, the isolated suite passed 367 tests with five optional skips and the research suite passed 407 tests. The local manifests are `artifacts/sk-pilot-v1/manifest.json` and `artifacts/sk-strict-R-v1/manifest.json`. The freeze records module hashes alongside the starting Git revision. Repeat runs reproduced the candidate files, frozen examples, predictions and slices. The PDF cross-check was a separate bounded audit outside these offline commands. Keep source checks and review records local.

Next complete D03 manual review against the applicable filing instructions before considering any extension. Keep the strict pilot frozen. Forecasting needs historical snapshots and Czech transfer still needs F03.

## F04 experiment 2 · Financial statement reconstruction

Use the original D02 snapshot and fresh output paths. The final command exports only aggregate reports. Use a fresh path under `artifacts/` to compare with the committed [report tables](reports/reconstruction-v1). Review the [protocol and results](docs/reconstruction.md) before extending the pilot.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --isolated pytest -q
uv run --locked --extra research pytest -q
uv run --locked --extra research python -m firmetry.reconstruction --input artifacts/discovery-v1 --out artifacts/reconstruction-v1
uv run --locked --extra research python -m firmetry.reconstruction_score --input artifacts/reconstruction-v1 --out artifacts/reconstruction-score-v1
uv run --locked --extra research python tools/report_reconstruction.py --input artifacts/reconstruction-v1 --scores artifacts/reconstruction-score-v1 --out artifacts/reconstruction-audit-summary
diff -qr reports/reconstruction-v1 artifacts/reconstruction-audit-summary
```

On 2026-12-24 Ruff passed. The isolated suite passed 374 tests with nine optional skips. All 423 research tests passed. The local manifests are `artifacts/reconstruction-v1/manifest.json` and `artifacts/reconstruction-score-v1/manifest.json`. The latter records code hashes for the initial run. A second scoring run with `--out artifacts/reconstruction-score-repeat` after copying NumPy inputs into PyTorch tensors removed a read-only array warning. `diff -qr --exclude=manifest.json artifacts/reconstruction-score-v1 artifacts/reconstruction-score-repeat` found identical predictions and scores. The aggregate export matched the committed reports. No live fetches, new firms or Czech data entered the experiment.

Next freeze a replication protocol for the expanded collection with equal history lengths and a sensitivity analysis for tiny denominators. Keep the original split and results available for comparison.
