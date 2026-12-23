# Data contract v1

The unit of evidence is a cell in a specific version of a filing. The unit of learning is a company history visible at a given cutoff. Keep both.

## Slovak acquisition

Use the [RÚZ Open API documentation](https://www.registeruz.sk/cruz-public/home/api) and [template catalog](https://www.registeruz.sk/cruz-public/api/sablony). Base URL `https://www.registeruz.sk/cruz-public/api/`. These are GET requests. Record the API version when supplied. The project limit of one request per second is a configurable starting value. Recheck template shape at ingestion.

| Relative path | Follow or interpret |
| --- | --- |
| `uctovne-jednotky?zmenene-od=YYYY-MM-DD&max-zaznamov=100` | Read `id[]`. While `existujeDalsieId` is true, add `pokracovat-za-id` equal to the last ID. Guard against empty or repeated cursors. |
| `uctovna-jednotka?id=…` | Preserve eight-character `ico` and follow `idUctovnychZavierok`. |
| `uctovna-zavierka?id=…` | Match `idUJ`, period, type and scope. Follow `idUctovnychVykazov`. |
| `uctovny-vykaz?id=…` | Validate `idUctovnejZavierky`, `idSablony`, units and visibility. Read `obsah.tabulky[].data`. |
| `sablona?id=…` | Resolve header roles, row order and table dimensions. Pin template content hash per mapping version. |

Initial filter for F02 is regular (`Riadna`), unconsolidated, 12-month calendar-year accounts from nonfinancial business entities. Require public structured reports (`Verejné`). Record attachment-only, inaccessible, omitted, unrelated and unsupported reports separately. No PDF fallback in this adapter. Absent lists may be omitted by the API. Require positive evidence of scope before modeling.

Start serially. Respect provider instructions and Retry-After. Bound retries on timeout, 429 and 5xx to three with exponential backoff and jitter. Count every attempt toward the request cap. Save exact response bytes by SHA-256, retrieval time, HTTP status, parameters and object ID. Persist the pending queue and cursor atomically. A capped run is incomplete and resumable. Never mark a partial company as complete.

For ongoing sync, track the unit, filing and report change feeds independently (`uctovne-jednotky`, `uctovne-zavierky`, `uctovne-vykazy`). Parent updates alone miss child changes. The inclusive watermark advances to the run start only after a complete traversal. Deduplicate overlaps, retain version history and honor `stav=ZMAZANÉ` tombstones in current views. Keep real records local.

## Discovery data

The [discovery pilot](discovery.md) adds a full-cell inventory alongside the mapped facts. Preserve unmapped cells with their local row identity and raw source evidence. A blank stays blank in that inventory even if an accounting identity uniquely determines the aggregate sales amount. Keep exact candidates, sensitivity calculations and review verdicts in separate artifacts keyed to source versions. The following replay and normalization rules define the strict reference cohort.

## Replay and mapping

[Template 699](../specs/sk-699.json) covers one Slovak business form. It does not establish microenterprise coverage. The [case](../specs/replay-case.json) supplies sparse rows, synthetic metadata and expected outputs.

1. Copy entity and filing, attach `obsah.tabulky` to report and generate template `id`, `nazov` and `tabulky`. Each table has `nazov.sk`. Give the template table ordered `riadky[].cisloRiadku`, `pocetDatovychStlpcov` and a synthetic header matching the mapping. Put only its flat `data` array and name on the report table. Convert numbers to decimal strings and blanks to empty strings. The fixture's EUR multiplier is one.
2. Check IDs, table names, order, row sequence, column roles and lengths. Use the template's **data** columns. Assets have gross, correction, current net and prior net. Funding starts at row 79. Index by zero-based row position times data width plus column position. The current equity cell is funding index 2. A new layout requires a reviewed mapping.
3. For each mapped concept emit current and prior facts, including blank cells. Preserve original arrays in raw evidence. Use current net and prior net for assets. Keep the prior column's original filing vintage. For the calendar-year fixture use the previous full year. Quarantine ambiguous comparative periods in real data.
4. For 699, calculate strict sales only when all three sales components are observed. Preserve reported net turnover separately. Never silently fill a blank with zero. Additional source-specific zero handling requires documented evidence and a versioned rule.

## Logical outputs

| Artifact | Required fields |
| --- | --- |
| facts.parquet | firm_id, period_start, period_end, period_role, filing_id, report_id, template_id, source_hash, source_locator, filed_on, available_at, retrieved_at, statement, concept, raw_value, currency, multiplier, amount, status, origin, parent_fact_ids, fact_id, mapping_version |
| checks.parquet | report_id, source_hash, period_end, rule, input_fact_ids, residual, tolerance, result |
| quarantine.jsonl | object ID and hash, reason code, field or locator, detail |
| manifest.json | schema and mapping versions, source hashes, code revision, config, counts by reason, sorted logical output hashes, time of run and completeness |

- Use `CC:ICO` as firm_id, preserving leading zeros. Dates are ISO calendar dates, timestamps UTC. Supply run retrieval time through an injected clock in replay. Store original strings and exact decimals in base currency units. Reject unknown multipliers, excessive precision or overflow. Map currencies and units explicitly. Never infer them from magnitude.
- A fact ID hashes a canonical serialization of source version, evidence locator, period, concept, mapping version and origin. For derivations include formula and ordered parent IDs. Use table, row and data column for SK locators and document, page and cell for CZ. Link derivations to all inputs. Keep each version immutable.
- Use status `observed` for numeric values including zero, `blank` for empty cells, `undisclosed` for known omissions, `aggregated` for details only available in a broader total, `inapplicable` for structural absence and `unknown` when unclear. Only observed status has a numeric amount. Origin distinguishes reported and derived values. Estimates live in separate prediction artifacts. Experimental masks never change source status.
- Keep period end, filing date, public availability of the exact version and retrieval time separate. `datumPodania` alone does not establish publication. Use first witnessed availability as a conservative fallback. Flag retrospective datasets with uncertain vintages. Never present them as historical real-time backtests.
- At cutoff choose the latest eligible version per firm, period, scope and form, then prefer current over comparative within equal vintages. Record disagreements. Quarantine unresolved conflicts. A later comparative cannot overwrite an earlier observation in a past snapshot.

## Reconciliation

For template 699 run four checks per period. Compute left minus right in base units.

| Rule | Left | Right |
| --- | --- | --- |
| Assets | assets | noncurrent_assets_sk + current_assets_sk + asset_accruals_sk |
| Funding | equity_and_liabilities_total | equity + liabilities_sk + liability_accruals_sk |
| Balance | assets | equity_and_liabilities_total |
| Result | net_result_bs | net_result_pl |

Use `pass` for exact agreement, `rounded` for nonzero residual within half a reporting unit per operand summed across both sides, `fail` beyond it and `unavailable` for incomplete inputs. Keep failed evidence outside model-ready data. Track unavailable checks separately.

The replay case yields 38 mapped facts and two derived sales facts. All eight checks pass. Increasing current equity by 10 fails funding with residual −10. A reversed period, a truncated array or an unsupported template produce `invalid_period`, `shape_mismatch` or `unsupported_template` respectively, with no facts emitted for that invalid report. Distinguish intentional cohort skips in bulk runs from invalid replay requests.

## Czech import

Start with reviewed, authorized exports of Czech filings. Use [ČSÚ RES](https://csu.gov.cz/registr-ekonomickych-subjektu-otevrena-data-dokumentace) for sampling and IČO joins. Locate original documents in [Sbírka listin](https://or.justice.cz/ias/ui/rejstrik). Verify source terms before bulk acquisition. A registry record alone supplies no statement labels.

Accept UTF-8 CSV in long format, one row per reviewed cell. Required header

```csv
ico,period_start,period_end,period_role,filing_id,available_at,retrieved_at,document_sha256,page,form_version,scope,statement,row_code,column_role,raw_value,currency,multiplier,status
```

Allow empty available_at with the vintage rules above. Use an explicit form-version crosswalk for full and abbreviated balance sheets and income statements. Validate standalone scope, period, page, units and document hash. Record extraction and review history separately. Preserve local concepts where boundaries differ. Validate the candidate Czech sales sum of merchandise plus products and services against each form. Never map net turnover or total income as a substitute.

Maintain separate profiles for full, small abbreviated and micro abbreviated disclosure. Check the rules for each reporting year against the [Accounting Act, §21a](https://e-sbirka.gov.cz/sb/1991/563) and [Decree 500/2002, §3a and annexes](https://e-sbirka.gov.cz/sb/2002/500). Store actual observed coverage independently of eligibility to omit a statement. Crosswalks need representative reviewed examples, signed value conventions and reconciliation checks before inclusion in transfer experiments.

## Reviewed Slovak forms

The public layout pins cover the complete API template, including header spans and row labels. [699](../specs/sk-699.json) is the individual Úč POD form under MF/18009/2014-74. [687](../specs/sk-687.json) is the individual microenterprise Úč MUJ form under MF/18008/2014. Both forms specify whole euros for the balance sheet and income statement. The parser accepts omitted unit and consolidation fields only on the pinned public forms with matching company and regular cover evidence. Explicit conflicts are rejected. The filing and cover must agree on the calendar year and the cover must specify the full preceding calendar year. Short or ambiguous comparative periods remain quarantined. Form evidence alone does not establish nonfinancial industry or cohort eligibility.

MUJ uses two net columns throughout. Assets row 1 equals rows 2 + 14. Funding starts at row 24 and equals rows 25 + 34. Compare assets with funding and compare funding row 33 with income row 38. Income rows 2 and 3 report goods and combined product/service sales. Strict MUJ sales require both observed components. Keep blank components missing even when reconciliation passes. The [candidate comparison](discovery.md#d03--compare-label-definitions) specifies how to investigate aggregate recovery on both forms.

For source checks, obtain the public statement attachment described by the [RÚZ API](https://www.registeruz.sk/cruz-public/home/api), verify its SHA-256 against the attachment metadata and compare the cover, units and mapped cells to the structured report. Keep this review separate from ingestion. Never use PDF text to fill missing cells.
