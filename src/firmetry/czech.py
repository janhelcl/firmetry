"""F03 – Czech filing importer (stdlib csv + pyarrow only)."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import uuid
from collections import defaultdict
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .replay import revision

MAPPING_VERSION = "cz-v1"
SCHEMA_VERSION = "1.0"
TOLERANCE = Decimal("0.5")

REQUIRED_COLS = frozenset(
    {
        "ico",
        "period_start",
        "period_end",
        "period_role",
        "filing_id",
        "available_at",
        "retrieved_at",
        "document_sha256",
        "page",
        "form_version",
        "scope",
        "statement",
        "row_code",
        "column_role",
        "raw_value",
        "currency",
        "multiplier",
        "status",
    }
)
VALID_FORMS = frozenset({"full", "small_abbreviated", "micro_abbreviated"})
VALID_STATEMENTS = frozenset({"balance_sheet", "income_statement"})
VALID_ROLES = frozenset({"current", "prior"})
VALID_COL_ROLES = frozenset({"current_net", "prior_net"})
VALID_STATUS = frozenset(
    {"observed", "blank", "undisclosed", "aggregated", "inapplicable", "unknown"}
)
VALID_SCOPES = frozenset({"standalone"})
BS_ROWS = frozenset({"A", "E", "L"})
IS_ROWS = frozenset({"G", "P", "T"})
SALES_COMPONENTS = frozenset({"G", "P"})
TURNOVER_FORMS = frozenset({"full"})

FACT_SCHEMA = pa.schema(
    [
        ("firm_id", pa.string()),
        ("period_start", pa.string()),
        ("period_end", pa.string()),
        ("period_role", pa.string()),
        ("filing_id", pa.string()),
        ("report_id", pa.string()),
        ("template_id", pa.string()),
        ("source_hash", pa.string()),
        ("source_locator", pa.string()),
        ("filed_on", pa.string()),
        ("available_at", pa.string()),
        ("retrieved_at", pa.string()),
        ("statement", pa.string()),
        ("concept", pa.string()),
        ("raw_value", pa.string()),
        ("currency", pa.string()),
        ("multiplier", pa.int64()),
        ("amount", pa.decimal128(38, 2)),
        ("status", pa.string()),
        ("origin", pa.string()),
        ("parent_fact_ids", pa.list_(pa.string())),
        ("fact_id", pa.string()),
        ("mapping_version", pa.string()),
    ]
)
CHECK_SCHEMA = pa.schema(
    [
        ("report_id", pa.string()),
        ("source_hash", pa.string()),
        ("period_end", pa.string()),
        ("rule", pa.string()),
        ("input_fact_ids", pa.string()),
        ("residual", pa.string()),
        ("tolerance", pa.string()),
        ("result", pa.string()),
    ]
)
RATIO_SCHEMA = pa.schema(
    [
        ("firm_id", pa.string()),
        ("period_end", pa.string()),
        ("filing_id", pa.string()),
        ("equity", pa.string()),
        ("assets", pa.string()),
        ("ratio", pa.string()),
    ]
)
COVERAGE_SCHEMA = pa.schema(
    [
        ("ico", pa.string()),
        ("year", pa.string()),
        ("industry", pa.string()),
        ("size_band", pa.string()),
        ("disclosure", pa.string()),
        ("has_filing", pa.bool_()),
    ]
)
MANIFEST_SCHEMA = pa.schema(
    [
        ("key", pa.string()),
        ("value", pa.string()),
    ]
)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fact_id(
    firm: str,
    doc_hash: str,
    locator: str,
    concept: str,
    period: str,
    origin: str,
    parent_ids: list[str] | None = None,
) -> str:
    parts = [MAPPING_VERSION, firm, doc_hash, locator, concept, period, origin]
    if parent_ids:
        parts.append(",".join(parent_ids))
    canonical = "|".join(parts)
    return hashlib.sha256(canonical.encode()).hexdigest()[:32]


def _locator(page: str, row: str, col: str) -> str:
    return f"p{page}:r{row}:c{col}"


def _validate_row(row: dict[str, str], line_num: int) -> list[str]:
    errors: list[str] = []
    for col in REQUIRED_COLS:
        if row.get(col) is None:
            errors.append(f"line {line_num}: missing column {col}")
    if errors:
        return errors
    if row["form_version"] not in VALID_FORMS:
        errors.append(f"line {line_num}: invalid form_version {row['form_version']!r}")
    if row["statement"] not in VALID_STATEMENTS:
        errors.append(f"line {line_num}: invalid statement {row['statement']!r}")
    if row["period_role"] not in VALID_ROLES:
        errors.append(f"line {line_num}: invalid period_role {row['period_role']!r}")
    if row["column_role"] not in VALID_COL_ROLES:
        errors.append(f"line {line_num}: invalid column_role {row['column_role']!r}")
    if row["status"] not in VALID_STATUS:
        errors.append(f"line {line_num}: invalid status {row['status']!r}")
    if row["scope"] not in VALID_SCOPES:
        errors.append(f"line {line_num}: invalid scope {row['scope']!r}")
    if row["row_code"] not in BS_ROWS | IS_ROWS:
        errors.append(f"line {line_num}: invalid row_code {row['row_code']!r}")
    if row["row_code"] == "T" and row["form_version"] not in TURNOVER_FORMS:
        errors.append(f"line {line_num}: row_code T only valid for full form")
    if row["statement"] == "balance_sheet" and row["row_code"] not in BS_ROWS:
        errors.append(f"line {line_num}: BS row {row['row_code']} not in {BS_ROWS}")
    if row["statement"] == "income_statement" and row["row_code"] not in IS_ROWS:
        errors.append(f"line {line_num}: IS row {row['row_code']} not in {IS_ROWS}")
    if (
        not re.fullmatch("[0-9]{8}", row["ico"])
        or not re.fullmatch("[0-9a-fA-F]{64}", row["document_sha256"])
        or not row["filing_id"]
        or not re.fullmatch("[1-9][0-9]*", row["page"])
    ):
        errors.append(f"line {line_num}: invalid document identifiers")
    if row["currency"] not in {"EUR", "CZK"} or row["multiplier"] not in {"1", "1000"}:
        errors.append(f"line {line_num}: invalid units")
    if row["column_role"] != row["period_role"] + "_net" or (
        row["row_code"] in IS_ROWS and row["form_version"] != "full"
    ):
        errors.append(f"line {line_num}: invalid disclosure")
    if row["status"] == "observed":
        if not re.fullmatch(r"[+-]?[0-9]{1,30}(?:\.[0-9]{1,2})?", row["raw_value"]):
            errors.append(f"line {line_num}: invalid amount")
    elif row["raw_value"]:
        errors.append(f"line {line_num}: unexpected amount")
    try:
        start, end = (
            date.fromisoformat(row[k]) for k in ("period_start", "period_end")
        )
        if start != date(end.year, 1, 1) or end != date(end.year, 12, 31):
            raise ValueError
        for key in ["retrieved_at", "available_at"]:
            if key == "available_at" and not row[key]:
                continue
            stamp = datetime.fromisoformat(row[key])
            if not stamp.tzinfo:
                raise ValueError
            row[key] = stamp.astimezone(UTC).isoformat()
    except ValueError:
        errors.append(f"line {line_num}: invalid dates")
    return errors


def _parse_amount(raw: str, multiplier: str) -> Decimal | None:
    if not raw or raw.strip() == "":
        return None
    try:
        return Decimal(raw.strip()) * Decimal(multiplier.strip())
    except InvalidOperation:
        return None


def _group_key(row: dict[str, str]) -> tuple:
    return (
        row["ico"],
        row["filing_id"],
        row["period_start"],
        row["period_end"],
        row["period_role"],
        row["document_sha256"],
    )


def _build_facts(rows: list[dict[str, str]], quarantine: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[_group_key(r)].append(r)

    facts: list[dict] = []
    for gk, group_rows in groups.items():
        currencies = {r["currency"] for r in group_rows}
        multipliers = {r["multiplier"] for r in group_rows}
        vintages = {
            (r["retrieved_at"], r["available_at"], r["form_version"])
            for r in group_rows
        }
        if (
            len({r["row_code"] for r in group_rows}) != len(group_rows)
            or len(currencies) > 1
            or len(multipliers) > 1
            or len(vintages) > 1
        ):
            quarantine.append(
                {
                    "object_id": str(uuid.uuid4()),
                    "hash": gk[5][:16],
                    "reason_code": "mixed_vintage",
                    "field": "group",
                    "detail": f"currencies={currencies} multipliers={multipliers} vintages={vintages}",
                }
            )
            continue

        for r in group_rows:
            amount = (
                _parse_amount(r["raw_value"], r["multiplier"])
                if r["status"] == "observed"
                else None
            )
            if r["status"] == "observed" and amount is None:
                quarantine.append(
                    {
                        "object_id": str(uuid.uuid4()),
                        "hash": r["document_sha256"][:16],
                        "reason_code": "parse_error",
                        "field": "raw_value",
                        "detail": f"Cannot parse {r['raw_value']!r}",
                    }
                )
                continue

            avail = (
                r["available_at"].strip()
                if r["available_at"].strip()
                else r["retrieved_at"].strip()
            )
            loc = (
                r["document_sha256"]
                + ":"
                + _locator(r["page"], r["row_code"], r["column_role"])
            )
            concept = f"{r['row_code']}_{r['column_role']}"
            fid = _fact_id(
                r["ico"],
                r["document_sha256"],
                loc,
                concept,
                r["period_end"],
                "reported",
            )

            facts.append(
                {
                    "firm_id": f"CZ:{r['ico']}",
                    "period_start": r["period_start"],
                    "period_end": r["period_end"],
                    "period_role": r["period_role"],
                    "filing_id": r["filing_id"],
                    "template_id": r["form_version"],
                    "source_hash": r["document_sha256"],
                    "source_locator": loc,
                    "report_id": r["filing_id"],
                    "filed_on": None,
                    "available_at": avail,
                    "retrieved_at": r["retrieved_at"],
                    "statement": r["statement"],
                    "concept": concept,
                    "raw_value": r["raw_value"],
                    "currency": r["currency"],
                    "multiplier": r["multiplier"],
                    "amount": str(amount) if amount is not None else "",
                    "status": r["status"],
                    "origin": "reported",
                    "parent_fact_ids": "",
                    "fact_id": fid,
                    "mapping_version": MAPPING_VERSION,
                }
            )
    return facts


def _derive_sales(facts: list[dict], quarantine: list[dict]) -> list[dict]:
    """Derive sales = G + P when both components are observed for same firm/period/role."""
    derived: list[dict] = []
    seen_keys: set[tuple] = set()

    by_key: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for f in facts:
        if f["statement"] == "income_statement" and f["concept"].startswith(
            ("G_", "P_")
        ):
            key = (
                f["firm_id"],
                f["period_end"],
                f["period_role"],
                f["filing_id"],
                f["source_hash"],
            )
            row_code = f["concept"].split("_")[0]
            by_key[key][row_code] = f

    for key, components in by_key.items():
        if "G" not in components or "P" not in components:
            continue
        g, p = components["G"], components["P"]
        if g["status"] != "observed" or p["status"] != "observed":
            continue
        if g["amount"] == "" or p["amount"] == "":
            continue
        if key in seen_keys:
            continue
        seen_keys.add(key)

        total = Decimal(g["amount"]) + Decimal(p["amount"])
        parent_ids = [g["fact_id"], p["fact_id"]]
        fid = _fact_id(
            g["firm_id"],
            g["source_hash"],
            "derived:sum_complete:sales",
            "sales",
            g["period_end"],
            "derived",
            parent_ids,
        )

        derived.append(
            {
                **g,
                "concept": "sales",
                "raw_value": str(total),
                "amount": str(total),
                "status": "observed",
                "origin": "derived",
                "parent_fact_ids": ",".join(parent_ids),
                "fact_id": fid,
                "source_locator": "derived:sum_complete:sales",
            }
        )
    return derived


def _reconcile(facts: list[dict], quarantine: list[dict]) -> list[dict]:
    """Check A == E + L for each firm/period/role."""
    checks: list[dict] = []
    by_key: dict[tuple, dict[str, dict]] = defaultdict(dict)

    for f in facts:
        if f["statement"] == "balance_sheet":
            key = (
                f["firm_id"],
                f["period_end"],
                f["period_role"],
                f["filing_id"],
                f["source_hash"],
            )
            row = f["concept"].split("_")[0]
            by_key[key][row] = f

    for key, rows in by_key.items():
        firm_id, period_end, _period_role, filing_id, _ = key
        a = rows.get("A")
        e = rows.get("E")
        l = rows.get("L")
        input_ids = sorted([r["fact_id"] for r in [a, e, l] if r])
        source_hash = a["source_hash"] if a else (e["source_hash"] if e else "")

        if not all([a, e, l]):
            checks.append(
                {
                    "report_id": filing_id,
                    "source_hash": source_hash,
                    "period_end": period_end,
                    "rule": "balance",
                    "input_fact_ids": ",".join(input_ids),
                    "residual": "",
                    "tolerance": str(
                        TOLERANCE * 3 * int(next(iter(rows.values()))["multiplier"])
                    ),
                    "result": "unavailable",
                }
            )
            continue

        if any(r["status"] != "observed" or r["amount"] == "" for r in [a, e, l]):
            checks.append(
                {
                    "report_id": filing_id,
                    "source_hash": source_hash,
                    "period_end": period_end,
                    "rule": "balance",
                    "input_fact_ids": ",".join(input_ids),
                    "residual": "",
                    "tolerance": str(
                        TOLERANCE * 3 * int(next(iter(rows.values()))["multiplier"])
                    ),
                    "result": "unavailable",
                }
            )
            continue

        residual = Decimal(a["amount"]) - (Decimal(e["amount"]) + Decimal(l["amount"]))
        if residual == 0:
            result = "pass"
        elif abs(residual) <= TOLERANCE * 3 * int(a["multiplier"]):
            result = "rounded"
        else:
            result = "fail"
            quarantine.append(
                {
                    "object_id": str(uuid.uuid4()),
                    "hash": source_hash[:16],
                    "reason_code": "reconciliation_fail",
                    "field": "balance",
                    "detail": f"residual={residual} for {firm_id} {period_end}",
                }
            )

        checks.append(
            {
                "report_id": filing_id,
                "source_hash": source_hash,
                "period_end": period_end,
                "rule": "balance",
                "input_fact_ids": ",".join(input_ids),
                "residual": str(residual),
                "tolerance": str(
                    TOLERANCE * 3 * int(next(iter(rows.values()))["multiplier"])
                ),
                "result": result,
            }
        )
    return checks


def _compute_ratios(facts: list[dict]) -> list[dict]:
    ratios: list[dict] = []
    by_key: dict[tuple, dict[str, dict]] = defaultdict(dict)

    for f in facts:
        if f["statement"] == "balance_sheet" and f["concept"] in (
            "A_current_net",
            "E_current_net",
        ):
            key = (f["firm_id"], f["period_end"], f["filing_id"], f["source_hash"])
            row = f["concept"].split("_")[0]
            by_key[key][row] = f

    for (firm_id, period_end, filing_id, _), rows in by_key.items():
        a, e = rows.get("A"), rows.get("E")
        if not a or not e:
            continue
        if a["status"] != "observed" or e["status"] != "observed":
            continue
        if a["amount"] == "" or Decimal(a["amount"]) == 0:
            continue
        ratio = (Decimal(e["amount"]) / Decimal(a["amount"])).quantize(
            Decimal("0.0001"), rounding=ROUND_HALF_UP
        )
        ratios.append(
            {
                "firm_id": firm_id,
                "period_end": period_end,
                "filing_id": filing_id,
                "equity": e["amount"],
                "assets": a["amount"],
                "ratio": str(ratio),
            }
        )
    return ratios


def _build_coverage(rows: list[dict], sample_path: Path | None) -> list[dict]:
    coverage: list[dict] = []
    if sample_path and sample_path.exists():
        with open(sample_path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for srow in reader:
                ico = srow.get("ico", "")
                year = srow.get("year", "")
                has_filing = any(
                    r["ico"] == ico and r["period_end"].startswith(year) for r in rows
                )
                coverage.append(
                    {
                        "ico": ico,
                        "year": year,
                        "industry": srow.get("industry", ""),
                        "size_band": srow.get("size_band", ""),
                        "has_filing": has_filing,
                    }
                )
    else:
        seen: set[tuple[str, str]] = set()
        for r in rows:
            ico = r["ico"]
            year = r["period_end"][:4] if r["period_end"] else ""
            key = (ico, year)
            if key not in seen:
                seen.add(key)
                coverage.append(
                    {
                        "ico": ico,
                        "year": year,
                        "industry": "",
                        "size_band": "",
                        "has_filing": True,
                    }
                )
    for item in coverage:
        item["disclosure"] = ",".join(
            sorted(
                {
                    r["form_version"]
                    for r in rows
                    if r["ico"] == item["ico"] and r["period_end"][:4] == item["year"]
                }
            )
        )
    return coverage


def _write_parquet(path: Path, schema: pa.Schema, records: list[dict]) -> None:
    if not records:
        table = pa.table({f.name: pa.array([], type=f.type) for f in schema})
    else:
        arrays = {}
        for field in schema:
            arrays[field.name] = pa.array(
                [r.get(field.name, "") for r in records], type=field.type
            )
        table = pa.table(arrays, schema=schema)
    pq.write_table(table, path)


def _logical_hash(records: list[dict]) -> str:
    canonical = json.dumps(
        sorted(records, key=lambda r: json.dumps(r, sort_keys=True, default=str)),
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def import_cz(input_path: Path, out: Path, sample: Path | None = None) -> int:
    with localcontext(prec=50):
        return _import(input_path, out, sample)


def _import(input_path, out, sample):
    """Import Czech filings from CSV. Returns 0 success, 2 validation failure, 1 runtime error."""
    out.mkdir(parents=True, exist_ok=True)
    quarantine: list[dict] = []

    try:
        with open(input_path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                quarantine.append(
                    {
                        "object_id": str(uuid.uuid4()),
                        "hash": "",
                        "reason_code": "empty_input",
                        "field": "file",
                        "detail": "No header row found",
                    }
                )
                _write_jsonl(out / "quarantine.jsonl", quarantine)
                return 2
            missing = REQUIRED_COLS - frozenset(reader.fieldnames)
            if missing:
                quarantine.append(
                    {
                        "object_id": str(uuid.uuid4()),
                        "hash": "",
                        "reason_code": "missing_columns",
                        "field": ",".join(sorted(missing)),
                        "detail": f"Required columns missing: {sorted(missing)}",
                    }
                )
                _write_jsonl(out / "quarantine.jsonl", quarantine)
                return 2
            rows = list(reader)
    except (OSError, csv.Error) as exc:
        quarantine.append(
            {
                "object_id": str(uuid.uuid4()),
                "hash": "",
                "reason_code": "read_error",
                "field": "file",
                "detail": str(exc),
            }
        )
        _write_jsonl(out / "quarantine.jsonl", quarantine)
        return 1

    validation_errors: list[str] = []
    for i, row in enumerate(rows, start=2):
        errs = _validate_row(row, i)
        validation_errors.extend(errs)

    if validation_errors:
        for err in validation_errors:
            quarantine.append(
                {
                    "object_id": str(uuid.uuid4()),
                    "hash": "",
                    "reason_code": "validation_error",
                    "field": "row",
                    "detail": err,
                }
            )
        _write_jsonl(out / "quarantine.jsonl", quarantine)
        return 2

    facts = _build_facts(rows, quarantine)
    derived = _derive_sales(facts, quarantine)
    all_facts = facts + derived
    checks = _reconcile(all_facts, quarantine)
    ratios = _compute_ratios(all_facts)
    coverage = _build_coverage(rows, sample)

    concepts = {
        "A": "assets",
        "E": "equity",
        "L": "liabilities_cz",
        "G": "goods_sales",
        "P": "product_service_sales",
        "T": "net_turnover_cz",
    }
    for f in all_facts:
        if f["origin"] == "reported":
            f["concept"] = concepts[f["concept"].split("_")[0]]
        else:
            f["raw_value"] = ""
        f["amount"] = Decimal(f["amount"]) if f["amount"] else None
        f["multiplier"] = int(f["multiplier"])
        f["parent_fact_ids"] = (
            f["parent_fact_ids"].split(",") if f["parent_fact_ids"] else []
        )
    _write_parquet(out / "facts.parquet", FACT_SCHEMA, all_facts)
    _write_parquet(out / "checks.parquet", CHECK_SCHEMA, checks)
    _write_parquet(out / "ratios.parquet", RATIO_SCHEMA, ratios)
    _write_parquet(out / "coverage.parquet", COVERAGE_SCHEMA, coverage)
    _write_jsonl(out / "quarantine.jsonl", quarantine)

    source_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
    manifest_records = [
        {"key": "schema_version", "value": SCHEMA_VERSION},
        {"key": "mapping_version", "value": MAPPING_VERSION},
        {"key": "source_hash", "value": source_hash},
        {"key": "facts_hash", "value": _logical_hash(all_facts)},
        {"key": "checks_hash", "value": _logical_hash(checks)},
        {"key": "ratios_hash", "value": _logical_hash(ratios)},
        {"key": "coverage_hash", "value": _logical_hash(coverage)},
        {"key": "fact_count", "value": str(len(all_facts))},
        {"key": "derived_count", "value": str(len(derived))},
        {"key": "check_count", "value": str(len(checks))},
        {"key": "quarantine_count", "value": str(len(quarantine))},
        {"key": "run_at", "value": _now()},
        {"key": "complete", "value": "true" if not quarantine else "false"},
    ]
    _write_parquet(out / "manifest.parquet", MANIFEST_SCHEMA, manifest_records)

    manifest = {r["key"]: r["value"] for r in manifest_records}
    manifest.update(complete=not quarantine, code_revision=revision())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"input={len(rows)} emitted={len(all_facts)} derived={len(derived)} "
        f"checks={len(checks)} quarantined={len(quarantine)}"
    )
    return 2 if quarantine else 0


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, default=str) + "\n" for r in records)
