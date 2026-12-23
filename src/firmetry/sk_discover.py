"""Offline Slovak discovery, one outcome per drawn company and fiscal year."""

import json
import re
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .registry import MANIFEST_NAME, current_objects
from .replay import SUPPORTED_TEMPLATES, _load_mapping, mapping_versions, revision
from .sk_cells import cells
from .sk_coverage import current_values
from .sk_pilot import collection_results
from .sk_profiles import LineProfiles
from .sk_reports import ReportResult, inspect_reports, latest_valid
from .sk_sample import read_frozen_sample


def _missing_tables(report: dict) -> list[str] | None:
    tid = report.get("idSablony")
    if tid not in SUPPORTED_TEMPLATES:
        return None
    content = report.get("obsah")
    tables = content.get("tabulky") if isinstance(content, dict) else None
    names = {
        str(t["nazov"].get("sk"))
        for t in (tables if isinstance(tables, list) else [])
        if isinstance(t, dict) and isinstance(t.get("nazov"), dict)
    }
    return [
        t["statement"]
        for t in _load_mapping(tid)["tables"]
        if t["name_sk"] not in names
    ]


def _outcome(retrieval: dict, year: int, reports: list[ReportResult]) -> str:
    status = retrieval["status"]
    if status not in {"collected", "no_filings", "unreviewed"}:
        return status
    if not reports:
        if status == "unreviewed":
            return "no_cached_report"
        return "no_report" if str(year) in retrieval["years"] else "no_filing"
    reasons = {r.disposition for r in reports}
    if "valid" in reasons:
        return "usable" if latest_valid(reports) else "unresolved_versions"
    for reason in ("reconciliation", "invalid_period", "scope", "unsupported_template"):
        if reason in reasons:
            return reason
    return min(reasons)


def _annual(
    ico: str,
    year: int,
    stratum: tuple[str, str],
    retrieval: dict,
    reports: list[ReportResult],
) -> dict:
    outcome = _outcome(retrieval, year, reports)
    chosen = latest_valid(reports) if outcome == "usable" else None
    values = current_values(chosen) if chosen else {}
    report = chosen.bundle["report"] if chosen else {}
    tid = report.get("idSablony")
    lag = missing = None
    if chosen:
        filed = date.fromisoformat(chosen.bundle["filing"]["datumPodania"])
        lag = (filed - date(year, 12, 31)).days
        components = _load_mapping(tid)["derived"]["sales"]["inputs"]
        missing = ",".join(c for c in components if c not in values)
    return {
        "firm_id": f"SK:{ico}",
        "year": year,
        "industry": stratum[0],
        "size_band": stratum[1],
        "retrieval": retrieval["status"],
        "outcome": outcome,
        "report_id": report.get("id"),
        "template_id": tid,
        "source_hash": chosen.digest if chosen else None,
        "positive_assets": values.get("assets", 0) > 0,
        "assets": values.get("assets"),
        "strict_sales": values.get("sales"),
        "missing_components": missing,
        "filing_lag_days": lag,
    }


def _inventory(
    objects: dict, state: dict, selected: dict, retrieval: dict, years: list[int]
):
    groups = defaultdict(list)
    for result in inspect_reports(objects, state):
        ico = result.bundle["entity"].get("ico")
        period = str(result.bundle["filing"].get("obdobieDo", ""))[:4]
        if (
            ico in selected
            and period.isascii()
            and period.isdigit()
            and int(period) in years
        ):
            groups[ico, int(period)].append(result)
    for ico, stratum in sorted(selected.items()):
        previous = None
        for year in years:
            reports = sorted(groups[ico, year], key=lambda r: r.bundle["report"]["id"])
            annual = _annual(ico, year, stratum, retrieval[ico], reports)
            annual["previous_outcome"] = previous["outcome"] if previous else None
            annual["consecutive_pair"] = bool(
                previous and previous["outcome"] == annual["outcome"] == "usable"
            )
            annual["previous_missing_components"] = (
                previous["missing_components"] if previous else None
            )
            yield annual, reports
            previous = annual


def discover(cache: Path, sample: Path | None, out: Path) -> int:
    snapshot = (cache / MANIFEST_NAME).read_bytes()
    state = json.loads(snapshot)
    objects = current_objects(cache, manifest=state)
    sample_hash = None
    if sample:
        selected, sample_hash = read_frozen_sample(sample)
        retrieval, years = collection_results(
            cache, sample, selected, sample_hash, state, objects
        )
    else:
        selected = {
            ico: ("unreviewed", "unknown")
            for entity in objects["entity"].values()
            if isinstance(ico := entity.get("ico"), str)
            and re.fullmatch("[0-9]{8}", ico)
        }
        retrieval = {ico: {"status": "unreviewed"} for ico in selected}
        years = list(range(2019, 2026))
    if not selected:
        raise ValueError("No firms in population")
    out.mkdir(parents=True, exist_ok=False)
    profiles = LineProfiles()
    excluded = LineProfiles()
    previous = {}
    annuals, reports = [], []
    histories = Counter(dict.fromkeys(selected, 0))
    hashes = {}
    with pq.ParquetWriter(out / "cells.parquet", CELL_SCHEMA) as writer:
        digest = sha256()
        buffer = []
        for annual, candidates in _inventory(
            objects, state, selected, retrieval, years
        ):
            annuals.append(annual)
            current = {}
            histories[annual["firm_id"][3:]] += int(annual["outcome"] == "usable")
            for result in candidates:
                report = result.bundle["report"]
                chosen = (
                    result.digest is not None and result.digest == annual["source_hash"]
                )
                evidence = cells(result)
                if chosen and not evidence:
                    raise ValueError("Selected report has no verified cells")
                reports.append(
                    {
                        "firm_id": annual["firm_id"],
                        "year": annual["year"],
                        "report_id": report["id"],
                        "template_id": report.get("idSablony"),
                        "source_hash": result.digest,
                        "report_sha256": state["hash_index"]["report"][
                            str(report["id"])
                        ]["sha256"],
                        "missing_tables": _missing_tables(report),
                        "filed_on": result.bundle["filing"].get("datumPodania"),
                        "available_at": result.facts[0]["available_at"]
                        if result.facts
                        else None,
                        "disposition": result.disposition,
                        "selected": chosen,
                        "cells": len(evidence),
                        "reasons": [q["reason"] for q in result.quarantine]
                        or [result.disposition],
                    }
                )
                for cell in evidence:
                    cell.update(
                        industry=annual["industry"],
                        size_band=annual["size_band"],
                        selected=chosen,
                    )
                    cell["previous_status"] = None
                    if chosen:
                        key = (
                            cell["template_id"],
                            cell["statement"],
                            cell["row"],
                            cell["column_role"],
                        )
                        if annual["consecutive_pair"]:
                            cell["previous_status"] = previous.get(key)
                        current[key] = cell["status"]
                        profiles.add(cell)
                    else:
                        excluded.add(cell)
                    buffer.append(cell)
                if len(buffer) >= 8192:
                    _write_batch(writer, digest, buffer, CELL_SCHEMA)
                    buffer.clear()
            previous = current
        if buffer:
            _write_batch(writer, digest, buffer, CELL_SCHEMA)
        hashes["cells"] = digest.hexdigest()
    lines = profiles.rows()
    if sum(r["total"] for r in lines) != sum(
        r["cells"] for r in reports if r["selected"]
    ):
        raise ValueError("Profile totals differ from selected cells")
    for name, rows, schema in (
        ("firm_years", annuals, ANNUAL_SCHEMA),
        ("reports", reports, REPORT_SCHEMA),
        ("line_profiles", lines, PROFILE_SCHEMA),
        ("excluded_profiles", excluded.rows(), PROFILE_SCHEMA),
    ):
        digest = sha256()
        with pq.ParquetWriter(out / f"{name}.parquet", schema) as writer:
            _write_batch(writer, digest, rows, schema)
        hashes[name] = digest.hexdigest()
    manifest = {
        "schema_version": "1",
        "mapping_versions": mapping_versions(),
        "code_revision": revision(),
        "created_at": datetime.now(UTC).isoformat(),
        "population": "frozen_sample" if sample else "all_cached_unreviewed",
        "sample_sha256": sample_hash,
        "cache_manifest_sha256": sha256(snapshot).hexdigest(),
        "cache_complete": state["complete"],
        "collection": state.get("config"),
        "retrieval": Counter(r["status"] for r in retrieval.values()),
        "years": years,
        "firms": len(selected),
        "firm_years": len(annuals),
        "logical_hashes": hashes,
        "outcomes": Counter(r["outcome"] for r in annuals),
        "dispositions": Counter(r["disposition"] for r in reports),
        "history_lengths": Counter(histories.values()),
        "consecutive_pairs": sum(r["consecutive_pair"] for r in annuals),
        "cells": sum(r["cells"] for r in reports),
        "line_profiles": len(lines),
        "strict_cohort": sum(
            r["positive_assets"]
            and r["strict_sales"] is not None
            and r["strict_sales"] >= 0
            for r in annuals
        ),
    }
    (out / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(
        f"firms={len(selected)} firm_years={len(annuals)} strict={manifest['strict_cohort']} out={out}"
    )
    return 0


def _write_batch(
    writer: pq.ParquetWriter, digest, rows: list[dict], schema: pa.Schema
) -> None:
    """Hash ordered logical rows independently of parquet chunking."""
    for row in rows:
        digest.update(
            json.dumps(row, sort_keys=True, default=str, separators=(",", ":")).encode()
        )
        digest.update(b"\n")
    writer.write_table(pa.Table.from_pylist(rows, schema=schema))


STR, INT, BOOL, MONEY = pa.string(), pa.int64(), pa.bool_(), pa.decimal128(38, 2)
ANNUAL_SCHEMA = pa.schema(
    {
        "firm_id": STR,
        "year": INT,
        "industry": STR,
        "size_band": STR,
        "retrieval": STR,
        "outcome": STR,
        "report_id": INT,
        "template_id": INT,
        "source_hash": STR,
        "positive_assets": BOOL,
        "assets": MONEY,
        "strict_sales": MONEY,
        "missing_components": STR,
        "filing_lag_days": INT,
        "previous_outcome": STR,
        "consecutive_pair": BOOL,
        "previous_missing_components": STR,
    }
)
REPORT_SCHEMA = pa.schema(
    {
        "firm_id": STR,
        "year": INT,
        "report_id": INT,
        "template_id": INT,
        "source_hash": STR,
        "disposition": STR,
        "selected": BOOL,
        "cells": INT,
        "reasons": pa.list_(STR),
        "report_sha256": STR,
        "missing_tables": pa.list_(STR),
        "filed_on": STR,
        "available_at": STR,
    }
)

LINE_FIELDS = {
    "year": INT,
    "industry": STR,
    "size_band": STR,
    "template_id": INT,
    "statement": STR,
    "row": INT,
    "column_role": STR,
    "period_role": STR,
    "label": STR,
    "concept": STR,
}
CELL_SCHEMA = pa.schema(
    {
        **LINE_FIELDS,
        "cell_id": STR,
        "firm_id": STR,
        "filing_id": INT,
        "report_id": INT,
        "source_hash": STR,
        "template_hash": STR,
        "mapping_version": STR,
        "raw_value": STR,
        "currency": STR,
        "multiplier": INT,
        "amount": MONEY,
        "status": STR,
        "disposition": STR,
        "selected": BOOL,
        "previous_status": STR,
        "period_end": STR,
    }
)
PROFILE_SCHEMA = pa.schema(
    {
        **LINE_FIELDS,
        "total": INT,
        "blank": INT,
        "explicit_zero": INT,
        "positive": INT,
        "negative": INT,
        "parse_failure": INT,
        "p10": MONEY,
        "p50": MONEY,
        "p90": MONEY,
    }
)
