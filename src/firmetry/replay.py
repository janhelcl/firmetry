"""Offline replay of a RÚZ-shaped filing bundle into facts, checks and manifest."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from importlib.resources import files
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .validation import Invalid, validate

_FACT_SCHEMA = pa.schema(
    [
        ("firm_id", pa.string()),
        ("period_start", pa.string()),
        ("period_end", pa.string()),
        ("period_role", pa.string()),
        ("filing_id", pa.int64()),
        ("report_id", pa.int64()),
        ("template_id", pa.int64()),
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

_CHECK_SCHEMA = pa.schema(
    [
        ("report_id", pa.int64()),
        ("source_hash", pa.string()),
        ("period_end", pa.string()),
        ("rule", pa.string()),
        ("input_fact_ids", pa.list_(pa.string())),
        ("residual", pa.decimal128(38, 2)),
        ("tolerance", pa.decimal128(38, 2)),
        ("result", pa.string()),
    ]
)

SUPPORTED_TEMPLATES = (687, 699)


def _load_mapping(template_id: int = 699) -> dict[str, Any]:
    if template_id not in SUPPORTED_TEMPLATES:
        raise ValueError("unsupported template")
    return json.loads(
        files("firmetry").joinpath(f"sk-{template_id}.json").read_text("utf-8")
    )


def _report_mapping(report: Any) -> dict:
    tid = report.get("idSablony") if isinstance(report, dict) else None
    return _load_mapping(687) if tid == 687 else _load_mapping()


def mapping_versions() -> dict:
    return {str(tid): _load_mapping(tid)["version"] for tid in SUPPORTED_TEMPLATES}


def bundle_hash(hashes: dict[str, str]) -> str:
    """Identify a source version from the raw SHA-256 of each bundle member."""
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def _load_bundle(input_dir: Path) -> tuple[dict, dict, dict, dict, str, dict]:
    parts = {}
    hashes = {}
    for name in ("entity", "filing", "report", "template"):
        data = (input_dir / f"{name}.json").read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        parts[name] = json.loads(data)
    return (
        parts["entity"],
        parts["filing"],
        parts["report"],
        parts["template"],
        bundle_hash(hashes),
        hashes,
    )


def _fact_id(
    src_hash: str,
    locator: str,
    period: str,
    concept: str,
    mv: str,
    origin: str,
    parents: list[str] | None = None,
) -> str:
    payload = json.dumps(
        [src_hash, locator, period, concept, mv, origin, parents], separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def parse(
    bundle: dict, source_hash: str, retrieved_at: str
) -> tuple[list[dict], list[dict], list[dict]]:
    """Parse a RÚZ bundle into (facts, checks, quarantine) record dicts."""
    entity = bundle["entity"]
    filing = bundle["filing"]
    report = bundle["report"]
    mapping = _report_mapping(report)
    mv = mapping["version"]

    facts: list[dict] = []

    quarantine: list[dict] = []

    try:
        report = validate(bundle, mapping)["report"]
    except Invalid as exc:
        return (
            [],
            [],
            [
                {
                    "object_id": str(
                        report.get("id", "") if isinstance(report, dict) else ""
                    ),
                    "object_hash": source_hash,
                    "reason": exc.reason,
                    "field": exc.field,
                    "detail": exc.detail,
                }
            ],
        )
    firm_id = f"SK:{entity['ico']}"
    filing_id, report_id, template_id = filing["id"], report["id"], report["idSablony"]
    currency, multiplier = report["mena"], report["multiplier"]
    filed_on = filing["datumPodania"]
    period_start = filing["obdobieOd"] + "-01"
    period_end = filing["obdobieDo"] + "-31"
    prior_end = f"{int(period_end[:4]) - 1:04d}-12-31"
    for tbl_def, table in zip(
        mapping["tables"], report["obsah"]["tabulky"], strict=True
    ):
        stmt = tbl_def["statement"]
        cols = tbl_def["columns"]
        for row_num, concept in tbl_def["concept_by_row"].items():
            for col_role in ("current", "prior"):
                raw = table["data"][
                    (int(row_num) - tbl_def["first_row"]) * len(cols)
                    + cols.index(col_role)
                ]
                period = period_end if col_role == "current" else prior_end
                period_role = "current" if col_role == "current" else "prior"
                locator = f"{stmt}:row{row_num}:col{cols.index(col_role)}"

                dec = Decimal(raw) if raw else None
                if dec is not None:
                    amount = dec * multiplier
                    status = "observed"
                    raw_out = raw
                else:
                    amount = None
                    status = "blank"
                    raw_out = ""

                fid = _fact_id(source_hash, locator, period, concept, mv, "reported")
                facts.append(
                    {
                        "firm_id": firm_id,
                        "period_start": period_start
                        if col_role == "current"
                        else prior_end[:4] + "-01-01",
                        "period_end": period,
                        "period_role": period_role,
                        "filing_id": filing_id,
                        "report_id": report_id,
                        "template_id": template_id,
                        "source_hash": source_hash,
                        "source_locator": locator,
                        "filed_on": filed_on,
                        "available_at": retrieved_at,
                        "retrieved_at": retrieved_at,
                        "statement": stmt,
                        "concept": concept,
                        "raw_value": raw_out,
                        "currency": currency,
                        "multiplier": multiplier,
                        "amount": amount,
                        "status": status,
                        "origin": "reported",
                        "parent_fact_ids": [],
                        "fact_id": fid,
                        "mapping_version": mv,
                    }
                )

    # Derived: sales = sum_complete(goods_sales, product_sales, service_sales)
    for period_role, period in (("current", period_end), ("prior", prior_end)):
        inputs_found = []
        all_present = True
        for concept in mapping["derived"]["sales"]["inputs"]:
            matching = [
                f
                for f in facts
                if f["concept"] == concept
                and f["period_role"] == period_role
                and f["statement"] == "income"
            ]
            if (
                matching
                and matching[0]["status"] == "observed"
                and matching[0]["amount"] is not None
            ):
                inputs_found.append(matching[0])
            else:
                all_present = False

        if all_present:
            total = sum(f["amount"] for f in inputs_found)
            parent_ids = [f["fact_id"] for f in inputs_found]
            locator = "income:sum_complete:sales"
            fid = _fact_id(
                source_hash, locator, period, "sales", mv, "derived", parent_ids
            )
            facts.append(
                {
                    "firm_id": firm_id,
                    "period_start": period_start
                    if period_role == "current"
                    else period[:4] + "-01-01",
                    "period_end": period,
                    "period_role": period_role,
                    "filing_id": filing_id,
                    "report_id": report_id,
                    "template_id": template_id,
                    "source_hash": source_hash,
                    "source_locator": locator,
                    "filed_on": filed_on,
                    "available_at": retrieved_at,
                    "retrieved_at": retrieved_at,
                    "statement": "income",
                    "concept": "sales",
                    "raw_value": "",
                    "currency": currency,
                    "multiplier": multiplier,
                    "amount": total,
                    "status": "observed",
                    "origin": "derived",
                    "parent_fact_ids": parent_ids,
                    "fact_id": fid,
                    "mapping_version": mv,
                }
            )

    return facts, reconcile(facts), quarantine


_RULES = {
    "assets": (
        "assets",
        ("noncurrent_assets_sk", "current_assets_sk", "asset_accruals_sk"),
    ),
    "funding": (
        "equity_and_liabilities_total",
        ("equity", "liabilities_sk", "liability_accruals_sk"),
    ),
    "balance": ("assets", ("equity_and_liabilities_total",)),
    "result": ("net_result_bs", ("net_result_pl",)),
}


def _lookup(facts: list[dict], role: str, concept: str) -> dict | None:
    for f in facts:
        if f.get("period_role") == role and f.get("concept") == concept:
            return f
    return None


def reconcile(facts: list[dict]) -> list[dict]:
    out: list[dict] = []
    rules = _RULES
    if facts and facts[0].get("template_id") == 687:
        rules = _RULES | {
            "assets": ("assets", ("noncurrent_assets_sk", "current_assets_sk")),
            "funding": ("equity_and_liabilities_total", ("equity", "liabilities_sk")),
        }
    for role in ("current", "prior"):
        for rule, (left_c, rights_c) in rules.items():
            left = _lookup(facts, role, left_c)
            rights = [_lookup(facts, role, c) for c in rights_c]
            operands = ([left] if left else []) + [r for r in rights if r]
            if not operands:
                continue
            first = operands[0]
            missing = any(f["amount"] is None for f in operands)
            residual = None
            with localcontext() as ctx:
                ctx.prec = 38
                if not missing:
                    residual = Decimal(left["amount"]) - sum(
                        (Decimal(r["amount"]) for r in rights), Decimal(0)
                    )
            tolerance = Decimal("0.5") * (1 + len(rights_c))
            result = (
                "unavailable"
                if missing
                else "pass"
                if residual == 0
                else "rounded"
                if abs(residual) <= tolerance
                else "fail"
            )
            out.append(
                {
                    "report_id": first["report_id"],
                    "source_hash": first["source_hash"],
                    "period_end": first["period_end"],
                    "rule": rule.title(),
                    "input_fact_ids": [f["fact_id"] for f in operands],
                    "residual": residual,
                    "tolerance": tolerance,
                    "result": result,
                }
            )
    return out


def _write_parquet(path, records, schema):
    pq.write_table(pa.Table.from_pylist(records, schema=schema), path)


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _logical_hash(records: list[dict], keys: list[str]) -> str:
    """Hash sorted logical records excluding timestamp fields."""
    skip = {"retrieved_at", "available_at"}
    items = []
    for r in records:
        items.append({k: str(r.get(k, "")) for k in keys if k not in skip})
    items.sort(key=lambda x: tuple(x.values()))
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def replay(input_dir: Path, out: Path, clock: Any = None) -> int:
    """Run offline replay. Returns exit code: 0=clean, 2=validation, 1=runtime."""
    if clock is None:

        def clock():
            return datetime.now(UTC)

    retrieved_at = clock().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        entity, filing, report, template, source_hash, hashes = _load_bundle(input_dir)
    except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
        print(f"Error loading bundle: {e}", file=sys.stderr)
        return 1

    bundle = {
        "entity": entity,
        "filing": filing,
        "report": report,
        "template": template,
    }

    try:
        with localcontext() as ctx:
            ctx.prec = 50
            facts, checks, quarantine = parse(bundle, source_hash, retrieved_at)
    except (KeyError, ValueError, TypeError) as e:
        print(f"Parse error: {e}", file=sys.stderr)
        return 1

    out.mkdir(parents=True, exist_ok=True)

    # Write facts
    fact_keys = [f.name for f in _FACT_SCHEMA]
    _write_parquet(out / "facts.parquet", facts, _FACT_SCHEMA)

    # Write checks
    check_keys = [f.name for f in _CHECK_SCHEMA]
    _write_parquet(out / "checks.parquet", checks, _CHECK_SCHEMA)

    # Write quarantine
    with open(out / "quarantine.jsonl", "w") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in quarantine)

    # Manifest
    facts_hash = _logical_hash(facts, fact_keys)
    checks_hash = _logical_hash(checks, check_keys)
    quarantine_hash = _logical_hash(
        quarantine, ["object_id", "reason", "field", "detail"]
    )

    counts = {
        "input": 1,
        "emitted": len(facts),
        "skipped": 0,
        "failed": len(quarantine) + sum(1 for c in checks if c["result"] == "fail"),
    }

    manifest = {
        "schema_version": "1",
        "mapping_version": _report_mapping(report)["version"],
        "source_hash": source_hash,
        "code_revision": revision(),
        "source_hashes": hashes,
        "config": {"availability": "first_witnessed"},
        "counts_by_reason": Counter(q["reason"] for q in quarantine),
        "check_results": Counter(c["result"] for c in checks),
        "counts": counts,
        "logical_hashes": {
            "facts": facts_hash,
            "checks": checks_hash,
            "quarantine": quarantine_hash,
        },
        "run_at": retrieved_at,
        "complete": counts["failed"] == 0,
    }

    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(
        f"Input: {counts['input']}  Emitted: {counts['emitted']}  "
        f"Skipped: {counts['skipped']}  Failed: {counts['failed']}"
    )

    if counts["failed"] > 0:
        return 2
    if quarantine:
        return 2
    return 0
