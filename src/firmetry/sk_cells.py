"""Preserve original data columns for discovery after checking layout and units."""

import json
from decimal import Decimal
from hashlib import sha256

from . import replay
from .sk_reports import ReportResult
from .validation import _DECIMAL_RE, Invalid, template_hash, validate


def cells(result: ReportResult) -> list[dict]:
    if not result.digest or result.skip:
        return []
    bundle = result.bundle
    report = bundle["report"]
    tid = report["idSablony"]
    mapping = replay._load_mapping(tid)
    live = isinstance(bundle["template"].get("nazov"), str)
    content = report.get("obsah")
    tables = content.get("tabulky") if isinstance(content, dict) else None
    if not isinstance(tables, list) or not all(
        isinstance(t, dict) and isinstance(t.get("data"), list) for t in tables
    ):
        return []
    # Validate all structural metadata with numeric content removed. Only the
    # original cells are emitted, even for reports rejected by the strict parser.
    blanked = [t | {"data": [""] * len(t["data"])} for t in tables]
    structural = report | {"obsah": content | {"tabulky": blanked}}
    try:
        validate(bundle | {"report": structural}, mapping)
    except Invalid:
        return []
    template = bundle["template"]
    fingerprint = template_hash(template)
    filing = bundle["filing"]
    year = int(filing["obdobieDo"][:4])
    output = []
    for spec, layout, source in zip(
        mapping["tables"], template["tabulky"], tables, strict=True
    ):
        columns = spec["columns"]
        for index, value in enumerate(source["data"]):
            i, j = divmod(index, len(columns))
            row = layout["riadky"][i]
            number = row["cisloRiadku"]
            column = columns[j]
            role = "prior" if column == "prior" else "current"
            end = year - (role == "prior")
            amount = None
            if value == "":
                status = "blank"
            elif (
                isinstance(value, str)
                and _DECIMAL_RE.fullmatch(value)
                and not (live and "." in value)
            ):
                status = "observed"
                amount = Decimal(value)
            else:
                status = "parse_failure"
            locator = f"{spec['statement']}:{number}:{column}"
            output.append(
                {
                    "cell_id": sha256(
                        f"{result.digest}|{locator}".encode()
                    ).hexdigest(),
                    "firm_id": "SK:" + bundle["entity"]["ico"],
                    "filing_id": filing["id"],
                    "report_id": report["id"],
                    "template_id": tid,
                    "year": year,
                    "statement": spec["statement"],
                    "row": number,
                    "label": row.get("text", {}).get("sk"),
                    "column_role": column,
                    "period_role": role,
                    "period_end": f"{end:04d}-12-31",
                    "concept": spec["concept_by_row"].get(str(number))
                    if column in {"current", "prior"}
                    else None,
                    "source_hash": result.digest,
                    "template_hash": fingerprint,
                    "mapping_version": mapping["version"],
                    "raw_value": value
                    if isinstance(value, str)
                    else json.dumps(value, sort_keys=True),
                    "currency": "EUR",
                    "multiplier": 1,
                    "amount": amount,
                    "status": status,
                    "disposition": result.disposition,
                }
            )
    return output
