"""Aggregate coverage of a local RÚZ snapshot without exporting firm identifiers."""

import json
from collections import Counter
from pathlib import Path

from .registry import MANIFEST_NAME, current_objects
from .replay import _load_mapping, mapping_versions
from .sk_reports import inspect_reports
from .validation import template_hash


def _missing_children(objects: dict) -> dict[str, int]:
    missing = {}
    for parent, key, child in (
        ("entity", "idUctovnychZavierok", "filing"),
        ("filing", "idUctovnychVykazov", "report"),
        ("report", "idSablony", "template"),
    ):
        expected = set()
        for obj in objects[parent].values():
            refs = obj.get(key)
            if refs is not None:
                expected.update(refs if isinstance(refs, list) else [refs])
        missing[child] = len(expected.difference(objects[child]))
    return missing


def audit(input_dir: Path, out: Path) -> int:
    state = json.loads((input_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    objects = current_objects(input_dir, manifest=state)
    mapping = _load_mapping()
    micro = _load_mapping(687)
    dispositions = Counter()
    frequencies = Counter()
    units = Counter()
    years = {
        entity.get("ico") or eid: set() for eid, entity in objects["entity"].items()
    }
    paired = 0
    missing_sales = Counter()
    checks = Counter()
    for result in inspect_reports(objects, state):
        report = result.bundle["report"]
        tid = report.get("idSablony")
        frequencies[str(tid) if tid is not None else "unknown"] += 1
        if tid == mapping["template_id"]:
            unit_source = result.facts[0] if result.facts else report
            units[
                (
                    str(unit_source.get("currency", report.get("mena", "unknown"))),
                    str(unit_source.get("multiplier", "unknown")),
                )
            ] += 1
        dispositions[result.disposition] += 1
        checks.update(c["result"] for c in result.checks)
        missing_sales.update(
            f["concept"]
            for f in result.facts
            if f["period_role"] == "current"
            and f["status"] != "observed"
            and f["concept"]
            in (micro if tid == 687 else mapping)["derived"]["sales"]["inputs"]
        )
        observed = {
            f["concept"]
            for f in result.facts
            if f["period_role"] == "current" and f["status"] == "observed"
        }
        if {"assets", "sales"} <= observed:
            paired += 1
            years[result.bundle["entity"]["ico"]].add(
                result.bundle["filing"]["obdobieDo"][:4]
            )

    summary = {
        "schema_version": "2",
        "mapping_versions": mapping_versions(),
        "complete": state["complete"],
        "counts": {kind: len(index) for kind, index in objects.items()},
        "missing_children": _missing_children(objects),
        "dispositions": dispositions,
        "template_frequency": frequencies,
        "template_sha256": {
            str(tid): template_hash(obj) for tid, obj in objects["template"].items()
        },
        "expected_template_sha256": mapping["template_sha256"],
        "expected_ruz_template_sha256": mapping["ruz_template_sha256"],
        "expected_687_sha256": micro["ruz_template_sha256"],
        "checks": checks,
        "missing_current_sales_components": missing_sales,
        "units_699": [
            {"currency": c, "multiplier": m, "reports": n}
            for (c, m), n in sorted(units.items())
        ],
        "paired_reports": paired,
        "paired_years_per_firm": Counter(map(len, years.values())),
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "audit.json"
    path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"complete={state['complete']} reports={len(objects['report'])} paired={paired} out={path}"
    )
    return 0
