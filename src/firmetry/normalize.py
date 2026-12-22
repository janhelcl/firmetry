"""Normalize cached RÚZ registry objects into a model-ready panel."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, date, datetime
from decimal import localcontext
from pathlib import Path
from typing import Any

from firmetry.replay import (
    _CHECK_SCHEMA,
    _FACT_SCHEMA,
    _write_parquet,
    parse,
    revision,
)

from .registry import current_objects


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _obj_hash(obj: dict[str, Any]) -> str:
    return _sha256(json.dumps(obj, sort_keys=True, default=str).encode())


class _Coverage:
    def __init__(self) -> None:
        self.counters: Counter[str] = Counter()
        self.template_freq: Counter[str] = Counter()
        self.period_dist: Counter[str] = Counter()
        self.firms_seen: set[str] = set()
        self.firms_with_history: Counter[str] = Counter()

    def record_report(
        self, template_id: str, period_end: str | None, firm_id: str
    ) -> None:
        self.counters["total_reports"] += 1
        self.template_freq[template_id] += 1
        if period_end:
            self.period_dist[period_end[:4]] += 1
        self.firms_seen.add(firm_id)

    def record_result(self, **kw: int) -> None:
        for k, v in kw.items():
            self.counters[k] += v

    def record_firm_history(self, firm_id: str) -> None:
        self.firms_with_history[firm_id] += 1

    def summary(self) -> dict[str, Any]:
        return {
            "counts": dict(self.counters),
            "template_frequency": dict(self.template_freq.most_common()),
            "period_distribution": dict(sorted(self.period_dist.items())),
            "unique_firms": len(self.firms_seen),
            "firms_with_multiple_reports": sum(
                1 for v in self.firms_with_history.values() if v > 1
            ),
        }


def normalize(input_dir: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)

    objects = current_objects(input_dir)
    entities = objects.get("entity", {})
    filings = objects.get("filing", {})
    reports = objects.get("report", {})
    templates = objects.get("template", {})

    coverage = _Coverage()
    all_facts: list[dict[str, Any]] = []
    all_checks: list[dict[str, Any]] = []
    quarantine_records: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    state = json.loads((input_dir / "manifest.json").read_text())
    now = datetime.now(UTC).isoformat()
    first_seen = {}
    for log in state["log"]:
        if log["status"] == 200:
            first_seen.setdefault(log["sha256"], log["timestamp"])
    lags = []
    skipped = Counter()
    with localcontext() as ctx:
        ctx.prec = 50

        for rid_str, report in reports.items():
            rid = int(rid_str)
            report_hash = _obj_hash(report)

            # --- locate linked objects ---
            filing = filings.get(report.get("idUctovnejZavierky"), {})
            eid = filing.get("idUJ")
            entity = entities.get(eid, {})
            tid_raw = report.get("idSablony", report.get("template_id"))
            tid = int(tid_raw) if tid_raw is not None else None
            template = templates.get(tid, {}) if tid is not None else {}

            ico = str(entity.get("ico", ""))
            firm_id = f"SK:{ico}" if ico else f"SK:{eid}"
            template_id = str(tid) if tid is not None else "unknown"
            coverage.record_report(template_id, filing.get("obdobieDo"), firm_id)
            if not filing or not entity:
                skipped["unrelated"] += 1
                continue
            if (
                filing.get("typ") != "Riadna"
                or filing.get("konsolidovana") is not False
            ):
                skipped["scope"] += 1
                continue
            if report.get("pristupnostDat") != "Verejné":
                skipped["inaccessible"] += 1
                continue
            if not report.get("obsah"):
                skipped["attachment_only" if report.get("prilohy") else "omitted"] += 1
                continue
            coverage.record_result(eligible_reports=1)

            # --- template support check ---
            if tid != 699 or not template:
                coverage.record_result(
                    unsupported_templates=1,
                    quarantined_reports=1,
                )
                quarantine_records.append(
                    {
                        "object_id": f"report:{rid}",
                        "object_hash": report_hash,
                        "reason": "unsupported_template",
                        "field": f"idSablony={tid}",
                        "detail": "Template not found in cache",
                    }
                )
                continue

            # --- build bundle and parse ---
            bundle = {
                "entity": entity,
                "filing": filing,
                "report": report,
                "template": template,
            }
            digest = _obj_hash(bundle)
            source_hashes[f"report:{rid}"] = digest
            cache = state["hash_index"]
            stamp = max(
                first_seen[cache[k][str(obj["id"])]["sha256"]]
                for k, obj in bundle.items()
            )
            facts, checks, quarantine = parse(
                bundle, digest, datetime.fromtimestamp(stamp, UTC).isoformat()
            )
            if any(c["result"] == "fail" for c in checks):
                quarantine.append(
                    {
                        "object_id": rid,
                        "object_hash": digest,
                        "field": "checks",
                        "reason": "reconciliation",
                        "detail": "failed check",
                    }
                )
            elif facts:
                coverage.record_firm_history(firm_id)
                lags.append(
                    (
                        date.fromisoformat(filing["datumPodania"])
                        - date.fromisoformat(filing["obdobieDo"] + "-31")
                    ).days
                )
                all_facts.extend(facts)
            all_checks.extend(checks)
            quarantine_records.extend(quarantine)

            # --- tally check results ---
            check_tally: dict[str, int] = Counter()
            for chk in checks:
                result = str(chk.get("result", "unknown"))
                check_tally[result] += 1
            coverage.record_result(
                facts_emitted=0 if quarantine else len(facts),
                checks_emitted=len(checks),
                checks_passed=check_tally.get("pass", 0),
                checks_failed=check_tally.get("fail", 0),
                checks_unavailable=check_tally.get("unavailable", 0),
            )

    # --- record firm histories ---
    all_facts = _sort_and_dedup(all_facts)
    all_checks = _sort_checks(all_checks)

    # --- write artifacts ---
    _write_parquet(out / "facts.parquet", all_facts, _FACT_SCHEMA)
    _write_parquet(out / "checks.parquet", all_checks, _CHECK_SCHEMA)

    with open(out / "quarantine.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(
            json.dumps(rec, sort_keys=True, default=str) + "\n"
            for rec in quarantine_records
        )

    # --- manifest ---
    logical_hash = _sha256(
        json.dumps(
            {
                "facts": [
                    {
                        k: v
                        for k, v in f.items()
                        if k not in ("available_at", "retrieved_at")
                    }
                    for f in all_facts
                ],
                "checks": all_checks,
            },
            default=str,
            sort_keys=True,
        ).encode()
    )
    coverage_summary = coverage.summary()
    manifest: dict[str, Any] = {
        "schema_version": "1",
        "mapping_version": "sk-699-v1",
        "code_revision": revision(),
        "source_hashes": source_hashes,
        "config": {},
        "counts": {
            "facts": len(all_facts),
            "checks": len(all_checks),
            "quarantined": len(quarantine_records),
        },
        "coverage": coverage_summary,
        "logical_output_hash": logical_hash,
        "run_timestamp": now,
        "skips": skipped,
        "filing_lag_days": lags,
        "histories": coverage.firms_with_history,
        "unsupported_share": sum(
            t != 699 for t in (r.get("idSablony") for r in reports.values())
        )
        / max(1, len(reports)),
        "complete": state["complete"] and not quarantine_records,
    }
    with open(out / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True, default=str)

    # --- summary to stdout ---
    print(f"Input: {len(reports)} reports, {len(entities)} entities")
    print(f"Emitted: {len(all_facts)} facts, {len(all_checks)} checks")
    print(f"Skipped {sum(skipped.values())} Failed {len(quarantine_records)}")
    return 2 if quarantine_records else 0


def _sort_and_dedup(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort by logical key and remove exact duplicates."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for f in facts:
        fid = str(f.get("fact_id", ""))
        if fid and fid in seen:
            continue
        if fid:
            seen.add(fid)
        unique.append(f)
    unique.sort(
        key=lambda f: (
            str(f.get("firm_id", "")),
            str(f.get("period_end", "")),
            str(f.get("statement", "")),
            str(f.get("concept", "")),
            str(f.get("period_role", "")),
        )
    )
    return unique


def _sort_checks(checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    checks.sort(
        key=lambda c: (
            str(c.get("report_id", "")),
            str(c.get("period_end", "")),
            str(c.get("rule", "")),
        )
    )
    return checks
