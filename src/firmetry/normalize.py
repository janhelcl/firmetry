"""Normalize cached RÚZ registry objects into a model-ready panel."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from firmetry.replay import (
    _CHECK_SCHEMA,
    _FACT_SCHEMA,
    SUPPORTED_TEMPLATES,
    _write_parquet,
    mapping_versions,
    revision,
)

from .registry import current_objects
from .sk_reports import inspect_reports


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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

    state = json.loads((input_dir / "manifest.json").read_text())
    objects = current_objects(input_dir, manifest=state)
    entities = objects["entity"]
    reports = objects["report"]

    coverage = _Coverage()
    all_facts: list[dict[str, Any]] = []
    all_checks: list[dict[str, Any]] = []
    quarantine_records: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    now = datetime.now(UTC).isoformat()
    lags = []
    skipped = Counter()
    for result in inspect_reports(objects, state):
        report = result.bundle["report"]
        filing = result.bundle["filing"]
        entity = result.bundle["entity"]
        firm_id = f"SK:{entity.get('ico') or filing.get('idUJ')}"
        coverage.record_report(
            str(report.get("idSablony", "unknown")), filing.get("obdobieDo"), firm_id
        )
        if result.skip:
            skipped[result.skip] += 1
            continue
        coverage.record_result(eligible_reports=1)
        if result.digest:
            source_hashes[f"report:{report['id']}"] = result.digest
        if result.quarantine:
            coverage.record_result(quarantined_reports=1)
            quarantine_records.extend(result.quarantine)
            if result.disposition == "unsupported_template":
                coverage.record_result(unsupported_templates=1)
        if result.facts:
            coverage.record_firm_history(firm_id)
            lags.append(
                (
                    date.fromisoformat(filing["datumPodania"])
                    - date.fromisoformat(filing["obdobieDo"] + "-31")
                ).days
            )
            all_facts.extend(result.facts)
        all_checks.extend(result.checks)
        tally = Counter(c["result"] for c in result.checks)
        coverage.record_result(
            facts_emitted=len(result.facts),
            checks_emitted=len(result.checks),
            checks_passed=tally["pass"],
            checks_failed=tally["fail"],
            checks_unavailable=tally["unavailable"],
            checks_rounded=tally["rounded"],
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
        "schema_version": "2",
        "mapping_versions": mapping_versions(),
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
            t not in SUPPORTED_TEMPLATES
            for t in (r.get("idSablony") for r in reports.values())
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
