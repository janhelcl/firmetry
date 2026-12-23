"""One interpretation of a cached report for auditing and normalization."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import localcontext

from .replay import SUPPORTED_TEMPLATES, bundle_hash, parse


@dataclass
class ReportResult:
    bundle: dict
    skip: str | None = None
    digest: str | None = None
    facts: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    quarantine: list[dict] = field(default_factory=list)

    @property
    def disposition(self) -> str:
        if self.quarantine:
            return self.quarantine[0]["reason"]
        return self.skip or "valid"


def _skip(entity: dict, filing: dict, report: dict) -> str | None:
    if not filing or not entity:
        return "unrelated"
    if filing.get("typ") != "Riadna" or filing.get("konsolidovana", False) is not False:
        return "scope"
    if report.get("pristupnostDat") != "Verejné":
        return "inaccessible"
    content = report.get("obsah")
    if not content or (isinstance(content, dict) and not content.get("tabulky")):
        return "attachment_only" if report.get("prilohy") else "omitted"
    # Missing flags require affirmative form evidence in validation.
    if (
        "konsolidovana" not in filing
        and report.get("idSablony") in SUPPORTED_TEMPLATES
        and (not isinstance(content, dict) or "titulnaStrana" not in content)
    ):
        return "scope"
    return None


def inspect_reports(objects: dict, state: dict) -> Iterator[ReportResult]:
    cache = state["hash_index"]
    first_seen = {}
    for log in state["log"]:
        if log["status"] == 200:
            first_seen.setdefault(log["sha256"], log["timestamp"])
    for rid, report in objects["report"].items():
        filing = objects["filing"].get(report.get("idUctovnejZavierky"), {})
        entity = objects["entity"].get(filing.get("idUJ"), {})
        tid = report.get("idSablony")
        template = objects["template"].get(tid, {})
        bundle = {
            "entity": entity,
            "filing": filing,
            "report": report,
            "template": template,
        }
        result = ReportResult(bundle, _skip(entity, filing, report))
        if result.skip:
            yield result
            continue
        if tid not in SUPPORTED_TEMPLATES or not template:
            result.quarantine.append(
                {
                    "object_id": f"report:{rid}",
                    "object_hash": cache["report"][str(rid)]["sha256"],
                    "reason": "unsupported_template"
                    if tid not in SUPPORTED_TEMPLATES
                    else "missing_template",
                    "field": "idSablony",
                    "detail": f"No mapping for {tid}"
                    if tid not in SUPPORTED_TEMPLATES
                    else "Template not found in cache",
                }
            )
            yield result
            continue

        hashes = {k: cache[k][str(obj["id"])]["sha256"] for k, obj in bundle.items()}
        result.digest = bundle_hash(hashes)
        stamp = max(first_seen[h] for h in hashes.values())
        with localcontext() as ctx:
            ctx.prec = 50
            result.facts, result.checks, result.quarantine = parse(
                bundle, result.digest, datetime.fromtimestamp(stamp, UTC).isoformat()
            )
        if any(c["result"] == "fail" for c in result.checks):
            result.quarantine.append(
                {
                    "object_id": rid,
                    "object_hash": result.digest,
                    "field": "checks",
                    "reason": "reconciliation",
                    "detail": "failed check",
                }
            )
            result.facts = []
        yield result


def latest_valid(reports: list[ReportResult]) -> ReportResult | None:
    """Rank eligible filings within the observed snapshot, never by fetch order."""
    valid = [r for r in reports if r.disposition == "valid"]
    if len({r.bundle["report"]["idSablony"] for r in valid}) != 1:
        return None
    latest = max(r.bundle["filing"].get("datumPodania", "") for r in valid)
    candidates = [
        r for r in valid if r.bundle["filing"].get("datumPodania", "") == latest
    ]
    return candidates[0] if len(candidates) == 1 else None
