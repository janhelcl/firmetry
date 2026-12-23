"""Aggregate SK coverage by industry, size band and year for F02/F04 benchmarks."""

from collections import Counter
from typing import Any

from .replay import SUPPORTED_TEMPLATES, _load_mapping
from .sk_reports import inspect_reports


def _get_sales_components(template_id: int) -> set[str]:
    """Return the set of sales component concepts for a template."""
    mapping = _load_mapping(template_id)
    return set(mapping["derived"]["sales"]["inputs"])


def summarize(
    objects: dict,
    state: dict,
    selected: dict[str, tuple[str, str]],
    years: list[int],
) -> list[dict]:
    """Aggregate coverage summary by industry, size band and year.

    Args:
        objects: Current objects from registry (entity, filing, report, template indices)
        state: Manifest state with hash_index and log
        selected: Mapping of 8-digit ICO to (industry, size_band) tuples
        years: List of years to report on

    Returns:
        Sorted list of aggregate rows, one per selected stratum × requested year.
        Each row contains year, industry, size_band, sampled (firm count),
        outcomes (Counter), dispositions (Counter), and missing_components (Counter).
    """

    components = {tid: _get_sales_components(tid) for tid in SUPPORTED_TEMPLATES}
    cached = {entity.get("ico") for entity in objects["entity"].values()}
    periods = {str(year): year for year in years}
    aggregates: dict[tuple[str, str, int], dict[str, Any]] = {}
    for industry, size_band in set(selected.values()):
        for year in periods.values():
            aggregates[industry, size_band, year] = {
                "year": year,
                "industry": industry,
                "size_band": size_band,
                "sampled": 0,
                "outcomes": Counter(),
                "dispositions": Counter(),
                "missing_components": Counter(),
            }

    # Keep one outcome per firm-year. Count all valid reports for diagnostics,
    # including those excluded from the label count for ambiguous vintages.
    outcomes: dict[tuple[str, int], str] = {}
    for result in inspect_reports(objects, state):
        ico = result.bundle["entity"].get("ico")
        year = periods.get(str(result.bundle["filing"].get("obdobieDo"))[:4])
        if ico not in selected or year is None:
            continue
        agg = aggregates[*selected[ico], year]
        agg["dispositions"][result.disposition] += 1
        key = (ico, year)
        outcomes.setdefault(key, "no_valid_report")
        if result.disposition != "valid":
            continue
        current = {
            f["concept"]: f["amount"]
            for f in result.facts
            if f["period_role"] == "current"
            and f["status"] == "observed"
            and f["amount"] is not None
        }
        tid = result.bundle["report"]["idSablony"]
        missing = components[tid] - current.keys()
        agg["missing_components"].update(missing)
        if outcomes[key] != "no_valid_report":
            outcomes[key] = "multiple_valid"
        elif current.get("assets", 0) <= 0:
            outcomes[key] = "invalid_assets"
        elif missing or "sales" not in current:
            outcomes[key] = "incomplete_sales"
        elif current["sales"] < 0:
            outcomes[key] = "negative_sales"
        elif current["sales"] == 0:
            outcomes[key] = "zero_sales"
        else:
            outcomes[key] = "positive_sales"

    for ico, stratum in selected.items():
        default = "no_report" if ico in cached else "absent_entity"
        for year in periods.values():
            agg = aggregates[*stratum, year]
            agg["sampled"] += 1
            agg["outcomes"][outcomes.get((ico, year), default)] += 1
    return [aggregates[key] for key in sorted(aggregates)]
