"""Streaming per-line profiles of verified SK statement cells for D02 discovery.

Callers select one verified cell per eligible report; eligibility, version
and column-role checks happen upstream (docs/discovery.md#d02). Cells are
grouped by line — form, statement, row, column role, period role, label and
mapped concept — crossed with the profiling dimensions year, industry and
size band. Unmapped rows (concept None) are still profiled by their label.

Only per-group counters and observed amounts are retained, never whole
cells, so a pass over millions of cells costs the memory of the distinct
lines times their observed values, which the exact nearest-rank quantiles
require. Blanks and parse failures never enter the value sample; explicit
zeros are observed values and do. Counts always reconcile:
``total = blank + explicit_zero + positive + negative + parse_failure``.
"""

from decimal import Decimal

_FIELDS = (
    "year",
    "template_id",
    "industry",
    "size_band",
    "statement",
    "row",
    "column_role",
    "period_role",
    "label",
    "concept",
    "status",
    "amount",
)
_STATUSES = ("observed", "blank", "parse_failure")
_COUNTS = ("blank", "explicit_zero", "positive", "negative", "parse_failure")
_PERCENTILES = (10, 50, 90)


def _key(cell: dict) -> tuple:
    """Validate one cell against the profiling contract and return its group key."""
    missing = [name for name in _FIELDS if name not in cell]
    if missing:
        raise ValueError(f"cell is missing required fields: {', '.join(missing)}")
    status = cell["status"]
    if status not in _STATUSES:
        raise ValueError(f"status must be one of {_STATUSES}, got {status!r}")
    for name in ("year", "template_id", "row"):
        if type(cell[name]) is not int:
            raise ValueError(f"{name} must be an int")
    concept = cell["concept"]
    if concept is not None and not isinstance(concept, str):
        raise ValueError("concept must be a string or None")
    amount = cell["amount"]
    if status == "observed":
        if not isinstance(amount, Decimal):
            raise ValueError("observed cells require a Decimal amount")
    elif amount is not None:
        raise ValueError(f"{status} cells must not carry an amount")
    return (
        cell["template_id"],
        cell["year"],
        cell["industry"],
        cell["size_band"],
        cell["statement"],
        cell["row"],
        cell["column_role"],
        cell["period_role"],
        cell["label"],
        concept,
    )


def _order(key: tuple) -> tuple:
    """Total order over group keys so rows() is deterministic across feeds."""
    concept = key[9]
    return (*key[:9], concept is None, "" if concept is None else concept)


def _nearest_rank(ordered: list[Decimal], percent: int) -> Decimal:
    """Exact nearest-rank percentile: the ceil(percent/100 * n)-th smallest value."""
    rank = -(-percent * len(ordered) // 100)
    return ordered[rank - 1]


class _Group:
    """Per-line accumulator: status counts plus the observed amounts."""

    __slots__ = ("counts", "values")

    def __init__(self) -> None:
        self.counts = dict.fromkeys(_COUNTS, 0)
        self.values: list[Decimal] = []


class LineProfiles:
    """Streaming profile of verified statement cells (D02).

    Feed one verified cell per selected eligible report with :meth:`add`;
    the caller filters eligibility, versions and column roles. :meth:`rows`
    returns one sorted dict per line and stratum with reconciling counts and
    exact nearest-rank p10, p50 and p90 over observed amounts.
    """

    def __init__(self) -> None:
        self._groups: dict[tuple, _Group] = {}

    def add(self, cell: dict) -> None:
        """Accumulate one verified cell. Raises ValueError on contract violations."""
        key = _key(cell)
        group = self._groups.get(key)
        if group is None:
            group = _Group()
            self._groups[key] = group
        status = cell["status"]
        if status == "observed":
            amount = cell["amount"]
            if amount == 0:
                group.counts["explicit_zero"] += 1
            elif amount > 0:
                group.counts["positive"] += 1
            else:
                group.counts["negative"] += 1
            group.values.append(amount)
        else:
            group.counts[status] += 1

    def rows(self) -> list[dict]:
        """Return one row per line and stratum, sorted deterministically."""
        result = []
        for key in sorted(self._groups, key=_order):
            group = self._groups[key]
            counts = group.counts
            ordered = sorted(group.values)
            (
                template_id,
                year,
                industry,
                size_band,
                statement,
                row_number,
                column_role,
                period_role,
                label,
                concept,
            ) = key
            row = {
                "template_id": template_id,
                "year": year,
                "industry": industry,
                "size_band": size_band,
                "statement": statement,
                "row": row_number,
                "column_role": column_role,
                "period_role": period_role,
                "label": label,
                "concept": concept,
                "total": sum(counts.values()),
                "blank": counts["blank"],
                "explicit_zero": counts["explicit_zero"],
                "positive": counts["positive"],
                "negative": counts["negative"],
                "parse_failure": counts["parse_failure"],
            }
            for percent in _PERCENTILES:
                row[f"p{percent}"] = (
                    _nearest_rank(ordered, percent) if ordered else None
                )
            result.append(row)
        return result
