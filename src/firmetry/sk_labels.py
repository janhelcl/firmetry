"""Experimental sales labels from one verified, current income statement."""

from decimal import Decimal, localcontext


def candidates(template_id: int, cells: list[dict]) -> list[dict]:
    with localcontext() as ctx:
        ctx.prec = 38
        return _compare(template_id, cells)


def _compare(template_id: int, cells: list[dict]) -> list[dict]:
    sales, identity = {
        687: ([2, 3], [1, 4, 5, 6, 7]),
        699: ([3, 4, 5], [2, 6, 7, 8, 9]),
    }[template_id]
    by_row = {c["row"]: c for c in cells}
    if len(by_row) != len(cells):
        raise ValueError("Duplicate income rows")

    def observed(rows):
        return all(by_row.get(i, {}).get("status") == "observed" for i in rows)

    def total(rows):
        return sum((by_row[i]["amount"] for i in rows), Decimal(0))

    def make(strategy, amount, reason, rows, formula, residual=None):
        return {
            "strategy": strategy,
            "amount": amount,
            "reason": None if amount is not None else reason,
            "evidence": [by_row[i]["cell_id"] for i in rows if i in by_row],
            "formula": formula,
            "residual": residual,
            "all_blank": all_blank,
        }

    all_blank = all(by_row.get(i, {}).get("status") == "blank" for i in sales)
    safe = all(by_row.get(i, {}).get("status") in ("observed", "blank") for i in sales)
    strict = total(sales) if observed(sales) else None
    sensitivity = total([i for i in sales if observed([i])]) if safe else None
    exact = (
        by_row[identity[0]]["amount"] - total(identity[1:])
        if observed(identity)
        else None
    )

    def residual(value):
        return value - exact if value is not None and exact is not None else None

    formula = "+".join(map(str, sales))
    reference = make("strict", strict, "incomplete", sales, formula, residual(strict))
    if strict is not None:
        reconciled = reference | {"strategy": "reconciled"}
    else:
        reconciled = make(
            "reconciled",
            exact if safe else None,
            "underdetermined",
            identity,
            "-".join(map(str, identity)),
        )
    return [
        reference,
        reconciled,
        make(
            "sensitivity",
            sensitivity,
            "invalid",
            sales,
            "blank=0 " + formula,
            residual(sensitivity),
        ),
        make(
            "turnover",
            by_row[1]["amount"] if template_id == 699 and observed([1]) else None,
            "unavailable",
            [1] if template_id == 699 else [],
            "POD 01",
        ),
    ]
