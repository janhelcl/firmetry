from decimal import Decimal

import pytest

from firmetry import sk_coverage
from firmetry.sk_reports import ReportResult


@pytest.mark.parametrize(
    ("assets", "sales", "copies", "expected"),
    [
        (100, 0, 1, "zero_sales"),
        (100, -1, 1, "negative_sales"),
        (0, 10, 1, "invalid_assets"),
        (100, 10, 2, "multiple_valid"),
        (100, 10, 1, "positive_sales"),
    ],
)
def test_label_outcomes(monkeypatch, assets, sales, copies, expected):
    entity = {"ico": "00000001"}
    amounts = {
        "assets": assets,
        "sales": sales,
        "goods_sales": sales,
        "product_service_sales": 0,
    }
    report = ReportResult(
        bundle={
            "entity": entity,
            "filing": {"obdobieDo": "2023-12"},
            "report": {"idSablony": 687},
        },
        facts=[
            {
                "concept": k,
                "amount": Decimal(v),
                "status": "observed",
                "period_role": "current",
            }
            for k, v in amounts.items()
        ],
    )
    skipped = ReportResult(bundle=report.bundle, skip="scope")
    monkeypatch.setattr(
        sk_coverage, "inspect_reports", lambda *_: [skipped] + [report] * copies
    )
    (row,) = sk_coverage.summarize(
        {"entity": {11: entity}}, {}, {"00000001": ("trade", "micro")}, [2023]
    )
    assert row["dispositions"] == {"scope": 1, "valid": copies}
    assert row["outcomes"] == {expected: 1}
    assert row["missing_components"] == {}
