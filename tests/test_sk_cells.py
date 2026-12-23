from test_ruz_687 import micro  # noqa: F401
from test_sk_collect import _fixture

from firmetry.sk_cells import cells
from firmetry.sk_reports import ReportResult


def test_micro_layout(micro):  # noqa: F811
    rows = cells(ReportResult(micro, digest="a" * 64))
    assert len(rows) == 166
    assert {c["column_role"] for c in rows} == {"current", "prior"}
    goods = [c for c in rows if c["concept"] == "goods_sales"]
    assert [r["amount"] for r in goods] == [0, 3]
    assert goods[0]["status"] == "observed"
    assert any(r["status"] == "blank" and r["concept"] is None for r in rows)


def test_pod_layout_and_drift():
    bundle = {
        name: _fixture(name) for name in ("entity", "filing", "report", "template")
    }
    result = ReportResult(bundle, digest="b" * 64)
    rows = cells(result)
    assert len(rows) == len({c["cell_id"] for c in rows}) == 568
    assert [r["column_role"] for r in rows[:4]] == [
        "gross",
        "correction",
        "current",
        "prior",
    ]
    assert [r["period_role"] for r in rows[:4]] == ["current"] * 3 + ["prior"]
    assert rows[312]["row"] == 79
    assert rows[446]["statement"] == "income"
    bundle["template"]["tabulky"][0]["riadky"][0]["cisloRiadku"] = 2
    assert not cells(result)
