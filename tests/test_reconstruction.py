import json
from decimal import Decimal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_sk_discover import _collected, _discover

from firmetry.reconstruction import MASKS, VIEWS, build, freeze, inputs, load_panel

FIRM = "SK:00000001"


def statement(year):
    return {
        name: {"amount": Decimal(value), "cell_id": f"{year}-{name}"}
        for name, value in {
            "assets": 100,
            "current_assets_sk": 40,
            "noncurrent_assets_sk": 60,
            "inventories": 0,
            "short_term_receivables": 20,
            "equity": -5,
            "liabilities_sk": 105,
            "net_result_pl": -10,
            "net_result_bs": -10,
            "sales": 999,
        }.items()
    }


@pytest.mark.parametrize("target", MASKS)
def test_masks_hide_all_periods_and_aliases(target):
    panel = {(FIRM, y): statement(y) for y in range(2017, 2025)}
    allowed = {"assets", *MASKS[target]}

    def encoded():
        return json.dumps([inputs(panel, FIRM, 2023, target, v) for v in VIEWS])

    before = encoded()
    for (_, year), cells in panel.items():
        for concept, c in cells.items():
            if concept not in allowed or not 2019 <= year <= 2023:
                c["amount"] = Decimal(55555)
    assert encoded() == before
    panel[FIRM, 2023]["assets"]["amount"] *= 2
    assert encoded() != before


def test_history_gaps_explicit_zero_and_missing():
    panel = {(FIRM, 2023): statement(2023)}

    def history():
        return inputs(panel, FIRM, 2023, "equity", "history")[0]

    zero = history()
    panel[FIRM, 2023]["inventories"]["amount"] = None
    assert zero != history()
    panel[FIRM, 2021] = statement(2021)
    old = history()
    panel[FIRM, 2022] = panel.pop((FIRM, 2021))
    assert old != history()


def test_signed_targets_no_conflicts_or_imputation():
    a = {"firm_id": FIRM, "year": 2023, "industry": "trade", "template_id": 687}
    cells = statement(2023)

    def examples():
        return build([a], {(FIRM, 2023): cells}, {FIRM: "validation"})

    rows, excluded = examples()
    assert not excluded
    assert {r["target"]: r["ratio"] for r in rows} == {
        "equity": -0.05,
        "net_result_pl": -0.1,
        "inventories": 0,
        "short_term_receivables": 0.2,
    }
    cells["net_result_bs"]["amount"] = Decimal(-9)
    cells["inventories"]["amount"] = None
    rows, excluded = examples()
    assert {r["reason"] for r in excluded} == {"missing_target", "conflicting_result"}
    assert len(rows) == 2


def test_freeze_filters_versions_and_repeats(tmp_path):
    sample, cache = _collected(tmp_path)
    base = tmp_path / "d02"
    _discover(cache, sample, base)
    annuals = pq.read_table(base / "firm_years.parquet").to_pylist()
    before = load_panel(base, annuals)
    table = pq.read_table(base / "cells.parquet")
    asset = next(
        c
        for c in table.to_pylist()
        if c["selected"] and c["concept"] == "assets" and c["column_role"] == "current"
    )
    extra = pa.Table.from_pylist(
        [
            dict(asset, column_role="prior", period_role="prior", amount=Decimal(9)),
            dict(asset, selected=False, source_hash="future"),
        ],
        schema=table.schema,
    )
    pq.write_table(pa.concat_tables([table, extra]), base / "cells.parquet")
    assert before == load_panel(base, annuals)
    manifests = []
    for name in ("a", "b"):
        out = tmp_path / name
        freeze(base, out)
        manifests.append(json.loads((out / "manifest.json").read_text()))
        with pytest.raises(FileExistsError):
            freeze(base, out)
    assert not manifests[0]["viable"]
    assert manifests[0] == manifests[1]


def test_firm_losses_and_bootstrap():
    np = pytest.importorskip("numpy")
    from firmetry.reconstruction_score import evaluate, interval

    rows = [
        {"firm_id": FIRM, "ratio": -1, "scale": 100},
        {"firm_id": "SK:00000002", "ratio": 1, "scale": 50},
    ]
    metrics, loss = evaluate(rows, np.array([[-2, -1, 0], [0, 0, 0]]))
    assert loss == pytest.approx([0.2 / 3, 0.5])
    assert metrics["mae_eur"] == 25
    assert metrics["coverage"] == 0.5
    assert interval(loss - loss) == (0.0, 0.0)
    with pytest.raises(ValueError):
        evaluate(rows * 2, np.zeros((4, 3)))


def test_scoring_uses_paired_examples_and_validation_selection(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    from firmetry import reconstruction_score as scorer

    groups = {}
    for split, value in (("train", 0), ("validation", 1), ("test", 2)):
        groups["equity", split] = [
            {
                "example_id": f"{split}-{i}",
                "firm_id": f"synthetic-{split}-{i}",
                "scale": "100",
                "ratio": value,
                "split": split,
                "features": {v: [i] for v in VIEWS},
            }
            for i in range(3)
        ]

    def fake_predict(method, x, y, features, seed):
        assert len(y) == 3 and np.all(y == 0)
        return np.full((len(features), 3), 1 if method == "ridge" else 2)

    monkeypatch.setattr(scorer, "predict", fake_predict)
    results, _, comparisons = scorer.score_target("equity", groups, tmp_path)
    assert all(comparisons[v] == "ridge" for v in VIEWS)
    assert all(r["firms"] == 3 and r["missing"] == 0 for r in results)
    assert comparisons["history_vs_snapshot"] == 0
    files = list(tmp_path.glob("*.csv"))
    assert len(files) == 36
    for p in files:
        assert [r.split(",")[0] for r in p.read_text().splitlines()[1:]] == [
            f"{s}-{i}" for s in ("validation", "test") for i in range(3)
        ]


def test_report_omits_individual_results(tmp_path):
    pytest.importorskip("numpy")
    from tools.report_reconstruction import slices

    from firmetry.reconstruction import PROTOCOL

    rows = [
        {
            "example_id": f"id-{i}",
            "firm_id": f"synthetic-{i}",
            "form": 687,
            "industry": "trade",
            "history": i + 1,
            "ratio": i,
            "scale": 100,
        }
        for i in range(2)
    ]
    for view in ("snapshot", "history"):
        for seed in PROTOCOL["seeds"]:
            (tmp_path / f"equity-{view}-global-{seed}.csv").write_text(
                "example_id,split,q10,q50,q90\nid-0,test,0,0,0\nid-1,test,0,0,0\n"
            )
    output = slices(rows, tmp_path, "equity", "global")
    assert all(r["firms"] == 2 for r in output)
    assert all("firm_id" not in r and "example_id" not in r for r in output)
    assert output[0]["largest_loss_share_pct"] == 100
