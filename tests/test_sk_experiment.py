import json
from decimal import Decimal

import pyarrow.parquet as pq
import pytest
from test_sk_discover import _collected, _discover

from firmetry.sk_baseline import validate
from firmetry.sk_experiment import freeze, reconstruct


def test_freeze_is_repeatable_and_keeps_absences(tmp_path):
    sample, cache = _collected(tmp_path)
    base = tmp_path / "d02"
    meta = _discover(cache, sample, base)
    hashes = []
    for name in ("a", "b"):
        out = tmp_path / name
        freeze(base, out)
        manifest = json.loads((out / "manifest.json").read_text())
        hashes.append(manifest["outputs"])
        assert not manifest["viable"]
        records = pq.read_table(out / "label_candidates.parquet").to_pylist()
        assert len(records) == 4 * meta["firm_years"]
        assert all(r["amount"] is not None or r["reason"] for r in records)
        assert any(
            r["strategy"] == "strict" and r["amount"] is not None for r in records
        )
        with pytest.raises(FileExistsError):
            freeze(base, out)
    assert hashes[0] == hashes[1]


def test_hidden_inputs_and_future_versions():
    firm = "SK:00000001"
    a = {
        "firm_id": firm,
        "year": 2022,
        "assets": Decimal(5),
        "strict_sales": Decimal(3),
        "target_ids": ["sales"],
        "industry": "trade",
        "size_band": "unknown",
        "template_id": 699,
    }
    asset = {
        "firm_id": firm,
        "year": 2022,
        "concept": "assets",
        "statement": "assets",
        "amount": Decimal(5),
        "status": "observed",
        "cell_id": "assets",
    }
    history = {(firm, 2022): [asset]}
    before = reconstruct(a, history)
    history[firm, 2023] = [dict(asset, year=2023, amount=Decimal(999))]
    for alias in (
        "sales",
        "goods_sales",
        "product_sales",
        "service_sales",
        "net_turnover_sk",
        "product_service_sales",
    ):
        history[firm, 2022].append(
            dict(asset, statement="income", concept=alias, amount=Decimal(42))
        )
    after = reconstruct(dict(a, strict_sales=Decimal(200)), history)
    assert after["target"] != before["target"]
    assert json.dumps(after["tokens"]) == json.dumps(before["tokens"])
    assert after["source_ids"] == ["assets"]
    with pytest.raises(ValueError, match="Invalid split"):
        validate([dict(before, split="bogus")])


def test_scorer_rejects_changed_example_file(tmp_path):
    from firmetry.sk_baseline import run
    from firmetry.sk_experiment import PROTOCOL

    pytest.importorskip("torch")
    (tmp_path / "examples.json").write_text("[]")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {"viable": True, "protocol": PROTOCOL, "outputs": {"examples.json": "bad"}}
        )
    )
    with pytest.raises(ValueError, match="Changed examples"):
        run(tmp_path, tmp_path / "out")


def test_duplicate_comparative_and_unselected_amendment_do_not_enter(tmp_path):
    import pyarrow as pa

    from firmetry.sk_experiment import read_cells

    sample, cache = _collected(tmp_path)
    base = tmp_path / "d02"
    _discover(cache, sample, base)
    before = read_cells(base)
    table = pq.read_table(base / "cells.parquet")
    current = next(
        c
        for c in table.to_pylist()
        if c["selected"] and c["concept"] == "assets" and c["column_role"] == "current"
    )
    extra = pa.Table.from_pylist(
        [
            dict(current, amount=Decimal(99), column_role="prior", period_role="prior"),
            dict(current, selected=False, amount=Decimal(42), source_hash="future"),
        ],
        schema=table.schema,
    )
    pq.write_table(pa.concat_tables([table, extra]), base / "cells.parquet")
    assert read_cells(base) == before


def test_paired_interval_is_by_firm():
    pytest.importorskip("numpy")
    from firmetry.sk_baseline import paired_interval
    from firmetry.sk_experiment import PROTOCOL

    predictions = {}
    for seed in PROTOCOL["seeds"]:
        for method in PROTOCOL["methods"]:
            predictions[method, seed] = [
                {
                    "firm_id": firm,
                    "target": 0,
                    "q10": 0,
                    "q50": 0,
                    "q90": 3 if method == "catboost" and firm == "a" else 0,
                }
                for firm in ["a", "a", "b"]
            ]
    assert "0.05000" in paired_interval(predictions)
    predictions["sector", 17].pop()
    with pytest.raises(ValueError, match="Unpaired"):
        paired_interval(predictions)
