"""Amendments and consecutive years on a frozen synthetic draw."""

import json
from copy import deepcopy

import pyarrow.parquet as pq
import pytest
from test_sk_collect import _filing, _run, _setup, _transport, _world

from firmetry.sk_discover import discover
from firmetry.sk_pilot import coverage


def test_history_and_later_amendment(tmp_path):
    setup = _setup(tmp_path)
    world = _world()
    for fid, year, filed in [(204, 2023, "2024-05-01"), (205, 2024, "2025-03-01")]:
        world["uctovna-jednotka", "101"]["idUctovnychZavierok"].append(fid)
        world["uctovna-zavierka", str(fid)] = _filing(
            fid, 101, f"{year}-01", f"{year}-12", filed, [fid + 100]
        )
        report = deepcopy(world["uctovny-vykaz", "301"])
        report.update(id=fid + 100, idUctovnejZavierky=fid)
        report["obsah"]["tabulky"][2]["data"][4] = ""
        world["uctovny-vykaz", str(fid + 100)] = report
    cache, out = tmp_path / "cache", tmp_path / "profile"
    _run(tmp_path, cache, 100, setup=setup, transport=_transport(world))
    discover(cache, setup[0], out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["history_lengths"] == {"0": 7, "2": 1}
    assert manifest["consecutive_pairs"] == 1
    assert manifest["strict_cohort"] == 0
    annuals = pq.read_table(out / "firm_years.parquet").to_pylist()
    first, second = [r for r in annuals if r["outcome"] == "usable"]
    assert first["report_id"] == 304 and first["filing_lag_days"] == 122
    assert second["consecutive_pair"]
    assert (
        first["missing_components"]
        == second["previous_missing_components"]
        == "goods_sales"
    )
    assert first["strict_sales"] is None
    cov = tmp_path / "coverage"
    coverage(cache, setup[0], [2023, 2024], cov)
    assert all(
        r["outcomes"]["incomplete_sales"] == 1
        for r in json.loads((cov / "coverage.json").read_text())["rows"]
    )


def test_stale_collection_rejected(tmp_path):
    setup = _setup(tmp_path)
    cache = tmp_path / "cache"
    result = _run(tmp_path, cache, 1, setup=setup, transport=_transport(_world()))
    _run(tmp_path, cache, 100, setup=setup, transport=_transport(_world()))
    (cache / "collection.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Stale"):
        discover(cache, setup[0], tmp_path / "out")


def test_malformed_cell_and_missing_table_are_distinct(tmp_path):
    setup = _setup(tmp_path)
    world = _world()
    bad = world["uctovny-vykaz", "301"]
    missing = deepcopy(bad)
    missing["id"] = 305
    world["uctovna-zavierka", "201"]["idUctovnychVykazov"].append(305)
    world["uctovny-vykaz", "305"] = missing
    missing["obsah"]["tabulky"].pop()
    bad["obsah"]["tabulky"][2]["data"][4] = "???"
    cache, out = tmp_path / "cache", tmp_path / "profile"
    _run(tmp_path, cache, 100, setup=setup, transport=_transport(world))
    discover(cache, setup[0], out)
    rows = pq.read_table(out / "reports.parquet").to_pylist()
    assert rows[1]["missing_tables"] == ["income"]
    assert rows[1]["cells"] == 0
    assert not pq.read_table(out / "line_profiles.parquet").num_rows
    excluded = pq.read_table(out / "excluded_profiles.parquet").to_pylist()
    assert sum(r["parse_failure"] for r in excluded) == 1
    cells = pq.read_table(out / "cells.parquet").to_pylist()
    (failed,) = [c for c in cells if c["status"] == "parse_failure"]
    assert failed["raw_value"] == "???" and failed["amount"] is None
