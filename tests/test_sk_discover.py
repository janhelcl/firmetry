"""D02 offline discovery acceptance tests, fully offline with a fake transport.

Every fixture world is synthetic. The tests drive the ``sk discover`` CLI over a
collected frozen draw and check the firm-year grid, primary outcomes, cell
inventory, line profiles, logical hashes and the rejection rules.
"""

import json
from collections import Counter
from copy import deepcopy
from decimal import Decimal

import pyarrow as pa
import pyarrow.parquet as pq
from test_sk_collect import ICOS, _filing, _run, _setup, _transport, _world

from firmetry.cli import main

YEARS = list(range(2019, 2026))
FROZEN_FIRM = "SK:00000001"


def _collected(tmp_path, world=None, budget=100):
    """Sample, collect a frozen draw against a fake registry and return paths."""
    sample_dir, index = _setup(tmp_path)
    cache = tmp_path / "cache"
    _run(
        tmp_path,
        cache,
        budget,
        setup=(sample_dir, index),
        transport=_transport(world if world is not None else _world()),
    )
    return sample_dir, cache


def _discover(cache, draw, out):
    rc = main(
        [
            "sk",
            "discover",
            "--sample",
            str(draw),
            "--input",
            str(cache),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    return json.loads((out / "manifest.json").read_text())


def _annuals(out):
    return pq.read_table(out / "firm_years.parquet").to_pylist()


def _coverage(cache, draw, out):
    argv = [
        "sk",
        "coverage",
        "--input",
        str(cache),
        "--sample",
        str(draw),
        "--out",
        str(out),
    ]
    for year in YEARS:
        argv += ["--year", str(year)]
    assert main(argv) == 0
    return json.loads((out / "coverage.json").read_text())


def test_firm_year_grid_covers_every_drawn_firm_year(tmp_path):
    """One mutually exclusive primary outcome per drawn firm x year, incl. unmatched."""
    sample_dir, cache = _collected(tmp_path)
    out = tmp_path / "discovery"
    manifest = _discover(cache, sample_dir, out)
    assert manifest["population"] == "frozen_sample"
    assert manifest["firms"] == 8
    assert manifest["firm_years"] == 8 * 7
    assert manifest["years"] == YEARS
    assert manifest["cache_complete"] is True
    assert {
        "cells",
        "firm_years",
        "reports",
        "line_profiles",
        "excluded_profiles",
    } <= set(manifest["logical_hashes"])

    annuals = _annuals(out)
    assert len(annuals) == 56
    assert {r["firm_id"] for r in annuals} == {f"SK:{ico}" for ico in ICOS}
    outcomes = {(r["firm_id"], r["year"]): r["outcome"] for r in annuals}
    assert len(outcomes) == 56
    assert Counter(r["outcome"] for r in annuals) == manifest["outcomes"]
    # Retrieval-side reasons stay visible as primary outcomes for every year.
    for ico, expected in [
        ("00000002", "no_filing"),
        ("00000003", "no_index_entry"),
        ("00000004", "ambiguous_index"),
        ("00000005", "identity_mismatch"),
        ("00000006", "tombstone"),
        ("00000007", "not_found"),
        ("00000008", "incomplete"),
    ]:
        assert all(outcomes[f"SK:{ico}", year] == expected for year in YEARS)
    # The one collected firm is usable exactly for its in-range fiscal year.
    assert outcomes[FROZEN_FIRM, 2023] == "usable"
    assert all(
        outcomes[FROZEN_FIRM, year] == "no_filing" for year in YEARS if year != 2023
    )


def test_strict_sales_match_sk_coverage(tmp_path):
    """Strict cohort counts agree with sk coverage under identical rules."""
    sample_dir, cache = _collected(tmp_path)
    out = tmp_path / "discovery"
    manifest = _discover(cache, sample_dir, out)

    table = pq.read_table(out / "firm_years.parquet")
    assert table.schema.field("positive_assets").type == pa.bool_()
    assert pa.types.is_decimal(table.schema.field("strict_sales").type)
    annuals = table.to_pylist()
    usable = [r for r in annuals if r["outcome"] == "usable"]
    (row,) = usable
    assert (row["firm_id"], row["year"]) == (FROZEN_FIRM, 2023)
    # 100 goods + 1400 product + 300 service from the pinned fixture report.
    assert row["strict_sales"] == Decimal(1800)
    assert row["positive_assets"] is True
    assert row["report_id"] == 301
    assert row["template_id"] == 699
    assert row["missing_components"] == ""
    assert row["filing_lag_days"] == 93
    for other in annuals:
        if other is not row:
            assert other["strict_sales"] is None
            assert other["positive_assets"] is False
    assert manifest["strict_cohort"] == 1

    cov = _coverage(cache, sample_dir, tmp_path / "coverage")
    counts = Counter()
    for line in cov["rows"]:
        counts.update(line["outcomes"])
    assert counts["multiple_valid"] == 0
    assert counts["positive_sales"] + counts["zero_sales"] == 1
    assert counts["positive_sales"] == 1


def test_cells_keep_period_roles_and_reconcile_totals(tmp_path):
    """Cells retain raw evidence and prior columns; profiles reconcile to them."""
    sample_dir, cache = _collected(tmp_path)
    out = tmp_path / "discovery"
    manifest = _discover(cache, sample_dir, out)

    cells = pq.read_table(out / "cells.parquet")
    assert {"cell_id", "period_role", "selected", "status"} <= set(cells.schema.names)
    rows = cells.to_pylist()
    assert rows
    assert len({c["cell_id"] for c in rows}) == len(rows)
    selected = [c for c in rows if c["selected"]]
    assert selected and all(c["report_id"] == 301 for c in selected)
    # Unmapped rows and blanks survive the inventory, not only mapped facts.
    assert any(c["concept"] is None for c in rows)
    assert {"observed", "blank"} <= {c["status"] for c in rows}

    def raws(concept, period):
        return {
            c["raw_value"]
            for c in rows
            if c["concept"] == concept and c["period_role"] == period
        }

    assert raws("assets", "current") == {"1000"}
    assert raws("assets", "prior") == {"900"}
    assert raws("goods_sales", "current") == {"100"}
    assert raws("goods_sales", "prior") == {"100"}

    # Prior columns never create an independent firm-year.
    annuals = _annuals(out)
    (prior_year,) = [
        r for r in annuals if r["firm_id"] == FROZEN_FIRM and r["year"] == 2022
    ]
    assert prior_year["outcome"] == "no_filing"
    assert prior_year["strict_sales"] is None

    profiles = pq.read_table(out / "line_profiles.parquet").to_pylist()
    assert profiles
    assert {"current", "prior"} <= {p["period_role"] for p in profiles}
    for line in profiles:
        assert line["total"] == (
            line["blank"]
            + line["explicit_zero"]
            + line["positive"]
            + line["negative"]
            + line["parse_failure"]
        )
    assert any(p["explicit_zero"] > 0 for p in profiles)
    assert sum(p["total"] for p in profiles) == len(selected)
    reports = pq.read_table(out / "reports.parquet").to_pylist()
    assert sum(r["cells"] for r in reports if r["selected"]) == len(selected)
    assert manifest["cells"] == len(rows)


def test_logical_hashes_are_stable(tmp_path):
    sample_dir, cache = _collected(tmp_path)
    first = _discover(cache, sample_dir, tmp_path / "one")
    second = _discover(cache, sample_dir, tmp_path / "two")
    assert first["logical_hashes"] == second["logical_hashes"]
    assert first["logical_hashes"]
    assert all(len(h) == 64 for h in first["logical_hashes"].values())


def test_changed_sample_is_rejected(tmp_path):
    sample_dir, cache = _collected(tmp_path)
    out = tmp_path / "discovery"
    assert _discover(cache, sample_dir, out)["firms"] == 8
    with (sample_dir / "sample.csv").open("a") as stream:
        stream.write("00000009,services,1\n")
    stale = tmp_path / "stale"
    rc = main(
        [
            "sk",
            "discover",
            "--sample",
            str(sample_dir),
            "--input",
            str(cache),
            "--out",
            str(stale),
        ]
    )
    assert rc == 2
    assert not stale.exists()


def test_conflicting_same_date_reports_stay_unresolved(tmp_path):
    world = _world()
    world["uctovna-jednotka", "101"]["idUctovnychZavierok"] = [201, 202, 206]
    world["uctovna-zavierka", "206"] = _filing(
        206, 101, "2023-01", "2023-12", "2024-04-02", [306]
    )
    twin = deepcopy(world["uctovny-vykaz", "301"])
    twin.update(id=306, idUctovnejZavierky=206)
    twin["obsah"]["tabulky"][2]["data"][4] = "101"
    world["uctovny-vykaz", "306"] = twin

    sample_dir, cache = _collected(tmp_path, world)
    out = tmp_path / "discovery"
    manifest = _discover(cache, sample_dir, out)
    annuals = _annuals(out)
    assert len(annuals) == 56
    (row,) = [r for r in annuals if (r["firm_id"], r["year"]) == (FROZEN_FIRM, 2023)]
    assert row["outcome"] == "unresolved_versions"
    assert row["report_id"] is None
    assert row["strict_sales"] is None
    assert row["positive_assets"] is False
    assert manifest["strict_cohort"] == 0

    # Both versions keep their evidence, but neither feeds labels or profiles.
    cells = pq.read_table(out / "cells.parquet").to_pylist()
    assert {c["report_id"] for c in cells} == {301, 306}
    assert not any(c["selected"] for c in cells)
    assert len({c["cell_id"] for c in cells}) == len(cells)

    cov = _coverage(cache, sample_dir, tmp_path / "coverage")
    counts = Counter()
    for line in cov["rows"]:
        counts.update(line["outcomes"])
    assert counts["multiple_valid"] == 1
    assert counts["positive_sales"] + counts["zero_sales"] == 0


def test_provisional_collection_yields_provisional_outcomes(tmp_path):
    sample_dir, index = _setup(tmp_path)
    cache = tmp_path / "cache"
    report = _run(
        tmp_path, cache, 1, setup=(sample_dir, index), transport=_transport(_world())
    )
    out = tmp_path / "discovery"
    manifest = _discover(cache, sample_dir, out)
    assert manifest["cache_complete"] is False
    annuals = _annuals(out)
    assert len(annuals) == 56
    statuses = {row["ico"]: row["status"] for row in report["results"]}
    assert "provisional" in statuses.values()
    for row in annuals:
        assert row["outcome"] == statuses[row["firm_id"][3:]]
    assert "usable" not in {row["outcome"] for row in annuals}
    assert dict(Counter(statuses.values())) == manifest["retrieval"]
