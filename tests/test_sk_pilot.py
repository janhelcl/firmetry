"""Exercise both pilot commands against a real offline replay path."""

import json
from pathlib import Path

from tools.build_sk_cache import fixture_transport

from firmetry.cli import main
from firmetry.registry import fetch


def _cache(tmp_path: Path, budget: int = 5) -> Path:
    cache = tmp_path / "cache"
    fetch(
        cache,
        "2024-01-01",
        1,
        budget,
        transport=fixture_transport,
        sleep=lambda _: None,
    )
    return cache


def test_sample_through_coverage(tmp_path: Path) -> None:
    cache = _cache(tmp_path)
    sample = tmp_path / "sample"
    frame = Path(__file__).parent / "fixtures" / "sk-frame.csv"
    assert (
        main(
            [
                "sk",
                "sample",
                "--frame",
                str(frame),
                "--out",
                str(sample),
                "--per-stratum",
                "2",
                "--seed",
                "17",
            ]
        )
        == 0
    )
    args = [
        "sk",
        "coverage",
        "--input",
        str(cache),
        "--sample",
        str(sample),
        "--year",
        "2024",
        "--year",
        "2023",
        "--year",
        "2023",
        "--out",
    ]
    assert main([*args, str(tmp_path / "result")]) == 0
    data = (tmp_path / "result" / "coverage.json").read_text()
    report = json.loads(data)
    assert report["cache_complete"] and report["firms"] == 3
    assert report["years"] == [2023, 2024]
    assert "00000001" not in data
    assert len(report["rows"]) == 4
    for row in report["rows"]:
        assert sum(row["outcomes"].values()) == row["sampled"]
        if row["industry"] == "trade":
            assert row["size_band"] == "small"
            expected = "positive_sales" if row["year"] == 2023 else "no_report"
            assert row["outcomes"] == {"absent_entity": 1, expected: 1}
        else:
            assert row["outcomes"] == {"absent_entity": 1}

    with (sample / "sample.csv").open("a") as stream:
        stream.write("00000004,trade,small\n")
    assert main([*args, str(tmp_path / "tampered")]) == 2
    assert not (tmp_path / "tampered").exists()


def test_partial_snapshot(tmp_path: Path) -> None:
    cache = _cache(tmp_path, 4)
    out = tmp_path / "partial"
    assert (
        main(
            [
                "sk",
                "coverage",
                "--input",
                str(cache),
                "--all-cached",
                "--year",
                "2023",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    report = json.loads((out / "coverage.json").read_text())
    assert report["population"] == "all_cached_unreviewed"
    assert report["cache_complete"] is False
    (row,) = report["rows"]
    assert row["outcomes"] == {"no_valid_report": 1}
    assert row["dispositions"] == {"missing_template": 1}


def test_current_components_missing_even_with_prior_sales(monkeypatch) -> None:
    from firmetry import sk_coverage
    from firmetry.sk_reports import ReportResult

    entity = {"ico": "00000001"}
    result = ReportResult(
        bundle={
            "entity": entity,
            "filing": {"obdobieDo": "2023-12"},
            "report": {"idSablony": 687},
        },
        facts=[
            {
                "concept": "assets",
                "amount": 100,
                "status": "observed",
                "period_role": "current",
            },
            {
                "concept": "goods_sales",
                "amount": None,
                "status": "blank",
                "period_role": "current",
            },
            {
                "concept": "sales",
                "amount": 120,
                "status": "observed",
                "period_role": "prior",
            },
        ],
    )
    monkeypatch.setattr(sk_coverage, "inspect_reports", lambda *_: [result])
    rows = sk_coverage.summarize(
        {"entity": {11: entity}}, {}, {"00000001": ("trade", "micro")}, [2023]
    )
    assert rows[0]["outcomes"] == {"incomplete_sales": 1}
    assert rows[0]["missing_components"] == {
        "goods_sales": 1,
        "product_service_sales": 1,
    }
