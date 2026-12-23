"""Tests for firmetry.sk_audit – offline audit of a cached Slovak registry."""

import json
from pathlib import Path
from urllib.parse import urlparse

from tools.build_sk_cache import fixture_transport

from firmetry.registry import fetch
from firmetry.sk_audit import audit

SPEC = json.loads(
    (Path(__file__).resolve().parents[1] / "specs" / "sk-699.json").read_text()
)


def _goods_sales_cell() -> tuple[int, int]:
    """Return (table index, flat data index) of the current goods_sales cell."""
    for pos, tbl in enumerate(SPEC["tables"]):
        if tbl["statement"] != "income":
            continue
        cols = tbl["columns"]
        row = next(r for r, c in tbl["concept_by_row"].items() if c == "goods_sales")
        return pos, (int(row) - tbl["first_row"]) * len(cols) + cols.index("current")
    raise AssertionError("no income table in spec")


def _mutating_transport(endpoint: str, mutate):
    """Wrap fixture_transport, applying *mutate* to the JSON body of one endpoint."""

    def transport(url: str) -> tuple[int, bytes, dict]:
        status, body, headers = fixture_transport(url)
        if urlparse(url).path.split("/")[-1] == endpoint:
            body = json.dumps(mutate(json.loads(body))).encode()
        return status, body, headers

    return transport


def _cache(tmp_path: Path, max_requests: int = 50, transport=fixture_transport) -> Path:
    out = tmp_path / "cache"
    fetch(out, "2024-01-01", 1, max_requests, transport=transport, sleep=lambda _: None)
    return out


def _run_audit(cache: Path, tmp_path: Path) -> tuple[int, dict]:
    out = tmp_path / "out"
    rc = audit(cache, out)
    return rc, json.loads((out / "audit.json").read_text())


def test_clean_cache(tmp_path: Path) -> None:
    rc, report = _run_audit(_cache(tmp_path), tmp_path)
    assert rc == 0
    assert report["complete"] is True
    assert report["template_sha256"]["699"] == SPEC["template_sha256"]
    assert report["units_699"] == [{"currency": "EUR", "multiplier": "1", "reports": 1}]
    assert report["dispositions"] == {"valid": 1}
    assert report["checks"] == {"pass": 8}
    assert report["expected_ruz_template_sha256"] == SPEC["ruz_template_sha256"]
    assert report["paired_years_per_firm"] == {"1": 1}
    assert report["paired_reports"] == 1


def test_output_is_deterministic(tmp_path: Path) -> None:
    cache = _cache(tmp_path)
    out_a, out_b = tmp_path / "out-a", tmp_path / "out-b"
    assert audit(cache, out_a) == 0
    assert audit(cache, out_b) == 0
    assert (out_a / "audit.json").read_bytes() == (out_b / "audit.json").read_bytes()


def test_partial_budget_reports_missing_template(tmp_path: Path) -> None:
    # Page + entity + filing + report fit in 4 requests; the template fetch
    # never happens, so the cache stays incomplete.
    cache = _cache(tmp_path, max_requests=4)
    rc, report = _run_audit(cache, tmp_path)
    assert rc == 0
    assert report["complete"] is False
    assert report["missing_children"]["template"] == 1
    assert report["dispositions"] == {"missing_template": 1}
    assert report["paired_years_per_firm"] == {"0": 1}


def test_template_drift(tmp_path: Path) -> None:
    cache = _cache(
        tmp_path,
        transport=_mutating_transport(
            "sablona", lambda obj: obj | {"poznamka": "audit"}
        ),
    )
    rc, report = _run_audit(cache, tmp_path)
    assert rc == 0
    assert report["dispositions"] == {"template_drift": 1}


def test_blank_goods_sales_stays_valid_but_unpaired(tmp_path: Path) -> None:
    pos, idx = _goods_sales_cell()

    def blank(obj):
        obj["obsah"]["tabulky"][pos]["data"][idx] = ""
        return obj

    cache = _cache(tmp_path, transport=_mutating_transport("uctovny-vykaz", blank))
    rc, report = _run_audit(cache, tmp_path)
    assert rc == 0
    assert report["dispositions"] == {"valid": 1}
    assert report["paired_reports"] == 0
    assert report["missing_current_sales_components"] == {"goods_sales": 1}
