"""Small independent MUJ vector. No registry documents are included."""

import json
from pathlib import Path

import pytest

from firmetry import replay
from firmetry.validation import template_hash


@pytest.fixture
def micro(monkeypatch):
    folder = Path(__file__).parent / "fixtures" / "sk699"
    data = {p.stem: json.loads(p.read_text()) for p in folder.glob("*.json")}
    data["filing"].pop("konsolidovana")
    report = data["report"]
    report.pop("mena")
    report.pop("multiplier")
    report["idSablony"] = 687
    report["obsah"]["titulnaStrana"] = {
        "ico": data["entity"]["ico"],
        "typZavierky": "Riadna",
        "obdobieOd": "2023-01",
        "obdobieDo": "2023-12",
        "predchadzajuceObdobieOd": "2022-01",
        "predchadzajuceObdobieDo": "2022-12",
    }
    template = {"id": 687, "nazov": "Úč MUJ", "tabulky": []}
    data["template"] = template
    for table, (start, end, cells) in zip(
        report["obsah"]["tabulky"],
        [
            (1, 23, {1: (100, 80), 2: (30, 20), 14: (70, 60)}),
            (24, 45, {24: (100, 80), 25: (65, 50), 33: (-5, 10), 34: (35, 30)}),
            (1, 38, {2: (0, 3), 3: (45, 35), 38: (-5, 10)}),
        ],
        strict=True,
    ):
        rows = range(start, end + 1)
        table["data"] = [str(v) for i in rows for v in cells.get(i, ("", ""))]
        template["tabulky"].append(
            {
                "nazov": table["nazov"],
                "pocetDatovychStlpcov": 2,
                "riadky": [{"cisloRiadku": i} for i in rows],
            }
        )
    mapping = replay._load_mapping(687)
    mapping["ruz_template_sha256"] = template_hash(template)
    monkeypatch.setattr(replay, "_load_mapping", lambda tid: mapping)
    return data


def parse(data):
    return replay.parse(data, "b" * 64, "2024-06-01T00:00:00Z")


def test_micro_sales_and_balances(micro):
    facts, checks, errors = parse(micro)
    assert not errors
    assert len(checks) == 8 and all(c["result"] == "pass" for c in checks)
    sales = [f for f in facts if f["concept"] == "sales"]
    assert [f["amount"] for f in sales] == [45, 38]
    assert all(len(f["parent_fact_ids"]) == 2 for f in sales)
    assert {f["mapping_version"] for f in facts} == {"sk-687-v1"}


def test_micro_blank_and_failure(micro):
    _, funding, income = micro["report"]["obsah"]["tabulky"]
    income["data"][2] = ""
    funding["data"][2] = "75"
    facts, checks, errors = parse(micro)
    assert not errors
    assert [f["amount"] for f in facts if f["concept"] == "sales"] == [38]
    assert [(c["rule"], c["residual"]) for c in checks if c["result"] == "fail"] == [
        ("Funding", -10)
    ]


def test_micro_drift(micro):
    micro["template"]["tabulky"][0]["riadky"].reverse()
    assert parse(micro)[2][0]["reason"] == "template_drift"
