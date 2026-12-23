"""Simulate the public API shape with synthetic cells and a test-only pin."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from firmetry import replay
from firmetry.validation import template_hash

FIXTURES = Path(__file__).parent / "fixtures" / "sk699"


@pytest.fixture
def bundle(monkeypatch):
    data = {p.stem: json.loads(p.read_text()) for p in FIXTURES.glob("*.json")}
    template = data["template"]
    template["nazov"] = template["nazov"]["sk"]
    for table in template["tabulky"]:
        table["hlavicka"] = [{"text": {"sk": c}} for c in table.pop("columns")]
    mapping = replay._load_mapping()
    mapping["ruz_template_sha256"] = template_hash(template)
    monkeypatch.setattr(replay, "_load_mapping", lambda: mapping)
    data["filing"].pop("konsolidovana")
    report = data["report"]
    report.pop("mena")
    report.pop("multiplier")
    report["obsah"]["titulnaStrana"] = {
        "ico": data["entity"]["ico"],
        "typZavierky": "Riadna",
        "typUctovnejJednotky": "malá",
        "obdobieOd": "2023-01",
        "obdobieDo": "2023-12",
        "predchadzajuceObdobieOd": "2022-01",
        "predchadzajuceObdobieDo": "2022-12",
    }
    return data


def parse(bundle):
    return replay.parse(bundle, "a" * 64, "2024-05-01T00:00:00+00:00")


def test_reviewed_layout(bundle):
    original = deepcopy(bundle)
    facts, checks, errors = parse(bundle)
    assert not errors
    assert len(facts) == 40
    assert {(f["currency"], f["multiplier"]) for f in facts} == {("EUR", 1)}
    assert len(checks) == 8 and all(c["result"] == "pass" for c in checks)
    assert bundle == original


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("ico", "00000002", "invalid_id"),
        ("typUctovnejJednotky", None, "scope"),
        ("typZavierky", "Mimoriadna", "scope"),
        ("konsolidovana", True, "scope"),
        ("obdobieOd", "2022-01", "invalid_period"),
        ("predchadzajuceObdobieOd", "2022-02", "invalid_period"),
        ("predchadzajuceObdobieDo", None, "invalid_period"),
    ],
)
def test_cover(bundle, key, value, reason):
    bundle["report"]["obsah"]["titulnaStrana"][key] = value
    facts, checks, errors = parse(bundle)
    assert not facts and not checks and errors[0]["reason"] == reason


@pytest.mark.parametrize(
    "change", ["header", "currency", "multiplier", "fraction", "scope", "cover"]
)
def test_conflicting_evidence(bundle, change):
    report = bundle["report"]
    if change == "header":
        bundle["template"]["tabulky"][0]["hlavicka"].reverse()
    elif change == "currency":
        report["mena"] = "CZK"
    elif change == "multiplier":
        report["multiplier"] = 1000
    elif change == "fraction":
        report["obsah"]["tabulky"][0]["data"][0] = "1.20"
    elif change == "scope":
        bundle["filing"]["konsolidovana"] = True
    else:
        report["obsah"].pop("titulnaStrana")
    facts, checks, errors = parse(bundle)
    assert not facts and not checks and errors
