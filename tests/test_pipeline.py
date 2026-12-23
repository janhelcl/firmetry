"""Integration checks across the boundaries of acquisition, replay and modeling."""

import json

import pyarrow.parquet as pq
from tools.build_sk_cache import FIXTURES, fixture_transport

from firmetry.cli import main
from firmetry.dataset import build_examples, split_for
from firmetry.normalize import normalize
from firmetry.registry import fetch
from firmetry.replay import replay


def test_bounded_panel(tmp_path):
    calls = []

    def transport(url):
        calls.append(url)
        return fixture_transport(url)

    for step in range(5):
        state = fetch(
            tmp_path, "2024-01-01", 1, 1, transport=transport, sleep=lambda _: None
        )
        assert state["complete"] == (step == 4)
    assert len(set(calls)) == 5
    audit = tmp_path / "audit"
    args = ["sk", "audit", "--input", str(tmp_path), "--out", str(audit)]
    assert main(args) == 0
    assert json.loads((audit / "audit.json").read_text())["complete"]
    panel = tmp_path / "panel"
    assert normalize(tmp_path, panel) == 0
    facts = pq.read_table(panel / "facts.parquet")
    assert len(facts) == 40
    assert replay(FIXTURES, tmp_path / "replay") == 0
    direct = pq.read_table(tmp_path / "replay/facts.parquet")
    assert sorted(facts["fact_id"].to_pylist()) == sorted(direct["fact_id"].to_pylist())
    assert json.loads((panel / "manifest.json").read_text())["complete"]


def test_temporal_masks():
    firm = next(
        f"SK:{i:08d}" for i in range(100) if split_for(f"SK:{i:08d}") == "train"
    )

    def fact(year, concept, value):
        return {
            "firm_id": firm,
            "fact_id": f"{year}-{concept}",
            "period_end": f"{year}-12-31",
            "period_role": "current",
            "amount": value,
            "status": "observed",
            "concept": concept,
            "statement": "income" if concept == "sales" else "assets",
            "available_at": f"{year + 1}-04-01",
        }

    facts = [
        fact(2021, "assets", 100),
        fact(2021, "sales", 0),
        fact(2022, "sales", 250),
    ]
    r = build_examples(facts, "R")[0][0]
    f = build_examples(facts, "F")[0][0]
    assert r["target"] == 0 and f["target"] == 2.5
    assert f["target_year"] == 2022 and f["target_ids"] == ["2022-sales"]
    facts.append(facts[0] | {"available_at": "2024-04-01", "amount": 7})
    assert f == build_examples(facts, "F")[0][0]
    facts[1]["amount"] = 500
    assert r["tokens"] == build_examples(facts, "R")[0][0]["tokens"]


def test_mixed_report_coverage(tmp_path):
    """Two submissions in one year count once and failed checks supply no labels."""

    def transport(url):
        status, body, headers = fixture_transport(url)
        obj = json.loads(body)
        if "idUctovnychVykazov" in obj:
            obj["idUctovnychVykazov"] = list(range(33, 40))
        elif "idSablony" in obj:
            rid = int(url.split("id=")[-1])
            obj["id"] = rid
            if rid == 35:
                obj["obsah"]["tabulky"][1]["data"][2] = "999999"
            elif rid == 36:
                obj.pop("obsah")
            elif rid == 37:
                obj.pop("obsah")
                obj["prilohy"] = [1]
            elif rid == 38:
                obj.pop("pristupnostDat")
            elif rid == 39:
                obj["idSablony"] = 700
        elif obj.get("id") == 699 and url.endswith("id=700"):
            obj["id"] = 700
        return status, json.dumps(obj).encode(), headers

    cache = tmp_path / "cache"
    state = fetch(cache, "2024-01-01", 1, 15, transport=transport, sleep=lambda _: None)
    assert state["complete"]
    assert main(["sk", "audit", "--input", str(cache), "--out", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "audit.json").read_text())
    assert data["dispositions"] == {
        "valid": 2,
        "reconciliation": 1,
        "omitted": 1,
        "attachment_only": 1,
        "inaccessible": 1,
        "unsupported_template": 1,
    }
    assert data["paired_reports"] == 2
    assert data["paired_years_per_firm"] == {"1": 1}
    assert data["template_frequency"] == {"699": 6, "700": 1}
    assert "00000001" not in (tmp_path / "audit.json").read_text()
    panel = tmp_path / "panel"
    assert normalize(cache, panel) == 2
    assert set(pq.read_table(panel / "facts.parquet")["report_id"].to_pylist()) == {
        33,
        34,
    }
