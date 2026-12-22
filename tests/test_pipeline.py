"""Integration checks across the boundaries of acquisition, replay and modeling."""

import json
from pathlib import Path
from urllib.parse import urlparse

import pyarrow.parquet as pq

from firmetry.dataset import build_examples, split_for
from firmetry.normalize import normalize
from firmetry.registry import fetch


def test_bounded_panel(tmp_path):
    fixtures = Path(__file__).parent / "fixtures/sk699"
    paths = {
        "uctovna-jednotka": "entity",
        "uctovna-zavierka": "filing",
        "uctovny-vykaz": "report",
        "sablona": "template",
    }
    calls = []

    def transport(url):
        key = urlparse(url).path.split("/")[-1]
        calls.append(key)
        if key == "uctovne-jednotky":
            return 200, b'{"id":[11]}', {}
        return 200, (fixtures / f"{paths[key]}.json").read_bytes(), {}

    for step in range(5):
        state = fetch(
            tmp_path, "2024-01-01", 1, 1, transport=transport, sleep=lambda _: None
        )
        assert state["complete"] == (step == 4)
    assert len(set(calls)) == 5
    panel = tmp_path / "panel"
    assert normalize(tmp_path, panel) == 0
    assert len(pq.read_table(panel / "facts.parquet")) == 40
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
