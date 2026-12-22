import pytest

pytest.importorskip("torch")
pytest.importorskip("catboost")

from tools.build_smoke import synthetic_facts

from firmetry.benchmark import run_benchmark
from firmetry.dataset import build_examples


def cohort(cc, task):
    return build_examples(synthetic_facts(cc), task)[0]


@pytest.mark.parametrize("task", ["R", "F"])
def test_synthetic_benchmark(task, tmp_path):
    import json

    examples = cohort("SK", task)
    summary = run_benchmark(examples, tmp_path, tiny=True)
    ids = {e["example_id"] for e in examples if e["split"] == "test"}
    assert ids and len(summary["methods"]) == 4 + int(task == "F")
    for method, scores in summary["methods"].items():
        assert "error" not in scores, scores
        predictions = json.loads((tmp_path / f"{method}_test.json").read_text())
        assert {p["example_id"] for p in predictions} == ids
        assert all(0 <= p["q10"] <= p["q50"] <= p["q90"] for p in predictions)


def test_transfer(tmp_path):
    from firmetry.transfer import run_transfer

    result = run_transfer(cohort("SK", "R"), cohort("CZ", "R"), tmp_path, tiny=True)
    assert result["decision"] == "inconclusive"
    assert len(result["budgets"]["8"]["methods"]) == 8
    assert "transfer_vs_local_transformer" in result["budgets"]["8"]["comparisons"]


def test_no_labels_in_masked_queries():
    import random

    from firmetry.multitask import sample_tasks

    examples = cohort("SK", "R") + cohort("SK", "F")
    sampled = sample_tasks(examples, random.Random(17))
    assert {e["task"] for e in sampled} == {"R", "F", "random", "history"}
    for e in sampled:
        if "query" in e:
            assert e["query"][5] is None
            assert not any(t[:3] == e["query"][:3] for t in e["tokens"])
            assert any(t[0] == "assets" and t[2] == 0 for t in e["tokens"])


def test_separate_predictions(tmp_path):
    from firmetry.inference import predict_sales
    from firmetry.model import fit_model

    examples = cohort("SK", "R")
    train = [x for x in examples if x["split"] == "train"]
    val = [x for x in examples if x["split"] == "validation"]
    fit_model(train, val, tmp_path, 17, True)
    ex = val[0]
    rows = predict_sales(
        [ex, ex | {"target": None, "scale": ex["scale"] * 2}, ex | {"scale": 0}],
        tmp_path / "model.pt",
        "a" * 64,
        tmp_path,
    )
    assert rows[0]["estimate_status"] == "estimated"
    assert rows[1]["q50"] == rows[0]["q50"] * 2
    assert rows[2]["estimate_status"] == "unsupported"
