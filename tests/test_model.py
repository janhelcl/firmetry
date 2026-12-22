"""Tests for firmetry.model – CPU-only, synthetic, no network."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from firmetry.model import (
    _CONCEPT_VOCAB,
    FirmetryModel,
    _pinball_loss,
    fit_model,
    load_model,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CONCEPTS = [
    "sales",
    "cogs",
    "gross_profit",
    "operating_profit",
    "net_profit",
    "total_assets",
    "equity",
    "current_assets",
    "current_liabilities",
    "noncurrent_assets",
    "noncurrent_liabilities",
    "inventory",
    "receivables",
    "cash",
    "fixed_assets",
    "intangibles",
    "long_term_debt",
    "short_term_debt",
    "depreciation",
    "employees",
    "dividends",
    "taxes",
    "interest_expense",
    "revenue_other",
    "ebitda",
    "working_capital",
    "total_liabilities",
]


def _make_example(
    example_id: str = "ex0",
    firm_id: str = "f0",
    split: str = "train",
    task: str = "R",
    target: float | None = 0.5,
    scale: float = 100.0,
    n_tokens: int = 5,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)
    tokens = []
    for i in range(n_tokens):
        concept = _CONCEPTS[i % len(_CONCEPTS)]
        statement = (
            "BS"
            if "asset" in concept or "equity" in concept or "liab" in concept
            else "P&L"
        )
        year_offset = rng.choice([-4, -3, -2, -1, 0])
        period_role = rng.choice(["current", "comparative", "prior"])
        status = rng.choice(["observed", "derived"])
        val = round(rng.uniform(0.01, 2.0), 4)
        tokens.append([concept, statement, year_offset, period_role, status, val])
    return {
        "example_id": example_id,
        "firm_id": firm_id,
        "split": split,
        "task": task,
        "mask": "none",
        "cutoff": "2023-12-31",
        "target_year": 2023,
        "source_fact_ids": [],
        "target_ids": [],
        "scale": scale,
        "target": target,
        "tokens": tokens,
        "industry": "unknown",
        "size": "unknown",
    }


def _make_dataset(n: int = 8, split: str = "train", seed: int = 0) -> list[dict]:
    return [
        _make_example(
            example_id=f"{split}_{i}",
            firm_id=f"f{i % 3}",
            split=split,
            target=round(random.Random(seed + i).uniform(0.1, 1.5), 4),
            seed=seed + i,
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Pinball loss
# ---------------------------------------------------------------------------


class TestPinballLoss:
    def test_finite_on_mixed_signs_and_zeros(self):
        pred = torch.tensor([[0.0, 0.5, 1.0], [0.1, 0.3, 0.8], [0.0, 0.0, 0.0]])
        target = torch.tensor([0.0, 0.5, -0.2])
        loss = _pinball_loss(pred, target)
        assert torch.isfinite(loss)

    def test_zero_when_exact(self):
        pred = torch.tensor([[0.5, 0.5, 0.5]])
        target = torch.tensor([0.5])
        loss = _pinball_loss(pred, target)
        assert loss.item() < 0.01

    def test_positive_for_bad_prediction(self):
        pred = torch.tensor([[0.0, 0.1, 0.2]])
        target = torch.tensor([10.0])
        loss = _pinball_loss(pred, target)
        assert loss.item() > 0.0


# ---------------------------------------------------------------------------
# Model forward pass
# ---------------------------------------------------------------------------


class TestFirmetryModel:
    def _tiny_model(self) -> FirmetryModel:
        return FirmetryModel(d_model=32, nhead=2, nlayers=2, dim_ff=64, dropout=0.0)

    def _tiny_batch(self, B: int = 2):
        seq = 10
        return {
            "concept": torch.randint(1, 28, (B, seq)),
            "statement": torch.randint(1, 4, (B, seq)),
            "year_offset": torch.randint(1, 6, (B, seq)),
            "period_role": torch.randint(1, 4, (B, seq)),
            "status": torch.randint(1, 5, (B, seq)),
            "value": torch.randn(B, seq),
            "value_mask": torch.ones(B, seq),
            "pad_mask": torch.ones(B, seq),
        }

    def test_output_shape_and_ordering(self):
        model = self._tiny_model()
        batch = self._tiny_batch(4)
        out = model(**batch)
        assert out.shape == (4, 3)
        assert (out[:, 0] <= out[:, 1]).all(), "q10 <= q50"
        assert (out[:, 1] <= out[:, 2]).all(), "q50 <= q90"

    def test_nonneg_outputs(self):
        model = self._tiny_model()
        batch = self._tiny_batch(3)
        batch["concept"][:, 0] = _CONCEPT_VOCAB["sales"]
        out = model(**batch)
        assert (out >= 0).all()

    def test_finite_loss(self):
        model = self._tiny_model()
        batch = self._tiny_batch(2)
        out = model(**batch)
        target = torch.tensor([0.5, 1.2])
        loss = _pinball_loss(out, target)
        assert torch.isfinite(loss)
        loss.backward()

    def test_padding_invariance_eval(self):
        model = self._tiny_model()
        model.eval()
        batch = self._tiny_batch(1)
        with torch.no_grad():
            out_full = model(**batch)
        # Pad with zeros
        batch2 = {k: v.clone() for k, v in batch.items()}
        batch2["pad_mask"] = torch.cat(
            [batch["pad_mask"], torch.zeros(1, 5, dtype=torch.long)], dim=1
        )
        for k in ["concept", "statement", "year_offset", "period_role", "status"]:
            batch2[k] = torch.cat(
                [batch[k], torch.zeros(1, 5, dtype=torch.long)], dim=1
            )
        batch2["value"] = torch.cat([batch["value"], torch.zeros(1, 5)], dim=1)
        batch2["value_mask"] = torch.cat(
            [batch["value_mask"], torch.zeros(1, 5)], dim=1
        )
        with torch.no_grad():
            out_padded = model(**batch2)
        assert torch.allclose(out_full, out_padded, atol=1e-5)

    def test_scale_invariance(self, tmp_path):
        examples = _make_dataset(4)
        predict = fit_model(examples, examples, tmp_path, seed=17, tiny=True)
        ratios = predict(examples)
        scaled = [e | {"scale": 3 * e["scale"]} for e in examples]
        assert ratios == predict(scaled)


class TestFitAndLoad:
    def test_tiny_fit_returns_predictor(self, tmp_path: Path):
        train = _make_dataset(6, "train", seed=1)
        val = _make_dataset(3, "validation", seed=100)
        out = tmp_path / "model_out"
        predictor = fit_model(train, val, out, seed=42, tiny=True)
        assert callable(predictor)
        assert (out / "model.pt").exists()
        assert (out / "curves.json").exists()
        assert (out / "config.json").exists()

    def test_predictor_output_format(self, tmp_path: Path):
        train = _make_dataset(4, "train", seed=2)
        val = _make_dataset(2, "validation", seed=102)
        out = tmp_path / "m"
        predictor = fit_model(train, val, out, seed=0, tiny=True)
        test_examples = _make_dataset(3, "test", seed=200)
        results = predictor(test_examples)
        assert len(results) == 3
        for q10, q50, q90 in results:
            assert isinstance(q10, float)
            assert isinstance(q50, float)
            assert isinstance(q90, float)
            assert q10 <= q50 <= q90
            assert q10 >= 0.0

    def test_load_model_matches(self, tmp_path: Path):
        train = _make_dataset(4, "train", seed=3)
        val = _make_dataset(2, "validation", seed=103)
        out = tmp_path / "m2"
        predictor = fit_model(train, val, out, seed=7, tiny=True)
        test_ex = _make_dataset(2, "test", seed=300)
        preds_fresh = predictor(test_ex)
        preds_loaded = load_model(out / "model.pt")(test_ex)
        for a, b in zip(preds_fresh, preds_loaded):
            for va, vb in zip(a, b):
                assert abs(va - vb) < 1e-5

    def test_curves_recorded(self, tmp_path: Path):
        train = _make_dataset(4, "train", seed=4)
        val = _make_dataset(2, "validation", seed=104)
        out = tmp_path / "m3"
        fit_model(train, val, out, seed=0, tiny=True)
        curves = json.loads((out / "curves.json").read_text())
        assert len(curves) > 0
        assert "train_loss" in curves[0]
        assert "val_loss" in curves[0]

    def test_deterministic_seed(self, tmp_path: Path):
        train = _make_dataset(4, "train", seed=5)
        val = _make_dataset(2, "validation", seed=105)
        out1 = tmp_path / "d1"
        out2 = tmp_path / "d2"
        p1 = fit_model(train, val, out1, seed=99, tiny=True)
        p2 = fit_model(train, val, out2, seed=99, tiny=True)
        test_ex = _make_dataset(2, "test", seed=500)
        r1 = p1(test_ex)
        r2 = p2(test_ex)
        for a, b in zip(r1, r2):
            for va, vb in zip(a, b):
                assert abs(va - vb) < 1e-5

    def test_checkpoint_reload(self, tmp_path: Path):
        train = _make_dataset(4, "train", seed=6)
        val = _make_dataset(2, "validation", seed=106)
        out = tmp_path / "m4"
        fit_model(train, val, out, seed=11, tiny=True)
        # Reload from checkpoint
        predictor = fit_model(
            train, val, out, seed=11, tiny=True, checkpoint=out / "model.pt"
        )
        test_ex = _make_dataset(2, "test", seed=600)
        results = predictor(test_ex)
        assert len(results) == 2
        for q10, q50, q90 in results:
            assert q10 <= q50 <= q90


# ---------------------------------------------------------------------------
# Overfit tiny batch
# ---------------------------------------------------------------------------


class TestOverfit:
    def test_overfit_tiny_batch(self, tmp_path: Path):
        """Model should reduce loss on a tiny clean batch with dropout=0."""
        train = _make_dataset(4, "train", seed=10)
        # Force all targets to same value for easy overfit
        for ex in train:
            ex["target"] = 0.5
        val = [dict(ex) for ex in train]
        out = tmp_path / "overfit"
        fit_model(train, val, out, seed=0, tiny=True)
        curves = json.loads((out / "curves.json").read_text())
        assert curves[-1]["train_loss"] < curves[0]["train_loss"]


# ---------------------------------------------------------------------------
# Multitask: R and F tasks
# ---------------------------------------------------------------------------


class TestMultitask:
    def test_reconstruction_and_forecasting(self, tmp_path: Path):
        train_r = _make_dataset(4, "train", seed=20)
        for ex in train_r:
            ex["task"] = "R"
        train_f = _make_dataset(4, "train", seed=30)
        for ex in train_f:
            ex["task"] = "F"
        train = train_r + train_f
        val = _make_dataset(3, "validation", seed=120)
        out = tmp_path / "mt"
        predictor = fit_model(train, val, out, seed=0, tiny=True)
        results = predictor(val)
        assert len(results) == 3
        for q10, q50, q90 in results:
            assert q10 <= q50 <= q90

    def test_missing_target_zero_weight(self, tmp_path: Path):
        """Examples with target=None should not crash training."""
        train = _make_dataset(4, "train", seed=40)
        train[0]["target"] = None
        val = _make_dataset(2, "validation", seed=140)
        out = tmp_path / "nt"
        predictor = fit_model(train, val, out, seed=0, tiny=True)
        results = predictor(val)
        assert results == fit_model(
            train[1:], val, tmp_path / "filtered", seed=0, tiny=True
        )(val)
        assert len(results) == 2


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_tokens(self, tmp_path: Path):
        ex = _make_example(n_tokens=0, target=0.3)
        ex["tokens"] = []
        train = [ex] + _make_dataset(3, "train", seed=50)
        val = _make_dataset(2, "validation", seed=150)
        out = tmp_path / "ec"
        predictor = fit_model(train, val, out, seed=0, tiny=True)
        results = predictor([ex])
        assert len(results) == 1
        q10, q50, q90 = results[0]
        assert q10 <= q50 <= q90

    def test_single_example(self, tmp_path: Path):
        train = _make_dataset(1, "train", seed=60)
        val = _make_dataset(1, "validation", seed=160)
        out = tmp_path / "se"
        predictor = fit_model(train, val, out, seed=0, tiny=True)
        results = predictor(val)
        assert len(results) == 1
