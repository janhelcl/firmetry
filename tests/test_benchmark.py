"""Tests for firmetry.benchmark – synthetic, CPU-only, no network."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("torch")

from firmetry.benchmark import (
    _pinball,
    _quantile_sorted,
    _safe_div,
    metrics,
)


class TestHelpers:
    def test_pinball_positive_residual(self):
        # actual > predicted: q10 and q50 penalize under-prediction
        assert _pinball(0.1, 1.0) == pytest.approx(0.1)
        assert _pinball(0.5, 1.0) == pytest.approx(0.5)
        assert _pinball(0.9, 1.0) == pytest.approx(0.9)

    def test_pinball_negative_residual(self):
        # actual < predicted
        assert _pinball(0.1, -1.0) == pytest.approx(0.9)
        assert _pinball(0.5, -1.0) == pytest.approx(0.5)
        assert _pinball(0.9, -1.0) == pytest.approx(0.1)

    def test_pinball_zero(self):
        assert _pinball(0.5, 0.0) == 0.0

    def test_safe_div_normal(self):
        assert _safe_div(10, 5) == 2.0

    def test_safe_div_zero_denom(self):
        assert _safe_div(10, 0) == 0.0

    def test_quantile_sorted_empty(self):
        assert _quantile_sorted([], 0.5) == 0.0

    def test_quantile_sorted_single(self):
        assert _quantile_sorted([3.0], 0.5) == 3.0

    def test_quantile_sorted_median(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert _quantile_sorted(vals, 0.5) == pytest.approx(3.0)

    def test_quantile_sorted_extremes(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert _quantile_sorted(vals, 0.0) == pytest.approx(1.0)
        assert _quantile_sorted(vals, 1.0) == pytest.approx(5.0)


class TestMetrics:
    def test_empty_rows(self):
        m = metrics([])
        assert m["n_firms"] == 0
        assert math.isnan(m["mean_pinball"])

    def test_perfect_prediction(self):
        rows = [
            {
                "firm_id": "a",
                "target": 1.0,
                "scale": 100.0,
                "q10": 1.0,
                "q50": 1.0,
                "q90": 1.0,
            },
        ]
        m = metrics(rows)
        assert m["n_firms"] == 1
        assert m["mean_pinball"] == pytest.approx(0.0)
        assert m["coverage_80"] == pytest.approx(1.0)

    def test_coverage(self):
        rows = [
            {
                "firm_id": "a",
                "target": 0.5,
                "scale": 100.0,
                "q10": 0.3,
                "q50": 0.5,
                "q90": 0.7,
            },
            {
                "firm_id": "b",
                "target": 2.0,
                "scale": 100.0,
                "q10": 0.3,
                "q50": 0.5,
                "q90": 0.7,
            },
        ]
        m = metrics(rows)
        assert m["coverage_80"] == pytest.approx(0.5)

    def test_mae_local(self):
        rows = [
            {
                "firm_id": "a",
                "target": 1.0,
                "scale": 1000.0,
                "q10": 0.8,
                "q50": 0.9,
                "q90": 1.1,
            },
        ]
        m = metrics(rows)
        assert m["mae_local"] == pytest.approx(100.0)

    def test_multiple_firms_averaged(self):
        rows = [
            {
                "firm_id": "a",
                "target": 1.0,
                "scale": 100.0,
                "q10": 0.9,
                "q50": 1.0,
                "q90": 1.1,
            },
            {
                "firm_id": "a",
                "target": 1.0,
                "scale": 100.0,
                "q10": 0.9,
                "q50": 1.0,
                "q90": 1.1,
            },
            {
                "firm_id": "b",
                "target": 0.5,
                "scale": 200.0,
                "q10": 0.3,
                "q50": 0.5,
                "q90": 0.7,
            },
        ]
        m = metrics(rows)
        assert m["n_firms"] == 2
        assert m["n_examples"] == 3

        assert m["mean_pinball"] == pytest.approx(0.01)
