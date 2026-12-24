"""Tests for firmetry.signed_models – CPU-only, synthetic, no network."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
predict = pytest.importorskip("firmetry.signed_models").predict


def _synthetic(n=120, d=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    y = np.log1p(np.abs(x[:, 0])) * np.sign(x[:, 0]) + 0.1 * rng.normal(size=n)
    features = rng.normal(size=(n // 3, d))
    return x, y, features


def _assert_ordered_finite(out, n):
    assert out.shape == (n, 3)
    assert np.isfinite(out).all()
    assert (np.diff(out, axis=1) >= 0).all()


def test_global_matches_quantiles():
    x, y, features = _synthetic()
    out = predict("global", x, y, features, 0)
    _assert_ordered_finite(out, len(features))
    expected = np.quantile(y, [0.1, 0.5, 0.9])
    np.testing.assert_allclose(out, np.tile(expected, (len(features), 1)))


def test_ridge_reproduces_linear_signal():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 3))
    y = 2.0 * x[:, 0] - 1.5 * x[:, 1] + 0.5
    features = rng.normal(size=(40, 3))
    out = predict("ridge", x, y, features, 0)
    _assert_ordered_finite(out, len(features))
    np.testing.assert_allclose(
        out[:, 1], 2.0 * features[:, 0] - 1.5 * features[:, 1] + 0.5, atol=0.2
    )


def test_catboost_fits_and_orders():
    pytest.importorskip("catboost")
    x, y, features = _synthetic(seed=2)
    out = predict("catboost", x, y, features, 7)
    _assert_ordered_finite(out, len(features))


def test_mlp_fits_and_orders():
    pytest.importorskip("torch")
    x, y, features = _synthetic(seed=3)
    out = predict("mlp", x, y, features, 11)
    _assert_ordered_finite(out, len(features))
    # Free median with softplus gaps should track the label scale.
    assert np.median(out[:, 1]) < np.max(np.abs(y))


def test_rejects_bad_inputs():
    x, y, features = _synthetic()
    with pytest.raises(ValueError):
        predict("unknown", x, y, features, 0)
    with pytest.raises(ValueError):
        predict("global", x, y[:-1], features, 0)
    with pytest.raises(ValueError):
        predict("global", x, np.full_like(y, np.nan), features, 0)


def test_statistical_baselines_keep_negative_targets():
    x, y, features = _synthetic(seed=4)
    y = -np.abs(y)
    for method in ("global", "ridge"):
        out = predict(method, x, y, features, 0)
        _assert_ordered_finite(out, len(features))
        assert np.median(out[:, 1]) < 0
