"""Signed-ratio quantile regressors for the discovery pilot.

predict(method, x, y, features, seed) returns ordered finite q10/50/90
columns of shape (len(features), 3). Targets and predictions are signed;
nothing is clipped at zero. PyTorch and CatBoost stay optional and are
imported lazily.
"""

from __future__ import annotations

import numpy as np

METHODS = ("global", "ridge", "catboost", "mlp")
_QUANTILES = (0.1, 0.5, 0.9)


def _validate(method, x, y, features):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    x = np.asarray(x, dtype=np.float64)
    features = np.asarray(features, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or features.ndim != 2:
        raise ValueError("x and features must be 2D arrays")
    if not np.isfinite(x).all() or not np.isfinite(features).all():
        raise ValueError("Non-finite inputs")
    if y.ndim != 1 or not y.size or not np.isfinite(y).all():
        raise ValueError("y must be 1D with finite values")
    if y.shape[0] != x.shape[0] or features.shape[1] != x.shape[1]:
        raise ValueError("shape mismatch between x, y and features")
    return x, y, features


def _global(y: np.ndarray, n: int) -> np.ndarray:
    """Same q10/50/90 of the training labels for every row."""
    return np.broadcast_to(np.quantile(y, _QUANTILES), (n, 3)).copy()


def _ridge(x: np.ndarray, y: np.ndarray, features: np.ndarray) -> np.ndarray:
    """Train-standardized least squares, L2 penalty 1, free intercept,
    with training residual quantiles as per-quantile offsets."""
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0.0] = 1.0
    xs = np.hstack([np.ones((x.shape[0], 1)), (x - mu) / sd])
    fs = np.hstack([np.ones((features.shape[0], 1)), (features - mu) / sd])
    penalty = np.eye(xs.shape[1])
    penalty[0, 0] = 0.0  # unpenalized intercept
    beta = np.linalg.solve(xs.T @ xs + penalty, xs.T @ y)
    offsets = np.quantile(y - xs @ beta, _QUANTILES)
    return (fs @ beta)[:, None] + offsets


def _catboost(
    x: np.ndarray, y: np.ndarray, features: np.ndarray, seed: int
) -> np.ndarray:
    from catboost import CatBoostRegressor

    cols = []
    for q in _QUANTILES:
        model = CatBoostRegressor(
            loss_function=f"Quantile:alpha={q}",
            iterations=200,
            thread_count=1,
            allow_writing_files=False,
            random_seed=seed,
            verbose=False,
        )
        model.fit(x, y)
        cols.append(model.predict(features))
    return np.column_stack(cols)


def _mlp(x: np.ndarray, y: np.ndarray, features: np.ndarray, seed: int) -> np.ndarray:
    """Seeded 64-unit ReLU MLP; free median with positive softplus gaps,
    pinball loss, Adam lr 0.01, full batch, 150 epochs."""
    import torch

    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 3),
    ).double()
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    xt = torch.tensor(x)
    yt = torch.tensor(y)
    ft = torch.tensor(features)

    def quantiles(out):
        med, lo, hi = out.unbind(-1)
        softplus = torch.nn.functional.softplus
        return torch.stack([med - softplus(lo), med, med + softplus(hi)], dim=-1)

    for _ in range(150):
        opt.zero_grad()
        pred = quantiles(net(xt))
        loss = torch.zeros(())
        for alpha, column in zip(_QUANTILES, pred.unbind(-1), strict=True):
            diff = yt - column
            loss = loss + torch.mean(torch.maximum(alpha * diff, (alpha - 1) * diff))
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        return quantiles(net(ft)).numpy()


def predict(method: str, x, y, features, seed: int) -> np.ndarray:
    """Ordered finite signed q10/50/90 predictions, shape (len(features), 3)."""
    x, y, features = _validate(method, x, y, features)
    if method == "global":
        out = _global(y, features.shape[0])
    elif method == "ridge":
        out = _ridge(x, y, features)
    elif method == "catboost":
        out = _catboost(x, y, features, seed)
    else:
        out = _mlp(x, y, features, seed)
    out = np.sort(np.asarray(out, dtype=np.float64), axis=1)
    if out.shape != (features.shape[0], 3) or not np.isfinite(out).all():
        raise ValueError("non-finite or malformed predictions")
    return out
